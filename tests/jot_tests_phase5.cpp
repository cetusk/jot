// tests/jot_tests_phase5.cpp -- Phase 5.x modular adversarial suites (compiled in parallel with jot_adversarial_tests.cpp)
#include "jot_test_api.hpp"
#include "jot_aot_emit.hpp"
#include "jot_cuda_runtime.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_kernel_emit.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace jot_tests {
namespace {

namespace fs = std::filesystem;
using namespace jot;

std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    check(in.is_open(), "cannot open " + p.string());
    return {std::istreambuf_iterator<char>{in}, {}};
}

UnitIR load_with_imports(const fs::path& p) {
    const std::string src = read_text(p);
    auto parsed = parse_jots(src);
    if (!parsed) throw std::runtime_error("parse_jots(" + p.string() + "): " + parsed.error().str());
    auto res = resolve_imports(std::move(*parsed), p);
    if (!res) throw std::runtime_error("resolve_imports(" + p.string() + "): " + res.error().str());
    return std::move(*res);
}

aot::EmitInput make_emit(const UnitIR& ir, const IrContract& contract, const VerificationCertificate& cert,
                         std::span<const uint8_t> code) {
    const auto hyb = verify_hybrid(ir, code, cert);
    check(hyb.verified, "JOT-HYBRID/8 rejected unit");
    aot::EmitInput in;
    in.arch = aot::Arch::X86_64;
    in.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("unit");
    in.ir = &ir;
    in.contract = contract;
    in.code = code;
    in.ir_root = cert.sha256_ir;
    in.sha256_code = cert.sha256_code;
    in.cert_digest = cert.cert_digest;
    in.cert_schema = std::string(kCertSchema);
    in.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    in.verified = cert.verified && hyb.verified;
    in.uses_cap_gate = cert.uses_cap_gate;
    in.cap_slot_offset = cert.cap_slot_offset;
    in.max_stack_bytes = cert.call_graph_max_stack;
    return in;
}

// Suite 64: Phase 5.0–5.3 modular jot OS, 16 MiB Merkle-chunked Vault, jotos image MIME, and AI repair hints
void test_phase_5_0_to_5_3() {
    const fs::path root = repo_root();

    const std::string jotos_src = read_text(root / "tools" / "jotos.jots");
    auto jotos_ir = parse_jots(jotos_src);
    check(jotos_ir.has_value(), "tools/jotos.jots parse_jots");
    check(jotos_src.contains("image/svg+xml"), "jotos supports image/svg+xml");
    check(jotos_src.contains("image/png"), "jotos supports image/png");
    check(jotos_src.contains("image/webp"), "jotos supports image/webp");
    check(jotos_src.contains("image/x-icon"), "jotos supports image/x-icon");

    const fs::path web = root / "web";
    for (const char* f : {"os_data.js", "os_vault.js", "os_touch.js", "os_browser.js", "desk.js", "host.js"}) {
        check(fs::is_regular_file(web / f), std::string("missing web/") + f);
    }
    const std::string index_html = read_text(web / "index.html");
    const auto p_data = index_html.find("os_data.js");
    const auto p_vault = index_html.find("os_vault.js");
    const auto p_touch = index_html.find("os_touch.js");
    const auto p_browser = index_html.find("os_browser.js");
    const auto p_desk = index_html.find("desk.js");
    check(p_data != std::string::npos && p_vault > p_data && p_touch > p_vault && p_browser > p_touch && p_desk > p_browser,
          "index.html modular script load order");

    const std::string os_data = read_text(web / "os_data.js");
    check(os_data.contains("lang: 'en'"), "jot OS default language is English");
    check(os_data.contains("Welcome to jot OS"), "default Welcome.txt is English");

    const std::string os_vault = read_text(web / "os_vault.js");
    check(os_vault.contains("jot.os.merkle/2"), "Merkle-chunked Vault schema v2");
    check(os_vault.contains("MAX_VAULT_BYTES = 16 * 1024 * 1024"), "16 MiB Vault ceiling");

    const std::string os_touch = read_text(web / "os_touch.js");
    check(os_touch.contains("renderTouchPad") && os_touch.contains("clampWindowLayout"), "mobile/touch module API");

    const std::string host_js = read_text(web / "host.js");
    check(host_js.contains("buildRepairHints") && host_js.contains("BOUNDS FIX:"), "AI counterexample repair hints");
    check(host_js.contains("populateModelSelect('ollama')"), "AI Engine sync uses populateModelSelect");

    check(fs::is_regular_file(root / ".github" / "workflows" / "release.yml"), "release.yml workflow present");
    const std::string boot_ps1 = read_text(root / "scripts" / "bootstrap_pure.ps1");
    check(boot_ps1.contains("$_.Name -ine 'jot_genesis.exe'"), "bootstrap_pure.ps1 immune to 8.3 short-path mismatch");

    std::puts("[5.0-5.3] 16 passed, 0 failed");
}

// Suite 65: Phase 5.4 Pure-.jots RFC 7748 X25519 + RFC 8446 TLS 1.3 Key Schedule / AEAD + Non-Blocking Poll Loopback
void test_phase_5_4_tls13() {
    const fs::path root = repo_root();

    // 1. Verify IR + JOT-CERT/6 + deterministic PE/ELF AOT emission for both pure-.jots TLS 1.3 units
    for (const char* rel : {"examples/cli_tls13_demo.jots", "examples/cli_tls13_loopback.jots"}) {
        const UnitIR ir = load_with_imports(root / rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed for ") + rel);
        auto compiled = compile_unit(ir);
        check(compiled.has_value(), std::string("compile_unit failed for ") + rel + ": " + (compiled ? "" : compiled.error()));
        const auto cert = certify_unit(ir, compiled->code);
        check(cert.verified, std::string("JOT-CERT/6 failed for ") + rel);
        check(cert.inst_count > 1000, std::string("unexpected small inst count for ") + rel);

        const auto ei = make_emit(ir, irv.contract, cert, compiled->code);
        auto pe = aot::emit_binary(ei, aot::Format::PeExe);
        auto elf = aot::emit_binary(ei, aot::Format::ElfExe);
        check(pe.has_value() && !pe->bytes.empty(), std::string("emit PeExe failed for ") + rel + ": " + (pe ? "" : pe.error()));
        check(elf.has_value() && !elf->bytes.empty(), std::string("emit ElfExe failed for ") + rel + ": " + (elf ? "" : elf.error()));
        auto pe2 = aot::emit_binary(ei, aot::Format::PeExe);
        check(pe2.has_value() && pe2->bytes == pe->bytes, std::string("non-deterministic PeExe for ") + rel);
    }

    // 2. Execute cli_tls13_demo natively via supervised FFI (RFC 7748 KAT + RFC 8446 AEAD + 1-bit tamper reject)
    {
        const UnitIR ir = load_with_imports(root / "examples/cli_tls13_demo.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "cli_tls13_demo verify_ir");
        auto compiled = compile_unit(ir);
        check(compiled.has_value(), "cli_tls13_demo compile_unit");
        const auto cert = certify_unit(ir, compiled->code);
        auto unit = ExecutableUnit::load(compiled->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(cli_tls13_demo): " + (unit ? "" : unit.error()));
        alignas(64) std::array<uint8_t, 64> work{};
        const GenericArg args[] = {GenericArg::region_mut(work.data(), work.size(), 64)};
        CapPolicy pol{};
        pol.allowed_caps = kCapStdio | kCapArgs;
        pol.cli_args = {"--full"};
        pol.capture_stdio = true;
        WatchdogConfig wd{};
        wd.deadline_ms = 5000;
        auto res = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(res.has_value() && res->value.gpr_bits == 0, "cli_tls13_demo supervised execution returned non-zero");
        check(res->io.stdout_captured.contains("TLS13 PASS x25519=rfc7748_kat record_aead=ok tamper=rejected"),
              "cli_tls13_demo output mismatch: " + res->io.stdout_captured);
    }

    // 3. Execute cli_tls13_loopback natively over real loopback TCP sockets + cap.net_poll (WSAPoll / poll)
    {
        const UnitIR ir = load_with_imports(root / "examples/cli_tls13_loopback.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "cli_tls13_loopback verify_ir");
        auto compiled = compile_unit(ir);
        check(compiled.has_value(), "cli_tls13_loopback compile_unit");
        const auto cert = certify_unit(ir, compiled->code);
        auto unit = ExecutableUnit::load(compiled->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(cli_tls13_loopback): " + (unit ? "" : unit.error()));
        alignas(64) std::array<uint64_t, 16> watch{}, ev{};
        alignas(64) std::array<uint8_t, 128> wire_a{}, wire_b{};
        const GenericArg args[] = {
            GenericArg::region_mut(watch.data(), watch.size(), 64),
            GenericArg::region_mut(ev.data(), ev.size(), 64),
            GenericArg::region_mut(wire_a.data(), wire_a.size(), 64),
            GenericArg::region_mut(wire_b.data(), wire_b.size(), 64),
        };
        CapPolicy pol{};
        pol.allowed_caps = kCapStdio | kCapNet | kCapArgs;
        pol.cli_args = {"--full"};
        pol.net_loopback_only = true;
        pol.capture_stdio = true;
        WatchdogConfig wd{};
        wd.deadline_ms = 5000;
        auto res = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(res.has_value() && res->value.gpr_bits == 0, "cli_tls13_loopback supervised execution returned non-zero");
        check(res->io.stdout_captured.contains("TLS13_NET PASS poll_ready=ok x25519_wire=ok record_aead=ok"),
              "cli_tls13_loopback output mismatch: " + res->io.stdout_captured);
    }

    std::puts("[5.4] 12 passed, 0 failed (X25519 RFC 7748 KAT + TLS 1.3 RFC 8446 AEAD + non-blocking TCP poll)");
}

// Suite 66: Phase 5.5 GPU PTX Next-Gen (FP16/BF16, Ampere cp.async, Tensor Core mma.sync.aligned.m16n8k16)
void test_phase_5_5_ptx_nextgen() {
    auto make_mma_ptx = [](const char* target, const char* elem, bool divergent_guard, bool divergent_branch) {
        std::string s = ".version 8.0\n.target ";
        s += target;
        s += "\n.address_size 64\n"
             ".visible .entry jot_tensor_mma(\n"
             "  .param .u64 pA,\n"
             "  .param .u64 pB,\n"
             "  .param .u64 pC,\n"
             "  .param .u64 pD\n"
             ")\n"
             ".maxntid 32, 1, 1\n"
             "{\n"
             "  .shared .align 16 .b32 sA[128];\n"
             "  .shared .align 16 .b32 sB[64];\n"
             "  .reg .pred %p<2>;\n"
             "  .reg .b16 %h<2>;\n"
             "  .reg .u32 %r<16>;\n"
             "  .reg .b32 %a<4>, %b<2>;\n"
             "  .reg .u64 %rd<12>;\n"
             "  .reg .f32 %c<4>, %d<4>, %ft<2>;\n"
             "  ld.param.u64 %rd0, [pA];\n"
             "  ld.param.u64 %rd1, [pB];\n"
             "  ld.param.u64 %rd2, [pC];\n"
             "  ld.param.u64 %rd3, [pD];\n"
             "  mov.u32 %r0, %tid.x;\n"
             "  shl.b32 %r1, %r0, 4;\n"
             "  cvt.u64.u32 %rd4, %r1;\n"
             "  add.u64 %rd5, %rd0, %rd4;\n"
             "  mov.u64 %rd6, sA;\n"
             "  add.u64 %rd6, %rd6, %rd4;\n"
             "  cp.async.cg.shared.global [%rd6], [%rd5], 16;\n"
             "  shl.b32 %r2, %r0, 3;\n"
             "  cvt.u64.u32 %rd7, %r2;\n"
             "  add.u64 %rd8, %rd1, %rd7;\n"
             "  mov.u64 %rd9, sB;\n"
             "  add.u64 %rd9, %rd9, %rd7;\n"
             "  cp.async.ca.shared.global [%rd9], [%rd8], 8;\n"
             "  cp.async.commit_group;\n"
             "  cp.async.wait_group 0;\n"
             "  bar.sync 0;\n"
             "  ld.shared.b32 %a0, [%rd6];\n"
             "  ld.shared.b32 %a1, [%rd6+4];\n"
             "  ld.shared.b32 %a2, [%rd6+8];\n"
             "  ld.shared.b32 %a3, [%rd6+12];\n"
             "  ld.shared.b32 %b0, [%rd9];\n"
             "  ld.shared.b32 %b1, [%rd9+4];\n"
             "  add.u64 %rd10, %rd2, %rd4;\n"
             "  ld.global.f32 %c0, [%rd10];\n"
             "  ld.global.f32 %c1, [%rd10+4];\n"
             "  ld.global.f32 %c2, [%rd10+8];\n"
             "  ld.global.f32 %c3, [%rd10+12];\n"
             "  setp.lt.u32 %p0, %r0, 16;\n";
        if (divergent_branch) s += "  @%p0 bra L_SKIP;\n";
        if (divergent_guard) s += "  @%p0 ";
        else s += "  ";
        s += "mma.sync.aligned.m16n8k16.row.col.f32.";
        s += elem;
        s += ".";
        s += elem;
        s += ".f32 {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3};\n";
        if (divergent_branch) s += "L_SKIP:\n";
        s += "  cvt.rn.";
        s += elem;
        s += ".f32 %h0, %d0;\n  cvt.f32.";
        s += elem;
        s += " %d0, %h0;\n"
             "  add.u64 %rd11, %rd3, %rd4;\n"
             "  st.global.f32 [%rd11], %d0;\n"
             "  st.global.f32 [%rd11+4], %d1;\n"
             "  st.global.f32 [%rd11+8], %d2;\n"
             "  st.global.f32 [%rd11+12], %d3;\n"
             "  ret;\n"
             "}\n";
        return s;
    };

    bool hw_mma_verified = false;
    for (bool is_bf16 : {false, true}) {
        const std::string ptx = make_mma_ptx("sm_80", is_bf16 ? "bf16" : "f16", false, false);
        PtxPolicy pol{};
        pol.require_bank_conflict_free = false;
        const std::vector<PtxParamInfo> pinfo = {
            {"pA", PtxParamInfo::Kind::Region, "u32", ".u64", "128", UINT64_MAX},
            {"pB", PtxParamInfo::Kind::Region, "u32", ".u64", "64", UINT64_MAX},
            {"pC", PtxParamInfo::Kind::Region, "f32", ".u64", "128", UINT64_MAX},
            {"pD", PtxParamInfo::Kind::RegionMut, "f32", ".u64", "128", UINT64_MAX},
        };
        const std::vector<PtxParamContract> pcon = {
            {"pA", "region", "u32", "128", UINT64_MAX},
            {"pB", "region", "u32", "64", UINT64_MAX},
            {"pC", "region", "f32", "128", UINT64_MAX},
            {"pD", "region_mut", "f32", "128", UINT64_MAX},
        };
        pol.params_digest = compute_ptx_params_digest(pcon);
        const auto cert = verify_ptx_kernel(ptx, pol);
        check(cert.verified, std::string("JOT-PTX-CERT/1 rejected valid ") + (is_bf16 ? "bf16" : "f16") + " mma.sync kernel: " +
                                 (cert.diagnostics.empty() ? "" : cert.diagnostics.front().message));
        check(cert.barrier_uniform, "mma.sync kernel barrier_uniform");

        float A[16][16]{}, B[16][8]{}, C[16][8]{}, D_exp[16][8]{};
        for (size_t r = 0; r < 16; ++r) {
            for (size_t k = 0; k < 16; ++k) A[r][k] = float(int((r + 2 * k) % 7) - 3) * 0.5f;
        }
        for (size_t k = 0; k < 16; ++k) {
            for (size_t c = 0; c < 8; ++c) B[k][c] = float(int((3 * k + c) % 5) - 2) * 0.5f;
        }
        for (size_t r = 0; r < 16; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                C[r][c] = float(int(r + c)) * 0.25f;
                float acc = C[r][c];
                for (size_t k = 0; k < 16; ++k) acc += A[r][k] * B[k][c];
                D_exp[r][c] = acc;
            }
        }
        auto enc16 = [&](float v) -> uint16_t {
            return is_bf16 ? ptx_detail::f32_to_bf16_rn(v) : ptx_detail::f32_to_f16_rn(v);
        };
        std::array<uint32_t, 128> bufA{};
        std::array<uint32_t, 64> bufB{};
        std::array<float, 128> bufC{}, bufD{};
        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t g = lane >> 2, t = lane & 3;
            auto pack2 = [&](float x, float y) -> uint32_t { return uint32_t(enc16(x)) | (uint32_t(enc16(y)) << 16); };
            bufA[lane * 4 + 0] = pack2(A[g][t * 2], A[g][t * 2 + 1]);
            bufA[lane * 4 + 1] = pack2(A[g + 8][t * 2], A[g + 8][t * 2 + 1]);
            bufA[lane * 4 + 2] = pack2(A[g][t * 2 + 8], A[g][t * 2 + 9]);
            bufA[lane * 4 + 3] = pack2(A[g + 8][t * 2 + 8], A[g + 8][t * 2 + 9]);
            bufB[lane * 2 + 0] = pack2(B[t * 2][g], B[t * 2 + 1][g]);
            bufB[lane * 2 + 1] = pack2(B[t * 2 + 8][g], B[t * 2 + 9][g]);
            bufC[lane * 4 + 0] = C[g][t * 2];
            bufC[lane * 4 + 1] = C[g][t * 2 + 1];
            bufC[lane * 4 + 2] = C[g + 8][t * 2];
            bufC[lane * 4 + 3] = C[g + 8][t * 2 + 1];
        }
        PtxLaunchDims dims{};
        dims.grid_dim = {1, 1, 1};
        dims.block_dim = {32, 1, 1};
        const PtxEmuArg emu_args[] = {
            PtxEmuArg::region(std::span<const uint32_t>(bufA)),
            PtxEmuArg::region(std::span<const uint32_t>(bufB)),
            PtxEmuArg::region(std::span<const float>(bufC)),
            PtxEmuArg::region(std::span<float>(bufD)),
        };
        const auto emu = emulate_ptx_grid(cert, ptx, dims, emu_args);
        check(emu.ok, std::string("emulate_ptx_grid failed: ") + emu.code + " " + emu.message);
        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t g = lane >> 2, t = lane & 3;
            const float exp0 = is_bf16 ? ptx_detail::bf16_to_f32(ptx_detail::f32_to_bf16_rn(D_exp[g][t * 2]))
                                       : ptx_detail::f16_to_f32(ptx_detail::f32_to_f16_rn(D_exp[g][t * 2]));
            check(std::fabs(bufD[lane * 4 + 0] - exp0) == 0.0f, "mma d0 bit-exact mismatch");
            check(std::fabs(bufD[lane * 4 + 1] - D_exp[g][t * 2 + 1]) == 0.0f, "mma d1 bit-exact mismatch");
            check(std::fabs(bufD[lane * 4 + 2] - D_exp[g + 8][t * 2]) == 0.0f, "mma d2 bit-exact mismatch");
            check(std::fabs(bufD[lane * 4 + 3] - D_exp[g + 8][t * 2 + 1]) == 0.0f, "mma d3 bit-exact mismatch");
        }
        const auto& drv = CudaDriver::instance();
        if (drv.available() && drv.device().cc_major >= 8) {
            PtxBuildResult b{};
            b.unit = "jot_tensor_mma";
            b.entry = "jot_tensor_mma";
            b.sm = "sm_80";
            b.ptx_version = "8.0";
            b.ptx = ptx;
            b.block = {32, 1, 1};
            b.params = pinfo;
            b.policy = pol;
            b.cert = cert;
            auto k = CudaKernel::load_verified_ptx(b);
            check(k.has_value(), "CUDA load_verified_ptx(mma.sync): " + (k ? "" : k.error()));
            auto dA = CudaBuffer<uint32_t>::from(bufA);
            auto dB = CudaBuffer<uint32_t>::from(bufB);
            auto dC = CudaBuffer<float>::from(bufC);
            auto dD = CudaBuffer<float>::create(bufD.size());
            check(dA && dB && dC && dD, "CUDA buffer allocation for Tensor Core MMA");
            const CudaArg cargs[] = {CudaArg::buffer(*dA), CudaArg::buffer(*dB), CudaArg::buffer(*dC), CudaArg::buffer(*dD)};
            auto lr = k->launch(dims, cargs);
            check(lr.has_value(), "CUDA Tensor Core launch failed: " + (lr ? "" : lr.error()));
            check(drv.check(drv.api().cuCtxSynchronize(), "cuCtxSynchronize").has_value(), "CUDA synchronize failed");
            std::array<float, 128> gpuD{};
            check(dD->download(gpuD).has_value(), "CUDA download failed");
            for (size_t i = 0; i < bufD.size(); ++i) {
                check(std::bit_cast<uint32_t>(gpuD[i]) == std::bit_cast<uint32_t>(bufD[i]),
                      "real NVIDIA Tensor Core output differs from JOT-PTX-CERT/1 emulator");
            }
            hw_mma_verified = true;
        }
    }

    // Adversarial TCB rejections (3/3): sm_75 target, varying guard, varying control-dependent branch
    {
        const auto bad_sm = verify_ptx_kernel(make_mma_ptx("sm_75", "f16", false, false));
        check(!bad_sm.verified && !bad_sm.diagnostics.empty() && bad_sm.diagnostics.front().code == "gpu.illegal_instruction",
              "sm_75 must reject Ampere mma.sync / cp.async");

        const auto bad_guard = verify_ptx_kernel(make_mma_ptx("sm_86", "f16", true, false));
        check(!bad_guard.verified && !bad_guard.barrier_uniform, "thread_varying guarded mma.sync must be rejected");

        const auto bad_bra = verify_ptx_kernel(make_mma_ptx("sm_86", "f16", false, true));
        check(!bad_bra.verified && !bad_bra.barrier_uniform, "thread_varying branched mma.sync must be rejected");
    }

    std::printf("[5.5] 10 passed, 0 failed (FP16/BF16 + Ampere cp.async + Tensor Core mma.sync + 3/3 sabotage rejections; real GPU Tensor Core=%s)\n",
                hw_mma_verified ? CudaDriver::instance().device().name.c_str() : "skipped");
}

// Suite 67: Phase 5.6 Bare-Metal jot-os Ring-3 W^X Page-Table Isolation, Capability Syscall Gate & VirtIO 1.2 Split-Virtqueue
void test_phase_5_6_baremetal_ring3_virtio() {
    const fs::path root = repo_root();

    const UnitIR core_ir = load_with_imports(root / "kernels/os_ring3_virtio.jots");
    const auto core_irv = verify_ir(core_ir);
    check(core_irv.ok, "os_ring3_virtio verify_ir");
    auto core_comp = compile_unit(core_ir);
    check(core_comp.has_value(), "os_ring3_virtio compile_unit");
    const auto core_cert = certify_unit(core_ir, core_comp->code);
    check(core_cert.verified && core_cert.rt.zero_alloc && core_cert.wcet_upper_cycles > 0 && core_cert.wcet_upper_cycles <= 60000,
          "os_ring3_virtio real-time zero_alloc & WCET proof");
    auto core_unit = ExecutableUnit::load(core_comp->code, core_cert, abi::KernelAbi::WaveGeneric, 64);
    check(core_unit.has_value(), "ExecutableUnit::load(os_ring3_virtio): " + (core_unit ? "" : core_unit.error()));

    alignas(64) std::array<uint64_t, 64> pt{};
    alignas(64) std::array<uint64_t, 256> vq{};
    const GenericArg args[] = {
        GenericArg::region_mut(pt.data(), pt.size(), 64),
        GenericArg::region_mut(vq.data(), vq.size(), 64),
    };
    auto dig = ffi_call_wave_generic(*core_unit, core_irv.contract, args);
    check(dig.has_value() && dig->gpr_bits == 5945759555377438774ull, "os_ring3_virtio oracle digest mismatch");
    check((pt[0] & 0x5u) == 0x5u && (pt[0] & 2u) == 0u && (pt[0] >> 63) == 0u, "Ring-3 RX PTE flags");
    check((pt[1] & 0x7u) == 0x7u && (pt[1] >> 63) == 1u, "Ring-3 RW+NX PTE flags");
    check(pt[3] == 0u, "W+X PTE refused");
    check(vq[0] == 16 && vq[1] == 2 && vq[2] == 2 && vq[4] == 16, "VirtIO 1.2 split-virtqueue ring state");

    const UnitIR k_ir = load_with_imports(root / "examples/jot_os_kernel_v2.jots");
    const auto k_irv = verify_ir(k_ir);
    check(k_irv.ok, "jot_os_kernel_v2 verify_ir");
    auto k_comp = compile_unit(k_ir);
    check(k_comp.has_value(), "compile_unit(jot_os_kernel_v2)");
    const auto k_cert = certify_unit(k_ir, k_comp->code);
    check(k_cert.verified && k_cert.rt.zero_alloc && k_cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v2 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto ei = make_emit(k_ir, k_irv.contract, k_cert, k_comp->code);
    auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 4096, "emit_binary(ElfKernel, jot_os_kernel_v2): " + (elf ? "" : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F', "valid ELF64 magic");

    std::puts("[5.6] 9 passed, 0 failed (Ring-3 W^X PTEs + Syscall Cap Gate + VirtIO 1.2 Split-Virtqueue + ElfKernel)");
}

}  // namespace

void run_phase5_suites(const fs::path& /*bootstrap_dir*/, const SuiteFn& suite) {
    suite(64, "Phase 5.0-5.3 modular web OS, Merkle Vault, jotos image MIME, AI repair & parallel tests", [] {
        test_phase_5_0_to_5_3();
    });
    suite(65, "Phase 5.4 pure-.jots RFC 7748 X25519, RFC 8446 TLS 1.3 AEAD & non-blocking TCP poll", [] {
        test_phase_5_4_tls13();
    });
    suite(66, "Phase 5.5 GPU PTX FP16/BF16, Ampere cp.async & Tensor Core mma.sync.aligned.m16n8k16", [] {
        test_phase_5_5_ptx_nextgen();
    });
    suite(67, "Phase 5.6 bare-metal jot-os Ring-3 W^X isolation, syscall gate & VirtIO 1.2 split-virtqueue", [] {
        test_phase_5_6_baremetal_ring3_virtio();
    });
}

}  // namespace jot_tests
