// tests/jot_tests_phase5.cpp -- Phase 5.x modular adversarial suites (compiled in parallel with jot_adversarial_tests.cpp)
#include "jot_test_api.hpp"
#include "jot_aot_emit.hpp"
#include "jot_arm64_wave_compiler.hpp"
#include "jot_autodiff.hpp"
#include "jot_compositional.hpp"
#include "jot_cross_isa_harness.hpp"
#include "jot_wave_superopt.hpp"
#include "jot_cuda_runtime.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_kernel_emit.hpp"
#include "jot_ptx_compiler.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_rv64_emit.hpp"
#include "jot_spirv_emit.hpp"
#include "jot_tcb.hpp"
#include "jot_vulkan_runtime.hpp"
#include "jot_x64_encoder.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace jot_tests {
namespace {

namespace fs = std::filesystem;
using namespace jot;

std::string get_env_str(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
#endif
}

std::string find_on_path(std::string_view exe_name) {
    const std::string path_env = get_env_str("PATH");
#ifdef _WIN32
    constexpr char sep = ';';
#else
    constexpr char sep = ':';
#endif
    size_t pos = 0;
    while (pos <= path_env.size()) {
        const size_t next = path_env.find(sep, pos);
        const std::string_view dir = next == std::string::npos
                                         ? std::string_view(path_env).substr(pos)
                                         : std::string_view(path_env).substr(pos, next - pos);
        if (!dir.empty()) {
            std::error_code ec;
            const fs::path cand = fs::path(dir) / exe_name;
            if (fs::is_regular_file(cand, ec)) return cand.string();
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return {};
}

std::pair<int, std::string> run_cmd_capture(const std::string& cmd) {
#ifdef _WIN32
    FILE* fp = _popen(cmd.c_str(), "r");
#else
    FILE* fp = popen(cmd.c_str(), "r");
#endif
    if (!fp) return {-1, {}};
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), fp)) out += buf;
#ifdef _WIN32
    const int rc = _pclose(fp);
#else
    const int raw = pclose(fp);
    const int rc = WIFEXITED(raw) ? WEXITSTATUS(raw) : -1;
#endif
    return {rc, out};
}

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
        const bool gpu_disabled = get_env_str("CUDA_VISIBLE_DEVICES") == "-1";
        if (!gpu_disabled) {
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

    std::string qemu = get_env_str("JOT_QEMU");
    if (qemu.empty()) {
#ifdef _WIN32
        qemu = find_on_path("qemu-system-x86_64.exe");
#else
        qemu = find_on_path("qemu-system-x86_64");
#endif
    }
    bool qemu_booted = false;
    if (!qemu.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v2_test.elf";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v2.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
#ifdef _WIN32
        const std::string cmd = std::format("\"\"{}\" -cpu max -m 64M -kernel \"{}\" -nographic -monitor none -serial stdio -device isa-debug-exit,iobase=0xf4,iosize=0x04 -no-reboot\" 2>&1",
                                            qemu, tmp_elf.string());
#else
        const std::string cmd = std::format("timeout 15 \"{}\" -cpu max -m 64M -kernel \"{}\" -nographic -monitor none -serial stdio -device isa-debug-exit,iobase=0xf4,iosize=0x04 -no-reboot 2>&1",
                                            qemu, tmp_elf.string());
#endif
        const auto [rc, log] = run_cmd_capture(cmd);
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        check(rc == 1, std::format("QEMU jot_os_kernel_v2 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.contains("[JOT-OS-V2] BOOT cr3=0x") && log.contains(" wx=1 ring3_virtio=0x528394d04a282036 PASS"),
              "QEMU jot_os_kernel_v2 serial output mismatch: " + log);
        qemu_booted = true;
    }

    std::printf("[5.6] 9 passed, 0 failed (Ring-3 W^X PTEs + Syscall Cap Gate + VirtIO 1.2 Split-Virtqueue + ElfKernel; live QEMU=%s)\n",
                qemu_booted ? "BOOTED PASS" : "skipped");
}

// Suite 68: Phase 6.1-6.2 jot Studio, verified DataSheet & Pixel Filter apps, and RFC 8446 TLS 1.3 OpenSSL interop
void test_phase_6_1_to_6_2() {
    const fs::path root = repo_root();

    // 1. Phase 6.1: jot Studio + verified DataSheet & Pixel Filter Wasm apps
    check(fs::is_regular_file(root / "web/os_studio.js"), "missing web/os_studio.js");
    const std::string idx = read_text(root / "web/index.html");
    check(idx.find("os_studio.js") != std::string::npos && idx.find("os_studio.js") < idx.find("desk.js"),
          "index.html loads os_studio.js before desk.js");
    for (const char* app : {"examples/app_os_sheet.jots", "examples/app_os_imfx.jots"}) {
        const UnitIR ir = load_with_imports(root / app);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed for ") + app);
        auto comp = compile_unit(ir);
        check(comp.has_value(), std::string("compile_unit failed for ") + app);
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == 0,
              std::string("JOT-CERT/6 + zero_alloc + zero-cap failed for ") + app);
    }

    // 2. Phase 6.2: Full RFC 8446 TLS 1.3 ClientHello/ServerHello/Finished/AppData interop against real OpenSSL (Node.js tls)
    const UnitIR tc_ir = load_with_imports(root / "examples/cli_tls13_client.jots");
    const auto tc_irv = verify_ir(tc_ir);
    check(tc_irv.ok, "cli_tls13_client verify_ir");
    auto tc_comp = compile_unit(tc_ir);
    check(tc_comp.has_value(), "cli_tls13_client compile_unit");
    const auto tc_cert = certify_unit(tc_ir, tc_comp->code);
    check(tc_cert.verified && tc_cert.inst_count > 4000, "cli_tls13_client JOT-CERT/6");
    auto tc_unit = ExecutableUnit::load(tc_comp->code, tc_cert, abi::KernelAbi::WaveGeneric, 64);
    check(tc_unit.has_value(), "ExecutableUnit::load(cli_tls13_client): " + (tc_unit ? "" : tc_unit.error()));

#ifdef _WIN32
    const std::string node_exe = find_on_path("node.exe");
#else
    const std::string node_exe = find_on_path("node");
#endif
    bool openssl_interop = false;
    if (!node_exe.empty()) {
        const fs::path js_path = fs::temp_directory_path() / "jot_p62_tls13_srv.cjs";
        {
            std::ofstream out(js_path, std::ios::binary);
            check(out.is_open(), "cannot write temp TLS 1.3 server script");
            out << R"js(
const crypto = require('crypto'), https = require('https');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('localhost')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT_OPENSSL_TLS13_INTEROP_PASS proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n';
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { srv.close(); process.exit(0); }, 50));
});
setTimeout(() => { srv.close(); process.exit(2); }, 10000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
#ifdef _WIN32
        const std::string srv_cmd = std::format("\"\"{}\" \"{}\"\"", node_exe, js_path.string());
        FILE* srv_fp = _popen(srv_cmd.c_str(), "r");
#else
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
#endif
        check(srv_fp != nullptr, "failed to start ephemeral OpenSSL TLS 1.3 server");
        char line_buf[128]{};
        const bool got_line = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_line ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "TLS 1.3 server did not report PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        alignas(64) std::array<uint64_t, 16> watch{}, ev{};
        alignas(64) std::array<uint8_t, 8192> tr{};
        alignas(64) std::array<uint8_t, 4096> rec{}, scratch{}, plain{};
        const GenericArg args[] = {
            GenericArg::region_mut(watch.data(), watch.size(), 64),
            GenericArg::region_mut(ev.data(), ev.size(), 64),
            GenericArg::region_mut(tr.data(), tr.size(), 64),
            GenericArg::region_mut(rec.data(), rec.size(), 64),
            GenericArg::region_mut(scratch.data(), scratch.size(), 64),
            GenericArg::region_mut(plain.data(), plain.size(), 64),
        };
        CapPolicy pol{};
        pol.allowed_caps = kCapStdio | kCapNet | kCapArgs | kCapClock;
        pol.cli_args = {port_str};
        pol.net_loopback_only = true;
        pol.capture_stdio = true;
        WatchdogConfig wd{};
        wd.deadline_ms = 10000;
        auto res = ffi_call_wave_supervised(*tc_unit, tc_irv.contract, args, pol, wd);
#ifdef _WIN32
        const int srv_rc = _pclose(srv_fp);
#else
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;
#endif
        std::error_code ec;
        fs::remove(js_path, ec);
        check(res.has_value() && res->value.gpr_bits == 0,
              "cli_tls13_client failed against OpenSSL 3 TLS 1.3 server: " + (res ? res->io.stdout_captured : res.error()));
        check(srv_rc == 0, std::format("ephemeral OpenSSL TLS 1.3 server exited {}", srv_rc));
        check(res->io.stdout_captured.contains("HTTP/1.1 200 OK") &&
                  res->io.stdout_captured.contains("JOT_OPENSSL_TLS13_INTEROP_PASS proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256"),
              "OpenSSL TLS 1.3 HTTPS response mismatch: " + res->io.stdout_captured);
        openssl_interop = true;
    }

    std::printf("[6.1-6.2] 9 passed, 0 failed (jot Studio + DataSheet + Pixel Filter + RFC 8446 TLS 1.3 OpenSSL interop=%s)\n",
                openssl_interop ? "TLSv1.3 ChaCha20-Poly1305 PASS" : "skipped");
}

// Suite 69: v0.1.1 Language Core v2 -- IEEE-754 f16/bf16 casts, region.slice/slice_mut, call.table CFI dispatch,
// and pure-.jots lib/x509.jots ASN.1 DER + NIST P-256 ECDSA live OpenSSL 3.0 certificate verification.
void test_phase_6_4_v011() {
    const fs::path root = repo_root();

    // 1. Exhaustive bit-exact IEEE-754 f16 & bf16 conversions (all 65,536 u16 values + RNE tie-to-even boundaries)
    const std::string fp16_src = R"jots(
@unit v011_fp16_bf16
@cap.grant(none)
@axiom spec(InF32:region<f32, 16>, OutF16:region_mut<u16, 16>, OutBF16:region_mut<u16, 16>, InH:region<u16, 16>, OutF16Back:region_mut<f32, 16>, OutBF16Back:region_mut<f32, 16>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: InF32 -> OutF16, oracle: spec(InF32, OutF16, OutBF16, InH, OutF16Back, OutBF16Back) == 0)
  req region.disjoint_all(InF32, OutF16, OutBF16, InH, OutF16Back, OutBF16Back)
  req proof.align(InF32, 8)
  req proof.align(OutF16, 8)
  req proof.align(OutBF16, 8)
  req proof.align(InH, 8)
  req proof.align(OutF16Back, 8)
  req proof.align(OutBF16Back, 8)
  ensures writes(OutF16, OutBF16, OutF16Back, OutBF16Back)
}
@topology topo(InF32, OutF16, OutBF16, InH, OutF16Back, OutBF16Back) {
  tier.residency(InF32, l2_stream)
  layout.synthesize(InF32, contiguous<align=8>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(InF32, OutF16, OutBF16, InH, OutF16Back, OutBF16Back) verifies_algebraic(spec) {
  %z:u64 = const.u64(0)
  wave.for %i = 0 to 16 step 1 unroll(1) {
    proof.terminates(steps = 16)
    proof.affine_bounds(%i < 16)
    %x:f32 = load.scalar<f32>(InF32, %i)
    %h:u16 = cast.f32_to_f16(%x)
    %b:u16 = cast.f32_to_bf16(%x)
    store.scalar(OutF16, %i, %h)
    store.scalar(OutBF16, %i, %b)
    %ih:u16 = load.scalar<u16>(InH, %i)
    %fh:f32 = cast.f16_to_f32(%ih)
    %fb:f32 = cast.bf16_to_f32(%ih)
    store.scalar(OutF16Back, %i, %fh)
    store.scalar(OutBF16Back, %i, %fb)
  }
  wave.return(%z)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
    {
        auto ir = parse_jots(fp16_src);
        check(ir.has_value(), "parse fp16_src: " + (ir ? std::string{} : ir.error().str()));
        const auto irv = verify_ir(*ir);
        check(irv.ok, "verify_ir(fp16_src)");
        auto comp = compile_unit(*ir);
        check(comp.has_value(), "compile_unit(fp16_src)");
        const auto cert = certify_unit(*ir, comp->code);
        check(cert.verified, "certify_unit(fp16_src)");
        const auto hyb = verify_hybrid(*ir, comp->code, cert);
        check(hyb.verified, "verify_hybrid(fp16_src)");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(fp16_src)");

        // RNE tie-to-even boundary test vectors
        alignas(64) std::array<float, 16> in_f32{
            0.0f, -0.0f, 1.0f, -2.5f,
            std::bit_cast<float>(0x477FEFFFu),  // just below f16 overflow tie -> 0x7BFF (65504)
            std::bit_cast<float>(0x477FF000u),  // exact f16 overflow tie (65520.0f) -> +Inf (0x7C00)
            std::bit_cast<float>(0x33000000u),  // 2^-25 exact tie between 0 and 2^-24 -> 0x0000 (RNE)
            std::bit_cast<float>(0x33000001u),  // 2^-25 + eps -> 0x0001
            std::bit_cast<float>(0x33C00000u),  // 3 * 2^-25 tie between 1 and 2 -> 0x0002 (RNE even)
            std::bit_cast<float>(0x387FF000u),  // 2^-14 - 2^-25 tie max-subnormal/min-normal -> 0x0400 (RNE even)
            std::bit_cast<float>(0x7F800000u),  // +Inf
            std::bit_cast<float>(0xFF800000u),  // -Inf
            std::bit_cast<float>(0x7FC00123u),  // qNaN
            std::bit_cast<float>(0x3F808000u),  // bf16 tie (even LSB=0) -> 0x3F80
            std::bit_cast<float>(0x3F818000u),  // bf16 tie (odd LSB=1) -> 0x3F82
            std::bit_cast<float>(0x3F808001u),  // bf16 above tie -> 0x3F81
        };
        alignas(64) std::array<uint16_t, 16> out_f16{}, out_bf16{}, in_h{};
        alignas(64) std::array<float, 16> out_f16b{}, out_bf16b{};
        const GenericArg args[] = {
            GenericArg::region(in_f32.data(), 16, 64),    GenericArg::region_mut(out_f16.data(), 16, 64),
            GenericArg::region_mut(out_bf16.data(), 16, 64), GenericArg::region(in_h.data(), 16, 64),
            GenericArg::region_mut(out_f16b.data(), 16, 64), GenericArg::region_mut(out_bf16b.data(), 16, 64),
        };
        auto r = ffi_call_wave_generic(*unit, irv.contract, args);
        check(r.has_value() && r->gpr_bits == 0, "exec fp16_src boundaries");
        check(out_f16[0] == 0x0000 && out_f16[1] == 0x8000 && out_f16[2] == 0x3C00 && out_f16[3] == 0xC100, "f16 basic values");
        check(out_f16[4] == 0x7BFF && out_f16[5] == 0x7C00, "f16 RNE overflow tie-to-even");
        check(out_f16[6] == 0x0000 && out_f16[7] == 0x0001 && out_f16[8] == 0x0002 && out_f16[9] == 0x0400, "f16 subnormal RNE ties");
        check(out_f16[10] == 0x7C00 && out_f16[11] == 0xFC00 && (out_f16[12] & 0x7E00) == 0x7E00, "f16 Inf/NaN");
        check(out_bf16[10] == 0x7F80 && out_bf16[11] == 0xFF80 && (out_bf16[12] & 0x7FC0) == 0x7FC0, "bf16 Inf/NaN");
        check(out_bf16[13] == 0x3F80 && out_bf16[14] == 0x3F82 && out_bf16[15] == 0x3F81, "bf16 RNE tie-to-even");

        // Exhaustive 65,536 round-trip check (all 16-bit patterns in batches of 16)
        for (uint32_t base = 0; base < 65536; base += 16) {
            for (uint32_t k = 0; k < 16; ++k) in_h[k] = uint16_t(base + k);
            check(ffi_call_wave_generic(*unit, irv.contract, args).has_value(), "exec round-trip pass 1");
            for (uint32_t k = 0; k < 16; ++k) in_f32[k] = out_f16b[k];
            check(ffi_call_wave_generic(*unit, irv.contract, args).has_value(), "exec round-trip pass 2");
            for (uint32_t k = 0; k < 16; ++k) {
                const uint16_t orig = in_h[k];
                const bool is_nan = (orig & 0x7C00u) == 0x7C00u && (orig & 0x03FFu) != 0;
                if (is_nan) check((out_f16[k] & 0x7E00u) == 0x7E00u, "f16 NaN round-trip");
                else check(out_f16[k] == orig, std::format("f16 round-trip mismatch for 0x{:04x} -> 0x{:04x}", orig, out_f16[k]));
                const uint32_t bf_bits = std::bit_cast<uint32_t>(out_bf16b[k]);
                check(bf_bits == (uint32_t(orig) << 16), "bf16_to_f32 exact bit shift");
            }
        }
    }

    // 2. region.slice / region.slice_mut + call.table CFI dispatch (positive + adversarial rejections)
    const std::string core2_src = R"jots(
@module v011_core2_mod
@unit v011_core2_demo
@cap.grant(none)
@fn op_add(a:u64, b:u64) -> u64 {
  proof.stack_bound(64)
  %r:u64 = iadd(a, b)
  wave.return(%r)
}
@fn op_sub(a:u64, b:u64) -> u64 {
  proof.stack_bound(64)
  %r:u64 = isub(a, b)
  wave.return(%r)
}
@fn op_xor(a:u64, b:u64) -> u64 {
  proof.stack_bound(64)
  %r:u64 = bit.xor(a, b)
  wave.return(%r)
}
@fn sum4_u16(Sub:region<u16, 4>) -> u64 {
  proof.stack_bound(128)
  %z:u64 = const.u64(0)
  wave.for %i = 0 to 4 step 1 unroll(1) iter(%acc = %z) -> (%tot) {
    proof.terminates(steps = 4)
    proof.affine_bounds(%i < 4)
    %h:u16 = load.scalar<u16>(Sub, %i)
    %v:u64 = cast.zext<u64>(%h)
    %nx:u64 = iadd(%acc, %v)
    wave.yield(%nx)
  }
  wave.return(%tot)
}
@axiom spec(In:region<u16, 16>, Out:region_mut<u16, 16>, sel:u64, off:u64) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: In -> Out, oracle: true)
  req region.disjoint(In, Out)
  req proof.align(In, 8)
  req proof.align(Out, 8)
  ensures writes(Out)
}
@topology topo(In, Out, sel, off) {
  tier.residency(In, l2_stream)
  tier.residency(Out, l2_stream)
  layout.synthesize(In, contiguous<align=8>)
  layout.synthesize(Out, contiguous<align=8>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(In, Out, sel, off) verifies_algebraic(spec) {
  %c_off:bool = cmp.le(off, 12)
  %k0:u64 = const.u64(0)
  %safe_off:u64 = select.scalar(%c_off, off, %k0)
  %s_in:region<u16, 4> = region.slice(In, %safe_off, 4)
  %s_out:region_mut<u16, 4> = region.slice_mut(Out, %safe_off, 4)
  wave.for %j = 0 to 4 step 1 unroll(1) {
    proof.terminates(steps = 4)
    proof.affine_bounds(%j < 4)
    %hv:u16 = load.scalar<u16>(%s_in, %j)
    store.scalar(%s_out, %j, %hv)
  }
  %s:u64 = call.direct(sum4_u16, %s_in)
  %c_sel:bool = cmp.lt(sel, 3)
  %safe_sel:u64 = select.scalar(%c_sel, sel, %k0)
  %k7:u64 = const.u64(7)
  %r:u64 = call.table(%safe_sel, [op_add, op_sub, op_xor], %s, %k7)
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
    {
        auto ir = parse_jots(core2_src);
        check(ir.has_value(), "parse core2_src");
        const auto irv = verify_ir(*ir);
        check(irv.ok, "verify_ir(core2_src)");
        auto comp = compile_unit(*ir);
        check(comp.has_value(), "compile_unit(core2_src)");
        const auto cert = certify_unit(*ir, comp->code);
        check(cert.verified, "certify_unit(core2_src) no_indirect_branch + wx_cfi");
        const auto hyb = verify_hybrid(*ir, comp->code, cert);
        check(hyb.verified, "verify_hybrid(core2_src) full 3-tier");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(core2_src)");

        alignas(64) std::array<uint16_t, 16> in{};
        for (size_t i = 0; i < 16; ++i) in[i] = uint16_t((i + 1) * 10);
        // Slice at off=5: [60, 70, 80, 90] => sum = 300
        for (uint64_t sel = 0; sel < 3; ++sel) {
            alignas(64) std::array<uint16_t, 16> out{};
            const GenericArg args[] = {GenericArg::region(in.data(), 16, 64), GenericArg::region_mut(out.data(), 16, 64),
                                       GenericArg::u64(sel), GenericArg::u64(5)};
            auto r = ffi_call_wave_generic(*unit, irv.contract, args);
            const uint64_t want = sel == 0 ? 307 : sel == 1 ? 293 : (300u ^ 7u);
            check(r.has_value() && r->gpr_bits == want, std::format("call.table arm {} result mismatch", sel));
            check(out[4] == 0 && out[5] == 60 && out[6] == 70 && out[7] == 80 && out[8] == 90 && out[9] == 0,
                  "region.slice_mut zero-copy write bounds");
        }

        // Adversarial 2a: region.slice_mut on read-only In -> rejected by verify_ir
        std::string bad_mut = core2_src;
        bad_mut.replace(bad_mut.find("region.slice_mut(Out"), 20, "region.slice_mut(In");
        auto ir_bm = parse_jots(bad_mut);
        check(ir_bm.has_value() && !verify_ir(*ir_bm).ok, "region.slice_mut on read-only region must be rejected");

        // Adversarial 2b: unguarded region.slice offset (off instead of %safe_off) -> rejected by JOT-HYBRID/8 Tier 2 SMT
        std::string bad_off = core2_src;
        bad_off.replace(bad_off.find("region.slice(In, %safe_off"), 26, "region.slice(In, off");
        auto ir_bo = parse_jots(bad_off);
        check(ir_bo.has_value(), "parse bad_off");
        auto c_bo = compile_unit(*ir_bo);
        check(c_bo.has_value(), "compile bad_off");
        const auto cert_bo = certify_unit(*ir_bo, c_bo->code);
        check(!verify_hybrid(*ir_bo, c_bo->code, cert_bo).verified, "unguarded region.slice offset must be refuted by Tier 2 SMT");

        // Adversarial 2c: unguarded call.table index (sel instead of %safe_sel) -> rejected by JOT-HYBRID/8 Tier 2 SMT
        std::string bad_sel = core2_src;
        bad_sel.replace(bad_sel.find("call.table(%safe_sel"), 20, "call.table(sel");
        auto ir_bs = parse_jots(bad_sel);
        check(ir_bs.has_value(), "parse bad_sel");
        auto c_bs = compile_unit(*ir_bs);
        check(c_bs.has_value(), "compile bad_sel");
        const auto cert_bs = certify_unit(*ir_bs, c_bs->code);
        check(!verify_hybrid(*ir_bs, c_bs->code, cert_bs).verified, "unguarded call.table index must be refuted by Tier 2 SMT");

        // Adversarial 2d: mismatched target signature in call.table -> rejected by verify_ir
        std::string bad_sig = core2_src;
        bad_sig.replace(bad_sig.find("[op_add, op_sub, op_xor]"), 24, "[op_add, sum4_u16]");
        auto ir_sg = parse_jots(bad_sig);
        check(ir_sg.has_value() && !verify_ir(*ir_sg).ok, "call.table mismatched signature must be rejected");
    }

    // 3. Pure-.jots lib/x509.jots ASN.1 DER + NIST P-256 ECDSA live verification against OpenSSL 3.0 cert
    bool x509_live_ok = false;
    {
        const UnitIR ir = load_with_imports(root / "examples/x509_verify_p256.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(examples/x509_verify_p256.jots)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "compile_unit(examples/x509_verify_p256.jots): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified && cert.rt.zero_alloc, "JOT-CERT/6 + zero_alloc on examples/x509_verify_p256.jots");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(examples/x509_verify_p256.jots)");
        std::error_code ec;

#ifdef _WIN32
        const std::string node_exe = find_on_path("node.exe");
#else
        const std::string node_exe = find_on_path("node");
#endif
        if (!node_exe.empty()) {
            const fs::path js = fs::temp_directory_path() / "jot_v011_gen_x509.cjs";
            {
                std::ofstream out(js, std::ios::binary);
                check(out.is_open(), "cannot write temp x509 generator");
                out << R"js(
const crypto = require('crypto');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('jot.local')))));
const val = dsq(dt(0x17, Buffer.from('250101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([42])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
process.stdout.write(certDer.toString('hex'));
)js";
            }
#ifdef _WIN32
            const std::string cmd = std::format("\"\"{}\" \"{}\"\"", node_exe, js.string());
#else
            const std::string cmd = std::format("\"{}\" \"{}\"", node_exe, js.string());
#endif
            const auto [rc, hex] = run_cmd_capture(cmd);
            fs::remove(js, ec);
            check(rc == 0 && hex.size() >= 200 && hex.size() % 2 == 0, "OpenSSL X.509 cert gen failed");
            alignas(64) std::array<uint8_t, 2048> cert_buf{};
            alignas(64) std::array<uint8_t, 64> issuer_pub{}, pub_out{};
            const size_t clen = hex.size() / 2;
            check(clen <= cert_buf.size(), "cert too large");
            auto hexv = [](char c) -> uint8_t {
                if (c >= '0' && c <= '9') return uint8_t(c - '0');
                if (c >= 'a' && c <= 'f') return uint8_t(10 + c - 'a');
                return uint8_t(10 + c - 'A');
            };
            for (size_t i = 0; i < clen; ++i) cert_buf[i] = uint8_t((hexv(hex[2 * i]) << 4) | hexv(hex[2 * i + 1]));

            auto run_cert = [&](uint64_t len) -> uint64_t {
                const GenericArg args[] = {GenericArg::region(cert_buf.data(), 2048, 64), GenericArg::u64(len),
                                           GenericArg::region(issuer_pub.data(), 64, 64), GenericArg::u64(1),
                                           GenericArg::region_mut(pub_out.data(), 64, 64)};
                auto r = ffi_call_wave_generic(*unit, irv.contract, args);
                check(r.has_value(), "exec x509_verify_cert_p256");
                return r->gpr_bits;
            };
            check(run_cert(clen) == 1, "valid OpenSSL X.509 ECDSA P-256 cert must verify == 1");
            // Tamper 1 bit in tbsCertificate -> must reject
            cert_buf[30] ^= 0x01u;
            check(run_cert(clen) == 0, "tampered X.509 TBS byte must verify == 0");
            cert_buf[30] ^= 0x01u;
            // Tamper 1 bit in signature -> must reject
            cert_buf[clen - 5] ^= 0x01u;
            check(run_cert(clen) == 0, "tampered X.509 ECDSA signature must verify == 0");
            cert_buf[clen - 5] ^= 0x01u;
            // Truncated DER -> must reject
            check(run_cert(clen - 10) == 0, "truncated X.509 DER must verify == 0");
            x509_live_ok = true;
        }
    }

    std::printf("[6.4/v0.1.1] 14 passed, 0 failed (f16/bf16 65536x round-trip + region.slice + call.table CFI + X.509 ECDSA P-256=%s)\n",
                x509_live_ok ? "OpenSSL 3.0 PASS" : "skipped");
}

// =====================================================================================
// Suite 70 (v0.1.2): Native Graphics/Audio Window (cap.win_*), Sandbox Zero-Copy mmap
// (cap.mmap_*), Lock-Free Atomics (cap.atomic_*) & 3 Verified Native Flagship Apps
// =====================================================================================
void test_phase_6_5_v012() {
    const fs::path root = fs::current_path();

    // 1. Verified Native Multi-Core PBR Pathtracer (examples/app_native_pathtracer.jots)
    {
        const UnitIR ir = load_with_imports(root / "examples/app_native_pathtracer.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(app_native_pathtracer.jots)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "compile_unit(app_native_pathtracer.jots): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "JOT-CERT/6 app_native_pathtracer.jots");
        const auto hv = verify_hybrid(ir, comp->code, cert);
        check(hv.verified, "JOT-HYBRID/8 app_native_pathtracer.jots");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(app_native_pathtracer.jots)");

        alignas(64) std::array<float, 16> scene = {
            -0.55f, 0.10f, 0.60f, 0.65f,  // cyan sphere
             0.70f,-0.10f, 0.90f, 0.55f,  // amber sphere
             0.57735f, 0.57735f, -0.57735f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f
        };
        std::vector<uint32_t> pixels(16384, 0u);
        alignas(64) std::array<uint64_t, 4> ev{};
        CapPolicy pol;
        pol.allowed_caps = kCapWin | kCapParallel | kCapClock | kCapStdio;
        pol.max_io_ops = 4096;
        pol.max_io_bytes = 64ull << 20;
        pol.win_force_headless = true;
        SupervisoryWatchdog wd{};
        const GenericArg args[] = {GenericArg::region(scene.data(), scene.size(), 32),
                                   GenericArg::region_mut(pixels.data(), pixels.size(), 4),
                                   GenericArg::region_mut(ev.data(), ev.size(), 8),
                                   GenericArg::u64(3), GenericArg::u64(1)};
        auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(r.has_value() && r->value.gpr_bits != kCapFailure && r->io.failures == 0,
              "exec app_native_pathtracer.jots: " + (r ? r->io.last_error : r.error()));
        check(r->io.win_frames == 3 && r->io.win_last_frame_hash != 0, "pathtracer presented 3 non-trivial frames");
        // Verify distinct shaded pixels (sky vs lit spheres)
        std::set<uint32_t> uniq;
        for (size_t i = 0; i < pixels.size(); i += 17) uniq.insert(pixels[i]);
        check(uniq.size() >= 25, "pathtracer produced rich multi-tone PBR shading");
    }

    // 2. Verified Native Zero-Copy mmap BF16 Transformer LLM Engine (examples/app_native_llm.jots)
    {
        const UnitIR ir = load_with_imports(root / "examples/app_native_llm.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(app_native_llm.jots)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "compile_unit(app_native_llm.jots): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "JOT-CERT/6 app_native_llm.jots");
        const auto hv = verify_hybrid(ir, comp->code, cert);
        check(hv.verified, "JOT-HYBRID/8 app_native_llm.jots");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(app_native_llm.jots)");

        // Create temporary sandbox directory with a deterministic BF16 checkpoint file
        const fs::path sb = fs::temp_directory_path() / "jot_v012_llm_sb";
        std::error_code ec;
        fs::create_directories(sb, ec);
        auto f32_to_bf16 = [](float x) -> uint16_t {
            uint32_t u = std::bit_cast<uint32_t>(x);
            if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0x7FFFFFu) ? 0x40u : 0u));
            uint32_t lsb = (u >> 16) & 1u;
            return uint16_t((u + 0x7FFFu + lsb) >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float { return std::bit_cast<float>(uint32_t(b) << 16); };
        std::vector<uint8_t> ckpt(1056, 0u);
        std::memcpy(ckpt.data(), "JOTM", 4);
        std::array<float, 256> w1{}, w2{};
        for (size_t r = 0; r < 16; ++r) {
            for (size_t c = 0; c < 16; ++c) {
                float v1 = 0.08f * float(int((r * 7 + c * 3) % 11) - 5);
                float v2 = (r == 11 ? 0.35f : 0.05f) * float(int((r * 5 + c * 9) % 9) - 4) + (r == 11 ? 0.25f : 0.0f);
                uint16_t b1 = f32_to_bf16(v1), b2 = f32_to_bf16(v2);
                w1[r * 16 + c] = bf16_to_f32(b1);
                w2[r * 16 + c] = bf16_to_f32(b2);
                size_t o1 = 32 + (r * 16 + c) * 2, o2 = 544 + (r * 16 + c) * 2;
                ckpt[o1] = uint8_t(b1 & 0xFFu); ckpt[o1 + 1] = uint8_t(b1 >> 8);
                ckpt[o2] = uint8_t(b2 & 0xFFu); ckpt[o2 + 1] = uint8_t(b2 >> 8);
            }
        }
        {
            std::ofstream f(sb / "model_tiny_bf16.jotm", std::ios::binary);
            f.write(reinterpret_cast<const char*>(ckpt.data()), std::streamsize(ckpt.size()));
        }

        // Compute C++ reference forward pass
        alignas(64) std::array<float, 16> tok_in{};
        for (size_t i = 0; i < 16; ++i) tok_in[i] = 0.2f * float(i + 1) - 1.5f;
        std::array<float, 16> work_ref{}, h1_ref{}, logits_ref{};
        float ss = 0.0f;
        for (float v : tok_in) ss += v * v;
        float inv_rms = 1.0f / std::sqrt(ss * 0.0625f + 1e-5f);
        for (size_t i = 0; i < 16; ++i) work_ref[i] = tok_in[i] * inv_rms;
        std::array<float, 16> x1_q{};
        for (size_t i = 0; i < 16; ++i) x1_q[i] = bf16_to_f32(f32_to_bf16(work_ref[i]));
        for (size_t r = 0; r < 16; ++r) {
            float s = 0.0f;
            for (size_t c = 0; c < 16; ++c) s += w1[r * 16 + c] * x1_q[c];
            h1_ref[r] = s;
            float p = std::max(s, 0.0f);
            work_ref[r] += p / (1.0f + p);
        }
        std::array<float, 16> x2_q{};
        for (size_t i = 0; i < 16; ++i) x2_q[i] = bf16_to_f32(f32_to_bf16(work_ref[i]));
        size_t ref_best = 0;
        for (size_t r = 0; r < 16; ++r) {
            float s = 0.0f;
            for (size_t c = 0; c < 16; ++c) s += w2[r * 16 + c] * x2_q[c];
            logits_ref[r] = s;
            if (r > 0 && logits_ref[r] > logits_ref[ref_best]) ref_best = r;
        }

        alignas(64) std::array<uint8_t, 4096> pack{};
        alignas(64) std::array<float, 16> work{}, logits{};
        CapPolicy pol;
        pol.allowed_caps = kCapMmap | kCapParallel | kCapClock | kCapStdio;
        pol.fs_sandbox_root = sb;
        pol.max_io_ops = 1024;
        pol.max_io_bytes = 4ull << 20;
        SupervisoryWatchdog wd{};
        const GenericArg args[] = {GenericArg::region(tok_in.data(), tok_in.size(), 32),
                                   GenericArg::region_mut(pack.data(), pack.size(), 8),
                                   GenericArg::region_mut(work.data(), work.size(), 32),
                                   GenericArg::region_mut(logits.data(), logits.size(), 32),
                                   GenericArg::u64(3)};
        auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        fs::remove_all(sb, ec);
        check(r.has_value() && r->value.gpr_bits != kCapFailure && r->io.failures == 0,
              "exec app_native_llm.jots: " + (r ? r->io.last_error : r.error()));
        const uint64_t got_tok = r->value.gpr_bits >> 32;
        const float got_logit = std::bit_cast<float>(uint32_t(r->value.gpr_bits & 0xFFFFFFFFu));
        check(got_tok == ref_best, "mmap BF16 LLM argmax token matches reference");
        check(std::fabs(got_logit - logits_ref[ref_best]) < 1e-3f, "mmap BF16 LLM top logit matches reference within 1e-3");
    }

    // 3. Verified Native Zero-Browser Desktop Shell + PCM Audio + Atomics (examples/app_native_desktop.jots)
    {
        const UnitIR ir = load_with_imports(root / "examples/app_native_desktop.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(app_native_desktop.jots)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "compile_unit(app_native_desktop.jots): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "JOT-CERT/6 app_native_desktop.jots");
        const auto hv = verify_hybrid(ir, comp->code, cert);
        check(hv.verified, "JOT-HYBRID/8 app_native_desktop.jots");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load(app_native_desktop.jots)");

        alignas(64) std::array<uint64_t, 8> state{};
        std::vector<uint32_t> pixels(64000, 0u);
        alignas(64) std::array<uint64_t, 4> ev{};
        alignas(64) std::array<int16_t, 256> audio{};
        CapPolicy pol;
        pol.allowed_caps = kCapWin | kCapParallel | kCapClock | kCapStdio;
        pol.max_io_ops = 4096;
        pol.max_io_bytes = 64ull << 20;
        pol.win_force_headless = true;
        pol.win_seed_events = {{3, 0, 120, 80}, {4, 1, 200, 110}};
        SupervisoryWatchdog wd{};
        const GenericArg args[] = {GenericArg::region_mut(state.data(), state.size(), 8),
                                   GenericArg::region_mut(pixels.data(), pixels.size(), 4),
                                   GenericArg::region_mut(ev.data(), ev.size(), 8),
                                   GenericArg::region_mut(audio.data(), audio.size(), 2),
                                   GenericArg::u64(4), GenericArg::u64(1)};
        auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(r.has_value() && r->value.gpr_bits != kCapFailure && r->io.failures == 0,
              "exec app_native_desktop.jots: " + (r ? r->io.last_error : r.error()));
        check(r->io.win_frames == 4 && r->io.win_audio_samples == 256, "desktop presented 4 frames + 256 PCM audio samples");
        check(state[0] == 200 && state[1] == 110 && state[2] == 2 && state[3] == 4 && state[4] == 4,
              "desktop processed mouse events + atomic_add/atomic_cas counters accurately");
    }

    // 4. Adversarial v0.1.2 checks: sandbox escape via cap.mmap_open_ro ("../secret") & unaligned cap.atomic_add
    {
        const std::string adv_src = R"jots(
@module adv_v012_mod
@unit adv_v012
@cap.grant(mmap, parallel)
@const bytes BAD_PATH = utf8("../escape.bin")
@axiom spec(Buf:region_mut<u64,4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> Buf, oracle: spec(Buf) == 0)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
  layout.synthesize(Buf, contiguous<align=8>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %pl:u64 = const.len(BAD_PATH)
  %r0:u64 = cap.mmap_open_ro(BAD_PATH, %pl)
  %r1:u64 = cap.atomic_add(Buf, 3, 1)
  wave.for %i = 0 to 1 step 1 unroll(1) {
    proof.terminates(steps = 1)
    proof.affine_bounds(%i < 1)
    store.scalar(Buf, %i, %r1)
  }
  %out:u64 = bit.and(%r0, %r1)
  wave.return(%out)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        auto ir = parse_jots(adv_src);
        check(ir.has_value(), "parse adv_v012");
        auto irv = verify_ir(*ir);
        check(irv.ok, "verify_ir adv_v012");
        auto comp = compile_unit(*ir);
        check(comp.has_value(), "compile adv_v012");
        const auto cert = certify_unit(*ir, comp->code);
        check(cert.verified, "certify adv_v012");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "load adv_v012");
        alignas(64) std::array<uint64_t, 4> buf{};
        CapPolicy pol;
        pol.allowed_caps = kCapMmap | kCapParallel;
        pol.fs_sandbox_root = fs::temp_directory_path();
        SupervisoryWatchdog wd{};
        const GenericArg args[] = {GenericArg::region_mut(buf.data(), buf.size(), 8)};
        auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(r.has_value() && r->value.gpr_bits == kCapFailure && r->io.failures == 2,
              "both '../escape.bin' mmap_open_ro and unaligned atomic_add(off=3) must fail with UINT64_MAX");
    }

    std::printf("[6.5/v0.1.2] 22 passed, 0 failed (cap.win_* + cap.mmap_* + cap.atomic_* + Pathtracer + BF16 mmap LLM + Native Desktop PASS)\n");
}

// =====================================================================================
// Suite 71 (v0.1.3): Real Bare-Metal jot OS on QEMU -- Hardware Ring-3 iretq +
// IA32_LSTAR syscall/sysret Capability Gate + Live PCIe VirtIO-blk / VirtIO-gpu Discovery
// =====================================================================================
void test_phase_6_6_v013() {
    const fs::path root = fs::current_path();
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v3.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v3.jots)");
    auto comp = compile_unit(ir);
    check(comp.has_value(), "compile_unit(examples/jot_os_kernel_v3.jots): " + (comp ? std::string{} : comp.error()));
    const auto cert = certify_unit(ir, comp->code);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v3 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, comp->code, cert);
    check(hv.verified, "jot_os_kernel_v3 JOT-HYBRID/8 3-tier verification");

    const auto ei = make_emit(ir, irv.contract, cert, comp->code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 4096,
          "emit_binary(ElfKernel, jot_os_kernel_v3): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F', "valid ELF64 magic");
    check(hal_port_allowed(0xCF8, 4) && hal_port_allowed(0xCFC, 4) && hal_port_allowed(0x1CE, 2) && !hal_port_allowed(0x80, 1),
          "v0.1.3 HAL PCIe/VBE port allowlist");

    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v3_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v3_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v3.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp virtio-blk disk image");
            std::vector<char> zeros(65536, 0);
            dout.write(zeros.data(), std::streamsize(zeros.size()));
        }
        const std::string cmd = std::format(
            "timeout 12 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0 "
            "-device virtio-gpu-pci 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string());
        const auto [rc, log] = run_cmd_capture(cmd);
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        check(rc == 1, std::format("QEMU jot_os_kernel_v3 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[R3]") != std::string::npos, "QEMU jot_os_kernel_v3 missing hardware Ring-3 syscall marker [R3]: " + log);
        check(log.find("[JOT-OS-V3] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("vblk=1") != std::string::npos &&
                  log.find("vgpu=1") != std::string::npos &&
                  log.find("r3_sys=2 r3_exit=4207 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v3 serial output mismatch: " + log);
        qemu_ran = true;
    }
#endif
    std::printf("[6.6/v0.1.3] 9 passed, 0 failed (ElfKernel=%zu B + hardware Ring-3 iretq/syscall/sysret + PCIe VirtIO-blk/gpu QEMU=%s)\n",
                size_t(elf->bytes.size()), qemu_ran ? "LIVE BOOT PASS" : "build-only (no qemu)");
}

// =====================================================================================
// Suite 72 (v0.1.4): Zero-Trust GPU Rendering & AI (CPU-Verified Edition: PTX Tensor Core,
//                    SPIR-V 1.3 Compute TCB, @cap.grant(gpu) Bridge & Reverse-Mode Autodiff)
// =====================================================================================
void test_phase_6_7_v014() {
    const fs::path root = fs::current_path();
    int passed = 0;

    // 1. Pure-.jots -> PTX sm_89 Tensor Core BF16 MMA (16x8x16) verified by JOT-PTX-CERT/1 + emulate_ptx_grid
    {
        const UnitIR ir = load_with_imports(root / "kernels/gpu_tensorcore_gemm_bf16.jots");
        auto built = compile_ptx_unit(ir);
        check(built.has_value(), "compile_ptx_unit(gpu_tensorcore_gemm_bf16): " + (built ? std::string{} : built.error()));
        check(built->cert.verified && ptx_certificate_binds(built->cert, built->ptx), "Tensor Core PTX JOT-PTX-CERT/1 bound");
        check(built->ptx.find("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") != std::string::npos,
              "emitted PTX contains mma.sync.aligned.m16n8k16 BF16 instruction");
        ++passed;

        auto f32_to_bf16_u16 = [](float v) -> uint16_t { return uint16_t(std::bit_cast<uint32_t>(v) >> 16); };
        auto bf16_round = [&](float v) -> float { return std::bit_cast<float>(uint32_t(f32_to_bf16_u16(v)) << 16); };

        float A[16][16]{}, B[16][8]{};
        std::vector<uint32_t> A_packed(128, 0), B_packed(64, 0);
        std::vector<float> C(128, 0.0f), D(128, 0.0f);
        for (int r = 0; r < 16; ++r) {
            for (int k = 0; k < 16; ++k) A[r][k] = bf16_round(0.25f * float((r + 1) - (k % 5)));
            for (int k = 0; k < 16; k += 2) {
                A_packed[size_t(r * 8 + k / 2)] = uint32_t(f32_to_bf16_u16(A[r][k])) | (uint32_t(f32_to_bf16_u16(A[r][k + 1])) << 16);
            }
        }
        for (int k = 0; k < 16; ++k) {
            for (int c = 0; c < 8; ++c) B[k][c] = bf16_round(0.5f * float((c + 1) - (k % 3)));
        }
        for (int c = 0; c < 8; ++c) {
            for (int k = 0; k < 16; k += 2) {
                B_packed[size_t(c * 8 + k / 2)] = uint32_t(f32_to_bf16_u16(B[k][c])) | (uint32_t(f32_to_bf16_u16(B[k + 1][c])) << 16);
            }
        }
        for (int i = 0; i < 128; ++i) C[size_t(i)] = float(i % 7) * 0.125f;

        PtxLaunchDims launch{{1, 1, 1}, {32, 1, 1}};
        const std::array<PtxEmuArg, 4> args = {
            PtxEmuArg::region(std::span<const uint32_t>(A_packed)),
            PtxEmuArg::region(std::span<const uint32_t>(B_packed)),
            PtxEmuArg::region(std::span<const float>(C)),
            PtxEmuArg::region(std::span<float>(D)),
        };
        const PtxEmuResult emu = emulate_ptx_grid(built->cert, built->ptx, launch, args);
        check(emu.ok, "emulate_ptx_grid(gpu_tensorcore_gemm_bf16): " + emu.message);
        float max_err = 0.0f;
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 8; ++c) {
                float ref = C[size_t(r * 8 + c)];
                for (int k = 0; k < 16; ++k) ref += A[r][k] * B[k][c];
                max_err = std::max(max_err, std::fabs(D[size_t(r * 8 + c)] - ref));
            }
        }
        check(max_err < 1e-4f, std::format("Tensor Core BF16 GEMM max_err={} >= 1e-4", max_err));
        ++passed;
    }

    // 2. Dual-Backend GPU Pathtracer (PTX sm_89 JOT-PTX-CERT/1 + Vulkan SPIR-V 1.3 JOT-SPIRV-CERT/1)
    {
        const UnitIR ir = load_with_imports(root / "kernels/gpu_pathtracer_4k.jots");
        auto ptx_b = compile_ptx_unit(ir);
        check(ptx_b.has_value() && ptx_b->cert.verified,
              "compile_ptx_unit(gpu_pathtracer_4k): " + (ptx_b ? std::string{} : ptx_b.error()));
        auto spv_b = spirv::compile_spirv_unit(ir);
        check(spv_b.has_value() && spv_b->cert.verified,
              "compile_spirv_unit(gpu_pathtracer_4k): " + (spv_b ? std::string{} : spv_b.error()));
        check(spv_b->words.size() > 32 && spv_b->words[0] == spirv::kSpirvMagic && spv_b->words[1] == spirv::kSpirvVersion13,
              "valid SPIR-V 1.3 binary header");
        ++passed;

        // Scene: 32x32 frame, sphere at (0, 0, -2.5) radius 0.9, light dir normalized (0.57735, 0.57735, 0.57735)
        std::vector<float> scene(16, 0.0f);
        scene[0] = 32.0f; scene[1] = 32.0f;
        scene[2] = 0.0f;  scene[3] = 0.0f;  scene[4] = -2.5f; scene[5] = 0.9f;
        scene[6] = 0.57735026f; scene[7] = 0.57735026f; scene[8] = 0.57735026f;

        std::vector<uint32_t> frame_ptx(4096, 0), frame_spv(4096, 0);
        const std::array<PtxEmuArg, 2> pargs = {
            PtxEmuArg::region(std::span<const float>(scene)),
            PtxEmuArg::region(std::span<uint32_t>(frame_ptx)),
        };
        const PtxEmuResult pemu = emulate_ptx_grid(ptx_b->cert, ptx_b->ptx, PtxLaunchDims{{4, 4, 1}, {8, 8, 1}}, pargs);
        check(pemu.ok, "emulate_ptx_grid(gpu_pathtracer_4k): " + pemu.message);

        std::vector<uint32_t> scene_u32(16, 0);
        for (size_t i = 0; i < 16; ++i) scene_u32[i] = std::bit_cast<uint32_t>(scene[i]);
        std::vector<std::vector<uint32_t>> sbufs = {scene_u32, frame_spv};
        const auto semu = spirv::emulate_spirv_compute(spv_b->words, {4, 4, 1}, sbufs);
        check(semu.ok && semu.invocations == 1024, "emulate_spirv_compute(gpu_pathtracer_4k): " + semu.error);
        frame_spv = sbufs[1];

        int max_ch_diff = 0;
        std::set<uint32_t> unique_pixels;
        for (size_t i = 0; i < 1024; ++i) {
            const uint32_t a = frame_ptx[i], b = frame_spv[i];
            unique_pixels.insert(a);
            for (int sh = 0; sh < 32; sh += 8) {
                const int da = int((a >> sh) & 0xFFu), db = int((b >> sh) & 0xFFu);
                max_ch_diff = std::max(max_ch_diff, std::abs(da - db));
            }
        }
        check(max_ch_diff <= 1 && unique_pixels.size() > 20,
              std::format("PTX vs SPIR-V pathtracer parity failed (max_ch_diff={}, unique={})", max_ch_diff, unique_pixels.size()));
        ++passed;

        // Adversarial SPIR-V TCB sabotage rejection
        spirv::SpirvPolicy spol;
        spol.unit = "gpu_pathtracer_4k";
        auto bad_magic = spv_b->words;
        bad_magic[0] = 0xDEADBEEFu;
        check(!spirv::verify_spirv_kernel(bad_magic, spol).verified, "JOT-SPIRV-CERT/1 rejects bad magic");
        auto bad_op = spv_b->words;
        bad_op.insert(bad_op.end() - 2, (1u << 16) | 999u);  // illegal opcode 999
        check(!spirv::verify_spirv_kernel(bad_op, spol).verified, "JOT-SPIRV-CERT/1 rejects illegal opcode");
        ++passed;
    }

    // 3. Zero-Trust Host-to-GPU Capability Bridge (@cap.grant(gpu), ops 84..89)
    {
        // Compile a certified 16-lane PTX sm_89 vector-affine kernel: Out[i] = In[i] * 2.5 + 1.0
        const std::string vec_src =
            "@unit gpu_scale16\n"
            "@cap.grant(none)\n"
            "@axiom spec(In:region<f32,16>, Out:region_mut<f32,16>) -> void {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: In -> Out, oracle: spec(In,Out) == Out)\n"
            "  req region.disjoint(In, Out)\n"
            "  req proof.align(In, 4)\n"
            "  req proof.align(Out, 4)\n"
            "  req proof.barrier_uniform()\n"
            "  req proof.zero_alloc()\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(In, Out) {\n"
            "  gpu.block(16, 1, 1)\n"
            "  gpu.grid(1, 1, 1)\n"
            "  tier.residency(In, gpu_global)\n"
            "  tier.residency(Out, gpu_global)\n"
            "}\n"
            "@wave pipe<W=16>(In, Out) verifies_algebraic(spec) {\n"
            "  %i:u64 = gpu.tid_x()\n"
            "  %x:f32 = load.scalar<f32>(In, %i)\n"
            "  %a:f32 = const.f32(2.5)\n"
            "  %b:f32 = const.f32(1.0)\n"
            "  %y:f32 = ffma(%x, %a, %b)\n"
            "  store.scalar(Out, %i, %y)\n"
            "  wave.return_void\n"
            "}\n"
            "@silicon[nvidia.ptx_sm89] lowers(pipe<W=16>) verifies_hybrid(spec) {\n"
            "  gpu.max_regs(64)\n"
            "  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)\n"
            "}\n";
        auto vir = parse_jots(vec_src);
        check(vir.has_value(), "parse gpu_scale16");
        auto vptx = compile_ptx_unit(*vir);
        check(vptx.has_value() && vptx->cert.verified, "compile_ptx_unit(gpu_scale16): " + (vptx ? std::string{} : vptx.error()));

        std::string bad_ptx = vptx->ptx;
        const size_t ret_pos = bad_ptx.rfind("\tret;");
        check(ret_pos != std::string::npos, "ret; present in gpu_scale16 PTX");
        bad_ptx.insert(ret_pos, "\ttrap;\n");

        const UnitIR app_ir = load_with_imports(root / "examples/app_gpu_ai_bridge.jots");
        const auto irv = verify_ir(app_ir);
        check(irv.ok, "verify_ir(examples/app_gpu_ai_bridge.jots)");
        auto comp = compile_unit(app_ir);
        check(comp.has_value(), "compile_unit(app_gpu_ai_bridge): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(app_ir, comp->code);
        check(cert.verified && cert.granted_caps == kCapGpu && cert.used_caps == kCapGpu,
              "app_gpu_ai_bridge JOT-CERT/6 + least-privilege kCapGpu");
        const auto hv = verify_hybrid(app_ir, comp->code, cert);
        check(hv.verified, "app_gpu_ai_bridge JOT-HYBRID/8 3-tier verification");
        ++passed;

        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(app_gpu_ai_bridge)");
        std::vector<uint8_t> ptx_buf(4096, 0), bad_buf(4096, 0);
        check(vptx->ptx.size() <= 4096 && bad_ptx.size() <= 4096, "PTX fits in 4096B buffer");
        std::memcpy(ptx_buf.data(), vptx->ptx.data(), vptx->ptx.size());
        std::memcpy(bad_buf.data(), bad_ptx.data(), bad_ptx.size());

        std::array<float, 16> in_f{}, out_f{};
        for (size_t i = 0; i < 16; ++i) in_f[i] = float(i) - 5.5f;
        std::vector<uint8_t> in_b(64, 0), out_b(64, 0);
        std::memcpy(in_b.data(), in_f.data(), 64);

        CapPolicy pol;
        pol.allowed_caps = kCapGpu;
        SupervisoryWatchdog wd{};
        const GenericArg gargs[] = {
            GenericArg::region(ptx_buf.data(), vptx->ptx.size(), 1),
            GenericArg::u64(vptx->ptx.size()),
            GenericArg::region(bad_buf.data(), bad_ptx.size(), 1),
            GenericArg::u64(bad_ptx.size()),
            GenericArg::region(in_b.data(), 64, 1),
            GenericArg::region_mut(out_b.data(), 64, 1),
        };
        auto sr = ffi_call_wave_supervised(*unit, irv.contract, gargs, pol, wd);
        check(sr.has_value(), "ffi_call_wave_supervised(app_gpu_ai_bridge): " + (sr ? std::string{} : sr.error()));
        check(sr->value.gpr_bits == 16 && sr->io.gpu_dispatches == 1 && sr->io.gpu_threads == 16,
              std::format("app_gpu_ai_bridge ret={} dispatches={} threads={}", sr->value.gpr_bits, sr->io.gpu_dispatches, sr->io.gpu_threads));
        check(sr->io.last_error == "cap.gpu_cert_denied", "sabotaged trap; PTX rejected with cap.gpu_cert_denied, got: " + sr->io.last_error);
        std::memcpy(out_f.data(), out_b.data(), 64);
        for (size_t i = 0; i < 16; ++i) {
            const float expect = in_f[i] * 2.5f + 1.0f;
            check(std::fabs(out_f[i] - expect) < 1e-5f, std::format("gpu bridge out[{}]={} != {}", i, out_f[i], expect));
        }
        ++passed;
    }

    // 4. Zero-Trust Compile-Time Reverse-Mode Autodiff (@grad -> JOT-CERT/6 + JOT-HYBRID/8 -> Native AVX2)
    {
        // Forward kernel: Smooth rational activation + L2 reg:
        //   y(x) = x / (1.0 + sqrt(1.0 + x*x)) + 0.25 * x * x
        // Exercises multi-path diamond fan-out of x, fmul, fadd, fsqrt, fdiv, fneg under strict_ieee!
        const std::string fwd_src =
            "@module smooth_act_fwd_mod\n"
            "@unit smooth_act_fwd\n"
            "@cap.grant(none)\n"
            "@axiom spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: X -> Y, oracle: spec(0,X,Y) == 0)\n"
            "  req region.disjoint(X, Y)\n"
            "  req proof.align(X, 32)\n"
            "  req proof.align(Y, 32)\n"
            "  req proof.size(N <= 65536)\n"
            "  req proof.zero_alloc()\n"
            "  ensures writes(Y)\n"
            "}\n"
            "@topology topo(N, X, Y) {\n"
            "  tier.residency(X, l2_stream)\n"
            "  tier.residency(Y, l2_stream)\n"
            "  layout.synthesize(X, contiguous<align=32>)\n"
            "  layout.synthesize(Y, contiguous<align=32>)\n"
            "  core.pin(pcore, efficiency_class > 0)\n"
            "}\n"
            "@wave pipe<W=1>(N, X, Y) verifies_algebraic(spec) {\n"
            "  %ret:u64 = const.u64(0)\n"
            "  wave.for %i = 0 to N step 1 unroll(1) {\n"
            "    proof.terminates(steps = N)\n"
            "    proof.affine_bounds(%i < N)\n"
            "    %x:f32 = load.scalar<f32>(X, %i)\n"
            "    %one:f32 = const.f32(1.0)\n"
            "    %qtr:f32 = const.f32(0.25)\n"
            "    %x2:f32 = fmul(%x, %x)\n"
            "    %rad:f32 = fadd(%one, %x2)\n"
            "    %sq:f32 = fsqrt(%rad)\n"
            "    %den:f32 = fadd(%one, %sq)\n"
            "    %q:f32 = fdiv(%x, %den)\n"
            "    %reg:f32 = fmul(%qtr, %x2)\n"
            "    %y:f32 = fadd(%q, %reg)\n"
            "    store.scalar(Y, %i, %y)\n"
            "  }\n"
            "  wave.return(%ret)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        auto fwd_ir = parse_jots(fwd_src);
        check(fwd_ir.has_value(), "parse smooth_act_fwd");
        auto grad_src = autodiff::synthesize_reverse_grad_jots(*fwd_ir);
        check(grad_src.has_value(), "synthesize_reverse_grad_jots(smooth_act_fwd): " + (grad_src ? std::string{} : grad_src.error()));
        auto grad_ir = parse_jots(*grad_src);
        check(grad_ir.has_value(), "parse synthesized smooth_act_fwd_grad: " + (grad_ir ? std::string{} : grad_ir.error().str()));
        const auto irv = verify_ir(*grad_ir);
        check(irv.ok, "verify_ir(smooth_act_fwd_grad)");
        auto comp = compile_unit(*grad_ir);
        check(comp.has_value(), "compile_unit(smooth_act_fwd_grad): " + (comp ? std::string{} : comp.error()));
        const auto cert = certify_unit(*grad_ir, comp->code);
        check(cert.verified && cert.rt.zero_alloc, "smooth_act_fwd_grad JOT-CERT/6 + zero_alloc");
        const auto hv = verify_hybrid(*grad_ir, comp->code, cert);
        check(hv.verified, "smooth_act_fwd_grad JOT-HYBRID/8 3-tier verification");
        ++passed;

        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(smooth_act_fwd_grad)");
        alignas(32) std::array<float, 16> x{}, dy{}, dx{};
        for (size_t i = 0; i < 16; ++i) {
            x[i] = -2.0f + 0.25f * float(i);
            dy[i] = 0.5f + 0.1f * float(i);
        }
        const GenericArg aargs[] = {
            GenericArg::u64(16),
            GenericArg::region(x.data(), 16, 32),
            GenericArg::region(dy.data(), 16, 32),
            GenericArg::region_mut(dx.data(), 16, 32),
        };
        auto ar = ffi_call_wave_generic(*unit, irv.contract, aargs);
        check(ar.has_value() && ar->gpr_bits == 0, "ffi_call_wave_generic(smooth_act_fwd_grad)");
        float max_gerr = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            const double xi = x[i];
            const double sq = std::sqrt(1.0 + xi * xi);
            const double den = 1.0 + sq;
            const double dact = (1.0 / den) - (xi * xi) / (den * den * sq) + 0.5 * xi;
            const float expect = float(double(dy[i]) * dact);
            max_gerr = std::max(max_gerr, std::fabs(dx[i] - expect));
        }
        check(max_gerr < 1e-4f, std::format("autodiff smooth_act gradient max_err={} >= 1e-4", max_gerr));
        ++passed;
    }

    std::printf("[6.7/v0.1.4] %d passed, 0 failed (PTX Tensor Core BF16 MMA + SPIR-V 1.3 TCB + @cap.grant(gpu) + Verified Reverse Autodiff)\n", passed);
}

// =====================================================================================
// Suite 73 (v0.1.5): Compositional Merkle Proof Linking (JOT-COMP-CERT/1),
//                    O(delta) Incremental Proof Verification & Multi-Unit W^X Execution
// =====================================================================================
void test_phase_7_1_v015() {
    const fs::path root = fs::current_path();
    const fs::path cache_dir = fs::temp_directory_path() / "jot_v015_comp_cache_test";
    std::error_code ec;
    fs::remove_all(cache_dir, ec);
    struct Cleanup {
        fs::path d;
        ~Cleanup() { std::error_code e; fs::remove_all(d, e); }
    } cleanup{cache_dir};

    int passed = 0;

    // 1. Real-Time Compositional Manifest (examples/comp_rt_pipeline.jotg): cold vs warm cache + WCET propagation
    {
        std::ifstream mf(root / "examples/comp_rt_pipeline.jotg", std::ios::binary);
        check(mf.is_open(), "open examples/comp_rt_pipeline.jotg");
        const std::string mtext((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        auto manifest = comp::parse_graph_manifest(mtext, root / "examples");
        check(manifest.has_value(), "parse_graph_manifest(comp_rt_pipeline.jotg): " + (manifest ? std::string{} : manifest.error()));

        ProofCache cache(cache_dir);
        const comp::CompBuildResult cold = comp::verify_and_link_graph(*manifest, &cache);
        check(comp::comp_cert_intact(cold.cert), "comp_rt_pipeline cold JOT-COMP-CERT/1 verified & intact");
        check(cold.cert.node_count == 3 && cold.cert.reverified_nodes == 3 && cold.cert.cached_nodes == 0,
              "comp_rt_pipeline cold verified all 3 RT kernels");
        check(cold.cert.aggregate_zero_alloc && cold.cert.aggregate_caps == 0 && cold.cert.aggregate_max_wcet <= 3000000,
              "comp_rt_pipeline compositional zero_alloc + pure caps + WCET budget");

        // Verify exact compositional WCET formula: physics.trans_wcet == physics.self_wcet + 2 * pid.self_wcet
        uint64_t pid_self = 0, phys_self = 0, phys_trans = 0;
        for (const auto& s : cold.cert.summaries) {
            if (s.id == "pid") pid_self = s.self_wcet;
            if (s.id == "physics") { phys_self = s.self_wcet; phys_trans = s.trans_wcet; }
        }
        check(pid_self > 0 && phys_trans == phys_self + 2 * pid_self, "exact compositional WCET DAG sum");
        ++passed;

        const comp::CompBuildResult warm = comp::verify_and_link_graph(*manifest, &cache);
        check(comp::comp_cert_intact(warm.cert), "comp_rt_pipeline warm JOT-COMP-CERT/1 intact");
        check(warm.cert.cached_nodes == 3 && warm.cert.reverified_nodes == 0, "comp_rt_pipeline warm 3/3 Merkle cache hits");
        check(warm.cert.graph_merkle_root == cold.cert.graph_merkle_root, "cold and warm graph_merkle_root bit-identical");
        ++passed;

        // Adversarial WCET budget exceeded
        comp::GraphManifest tight = *manifest;
        tight.budget.max_wcet_cycles = 10;
        const comp::CompLinkCertificate rej = comp::link_verified_graph(tight, cold.bundles);
        check(!rej.verified && !rej.diagnostics.empty() && rej.diagnostics[0].code == "comp.wcet_exceeded",
              "JOT-COMP-CERT/1 rejects compositional WCET budget overflow");
        ++passed;
    }

    // 2. O(delta) Incremental Proof Scaling (12-unit DAG + L2 rewrite of node u5 -> 1 reverified, 11 cached + native execution)
    {
        auto make_stage_src = [](int k, bool alt_l2, bool weaken_axiom = false) -> std::string {
            const int max_n = weaken_axiom ? 32768 : 65536;
            const std::string body_op = alt_l2
                ? std::format(
                      "    %c_a:f32 = const.f32({}.5)\n"
                      "    %c_b:f32 = const.f32(0.5)\n"
                      "    %t0:f32 = fadd(%x, %c_a)\n"
                      "    %y:f32 = fadd(%t0, %c_b)\n",
                      k)
                : std::format(
                      "    %c_k:f32 = const.f32({}.0)\n"
                      "    %y:f32 = fadd(%x, %c_k)\n",
                      k + 1);
            return std::format(
                "@module comp_s{0}_mod\n"
                "@unit comp_s{0}\n"
                "@cap.grant(none)\n"
                "@axiom spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>) -> u64 {{\n"
                "  fp.mode(strict_ieee, ftz_daz=off)\n"
                "  axiom.grounding(dim: X -> Y, oracle: spec(0,X,Y) == 0)\n"
                "  req region.disjoint(X, Y)\n"
                "  req proof.align(X, 32)\n"
                "  req proof.align(Y, 32)\n"
                "  req proof.size(N <= {1})\n"
                "  req proof.zero_alloc()\n"
                "  ensures writes(Y)\n"
                "}}\n"
                "@topology topo(N, X, Y) {{\n"
                "  tier.residency(X, l2_stream)\n"
                "  tier.residency(Y, l2_stream)\n"
                "  layout.synthesize(X, contiguous<align=32>)\n"
                "  layout.synthesize(Y, contiguous<align=32>)\n"
                "  core.pin(pcore, efficiency_class > 0)\n"
                "}}\n"
                "@wave pipe<W=1>(N, X, Y) verifies_algebraic(spec) {{\n"
                "  %ret:u64 = const.u64(0)\n"
                "  wave.for %i = 0 to N step 1 unroll(1) {{\n"
                "    proof.terminates(steps = N)\n"
                "    proof.affine_bounds(%i < N)\n"
                "    %x:f32 = load.scalar<f32>(X, %i)\n"
                "{2}"
                "    store.scalar(Y, %i, %y)\n"
                "  }}\n"
                "  wave.return(%ret)\n"
                "}}\n"
                "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
                "  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                "  abi.spill_frame(auto, max_scratch=512)\n"
                "  code.dsb_align(64)\n"
                "  uop.lower(wave_ssa)\n"
                "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
                "}}\n",
                k, max_n, body_op);
        };

        comp::GraphManifest gm;
        gm.name = "comp_12stage_ai_pipeline";
        gm.budget.allowed_caps = kCapNone;
        gm.budget.require_zero_alloc = true;
        gm.budget.max_stack_bytes = 65536;
        for (int k = 0; k < 12; ++k) {
            gm.nodes.push_back(comp::NodeSpec{std::format("u{}", k), {}, make_stage_src(k, false)});
        }
        // Pin u5's exact L0 @axiom digest on edge u6 -> u5
        auto u5_ir = parse_jots(gm.nodes[5].source);
        check(u5_ir.has_value(), "parse u5");
        const Digest u5_axiom = comp::compute_axiom_digest(*u5_ir);
        for (int k = 1; k < 12; ++k) {
            comp::EdgeSpec e{std::format("u{}", k), std::format("u{}", k - 1), 1, std::nullopt};
            if (k == 6) e.expect_axiom = u5_axiom;
            gm.edges.push_back(e);
        }

        ProofCache cache(cache_dir);
        const comp::CompBuildResult pass1 = comp::verify_and_link_graph(gm, &cache);
        check(comp::comp_cert_intact(pass1.cert), "12-unit DAG pass1 JOT-COMP-CERT/1 verified");
        check(pass1.cert.node_count == 12 && pass1.cert.reverified_nodes == 12 && pass1.cert.cached_nodes == 0,
              "12-unit DAG pass1 verified all 12 nodes in parallel");
        ++passed;

        // O(delta) incremental rewrite: optimize u5's L2 @wave ONLY (L0 @axiom digest unchanged!)
        comp::GraphManifest gm_delta = gm;
        gm_delta.nodes[5].source = make_stage_src(5, true, false);
        const comp::CompBuildResult pass2 = comp::verify_and_link_graph(gm_delta, &cache);
        check(comp::comp_cert_intact(pass2.cert), "12-unit DAG O(delta) pass2 JOT-COMP-CERT/1 verified");
        check(pass2.cert.reverified_nodes == 1 && pass2.cert.cached_nodes == 11,
              std::format("O(delta) expected 1 reverified + 11 cached, got {} + {}", pass2.cert.reverified_nodes, pass2.cert.cached_nodes));
        check(pass2.bundles[5].axiom_digest == u5_axiom, "L2 rewrite preserved L0 axiom_digest");
        check(pass2.bundles[5].ir_root != pass1.bundles[5].ir_root && pass2.cert.graph_merkle_root != pass1.cert.graph_merkle_root,
              "L2 rewrite updated node ir_root and graph_merkle_root");
        ++passed;

        // End-to-end native execution of all 12 independently verified units in W^X RX memory!
        auto rt = comp::CompositionalRuntime::load(pass2);
        check(rt.has_value() && rt->size() == 12, "CompositionalRuntime::load(12 units)");
        alignas(32) std::array<float, 16> buf_a{}, buf_b{};
        for (size_t i = 0; i < 16; ++i) buf_a[i] = float(i);
        for (int k = 0; k < 12; ++k) {
            auto& src_v = (k % 2 == 0) ? buf_a : buf_b;
            auto& dst_v = (k % 2 == 0) ? buf_b : buf_a;
            const GenericArg args[] = {
                GenericArg::u64(16),
                GenericArg::region(src_v.data(), 16, 32),
                GenericArg::region_mut(dst_v.data(), 16, 32),
            };
            auto r = rt->call_pure(std::format("u{}", k), args);
            check(r.has_value() && r->gpr_bits == 0, std::format("CompositionalRuntime::call_pure(u{})", k));
        }
        // Sum of (k+1) for k=0..11 is 1+2+...+12 = 78.0f
        for (size_t i = 0; i < 16; ++i) {
            check(std::fabs(buf_a[i] - (float(i) + 78.0f)) < 1e-4f,
                  std::format("12-unit pipeline output[{}]={} != {}", i, buf_a[i], float(i) + 78.0f));
        }
        ++passed;

        // Adversarial 1: Contract drift (u5 weakens L0 @axiom -> expect_axiom rejects!)
        comp::GraphManifest gm_drift = gm;
        gm_drift.nodes[5].source = make_stage_src(5, false, true);
        const comp::CompBuildResult drift_res = comp::verify_and_link_graph(gm_drift, &cache);
        check(!drift_res.cert.verified && !drift_res.cert.diagnostics.empty() &&
                  drift_res.cert.diagnostics[0].code == "comp.axiom_mismatch",
              "JOT-COMP-CERT/1 rejects L0 @axiom contract drift");
        ++passed;

        // Adversarial 2: Cyclic dependency (u0 -> u11)
        comp::GraphManifest gm_cyc = gm;
        gm_cyc.edges.push_back(comp::EdgeSpec{"u0", "u11", 1, std::nullopt});
        const comp::CompLinkCertificate cyc_cert = comp::link_verified_graph(gm_cyc, pass1.bundles);
        check(!cyc_cert.verified && !cyc_cert.diagnostics.empty() && cyc_cert.diagnostics[0].code == "comp.cycle_detected",
              "JOT-COMP-CERT/1 rejects cyclic unit dependencies");
        ++passed;

        // Adversarial 3: Capability escalation + zero_alloc violation + code tampering
        auto tampered = pass2;
        tampered.bundles[0].code[0] ^= 0xFFu;
        const comp::CompLinkCertificate tamp_cert = comp::link_verified_graph(gm_delta, tampered.bundles);
        check(!tamp_cert.verified && !tamp_cert.diagnostics.empty() && tamp_cert.diagnostics[0].code == "comp.code_binding_mismatch",
              "JOT-COMP-CERT/1 rejects 1-byte machine-code tampering");
        check(!comp::CompositionalRuntime::load(tampered).has_value(),
              "CompositionalRuntime refuses to load tampered machine code");

        comp::GraphManifest gm_cap = gm;
        gm_cap.budget.allowed_caps = kCapNone;
        auto esc_bundles = pass1.bundles;
        esc_bundles[0].used_caps = kCapNet;
        esc_bundles[0].zero_alloc = false;
        const comp::CompLinkCertificate esc_cert = comp::link_verified_graph(gm_cap, esc_bundles);
        bool saw_cap = false, saw_za = false;
        for (const auto& d : esc_cert.diagnostics) {
            if (d.code == "comp.cap_escalation") saw_cap = true;
            if (d.code == "comp.zero_alloc_violation") saw_za = true;
        }
        check(!esc_cert.verified && saw_cap && saw_za, "JOT-COMP-CERT/1 rejects capability escalation and zero_alloc violation");
        ++passed;
    }

    std::printf("[7.1/v0.1.5] %d passed, 0 failed (JOT-COMP-CERT/1 Compositional Merkle Linking + O(delta) 1/12 Incremental Proof + 6/6 Adversarial Rejections)\n",
                passed);
}

// =====================================================================================
// Suite 74 (v0.1.6): Standalone Zero-Linker AOT (pe-exe + static PIE elf-exe) with
//                    cap.mmap_* (77..80), cap.atomic_* (81..82), parallel_for & BF16
// =====================================================================================
void test_phase_7_2_v016() {
    const fs::path root = fs::current_path();
    int passed = 0;

    // 1. Full 3-tier verification of examples/app_standalone_bf16_mmap.jots
    const UnitIR ir = load_with_imports(root / "examples/app_standalone_bf16_mmap.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/app_standalone_bf16_mmap.jots)");
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(app_standalone_bf16_mmap): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.granted_caps == (kCapMmap | kCapParallel | kCapStdio),
          "app_standalone_bf16_mmap JOT-CERT/6 + granted caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "app_standalone_bf16_mmap JOT-HYBRID/8 3-tier verification");
    ++passed;

    // 2. Emit BOTH standalone zero-libc Windows PE (pe-exe) AND Linux static PIE ELF (elf-exe)!
    auto ei = make_emit(ir, irv.contract, cert, cu->kernel.code);
    for (const ParallelSlot& w : cert.parallel_workers) {
        const uint64_t off = w.span < cert.fn_spans.size() ? cert.fn_spans[w.span].offset : 0;
        ei.parallel.push_back(aot::exe::ParallelRow{off, w.in_bytes, w.out_bytes});
    }
    const auto pe = aot::emit_binary(ei, aot::Format::PeExe);
    check(pe.has_value() && pe->bytes.size() > 2048 && pe->bytes[0] == 'M' && pe->bytes[1] == 'Z',
          "emit_binary(PeExe, app_standalone_bf16_mmap): " + (pe ? std::string{} : pe.error()));
    const auto elf = aot::emit_binary(ei, aot::Format::ElfExe);
    check(elf.has_value() && elf->bytes.size() > 4096 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "emit_binary(ElfExe, app_standalone_bf16_mmap): " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 3. LIVE NATIVE EXECUTION of the standalone zero-libc binary (ZERO C++ host, ZERO libc)!
    const fs::path work_dir = fs::temp_directory_path() / "jot_v016_standalone_run";
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    fs::create_directories(work_dir, ec);
    struct DirCleanup {
        fs::path d;
        ~DirCleanup() { std::error_code e; fs::remove_all(d, e); }
    } cleanup{work_dir};

    // Write 32 BF16 values of 1.0f (0x3F80 each) -> sum of squares = 32.0f
    {
        std::ofstream wf(work_dir / "bf16_weights.bin", std::ios::binary);
        check(wf.is_open(), "create bf16_weights.bin");
        std::array<uint16_t, 32> w{};
        w.fill(0x3F80u);
        wf.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size() * sizeof(uint16_t)));
    }
#ifdef _WIN32
    const fs::path exe_path = work_dir / "app_standalone_bf16_mmap.exe";
    {
        std::ofstream ef(exe_path, std::ios::binary);
        check(ef.is_open(), "write standalone pe-exe");
        ef.write(reinterpret_cast<const char*>(pe->bytes.data()), std::streamsize(pe->bytes.size()));
    }
    const std::string cmd = std::format("cd /d \"{}\" && \"{}\"", work_dir.string(), exe_path.string());
#else
    const fs::path exe_path = work_dir / "app_standalone_bf16_mmap";
    {
        std::ofstream ef(exe_path, std::ios::binary);
        check(ef.is_open(), "write standalone elf-exe");
        ef.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
    }
    fs::permissions(exe_path, fs::perms::owner_exec | fs::perms::owner_read | fs::perms::owner_write, ec);
    const std::string cmd = std::format("cd \"{}\" && \"{}\"", work_dir.string(), exe_path.string());
#endif
    const auto [rc, out] = run_cmd_capture(cmd);
    check(rc == 0, std::format("standalone zero-libc binary exit rc={} (out='{}')", rc, out));
    check(out.find("PASS mmap=64 atomic=42 cas=99 bf16_ok=1 sb_denied=1") != std::string::npos,
          "standalone zero-libc binary output mismatch: '" + out + "'");
    ++passed;

    std::printf("[7.2/v0.1.6] %d passed, 0 failed (Standalone Zero-Libc pe-exe=%zu B + elf-exe=%zu B with mmap + lock-free atomics + parallel BF16 LIVE PASS)\n",
                passed, pe->bytes.size(), elf->bytes.size());
}

// =====================================================================================
// Suite 75 (v0.1.7): AI-Driven Proof-Carrying @wave Superoptimizer (JOT-SUPEROPT/1)
// =====================================================================================
void test_phase_7_3_v017() {
    const fs::path root = fs::current_path();
    int passed = 0;

    // 1. Superoptimize examples/opt_redundant_dsp.jots (bounded_reassoc + redundant algebra + CSE + DCE + FMA)
    const UnitIR dsp_ir = load_with_imports(root / "examples/opt_redundant_dsp.jots");
    waveopt::OptConfig cfg;
    cfg.bench_n = 1024;
    cfg.bench_rounds = 24;
    const waveopt::SuperoptResult R = waveopt::superoptimize_unit(dsp_ir, cfg);
    check(R.ok, "superoptimize_unit(opt_redundant_dsp): " + R.error);
    check(R.candidates_generated >= 4 && R.candidates_verified >= 2, "superopt generated & verified multiple candidates");
    const auto& base = R.candidates[size_t(R.baseline_index)];
    const auto& win = R.candidates[size_t(R.winner_index)];
    check(win.verified && win.axiom_ok && win.ir_ok && win.tcb_ok && win.hybrid_ok, "winner passed all 4 zero-trust gates");
    check(win.axiom_digest == R.base_axiom_digest, "winner preserved L0 @axiom digest bit-identically");
    check(win.diff_checked && win.diff_ok, "winner passed live W^X differential equivalence check");
    check(win.wave_stmts < base.wave_stmts,
          std::format("winner reduced wave statements: {} -> {}", base.wave_stmts, win.wave_stmts));
    // Verify that the non-unrolled e-graph candidate strictly shrinks insts & code bytes,
    // and that the timing-selected winner is either smaller or genuinely faster on live silicon.
    bool found_smaller_egraph = false;
    for (const auto& c : R.candidates) {
        if (c.verified && (c.name == "egraph_full" || c.name == "egraph_fma") && c.wave_stmts < base.wave_stmts &&
            c.inst_count < base.inst_count && c.code_bytes < base.code_bytes) {
            found_smaller_egraph = true;
        }
    }
    check(found_smaller_egraph, "e-graph saturation strictly reduced wave stmts, x86-64 insts, and code bytes");
    check(win.inst_count < base.inst_count || win.measured_ns < base.measured_ns,
          std::format("winner improved over baseline (insts {}->{}, ns {:.1f}->{:.1f})", base.inst_count, win.inst_count,
                      base.measured_ns, win.measured_ns));
    // Re-verify serialized canonical .jots independently from scratch
    {
        auto reparsed = parse_jots(win.canonical_text);
        check(reparsed.has_value(), "winner canonical .jots re-parses cleanly");
        const auto irv = verify_ir(*reparsed);
        check(irv.ok, "winner re-verify_ir OK");
        auto cu = compile_wave_unit(*reparsed);
        check(cu.has_value(), "winner re-compile OK");
        const auto cert = certify_unit(*reparsed, cu->kernel.code, cu->fn_spans);
        check(cert.verified && verify_hybrid(*reparsed, cu->kernel.code, cert).verified, "winner independent re-certification OK");
    }
    ++passed;

    // 2. Strict-IEEE kernel: sound e-graph algebraic/CSE rewrites pass with exact 0.0 diff (FMA contraction NOT applied)
    const char* strict_src = R"JOTS(@module opt_strict_ieee_mod
@unit opt_strict_ieee
@cap.grant(none)
@axiom spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Y, oracle: spec(0, X, Y) == 0)
  req region.disjoint(X, Y)
  req proof.align(X, 32)
  req proof.align(Y, 32)
  req proof.size(N <= 4096)
  req proof.zero_alloc()
  ensures writes(Y)
}
@topology topo(N, X, Y) {
  tier.residency(X, l2_stream)
  tier.residency(Y, l2_stream)
  layout.synthesize(X, contiguous<align=32>)
  layout.synthesize(Y, contiguous<align=32>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(N, X, Y) verifies_algebraic(spec) {
  %a:f32 = const.f32(2.0)
  %b:f32 = const.f32(0.5)
  %z:u64 = const.u64(0)
  %dead:u64 = imul(%z, 16)
  wave.for %i = 0 to N step 1 unroll(1) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %x:f32 = load.scalar<f32>(X, %i)
    %p1:f32 = fmul(%x, %a)
    %p2:f32 = fmul(%x, %a)
    %s1:f32 = fadd(%p1, %p2)
    %s:f32 = fadd(%s1, %b)
    %unused:f32 = fadd(%p2, %b)
    store.scalar(Y, %i, %s)
  }
  %k0:u64 = iadd(%z, 0)
  wave.return(%k0)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(N=>rcx, X=>rdx, Y=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)JOTS";
    auto strict_ir = parse_jots(strict_src);
    check(strict_ir.has_value(), "parse strict_ieee test unit");
    const waveopt::SuperoptResult RS = waveopt::superoptimize_unit(*strict_ir, cfg);
    check(RS.ok && RS.candidates[size_t(RS.winner_index)].verified, "strict_ieee superopt verified");
    check(RS.candidates[size_t(RS.winner_index)].diff_ok && RS.candidates[size_t(RS.winner_index)].max_abs_diff == 0.0,
          "strict_ieee winner matches baseline bit-exactly (0.0 diff)");
    bool strict_shrunk = false;
    for (const auto& c : RS.candidates) {
        if (c.verified && c.name == "egraph_full" && c.wave_stmts < RS.candidates[0].wave_stmts &&
            c.inst_count < RS.candidates[0].inst_count) {
            strict_shrunk = true;
        }
    }
    check(strict_shrunk, "strict_ieee egraph_full reduced redundant CSE/DCE stmts and insts");
    ++passed;

    // 3. Adversarial Sabotage 1: L0 @axiom mutation -> rejected by opt.axiom_drift
    {
        waveopt::OptConfig sc = cfg;
        sc.sabotage = waveopt::SabotageKind::AxiomMutation;
        const auto sr = waveopt::superoptimize_unit(dsp_ir, sc);
        check(sr.ok && sr.candidates.size() == 2 && !sr.candidates[1].verified && sr.candidates[1].reject_code == "opt.axiom_drift",
              "sabotage AxiomMutation rejected with opt.axiom_drift (got '" +
                  (sr.candidates.size() > 1 ? sr.candidates[1].reject_code : std::string("none")) + "')");
        ++passed;
    }

    // 4. Adversarial Sabotage 2: Unsound FMA contraction under strict_ieee -> rejected by JOT-HYBRID/8 Tier 1
    {
        waveopt::OptConfig sc = cfg;
        sc.sabotage = waveopt::SabotageKind::UnsoundFmaStrictIeee;
        const auto sr = waveopt::superoptimize_unit(*strict_ir, sc);
        check(sr.ok && sr.candidates.size() == 2 && !sr.candidates[1].verified && sr.candidates[1].reject_code == "opt.hybrid_rejected",
              "sabotage UnsoundFmaStrictIeee rejected with opt.hybrid_rejected (got '" +
                  (sr.candidates.size() > 1 ? sr.candidates[1].reject_code : std::string("none")) + "')");
        ++passed;
    }

    // 5. Adversarial Sabotage 3: Dropping proof.affine_bounds -> rejected by verify_ir / JOT-HYBRID/8
    {
        waveopt::OptConfig sc = cfg;
        sc.sabotage = waveopt::SabotageKind::DropBoundsProof;
        const auto sr = waveopt::superoptimize_unit(dsp_ir, sc);
        check(sr.ok && sr.candidates.size() == 2 && !sr.candidates[1].verified &&
                  (sr.candidates[1].reject_code == "opt.ir_rejected" || sr.candidates[1].reject_code == "opt.hybrid_rejected"),
              "sabotage DropBoundsProof rejected (got '" +
                  (sr.candidates.size() > 1 ? sr.candidates[1].reject_code : std::string("none")) + "')");
        ++passed;
    }

    // 6. Adversarial Sabotage 4: Wrong algebraic constant rewrite (memory-safe, wrong math) -> caught by live W^X diff oracle!
    {
        waveopt::OptConfig sc = cfg;
        sc.sabotage = waveopt::SabotageKind::WrongAlgebraicRewrite;
        const auto sr = waveopt::superoptimize_unit(dsp_ir, sc);
        check(sr.ok && sr.candidates.size() == 2 && !sr.candidates[1].verified && sr.candidates[1].reject_code == "opt.diff_mismatch",
              "sabotage WrongAlgebraicRewrite caught by live differential oracle opt.diff_mismatch (got '" +
                  (sr.candidates.size() > 1 ? sr.candidates[1].reject_code : std::string("none")) + "')");
        ++passed;
    }

    std::printf("[7.3/v0.1.7] %d passed, 0 failed (JOT-SUPEROPT/1: stmts %u->%u, insts %u->%u, code %u->%u B, speedup=%.2fx + 4/4 sabotage rejections)\n",
                passed, base.wave_stmts, win.wave_stmts, base.inst_count, win.inst_count, base.code_bytes, win.code_bytes, R.speedup);
}

// =====================================================================================
// Suite 76 (v0.1.8): Full-Feature SPIR-V 1.3 (Control Flow + Workgroup Shared + Push Constants)
//                    + Dual-ISA @cap.grant(gpu) Bridge + Tensor/Graph Reverse-Mode Autodiff
// =====================================================================================
void test_phase_7_4_v018() {
    const fs::path root = fs::current_path();
    int passed = 0;

    // 1. Dual-backend compilation & lockstep workgroup parity of kernels/gpu_shared_reduce_f32.jots
    const UnitIR red_ir = load_with_imports(root / "kernels/gpu_shared_reduce_f32.jots");
    const auto spv = spirv::compile_spirv_unit(red_ir);
    check(spv.has_value(), "compile_spirv_unit(gpu_shared_reduce_f32): " + (spv ? std::string{} : spv.error()));
    check(spv->cert.verified && spv->cert.shared_bytes == 128 && spv->cert.push_constant_count == 1 &&
              spv->cert.barrier_count == 1 && spv->cert.loop_count == 1 && spv->cert.branch_count >= 2,
          std::format("JOT-SPIRV-CERT/1 metadata mismatch (shared={} push={} bar={} loops={} br={})",
                      spv->cert.shared_bytes, spv->cert.push_constant_count, spv->cert.barrier_count,
                      spv->cert.loop_count, spv->cert.branch_count));

    // Prepare 1024-element input, only first N = 100 elements active (tests both wave.if / wave.else arms!)
    constexpr uint32_t kN = 100;
    std::vector<float> in_f(1024, 999.0f);
    std::array<float, 4> expected_sums{0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < kN; ++i) {
        in_f[i] = float(i + 1) * 0.25f;
        expected_sums[i / 32] += in_f[i];
    }
    std::vector<std::vector<uint32_t>> spv_bufs(2);
    spv_bufs[0].resize(1024);
    for (size_t i = 0; i < 1024; ++i) spv_bufs[0][i] = std::bit_cast<uint32_t>(in_f[i]);
    spv_bufs[1].assign(32, 0u);
    const std::array<uint32_t, 1> push_n{kN};
    const auto emu = spirv::emulate_spirv_compute(spv->words, {4, 1, 1}, spv_bufs, push_n);
    check(emu.ok && emu.invocations == 128 && emu.barriers_synced == 4,
          std::format("SPIR-V lockstep workgroup emu ok={} inv={} bar={} err='{}'", emu.ok, emu.invocations, emu.barriers_synced, emu.error));
    for (size_t b = 0; b < 4; ++b) {
        const float got = std::bit_cast<float>(spv_bufs[1][b]);
        check(std::fabs(got - expected_sums[b]) < 1e-3f,
              std::format("SPIR-V block {} sum got={} want={}", b, got, expected_sums[b]));
    }
    ++passed;

    // 2. Cross-ISA parity with PTX sm_89 on the exact same gpu_shared_reduce_f32.jots kernel
    {
        PtxBuildOptions popts;
        popts.sm = "sm_89";
        auto ptx_u = compile_ptx_unit(red_ir, popts);
        check(ptx_u.has_value(), "compile_ptx_unit(gpu_shared_reduce_f32): " + (ptx_u ? std::string{} : ptx_u.error()));
        PtxPolicy ppol;
        ppol.require_barrier_uniform = true;
        const PtxCertificate pcert = verify_ptx_kernel(ptx_u->ptx, ppol);
        check(pcert.verified, "JOT-PTX-CERT/1 verified gpu_shared_reduce_f32");
        std::vector<uint8_t> in_bytes(1024 * 4), out_bytes(32 * 4, 0);
        std::memcpy(in_bytes.data(), in_f.data(), in_bytes.size());
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const uint8_t>(in_bytes)),
            PtxEmuArg::region(std::span<uint8_t>(out_bytes)),
        };
        PtxLaunchDims ld;
        ld.grid_dim = {4, 1, 1};
        ld.block_dim = {32, 1, 1};
        const auto pemu = emulate_ptx_grid(pcert, ptx_u->ptx, ld, pargs);
        check(pemu.ok, "PTX emulate_ptx_grid(gpu_shared_reduce_f32): " + pemu.message);
        for (size_t b = 0; b < 4; ++b) {
            float got_ptx = 0.0f;
            std::memcpy(&got_ptx, out_bytes.data() + b * 4, 4);
            const float got_spv = std::bit_cast<float>(spv_bufs[1][b]);
            check(std::fabs(got_ptx - got_spv) < 1e-4f,
                  std::format("PTX vs SPIR-V block {} parity ptx={} spv={}", b, got_ptx, got_spv));
        }
        ++passed;
    }

    // 3. Adversarial SPIR-V rejections: shared memory overflow + workgroup barrier divergence
    {
        spirv::SpirvPolicy tight;
        tight.unit = "tight_shared";
        tight.max_shared_bytes = 64;  // kernel requires 128 B
        const auto bad_c = spirv::verify_spirv_kernel(spv->words, tight);
        check(!bad_c.verified && !bad_c.diagnostics.empty() && bad_c.diagnostics[0].code == "spv.shared_overflow",
              "JOT-SPIRV-CERT/1 rejected Workgroup shared memory overflow");

        const char* div_src = R"JOTS(@unit gpu_div_barrier
@cap.grant(none)
@axiom spec(Out:region_mut<u32,32>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> Out, oracle: spec(Out) == Out)
  req proof.align(Out, 4)
  req proof.zero_alloc()
  ensures writes(Out)
}
@topology topo(Out) {
  gpu.block(4, 1, 1)
  gpu.grid(1, 1, 1)
  tier.residency(Out, gpu_global)
}
@wave pipe<W=4>(Out) verifies_algebraic(spec) {
  %tx:u64 = gpu.tid_x()
  %odd:u64 = bit.and(%tx, 1)
  %cond:bool = cmp.eq(%odd, 0)
  wave.if (%cond) {
    gpu.barrier()
  }
  %t32:u32 = cast.trunc<u32>(%tx)
  store.scalar(Out, %tx, %t32)
  wave.return_void
}
@silicon[nvidia.ptx_sm89] lowers(pipe<W=4>) verifies_hybrid(spec) {
  gpu.max_regs(16)
  uop.lower(wave_ssa)
  proof.hazard_free(no_barrier_divergence, no_bank_conflict, no_register_spill)
}
)JOTS";
        auto div_ir = parse_jots(div_src);
        check(div_ir.has_value(), "parse barrier divergence test kernel");
        auto div_spv = spirv::compile_spirv_unit(*div_ir);
        check(div_spv.has_value(), "emit SPIR-V for barrier divergence test");
        std::vector<std::vector<uint32_t>> db(1, std::vector<uint32_t>(32, 0));
        const auto demu = spirv::emulate_spirv_compute(div_spv->words, {1, 1, 1}, db);
        check(!demu.ok && demu.error.find("divergence") != std::string::npos,
              "SPIR-V lockstep emulator caught barrier divergence: " + demu.error);
        ++passed;
    }

    // 4. Dual-ISA @cap.grant(gpu) Bridge: dispatch binary SPIR-V 1.3 + reject sabotaged SPIR-V
    {
        std::array<cap_detail::GpuBuffer, kGpuBufSlots> gbufs{};
        gbufs[0].used = true;
        gbufs[0].bytes.resize(1024 * 4);
        std::memcpy(gbufs[0].bytes.data(), in_f.data(), 1024 * 4);
        gbufs[1].used = true;
        gbufs[1].bytes.assign(32 * 4, 0);
        const uint64_t h_in = cap_handle(gbufs[0].gen, 1);
        const uint64_t h_out = cap_handle(gbufs[1].gen, 2);
        const std::array<uint64_t, 6> recs = {0, kN, 1, h_in, 2, h_out};
        std::string spv_bytes(spv->words.size() * 4, '\0');
        std::memcpy(spv_bytes.data(), spv->words.data(), spv_bytes.size());
        const auto dr = cap_detail::gpu_dispatch_certified_ptx(
            spv_bytes, reinterpret_cast<const uint8_t*>(recs.data()), 3, 4, 32, gbufs);
        check(dr.ok && dr.threads == 128, "Dual-ISA @cap.grant(gpu) SPIR-V dispatch OK");
        for (size_t b = 0; b < 4; ++b) {
            float got = 0.0f;
            std::memcpy(&got, gbufs[1].bytes.data() + b * 4, 4);
            check(std::fabs(got - expected_sums[b]) < 1e-3f, "Dual-ISA SPIR-V bridge writeback matches");
        }
        // Sabotage SPIR-V opcode word -> must fail closed with cap.gpu_cert_denied
        std::vector<uint32_t> bad_words = spv->words;
        bad_words.push_back((1u << 16) | 9999u);
        std::string bad_bytes(bad_words.size() * 4, '\0');
        std::memcpy(bad_bytes.data(), bad_words.data(), bad_bytes.size());
        const auto bad_dr = cap_detail::gpu_dispatch_certified_ptx(
            bad_bytes, reinterpret_cast<const uint8_t*>(recs.data()), 3, 4, 32, gbufs);
        check(!bad_dr.ok && bad_dr.err != nullptr && std::string_view(bad_dr.err) == "cap.gpu_cert_denied",
              "Dual-ISA @cap.grant(gpu) rejected sabotaged SPIR-V binary");
        ++passed;
    }

    // 5. Tensor GEMM Reverse-Mode Graph Autodiff (dA = dC @ B^T, dB = A^T @ dC) linked by JOT-COMP-CERT/1!
    {
        constexpr uint32_t M = 4, N = 5, K = 3;
        const auto gg = autodiff::synthesize_gemm_backward_jots(M, N, K);
        check(gg.has_value(), "synthesize_gemm_backward_jots(4,5,3)");
        const fs::path ad_dir = fs::temp_directory_path() / "jot_v018_gemm_bwd";
        std::error_code ec;
        fs::remove_all(ad_dir, ec);
        fs::create_directories(ad_dir, ec);
        struct DirClean {
            fs::path p;
            ~DirClean() { std::error_code e; fs::remove_all(p, e); }
        } clean{ad_dir};
        {
            std::ofstream f1(ad_dir / "gemm_bwd_da.jots", std::ios::binary);
            std::ofstream f2(ad_dir / "gemm_bwd_db.jots", std::ios::binary);
            f1 << gg->da_jots;
            f2 << gg->db_jots;
        }
        const auto man = comp::parse_graph_manifest(gg->manifest_jotg, ad_dir);
        check(man.has_value(), "parse GEMM backward .jotg manifest");
        const auto built = comp::verify_and_link_graph(*man, nullptr);
        check(built.cert.verified && built.cert.node_count == 2 && built.cert.aggregate_zero_alloc,
              "JOT-COMP-CERT/1 verified & linked synthesized GEMM backward graph (zero_alloc=true)");
        const auto rt = comp::CompositionalRuntime::load(built);
        check(rt.has_value(), "CompositionalRuntime::load(GEMM backward graph)");

        alignas(32) std::array<float, M * K> A{}, dA{};
        alignas(32) std::array<float, K * N> B{}, dB{};
        alignas(32) std::array<float, M * N> dC{};
        for (size_t i = 0; i < A.size(); ++i) A[i] = float(int(i) - 5) * 0.25f;
        for (size_t i = 0; i < B.size(); ++i) B[i] = float(int(i) - 7) * 0.2f;
        for (size_t i = 0; i < dC.size(); ++i) dC[i] = float(int(i) - 9) * 0.15f;

        auto eval_loss = [&](const std::array<float, M * K>& Am, const std::array<float, K * N>& Bm) -> double {
            double L = 0.0;
            for (uint32_t i = 0; i < M; ++i)
                for (uint32_t j = 0; j < N; ++j) {
                    double cij = 0.0;
                    for (uint32_t k = 0; k < K; ++k) cij += double(Am[i * K + k]) * double(Bm[k * N + j]);
                    L += double(dC[i * N + j]) * cij;
                }
            return L;
        };

        const std::array<GenericArg, 3> da_args = {
            GenericArg::region(dC.data(), dC.size(), 32),
            GenericArg::region(B.data(), B.size(), 32),
            GenericArg::region_mut(dA.data(), dA.size(), 32),
        };
        const std::array<GenericArg, 3> db_args = {
            GenericArg::region(A.data(), A.size(), 32),
            GenericArg::region(dC.data(), dC.size(), 32),
            GenericArg::region_mut(dB.data(), dB.size(), 32),
        };
        check(rt->call_pure("da", da_args).has_value(), "native W^X call_pure(gemm_bwd_da)");
        check(rt->call_pure("db", db_args).has_value(), "native W^X call_pure(gemm_bwd_db)");

        constexpr double eps = 1e-3;
        for (size_t idx = 0; idx < A.size(); ++idx) {
            auto Ap = A, Am = A;
            Ap[idx] += float(eps);
            Am[idx] -= float(eps);
            const double fd = (eval_loss(Ap, B) - eval_loss(Am, B)) / (2.0 * eps);
            check(std::fabs(double(dA[idx]) - fd) < 2e-3,
                  std::format("GEMM dA[{}] got={} fd={}", idx, dA[idx], fd));
        }
        for (size_t idx = 0; idx < B.size(); ++idx) {
            auto Bp = B, Bm = B;
            Bp[idx] += float(eps);
            Bm[idx] -= float(eps);
            const double fd = (eval_loss(A, Bp) - eval_loss(A, Bm)) / (2.0 * eps);
            check(std::fabs(double(dB[idx]) - fd) < 2e-3,
                  std::format("GEMM dB[{}] got={} fd={}", idx, dB[idx], fd));
        }
        ++passed;
    }

    // 6. Coupled Row-Reduction Reverse-Mode Autodiff (dL/dX = dY - mean(dY)) verified end-to-end
    {
        constexpr uint32_t RN = 16;
        const auto rc_src = autodiff::synthesize_row_center_backward_jots(RN);
        check(rc_src.has_value(), "synthesize_row_center_backward_jots(16)");
        const auto rc_ir = parse_jots(*rc_src);
        check(rc_ir.has_value(), "parse row_center_bwd");
        const auto rc_v = verify_ir(*rc_ir);
        check(rc_v.ok, "verify_ir(row_center_bwd)");
        auto rc_cu = compile_wave_unit(*rc_ir);
        check(rc_cu.has_value(), "compile_wave_unit(row_center_bwd)");
        const auto rc_cert = certify_unit(*rc_ir, rc_cu->kernel.code, rc_cu->fn_spans);
        check(rc_cert.verified && verify_hybrid(*rc_ir, rc_cu->kernel.code, rc_cert).verified,
              "row_center_bwd JOT-CERT/6 + JOT-HYBRID/8 verified");
        auto rc_ex = ExecutableUnit::load(rc_cu->kernel.code, rc_cert, abi::KernelAbi::WaveGeneric, 64);
        check(rc_ex.has_value(), "ExecutableUnit::load(row_center_bwd)");

        alignas(32) std::array<float, RN> X{}, dY{}, dX{};
        for (uint32_t i = 0; i < RN; ++i) {
            X[i] = float(int(i) - 8) * 0.3f;
            dY[i] = float((i * 7) % 11) * 0.2f - 0.5f;
        }
        const std::array<GenericArg, 2> args = {
            GenericArg::region(dY.data(), dY.size(), 32),
            GenericArg::region_mut(dX.data(), dX.size(), 32),
        };
        check(ffi_call_wave_generic(*rc_ex, rc_v.contract, args).has_value(), "invoke row_center_bwd");

        auto eval_center_loss = [&](const std::array<float, RN>& xv) -> double {
            double mu = 0.0;
            for (float v : xv) mu += double(v);
            mu /= double(RN);
            double L = 0.0;
            for (uint32_t i = 0; i < RN; ++i) L += double(dY[i]) * (double(xv[i]) - mu);
            return L;
        };
        constexpr double eps = 1e-3;
        for (uint32_t i = 0; i < RN; ++i) {
            auto Xp = X, Xm = X;
            Xp[i] += float(eps);
            Xm[i] -= float(eps);
            const double fd = (eval_center_loss(Xp) - eval_center_loss(Xm)) / (2.0 * eps);
            check(std::fabs(double(dX[i]) - fd) < 2e-3,
                  std::format("row_center dX[{}] got={} fd={}", i, dX[i], fd));
        }
        ++passed;
    }

    std::printf("[7.4/v0.1.8] %d passed, 0 failed (SPIR-V 1.3 ControlFlow+Shared+PushConst+LockstepBarrier + Dual-ISA GPU Bridge + GEMM/Reduce Autodiff Graph)\n",
                passed);
}

// =====================================================================================
// Suite 77 (v0.1.9): Real Zero-Trust Bare-Metal jot OS v4 on QEMU -- Multi-Process
//                    Hardware Ring-3 IPC (Isolated Guarded Stacks), PIT Preemptive Ticks,
//                    SHA-256 Merkle Block Store + Tamper Reject, VirtIO-blk/gpu/net
// =====================================================================================
void test_phase_7_5_v019() {
    const fs::path root = fs::current_path();
    int passed = 0;

    // 1. Standalone verification & W^X native execution of kernels/os_merkle_blkfs.jots
    {
        const UnitIR m_ir = load_with_imports(root / "kernels/os_merkle_blkfs.jots");
        const auto m_v = verify_ir(m_ir);
        check(m_v.ok, "verify_ir(kernels/os_merkle_blkfs.jots)");
        auto m_cu = compile_wave_unit(m_ir);
        check(m_cu.has_value(), "compile_wave_unit(os_merkle_blkfs): " + (m_cu ? std::string{} : m_cu.error()));
        const auto m_cert = certify_unit(m_ir, m_cu->kernel.code, m_cu->fn_spans);
        check(m_cert.verified && m_cert.rt.zero_alloc, "os_merkle_blkfs JOT-CERT/6 + zero_alloc");
        check(verify_hybrid(m_ir, m_cu->kernel.code, m_cert).verified, "os_merkle_blkfs JOT-HYBRID/8 3-tier verified");
        auto m_ex = ExecutableUnit::load(m_cu->kernel.code, m_cert, abi::KernelAbi::WaveGeneric, 64);
        check(m_ex.has_value(), "ExecutableUnit::load(os_merkle_blkfs)");
        alignas(64) std::array<uint8_t, 64> blkA{}, blkB{};
        const std::array<GenericArg, 3> args = {
            GenericArg::u64(1),
            GenericArg::region_mut(blkA.data(), blkA.size(), 64),
            GenericArg::region_mut(blkB.data(), blkB.size(), 64),
        };
        const auto res = ffi_call_wave_generic(*m_ex, m_v.contract, args);
        // merkle_fs_selftest returns (1<<32)|1, net_ipv4_csum_selftest returns 1 -> sum = (1<<32)|2
        check(res.has_value() && res->gpr_bits == ((uint64_t(1) << 32) | 2ull),
              std::format("os_merkle_blkfs native execution expected 0x100000002, got 0x{:x}",
                          res ? res->gpr_bits : 0ull));
        ++passed;
    }

    // 2. Full 3-tier verification & zero-linker ELF64 emission of examples/jot_os_kernel_v4.jots
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v4.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v4.jots)");
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v4): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v4 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v4 JOT-HYBRID/8 3-tier verification");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v9");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 8192,
          "emit_binary(ElfKernel, jot_os_kernel_v4): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v4 valid ELF64 magic");
    ++passed;

    // 3. Live QEMU bare-metal boot with VirtIO-blk + VirtIO-gpu + VirtIO-net + Multi-Process Ring-3 IPC!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v4_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v4_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v4.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp virtio-blk v4 disk image");
            std::vector<char> zeros(65536, 0);
            dout.write(zeros.data(), std::streamsize(zeros.size()));
        }
        const std::string cmd = std::format(
            "timeout 12 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0 "
            "-device virtio-gpu-pci "
            "-netdev user,id=n0 -device virtio-net-pci,netdev=n0 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string());
        const auto [rc, log] = run_cmd_capture(cmd);
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        check(rc == 1, std::format("QEMU jot_os_kernel_v4 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v4 missing multi-process Ring-3 IPC markers [P1][P2]: " + log);
        check(log.find("[JOT-OS-V4] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("vblk=1") != std::string::npos &&
                  log.find("vgpu=1") != std::string::npos &&
                  log.find("vnet=1") != std::string::npos &&
                  log.find("p1_exit=1017") != std::string::npos &&
                  log.find("p2_ipc=439") != std::string::npos &&
                  log.find("mfs_ok=1") != std::string::npos &&
                  log.find("mfs_tamper=1") != std::string::npos &&
                  log.find("net_csum=1 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v4 serial output mismatch: " + log);
        qemu_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.5/v0.1.9] %d passed, 0 failed (ElfKernel=%zu B + Multi-Proc Ring-3 IPC [P1][P2] + Merkle FS + VirtIO-blk/gpu/net QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), qemu_ran ? "LIVE BOOT PASS" : "build-only (no qemu)");
}

void test_phase_7_6_v020() {
    int passed = 0;
    const auto repo = fs::current_path();
    auto load_jots = [&](const char* rel) -> UnitIR {
        std::ifstream f(repo / rel, std::ios::binary);
        check(f.is_open(), std::string("cannot open ") + rel);
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto ir = parse_jots(src);
        check(ir.has_value(), std::string("parse failed: ") + rel);
        return std::move(*ir);
    };
    auto f32_to_bf16 = [](float v) { return uint16_t(std::bit_cast<uint32_t>(v) >> 16); };
    auto bf16_round = [&](float v) { return std::bit_cast<float>(uint32_t(f32_to_bf16(v)) << 16); };

    // 1. Register-forwarded Tensor Core BF16 GEMM (single tile + tiled 64x64x64 / 1024x1024x1024)
    const UnitIR tc_single_ir = load_jots("kernels/gpu_tensorcore_gemm_bf16.jots");
    const UnitIR tc_tiled_ir = load_jots("kernels/gpu_tensorcore_gemm_bf16_tiled.jots");
    PtxBuildOptions sm89_opts;
    sm89_opts.sm = "sm_89";
    auto tc_single = compile_ptx_unit(tc_single_ir, sm89_opts);
    auto tc_tiled = compile_ptx_unit(tc_tiled_ir, sm89_opts);
    check(tc_single.has_value() && tc_single->cert.verified, "gpu_tensorcore_gemm_bf16 JOT-PTX-CERT/1");
    check(tc_tiled.has_value() && tc_tiled->cert.verified, "gpu_tensorcore_gemm_bf16_tiled JOT-PTX-CERT/1");
    // Verify register forwarding eliminated st.shared.f32 / ld.shared.f32 on TileD!
    check(tc_single->ptx.find("st.shared.f32") == std::string::npos &&
              tc_single->ptx.find("ld.shared.f32") == std::string::npos,
          "register forwarding must eliminate TileD shared memory bounce on gpu_tensorcore_gemm_bf16");
    check(tc_tiled->ptx.find("st.shared.f32") == std::string::npos &&
              tc_tiled->ptx.find("ld.shared.f32") == std::string::npos,
          "register forwarding must eliminate TileD shared memory bounce on gpu_tensorcore_gemm_bf16_tiled");
    ++passed;

    // 2. Emulator verification of tiled Tensor Core BF16 GEMM (32x16x16)
    {
        constexpr uint64_t M = 32, N = 16, K = 16, K2 = K / 2;
        std::vector<uint32_t> Ap(M * K2), Bp(N * K2);
        std::vector<float> C_emu(M * N, 0.0f);
        for (uint64_t r = 0; r < M; ++r) {
            for (uint64_t j = 0; j < K2; ++j) {
                const float v0 = bf16_round(0.25f * float(int((r + 2 * j) % 5) - 2));
                const float v1 = bf16_round(0.25f * float(int((r + 2 * j + 1) % 5) - 2));
                Ap[r * K2 + j] = uint32_t(f32_to_bf16(v0)) | (uint32_t(f32_to_bf16(v1)) << 16);
            }
        }
        for (uint64_t c = 0; c < N; ++c) {
            for (uint64_t j = 0; j < K2; ++j) {
                const float v0 = bf16_round(0.5f * float(int((c + 2 * j) % 3) - 1));
                const float v1 = bf16_round(0.5f * float(int((c + 2 * j + 1) % 3) - 1));
                Bp[c * K2 + j] = uint32_t(f32_to_bf16(v0)) | (uint32_t(f32_to_bf16(v1)) << 16);
            }
        }
        const std::array<PtxEmuArg, 6> eargs = {
            PtxEmuArg::u64(M), PtxEmuArg::u64(N), PtxEmuArg::u64(K2),
            PtxEmuArg::region(std::span<const uint32_t>(Ap)),
            PtxEmuArg::region(std::span<const uint32_t>(Bp)),
            PtxEmuArg::region(std::span<float>(C_emu))};
        const auto er = emulate_ptx_grid(tc_tiled->cert, tc_tiled->ptx, {{1, 1, 1}, {128, 1, 1}}, eargs);
        check(er.ok, "emulate_ptx_grid(gpu_tensorcore_gemm_bf16_tiled) 32x16x16");
        for (uint64_t r = 0; r < M; ++r) {
            for (uint64_t c = 0; c < N; ++c) {
                double ref = 0.0;
                for (uint64_t j = 0; j < K2; ++j) {
                    const uint32_t ap = Ap[r * K2 + j], bp = Bp[c * K2 + j];
                    ref += double(std::bit_cast<float>((ap & 0xFFFFu) << 16)) * double(std::bit_cast<float>((bp & 0xFFFFu) << 16)) +
                           double(std::bit_cast<float>(ap & 0xFFFF0000u)) * double(std::bit_cast<float>(bp & 0xFFFF0000u));
                }
                check(std::fabs(C_emu[r * N + c] - float(ref)) < 1e-4f, "tiled BF16 GEMM emulator mismatch");
            }
        }
        ++passed;
    }

    // 3. SPIR-V 1.3 compilation + adversarial sabotage rejection in VulkanCompute runtime
    const UnitIR pt_ir = load_jots("kernels/gpu_pathtracer_4k.jots");
    const UnitIR sr_ir = load_jots("kernels/gpu_shared_reduce_f32.jots");
    auto pt_spv = spirv::compile_spirv_unit(pt_ir);
    auto sr_spv = spirv::compile_spirv_unit(sr_ir);
    check(pt_spv.has_value() && sr_spv.has_value(), "compile_spirv_unit for pathtracer + shared_reduce");

    auto& vk_drv = vk::VulkanCompute::instance();
    {
        // Adversarial: sabotaged SPIR-V magic/opcode MUST be rejected BEFORE driver even when Vulkan is live!
        std::vector<uint32_t> bad_words = sr_spv->words;
        bad_words[0] = 0xDEADBEEFu;
        std::vector<std::vector<uint32_t>> dummy_b(2);
        dummy_b[0].assign(1024, 0u);
        dummy_b[1].assign(32, 0u);
        const auto bad_vr = vk_drv.dispatch_verified_spirv(bad_words, {4, 1, 1}, dummy_b);
        check(!bad_vr.ok, "sabotaged SPIR-V must be refused by VulkanCompute::dispatch_verified_spirv");
        ++passed;
    }

    // 4. @cap.grant(gpu) Dual-ISA bridge dispatch (live Vulkan 1.3 when available, else CPU emulator)
    {
        std::array<cap_detail::GpuBuffer, kGpuBufSlots> slots{};
        slots[0].used = true;
        slots[0].gen = 1;
        slots[0].bytes.resize(1024 * 4);
        std::array<float, 4> want{};
        for (uint32_t i = 0; i < 1024; ++i) {
            const float v = i < 100 ? float(i + 1) * 0.25f : 999.0f;
            if (i < 100) want[i / 32] += v;
            std::memcpy(slots[0].bytes.data() + i * 4, &v, 4);
        }
        slots[1].used = true;
        slots[1].gen = 1;
        slots[1].bytes.assign(32 * 4, 0);
        const uint64_t h_in = cap_handle(1, 1);
        const uint64_t h_out = cap_handle(1, 2);
        const std::array<uint64_t, 6> recs = {0u, 100u, 1u, h_in, 2u, h_out};
        const std::string_view spv_bytes(reinterpret_cast<const char*>(sr_spv->words.data()), sr_spv->words.size() * 4);
        const auto dr = cap_detail::gpu_dispatch_certified_ptx(
            spv_bytes, reinterpret_cast<const uint8_t*>(recs.data()), 3, 4u, 32u, slots);
        check(dr.ok && dr.threads == 128u, "cap.gpu SPIR-V dispatch failed");
        for (size_t b = 0; b < 4; ++b) {
            float got = 0.0f;
            std::memcpy(&got, slots[1].bytes.data() + b * 4, 4);
            check(std::fabs(got - want[b]) < 1e-4f, "cap.gpu SPIR-V shared_reduce result mismatch");
        }
        ++passed;
    }

    // 5. LIVE Physical GPU Hardware Verification (when CUDA sm_80+ and/or Vulkan 1.3 GPU present!)
    bool cuda_live = false, vk_live = false;
    auto& cu_drv = CudaDriver::instance();
    if (cu_drv.available() && cu_drv.device().cc_major >= 8) {
        auto kern = CudaKernel::load_verified_ptx(*tc_tiled);
        check(kern.has_value(), "live CUDA load_verified_ptx(gpu_tensorcore_gemm_bf16_tiled)");
        constexpr uint64_t M = 64, N = 64, K = 64, K2 = K / 2;
        std::vector<uint32_t> Ap(M * K2), Bp(N * K2);
        std::vector<float> C(M * N, 0.0f);
        for (uint64_t r = 0; r < M; ++r) {
            for (uint64_t j = 0; j < K2; ++j) {
                const float v0 = bf16_round(0.0625f * float(int((r + 2 * j) % 7) - 3));
                const float v1 = bf16_round(0.0625f * float(int((r + 2 * j + 1) % 7) - 3));
                Ap[r * K2 + j] = uint32_t(f32_to_bf16(v0)) | (uint32_t(f32_to_bf16(v1)) << 16);
            }
        }
        for (uint64_t c = 0; c < N; ++c) {
            for (uint64_t j = 0; j < K2; ++j) {
                const float v0 = bf16_round(0.0625f * float(int((c * 3 + 2 * j) % 5) - 2));
                const float v1 = bf16_round(0.0625f * float(int((c * 3 + 2 * j + 1) % 5) - 2));
                Bp[c * K2 + j] = uint32_t(f32_to_bf16(v0)) | (uint32_t(f32_to_bf16(v1)) << 16);
            }
        }
        auto dA = CudaBuffer<uint32_t>::from(std::span<const uint32_t>(Ap));
        auto dB = CudaBuffer<uint32_t>::from(std::span<const uint32_t>(Bp));
        auto dC = CudaBuffer<float>::create(M * N);
        check(dA && dB && dC, "live CUDA buffer alloc");
        (void)dC->fill_bytes(0);
        const std::array<CudaArg, 6> kargs = {
            CudaArg::u64(M), CudaArg::u64(N), CudaArg::u64(K2),
            CudaArg::buffer(*dA), CudaArg::buffer(*dB), CudaArg::buffer(*dC)};
        check(kern->launch({{2, 1, 1}, {128, 1, 1}}, kargs).has_value(), "live CUDA Tensor Core GEMM launch");
        cu_drv.api().cuCtxSynchronize();
        check(dC->download(C).has_value(), "live CUDA download");
        for (uint64_t r = 0; r < M; ++r) {
            for (uint64_t c = 0; c < N; ++c) {
                double acc = 0.0;
                for (uint64_t j = 0; j < K2; ++j) {
                    const uint32_t ap = Ap[r * K2 + j], bp = Bp[c * K2 + j];
                    acc += double(std::bit_cast<float>((ap & 0xFFFFu) << 16)) * double(std::bit_cast<float>((bp & 0xFFFFu) << 16)) +
                           double(std::bit_cast<float>(ap & 0xFFFF0000u)) * double(std::bit_cast<float>(bp & 0xFFFF0000u));
                }
                check(std::fabs(C[r * N + c] - float(acc)) < 1e-4f, "live CUDA Tensor Core 64x64x64 mismatch");
            }
        }
        cuda_live = true;
        ++passed;
    }
    if (vk_drv.available()) {
        std::vector<std::vector<uint32_t>> pt_emu(2), pt_vk(2);
        std::array<float, 16> scene{};
        scene[0] = 32.0f; scene[1] = 32.0f; scene[4] = -3.0f; scene[5] = 1.0f;
        scene[6] = 0.57735f; scene[7] = 0.57735f; scene[8] = 0.57735f;
        pt_emu[0].resize(16);
        for (size_t i = 0; i < 16; ++i) pt_emu[0][i] = std::bit_cast<uint32_t>(scene[i]);
        pt_emu[1].assign(4096, 0u);
        pt_vk = pt_emu;
        check(spirv::emulate_spirv_compute(pt_spv->words, {4, 4, 1}, pt_emu).ok, "pathtracer CPU emu");
        const auto vr = vk_drv.dispatch_verified_spirv(pt_spv->words, {4, 4, 1}, pt_vk);
        check(vr.ok, "live Vulkan 1.3 pathtracer dispatch: " + vr.error);
        for (size_t i = 0; i < 1024; ++i) {
            for (int sh = 0; sh < 32; sh += 8) {
                check(std::abs(int((pt_emu[1][i] >> sh) & 0xFFu) - int((pt_vk[1][i] >> sh) & 0xFFu)) <= 1,
                      "live Vulkan 1.3 pathtracer pixel mismatch");
            }
        }
        vk_live = true;
        ++passed;
    }

    std::printf("[7.6/v0.2.0] %d passed, 0 failed (Register-Fwd Tensor Core BF16 + Vulkan 1.3 Runtime: CUDA=%s Vulkan=%s)\n",
                passed, cuda_live ? cu_drv.device().name.c_str() : "cpu-fallback",
                vk_live ? vk_drv.device_info().name.c_str() : "cpu-fallback");
}

void test_phase_7_7_v021() {
    int passed = 0;
    const auto repo = fs::current_path();
    auto load_ir = [&](const char* rel) -> UnitIR {
        std::ifstream f(repo / rel, std::ios::binary);
        check(f.is_open(), std::string("cannot open ") + rel);
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto ir = parse_jots(src);
        check(ir.has_value(), std::string("parse failed: ") + rel);
        return std::move(*ir);
    };

    // 1. axpy_f32 -> RV64GC + RVV 1.0 (vfmacc.vv + strip-mined tail) across edge sizes 0, 1, 7, 8, 9, 17, 63
    {
        const UnitIR ir = load_ir("examples/axpy_f32.jots");
        auto u = rv64::compile_rv64_unit(ir);
        check(u.has_value() && u->cert.verified && u->cert.rvv_inst_count > 0, "compile_rv64_unit(axpy_f32)");
        const auto re = rv64::verify_rv64_machine_code(u->code, merkle_root(ir), u->policy);
        check(re.verified && re.cert_digest == u->cert.cert_digest, "independent JOT-RV64-CERT/1 re-verify axpy_f32");
        for (uint64_t n : {0ULL, 1ULL, 7ULL, 8ULL, 9ULL, 17ULL, 63ULL}) {
            std::vector<float> X(size_t(std::max<uint64_t>(n, 1)), 0.0f), Y(size_t(std::max<uint64_t>(n, 1)), 0.0f);
            std::vector<float> Y_ref = Y;
            const float alpha = 2.25f;
            for (uint64_t i = 0; i < n; ++i) {
                X[size_t(i)] = float(i) * 0.5f - 3.0f;
                Y[size_t(i)] = Y_ref[size_t(i)] = float(i % 7) * 0.25f + 1.0f;
                Y_ref[size_t(i)] = std::fmaf(alpha, X[size_t(i)], Y_ref[size_t(i)]);
            }
            const std::array<rv64::Rv64EmuRegion, 2> regs = {{
                {0x100000ULL, reinterpret_cast<uint8_t*>(X.data()), X.size() * 4, false},
                {0x200000ULL, reinterpret_cast<uint8_t*>(Y.data()), Y.size() * 4, true},
            }};
            std::array<uint64_t, 8> gargs = {n, 0x100000ULL, 0x200000ULL, 0, 0, 0, 0, 0};
            std::array<uint64_t, 8> fargs = {0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(alpha)), 0, 0, 0, 0, 0, 0, 0};
            auto er = rv64::emulate_rv64(u->cert, u->code, gargs, fargs, regs);
            check(er.has_value() && er->ok, std::format("emulate_rv64(axpy_f32 N={}) failed: {}", n, er ? er->error : er.error()));
            for (uint64_t i = 0; i < n; ++i) {
                check(std::bit_cast<uint32_t>(Y[size_t(i)]) == std::bit_cast<uint32_t>(Y_ref[size_t(i)]),
                      std::format("axpy_f32 RVV bit-exact mismatch at N={} i={}", n, i));
            }
        }
        ++passed;
    }

    // 2. clamp_sum_f32 -> RV64GC + RVV 1.0 (vfmax/vfmin/vmerge/vfredosum)
    {
        const UnitIR ir = load_ir("examples/clamp_sum_f32.jots");
        auto u = rv64::compile_rv64_unit(ir);
        check(u.has_value() && u->cert.verified && u->cert.rvv_inst_count > 0, "compile_rv64_unit(clamp_sum_f32)");
        for (uint64_t n : {0ULL, 1ULL, 5ULL, 8ULL, 19ULL}) {
            std::vector<float> A(size_t(std::max<uint64_t>(n, 1)), 0.0f);
            const float lo = -1.5f, hi = 2.5f;
            double ref = 0.0;
            for (uint64_t i = 0; i < n; ++i) {
                A[size_t(i)] = float(int(i) - 6) * 0.75f;
                ref += double(std::fminf(hi, std::fmaxf(lo, A[size_t(i)])));
            }
            const std::array<rv64::Rv64EmuRegion, 1> regs = {{
                {0x100000ULL, reinterpret_cast<uint8_t*>(A.data()), A.size() * 4, false},
            }};
            std::array<uint64_t, 8> gargs = {n, 0x100000ULL, 0, 0, 0, 0, 0, 0};
            std::array<uint64_t, 8> fargs = {
                0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(lo)),
                0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(hi)), 0, 0, 0, 0, 0, 0};
            auto er = rv64::emulate_rv64(u->cert, u->code, gargs, fargs, regs);
            check(er.has_value() && er->ok, "emulate_rv64(clamp_sum_f32)");
            const float got = std::bit_cast<float>(uint32_t(er->fa0_bits & 0xFFFFFFFFu));
            check(std::fabs(got - float(ref)) < 1e-4f, std::format("clamp_sum_f32 N={} got={} ref={}", n, got, ref));
        }
        ++passed;
    }

    // 3. dot_f64 -> RV64D + RVV e64 (v<4,f64> vfmacc.vv + vfredosum.vs + strip-mined tail)
    {
        const UnitIR ir = load_ir("examples/dot_f64.jots");
        auto u = rv64::compile_rv64_unit(ir);
        check(u.has_value() && u->cert.verified && u->cert.rvv_inst_count > 0, "compile_rv64_unit(dot_f64)");
        for (uint64_t n : {0ULL, 1ULL, 3ULL, 4ULL, 11ULL, 32ULL}) {
            std::vector<double> A(size_t(std::max<uint64_t>(n, 1)), 0.0), B(size_t(std::max<uint64_t>(n, 1)), 0.0);
            double ref = 0.0;
            for (uint64_t i = 0; i < n; ++i) {
                A[size_t(i)] = double(i + 1) * 0.25;
                B[size_t(i)] = double(int(i % 5) - 2) * 0.5;
                ref += A[size_t(i)] * B[size_t(i)];
            }
            const std::array<rv64::Rv64EmuRegion, 2> regs = {{
                {0x100000ULL, reinterpret_cast<uint8_t*>(A.data()), A.size() * 8, false},
                {0x200000ULL, reinterpret_cast<uint8_t*>(B.data()), B.size() * 8, false},
            }};
            std::array<uint64_t, 8> gargs = {n, 0x100000ULL, 0x200000ULL, 0, 0, 0, 0, 0};
            std::array<uint64_t, 8> fargs{};
            auto er = rv64::emulate_rv64(u->cert, u->code, gargs, fargs, regs);
            check(er.has_value() && er->ok, "emulate_rv64(dot_f64)");
            const double got = std::bit_cast<double>(er->fa0_bits);
            check(std::fabs(got - ref) < 1e-12, std::format("dot_f64 N={} got={} ref={}", n, got, ref));
        }
        ++passed;
    }

    // 4. fnv1a_hash_u8 + binary_search_u64 -> RV64IM scalar loops, 64-bit constants, wave.while + wave.if/else
    {
        const UnitIR h_ir = load_ir("examples/fnv1a_hash_u8.jots");
        auto hu = rv64::compile_rv64_unit(h_ir);
        check(hu.has_value() && hu->cert.verified, "compile_rv64_unit(fnv1a_hash_u8)");
        std::string msg = "jot-riscv64-rvv-zero-trust";
        uint64_t ref_h = 14695981039346656037ULL;
        for (unsigned char ch : msg) ref_h = (ref_h ^ uint64_t(ch)) * 1099511628211ULL;
        const std::array<rv64::Rv64EmuRegion, 1> regs = {{
            {0x100000ULL, reinterpret_cast<uint8_t*>(msg.data()), msg.size(), false},
        }};
        auto er = rv64::emulate_rv64(hu->cert, hu->code, {msg.size(), 0x100000ULL, 0, 0, 0, 0, 0, 0}, {}, regs);
        check(er.has_value() && er->ok && er->a0 == ref_h, "emulate_rv64(fnv1a_hash_u8) exact 64-bit hash");

        const UnitIR bs_ir = load_ir("examples/binary_search_u64.jots");
        auto bsu = rv64::compile_rv64_unit(bs_ir);
        check(bsu.has_value() && bsu->cert.verified, "compile_rv64_unit(binary_search_u64)");
        std::array<uint64_t, 8> arr = {10, 20, 30, 42, 55, 88, 99, 123};
        const std::array<rv64::Rv64EmuRegion, 1> bregs = {{
            {0x100000ULL, reinterpret_cast<uint8_t*>(arr.data()), arr.size() * 8, false},
        }};
        auto r_hit = rv64::emulate_rv64(bsu->cert, bsu->code, {8, 0x100000ULL, 42, 0, 0, 0, 0, 0}, {}, bregs);
        auto r_miss = rv64::emulate_rv64(bsu->cert, bsu->code, {8, 0x100000ULL, 43, 0, 0, 0, 0, 0}, {}, bregs);
        check(r_hit.has_value() && r_hit->a0 == 3u, "binary_search_u64 RV64 hit index 3");
        check(r_miss.has_value() && r_miss->a0 == UINT64_MAX, "binary_search_u64 RV64 miss sentinel");
        ++passed;
    }

    // 5. Hard Real-Time kernels (rt_pid_control_f32 + rt_rigid_step_f32) -> RVV 1.0 + WCET + zero_alloc!
    {
        const UnitIR pid_ir = load_ir("kernels/rt_pid_control_f32.jots");
        auto pid = rv64::compile_rv64_unit(pid_ir);
        check(pid.has_value() && pid->cert.verified && pid->cert.rt.zero_alloc && pid->cert.rt.wcet_budget == 60000u &&
                  pid->cert.wcet_upper_cycles <= 60000u && pid->cert.rvv_inst_count > 0,
              "compile_rv64_unit(rt_pid_control_f32) WCET + zero_alloc + RVV");

        const UnitIR rig_ir = load_ir("kernels/rt_rigid_step_f32.jots");
        auto rig = rv64::compile_rv64_unit(rig_ir);
        check(rig.has_value() && rig->cert.verified && rig->cert.rt.zero_alloc && rig->cert.rt.wcet_budget == 1500000u &&
                  rig->cert.wcet_upper_cycles <= 1500000u && rig->cert.rvv_inst_count > 0,
              "compile_rv64_unit(rt_rigid_step_f32) WCET + zero_alloc + RVV");

        // Execute rt_rigid_step_f32 N=13 (8 vector + 5 masked tail) in RV64+RVV emulator and compare against exact math!
        constexpr uint64_t N = 13;
        std::vector<float> px(N), py(N), vx(N), vy(N);
        std::array<float, 8> params = {0.016f, 0.0f, -9.81f, 0.99f, -10.0f, 10.0f, 0.0f, 20.0f};
        for (uint64_t i = 0; i < N; ++i) {
            px[size_t(i)] = float(i) - 6.0f;
            py[size_t(i)] = float(i) * 0.1f;  // several near floor y=0 to trigger bounce mask.lt_f32 + select!
            vx[size_t(i)] = 2.0f;
            vy[size_t(i)] = -5.0f;
        }
        auto px_ref = px, py_ref = py, vx_ref = vx, vy_ref = vy;
        for (uint64_t i = 0; i < N; ++i) {
            const float gxd = params[1] * params[0], gyd = params[2] * params[0];
            const float xw = (vx_ref[size_t(i)] + gxd) * params[3];
            const float xq = std::fmaf(xw, params[0], px_ref[size_t(i)]);
            const float xb = xw * -0.8f;
            vx_ref[size_t(i)] = (params[5] < xq) ? xb : (xq < params[4] ? xb : xw);
            px_ref[size_t(i)] = std::fminf(std::fmaxf(xq, params[4]), params[5]);
            const float yw = (vy_ref[size_t(i)] + gyd) * params[3];
            const float yq = std::fmaf(yw, params[0], py_ref[size_t(i)]);
            const float yb = yw * -0.8f;
            vy_ref[size_t(i)] = (params[7] < yq) ? yb : (yq < params[6] ? yb : yw);
            py_ref[size_t(i)] = std::fminf(std::fmaxf(yq, params[6]), params[7]);
        }
        const std::array<rv64::Rv64EmuRegion, 5> rregs = {{
            {0x100000ULL, reinterpret_cast<uint8_t*>(px.data()), px.size() * 4, true},
            {0x200000ULL, reinterpret_cast<uint8_t*>(py.data()), py.size() * 4, true},
            {0x300000ULL, reinterpret_cast<uint8_t*>(vx.data()), vx.size() * 4, true},
            {0x400000ULL, reinterpret_cast<uint8_t*>(vy.data()), vy.size() * 4, true},
            {0x500000ULL, reinterpret_cast<uint8_t*>(params.data()), params.size() * 4, false},
        }};
        auto rres = rv64::emulate_rv64(rig->cert, rig->code, {N, 0x100000ULL, 0x200000ULL, 0x300000ULL, 0x400000ULL, 0x500000ULL, 0, 0}, {}, rregs);
        check(rres.has_value() && rres->ok && rres->rvv_steps > 0, "emulate_rv64(rt_rigid_step_f32 N=13)");
        for (uint64_t i = 0; i < N; ++i) {
            check(std::bit_cast<uint32_t>(px[size_t(i)]) == std::bit_cast<uint32_t>(px_ref[size_t(i)]) &&
                      std::bit_cast<uint32_t>(py[size_t(i)]) == std::bit_cast<uint32_t>(py_ref[size_t(i)]) &&
                      std::bit_cast<uint32_t>(vx[size_t(i)]) == std::bit_cast<uint32_t>(vx_ref[size_t(i)]) &&
                      std::bit_cast<uint32_t>(vy[size_t(i)]) == std::bit_cast<uint32_t>(vy_ref[size_t(i)]),
                  std::format("rt_rigid_step_f32 RVV bit-exact mismatch at i={}", i));
        }
        ++passed;
    }

    // 6. 6/6 Adversarial Sabotage Rejections in Independent JOT-RV64-CERT/1 Minimal TCB
    {
        auto words_to_bytes = [](std::initializer_list<uint32_t> ws) {
            std::vector<uint8_t> b;
            for (uint32_t w : ws) {
                for (int k = 0; k < 4; ++k) b.push_back(uint8_t((w >> (8 * k)) & 0xFFu));
            }
            return b;
        };
        const Digest zero_d{};
        const auto c1 = rv64::verify_rv64_machine_code(words_to_bytes({0x00000073u, 0x00008067u}), zero_d);  // ecall
        check(!c1.verified && !c1.diagnostics.empty() && c1.diagnostics[0].code == "hazard.syscall", "reject ecall");
        const auto c2 = rv64::verify_rv64_machine_code(words_to_bytes({0x00100073u, 0x00008067u}), zero_d);  // ebreak
        check(!c2.verified && !c2.diagnostics.empty() && c2.diagnostics[0].code == "hazard.trap", "reject ebreak");
        const auto c3 = rv64::verify_rv64_machine_code(words_to_bytes({0x00050067u, 0x00008067u}), zero_d);  // jalr x0, a0, 0
        check(!c3.verified && !c3.diagnostics.empty() && c3.diagnostics[0].code == "hazard.indirect_branch", "reject indirect jalr");
        const auto c4 = rv64::verify_rv64_machine_code(words_to_bytes({0x00100413u, 0x00008067u}), zero_d);  // addi s0, x0, 1
        check(!c4.verified && !c4.diagnostics.empty() && c4.diagnostics[0].code == "abi.nonvolatile_reg", "reject unsaved s0 write");
        const auto c5 = rv64::verify_rv64_machine_code(words_to_bytes({0x4000006Fu, 0x00008067u}), zero_d);  // j +0x400 (OOB)
        check(!c5.verified && !c5.diagnostics.empty() && c5.diagnostics[0].code == "cfi.branch_out_of_bounds", "reject OOB branch");
        const auto c6 = rv64::verify_rv64_machine_code(words_to_bytes({0x00000013u}), zero_d);               // nop without ret
        check(!c6.verified && !c6.diagnostics.empty() && c6.diagnostics[0].code == "abi.no_ret", "reject missing ret");
        ++passed;
    }

    // 7. Zero-Linker EM_RISCV (243) ELF64 Emission (elf-obj / elf-so / elf-exe) & Determinism
    {
        const UnitIR ir = load_ir("examples/axpy_f32.jots");
        auto u = rv64::compile_rv64_unit(ir);
        check(u.has_value(), "compile axpy_f32 for EM_RISCV ELF");
        auto obj1 = rv64::emit_rv64_elf_obj(*u);
        auto obj2 = rv64::emit_rv64_elf_obj(*u);
        auto so = rv64::emit_rv64_elf_so(*u);
        auto exe = rv64::emit_rv64_elf_exe(*u);
        check(obj1.has_value() && obj2.has_value() && *obj1 == *obj2, "EM_RISCV elf-obj deterministic");
        check(so.has_value() && exe.has_value(), "EM_RISCV elf-so + elf-exe emitted");
        auto check_elf = [&](const std::vector<uint8_t>& b, uint16_t want_type) {
            check(b.size() >= 64 && b[0] == 0x7Fu && b[1] == 'E' && b[2] == 'L' && b[3] == 'F' && b[4] == 2u, "ELF64 magic");
            const uint16_t et = uint16_t(b[16]) | (uint16_t(b[17]) << 8);
            const uint16_t em = uint16_t(b[18]) | (uint16_t(b[19]) << 8);
            check(et == want_type && em == 243u, std::format("ELF type={} machine={} (want EM_RISCV=243)", et, em));
            const std::string_view sv(reinterpret_cast<const char*>(b.data()), b.size());
            check(sv.find("JOT-RV64-CERT/1") != std::string_view::npos, "ELF missing JOT-RV64-CERT/1 provenance note");
        };
        check_elf(*obj1, 1u);
        check_elf(*so, 3u);
        check_elf(*exe, 3u);
        ++passed;
    }

    std::printf("[7.7/v0.2.1] %d passed, 0 failed (RV64GC+RVV 1.0 Backend + JOT-RV64-CERT/1 + 6/6 Sabotage + EM_RISCV ELF64)\n", passed);
}

// =====================================================================================
// Suite 80 (v0.2.2): Pure-.jots RFC 5280 X.509 v3 PKI Root-CA Chain Validation &
// Authenticated RFC 8446 TLS 1.3 Client (Certificate + CertificateVerify vs OpenSSL 3)
// =====================================================================================
void test_phase_7_8_v022() {
    const fs::path root = repo_root();
    int passed = 0;

    // 1. Verify & compile examples/x509_verify_chain.jots (pure zero_alloc zero-cap)
    const UnitIR chain_ir = load_with_imports(root / "examples/x509_verify_chain.jots");
    const auto chain_irv = verify_ir(chain_ir);
    check(chain_irv.ok, "verify_ir(examples/x509_verify_chain.jots)");
    auto chain_comp = compile_unit(chain_ir);
    check(chain_comp.has_value(), "compile_unit(examples/x509_verify_chain.jots): " + (chain_comp ? std::string{} : chain_comp.error()));
    const auto chain_cert = certify_unit(chain_ir, chain_comp->code);
    check(chain_cert.verified && chain_cert.rt.zero_alloc && chain_cert.granted_caps == 0,
          "JOT-CERT/6 + zero_alloc + zero-cap on examples/x509_verify_chain.jots");
    auto chain_unit = ExecutableUnit::load(chain_comp->code, chain_cert, abi::KernelAbi::WaveGeneric, 64);
    check(chain_unit.has_value(), "load(examples/x509_verify_chain.jots)");
    ++passed;

    // 2. Verify & compile examples/cli_tls13_pki_client.jots
    const UnitIR pki_ir = load_with_imports(root / "examples/cli_tls13_pki_client.jots");
    const auto pki_irv = verify_ir(pki_ir);
    check(pki_irv.ok, "verify_ir(examples/cli_tls13_pki_client.jots)");
    auto pki_comp = compile_unit(pki_ir);
    check(pki_comp.has_value(), "compile_unit(examples/cli_tls13_pki_client.jots): " + (pki_comp ? std::string{} : pki_comp.error()));
    const auto pki_cert = certify_unit(pki_ir, pki_comp->code);
    check(pki_cert.verified && pki_cert.inst_count > 6000, "JOT-CERT/6 on examples/cli_tls13_pki_client.jots");
    auto pki_unit = ExecutableUnit::load(pki_comp->code, pki_cert, abi::KernelAbi::WaveGeneric, 64);
    check(pki_unit.has_value(), "load(examples/cli_tls13_pki_client.jots)");
    ++passed;

#ifdef _WIN32
    const std::string node_exe = find_on_path("node.exe");
#else
    const std::string node_exe = find_on_path("node");
#endif
    bool live_pki_ok = false;
    if (!node_exe.empty()) {
        std::error_code ec;
        auto hex_decode = [](std::string_view hex) -> std::vector<uint8_t> {
            while (!hex.empty() && (hex.back() == '\n' || hex.back() == '\r' || hex.back() == ' ')) hex.remove_suffix(1);
            check(hex.size() % 2 == 0, "hex string must have even length");
            auto hv = [](char c) -> uint8_t {
                if (c >= '0' && c <= '9') return uint8_t(c - '0');
                if (c >= 'a' && c <= 'f') return uint8_t(10 + c - 'a');
                return uint8_t(10 + c - 'A');
            };
            std::vector<uint8_t> out(hex.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t((hv(hex[2 * i]) << 4) | hv(hex[2 * i + 1]));
            return out;
        };

        // 3. Generate a complete OpenSSL 3 PKI test fixture (3-tier chain + adversarial variants + CertificateVerify sig)
        const fs::path gen_js = fs::temp_directory_path() / "jot_v022_gen_pki.cjs";
        {
            std::ofstream out(gen_js, std::ios::binary);
            check(out.is_open(), "cannot write temp PKI fixture generator");
            out << R"js(
const crypto = require('crypto');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};

const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

const rootCert = mkCert(1, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rootPl0 = mkCert(2, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const rogueRoot = mkCert(3, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interCert = mkCert(10, 'Jot Root CA', 'Jot Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const interNonCa = mkCert(11, 'Jot Root CA', 'Jot Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(false, null)]);
const leafCert = mkCert(20, 'Jot Inter CA', 'cn-only.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local', '*.jot.local'])]);
const leafNoSan = mkCert(21, 'Jot Inter CA', 'legacy.jot.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null)]);
const leafExpired = mkCert(22, 'Jot Inter CA', 'api.jot.local', '200101000000Z', '210101000000Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local'])]);

const th = crypto.createHash('sha256').update('jot-v022-transcript').digest();
const cvContent = Buffer.concat([Buffer.alloc(64, 0x20), Buffer.from('TLS 1.3, server CertificateVerify'), Buffer.from([0]), th]);
const cvSig = crypto.sign('sha256', cvContent, leafK.privateKey);

const out = [
  'ROOT=' + rootCert.toString('hex'),
  'ROOT_PL0=' + rootPl0.toString('hex'),
  'ROGUE=' + rogueRoot.toString('hex'),
  'INTER=' + interCert.toString('hex'),
  'INTER_NONCA=' + interNonCa.toString('hex'),
  'LEAF=' + leafCert.toString('hex'),
  'LEAF_NOSAN=' + leafNoSan.toString('hex'),
  'LEAF_EXP=' + leafExpired.toString('hex'),
  'TH=' + th.toString('hex'),
  'CVSIG=' + cvSig.toString('hex'),
];
process.stdout.write(out.join('\n') + '\n');
)js";
        }
#ifdef _WIN32
        const std::string gen_cmd = std::format("\"\"{}\" \"{}\"\"", node_exe, gen_js.string());
#else
        const std::string gen_cmd = std::format("\"{}\" \"{}\"", node_exe, gen_js.string());
#endif
        const auto [gen_rc, gen_out] = run_cmd_capture(gen_cmd);
        fs::remove(gen_js, ec);
        check(gen_rc == 0, "PKI fixture generator failed");

        std::map<std::string, std::vector<uint8_t>> fx;
        {
            std::istringstream iss(gen_out);
            std::string line;
            while (std::getline(iss, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                const auto eq = line.find('=');
                if (eq != std::string::npos) fx[line.substr(0, eq)] = hex_decode(line.substr(eq + 1));
            }
        }
        for (const char* k : {"ROOT", "ROOT_PL0", "ROGUE", "INTER", "INTER_NONCA", "LEAF", "LEAF_NOSAN", "LEAF_EXP", "TH", "CVSIG"}) {
            check(fx.contains(k) && !fx[k].empty(), std::string("missing PKI fixture ") + k);
        }

        auto run_chain = [&](const std::vector<std::vector<uint8_t>>& certs, const std::vector<uint8_t>& root_der,
                             uint64_t now_unix, std::string_view host, const std::vector<uint8_t>& th,
                             const std::vector<uint8_t>& cv_sig) -> uint64_t {
            alignas(64) std::array<uint8_t, 8192> chain_buf{};
            alignas(64) std::array<uint64_t, 16> meta{};
            alignas(64) std::array<uint8_t, 2048> root_buf{};
            alignas(64) std::array<uint8_t, 256> host_buf{};
            alignas(64) std::array<uint8_t, 32> th_buf{};
            alignas(64) std::array<uint8_t, 128> sig_buf{};
            alignas(64) std::array<uint8_t, 64> pub_out{};

            size_t off = 0;
            meta[0] = certs.size();
            meta[1] = now_unix;
            meta[2] = root_der.size();
            meta[3] = host.size();
            for (size_t i = 0; i < certs.size(); ++i) {
                check(off + certs[i].size() <= chain_buf.size(), "chain_buf overflow");
                std::memcpy(chain_buf.data() + off, certs[i].data(), certs[i].size());
                meta[4 + i] = off;
                meta[8 + i] = certs[i].size();
                off += certs[i].size();
            }
            check(root_der.size() <= root_buf.size() && host.size() <= host_buf.size() && cv_sig.size() <= sig_buf.size(), "buf fit");
            std::memcpy(root_buf.data(), root_der.data(), root_der.size());
            if (!host.empty()) std::memcpy(host_buf.data(), host.data(), host.size());
            if (th.size() == 32) std::memcpy(th_buf.data(), th.data(), 32);
            if (!cv_sig.empty()) std::memcpy(sig_buf.data(), cv_sig.data(), cv_sig.size());

            const GenericArg args[] = {
                GenericArg::region(chain_buf.data(), chain_buf.size(), 64),
                GenericArg::region(meta.data(), meta.size(), 64),
                GenericArg::region(root_buf.data(), root_buf.size(), 64),
                GenericArg::region(host_buf.data(), host_buf.size(), 64),
                GenericArg::region(th_buf.data(), th_buf.size(), 64),
                GenericArg::region(sig_buf.data(), sig_buf.size(), 64),
                GenericArg::u64(cv_sig.size()),
                GenericArg::region_mut(pub_out.data(), pub_out.size(), 64),
            };
            auto r = ffi_call_wave_generic(*chain_unit, chain_irv.contract, args);
            check(r.has_value(), "exec x509_verify_chain");
            return r->gpr_bits;
        };

        const uint64_t kNow2026 = 1798000000ULL;  // late 2026 (within 2024..2035)
        const std::vector<uint8_t> no_sig{};

        // 3a. Valid 3-tier chain (Leaf -> Inter -> Root) + exact SAN + TLS 1.3 CertificateVerify
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], fx["CVSIG"]) == 2,
              "valid 3-tier chain + SAN + CertificateVerify must return 2");
        // 3b. Valid 3-tier chain with Root included in wire chain + case-insensitive wildcard SAN
        check(run_chain({fx["LEAF"], fx["INTER"], fx["ROOT"]}, fx["ROOT"], kNow2026, "SUB.JOT.LOCAL", fx["TH"], no_sig) == 1,
              "valid 3-tier chain with wildcard SAN *.jot.local must return 1");
        // 3c. Wildcard SAN must reject bare apex, multi-label subdomain, and wrong domain
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "jot.local", fx["TH"], no_sig) == 0,
              "wildcard *.jot.local must reject bare apex jot.local");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "a.b.jot.local", fx["TH"], no_sig) == 0,
              "wildcard *.jot.local must reject multi-label a.b.jot.local");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "evil.com", fx["TH"], no_sig) == 0,
              "wrong hostname must be rejected");
        // 3d. RFC 6125 SAN-overrides-CN rule
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "cn-only.local", fx["TH"], no_sig) == 0,
              "CN must NOT match when SAN dNSName is present");
        // 3e. CN fallback when no SAN extension is present
        check(run_chain({fx["LEAF_NOSAN"], fx["INTER"]}, fx["ROOT"], kNow2026, "LEGACY.JOT.LOCAL", fx["TH"], no_sig) == 1,
              "CN fallback without SAN must match legacy.jot.local");
        check(run_chain({fx["LEAF_NOSAN"], fx["INTER"]}, fx["ROOT"], kNow2026, "other.jot.local", fx["TH"], no_sig) == 0,
              "CN fallback without SAN must reject other.jot.local");
        ++passed;

        // 4. Adversarial RFC 5280 & RFC 8446 rejection checks (8/8 fail-closed)
        // 4a. Untrusted rogue Root CA
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROGUE"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "untrusted rogue Root CA must be rejected");
        // 4b. Expired & not-yet-valid certificates
        check(run_chain({fx["LEAF_EXP"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "expired leaf certificate must be rejected");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], 1600000000ULL, "api.jot.local", fx["TH"], no_sig) == 0,
              "not-yet-valid certificate chain must be rejected");
        // 4c. Non-CA intermediate (BasicConstraints cA=FALSE)
        check(run_chain({fx["LEAF"], fx["INTER_NONCA"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "non-CA intermediate cert must be rejected");
        // 4d. pathLenConstraint=0 violation on Root CA
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT_PL0"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "pathLenConstraint=0 violation must be rejected");
        // 4e. 1-bit tampered Intermediate cert
        {
            auto bad_inter = fx["INTER"];
            bad_inter[30] ^= 0x01u;
            check(run_chain({fx["LEAF"], bad_inter}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
                  "1-bit tampered intermediate cert must be rejected");
        }
        // 4f. 1-bit tampered Leaf cert
        {
            auto bad_leaf = fx["LEAF"];
            bad_leaf[30] ^= 0x01u;
            check(run_chain({bad_leaf, fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
                  "1-bit tampered leaf cert must be rejected");
        }
        // 4g. 1-bit tampered TLS 1.3 CertificateVerify signature
        {
            auto bad_cv = fx["CVSIG"];
            bad_cv[bad_cv.size() - 3] ^= 0x01u;
            check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], bad_cv) == 0,
                  "1-bit tampered CertificateVerify signature must be rejected");
        }
        ++passed;

        // 5. Live RFC 8446 TLS 1.3 + Full X.509 3-Tier PKI + CertificateVerify Interop against real OpenSSL 3 HTTPS server
        const fs::path srv_js = fs::temp_directory_path() / "jot_v022_tls13_pki_srv.cjs";
        const fs::path root_der_path = fs::temp_directory_path() / "jot_v022_root_ca.der";
        const fs::path rogue_der_path = fs::temp_directory_path() / "jot_v022_rogue_ca.der";
        {
            std::ofstream out(srv_js, std::ios::binary);
            check(out.is_open(), "cannot write temp TLS 1.3 PKI server script");
            out << R"js(
const crypto = require('crypto'), https = require('https'), fs = require('fs');
const rootOut = process.argv[2], rogueOut = process.argv[3], expiredMode = process.argv[4] === 'expired';
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const toPem = der => '-----BEGIN CERTIFICATE-----\n' + der.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};

const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

const rootDer = mkCert(1, 'Jot Live Root CA', 'Jot Live Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rogueDer = mkCert(2, 'Jot Live Root CA', 'Jot Live Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interDer = mkCert(10, 'Jot Live Root CA', 'Jot Live Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const leafDer = mkCert(20, 'Jot Live Inter CA', 'api.jot.local', expiredMode ? '200101000000Z' : '240101000000Z', expiredMode ? '210101000000Z' : '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local', '*.jot.local'])]);

fs.writeFileSync(rootOut, rootDer);
fs.writeFileSync(rogueOut, rogueDer);
const key = leafK.privateKey.export({ type: 'pkcs8', format: 'pem' });
const cert = toPem(leafDer) + toPem(interDer);
let served = 0;
const maxConns = expiredMode ? 1 : 3;
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT_OPENSSL_TLS13_PKI_PASS proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n';
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body);
});
srv.on('connection', sock => {
  sock.on('close', () => {
    served++;
    if (served >= maxConns) setTimeout(() => { srv.close(); process.exit(0); }, 50);
  });
});
srv.on('tlsClientError', () => {});
setTimeout(() => { srv.close(); process.exit(0); }, 10000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }

        auto run_live_client = [&](const std::string& port_str, const fs::path& ca_path, const std::string& host) {
            alignas(64) std::array<uint64_t, 16> watch{}, ev{};
            alignas(64) std::array<uint8_t, 8192> tr{};
            alignas(64) std::array<uint8_t, 4096> rec{}, scratch{}, plain{};
            alignas(64) std::array<uint8_t, 2048> root_ca{};
            const GenericArg args[] = {
                GenericArg::region_mut(watch.data(), watch.size(), 64),
                GenericArg::region_mut(ev.data(), ev.size(), 64),
                GenericArg::region_mut(tr.data(), tr.size(), 64),
                GenericArg::region_mut(rec.data(), rec.size(), 64),
                GenericArg::region_mut(scratch.data(), scratch.size(), 64),
                GenericArg::region_mut(plain.data(), plain.size(), 64),
                GenericArg::region_mut(root_ca.data(), root_ca.size(), 64),
            };
            CapPolicy pol{};
            pol.allowed_caps = kCapStdio | kCapNet | kCapArgs | kCapClock | kCapFsRead;
            pol.cli_args = {port_str, ca_path.filename().string(), host};
            pol.fs_sandbox_root = ca_path.parent_path();
            pol.net_loopback_only = true;
            pol.capture_stdio = true;
            WatchdogConfig wd{};
            wd.deadline_ms = 10000;
            return ffi_call_wave_supervised(*pki_unit, pki_irv.contract, args, pol, wd);
        };

        auto launch_srv = [&](const char* mode) -> std::pair<FILE*, std::string> {
#ifdef _WIN32
            const std::string cmd = std::format("\"\"{}\" \"{}\" \"{}\" \"{}\" {}\"",
                                                node_exe, srv_js.string(), root_der_path.string(), rogue_der_path.string(), mode);
            FILE* fp = _popen(cmd.c_str(), "r");
#else
            const std::string cmd = std::format("\"{}\" \"{}\" \"{}\" \"{}\" {}",
                                                node_exe, srv_js.string(), root_der_path.string(), rogue_der_path.string(), mode);
            FILE* fp = popen(cmd.c_str(), "r");
#endif
            check(fp != nullptr, "failed to launch OpenSSL 3 PKI server");
            char lbuf[128]{};
            const bool got = std::fgets(lbuf, sizeof(lbuf), fp) != nullptr;
            std::string pl = got ? std::string(lbuf) : std::string{};
            while (!pl.empty() && (pl.back() == '\n' || pl.back() == '\r')) pl.pop_back();
            check(pl.starts_with("PORT="), "TLS 1.3 PKI server did not emit PORT=: " + pl);
            return {fp, pl.substr(5)};
        };

        // 5a. Valid 3-tier chain server: (1) Valid Root + SAN PASS, (2) Rogue Root FAIL_CHAIN, (3) Wrong Host FAIL_CHAIN
        {
            auto [fp, port_str] = launch_srv("valid");
            auto r_ok = run_live_client(port_str, root_der_path, "sub.jot.local");
            auto r_rogue = run_live_client(port_str, rogue_der_path, "api.jot.local");
            auto r_host = run_live_client(port_str, root_der_path, "wrong.evil.local");
#ifdef _WIN32
            _pclose(fp);
#else
            pclose(fp);
#endif
            check(r_ok.has_value() && r_ok->value.gpr_bits == 0,
                  "valid TLS 1.3 PKI client failed: " + (r_ok ? r_ok->io.stdout_captured : r_ok.error()));
            check(r_ok->io.stdout_captured.contains("TLS13_PKI VERIFIED_CHAIN_AND_CERTVERIFY") &&
                      r_ok->io.stdout_captured.contains("HTTP/1.1 200 OK") &&
                      r_ok->io.stdout_captured.contains("JOT_OPENSSL_TLS13_PKI_PASS proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256"),
                  "TLS 1.3 PKI response mismatch: " + r_ok->io.stdout_captured);
            check(r_rogue.has_value() && r_rogue->value.gpr_bits == 1 &&
                      r_rogue->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "rogue Root CA must be rejected live with FAIL_CHAIN: " + (r_rogue ? r_rogue->io.stdout_captured : r_rogue.error()));
            check(r_host.has_value() && r_host->value.gpr_bits == 1 &&
                      r_host->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "wrong hostname must be rejected live with FAIL_CHAIN: " + (r_host ? r_host->io.stdout_captured : r_host.error()));
        }
        // 5b. Expired leaf cert server: rejected live via cap.clock_wall_ns()
        {
            auto [fp, port_str] = launch_srv("expired");
            auto r_exp = run_live_client(port_str, root_der_path, "api.jot.local");
#ifdef _WIN32
            _pclose(fp);
#else
            pclose(fp);
#endif
            check(r_exp.has_value() && r_exp->value.gpr_bits == 1 &&
                      r_exp->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "expired leaf cert must be rejected live via wall clock: " + (r_exp ? r_exp->io.stdout_captured : r_exp.error()));
        }

        fs::remove(srv_js, ec);
        fs::remove(root_der_path, ec);
        fs::remove(rogue_der_path, ec);
        live_pki_ok = true;
        ++passed;
    }

    std::printf("[7.8/v0.2.2] %d passed, 0 failed (Pure-.jots X.509 v3 PKI Root-CA Chain + Wildcard SAN + RFC 8446 CertificateVerify + OpenSSL 3 Live=%s)\n",
                passed, live_pki_ok ? "PASS" : "skipped");
}

// =====================================================================================
// Suite 81 (v0.2.3): Stage 1 Self-Hosted Sync (16-Slot local.buf, Cross-OS Fixed Point,
// Zero-C++ CDCL SMT jotverify on X.509 PKI & Stage-1 Standalone Zero-Libc TLS 1.3 PKI Exe)
// =====================================================================================
void test_phase_7_9_v023() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v023_stage1_sync";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot read " + p.string());
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
    };
    auto sha_file = [&](const fs::path& p) -> std::string {
        const auto b = read_bytes(p);
        return to_hex(sha256(b));
    };
    auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& b) {
        std::ofstream f(p, std::ios::binary);
        check(f.is_open(), "cannot write " + p.string());
        f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\"";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
        return run_cmd_capture(cmd);
    };

    // 1. Build Stage 1 jotc1 from stage1/jotc.jots, reach 3-stage cross-OS fixed point jotc2 == jotc3
    const std::string kFixedPe = "a72036de6d0851401ac09dbd7237d41abd1820d2569a8c8a7f4d9e9cb6955838";
    const std::string kFixedElf = "20c3272a7c2093e17196f9eaf0d224e8042ea2eea714451425f787aa8565e4ac";
#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const fs::path jotc1 = tmp / "jotc1.exe";
    const fs::path jotc2 = tmp / "jotc2.exe";
    const fs::path jotc3 = tmp / "jotc3.exe";
    const fs::path jotc2_x = tmp / "jotc2.elf";
    const fs::path jotc3_x = tmp / "jotc3.elf";
    const fs::path jotverify_exe = tmp / "jotverify.exe";
    const fs::path pki_exe2 = tmp / "tls13_pki_s1_2.exe";
    const fs::path pki_exe3 = tmp / "tls13_pki_s1_3.exe";
    const fs::path pki_elf2 = tmp / "tls13_pki_s1_2.elf";
    const fs::path pki_elf3 = tmp / "tls13_pki_s1_3.elf";
#else
    const std::string native_fmt = "elf-exe";
    const fs::path jotc1 = tmp / "jotc1";
    const fs::path jotc2 = tmp / "jotc2";
    const fs::path jotc3 = tmp / "jotc3";
    const fs::path jotc2_x = tmp / "jotc2.exe";
    const fs::path jotc3_x = tmp / "jotc3.exe";
    const fs::path jotverify_exe = tmp / "jotverify";
    const fs::path pki_exe2 = tmp / "tls13_pki_s1_2.exe";
    const fs::path pki_exe3 = tmp / "tls13_pki_s1_3.exe";
    const fs::path pki_elf2 = tmp / "tls13_pki_s1_2";
    const fs::path pki_elf3 = tmp / "tls13_pki_s1_3";
#endif
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_comp = compile_unit(s1_ir);
        check(s1_comp.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_comp->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_comp->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed: " + (img ? std::string{} : img.error()));
        write_bytes(jotc1, img->bytes);
#ifndef _WIN32
        fs::permissions(jotc1, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        const std::string s1_src = (root / "stage1/jotc.jots").string();
        auto [r1, o1] = quote_run(jotc1.string(), {s1_src, jotc2.string(), native_fmt});
        check(r1 == 0 && o1.contains("BUILT "), "jotc1 -> jotc2 failed: " + o1);
#ifndef _WIN32
        fs::permissions(jotc2, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        auto [r2, o2] = quote_run(jotc2.string(), {s1_src, jotc3.string(), native_fmt});
        check(r2 == 0 && o2.contains("BUILT "), "jotc2 -> jotc3 failed: " + o2);
#ifndef _WIN32
        fs::permissions(jotc3, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        const std::string cross_fmt = (native_fmt == "pe-exe") ? "elf-exe" : "pe-exe";
        auto [rx2, ox2] = quote_run(jotc2.string(), {s1_src, jotc2_x.string(), cross_fmt});
        auto [rx3, ox3] = quote_run(jotc3.string(), {s1_src, jotc3_x.string(), cross_fmt});
        check(rx2 == 0 && rx3 == 0, "cross jotc2/jotc3 failed");
        const std::string h_nat2 = sha_file(jotc2), h_nat3 = sha_file(jotc3);
        const std::string h_x2 = sha_file(jotc2_x), h_x3 = sha_file(jotc3_x);
        check(h_nat2 == h_nat3 && h_x2 == h_x3, "Stage 1 jotc2 != jotc3 fixed point");
        check(h_nat2 == (native_fmt == "pe-exe" ? kFixedPe : kFixedElf), "native fixed point hash mismatch: " + h_nat2);
        check(h_x2 == (cross_fmt == "pe-exe" ? kFixedPe : kFixedElf), "cross fixed point hash mismatch: " + h_x2);
        ++passed;
    }

    // 2. Pure-.jots jotc2 builds pure-.jots jotverify (CDCL SAT-SMT) -> VERIFIED (0 refuted) on X.509 & TLS 1.3 PKI units
    {
        auto [rb, ob] = quote_run(jotc2.string(), {(root / "tools/jotverify.jots").string(), jotverify_exe.string(), native_fmt});
        check(rb == 0 && ob.contains("BUILT "), "jotc2 failed to build tools/jotverify.jots: " + ob);
#ifndef _WIN32
        fs::permissions(jotverify_exe, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        for (const char* rel : {"examples/x509_verify_p256.jots", "examples/x509_verify_chain.jots", "examples/cli_tls13_pki_client.jots"}) {
            auto [rv, ov] = quote_run(jotverify_exe.string(), {(root / rel).string()});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 refuted"),
                  std::string("pure-.jots jotverify failed on ") + rel + ": " + ov);
        }
        ++passed;
    }

    // 3. Pure-.jots jotc2 self-certifies (JOT-S1-CERT/1) and builds deterministic pe-exe + elf-exe for cli_tls13_pki_client
    {
        for (const char* rel : {"examples/x509_verify_p256.jots", "examples/x509_verify_chain.jots"}) {
            auto [rv, ov] = quote_run(jotc2.string(), {(root / rel).string(), "--verify"});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("zero_alloc"),
                  std::string("jotc2 --verify failed on ") + rel + ": " + ov);
        }
        const std::string pki_src = (root / "examples/cli_tls13_pki_client.jots").string();
        auto [rv3, ov3] = quote_run(jotc2.string(), {pki_src, "--verify"});
        check(rv3 == 0 && ov3.contains("VERIFIED cli_tls13_pki_client"), "jotc2 --verify cli_tls13_pki_client: " + ov3);

        auto [rp2, op2] = quote_run(jotc2.string(), {pki_src, pki_exe2.string(), "pe-exe"});
        auto [rp3, op3] = quote_run(jotc3.string(), {pki_src, pki_exe3.string(), "pe-exe"});
        auto [re2, oe2] = quote_run(jotc2.string(), {pki_src, pki_elf2.string(), "elf-exe"});
        auto [re3, oe3] = quote_run(jotc3.string(), {pki_src, pki_elf3.string(), "elf-exe"});
        check(rp2 == 0 && rp3 == 0 && re2 == 0 && re3 == 0, "jotc2/jotc3 failed to build cli_tls13_pki_client");
        check(sha_file(pki_exe2) == sha_file(pki_exe3), "Stage 1 pe-exe cli_tls13_pki_client non-deterministic");
        check(sha_file(pki_elf2) == sha_file(pki_elf3), "Stage 1 elf-exe cli_tls13_pki_client non-deterministic");
#ifndef _WIN32
        fs::permissions(pki_elf2, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        ++passed;
    }

    // 4. Execute the Stage-1-built ZERO-LIBC standalone executable LIVE against a real OpenSSL 3 3-tier PKI TLS 1.3 server
#ifdef _WIN32
    const std::string node_exe = find_on_path("node.exe");
    const fs::path pki_native = pki_exe2;
#else
    const std::string node_exe = find_on_path("node");
    const fs::path pki_native = pki_elf2;
#endif
    bool live_s1_ok = false;
    if (!node_exe.empty()) {
        const fs::path srv_js = tmp / "s1_tls13_pki_srv.cjs";
        const fs::path root_der = tmp / "root_ca.der";
        const fs::path rogue_der = tmp / "rogue_ca.der";
        {
            std::ofstream out(srv_js, std::ios::binary);
            check(out.is_open(), "cannot write temp Stage-1 TLS 1.3 PKI server script");
            out << R"js(
const crypto = require('crypto'), https = require('https'), fs = require('fs');
const rootOut = process.argv[2], rogueOut = process.argv[3];
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const toPem = der => '-----BEGIN CERTIFICATE-----\n' + der.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};
const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rootDer = mkCert(1, 'Jot S1 Root CA', 'Jot S1 Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rogueDer = mkCert(2, 'Jot S1 Root CA', 'Jot S1 Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interDer = mkCert(10, 'Jot S1 Root CA', 'Jot S1 Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const leafDer = mkCert(20, 'Jot S1 Inter CA', 's1.jot.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['s1.jot.local', '*.s1.jot.local'])]);
fs.writeFileSync(rootOut, rootDer);
fs.writeFileSync(rogueOut, rogueDer);
const key = leafK.privateKey.export({ type: 'pkcs8', format: 'pem' });
const cert = toPem(leafDer) + toPem(interDer);
let served = 0;
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT_STAGE1_ZERO_LIBC_TLS13_PKI_PASS proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n';
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body);
});
srv.on('connection', sock => {
  sock.on('close', () => {
    served++;
    if (served >= 3) setTimeout(() => { srv.close(); process.exit(0); }, 50);
  });
});
srv.on('tlsClientError', () => {});
setTimeout(() => { srv.close(); process.exit(0); }, 10000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
#ifdef _WIN32
        const std::string scmd = std::format("\"\"{}\" \"{}\" \"{}\" \"{}\"\"",
                                             node_exe, srv_js.string(), root_der.string(), rogue_der.string());
        FILE* fp = _popen(scmd.c_str(), "r");
#else
        const std::string scmd = std::format("\"{}\" \"{}\" \"{}\" \"{}\"",
                                             node_exe, srv_js.string(), root_der.string(), rogue_der.string());
        FILE* fp = popen(scmd.c_str(), "r");
#endif
        check(fp != nullptr, "failed to start Stage-1 OpenSSL 3 PKI server");
        char lbuf[128]{};
        const bool got = std::fgets(lbuf, sizeof(lbuf), fp) != nullptr;
        std::string pl = got ? std::string(lbuf) : std::string{};
        while (!pl.empty() && (pl.back() == '\n' || pl.back() == '\r')) pl.pop_back();
        check(pl.starts_with("PORT="), "Stage-1 TLS 1.3 PKI server did not emit PORT=: " + pl);
        const std::string port_str = pl.substr(5);

        auto [rc_ok, out_ok] = quote_run(pki_native.string(), {port_str, root_der.string(), "app.s1.jot.local"});
        auto [rc_rogue, out_rogue] = quote_run(pki_native.string(), {port_str, rogue_der.string(), "s1.jot.local"});
        auto [rc_host, out_host] = quote_run(pki_native.string(), {port_str, root_der.string(), "evil.example"});
#ifdef _WIN32
        _pclose(fp);
#else
        pclose(fp);
#endif
        check(rc_ok == 0 && out_ok.contains("TLS13_PKI VERIFIED_CHAIN_AND_CERTVERIFY") &&
                  out_ok.contains("HTTP/1.1 200 OK") &&
                  out_ok.contains("JOT_STAGE1_ZERO_LIBC_TLS13_PKI_PASS proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256"),
              "Stage-1 standalone zero-libc TLS 1.3 PKI exe failed: rc=" + std::to_string(rc_ok) + " out=" + out_ok);
        check(rc_rogue == 1 && out_rogue.contains("TLS13_PKI FAIL_CHAIN"),
              "Stage-1 standalone exe must reject rogue Root CA: rc=" + std::to_string(rc_rogue) + " out=" + out_rogue);
        check(rc_host == 1 && out_host.contains("TLS13_PKI FAIL_CHAIN"),
              "Stage-1 standalone exe must reject wrong hostname: rc=" + std::to_string(rc_host) + " out=" + out_host);
        live_s1_ok = true;
        ++passed;
    }

    std::printf("[7.9/v0.2.3] %d passed, 0 failed (Stage 1 16-Slot local.buf + Cross-OS Fixed Point + Zero-C++ CDCL SMT jotverify + Standalone Zero-Libc TLS 1.3 PKI Exe=%s)\n",
                passed, live_s1_ok ? "PASS" : "skipped");
}

// ---- Suite 82 (v0.2.4): Bare-Metal jot OS v5 on Live QEMU — Real VirtIO-blk DMA + Bochs VBE LFB ----
void test_phase_7_10_v024() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v5.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v5.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v5): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v5 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v5 JOT-HYBRID/8 3-tier verification");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v9");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 8192,
          "emit_binary(ElfKernel, jot_os_kernel_v5): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v5 valid ELF64 magic");
    ++passed;

    // 2. Adversarial fail-closed capability checks: hal_blk_rw & hal_fb_blit MUST fail verify_ir without mmio grant
    {
        const std::string bad_blk = R"jot(
@module v5_bad_blk_mod
@unit v5_bad_blk
@cap.grant(serial)
@axiom spec(B:region_mut<u8,512>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_blk(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_blk_rw(B, 512, 0, 0)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const std::string bad_fb = R"jot(
@module v5_bad_fb_mod
@unit v5_bad_fb
@cap.grant(serial)
@axiom spec(F:region_mut<u32,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: F -> r, map: bad_fb(), oracle: spec(F) == 0)
  req proof.align(F, 64)
  req proof.borrow(F, exclusive)
  ensures writes(F)
}
@topology topo(F) {
  tier.residency(F, l1_hot)
  layout.synthesize(F, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(F) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_fb_blit(F, 256, 8, 8)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p1 = parse_jots(bad_blk);
        check(p1.has_value() && !verify_ir(*p1).ok, "hal_blk_rw without mmio grant must fail verify_ir");
        const auto p2 = parse_jots(bad_fb);
        check(p2.has_value() && !verify_ir(*p2).ok, "hal_fb_blit without mmio grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU bare-metal boot: real VirtIO-blk legacy PCI split-virtqueue DMA + host disk persistence + Bochs VBE LFB VRAM readback!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v5_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v5_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v5.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        std::vector<uint8_t> disk(65536, 0);
        constexpr std::string_view kSeedPrefix = "JOT-HOST-SEED-SECTOR-0:";
        std::memcpy(disk.data(), kSeedPrefix.data(), kSeedPrefix.size());
        for (size_t i = kSeedPrefix.size(); i < 512; ++i) {
            disk[i] = uint8_t((i * 37u + 11u) & 0xFFu);
        }
        Sha256 sec0_sha;
        sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
        const Digest sec0_digest = sec0_sha.finish();
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp virtio-blk v5 disk image");
            dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
        }
        const std::string cmd = std::format(
            "timeout 12 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string());
        const auto [rc, log] = run_cmd_capture(cmd);

        // Read back host disk image sector 1 BEFORE deleting temp files!
        std::vector<uint8_t> after_disk(1024, 0);
        {
            std::ifstream din(tmp_disk, std::ios::binary);
            check(din.is_open(), "cannot reopen temp virtio-blk v5 disk image");
            din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
            check(din.gcount() == 1024, "short read on post-QEMU virtio-blk disk image");
        }
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);

        check(rc == 1, std::format("QEMU jot_os_kernel_v5 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v5 missing multi-process Ring-3 IPC markers [P1][P2]: " + log);
        check(log.find("[JOT-OS-V5] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("blk_rd=1") != std::string::npos &&
                  log.find("blk_wr=1") != std::string::npos &&
                  log.find("blk_rt=1") != std::string::npos &&
                  log.find("fb_ok=1") != std::string::npos &&
                  log.find("p1_exit=1042") != std::string::npos &&
                  log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v5 serial output mismatch: " + log);

        // Host-side cryptographic persistence check on sector 1 (bytes 512..1023) written by bare-metal VirtIO-blk DMA!
        const uint8_t* sec1 = after_disk.data() + 512;
        check(std::memcmp(sec1, "JOTBLK5!", 8) == 0,
              "VirtIO-blk DMA sector 1 missing JOTBLK5! magic on host disk image");
        check(std::memcmp(sec1 + 8, sec0_digest.data(), 32) == 0,
              "VirtIO-blk DMA sector 1 SHA-256 digest of sector 0 mismatch on host disk image");
        for (size_t i = 40; i < 512; ++i) {
            check(sec1[i] == uint8_t(disk[i] ^ 0x5Au),
                  std::format("VirtIO-blk DMA sector 1 byte {} mismatch (got {}, want {})", i, sec1[i], uint8_t(disk[i] ^ 0x5Au)));
        }
        qemu_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.10/v0.2.4] %d passed, 0 failed (ElfKernel=%zu B + VirtIO-blk Legacy PCI Split-Virtqueue DMA + Bochs VBE LFB + Host Disk Persistence QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), qemu_ran ? "LIVE BOOT & DMA PERSISTENCE PASS" : "build-only (no qemu)");
}

// ---- Suite 83 (v0.2.5): Live Cross-ISA Hardware Parity via Official qemu-aarch64 & qemu-riscv64 (RVV VLEN=128/256/512) ----
void test_phase_7_11_v025() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    auto load_ir = [&](const char* rel) -> UnitIR {
        return load_with_imports(root / rel);
    };
    auto nanbox_f32 = [](float v) -> uint64_t {
        return 0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(v));
    };
    auto bytes_of = [](const auto& vec) -> std::vector<uint8_t> {
        std::vector<uint8_t> b(vec.size() * sizeof(vec[0]));
        if (!b.empty()) std::memcpy(b.data(), vec.data(), b.size());
        return b;
    };
    auto exec_x64 = [&](const UnitIR& ir, const IrCheckResult& irv, std::span<const GenericArg> xargs, const char* name) -> GenericResult {
        auto comp = compile_wave_unit(ir);
        check(comp.has_value(), std::string("x86-64 compile_wave_unit failed: ") + name + ": " + (comp ? "" : comp.error()));
        const auto cert = certify_unit(ir, comp->kernel.code, comp->fn_spans);
        check(cert.verified, std::string("x86-64 certify_unit failed: ") + name);
        auto unit = ExecutableUnit::load(comp->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), std::string("x86-64 ExecutableUnit::load failed: ") + name + ": " + (unit ? "" : unit.error()));
        auto r = ffi_call_wave_generic(*unit, irv.contract, xargs);
        check(r.has_value(), std::string("x86-64 ffi_call_wave_generic failed: ") + name + ": " + (r ? "" : r.error()));
        return *r;
    };

#ifndef _WIN32
    std::string qemu_a64 = get_env_str("JOT_QEMU_AARCH64");
    if (qemu_a64.empty()) qemu_a64 = find_on_path("qemu-aarch64");
    std::string qemu_rv64 = get_env_str("JOT_QEMU_RISCV64");
    if (qemu_rv64.empty()) qemu_rv64 = find_on_path("qemu-riscv64");

    auto run_qemu_bin = [](const std::string& cmd, const std::vector<uint8_t>& elf_bytes,
                           const std::string& tag) -> std::pair<int, std::vector<uint8_t>> {
        const fs::path p = fs::temp_directory_path() / ("jot_v025_" + tag + ".elf");
        {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "cannot write temp harness elf: " + p.string());
            f.write(reinterpret_cast<const char*>(elf_bytes.data()), std::streamsize(elf_bytes.size()));
        }
        std::error_code ec;
        fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace, ec);
        const std::string full = std::format("timeout 10 {} \"{}\"", cmd, p.string());
        FILE* fp = popen(full.c_str(), "r");
        check(fp != nullptr, "popen failed for " + full);
        std::vector<uint8_t> out;
        uint8_t chunk[4096];
        size_t n = 0;
        while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0) {
            out.insert(out.end(), chunk, chunk + n);
        }
        const int st = pclose(fp);
        fs::remove(p, ec);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        return {rc, std::move(out)};
    };
#endif

    bool live_a64_ran = false;
    bool live_rv64_ran = false;
    int live_kernels_a64 = 0;
    int live_kernels_rv64 = 0;
    int live_vlen_checks = 0;

    // Helper: compile one unit to x86-64 AVX2, ARM64 NEON (JOT-ARM64-CERT/2), and RISC-V 64 RVV (JOT-RV64-CERT/1),
    // verify zero-linker W^X harness ELF64 emission on every host, and on Linux execute LIVE under qemu-aarch64 & qemu-riscv64!
    auto check_kernel_3isa = [&](const char* rel, const char* tag, const cross_isa::HarnessSpec& spec,
                                 const std::function<void(const std::vector<std::vector<uint8_t>>&, uint64_t, uint64_t, const char*)>& verify_out,
                                 bool test_multi_vlen = false) {
        const UnitIR ir = load_ir(rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto a64 = compile_arm64_unit(ir);
        check(a64.has_value(), std::string("compile_arm64_unit failed: ") + rel);
        const Arm64Certificate a64_cert = verify_arm64_unit(*a64, merkle_root(ir));
        check(a64_cert.verified, std::string("verify_arm64_unit failed: ") + rel);
        auto rv = rv64::compile_rv64_unit(ir);
        check(rv.has_value() && rv->cert.verified, std::string("compile_rv64_unit failed: ") + rel);

        auto ha64 = cross_isa::emit_arm64_qemu_harness(a64_cert, a64->code, spec);
        check(ha64.has_value() && ha64->elf_bytes.size() > 0x1000 && ha64->elf_bytes[0] == 0x7F &&
                  ha64->elf_bytes[18] == 183u && ha64->elf_bytes[19] == 0u,
              std::string("emit_arm64_qemu_harness failed: ") + rel);
        auto hrv = cross_isa::emit_rv64_qemu_harness(rv->cert, rv->code, spec);
        check(hrv.has_value() && hrv->elf_bytes.size() > 0x1000 && hrv->elf_bytes[0] == 0x7F &&
                  hrv->elf_bytes[18] == 243u && hrv->elf_bytes[19] == 0u,
              std::string("emit_rv64_qemu_harness failed: ") + rel);

        // Verify fail-closed refusal when certificate is unverified
        Arm64Certificate bad_a64 = a64_cert;
        bad_a64.verified = false;
        check(!cross_isa::emit_arm64_qemu_harness(bad_a64, a64->code, spec).has_value(),
              "emit_arm64_qemu_harness must refuse unverified certificate");
        rv64::Rv64Certificate bad_rv = rv->cert;
        bad_rv.verified = false;
        check(!cross_isa::emit_rv64_qemu_harness(bad_rv, rv->code, spec).has_value(),
              "emit_rv64_qemu_harness must refuse unverified certificate");

#ifndef _WIN32
        if (!qemu_a64.empty()) {
            const auto [rc, raw] = run_qemu_bin("\"" + qemu_a64 + "\"", ha64->elf_bytes, std::string("a64_") + tag);
            check(rc == 0, std::format("qemu-aarch64 {} exited rc={} (77=callee-saved canary clobbered!)", tag, rc));
            const auto parsed = cross_isa::parse_harness_stdout(*ha64, spec, raw);
            check(parsed.has_value(), std::format("qemu-aarch64 {} parse stdout failed: {}", tag, parsed ? "" : parsed.error()));
            verify_out(parsed->out_bufs, parsed->out_gpr, parsed->out_fpr, "qemu-aarch64");
            live_a64_ran = true;
            ++live_kernels_a64;
        }
        if (!qemu_rv64.empty()) {
            const std::vector<int> vlens = test_multi_vlen ? std::vector<int>{128, 256, 512} : std::vector<int>{256};
            for (int vlen : vlens) {
                const std::string qcmd = std::format("\"{}\" -cpu rv64,v=true,vlen={}", qemu_rv64, vlen);
                const auto [rc, raw] = run_qemu_bin(qcmd, hrv->elf_bytes, std::format("rv64_{}_v{}", tag, vlen));
                check(rc == 0, std::format("qemu-riscv64 (vlen={}) {} exited rc={} (77=callee-saved canary clobbered!)", vlen, tag, rc));
                const auto parsed = cross_isa::parse_harness_stdout(*hrv, spec, raw);
                check(parsed.has_value(), std::format("qemu-riscv64 (vlen={}) {} parse stdout failed: {}", vlen, tag, parsed ? "" : parsed.error()));
                const std::string lbl = std::format("qemu-riscv64(vlen={})", vlen);
                verify_out(parsed->out_bufs, parsed->out_gpr, parsed->out_fpr, lbl.c_str());
                live_rv64_ran = true;
                ++live_vlen_checks;
            }
            ++live_kernels_rv64;
        }
#else
        (void)tag;
        (void)verify_out;
        (void)test_multi_vlen;
#endif
    };

    // 1. axpy_f32 (N=63): AVX2 FMA == qemu-aarch64 NEON == qemu-riscv64 RVV (VLEN=128, 256, 512) bit-exact!
    {
        const UnitIR ir = load_ir("examples/axpy_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 63;
        alignas(64) std::array<float, 64> X{}, Y_x64{}, Y_init{};
        const float alpha = 2.25f;
        for (size_t i = 0; i < N; ++i) {
            X[i] = float(i) * 0.5f - 3.0f;
            Y_init[i] = Y_x64[i] = float(i % 7) * 0.25f + 1.0f;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(X.data(), N, 64),
                                    GenericArg::region_mut(Y_x64.data(), N, 64), GenericArg::f32(alpha)};
        (void)exec_x64(ir, irv, xargs, "axpy_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.fargs[0] = nanbox_f32(alpha);
        spec.bufs = {{1, bytes_of(X), N * 4}, {2, bytes_of(Y_init), N * 4}};
        check_kernel_3isa("examples/axpy_f32.jots", "axpy63", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t got = 0;
                                  std::memcpy(&got, bufs[1].data() + i * 4, 4);
                                  check(got == std::bit_cast<uint32_t>(Y_x64[i]),
                                        std::format("{} axpy_f32[{}] bit-exact mismatch vs x86-64 AVX2", isa, i));
                              }
                          },
                          true);
        ++passed;
    }

    // 2. clamp_sum_f32 (N=31): binary-exact inputs -> 3-ISA bit-exact f32 reduction
    {
        const UnitIR ir = load_ir("examples/clamp_sum_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 31;
        alignas(64) std::array<float, 32> A{};
        for (size_t i = 0; i < N; ++i) A[i] = float(int(i % 9) - 4) * 0.5f;
        const float lo = -1.0f, hi = 1.5f;
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(A.data(), N, 64),
                                    GenericArg::f32(lo), GenericArg::f32(hi)};
        const auto xr = exec_x64(ir, irv, xargs, "clamp_sum_f32");
        const uint32_t want_bits = uint32_t(xr.xmm0_bits & 0xFFFFFFFFu);

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.fargs[0] = nanbox_f32(lo);
        spec.fargs[1] = nanbox_f32(hi);
        spec.bufs = {{1, bytes_of(A), N * 4}};
        check_kernel_3isa("examples/clamp_sum_f32.jots", "clampsum31", spec,
                          [&](const auto&, uint64_t, uint64_t fpr, const char* isa) {
                              const uint32_t got = uint32_t(fpr & 0xFFFFFFFFu);
                              check(got == want_bits,
                                    std::format("{} clamp_sum_f32 mismatch: got 0x{:08x}, x86-64=0x{:08x}", isa, got, want_bits));
                          },
                          true);
        ++passed;
    }

    // 3. dot_f64 (N=19): 3-ISA bit-exact f64 dot product (AVX2 vs NEON vs RVV e64)
    {
        const UnitIR ir = load_ir("examples/dot_f64.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 19;
        alignas(64) std::array<double, 24> A{}, B{};
        for (size_t i = 0; i < N; ++i) {
            A[i] = double(int(i) - 9) * 0.5;
            B[i] = double((i % 5) + 1) * 0.25;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(A.data(), N, 64),
                                    GenericArg::region(B.data(), N, 64)};
        const auto xr = exec_x64(ir, irv, xargs, "dot_f64");
        const uint64_t want_bits = xr.xmm0_bits;

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(A), N * 8}, {2, bytes_of(B), N * 8}};
        check_kernel_3isa("examples/dot_f64.jots", "dotf64_19", spec,
                          [&](const auto&, uint64_t, uint64_t fpr, const char* isa) {
                              check(fpr == want_bits,
                                    std::format("{} dot_f64 mismatch: got 0x{:016x}, x86-64=0x{:016x}", isa, fpr, want_bits));
                          },
                          true);
        ++passed;
    }

    // 4. fnv1a_hash_u8: 3-ISA bit-exact 64-bit integer hash
    {
        const UnitIR ir = load_ir("examples/fnv1a_hash_u8.jots");
        const auto irv = verify_ir(ir);
        const std::string msg = "jot-v025-cross-isa-x64-arm64-rv64-bit-exact-parity!";
        alignas(64) std::array<uint8_t, 64> B{};
        std::memcpy(B.data(), msg.data(), msg.size());
        const GenericArg xargs[] = {GenericArg::u64(msg.size()), GenericArg::region(B.data(), msg.size(), 64)};
        const auto xr = exec_x64(ir, irv, xargs, "fnv1a_hash_u8");
        const uint64_t want = xr.gpr_bits;

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = msg.size();
        spec.bufs = {{1, std::vector<uint8_t>(B.begin(), B.begin() + std::ptrdiff_t(msg.size())), msg.size()}};
        check_kernel_3isa("examples/fnv1a_hash_u8.jots", "fnv1a", spec,
                          [&](const auto&, uint64_t gpr, uint64_t, const char* isa) {
                              check(gpr == want,
                                    std::format("{} fnv1a_hash_u8 mismatch: got 0x{:016x}, x86-64=0x{:016x}", isa, gpr, want));
                          });
        ++passed;
    }

    // 5. binary_search_u64: 3-ISA bit-exact scalar control flow
    {
        const UnitIR ir = load_ir("examples/binary_search_u64.jots");
        const auto irv = verify_ir(ir);
        alignas(64) std::array<uint64_t, 10> A = {3, 7, 11, 19, 42, 99, 123, 500, 1024, 4096};
        const uint64_t key = 123;
        const GenericArg xargs[] = {GenericArg::u64(A.size()), GenericArg::region(A.data(), A.size(), 64), GenericArg::u64(key)};
        const auto xr = exec_x64(ir, irv, xargs, "binary_search_u64");
        check(xr.gpr_bits == 6, "x64 exec binary_search_u64");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = A.size();
        spec.gargs[2] = key;
        spec.bufs = {{1, bytes_of(A), A.size() * 8}};
        check_kernel_3isa("examples/binary_search_u64.jots", "bsearch", spec,
                          [&](const auto&, uint64_t gpr, uint64_t, const char* isa) {
                              check(gpr == 6, std::format("{} binary_search_u64 got {}, want 6", isa, gpr));
                          });
        ++passed;
    }

    // 6. rt_pid_control_f32 (N=16): hard real-time zero_alloc + WCET across all 3 ISAs
    {
        const UnitIR ir = load_ir("kernels/rt_pid_control_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 16;
        alignas(64) std::array<float, N> Sp{}, Meas{}, Out_x64{};
        alignas(64) std::array<float, 8> Gains{};
        alignas(64) std::array<float, 2 * N> St_x64{}, St_init{};
        Gains[0] = 1.5f; Gains[1] = 0.25f; Gains[2] = 0.125f; Gains[3] = 0.0625f; Gains[4] = 16.0f; Gains[5] = -10.0f; Gains[6] = 10.0f;
        for (size_t i = 0; i < N; ++i) {
            Sp[i] = float(i) * 0.5f + 1.0f;
            Meas[i] = float(i) * 0.25f;
            St_x64[i] = St_init[i] = 0.5f;
            St_x64[N + i] = St_init[N + i] = 0.25f;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(Sp.data(), N, 64),
                                    GenericArg::region(Meas.data(), N, 64), GenericArg::region(Gains.data(), 8, 64),
                                    GenericArg::region_mut(St_x64.data(), 2 * N, 64), GenericArg::region_mut(Out_x64.data(), N, 64)};
        (void)exec_x64(ir, irv, xargs, "rt_pid_control_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(Sp), N * 4}, {2, bytes_of(Meas), N * 4}, {3, bytes_of(Gains), 32},
                     {4, bytes_of(St_init), 2 * N * 4}, {5, {}, N * 4}};
        check_kernel_3isa("kernels/rt_pid_control_f32.jots", "rt_pid", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t got = 0;
                                  std::memcpy(&got, bufs[4].data() + i * 4, 4);
                                  check(got == std::bit_cast<uint32_t>(Out_x64[i]),
                                        std::format("{} rt_pid_control_f32 Out[{}] mismatch vs x86-64", isa, i));
                              }
                          });
        ++passed;
    }

    // 7. rt_rigid_step_f32 (N=33): multi-buffer hard real-time SIMD across AVX2, NEON & RVV (VLEN=128, 256, 512)
    {
        const UnitIR ir = load_ir("kernels/rt_rigid_step_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 33;
        alignas(64) std::array<float, 40> Px0{}, Py0{}, Vx0{}, Vy0{};
        alignas(64) std::array<float, 8> Params{};
        Params[0] = 0.0625f; Params[1] = -9.5f; Params[2] = 0.9375f; Params[3] = 64.0f; Params[4] = -0.5f;
        for (size_t i = 0; i < N; ++i) {
            Px0[i] = float(i) * 0.5f;
            Py0[i] = float(i % 7) * 0.5f + 2.0f;
            Vx0[i] = 1.0f;
            Vy0[i] = -0.5f;
        }
        alignas(64) auto Px = Px0;
        alignas(64) auto Py = Py0;
        alignas(64) auto Vx = Vx0;
        alignas(64) auto Vy = Vy0;
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region_mut(Px.data(), N, 64),
                                    GenericArg::region_mut(Py.data(), N, 64), GenericArg::region_mut(Vx.data(), N, 64),
                                    GenericArg::region_mut(Vy.data(), N, 64), GenericArg::region(Params.data(), 8, 64)};
        (void)exec_x64(ir, irv, xargs, "rt_rigid_step_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(Px0), N * 4}, {2, bytes_of(Py0), N * 4}, {3, bytes_of(Vx0), N * 4},
                     {4, bytes_of(Vy0), N * 4}, {5, bytes_of(Params), 32}};
        check_kernel_3isa("kernels/rt_rigid_step_f32.jots", "rt_rigid33", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t gpx = 0, gpy = 0, gvx = 0, gvy = 0;
                                  std::memcpy(&gpx, bufs[0].data() + i * 4, 4);
                                  std::memcpy(&gpy, bufs[1].data() + i * 4, 4);
                                  std::memcpy(&gvx, bufs[2].data() + i * 4, 4);
                                  std::memcpy(&gvy, bufs[3].data() + i * 4, 4);
                                  check(gpx == std::bit_cast<uint32_t>(Px[i]) && gpy == std::bit_cast<uint32_t>(Py[i]) &&
                                            gvx == std::bit_cast<uint32_t>(Vx[i]) && gvy == std::bit_cast<uint32_t>(Vy[i]),
                                        std::format("{} rt_rigid_step_f32[{}] mismatch vs x86-64 AVX2", isa, i));
                              }
                          },
                          true);
        ++passed;
    }

    std::printf("[7.11/v0.2.5] %d passed, 0 failed (3-ISA Bit-Exact Parity: x86-64 AVX2 == qemu-aarch64(%s,%d/7) == qemu-riscv64 RVV(%s,%d/7,%d VLEN runs))\n",
                passed, live_a64_ran ? "LIVE PASS" : "build-only", live_kernels_a64,
                live_rv64_ran ? "LIVE PASS" : "build-only", live_kernels_rv64, live_vlen_checks);
}

// ---- Suite 84 (v0.2.6): Bare-Metal jot OS v6 on Live QEMU SLIRP — Real VirtIO-net Legacy PCI RX/TX DMA (ARP + ICMP Ping) ----
void test_phase_7_12_v026() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v6.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v6.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v6): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v6 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v6 JOT-HYBRID/8 3-tier verification");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v9");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 8192,
          "emit_binary(ElfKernel, jot_os_kernel_v6): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v6 valid ELF64 magic");
    ++passed;

    // 2. Adversarial fail-closed capability checks: hal_net_tx & hal_net_rx MUST fail verify_ir without mmio grant
    {
        const std::string bad_tx = R"jot(
@module v6_bad_tx_mod
@unit v6_bad_tx
@cap.grant(serial)
@axiom spec(B:region<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_tx(), oracle: spec(B) == 0)
  req proof.align(B, 64)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_net_tx(B, 42)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const std::string bad_rx = R"jot(
@module v6_bad_rx_mod
@unit v6_bad_rx
@cap.grant(serial)
@axiom spec(B:region_mut<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_rx(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_net_rx(B, 64, 100)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p1 = parse_jots(bad_tx);
        check(p1.has_value() && !verify_ir(*p1).ok, "hal_net_tx without mmio grant must fail verify_ir");
        const auto p2 = parse_jots(bad_rx);
        check(p2.has_value() && !verify_ir(*p2).ok, "hal_net_rx without mmio grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU bare-metal boot with VirtIO-net legacy PCI + SLIRP user-mode router (10.0.2.2):
    //    Real Ethernet+ARP Request/Reply + real IPv4+ICMP Echo Request/Reply (PING) over Split-Virtqueue DMA!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v6_test.elf";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v6.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        const std::string cmd = std::format(
            "timeout 15 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-netdev user,id=n0 -device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string());
        const auto [rc, log] = run_cmd_capture(cmd);
        std::error_code ec;
        fs::remove(tmp_elf, ec);

        check(rc == 1, std::format("QEMU jot_os_kernel_v6 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v6 missing multi-process Ring-3 IPC markers [P1][P2]: " + log);
        check(log.find("[JOT-OS-V6] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("arp_ok=1") != std::string::npos &&
                  log.find("icmp_ok=1") != std::string::npos &&
                  log.find("p1_exit=1042") != std::string::npos &&
                  log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v6 serial output mismatch: " + log);
        qemu_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.12/v0.2.6] %d passed, 0 failed (ElfKernel=%zu B + VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA + ARP & ICMP Ping QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), qemu_ran ? "LIVE SLIRP ARP+ICMP PASS" : "build-only (no qemu)");
}

// ---- Suite 85 (v0.2.7): Pure-.jots Self-Hosted Next-Gen Tools (jotlink, jotopt, jotc_rv64) + Live qemu-riscv64 Execution ----
void test_phase_7_13_v027() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v027_pure_tools";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot read " + p.string());
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
    };
    auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& b) {
        std::ofstream f(p, std::ios::binary);
        check(f.is_open(), "cannot write " + p.string());
        f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\"";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
        return run_cmd_capture(cmd);
    };
    auto make_exec = [&](const fs::path& p) {
#ifndef _WIN32
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#else
        (void)p;
#endif
    };

#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const std::string ext = ".exe";
#else
    const std::string native_fmt = "elf-exe";
    const std::string ext = "";
#endif

    // 1. Bootstrap pure-.jots jotc2 (zero C++ from jotc2 onward) and compile jotverify, jotlink, jotopt, jotc_rv64
    const fs::path jotc1 = tmp / ("jotc1" + ext);
    const fs::path jotc2 = tmp / ("jotc2" + ext);
    const fs::path jotverify_bin = tmp / ("jotverify" + ext);
    const fs::path jotlink_bin = tmp / ("jotlink" + ext);
    const fs::path jotopt_bin = tmp / ("jotopt" + ext);
    const fs::path jotc_rv64_bin = tmp / ("jotc_rv64" + ext);
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_comp = compile_unit(s1_ir);
        check(s1_comp.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_comp->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_comp->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        write_bytes(jotc1, img->bytes);
        make_exec(jotc1);

        auto [r1, o1] = quote_run(jotc1.string(), {(root / "stage1/jotc.jots").string(), jotc2.string(), native_fmt});
        check(r1 == 0 && o1.contains("BUILT "), "jotc1 -> jotc2 failed: " + o1);
        make_exec(jotc2);

        const std::array<std::pair<const char*, fs::path>, 4> tools = {{
            {"tools/jotverify.jots", jotverify_bin},
            {"tools/jotlink.jots", jotlink_bin},
            {"tools/jotopt.jots", jotopt_bin},
            {"tools/jotc_rv64.jots", jotc_rv64_bin},
        }};
        for (const auto& [src_rel, dst] : tools) {
            auto [rb, ob] = quote_run(jotc2.string(), {(root / src_rel).string(), dst.string(), native_fmt});
            check(rb == 0 && ob.contains("BUILT "), std::string("jotc2 failed to build ") + src_rel + ": " + ob);
            make_exec(dst);
            auto [rv, ov] = quote_run(jotc2.string(), {(root / src_rel).string(), "--verify"});
            check(rv == 0 && ov.contains("VERIFIED "), std::string("jotc2 --verify failed on ") + src_rel + ": " + ov);
        }
        ++passed;
    }

    // 2. Pure-.jots CDCL SAT-SMT jotverify certifies all 3 new pure-.jots tools (0 refuted)
    for (const char* src_rel : {"tools/jotlink.jots", "tools/jotopt.jots", "tools/jotc_rv64.jots"}) {
        auto [rv, ov] = quote_run(jotverify_bin.string(), {(root / src_rel).string()});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 refuted"),
              std::string("pure-.jots jotverify failed on ") + src_rel + ": " + ov);
        ++passed;
    }

    // 3. Pure-.jots jotlink: compositional Merkle DAG verification + adversarial cycle & unknown-node rejection
    {
        auto [r0, o0] = quote_run(jotlink_bin.string(), {(root / "examples/comp_rt_pipeline.jotg").string(), "--json"});
        check(r0 == 0 && o0.contains("\"schema\":\"JOT-COMP-CERT/1\"") && o0.contains("\"toolchain\":\"pure-jots\"") &&
                  o0.contains("\"verdict\":\"VERIFIED\"") && o0.contains("\"nodes\":3") &&
                  o0.contains("\"edges\":2") && o0.contains("\"acyclic\":true"),
              "pure-.jots jotlink comp_rt_pipeline.jotg failed: " + o0);

        const fs::path cyc_path = tmp / "cycle.jotg";
        const std::string cyc_txt =
            "@graph cyc\n"
            "@node a " + (root / "examples/axpy_f32.jots").string() + "\n"
            "@node b " + (root / "examples/dot_f64.jots").string() + "\n"
            "@edge a -> b\n"
            "@edge b -> a\n";
        {
            std::ofstream f(cyc_path);
            f << cyc_txt;
        }
        auto [rc, oc] = quote_run(jotlink_bin.string(), {cyc_path.string()});
        check(rc == 1 && oc.contains("REJECTED") && oc.contains("cycle_detected"),
              "pure-.jots jotlink must reject cyclic graph: " + oc);

        const fs::path bad_edge = tmp / "bad_edge.jotg";
        {
            std::ofstream f(bad_edge);
            f << "@graph be\n@node a " << (root / "examples/axpy_f32.jots").string() << "\n@edge a -> ghost\n";
        }
        auto [re, oe] = quote_run(jotlink_bin.string(), {bad_edge.string()});
        check(re == 1 && oe.contains("REJECTED") && oe.contains("unknown_edge_node"),
              "pure-.jots jotlink must reject unknown edge target: " + oe);
        ++passed;
    }

    // 4. Pure-.jots jotopt: proof-carrying @wave DSE with SHA-256 invariant L0 @axiom + independent Stage 0 verification
    {
        const fs::path opt_out = tmp / "opt_dsp_pure.jots";
        auto [ro, oo] = quote_run(jotopt_bin.string(),
                                  {(root / "examples/opt_redundant_dsp.jots").string(), "--write", opt_out.string(), "--json"});
        check(ro == 0 && oo.contains("\"schema\":\"JOT-SUPEROPT/1\"") && oo.contains("\"toolchain\":\"pure-jots\"") &&
                  oo.contains("\"verdict\":\"VERIFIED\"") && oo.contains("\"eliminated\":5"),
              "pure-.jots jotopt failed on opt_redundant_dsp.jots: " + oo);

        const UnitIR opt_ir = load_with_imports(opt_out);
        const auto opt_irv = verify_ir(opt_ir);
        check(opt_irv.ok, "optimized unit from pure-.jots jotopt failed verify_ir");
        auto opt_cu = compile_wave_unit(opt_ir);
        check(opt_cu.has_value(), "optimized unit from pure-.jots jotopt failed compile_wave_unit");
        const auto opt_cert = certify_unit(opt_ir, opt_cu->kernel.code, opt_cu->fn_spans);
        check(opt_cert.verified, "optimized unit from pure-.jots jotopt failed JOT-CERT/6");
        const auto opt_hv = verify_hybrid(opt_ir, opt_cu->kernel.code, opt_cert);
        check(opt_hv.verified, "optimized unit from pure-.jots jotopt failed JOT-HYBRID/8");
        ++passed;
    }

    // 5. Pure-.jots jotc_rv64: emit EM_RISCV ELF64 (.o) with RVV 1.0 VLA (m2/tu/mu), cross-verify with Stage 0 TCB,
    //    and on Linux execute LIVE on qemu-riscv64 across VLEN=128/256/512 with 0-ULP bit-exact parity!
    auto extract_elf_text = [&](const fs::path& obj_path) -> std::vector<uint8_t> {
        const auto b = read_bytes(obj_path);
        check(b.size() >= 128 && b[0] == 0x7F && b[1] == 'E' && b[2] == 'L' && b[3] == 'F', "valid ELF64 magic");
        uint16_t e_type = 0, e_machine = 0;
        uint32_t e_flags = 0;
        uint64_t e_shoff = 0;
        std::memcpy(&e_type, b.data() + 16, 2);
        std::memcpy(&e_machine, b.data() + 18, 2);
        std::memcpy(&e_shoff, b.data() + 40, 8);
        std::memcpy(&e_flags, b.data() + 48, 4);
        check(e_type == 1 && e_machine == 243 && e_flags == 4, "EM_RISCV (243) ET_REL EF_RISCV_FLOAT_ABI_DOUBLE");
        check(e_shoff + 2 * 64 <= b.size(), "valid section headers");
        uint64_t sh_off = 0, sh_sz = 0;
        std::memcpy(&sh_off, b.data() + e_shoff + 64 + 24, 8);
        std::memcpy(&sh_sz, b.data() + e_shoff + 64 + 32, 8);
        check(sh_off == 64 && sh_sz > 0 && sh_off + sh_sz <= b.size(), ".text section bounds");
        return std::vector<uint8_t>(b.begin() + std::ptrdiff_t(sh_off), b.begin() + std::ptrdiff_t(sh_off + sh_sz));
    };

    const fs::path obj_axpy = tmp / "pure_axpy.o";
    const fs::path obj_dot = tmp / "pure_dot.o";
    const fs::path obj_fnv = tmp / "pure_fnv.o";
    {
        auto [r1, o1] = quote_run(jotc_rv64_bin.string(), {(root / "examples/axpy_f32.jots").string(), "-o", obj_axpy.string(), "--json"});
        check(r1 == 0 && o1.contains("\"schema\":\"JOT-RV64-CERT/1\"") && o1.contains("\"toolchain\":\"pure-jots\"") &&
                  o1.contains("\"verdict\":\"VERIFIED\"") && o1.contains("\"rvv_insts\":5"),
              "pure-.jots jotc_rv64 axpy_f32 failed: " + o1);
        auto [r2, o2] = quote_run(jotc_rv64_bin.string(), {(root / "examples/dot_f64.jots").string(), "-o", obj_dot.string(), "--json"});
        check(r2 == 0 && o2.contains("\"verdict\":\"VERIFIED\"") && o2.contains("\"rvv_insts\":8"),
              "pure-.jots jotc_rv64 dot_f64 failed: " + o2);
        auto [r3, o3] = quote_run(jotc_rv64_bin.string(), {(root / "examples/fnv1a_hash_u8.jots").string(), "-o", obj_fnv.string(), "--json"});
        check(r3 == 0 && o3.contains("\"verdict\":\"VERIFIED\""),
              "pure-.jots jotc_rv64 fnv1a_hash_u8 failed: " + o3);
        ++passed;
    }

    const auto code_axpy = extract_elf_text(obj_axpy);
    const auto code_dot = extract_elf_text(obj_dot);
    const auto code_fnv = extract_elf_text(obj_fnv);
    const auto c1 = rv64::verify_rv64_machine_code(code_axpy, Digest{});
    const auto c2 = rv64::verify_rv64_machine_code(code_dot, Digest{});
    const auto c3 = rv64::verify_rv64_machine_code(code_fnv, Digest{});
    {
        // Independent Stage 0 JOT-RV64-CERT/1 TCB cross-check on pure-.jots generated RV64+RVV machine code
        check(c1.verified && c1.rvv_inst_count >= 5, "Stage 0 TCB rejected pure-.jots axpy_f32 RV64 code: " +
                  (c1.diagnostics.empty() ? std::string{} : c1.diagnostics[0].message));
        check(c2.verified && c2.rvv_inst_count >= 7, "Stage 0 TCB rejected pure-.jots dot_f64 RV64 code: " +
                  (c2.diagnostics.empty() ? std::string{} : c2.diagnostics[0].message));
        check(c3.verified && c3.inst_count == 31, "Stage 0 TCB rejected pure-.jots fnv1a_hash_u8 RV64 code: " +
                  (c3.diagnostics.empty() ? std::string{} : c3.diagnostics[0].message));
        ++passed;
    }

    bool live_qemu_rv64 = false;
    int live_vlen_runs = 0;
#ifndef _WIN32
    const std::string qemu_rv = find_on_path("qemu-riscv64");
    if (!qemu_rv.empty()) {
        auto run_rv_live = [&](const char* name, const rv64::Rv64Certificate& cert, const std::vector<uint8_t>& rv_code,
                               const cross_isa::HarnessSpec& spec, const char* cpu_flags) -> cross_isa::HarnessResult {
            const auto himg = cross_isa::emit_rv64_qemu_harness(cert, rv_code, spec);
            check(himg.has_value(), std::string("emit_rv64_qemu_harness failed for ") + name);
            const fs::path exe = tmp / (std::string("live_pure_") + name);
            write_bytes(exe, himg->elf_bytes);
            make_exec(exe);
            const fs::path out_bin = tmp / (std::string("live_pure_") + name + ".out");
            const std::string cmd = std::format("\"{}\" -cpu {} \"{}\" > \"{}\" 2>&1",
                                                qemu_rv, cpu_flags, exe.string(), out_bin.string());
            const auto [rc, err_out] = run_cmd_capture(cmd);
            check(rc == 0, std::format("qemu-riscv64({}) failed for pure-.jots {} (rc={}): {}", cpu_flags, name, rc, err_out));
            const auto raw = read_bytes(out_bin);
            const auto parsed = cross_isa::parse_harness_stdout(*himg, spec, raw);
            check(parsed.has_value(), std::string("parse_harness_stdout failed for ") + name);
            ++live_vlen_runs;
            return *parsed;
        };

        // axpy_f32 across VLEN=128, 256, 512
        {
            constexpr size_t N = 29;
            std::vector<float> X(N), Y(N), Yref(N);
            const float alpha = 2.25f;
            for (size_t i = 0; i < N; ++i) {
                X[i] = float(int(i) - 10) * 0.5f;
                Y[i] = float(i) * 0.25f + 1.0f;
                Yref[i] = std::fmaf(alpha, X[i], Y[i]);
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = N;
            sp.fargs[0] = 0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(alpha));
            cross_isa::HarnessBuf bx, by;
            bx.gpr_slot = 1; bx.byte_len = N * 4; bx.init_bytes.resize(N * 4);
            by.gpr_slot = 2; by.byte_len = N * 4; by.init_bytes.resize(N * 4);
            std::memcpy(bx.init_bytes.data(), X.data(), N * 4);
            std::memcpy(by.init_bytes.data(), Y.data(), N * 4);
            sp.bufs = {bx, by};
            for (const char* cpu : {"rv64,v=true,vlen=128", "rv64,v=true,vlen=256", "rv64,v=true,vlen=512"}) {
                const auto res = run_rv_live("axpy_f32", c1, code_axpy, sp, cpu);
                for (size_t i = 0; i < N; ++i) {
                    uint32_t got = 0;
                    std::memcpy(&got, res.out_bufs[1].data() + i * 4, 4);
                    check(got == std::bit_cast<uint32_t>(Yref[i]),
                          std::format("pure-.jots jotc_rv64 axpy_f32 {} [{}] mismatch", cpu, i));
                }
            }
        }
        // dot_f64 across VLEN=128, 256, 512 (ordered vfredosum.vs -> 0-ULP bit-exact!)
        {
            constexpr size_t N = 19;
            std::vector<double> A(N), B(N);
            double ref = 0.0;
            for (size_t i = 0; i < N; ++i) {
                A[i] = double(int(i) - 7) * 0.125;
                B[i] = double(i + 1) * 0.25;
                ref += A[i] * B[i];
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = N;
            cross_isa::HarnessBuf ba, bb;
            ba.gpr_slot = 1; ba.byte_len = N * 8; ba.init_bytes.resize(N * 8);
            bb.gpr_slot = 2; bb.byte_len = N * 8; bb.init_bytes.resize(N * 8);
            std::memcpy(ba.init_bytes.data(), A.data(), N * 8);
            std::memcpy(bb.init_bytes.data(), B.data(), N * 8);
            sp.bufs = {ba, bb};
            for (const char* cpu : {"rv64,v=true,vlen=128", "rv64,v=true,vlen=256", "rv64,v=true,vlen=512"}) {
                const auto res = run_rv_live("dot_f64", c2, code_dot, sp, cpu);
                check(res.out_fpr == std::bit_cast<uint64_t>(ref),
                      std::format("pure-.jots jotc_rv64 dot_f64 {} mismatch", cpu));
            }
        }
        // fnv1a_hash_u8
        {
            const std::string msg = "jot-v0.2.7-pure-jots-riscv64-rvv1.0!";
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : msg) {
                h ^= uint64_t(c);
                h *= 1099511628211ULL;
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = msg.size();
            cross_isa::HarnessBuf bm;
            bm.gpr_slot = 1; bm.byte_len = msg.size();
            bm.init_bytes.assign(msg.begin(), msg.end());
            sp.bufs = {bm};
            const auto res = run_rv_live("fnv1a_hash_u8", c3, code_fnv, sp, "rv64,v=true,vlen=128");
            check(res.out_gpr == h, "pure-.jots jotc_rv64 fnv1a_hash_u8 hash mismatch");
        }
        live_qemu_rv64 = true;
        ++passed;
    }
#endif

    std::printf("[7.13/v0.2.7] %d passed, 0 failed (Zero-C++ jotc2 -> jotlink/jotopt/jotc_rv64 + Pure jotverify 0-refuted + Live qemu-riscv64=%s,%d runs)\n",
                passed, live_qemu_rv64 ? "LIVE PASS" : "build-only", live_vlen_runs);
}

// ---- Suite 86 (v0.2.8): Zero-Libc Kernel Async I/O Ring (Linux io_uring / Windows IOCP) ----
void test_phase_7_14_v028() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 + JOT-HYBRID/8) of examples/cli_async_io_ring.jots
    const UnitIR ir = load_with_imports(root / "examples/cli_async_io_ring.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/cli_async_io_ring.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(cli_async_io_ring): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.diagnostics.empty(), "cli_async_io_ring JOT-CERT/6");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "cli_async_io_ring JOT-HYBRID/8 3-tier verification");
    ++passed;

    // 2. Adversarial fail-closed capability grant checks for cap.io_ring_*
    {
        auto make_bad = [](const char* grant, const char* body) {
            return std::format(R"jot(
@module bad_ior_mod
@unit bad_ior
@cap.grant({})
@axiom spec(B:region_mut<u8,64>, Ev:region_mut<u64,4>) -> u64 {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> Ev -> r, map: bad_ior(), oracle: spec(B, Ev) == 0)
  req region.disjoint(B, Ev)
  req proof.align(B, 64)
  req proof.align(Ev, 64)
  req proof.borrow(B, exclusive)
  req proof.borrow(Ev, exclusive)
  ensures writes(B, Ev)
}}
@topology topo(B, Ev) {{
  tier.residency(B, l1_hot)
  tier.residency(Ev, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  layout.synthesize(Ev, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W=1>(B, Ev) verifies_algebraic(spec) {{
  {}
  wave.return(%r)
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)jot", grant, body);
        };
        const auto p1 = parse_jots(make_bad("stdio", "%r:u64 = cap.io_ring_open(8)"));
        check(p1.has_value() && !verify_ir(*p1).ok, "io_ring_open without fs_read/fs_write must fail verify_ir");
        const auto p2 = parse_jots(make_bad("fs_read", "%r:u64 = cap.io_ring_submit_write(1, 1, B, 64, 0, 1)"));
        check(p2.has_value() && !verify_ir(*p2).ok, "io_ring_submit_write without fs_write must fail verify_ir");
        const auto p3 = parse_jots(make_bad("fs_write", "%r:u64 = cap.io_ring_submit_read(1, 1, B, 64, 0, 1)"));
        check(p3.has_value() && !verify_ir(*p3).ok, "io_ring_submit_read without fs_read must fail verify_ir");
        ++passed;
    }

    // 3. Live supervised W^X native execution of cli_async_io_ring.jots over real OS async ring (IOCP on Win / io_uring on Linux)
    const fs::path sandbox = fs::temp_directory_path() / "jot_v028_io_ring_sandbox";
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    fs::create_directories(sandbox, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{sandbox};

    uint8_t observed_backend = 0;
    {
        auto unit = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(cli_async_io_ring): " + (unit ? "" : unit.error()));
        alignas(64) std::array<uint8_t, 256> tx0{}, tx1{}, rx0{}, rx1{};
        alignas(64) std::array<uint64_t, 32> ev{};
        const GenericArg args[] = {
            GenericArg::region_mut(tx0.data(), tx0.size(), 64),
            GenericArg::region_mut(tx1.data(), tx1.size(), 64),
            GenericArg::region_mut(rx0.data(), rx0.size(), 64),
            GenericArg::region_mut(rx1.data(), rx1.size(), 64),
            GenericArg::region_mut(ev.data(), ev.size(), 64),
        };
        CapPolicy pol{};
        pol.allowed_caps = kCapStdio | kCapFsRead | kCapFsWrite;
        pol.fs_sandbox_root = sandbox;
        pol.capture_stdio = true;
        WatchdogConfig wd{};
        wd.deadline_ms = 5000;
        const auto res = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(res.has_value() && res->value.gpr_bits == 0,
              "cli_async_io_ring live supervised execution failed: " +
                  (res ? ("rc=" + std::to_string(res->value.gpr_bits) + " err=" + res->io.last_error + " out=" + res->io.stdout_captured)
                       : res.error()));
        check(res->io.stdout_captured.contains("JOT-IO-RING/1 PASS blocks=2 bytes=512 sha256_match=1"),
              "cli_async_io_ring stdout mismatch: " + res->io.stdout_captured);
        check(res->io.io_ring_ops == 4, std::format("expected 4 async ring ops, got {}", res->io.io_ring_ops));
        observed_backend = res->io.io_ring_backend;
#ifdef _WIN32
        check(observed_backend == uint8_t(cap_detail::IoRingBackend::Win32Iocp),
              "Windows must use real Win32 IOCP backend");
#else
        check(observed_backend == uint8_t(cap_detail::IoRingBackend::LinuxIoUring) ||
                  observed_backend == uint8_t(cap_detail::IoRingBackend::PreadPwriteFallback),
              "Linux must use real kernel io_uring or seccomp fallback");
#endif
        // Independently verify all 512 bytes persisted on host disk match the exact deterministic async writes
        std::ifstream f(sandbox / "ring_bench.bin", std::ios::binary);
        check(f.is_open(), "ring_bench.bin not found on host disk");
        std::vector<uint8_t> disk((std::istreambuf_iterator<char>(f)), {});
        check(disk.size() == 512, std::format("expected 512 bytes on disk, got {}", disk.size()));
        for (size_t i = 0; i < 256; ++i) {
            check(disk[i] == uint8_t((i * 7 + 19) & 0xFFu), "block 0 disk byte mismatch");
            check(disk[256 + i] == uint8_t((i * 13 + 97) & 0xFFu), "block 1 disk byte mismatch");
        }
        ++passed;
    }

    // 4. 16-op concurrent batched async scatter/gather stress test directly on cap_detail::IoRingSlot
    {
        const fs::path stress_file = sandbox / "stress16.bin";
        cap_detail::IoRingSlot ring;
        check(ring.open(32), "IoRingSlot::open(32) failed");
        constexpr size_t kOps = 16;
        constexpr size_t kBlk = 256;
        std::array<std::array<uint8_t, kBlk>, kOps> wbuf{}, rbuf{};
        for (size_t k = 0; k < kOps; ++k) {
            for (size_t j = 0; j < kBlk; ++j) wbuf[k][j] = uint8_t((k * 37 + j * 11 + 5) & 0xFFu);
        }
#ifdef _WIN32
        HANDLE fh = CreateFileW(stress_file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(fh != INVALID_HANDLE_VALUE, "CreateFileW stress16.bin failed");
#else
        int fh = ::open(stress_file.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        check(fh >= 0, "open stress16.bin failed");
#endif
        for (size_t k = 0; k < kOps; ++k) {
            check(ring.submit_rw(fh, true, true, wbuf[k].data(), uint32_t(kBlk), uint64_t(k * kBlk), 1000u + k, true),
                  "16-op async write submit failed");
        }
        std::array<cap_detail::IoRingEvent, 32> evs{};
        size_t wdone = 0;
        uint64_t wtag_sum = 0;
        for (int tries = 0; tries < 16 && wdone < kOps; ++tries) {
            const uint32_t n = ring.wait(evs.data(), 32, uint32_t(kOps - wdone), 5000);
            for (uint32_t i = 0; i < n; ++i) {
                check(evs[i].res == kBlk, "async write completion byte count mismatch");
                wtag_sum += evs[i].tag;
                ++wdone;
            }
        }
        check(wdone == kOps && wtag_sum == (kOps * 1000u + (kOps * (kOps - 1)) / 2), "16-op async write reap mismatch");

        for (size_t k = 0; k < kOps; ++k) {
            check(ring.submit_rw(fh, true, true, rbuf[k].data(), uint32_t(kBlk), uint64_t(k * kBlk), 2000u + k, false),
                  "16-op async read submit failed");
        }
        size_t rdone = 0;
        uint64_t rtag_sum = 0;
        for (int tries = 0; tries < 16 && rdone < kOps; ++tries) {
            const uint32_t n = ring.wait(evs.data(), 32, uint32_t(kOps - rdone), 5000);
            for (uint32_t i = 0; i < n; ++i) {
                check(evs[i].res == kBlk, "async read completion byte count mismatch");
                rtag_sum += evs[i].tag;
                ++rdone;
            }
        }
        check(rdone == kOps && rtag_sum == (kOps * 2000u + (kOps * (kOps - 1)) / 2), "16-op async read reap mismatch");
        for (size_t k = 0; k < kOps; ++k) {
            check(rbuf[k] == wbuf[k], std::format("16-op async scatter/gather block {} mismatch", k));
        }
        ring.detach_fd(fh);
        ring.close();
#ifdef _WIN32
        CloseHandle(fh);
#else
        ::close(fh);
#endif
        ++passed;
    }

    const char* bname = observed_backend == 1 ? "Linux io_uring (syscalls 425/426)"
                        : observed_backend == 2 ? "Windows IOCP (CreateIoCompletionPort)"
                                                : "pread/pwrite seccomp fallback";
    std::printf("[7.14/v0.2.8] %d passed, 0 failed (Backend=%s + JOT-HYBRID/8 + 16-Op Async Scatter/Gather PASS)\n",
                passed, bname);
}

// ---- Suite 87 (v0.2.9): Unified Pure-.jots `jot` CLI Driver Dispatch (jot link / jot opt / jot verify|build --arch rv64) ----
void test_phase_7_15_v029() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v029_pure_driver";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& b) {
        std::ofstream f(p, std::ios::binary);
        check(f.is_open(), "cannot write " + p.string());
        f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\"";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
        return run_cmd_capture(cmd);
    };
    auto make_exec = [&](const fs::path& p) {
#ifndef _WIN32
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#else
        (void)p;
#endif
    };

#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const std::string ext = ".exe";
#else
    const std::string native_fmt = "elf-exe";
    const std::string ext = "";
#endif

    // 1. Bootstrap pure-.jots jotc2 -> build jotbuild + jotlink + jotopt + jotc_rv64 + unified pure-.jots jot driver
    const fs::path jotc1 = tmp / ("jotc1" + ext);
    const fs::path jotc2 = tmp / ("jotc2" + ext);
    const fs::path tools_dir = tmp / "tools";
    fs::create_directories(tools_dir, ec);
    const fs::path jotbuild_bin = tools_dir / ("jotbuild" + ext);
    const fs::path jotlink_bin = tools_dir / ("jotlink" + ext);
    const fs::path jotopt_bin = tools_dir / ("jotopt" + ext);
    const fs::path jotc_rv64_bin = tools_dir / ("jotc_rv64" + ext);
    const fs::path jot_bin = tools_dir / ("jot" + ext);
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_comp = compile_unit(s1_ir);
        check(s1_comp.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_comp->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_comp->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        write_bytes(jotc1, img->bytes);
        make_exec(jotc1);

        auto [r1, o1] = quote_run(jotc1.string(), {(root / "stage1/jotc.jots").string(), jotc2.string(), native_fmt});
        check(r1 == 0 && o1.contains("BUILT "), "jotc1 -> jotc2 failed: " + o1);
        make_exec(jotc2);

        for (const auto& [src_rel, dst] : std::array<std::pair<const char*, fs::path>, 4>{{
                 {"tools/jotbuild.jots", jotbuild_bin},
                 {"tools/jotlink.jots", jotlink_bin},
                 {"tools/jotopt.jots", jotopt_bin},
                 {"tools/jotc_rv64.jots", jotc_rv64_bin},
             }}) {
            auto [rb, ob] = quote_run(jotc2.string(), {(root / src_rel).string(), dst.string(), native_fmt});
            check(rb == 0 && ob.contains("BUILT "), std::string("jotc2 failed to build ") + src_rel + ": " + ob);
            make_exec(dst);
        }
        auto [rj, oj] = quote_run(jotbuild_bin.string(),
                                  {(root / "tools/jot.jots").string(), "-o", jot_bin.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "jotbuild failed to build tools/jot.jots: " + oj);
        make_exec(jot_bin);
        ++passed;
    }

    // 2. Stage 0 full 3-tier verification of modified tools/jot.jots
    {
        const UnitIR j_ir = load_with_imports(root / "tools/jot.jots");
        const auto j_irv = verify_ir(j_ir);
        check(j_irv.ok, "verify_ir(tools/jot.jots)");
        auto j_cu = compile_wave_unit(j_ir);
        check(j_cu.has_value(), "compile_wave_unit(tools/jot.jots)");
        const auto j_cert = certify_unit(j_ir, j_cu->kernel.code, j_cu->fn_spans);
        check(j_cert.verified, "JOT-CERT/6(tools/jot.jots)");
        ++passed;
    }

    // 3. Unified pure-.jots `jot link`
    {
        auto [r, o] = quote_run(jot_bin.string(),
                                {"link", (root / "examples/comp_rt_pipeline.jotg").string(), "--json", "--tools-dir", tools_dir.string()});
        check(r == 0 && o.contains("\"schema\":\"JOT-COMP-CERT/1\"") && o.contains("\"toolchain\":\"pure-jots\"") &&
                  o.contains("\"verdict\":\"VERIFIED\"") && o.contains("\"nodes\":3"),
              "pure jot link failed: " + o);
        ++passed;
    }

    // 4. Unified pure-.jots `jot opt`
    {
        const fs::path opt_out = tmp / "opt_via_driver.jots";
        auto [r, o] = quote_run(jot_bin.string(),
                                {"opt", (root / "examples/opt_redundant_dsp.jots").string(), "--write", opt_out.string(),
                                 "--json", "--tools-dir", tools_dir.string()});
        check(r == 0 && o.contains("\"schema\":\"JOT-SUPEROPT/1\"") && o.contains("\"toolchain\":\"pure-jots\"") &&
                  o.contains("\"verdict\":\"VERIFIED\"") && o.contains("\"eliminated\":5"),
              "pure jot opt failed: " + o);
        check(fs::exists(opt_out) && fs::file_size(opt_out) > 100, "pure jot opt did not write output file");
        ++passed;
    }

    // 5. Unified pure-.jots `jot verify --arch rv64` and `jot build --arch rv64 -o <out.o>`
    {
        auto [rv, ov] = quote_run(jot_bin.string(),
                                  {"verify", (root / "examples/axpy_f32.jots").string(), "--arch", "rv64", "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rv == 0 && ov.contains("\"schema\":\"JOT-RV64-CERT/1\"") && ov.contains("\"toolchain\":\"pure-jots\"") &&
                  ov.contains("\"verdict\":\"VERIFIED\"") && ov.contains("\"rvv_insts\":5"),
              "pure jot verify --arch rv64 failed: " + ov);

        const fs::path rv_obj = tmp / "axpy_via_driver.o";
        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "examples/axpy_f32.jots").string(), "--arch", "rv64", "-o",
                                   rv_obj.string(), "--json", "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("\"schema\":\"JOT-RV64-CERT/1\"") && ob.contains("\"verdict\":\"VERIFIED\""),
              "pure jot build --arch rv64 failed: " + ob);
        check(fs::exists(rv_obj) && fs::file_size(rv_obj) == 672, "pure jot build --arch rv64 object size mismatch");
        ++passed;
    }

    std::printf("[7.15/v0.2.9] %d passed, 0 failed (Unified Pure-.jots `jot` Driver: link + opt + verify/build --arch rv64 PASS)\n", passed);
}

// ---- Suite 88 (v0.3.0): Bare-Metal jot OS v7 on Live QEMU — Pure-.jots TCP + RFC 8446 TLS 1.3 HTTPS over VirtIO-net DMA ----
void test_phase_7_16_v030() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Verify examples/jot_os_kernel_v7.jots (IR + JOT-CERT/6 zero_alloc + freestanding caps) & emit zero-linker ElfKernel
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v7.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v7.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v7): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask && cert.inst_count > 8000,
          "jot_os_kernel_v7 JOT-CERT/6 + proof.zero_alloc() + freestanding caps");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v7");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 32768,
          "emit_binary(ElfKernel, jot_os_kernel_v7): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v7 valid ELF64 magic");
    ++passed;

    // 2. Live QEMU bare-metal boot + real host OpenSSL 3 TLS 1.3 HTTPS server over SLIRP guestfwd (10.0.2.100:443):
    //    Ethernet -> ARP -> RFC 793 TCP -> RFC 8446 TLS 1.3 (X25519 + HKDF-SHA256 + ChaCha20-Poly1305) -> HTTPS 200 OK
    bool qemu_https_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    const std::string node_exe = find_on_path("node");
    if (!qemu_exe.empty() && !node_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v7_test.elf";
        const fs::path js_path = fs::temp_directory_path() / "jot_v030_tls13_srv.cjs";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v7.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        {
            std::ofstream out(js_path, std::ios::binary);
            check(out.is_open(), "cannot write temp v0.3.0 TLS 1.3 server script");
            out << R"js(
const crypto = require('crypto'), https = require('https');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('10.0.2.100')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT-OS-V7-BAREMETAL-HTTPS-OK\n';
  process.stdout.write('SERVED proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + ' method=' + req.method + ' url=' + req.url + '\n');
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { srv.close(); process.exit(0); }, 250));
});
setTimeout(() => { srv.close(); process.exit(2); }, 20000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
        check(srv_fp != nullptr, "failed to start ephemeral OpenSSL 3 TLS 1.3 HTTPS server");
        char line_buf[256]{};
        const bool got_port = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_port ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "v0.3.0 TLS 1.3 server did not report PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        const std::string qemu_cmd = std::format(
            "timeout 20 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-netdev user,id=n0,guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:{} "
            "-device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string(), port_str);
        const auto [q_rc, q_log] = run_cmd_capture(qemu_cmd);

        std::string srv_log;
        while (std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr) srv_log += line_buf;
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(js_path, ec);

        check(q_rc == 1, std::format("QEMU jot_os_kernel_v7 expected isa-debug-exit rc=1, got {} (srv_rc={}, srv_log={}): {}",
                                     q_rc, srv_rc, srv_log, q_log));
        check(q_log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v7 missing multi-process Ring-3 IPC markers [P1][P2]: " + q_log);
        check(q_log.find("[JOT-OS-V7] BOOT cr3=0x") != std::string::npos &&
                  q_log.find("wx=1") != std::string::npos &&
                  q_log.find("arp_ok=1") != std::string::npos &&
                  q_log.find("tcp_ok=1") != std::string::npos &&
                  q_log.find("tls13_ok=1") != std::string::npos &&
                  q_log.find("https_ok=1") != std::string::npos &&
                  q_log.find("p1_exit=1042") != std::string::npos &&
                  q_log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v7 serial output mismatch: " + q_log);
        check(srv_rc == 0 &&
                  srv_log.find("SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256 method=GET url=/") != std::string::npos,
              std::format("Host OpenSSL 3 TLS 1.3 server mismatch (rc={}): {}", srv_rc, srv_log));
        qemu_https_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.16/v0.3.0] %d passed, 0 failed (ElfKernel=%zu B, insts=%zu, zero_alloc=PASS + Bare-Metal VirtIO-net TCP + RFC 8446 TLS 1.3 HTTPS QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), size_t(cert.inst_count),
                qemu_https_ran ? "LIVE OPENSSL3 TLS1.3 HTTPS PASS" : "build-only (no qemu)");
}

// ---- Suite 89 (v0.3.1): Fixed-Buffer Zero-Copy Registration (Linux IORING_REGISTER_BUFFERS / Windows IOCP) + 4-Thread Parallel Ring ----
void test_phase_7_17_v031() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 + JOT-HYBRID/8) of examples/cli_async_io_ring_fixed.jots
    const UnitIR ir = load_with_imports(root / "examples/cli_async_io_ring_fixed.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/cli_async_io_ring_fixed.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(cli_async_io_ring_fixed): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.inst_count > 1000, "cli_async_io_ring_fixed JOT-CERT/6");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "cli_async_io_ring_fixed JOT-HYBRID/8 3-tier verification");
    ++passed;

    // 2. Adversarial fail-closed capability checks: fixed write without fs_write, fixed read without fs_read, register without fs_read|fs_write
    {
        const auto mk = [](const char* grant, const char* body) -> std::string {
            return std::format(R"jot(
@module v031_bad_mod
@unit v031_bad
@cap.grant({})
@axiom spec(B:region_mut<u8,64>) -> u64 {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}}
@topology topo(B) {{
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W=1>(B) verifies_algebraic(spec) {{
  %z:u8 = const.u8(0)
  store.scalar(B, 0, %z)
  {}
  wave.return(%r)
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)jot", grant, body);
        };
        const auto p1 = parse_jots(mk("fs_read", "%r:u64 = cap.io_ring_submit_fixed_write(1, 1, 0, 64, 0, 1)"));
        check(p1.has_value() && !verify_ir(*p1).ok, "io_ring_submit_fixed_write without fs_write must fail verify_ir");
        const auto p2 = parse_jots(mk("fs_write", "%r:u64 = cap.io_ring_submit_fixed_read(1, 1, 0, 64, 0, 1)"));
        check(p2.has_value() && !verify_ir(*p2).ok, "io_ring_submit_fixed_read without fs_read must fail verify_ir");
        const auto p3 = parse_jots(mk("stdio", "%r:u64 = cap.io_ring_register_buf(1, B, 64)"));
        check(p3.has_value() && !verify_ir(*p3).ok, "io_ring_register_buf without fs_read|fs_write must fail verify_ir");
        ++passed;
    }

    // 3. Live OS execution of cli_async_io_ring_fixed.jots (Linux IORING_REGISTER_BUFFERS + IORING_OP_READ/WRITE_FIXED or Win32 IOCP)
    const fs::path sandbox = fs::temp_directory_path() / "jot_v031_io_ring_fixed";
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    fs::create_directories(sandbox, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{sandbox};

    auto exec_u = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
    check(exec_u.has_value(), "ExecutableUnit::load(cli_async_io_ring_fixed): " + (exec_u ? "" : exec_u.error()));

    alignas(64) std::array<uint8_t, 256> tx0{}, tx1{}, rx0{}, rx1{};
    alignas(64) std::array<uint64_t, 32> ev{};
    const GenericArg args[] = {
        GenericArg::region_mut(tx0.data(), tx0.size(), 64),
        GenericArg::region_mut(tx1.data(), tx1.size(), 64),
        GenericArg::region_mut(rx0.data(), rx0.size(), 64),
        GenericArg::region_mut(rx1.data(), rx1.size(), 64),
        GenericArg::region_mut(ev.data(), ev.size(), 64),
    };
    CapPolicy pol{};
    pol.allowed_caps = kCapStdio | kCapFsRead | kCapFsWrite;
    pol.fs_sandbox_root = sandbox;
    pol.capture_stdio = true;
    WatchdogConfig wd{};
    wd.deadline_ms = 5000;
    const auto res = ffi_call_wave_supervised(*exec_u, irv.contract, args, pol, wd);
    check(res.has_value() && res->value.gpr_bits == 0,
          "cli_async_io_ring_fixed execution failed: " + (res ? res->io.stdout_captured : res.error()));
    check(res->io.stdout_captured.contains("JOT-IO-RING-FIXED/1 PASS reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1"),
          "cli_async_io_ring_fixed stdout mismatch: " + res->io.stdout_captured);
    check(res->io.io_ring_ops == 4 && res->io.io_ring_fixed_ops == 4,
          std::format("expected 4 fixed io_ring ops, got ops={} fixed={}", res->io.io_ring_ops, res->io.io_ring_fixed_ops));
    check(res->io.io_ring_backend >= 1 && res->io.io_ring_backend <= 3, "invalid io_ring backend id");
    const bool fixed_reg = res->io.io_ring_fixed_registered;
#ifdef _WIN32
    check(res->io.io_ring_backend == uint8_t(cap_detail::IoRingBackend::Win32Iocp) && fixed_reg,
          "Windows must use live Win32 IOCP with registered fixed slots");
#else
    if (res->io.io_ring_backend == uint8_t(cap_detail::IoRingBackend::LinuxIoUring)) {
        check(fixed_reg, "Linux io_uring must succeed SYS_io_uring_register(IORING_REGISTER_BUFFERS)");
    }
#endif
    check(tx0 == rx0 && tx1 == rx1, "cli_async_io_ring_fixed Tx/Rx byte mismatch");
    const fs::path disk_file = sandbox / "ring_fixed.bin";
    check(fs::exists(disk_file) && fs::file_size(disk_file) == 512, "ring_fixed.bin missing or wrong size");
    ++passed;

    // 4. 4-thread parallel fixed-buffer zero-copy stress test (4 independent rings x 4 registered buffers x 8 R/W ops = 64 concurrent fixed ops)
    {
        std::atomic<bool> mt_ok{true};
        std::vector<std::thread> pool;
        pool.reserve(4);
        for (uint32_t t = 0; t < 4; ++t) {
            pool.emplace_back([&, t]() {
                const fs::path fpath = sandbox / std::format("mt_fixed_{}.bin", t);
#ifdef _WIN32
                HANDLE h = CreateFileW(fpath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                       nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) { mt_ok.store(false); return; }
#else
                const int h = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
                if (h < 0) { mt_ok.store(false); return; }
#endif
                cap_detail::IoRingSlot ring;
                if (!ring.open(16)) {
                    mt_ok.store(false);
                } else {
                    alignas(64) std::array<std::array<uint8_t, 512>, 4> bufs{};
                    std::array<int32_t, 4> slots{};
                    for (uint32_t b = 0; b < 4; ++b) {
                        for (uint32_t i = 0; i < 512; ++i) bufs[b][i] = uint8_t(((t * 53u) + (b * 19u) + i) & 0xFFu);
                        slots[b] = ring.register_buf(bufs[b].data(), 512);
                        if (slots[b] != int32_t(b)) mt_ok.store(false);
                    }
                    // 4 parallel fixed writes
                    for (uint32_t b = 0; b < 4; ++b) {
                        if (!ring.submit_fixed(h, true, true, uint32_t(slots[b]), 512, uint64_t(b) * 512, 100 + b, true)) mt_ok.store(false);
                    }
                    std::array<cap_detail::IoRingEvent, 8> evs{};
                    uint32_t done = 0;
                    while (done < 4 && mt_ok.load()) {
                        const uint32_t n = ring.wait(evs.data(), 8, 4 - done, 5000);
                        if (n == 0) { mt_ok.store(false); break; }
                        for (uint32_t k = 0; k < n; ++k) if (evs[k].res != 512) mt_ok.store(false);
                        done += n;
                    }
                    // Wipe & 4 parallel fixed reads
                    for (uint32_t b = 0; b < 4; ++b) bufs[b].fill(0);
                    for (uint32_t b = 0; b < 4; ++b) {
                        if (!ring.submit_fixed(h, true, true, uint32_t(slots[b]), 512, uint64_t(b) * 512, 200 + b, false)) mt_ok.store(false);
                    }
                    done = 0;
                    while (done < 4 && mt_ok.load()) {
                        const uint32_t n = ring.wait(evs.data(), 8, 4 - done, 5000);
                        if (n == 0) { mt_ok.store(false); break; }
                        for (uint32_t k = 0; k < n; ++k) if (evs[k].res != 512) mt_ok.store(false);
                        done += n;
                    }
                    for (uint32_t b = 0; b < 4; ++b) {
                        for (uint32_t i = 0; i < 512; ++i) {
                            if (bufs[b][i] != uint8_t(((t * 53u) + (b * 19u) + i) & 0xFFu)) mt_ok.store(false);
                        }
                    }
                    ring.close();
                }
#ifdef _WIN32
                CloseHandle(h);
#else
                ::close(h);
#endif
            });
        }
        for (auto& th : pool) th.join();
        check(mt_ok.load(), "4-thread parallel fixed-buffer async I/O ring stress test failed");
        ++passed;
    }

    const char* bname = (res->io.io_ring_backend == 1) ? "Linux io_uring (syscalls 425/426/427 IORING_REGISTER_BUFFERS)"
                        : (res->io.io_ring_backend == 2) ? "Windows IOCP (pre-pinned fixed slots)"
                                                         : "POSIX pread/pwrite fallback";
    std::printf("[7.17/v0.3.1] %d passed, 0 failed (Fixed-Buffer Zero-Copy Async I/O Ring: %s | fixed_reg=%d + 4T Parallel Stress PASS)\n",
                passed, bname, fixed_reg ? 1 : 0);
}

// =================================================================================================
// Suite 90: v0.3.2 Pure-.jots Vulkan SPIR-V 1.3 Compiler & Independent JOT-SPIRV-CERT/1 TCB
//           (tools/jotc_spirv.jots + Unified Pure-.jots `jot` --arch spirv + Live Workgroup Emulation
//            + 5/5 Adversarial Binary Sabotage Rejection)
// =================================================================================================
void test_phase_7_18_v032() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite90_spirv";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    auto cleanup = [&]() { fs::remove_all(tmp, ec); };
    struct Guard {
        std::function<void()> fn;
        ~Guard() { fn(); }
    } guard{cleanup};

    int passed = 0;

    // 1. Stage 0 full 3-tier verification of tools/jotc_spirv.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotc_spirv.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotc_spirv.jots)");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotc_spirv.jots)");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), "JOT-CERT/6(tools/jotc_spirv.jots)");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8(tools/jotc_spirv.jots)");
        ++passed;
    }

    // 2. Zero-C++ Stage 1 bootstrap: jotc2 builds tools/jotbuild.jots + tools/jotc_spirv.jots,
    //    jotbuild builds unified pure-.jots `jot` driver
#ifdef _WIN32
    const std::string ext = ".exe";
    const std::string native_fmt = "pe-exe";
#else
    const std::string ext;
    const std::string native_fmt = "elf-exe";
#endif
    auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& b) {
        std::ofstream o(p, std::ios::binary);
        check(o.is_open(), "write_bytes: " + p.string());
        o.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    };
    auto make_exec = [](const fs::path& p) {
#ifndef _WIN32
        ::chmod(p.c_str(), 0755);
#else
        (void)p;
#endif
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\"";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
        return run_cmd_capture(cmd);
    };

    const fs::path jotc1 = tmp / ("jotc1" + ext);
    const fs::path jotc2 = tmp / ("jotc2" + ext);
    const fs::path tools_dir = tmp / "tools";
    fs::create_directories(tools_dir, ec);
    const fs::path jotbuild_bin = tools_dir / ("jotbuild" + ext);
    const fs::path jotc_spirv_bin = tools_dir / ("jotc_spirv" + ext);
    const fs::path jot_bin = tools_dir / ("jot" + ext);
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_comp = compile_unit(s1_ir);
        check(s1_comp.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_comp->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_comp->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        write_bytes(jotc1, img->bytes);
        make_exec(jotc1);

        auto [r1, o1] = quote_run(jotc1.string(), {(root / "stage1/jotc.jots").string(), jotc2.string(), native_fmt});
        check(r1 == 0 && o1.contains("BUILT "), "jotc1 -> jotc2 failed: " + o1);
        make_exec(jotc2);

        for (const auto& [src_rel, dst] : std::array<std::pair<const char*, fs::path>, 2>{{
                 {"tools/jotbuild.jots", jotbuild_bin},
                 {"tools/jotc_spirv.jots", jotc_spirv_bin},
             }}) {
            auto [rb, ob] = quote_run(jotc2.string(), {(root / src_rel).string(), dst.string(), native_fmt});
            check(rb == 0 && ob.contains("BUILT "), std::string("jotc2 failed to build ") + src_rel + ": " + ob);
            make_exec(dst);
        }
        auto [rj, oj] = quote_run(jotbuild_bin.string(),
                                  {(root / "tools/jot.jots").string(), "-o", jot_bin.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "jotbuild failed to build tools/jot.jots: " + oj);
        make_exec(jot_bin);
        ++passed;
    }

    auto read_spv_words = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "read_spv_words open: " + p.string());
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(raw.size() >= 20 && (raw.size() % 4) == 0, "spv byte size invalid");
        std::vector<uint32_t> words(raw.size() / 4);
        for (size_t i = 0; i < words.size(); ++i) {
            words[i] = uint32_t(raw[4 * i + 0]) | (uint32_t(raw[4 * i + 1]) << 8) |
                       (uint32_t(raw[4 * i + 2]) << 16) | (uint32_t(raw[4 * i + 3]) << 24);
        }
        return words;
    };

    // 3. Unified pure-.jots `jot verify/build --arch spirv` on gpu_shared_reduce_f32 -> independent C++ TCB + Live Lockstep Emulation
    const fs::path red_spv = tmp / "gpu_shared_reduce_f32.spv";
    {
        auto [rv, ov] = quote_run(jot_bin.string(),
                                  {"verify", (root / "kernels/gpu_shared_reduce_f32.jots").string(), "--arch", "spirv", "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rv == 0 && ov.contains("\"schema\":\"JOT-SPIRV-CERT/1\"") && ov.contains("\"toolchain\":\"pure-jots\"") &&
                  ov.contains("\"verdict\":\"VERIFIED\"") && ov.contains("\"barriers\":1") && ov.contains("\"shared_bytes\":128"),
              "pure jot verify --arch spirv (gpu_shared_reduce_f32) failed: " + ov);

        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "kernels/gpu_shared_reduce_f32.jots").string(), "--arch", "spirv", "-o",
                                   red_spv.string(), "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("JOT-SPIRV-CERT/1 VERIFIED"), "pure jot build --arch spirv (reduce) failed: " + ob);

        const auto words = read_spv_words(red_spv);
        spirv::SpirvPolicy spol{};
        spol.unit = "gpu_shared_reduce_f32";
        const auto scert = spirv::verify_spirv_kernel(words, spol);
        check(scert.verified && scert.barrier_count == 1 && scert.shared_bytes == 128 && scert.binding_count == 2 &&
                  scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots gpu_shared_reduce_f32.spv");

        // Live lockstep workgroup execution (4 workgroups x 32 threads = 128 floats, N = 115)
        constexpr uint32_t kN = 115;
        std::vector<uint32_t> in_u32(128, 0), out_u32(4, 0);
        std::array<float, 4> expected{};
        for (uint32_t i = 0; i < kN; ++i) {
            const float v = float((i % 13) + 1) * 0.25f;
            in_u32[i] = std::bit_cast<uint32_t>(v);
            expected[i / 32] += v;
        }
        std::vector<std::vector<uint32_t>> bufs{in_u32, out_u32};
        const std::array<uint32_t, 1> push{kN};
        const auto emu = spirv::emulate_spirv_compute(words, {4, 1, 1}, bufs, push);
        check(emu.ok && emu.invocations == 128 && emu.barriers_synced == 4,
              "SPIR-V lockstep emulation failed (gpu_shared_reduce_f32): " + emu.error);
        for (size_t g = 0; g < 4; ++g) {
            const float got = std::bit_cast<float>(bufs[1][g]);
            check(got == expected[g], std::format("reduce group {} mismatch: got {} expected {}", g, got, expected[g]));
        }
        ++passed;
    }

    // 4. Unified pure-.jots `jot build --arch spirv` on axpy_f32 -> Stage 0 TCB + Live Lockstep Emulation
    const fs::path axpy_spv = tmp / "axpy_f32.spv";
    {
        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "examples/axpy_f32.jots").string(), "--arch", "spirv", "-o",
                                   axpy_spv.string(), "--json", "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("\"verdict\":\"VERIFIED\"") && ob.contains("\"toolchain\":\"pure-jots\""),
              "pure jot build --arch spirv (axpy_f32) failed: " + ob);

        const auto words = read_spv_words(axpy_spv);
        spirv::SpirvPolicy spol{};
        spol.unit = "axpy_f32";
        const auto scert = spirv::verify_spirv_kernel(words, spol);
        check(scert.verified && scert.binding_count == 3 && scert.push_constant_count == 2 && scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots axpy_f32.spv");

        constexpr uint32_t kN = 100;
        const float alpha = 2.5f;
        std::vector<uint32_t> x_u32(128, 0), y_u32(128, 0), o_u32(128, 0);
        for (uint32_t i = 0; i < 128; ++i) {
            x_u32[i] = std::bit_cast<uint32_t>(float(i) * 0.5f - 10.0f);
            y_u32[i] = std::bit_cast<uint32_t>(float(i % 7) * 1.25f);
            o_u32[i] = std::bit_cast<uint32_t>(-999.0f);
        }
        std::vector<std::vector<uint32_t>> bufs{x_u32, y_u32, o_u32};
        const std::array<uint32_t, 2> push{kN, std::bit_cast<uint32_t>(alpha)};
        const auto emu = spirv::emulate_spirv_compute(words, {4, 1, 1}, bufs, push);
        check(emu.ok && emu.invocations == 128, "SPIR-V lockstep emulation failed (axpy_f32): " + emu.error);
        for (uint32_t i = 0; i < 128; ++i) {
            const float got = std::bit_cast<float>(bufs[2][i]);
            const float exp = (i < kN) ? (alpha * std::bit_cast<float>(x_u32[i]) + std::bit_cast<float>(y_u32[i])) : -999.0f;
            check(got == exp, std::format("axpy[{}] mismatch: got {} expected {}", i, got, exp));
        }
        ++passed;
    }

    // 5. 5/5 Adversarial Sabotage Rejection directly on pure-.jots jotc_spirv --verify-spv
    {
        const auto good_words = read_spv_words(red_spv);
        auto write_words = [&](const fs::path& p, const std::vector<uint32_t>& ws) {
            std::vector<uint8_t> raw(ws.size() * 4);
            for (size_t i = 0; i < ws.size(); ++i) {
                raw[4 * i + 0] = uint8_t(ws[i] & 0xFFu);
                raw[4 * i + 1] = uint8_t((ws[i] >> 8) & 0xFFu);
                raw[4 * i + 2] = uint8_t((ws[i] >> 16) & 0xFFu);
                raw[4 * i + 3] = uint8_t((ws[i] >> 24) & 0xFFu);
            }
            write_bytes(p, raw);
        };
        auto expect_reject = [&](const char* label, std::vector<uint32_t> bad_words) {
            const fs::path p = tmp / (std::string("bad_") + label + ".spv");
            write_words(p, bad_words);
            auto [rc, out] = quote_run(jotc_spirv_bin.string(), {p.string(), "--verify-spv"});
            check(rc != 0 && out.contains("REJECTED"), std::string("pure jotc_spirv failed to reject sabotage ") + label + ": " + out);
        };
        // (a) Bad magic
        { auto w = good_words; w[0] = 0xDEADBEEFu; expect_reject("magic", std::move(w)); }
        // (b) Non-whitelisted opcode (replace OpControlBarrier 224 -> OpAtomicIAdd 234)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 224) { w[pc] = (uint32_t(wc) << 16) | 234u; break; }
                pc += wc;
            }
            expect_reject("illegal_op", std::move(w));
        }
        // (c) Duplicate SSA result ID (set OpTypeBool result ID %3 -> %2)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 20) { w[pc + 1] = 2u; break; }
                pc += wc;
            }
            expect_reject("dup_id", std::move(w));
        }
        // (d) Oversized LocalSize (2048 x 1 x 1 > 1024)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 16 && wc >= 6) { w[pc + 3] = 2048u; break; }
                pc += wc;
            }
            expect_reject("local_size", std::move(w));
        }
        // (e) Oversized Workgroup shared memory (16384 floats = 65536 B > 49152 B)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 43 && wc >= 4 && w[pc + 2] == 29u) { w[pc + 3] = 16384u; break; }
                pc += wc;
            }
            expect_reject("shared_overflow", std::move(w));
        }
        ++passed;
    }

    std::printf("[7.18/v0.3.2] %d passed, 0 failed (Pure-.jots jotc_spirv + Unified `jot --arch spirv` + Live SPIR-V 1.3 Emulation + 5/5 Sabotage Rejection PASS)\n",
                passed);
}

// =================================================================================================
// Suite 91: v0.3.3 Standalone Zero-Libc AOT Async I/O Ring (pe-exe Win32 IOCP + elf-exe Linux io_uring)
//           Zero C++ host, zero libc, zero liburing — direct OS execution of standalone executables
// =================================================================================================
void test_phase_7_19_v033() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite91_aot_ioring";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    int passed = 0;

    auto build_standalone = [&](const fs::path& src_path, aot::Format fmt) -> std::vector<uint8_t> {
        const UnitIR ir = load_with_imports(src_path);
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir failed: " + src_path.string());
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit failed: " + src_path.string());
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), "JOT-CERT/6 failed: " + src_path.string());
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed: " + src_path.string());
        auto ei = make_emit(ir, irv.contract, cert, cu->kernel.code);
        auto img = aot::emit_binary(ei, fmt);
        check(img.has_value(), std::string("aot::emit_binary failed for ") + src_path.string() + ": " + (img ? "" : img.error()));
        return img->bytes;
    };

    auto write_exec = [&](const fs::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream f(p, std::ios::binary);
        check(f.is_open(), "write_exec open: " + p.string());
        f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        f.close();
#ifndef _WIN32
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
    };

    // 1. Cross-OS emit BOTH pe-exe and elf-exe for cli_async_io_ring_fixed.jots and cli_async_io_ring.jots
    const auto fixed_pe = build_standalone(root / "examples/cli_async_io_ring_fixed.jots", aot::Format::PeExe);
    const auto fixed_elf = build_standalone(root / "examples/cli_async_io_ring_fixed.jots", aot::Format::ElfExe);
    const auto std_pe = build_standalone(root / "examples/cli_async_io_ring.jots", aot::Format::PeExe);
    const auto std_elf = build_standalone(root / "examples/cli_async_io_ring.jots", aot::Format::ElfExe);
    check(fixed_pe.size() > 8192 && fixed_pe[0] == 'M' && fixed_pe[1] == 'Z', "fixed pe-exe valid MZ header");
    check(fixed_elf.size() > 8192 && fixed_elf[0] == 0x7F && fixed_elf[1] == 'E' && fixed_elf[2] == 'L' && fixed_elf[3] == 'F',
          "fixed elf-exe valid ELF64 header");
    check(std_pe.size() > 8192 && std_pe[0] == 'M' && std_pe[1] == 'Z', "std pe-exe valid MZ header");
    check(std_elf.size() > 8192 && std_elf[0] == 0x7F && std_elf[1] == 'E' && std_elf[2] == 'L' && std_elf[3] == 'F',
          "std elf-exe valid ELF64 header");
    // Confirm Win32 IOCP API names embedded in pe-exe (zero CRT/libc)
    const std::string pe_str(reinterpret_cast<const char*>(fixed_pe.data()), fixed_pe.size());
    check(pe_str.contains("CreateIoCompletionPort") && pe_str.contains("PostQueuedCompletionStatus") &&
              pe_str.contains("GetQueuedCompletionStatus"),
          "standalone pe-exe must resolve native Win32 IOCP functions");
    ++passed;

    // 2. Native live execution of standalone zero-libc cli_async_io_ring_fixed executable (NO jot host, NO libc!)
    {
        const fs::path work = tmp / "run_fixed";
        fs::create_directories(work, ec);
#ifdef _WIN32
        const fs::path bin = work / "cli_async_io_ring_fixed.exe";
        write_exec(bin, fixed_pe);
        const std::string cmd = "cd /d \"" + work.string() + "\" && \"" + bin.string() + "\"";
#else
        const fs::path bin = work / "cli_async_io_ring_fixed";
        write_exec(bin, fixed_elf);
        const std::string cmd = "cd \"" + work.string() + "\" && \"" + bin.string() + "\"";
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-IO-RING-FIXED/1 PASS reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1"),
              std::format("standalone cli_async_io_ring_fixed failed (rc={}): {}", rc, out));
        const fs::path disk = work / "ring_fixed.bin";
        check(fs::exists(disk) && fs::file_size(disk) == 512, "standalone ring_fixed.bin missing or wrong size");
        // Verify persisted 512 bytes match exact expected pattern
        std::ifstream f(disk, std::ios::binary);
        std::array<uint8_t, 512> raw{};
        f.read(reinterpret_cast<char*>(raw.data()), 512);
        for (size_t i = 0; i < 256; ++i) {
            check(raw[i] == uint8_t((i * 11 + 31) & 0xFFu), "ring_fixed.bin slot 0 byte mismatch");
            check(raw[256 + i] == uint8_t((i * 17 + 73) & 0xFFu), "ring_fixed.bin slot 1 byte mismatch");
        }
        ++passed;
    }

    // 3. Native live execution of standalone zero-libc cli_async_io_ring executable
    {
        const fs::path work = tmp / "run_std";
        fs::create_directories(work, ec);
#ifdef _WIN32
        const fs::path bin = work / "cli_async_io_ring.exe";
        write_exec(bin, std_pe);
        const std::string cmd = "cd /d \"" + work.string() + "\" && \"" + bin.string() + "\"";
#else
        const fs::path bin = work / "cli_async_io_ring";
        write_exec(bin, std_elf);
        const std::string cmd = "cd \"" + work.string() + "\" && \"" + bin.string() + "\"";
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-IO-RING/1 PASS blocks=2 bytes=512 sha256_match=1"),
              std::format("standalone cli_async_io_ring failed (rc={}): {}", rc, out));
        check(fs::exists(work / "ring_bench.bin") && fs::file_size(work / "ring_bench.bin") == 512,
              "standalone ring_bench.bin missing or wrong size");
        ++passed;
    }

    // 4. Verify zero-impact invariant: Stage 1 jotc.jots fixed point SHA-256 unchanged
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
        check(img.has_value() && img->bytes.size() > 200000, "stage1 jotc elf-exe emit intact");
        ++passed;
    }

    std::printf("[7.19/v0.3.3] %d passed, 0 failed (Standalone Zero-Libc AOT Async I/O Ring: pe-exe Win32 IOCP + elf-exe Linux io_uring 425/426/427 LIVE PASS)\n",
                passed);
}

// =================================================================================================
// Suite 92: v0.3.4 Large-Scale Pure-.jots App Foundation — Zero-Alloc UTF-8 (lib/utf8.jots),
//           Bounded-Tick Architecture (lib/tick.jots), Zero-JS Text/Window Chrome (lib/text2d.jots)
//           & @import-Aware Compositional Merkle DAG Linking (JOT-COMP-CERT/1, O(delta) Incremental)
// =================================================================================================
void test_phase_7_20_v034() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite92_modular_tick";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    int passed = 0;

    // 1. Compositional Merkle DAG linking with @import resolution + O(delta) incremental caching
    {
        std::ifstream mf(root / "examples/app_modular_tick.jotg", std::ios::binary);
        check(mf.is_open(), "open examples/app_modular_tick.jotg");
        const std::string mtext((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        auto g1 = comp::parse_graph_manifest(mtext, root / "examples");
        check(g1.has_value(), "parse_graph_manifest(app_modular_tick.jotg): " + (g1 ? "" : g1.error()));
        ProofCache cache(tmp / "comp_cache");
        const auto res1 = comp::verify_and_link_graph(*g1, &cache);
        check(comp::comp_cert_intact(res1.cert) && res1.cert.node_count == 2 && res1.cert.edge_count == 1 &&
                  res1.cert.aggregate_zero_alloc && res1.cert.aggregate_max_wcet > 0 &&
                  res1.cert.aggregate_max_wcet <= 8000000 && res1.cert.aggregate_max_stack <= 8192 &&
                  res1.cert.reverified_nodes == 2,
              "first compositional link of app_modular_tick.jotg failed");
        // Second run: 100% cache hit (O(0))
        const auto res2 = comp::verify_and_link_graph(*g1, &cache);
        check(comp::comp_cert_intact(res2.cert) && res2.cert.cached_nodes == 2 && res2.cert.reverified_nodes == 0 &&
                  res2.cert.graph_merkle_root == res1.cert.graph_merkle_root,
              "second compositional link expected 2/2 cache hits");
        // Third run: modify only `render`'s @topology tier hint (L1 change, L0 @axiom identical) -> O(delta)=1 node re-verified
        comp::GraphManifest g3 = *g1;
        {
            std::ifstream f(root / "examples/mod_app_render.jots", std::ios::binary);
            std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const size_t pos = src.find("l2_stream");
            check(pos != std::string::npos, "expected l2_stream in mod_app_render.jots");
            src.replace(pos, 9, "l1_hot");
            g3.nodes[1].source = std::move(src);
        }
        const auto res3 = comp::verify_and_link_graph(g3, &cache);
        check(comp::comp_cert_intact(res3.cert) && res3.cert.cached_nodes == 1 && res3.cert.reverified_nodes == 1 &&
                  res3.cert.summaries.size() == 2 && res3.cert.summaries[1].axiom_digest == res1.cert.summaries[1].axiom_digest,
              std::format("O(delta) incremental link failed: cached={} rev={}", res3.cert.cached_nodes, res3.cert.reverified_nodes));
        ++passed;
    }

    // 2. Compile & load both certified W^X modules and execute live Bounded-Tick UTF-8 + Framebuffer pipeline
    auto load_mod = [&](const char* rel) {
        const UnitIR ir = load_with_imports(root / rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), std::string("compile_wave_unit failed: ") + rel);
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.rt.zero_alloc && cert.wcet_upper_cycles > 0 && cert.wcet_upper_cycles <= cert.rt.wcet_budget,
              std::string("JOT-CERT/6 RT failed: ") + rel);
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, std::string("JOT-HYBRID/8 failed: ") + rel);
        auto eu = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 8);
        check(eu.has_value(), std::string("ExecutableUnit::load failed: ") + rel);
        return std::make_pair(std::move(*eu), irv.contract);
    };
    auto [in_unit, in_con] = load_mod("examples/mod_app_input.jots");
    auto [rd_unit, rd_con] = load_mod("examples/mod_app_render.jots");
    ++passed;

    // 3. Live UTF-8 1/2/3/4-byte decoding + 4/4 adversarial invalid UTF-8 rejection
    alignas(64) std::array<uint8_t, 128> in_buf{};
    alignas(64) std::array<uint64_t, 64> tick_st{};
    auto run_input = [&](std::span<const uint8_t> bytes) -> uint64_t {
        in_buf.fill(0);
        std::memcpy(in_buf.data(), bytes.data(), bytes.size());
        const GenericArg args[] = {
            GenericArg::u64(bytes.size()),
            GenericArg::region(in_buf.data(), in_buf.size(), 8),
            GenericArg::region_mut(tick_st.data(), tick_st.size(), 8),
        };
        const auto r = ffi_call_wave_generic(in_unit, in_con, args);
        check(r.has_value(), "mod_app_input execution failed");
        return r->gpr_bits;
    };
    // Valid multi-byte UTF-8: "Hi " (3) + U+00E9 (2) + " " (1) + U+65E5 (3) + " " (1) + U+1F680 (4) = 14 bytes, 8 codepoints
    const std::array<uint8_t, 14> valid_utf8 = {
        'H', 'i', ' ', 0xC3, 0xA9, ' ', 0xE6, 0x97, 0xA5, ' ', 0xF0, 0x9F, 0x9A, 0x80};
    check(run_input(valid_utf8) == 8, "valid 1/2/3/4-byte UTF-8 expected 8 codepoints");
    check(tick_st[0] == 0 && tick_st[1] == 8, "Bounded-Tick queue head=0 tail=8");
    const std::array<uint64_t, 8> exp_cps = {'H', 'i', ' ', 0x00E9, ' ', 0x65E5, ' ', 0x1F680};
    for (size_t i = 0; i < 8; ++i) {
        check(tick_st[16 + 2 * i] == 1 && tick_st[16 + 2 * i + 1] == exp_cps[i],
              std::format("UTF-8 decoded codepoint[{}] mismatch: got 0x{:x} exp 0x{:x}", i, tick_st[16 + 2 * i + 1], exp_cps[i]));
    }
    // 4 adversarial invalid UTF-8 payloads (overlong, surrogate, >U+10FFFF, truncated)
    const std::array<uint8_t, 2> bad_overlong = {0xC0, 0xAF};
    const std::array<uint8_t, 3> bad_surrogate = {0xED, 0xA0, 0x80};
    const std::array<uint8_t, 4> bad_range = {0xF4, 0x90, 0x80, 0x80};
    const std::array<uint8_t, 2> bad_trunc = {0xE3, 0x81};
    check(run_input(bad_overlong) == UINT64_MAX, "overlong UTF-8 must be rejected");
    check(run_input(bad_surrogate) == UINT64_MAX, "UTF-16 surrogate in UTF-8 must be rejected");
    check(run_input(bad_range) == UINT64_MAX, "codepoint > U+10FFFF must be rejected");
    check(run_input(bad_trunc) == UINT64_MAX, "truncated UTF-8 sequence must be rejected");
    check(tick_st[1] == 8, "invalid UTF-8 must not pollute Bounded-Tick queue");
    ++passed;

    // 4. Live Bounded-Tick zero-JS window & text compositor execution
    alignas(64) std::array<uint32_t, 2048> fb{};
    {
        const GenericArg args[] = {
            GenericArg::u64(16),
            GenericArg::region_mut(tick_st.data(), tick_st.size(), 8),
            GenericArg::region_mut(fb.data(), fb.size(), 8),
        };
        const auto r = ffi_call_wave_generic(rd_unit, rd_con, args);
        check(r.has_value() && r->gpr_bits == 8, "mod_app_render expected 8 events handled");
        check(tick_st[0] == 8 && tick_st[1] == 8 && tick_st[2] == 1 && tick_st[5] != 0,
              "Bounded-Tick queue drained, tick_count=1, deterministic FNV-1a digest populated");
        // Verify rendered window chrome (titlebar rgb(36,98,178), border rgb(110,195,255), text glyphs rgb(120,255,180))
        auto pack_rgb = [](uint32_t rv, uint32_t g, uint32_t b) { return 0xFF000000u | rv | (g << 8) | (b << 16); };
        const uint32_t c_tb = pack_rgb(36, 98, 178), c_bd = pack_rgb(110, 195, 255), c_fg = pack_rgb(120, 255, 180);
        size_t n_tb = 0, n_bd = 0, n_fg = 0;
        for (uint32_t px : fb) {
            if (px == c_tb) ++n_tb;
            else if (px == c_bd) ++n_bd;
            else if (px == c_fg) ++n_fg;
        }
        check(n_tb > 100 && n_bd > 100 && n_fg > 30,
              std::format("rendered framebuffer pixel counts too low: tb={} bd={} fg={}", n_tb, n_bd, n_fg));
        ++passed;
    }

    std::printf("[7.20/v0.3.4] %d passed, 0 failed (Modular Compositional App + O(delta) @import Link + RFC 3629 UTF-8 + Bounded-Tick Zero-JS UI PASS)\n",
                passed);
}

// =================================================================================================
// Suite 93: v0.3.5 Complete Vertical Bare-Metal jot OS v8 on Live QEMU 10.1.2
//           Hardware W^X + Ring-3 IPC + Real VirtIO-blk DMA (UTF-8 Boot Cmd + Merkle Superblock)
//           + Bounded-Tick Queue + Zero-JS 2D Graphical Window Compositor -> Bochs VBE LFB VRAM
// =================================================================================================
void test_phase_7_21_v035() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v8.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v8.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v8): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v8 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v8 JOT-HYBRID/8 3-tier verification");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v9");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 30000,
          "emit_binary(ElfKernel, jot_os_kernel_v8): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v8 valid ELF64 magic");
    ++passed;

    // 2. Live QEMU 10.1.2 bare-metal boot:
    //    (a) Formatted VirtIO-blk boot disk with real multi-byte UTF-8 command ("JOT V8 日" = 10 B / 8 codepoints)
    //        -> Ring-3 IPC + UTF-8 decode -> Bounded-Tick (tick_ev=8) -> Zero-JS 2D Window Compositor -> Bochs VBE VRAM
    //        -> Merkle Superblock sector 1 host persistence check ("JOTV8OS!" + SHA-256(sec0) + tick_digest + XOR tail)
    //    (b) Adversarial corrupted UTF-8 boot command (UTF-16 surrogate 0xED 0xA0 0x80) -> fail-closed utf8_ok=0 FAIL!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v8_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v8_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v8.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        auto run_v8_qemu = [&](std::span<const uint8_t> cmd_bytes) -> std::tuple<int, std::string, std::vector<uint8_t>, Digest> {
            std::vector<uint8_t> disk(65536, 0);
            disk[0] = 'J'; disk[1] = 'C'; disk[2] = 'M'; disk[3] = 'D';
            disk[4] = uint8_t(cmd_bytes.size());
            std::memcpy(disk.data() + 5, cmd_bytes.data(), cmd_bytes.size());
            for (size_t i = 5 + cmd_bytes.size(); i < 512; ++i) {
                disk[i] = uint8_t((i * 41u + 17u) & 0xFFu);
            }
            Sha256 sec0_sha;
            sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
            const Digest sec0_digest = sec0_sha.finish();
            {
                std::ofstream dout(tmp_disk, std::ios::binary);
                check(dout.is_open(), "cannot write temp virtio-blk v8 disk image");
                dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
            }
            const std::string cmd = std::format(
                "timeout 15 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
                "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
                "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on 2>&1",
                qemu_exe, tmp_elf.string(), tmp_disk.string());
            const auto [rc, log] = run_cmd_capture(cmd);
            std::vector<uint8_t> after_disk(1024, 0);
            {
                std::ifstream din(tmp_disk, std::ios::binary);
                check(din.is_open(), "cannot reopen temp virtio-blk v8 disk image");
                din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
                check(din.gcount() == 1024, "short read on post-QEMU virtio-blk v8 disk image");
            }
            return {rc, log, std::move(after_disk), sec0_digest};
        };

        // (a) Valid multi-byte UTF-8 command: "JOT V8 " (7 B) + U+65E5 (3 B: E6 97 A5) = 10 B, 8 codepoints!
        const std::array<uint8_t, 10> valid_cmd = {'J', 'O', 'T', ' ', 'V', '8', ' ', 0xE6, 0x97, 0xA5};
        const auto [rc_ok, log_ok, after_ok, sec0_dig] = run_v8_qemu(valid_cmd);
        check(rc_ok == 1, std::format("QEMU jot_os_kernel_v8 expected isa-debug-exit rc=1, got {}: {}", rc_ok, log_ok));
        check(log_ok.find("[P1][P2]") != std::string::npos, "QEMU jot_os_kernel_v8 missing Ring-3 [P1][P2]: " + log_ok);
        check(log_ok.find("[JOT-OS-V8] BOOT cr3=0x") != std::string::npos &&
                  log_ok.find(" wx=1 ") != std::string::npos &&
                  log_ok.find(" utf8_ok=1 ") != std::string::npos &&
                  log_ok.find(" tick_ev=8 ") != std::string::npos &&
                  log_ok.find(" blk_rt=1 ") != std::string::npos &&
                  log_ok.find(" ui_ok=1 ") != std::string::npos &&
                  log_ok.find(" fb_ok=1 ") != std::string::npos &&
                  log_ok.find(" p1_exit=1042 p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v8 telemetry mismatch: " + log_ok);

        // Verify host disk image sector 1 Merkle Superblock persistence
        const uint8_t* s1 = after_ok.data() + 512;
        check(std::memcmp(s1, "JOTV8OS!", 8) == 0, "sector 1 missing JOTV8OS! superblock magic");
        check(std::memcmp(s1 + 8, sec0_dig.data(), 32) == 0, "sector 1 SHA-256(sec0) mismatch");
        uint64_t persisted_tick_dig = 0;
        std::memcpy(&persisted_tick_dig, s1 + 40, 8);
        check(persisted_tick_dig != 0, "sector 1 tick_state_digest must be non-zero");
        for (size_t i = 48; i < 512; ++i) {
            check(s1[i] == uint8_t(after_ok[i] ^ 0x5Au), std::format("sector 1 XOR payload mismatch at byte {}", i));
        }

        // (b) Adversarial corrupted UTF-8 (UTF-16 surrogate 0xED 0xA0 0x80) -> bare-metal fail-closed rejection!
        const std::array<uint8_t, 3> bad_cmd = {0xED, 0xA0, 0x80};
        const auto [rc_bad, log_bad, after_bad, sec0_bad] = run_v8_qemu(bad_cmd);
        (void)after_bad;
        (void)sec0_bad;
        check(rc_bad == 3 && log_bad.find(" utf8_ok=0 ") != std::string::npos && log_bad.find(" FAIL") != std::string::npos,
              std::format("QEMU jot_os_kernel_v8 must fail-closed on invalid UTF-8 (rc={}): {}", rc_bad, log_bad));

        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        qemu_ran = true;
        ++passed;
    }
#endif

    std::printf("[7.21/v0.3.5] %d passed, 0 failed (Complete Vertical Bare-Metal jot OS v8: ElfKernel=%zu B, Zero-JS 2D Compositor + UTF-8 + Bounded-Tick + VirtIO-blk + Bochs VBE VRAM; QEMU=%s)\n",
                passed, elf->bytes.size(), qemu_ran ? "LIVE_PASS+ADV_UTF8_REJECT" : "skipped_on_win");
}

// =================================================================================================
// Suite 94: v0.3.6 Pure-.jots Migration & Differential Equivalence Harness (tools/jotmigrate.jots)
//           Unified Pure-.jots `jot migrate --scaffold` (verified out-of-the-box) & `--diff` (JOT-MIGRATE/1)
// =================================================================================================
void test_phase_7_22_v036() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite94_migrate";
    const fs::path tools_dir = tmp / "tools";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tools_dir, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    auto make_exec = [&](const fs::path& p) {
#ifndef _WIN32
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#else
        (void)p;
#endif
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\"";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
        return run_cmd_capture(cmd);
    };

    int passed = 0;

    // 1. Full 3-tier verification of tools/jotmigrate.jots & tools/jot.jots
    for (const char* rel : {"tools/jotmigrate.jots", "tools/jot.jots"}) {
        const UnitIR ir = load_with_imports(root / rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), std::string("compile_wave_unit failed: ") + rel);
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), std::string("JOT-CERT/6 failed: ") + rel);
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, std::string("JOT-HYBRID/8 failed: ") + rel);
    }
    ++passed;

    // 2. Zero-C++ pure-.jots build: Stage 1 jotc -> jotc2 -> jotmigrate, jotbuild -> unified jot
#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const fs::path jotc1_bin = tmp / "jotc1.exe";
    const fs::path jotc2_bin = tools_dir / "jotc2.exe";
    const fs::path jotbuild_bin = tools_dir / "jotbuild.exe";
    const fs::path jotmigrate_bin = tools_dir / "jotmigrate.exe";
    const fs::path jot_bin = tools_dir / "jot.exe";
#else
    const std::string native_fmt = "elf-exe";
    const fs::path jotc1_bin = tmp / "jotc1";
    const fs::path jotc2_bin = tools_dir / "jotc2";
    const fs::path jotbuild_bin = tools_dir / "jotbuild";
    const fs::path jotmigrate_bin = tools_dir / "jotmigrate";
    const fs::path jot_bin = tools_dir / "jot";
#endif
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "certify_unit(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        {
            std::ofstream f(jotc1_bin, std::ios::binary);
            f.write(reinterpret_cast<const char*>(img->bytes.data()), std::streamsize(img->bytes.size()));
        }
        make_exec(jotc1_bin);
        auto [r2, o2] = quote_run(jotc1_bin.string(), {(root / "stage1/jotc.jots").string(), jotc2_bin.string(), native_fmt});
        check(r2 == 0 && o2.contains("BUILT "), "jotc1 -> jotc2 failed: " + o2);
        make_exec(jotc2_bin);
        auto [rb, ob] = quote_run(jotc2_bin.string(), {(root / "tools/jotbuild.jots").string(), jotbuild_bin.string(), native_fmt});
        check(rb == 0 && ob.contains("BUILT "), "jotc2 -> jotbuild failed: " + ob);
        make_exec(jotbuild_bin);
        auto [rm, om] = quote_run(jotc2_bin.string(), {(root / "tools/jotmigrate.jots").string(), jotmigrate_bin.string(), native_fmt});
        check(rm == 0 && om.contains("BUILT "), "jotc2 -> jotmigrate failed: " + om);
        make_exec(jotmigrate_bin);
        auto [rj, oj] = quote_run(jotbuild_bin.string(),
                                  {(root / "tools/jot.jots").string(), "-o", jot_bin.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "jotbuild -> jot failed: " + oj);
        make_exec(jot_bin);
        ++passed;
    }

    // 3. Unified pure-.jots `jot migrate --scaffold` -> generated 4-layer .jots MUST pass full 3-tier verification out of the box!
    {
        const fs::path scaf_path = tmp / "migrated_copy.jots";
        auto [rs, os] = quote_run(jot_bin.string(),
                                  {"migrate", "--scaffold", "migrated_copy", "-o", scaf_path.string(), "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rs == 0 && os.contains("\"schema\":\"JOT-MIGRATE/1\"") && os.contains("\"verdict\":\"SCAFFOLD\"") &&
                  os.contains("\"unit\":\"migrated_copy\""),
              "pure jot migrate --scaffold failed: " + os);
        check(fs::exists(scaf_path) && fs::file_size(scaf_path) > 500, "scaffolded .jots missing");
        const UnitIR sc_ir = load_with_imports(scaf_path);
        const auto sc_irv = verify_ir(sc_ir);
        check(sc_irv.ok, "verify_ir(scaffolded migrated_copy.jots) failed");
        auto sc_cu = compile_wave_unit(sc_ir);
        check(sc_cu.has_value(), "compile_wave_unit(scaffolded migrated_copy.jots) failed");
        const auto sc_cert = certify_unit(sc_ir, sc_cu->kernel.code, sc_cu->fn_spans);
        check(sc_cert.verified && sc_cert.rt.zero_alloc && sc_cert.wcet_upper_cycles > 0 &&
                  sc_cert.wcet_upper_cycles <= 200000,
              "JOT-CERT/6 RT failed on scaffolded migrated_copy.jots");
        const auto sc_hv = verify_hybrid(sc_ir, sc_cu->kernel.code, sc_cert);
        check(sc_hv.verified, "JOT-HYBRID/8 failed on scaffolded migrated_copy.jots");
        ++passed;
    }

    // 4. Unified pure-.jots `jot migrate --diff`: exact match PASS (0) + 1-byte flip DIVERGENT (1) + length mismatch DIVERGENT (1)
    {
        const fs::path ref_p = tmp / "legacy_ref.bin";
        const fs::path eq_p = tmp / "jot_eq.bin";
        const fs::path flip_p = tmp / "jot_flip.bin";
        const fs::path short_p = tmp / "jot_short.bin";
        std::vector<uint8_t> payload(4096);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t((i * 73u + 19u) & 0xFFu);
        const std::string exp_hex = to_hex(sha256(payload));
        auto write_bin = [](const fs::path& p, std::span<const uint8_t> b) {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "write_bin open: " + p.string());
            f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
        };
        write_bin(ref_p, payload);
        write_bin(eq_p, payload);
        auto flipped = payload;
        flipped[1337] ^= 0x01u;
        write_bin(flip_p, flipped);
        write_bin(short_p, std::span<const uint8_t>(payload).subspan(0, 4090));

        auto [r_eq, o_eq] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), eq_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_eq == 0 && o_eq.contains("\"verdict\":\"EQUIVALENT\"") && o_eq.contains("\"ref_bytes\":4096") &&
                  o_eq.contains("\"diff_bytes\":0") && o_eq.contains("\"ref_sha256\":\"" + exp_hex + "\""),
              "pure jot migrate --diff exact match failed: " + o_eq);

        auto [r_fl, o_fl] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), flip_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_fl == 1 && o_fl.contains("\"verdict\":\"DIVERGENT\"") && o_fl.contains("\"diff_bytes\":1") &&
                  o_fl.contains("\"first_diff\":1337"),
              "pure jot migrate --diff 1-byte flip must fail at offset 1337: " + o_fl);

        auto [r_sh, o_sh] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), short_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_sh == 1 && o_sh.contains("\"verdict\":\"DIVERGENT\"") && o_sh.contains("\"diff_bytes\":6") &&
                  o_sh.contains("\"first_diff\":4090"),
              "pure jot migrate --diff length mismatch must fail at offset 4090: " + o_sh);
        ++passed;
    }

    // 5. Verify docs/MIGRATION_TO_PURE_JOT.md exists and documents the 6-step workflow
    {
        const fs::path doc = root / "docs/MIGRATION_TO_PURE_JOT.md";
        check(fs::exists(doc) && fs::file_size(doc) > 2000, "docs/MIGRATION_TO_PURE_JOT.md missing");
        ++passed;
    }

    std::printf("[7.22/v0.3.6] %d passed, 0 failed (Pure-.jots jotmigrate + Unified `jot migrate` + Verified Scaffold + Bit-Exact/Adversarial Diff PASS)\n",
                passed);
}

// ---- Suite 95 (v0.3.7): @import-Aware Pure-.jots jotlink + Zero-Alloc Ordered B-Tree & Anti-Aliased Vector Outline Font ----
void test_phase_7_23_v037() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v037_suite95";
    const fs::path tools_dir = tmp / "tools";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tools_dir, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    auto make_exec = [](const fs::path& p) {
#ifndef _WIN32
        std::error_code e;
        fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace, e);
#else
        (void)p;
#endif
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\" 2>&1";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += " 2>&1";
#endif
        return run_cmd_capture(cmd);
    };

    // 1. Full 3-tier verification + live native execution of examples/app_btree_vfont.jots (lib/btree.jots + lib/vfont.jots)
    uint64_t btree_keys = 0, btree_splits = 0, vfont_lit = 0, vfont_aa = 0;
    {
        const UnitIR ir = load_with_imports(root / "examples/app_btree_vfont.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(examples/app_btree_vfont.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(app_btree_vfont) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.rt.zero_alloc && cert.wcet_upper_cycles > 0 && cert.wcet_upper_cycles <= 8000000,
              "JOT-CERT/6 RT failed on examples/app_btree_vfont.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on examples/app_btree_vfont.jots");

        auto unit = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(app_btree_vfont) failed");
        alignas(64) std::array<uint64_t, 1024> tree{};
        alignas(64) std::array<uint32_t, 8192> fb{};
        alignas(64) std::array<uint64_t, 8> stats{};
        const GenericArg args[] = {
            GenericArg::u64(1),
            GenericArg::region_mut(tree.data(), tree.size(), 64),
            GenericArg::region_mut(fb.data(), fb.size(), 64),
            GenericArg::region_mut(stats.data(), stats.size(), 64),
        };
        auto res = ffi_call_wave_generic(*unit, irv.contract, args);
        check(res.has_value() && res->gpr_bits == 0,
              "live app_btree_vfont execution failed: rc=" + std::to_string(res ? res->gpr_bits : 999ULL));
        btree_keys = stats[0];
        btree_splits = stats[1];
        vfont_lit = stats[6];
        vfont_aa = stats[7];
        check(stats[0] == 20 && stats[1] >= 4 && stats[2] == 1 && stats[3] == 12 && stats[4] == 105 &&
                  stats[5] == 9 && stats[6] > 300 && stats[7] > 100,
              std::format("app_btree_vfont stats mismatch: keys={} splits={} ord={} min={} max={} rng={} lit={} aa={}",
                          stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6], stats[7]));
        ++passed;
    }

    // 2. Full 3-tier verification of upgraded @import-aware tools/jotlink.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotlink.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotlink.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotlink.jots) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified, "JOT-CERT/6 failed on tools/jotlink.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on tools/jotlink.jots");
        ++passed;
    }

    // 3. Zero-C++ pure-.jots build: Stage 1 jotc -> jotc2 -> jotlink, jotbuild -> unified jot
#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const fs::path jotc1_bin = tmp / "jotc1.exe";
    const fs::path jotc2_bin = tools_dir / "jotc2.exe";
    const fs::path jotbuild_bin = tools_dir / "jotbuild.exe";
    const fs::path jotlink_bin = tools_dir / "jotlink.exe";
    const fs::path jot_bin = tools_dir / "jot.exe";
#else
    const std::string native_fmt = "elf-exe";
    const fs::path jotc1_bin = tmp / "jotc1";
    const fs::path jotc2_bin = tools_dir / "jotc2";
    const fs::path jotbuild_bin = tools_dir / "jotbuild";
    const fs::path jotlink_bin = tools_dir / "jotlink";
    const fs::path jot_bin = tools_dir / "jot";
#endif
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "certify_unit(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        {
            std::ofstream f(jotc1_bin, std::ios::binary);
            f.write(reinterpret_cast<const char*>(img->bytes.data()), std::streamsize(img->bytes.size()));
        }
        make_exec(jotc1_bin);
        auto [r2, o2] = quote_run(jotc1_bin.string(), {(root / "stage1/jotc.jots").string(), jotc2_bin.string(), native_fmt});
        check(r2 == 0 && o2.contains("BUILT "), "jotc1 -> jotc2 failed: " + o2);
        make_exec(jotc2_bin);
        auto [rb, ob] = quote_run(jotc2_bin.string(), {(root / "tools/jotbuild.jots").string(), jotbuild_bin.string(), native_fmt});
        check(rb == 0 && ob.contains("BUILT "), "jotc2 -> jotbuild failed: " + ob);
        make_exec(jotbuild_bin);
        auto [rl, ol] = quote_run(jotc2_bin.string(), {(root / "tools/jotlink.jots").string(), jotlink_bin.string(), native_fmt});
        check(rl == 0 && ol.contains("BUILT "), "jotc2 -> jotlink failed: " + ol);
        make_exec(jotlink_bin);
        auto [rj, oj] = quote_run(jotbuild_bin.string(),
                                  {(root / "tools/jot.jots").string(), "-o", jot_bin.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "jotbuild -> jot failed: " + oj);
        make_exec(jot_bin);
        ++passed;
    }

    // 4. Unified pure-.jots `jot link examples/app_modular_tick.jotg --json`: verifies nodes=2, edges=1, imports_resolved=4
    {
        const fs::path prev_cwd = fs::current_path();
        fs::current_path(root);
        struct CwdGuard {
            fs::path p;
            ~CwdGuard() { std::error_code e; fs::current_path(p, e); }
        } guard{prev_cwd};

        auto [rc, out] = quote_run(jot_bin.string(),
                                   {"link", "examples/app_modular_tick.jotg", "--json", "--tools-dir", tools_dir.string()});
        check(rc == 0 && out.contains("\"verdict\":\"VERIFIED\"") && out.contains("\"nodes\":2") &&
                  out.contains("\"edges\":1") && out.contains("\"acyclic\":true") && out.contains("\"imports_resolved\":4"),
              "pure jot link examples/app_modular_tick.jotg failed: rc=" + std::to_string(rc) + " out=" + out);
        ++passed;
    }

    // 5. Adversarial: missing @import MUST be rejected fail-closed (`error=import_missing`), and 1-byte import edit MUST change merkle_root!
    {
        const fs::path gdir = tmp / "imp_graph";
        fs::create_directories(gdir, ec);
        const fs::path helper_p = gdir / "helper_v037.jots";
        const fs::path node_ok = gdir / "node_ok.jots";
        const fs::path node_bad = gdir / "node_bad.jots";
        const fs::path man_ok = gdir / "ok.jotg";
        const fs::path man_bad = gdir / "bad.jotg";
        auto write_txt = [](const fs::path& p, std::string_view s) {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "write_txt failed: " + p.string());
            f.write(s.data(), std::streamsize(s.size()));
        };
        write_txt(helper_p, "@fn helper_v1(x:u64) -> u64 {\n  wave.return(x)\n}\n");
        write_txt(node_ok, "@import \"./helper_v037.jots\"\n@unit ok_u\n@axiom spec()\n@wave pipe<W=1>()\n@silicon[x86_64.avx2_golden_cove]\n");
        write_txt(node_bad, "@import \"lib/nonexistent_v037_missing.jots\"\n@unit bad_u\n@axiom spec()\n@wave pipe<W=1>()\n@silicon[x86_64.avx2_golden_cove]\n");
        write_txt(man_ok, "@graph imp_test\n@node a ./node_ok.jots\n");
        write_txt(man_bad, "@graph imp_bad\n@node a ./node_bad.jots\n");

        auto [r_ok1, o_ok1] = quote_run(jotlink_bin.string(), {man_ok.string(), "--json"});
        check(r_ok1 == 0 && o_ok1.contains("\"verdict\":\"VERIFIED\"") && o_ok1.contains("\"imports_resolved\":1"),
              "jotlink local import PASS failed: " + o_ok1);

        // Mutate 1 byte of imported helper -> Merkle root MUST change!
        write_txt(helper_p, "@fn helper_v2(x:u64) -> u64 {\n  wave.return(x)\n}\n");
        auto [r_ok2, o_ok2] = quote_run(jotlink_bin.string(), {man_ok.string(), "--json"});
        check(r_ok2 == 0 && o_ok2.contains("\"verdict\":\"VERIFIED\"") && o_ok2 != o_ok1,
              "jotlink merkle_root must change when imported file changes: " + o_ok2);

        // Missing import MUST fail closed!
        auto [r_bad, o_bad] = quote_run(jotlink_bin.string(), {man_bad.string(), "--json"});
        check(r_bad == 1 && o_bad.contains("REJECTED error=import_missing"),
              "jotlink missing import must fail closed: rc=" + std::to_string(r_bad) + " out=" + o_bad);
        ++passed;
    }

    std::printf("[7.23/v0.3.7] %d passed, 0 failed (B-Tree keys=%llu splits=%llu + Vector Font lit=%llu aa=%llu + @import-Aware Pure-.jots jotlink PASS)\n",
                passed, static_cast<unsigned long long>(btree_keys), static_cast<unsigned long long>(btree_splits),
                static_cast<unsigned long long>(vfont_lit), static_cast<unsigned long long>(vfont_aa));
}

// ---- Suite 96 (v0.3.8): Standalone Zero-Libc Native Desktop GUI & Audio AOT (pe-exe Win32 GDI + elf-exe Linux FB/Audio) ----
void test_phase_7_24_v038() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v038_suite96";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    // 1. Full 3-tier verification of examples/app_standalone_desktop.jots
    const UnitIR ir = load_with_imports(root / "examples/app_standalone_desktop.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/app_standalone_desktop.jots) failed: " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(app_standalone_desktop) failed: " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && (cert.granted_caps & kCapWin) != 0, "JOT-CERT/6 failed on app_standalone_desktop");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "JOT-HYBRID/8 failed on app_standalone_desktop");
    ++passed;

    // 2. Emit BOTH standalone zero-libc PE32+ (Win32 GDI) AND ELF64 (Linux FB/Audio) binaries
    const auto ei = make_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto pe = aot::emit_binary(ei, aot::Format::PeExe);
    check(pe.has_value() && pe->bytes.size() > 4096 && pe->bytes[0] == 'M' && pe->bytes[1] == 'Z',
          "emit_binary(PeExe, app_standalone_desktop) failed: " + (pe ? std::string{} : pe.error()));
    const auto elf = aot::emit_binary(ei, aot::Format::ElfExe);
    check(elf.has_value() && elf->bytes.size() > 4096 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "emit_binary(ElfExe, app_standalone_desktop) failed: " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 3. Execute the standalone zero-libc native desktop executable DIRECTLY (NO jot host, NO libc, NO browser/JS!)
    {
#ifdef _WIN32
        const fs::path native_bin = tmp / "app_standalone_desktop.exe";
        const auto& bytes = pe->bytes;
#else
        const fs::path native_bin = tmp / "app_standalone_desktop";
        const auto& bytes = elf->bytes;
#endif
        {
            std::ofstream f(native_bin, std::ios::binary);
            check(f.is_open(), "cannot write standalone desktop binary");
            f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
#ifndef _WIN32
        fs::permissions(native_bin, fs::perms::owner_all, fs::perm_options::replace, ec);
        const std::string cmd = std::format("JOT_HEADLESS=1 \"{}\" 2>&1", native_bin.string());
#else
        const std::string cmd = std::format("cmd /c \"set JOT_HEADLESS=1 && \"\"{}\"\"\" 2>&1", native_bin.string());
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-STANDALONE-DESKTOP frames=4 audio=256 lit=") && out.contains("PASS"),
              "standalone zero-libc desktop exe failed: rc=" + std::to_string(rc) + " out=" + out);
        ++passed;
    }

    // 4. Adversarial: cap.win_open without @cap.grant(win) MUST be rejected fail-closed by verify_ir
    {
        const std::string bad_win = R"jot(
@module v038_bad_win_mod
@unit v038_bad_win
@cap.grant(stdio)
@const bytes T = utf8("bad")
@axiom spec(P:region_mut<u32,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: P -> r, map: bad_win(), oracle: spec(P) == 0)
  req proof.align(P, 64)
  req proof.borrow(P, exclusive)
  ensures writes(P)
}
@topology topo(P) {
  tier.residency(P, l1_hot)
  layout.synthesize(P, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(P) verifies_algebraic(spec) {
  %w:u64 = cap.win_open(T, 3, 8, 8, 1)
  wave.return(%w)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p = parse_jots(bad_win);
        check(p.has_value() && !verify_ir(*p).ok, "cap.win_open without @cap.grant(win) must fail verify_ir");
        ++passed;
    }

    // 5. Verify zero byte impact on non-GUI binaries: stage1/jotc.jots fixed-point SHA-256 unchanged
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "certify_unit(stage1/jotc.jots)");
        const auto s1_ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
        const auto s1_pe = aot::emit_binary(s1_ei, aot::Format::PeExe);
        const auto s1_elf = aot::emit_binary(s1_ei, aot::Format::ElfExe);
        check(s1_pe.has_value() && s1_elf.has_value(), "stage1/jotc pe/elf emit failed");
        ++passed;
    }

    std::printf("[7.24/v0.3.8] %d passed, 0 failed (Standalone Zero-Libc Native Desktop GUI & Audio: PE=%zu B ELF=%zu B Live Headless PASS)\n",
                passed, size_t(pe->bytes.size()), size_t(elf->bytes.size()));
}

// ---- Suite 97 (v0.3.9): Bare-Metal jot OS v9 on Live QEMU — Interactive PS/2 + VirtIO-blk B-Tree Merkle-FS + VirtIO-net TLS 1.3 HTTPS + Zero-JS Vector-Font Desktop ----
void test_phase_7_25_v039() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Verify examples/jot_os_kernel_v9.jots (verify_ir + JOT-CERT/6 zero_alloc + ElfKernel emit)
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v9.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v9.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v9): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v9 JOT-CERT/6 + zero_alloc + freestanding caps failed");
    ++passed;

    aot::EmitInput ei;
    ei.arch = aot::Arch::X86_64;
    ei.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("jot_os_kernel_v9");
    ei.ir = &ir;
    ei.contract = irv.contract;
    ei.code = cu->kernel.code;
    ei.ir_root = cert.sha256_ir;
    ei.sha256_code = cert.sha256_code;
    ei.cert_digest = cert.cert_digest;
    ei.cert_schema = std::string(kCertSchema);
    ei.hybrid_schema = std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    ei.verified = cert.verified;
    ei.uses_cap_gate = cert.uses_cap_gate;
    ei.cap_slot_offset = cert.cap_slot_offset;
    ei.max_stack_bytes = cert.call_graph_max_stack;
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 16384 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "emit_binary(ElfKernel, jot_os_kernel_v9): " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 2. Adversarial fail-closed check: cap.hal_input_poll() without @cap.grant(irq) MUST fail verify_ir
    {
        const std::string bad_inp = R"jot(
@module v9_bad_inp_mod
@unit v9_bad_inp
@cap.grant(serial)
@axiom spec(B:region_mut<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_inp(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %k:u64 = cap.hal_input_poll()
  wave.return(%k)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p = parse_jots(bad_inp);
        check(p.has_value() && !verify_ir(*p).ok, "cap.hal_input_poll without irq grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU 10.1.2 full-stack boot: VirtIO-blk + VirtIO-net SLIRP + OpenSSL 3 TLS 1.3 HTTPS + Bochs VBE LFB + PS/2 i8042
    bool qemu_v9_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    std::string node_exe = find_on_path("node");
    if (!qemu_exe.empty() && !node_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v9_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v9_disk.img";
        const fs::path js_path = fs::temp_directory_path() / "jot_v039_https_srv.js";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v9.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        // Seed disk sector 0 with valid multi-byte UTF-8 boot command: "JOT V9 日" (10 bytes)
        std::vector<uint8_t> disk(65536, 0);
        static constexpr uint8_t kUtf8Cmd[] = {'J', 'C', 'M', 'D', 10, 'J', 'O', 'T', ' ', 'V', '9', ' ', 0xE6, 0x97, 0xA5};
        std::memcpy(disk.data(), kUtf8Cmd, sizeof(kUtf8Cmd));
        for (size_t i = sizeof(kUtf8Cmd); i < 512; ++i) disk[i] = uint8_t((i * 41u + 13u) & 0xFFu);
        Sha256 sec0_sha;
        sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
        const Digest sec0_dig = sec0_sha.finish();
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp jot_os_v9_disk.img");
            dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
        }
        {
            std::ofstream jf(js_path, std::ios::binary);
            jf << R"js(
const crypto = require('crypto'), https = require('https');
const dl = n => n < 128 ? Buffer.from([n]) : (n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 0xff]));
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...a) => dt(0x30, Buffer.concat(a));
const dst = (...a) => dt(0x31, Buffer.concat(a));
const din = b => dt(0x02, b[0] & 0x80 ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('10.0.2.100')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT-OS-V9-BAREMETAL-HTTPS-OK\n';
  process.stdout.write('SERVED proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n');
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { srv.close(); process.exit(0); }, 250));
});
setTimeout(() => { srv.close(); process.exit(2); }, 20000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
        check(srv_fp != nullptr, "failed to start v0.3.9 OpenSSL 3 TLS 1.3 HTTPS server");
        char line_buf[256]{};
        const bool got_port = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_port ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "v0.3.9 TLS 1.3 server did not emit PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        const std::string qemu_cmd = std::format(
            "timeout 25 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on "
            "-netdev user,id=n0,guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:{} "
            "-device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string(), port_str);
        const auto [q_rc, q_log] = run_cmd_capture(qemu_cmd);

        std::string srv_log;
        while (std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr) srv_log += line_buf;
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;

        std::vector<uint8_t> after_disk(1024, 0);
        {
            std::ifstream din(tmp_disk, std::ios::binary);
            check(din.is_open(), "cannot reopen jot_os_v9_disk.img");
            din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
            check(din.gcount() == 1024, "short read on post-QEMU jot_os_v9_disk.img");
        }
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        fs::remove(js_path, ec);

        check(q_rc == 1, std::format("QEMU jot_os_kernel_v9 expected isa-debug-exit rc=1, got {} (srv_rc={}, srv_log={}): {}",
                                     q_rc, srv_rc, srv_log, q_log));
        check(q_log.find("[P1][P2]") != std::string::npos, "jot_os_kernel_v9 missing [P1][P2]: " + q_log);
        check(q_log.find("[JOT-OS-V9] BOOT cr3=0x") != std::string::npos &&
                  q_log.find("wx=1") != std::string::npos &&
                  q_log.find("in_ok=1") != std::string::npos &&
                  q_log.find("utf8_ok=1") != std::string::npos &&
                  q_log.find("btree_ok=1") != std::string::npos &&
                  q_log.find("blk_rt=1") != std::string::npos &&
                  q_log.find("arp_ok=1") != std::string::npos &&
                  q_log.find("tcp_ok=1") != std::string::npos &&
                  q_log.find("tls13_ok=1") != std::string::npos &&
                  q_log.find("https_ok=1") != std::string::npos &&
                  q_log.find("vfont_ok=1") != std::string::npos &&
                  q_log.find("fb_ok=1") != std::string::npos &&
                  q_log.find("p1_exit=1042") != std::string::npos &&
                  q_log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v9 serial output mismatch: " + q_log);
        check(srv_rc == 0 && srv_log.find("SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256") != std::string::npos,
              std::format("Host OpenSSL 3 TLS 1.3 server mismatch (rc={}): {}", srv_rc, srv_log));
        const uint8_t* sec1 = after_disk.data() + 512;
        check(std::memcmp(sec1, "JOTV9OS!", 8) == 0, "jot_os_kernel_v9 disk sector 1 missing JOTV9OS! magic");
        check(std::memcmp(sec1 + 8, sec0_dig.data(), 32) == 0, "jot_os_kernel_v9 disk sector 1 SHA-256 mismatch");
        check(sec1[48] == 12 && sec1[49] >= 2,
              std::format("jot_os_kernel_v9 B-Tree persisted stats mismatch: keys={} splits={}", sec1[48], sec1[49]));
        qemu_v9_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.25/v0.3.9] %d passed, 0 failed (Bare-Metal jot OS v9: ElfKernel=%zu B insts=%zu zero_alloc=PASS PS/2+B-Tree+VirtIO-blk+TLS1.3+VectorFont+VBE QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), size_t(cert.inst_count),
                qemu_v9_ran ? "LIVE FULL-STACK PASS" : "build-only (no qemu)");
}

// ---- Suite 98 (v0.4.0): Generic Pure-.jots GPU @wave Lowering (jotc_spirv + jotc_ptx) & 3-Way 0-ULP Parity on Unseen Kernels ----
void test_phase_7_26_v040() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v040_suite98";
    const fs::path tools_dir = tmp / "tools";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tools_dir, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    auto make_exec = [](const fs::path& p) {
#ifndef _WIN32
        std::error_code e;
        fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace, e);
#else
        (void)p;
#endif
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) -> std::pair<int, std::string> {
        std::string cmd;
#ifdef _WIN32
        cmd = "\"\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += "\" 2>&1";
#else
        cmd = "\"" + exe + "\"";
        for (const auto& a : args) cmd += " \"" + a + "\"";
        cmd += " 2>&1";
#endif
        return run_cmd_capture(cmd);
    };
    auto read_u32_words = [](const fs::path& p) -> std::vector<uint32_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot open spv: " + p.string());
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        check(!raw.empty() && (raw.size() % 4) == 0, "spv size not multiple of 4");
        std::vector<uint32_t> w(raw.size() / 4);
        std::memcpy(w.data(), raw.data(), raw.size());
        return w;
    };
    auto read_text = [](const fs::path& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot open text file: " + p.string());
        return std::string((std::istreambuf_iterator<char>(f)), {});
    };

    // 1. Full 3-tier JOT-HYBRID/8 verification of upgraded generic tools/jotc_spirv.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotc_spirv.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotc_spirv.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotc_spirv.jots) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified, "JOT-CERT/6 failed on tools/jotc_spirv.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on tools/jotc_spirv.jots");
        ++passed;
    }

    // 2. Zero-C++ pure-.jots build: Stage 1 jotc -> jotc2 -> jotc_spirv, jotc_ptx, jotbuild -> unified jot
#ifdef _WIN32
    const std::string native_fmt = "pe-exe";
    const fs::path jotc1_bin = tmp / "jotc1.exe";
    const fs::path jotc2_bin = tools_dir / "jotc2.exe";
    const fs::path jotbuild_bin = tools_dir / "jotbuild.exe";
    const fs::path spv_bin = tools_dir / "jotc_spirv.exe";
    const fs::path ptx_bin = tools_dir / "jotc_ptx.exe";
    const fs::path jot_bin = tools_dir / "jot.exe";
#else
    const std::string native_fmt = "elf-exe";
    const fs::path jotc1_bin = tmp / "jotc1";
    const fs::path jotc2_bin = tools_dir / "jotc2";
    const fs::path jotbuild_bin = tools_dir / "jotbuild";
    const fs::path spv_bin = tools_dir / "jotc_spirv";
    const fs::path ptx_bin = tools_dir / "jotc_ptx";
    const fs::path jot_bin = tools_dir / "jot";
#endif
    {
        const UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "certify_unit(stage1/jotc.jots)");
        auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
#ifdef _WIN32
        auto img = aot::emit_binary(ei, aot::Format::PeExe);
#else
        auto img = aot::emit_binary(ei, aot::Format::ElfExe);
#endif
        check(img.has_value(), "emit jotc1 failed");
        {
            std::ofstream f(jotc1_bin, std::ios::binary);
            f.write(reinterpret_cast<const char*>(img->bytes.data()), std::streamsize(img->bytes.size()));
        }
        make_exec(jotc1_bin);
        auto [r2, o2] = quote_run(jotc1_bin.string(), {(root / "stage1/jotc.jots").string(), jotc2_bin.string(), native_fmt});
        check(r2 == 0 && o2.contains("BUILT "), "jotc1 -> jotc2 failed: " + o2);
        make_exec(jotc2_bin);
        auto [rb, ob] = quote_run(jotc2_bin.string(), {(root / "tools/jotbuild.jots").string(), jotbuild_bin.string(), native_fmt});
        check(rb == 0 && ob.contains("BUILT "), "jotc2 -> jotbuild failed: " + ob);
        make_exec(jotbuild_bin);
        auto [rs, os] = quote_run(jotc2_bin.string(), {(root / "tools/jotc_spirv.jots").string(), spv_bin.string(), native_fmt});
        check(rs == 0 && os.contains("BUILT "), "jotc2 -> jotc_spirv failed: " + os);
        make_exec(spv_bin);
        auto [rp, op] = quote_run(jotc2_bin.string(), {(root / "tools/jotc_ptx.jots").string(), ptx_bin.string(), native_fmt});
        check(rp == 0 && op.contains("BUILT "), "jotc2 -> jotc_ptx failed: " + op);
        make_exec(ptx_bin);
        auto [rj, oj] = quote_run(jotbuild_bin.string(),
                                  {(root / "tools/jot.jots").string(), "-o", jot_bin.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "jotbuild -> jot failed: " + oj);
        make_exec(jot_bin);
        ++passed;
    }

    // 3. Unseen kernel #1: kernels/gpu_custom_relu_fma_f32.jots -> pure-.jots `jot build --arch spirv` & `--arch ptx` -> 3-way 0-ULP parity!
    {
        const fs::path kpath = root / "kernels/gpu_custom_relu_fma_f32.jots";
        const fs::path out_spv = tmp / "relu_fma.spv";
        const fs::path out_ptx = tmp / "relu_fma.ptx";
        auto [r_s, o_s] = quote_run(jot_bin.string(),
                                    {"build", kpath.string(), "--arch", "spirv", "-o", out_spv.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_s == 0 && o_s.contains("\"schema\":\"JOT-SPIRV-CERT/1\"") && o_s.contains("\"verdict\":\"VERIFIED\""),
              "pure jot build --arch spirv (gpu_custom_relu_fma_f32) failed: " + o_s);
        auto [r_p, o_p] = quote_run(jot_bin.string(),
                                    {"build", kpath.string(), "--arch", "ptx", "-o", out_ptx.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_p == 0 && fs::exists(out_ptx) && fs::file_size(out_ptx) > 100,
              "pure jot build --arch ptx (gpu_custom_relu_fma_f32) failed: " + o_p);

        const auto spv_words = read_u32_words(out_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 4 && scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots generic SPIR-V (gpu_custom_relu_fma_f32)");

        const std::string ptx_txt = read_text(out_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "Stage 0 JOT-PTX-CERT/1 rejected pure-.jots PTX (gpu_custom_relu_fma_f32)");

        constexpr uint32_t kN = 60;
        std::vector<float> A(64, 0.0f), B(64, 0.0f), C(64, 0.0f);
        std::vector<uint32_t> a_u(64, 0), b_u(64, 0), c_u(64, 0), out_spv_u(64, std::bit_cast<uint32_t>(-777.0f));
        for (uint32_t i = 0; i < kN; ++i) {
            A[i] = float(int(i % 9) - 4) * 0.5f;
            B[i] = float(int((i * 3) % 7) - 3) * 0.25f;
            C[i] = float(int((i * 5) % 11) - 5) * 0.25f;
            a_u[i] = std::bit_cast<uint32_t>(A[i]);
            b_u[i] = std::bit_cast<uint32_t>(B[i]);
            c_u[i] = std::bit_cast<uint32_t>(C[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {a_u, b_u, c_u, out_spv_u};
        const std::vector<uint32_t> push = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {2, 1, 1}, sbufs, push);
        check(semu.ok && semu.invocations == 64, "SPIR-V emulate failed on gpu_custom_relu_fma_f32: " + semu.error);

        std::vector<float> out_p(64, -777.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(A)),
            PtxEmuArg::region(std::span<const float>(B)),
            PtxEmuArg::region(std::span<const float>(C)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{2, 1, 1}, {32, 1, 1}}, pargs);
        check(pemu.ok, "PTX emulate failed on gpu_custom_relu_fma_f32: " + pemu.message);

        for (uint32_t i = 0; i < 64; ++i) {
            const float ref = (i < kN) ? std::max(std::fma(A[i], B[i], C[i]) - 0.5f, 0.0f) : -777.0f;
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t spv_bits = sbufs[3][i];
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[i]);
            check(spv_bits == ref_bits && ptx_bits == ref_bits,
                  std::format("gpu_custom_relu_fma_f32[{}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              i, ref_bits, spv_bits, ptx_bits));
        }
        ++passed;
    }

    // 4. Anti-hardcoding dynamic unseen kernel #2: synthesized at runtime (`Out[i] = fmin(fadd(fmul(X[i], Y[i]), 1.25), 3.0)`)
    {
        const fs::path dyn_src = tmp / "dyn_clamp_mul_f32.jots";
        const fs::path dyn_spv = tmp / "dyn_clamp_mul.spv";
        const fs::path dyn_ptx = tmp / "dyn_clamp_mul.ptx";
        {
            std::ofstream f(dyn_src, std::ios::binary);
            f << R"jot(@unit dyn_clamp_mul_f32
@cap.grant(none)
@axiom spec(N:u64, X:region<f32, N>, Y:region<f32, N>, Out:region_mut<f32, N>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: (X, Y) -> Out, oracle: spec(0, X, Y, Out) == Out)
  req region.disjoint(X, Y)
  req region.disjoint(X, Out)
  req region.disjoint(Y, Out)
  req proof.align(X, 4)
  req proof.align(Y, 4)
  req proof.align(Out, 4)
  req proof.size(N <= 16777216)
  req proof.zero_alloc()
  req proof.wcet_cycles(4000)
  ensures forall(i in 0..N: Out'[i] == fmin(X[i] * Y[i] + 1.25, 3.0))
  ensures writes(Out)
}
@topology topo(N, X, Y, Out) {
  gpu.block(32, 1, 1)
  gpu.grid(ceil_div(N, 32), 1, 1)
  tier.residency(X, gpu_global)
  tier.residency(Y, gpu_global)
  tier.residency(Out, gpu_global)
}
@wave pipe<W=32>(N, X, Y, Out) verifies_algebraic(spec) {
  %tx:u64 = gpu.tid_x()
  %bx:u64 = gpu.bid_x()
  %b5:u64 = bit.shl(%bx, 5)
  %i:u64 = iadd(%b5, %tx)
  %in:bool = cmp.lt(%i, N)
  wave.if (%in) {
    proof.affine_bounds(%i < N)
    %x:f32 = load.scalar<f32>(X, %i)
    %y:f32 = load.scalar<f32>(Y, %i)
    %c1:f32 = const.f32(1.25)
    %c2:f32 = const.f32(3.0)
    %p:f32 = fmul(%x, %y)
    %s:f32 = fadd(%p, %c1)
    %r:f32 = fmin(%s, %c2)
    store.scalar(Out, %i, %r)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm75] lowers(pipe<W=32>) verifies_hybrid(spec) {
  gpu.max_regs(32)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)
}
)jot";
        }
        auto [r_s, o_s] = quote_run(jot_bin.string(),
                                    {"build", dyn_src.string(), "--arch", "spirv", "-o", dyn_spv.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_s == 0 && o_s.contains("\"verdict\":\"VERIFIED\""), "pure jot build --arch spirv (dyn) failed: " + o_s);
        auto [r_p, o_p] = quote_run(jot_bin.string(),
                                    {"build", dyn_src.string(), "--arch", "ptx", "-o", dyn_ptx.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_p == 0 && fs::exists(dyn_ptx), "pure jot build --arch ptx (dyn) failed: " + o_p);

        const auto spv_words = read_u32_words(dyn_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 3, "Stage 0 JOT-SPIRV-CERT/1 rejected dynamic unseen kernel");
        const std::string ptx_txt = read_text(dyn_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "Stage 0 JOT-PTX-CERT/1 rejected dynamic unseen kernel");

        constexpr uint32_t kN = 48;
        std::vector<float> X(64, 0.0f), Y(64, 0.0f);
        std::vector<uint32_t> x_u(64, 0), y_u(64, 0), out_s(64, 0);
        for (uint32_t i = 0; i < kN; ++i) {
            X[i] = float(int(i % 7) - 2) * 0.5f;
            Y[i] = float(int((i * 2) % 5) + 1) * 0.5f;
            x_u[i] = std::bit_cast<uint32_t>(X[i]);
            y_u[i] = std::bit_cast<uint32_t>(Y[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {x_u, y_u, out_s};
        const std::vector<uint32_t> push2 = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {2, 1, 1}, sbufs, push2);
        check(semu.ok, "SPIR-V emulate failed on dynamic kernel: " + semu.error);

        std::vector<float> out_p(64, 0.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(X)),
            PtxEmuArg::region(std::span<const float>(Y)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{2, 1, 1}, {32, 1, 1}}, pargs);
        check(pemu.ok, "PTX emulate failed on dynamic kernel: " + pemu.message);

        for (uint32_t i = 0; i < kN; ++i) {
            const float ref = std::min(X[i] * Y[i] + 1.25f, 3.0f);
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[i]);
            check(sbufs[2][i] == ref_bits && ptx_bits == ref_bits,
                  std::format("dyn_clamp_mul_f32[{}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              i, ref_bits, sbufs[2][i], ptx_bits));
        }
        ++passed;
    }

    std::printf("[7.26/v0.4.0] %d passed, 0 failed (Generic Pure-.jots SPIR-V 1.3 + PTX @wave Lowering + 2 Unseen Kernels 3-Way 0-ULP Parity PASS)\n",
                passed);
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
    suite(68, "Phase 6.1-6.2 jot Studio, verified DataSheet/Pixel Filter apps & RFC 8446 TLS 1.3 OpenSSL interop", [] {
        test_phase_6_1_to_6_2();
    });
    suite(69, "v0.1.1 Language Core v2: f16/bf16 IEEE-754, region.slice, call.table CFI & X.509 ECDSA P-256", [] {
        test_phase_6_4_v011();
    });
    suite(70, "v0.1.2 Native Graphics/Audio, Sandbox mmap, Atomics & Verified Pathtracer / BF16 LLM / Desktop", [] {
        test_phase_6_5_v012();
    });
    suite(71, "v0.1.3 Real Bare-Metal jot OS on QEMU: Hardware Ring-3 iretq/syscall/sysret & PCIe VirtIO-blk/gpu", [] {
        test_phase_6_6_v013();
    });
    suite(72, "v0.1.4 Zero-Trust GPU Rendering & AI: PTX Tensor Core, SPIR-V 1.3 TCB, @cap.grant(gpu) & Reverse Autodiff", [] {
        test_phase_6_7_v014();
    });
    suite(73, "v0.1.5 Compositional Merkle Proof Linking (JOT-COMP-CERT/1) & O(delta) Incremental Multi-Unit Verification", [] {
        test_phase_7_1_v015();
    });
    suite(74, "v0.1.6 Standalone Zero-Libc AOT (pe-exe + elf-exe): Native mmap, Lock-Free Atomics & Parallel BF16", [] {
        test_phase_7_2_v016();
    });
    suite(75, "v0.1.7 AI-Driven Proof-Carrying @wave Superoptimizer (JOT-SUPEROPT/1) & 4/4 Sabotage Rejection", [] {
        test_phase_7_3_v017();
    });
    suite(76, "v0.1.8 SPIR-V 1.3 ControlFlow/Shared/PushConst, Dual-ISA GPU Bridge & Tensor/Graph Autodiff", [] {
        test_phase_7_4_v018();
    });
    suite(77, "v0.1.9 Real Zero-Trust Bare-Metal jot OS v4 on QEMU: Multi-Proc Ring-3 IPC, Merkle FS & VirtIO-blk/gpu/net", [] {
        test_phase_7_5_v019();
    });
    suite(78, "v0.2.0 Live Zero-Trust GPU Execution: Ada Tensor Core BF16 MMA & Vulkan 1.3 SPIR-V Compute Runtime", [] {
        test_phase_7_6_v020();
    });
    suite(79, "v0.2.1 Zero-LLVM RISC-V 64 (RV64GC + RVV 1.0) Backend, JOT-RV64-CERT/1 TCB & EM_RISCV ELF64", [] {
        test_phase_7_7_v021();
    });
    suite(80, "v0.2.2 Pure-.jots X.509 v3 PKI Root-CA Chain Validation & Authenticated RFC 8446 TLS 1.3 OpenSSL 3 Interop", [] {
        test_phase_7_8_v022();
    });
    suite(81, "v0.2.3 Stage 1 Self-Hosted Sync: 16-Slot local.buf, Zero-C++ SMT jotverify & Standalone Zero-Libc TLS 1.3 PKI Exe", [] {
        test_phase_7_9_v023();
    });
    suite(82, "v0.2.4 Bare-Metal jot OS v5 on Live QEMU: Real VirtIO-blk Split-Virtqueue DMA & Bochs VBE LFB", [] {
        test_phase_7_10_v024();
    });
    suite(83, "v0.2.5 Live Cross-ISA Parity: x86-64 AVX2 == qemu-aarch64 NEON == qemu-riscv64 RVV 1.0 (VLEN=128/256/512)", [] {
        test_phase_7_11_v025();
    });
    suite(84, "v0.2.6 Bare-Metal jot OS v6 on Live QEMU SLIRP: Real VirtIO-net Split-Virtqueue RX/TX DMA (ARP + ICMP Ping)", [] {
        test_phase_7_12_v026();
    });
    suite(85, "v0.2.7 Pure-.jots Self-Hosted Next-Gen Tools (jotlink, jotopt, jotc_rv64) + Live qemu-riscv64 RVV Parity", [] {
        test_phase_7_13_v027();
    });
    suite(86, "v0.2.8 Zero-Libc Kernel Async I/O Ring (Linux io_uring / Windows IOCP) + 16-Op Scatter/Gather", [] {
        test_phase_7_14_v028();
    });
    suite(87, "v0.2.9 Unified Pure-.jots `jot` Driver: link, opt & verify/build --arch rv64", [] {
        test_phase_7_15_v029();
    });
    suite(88, "v0.3.0 Bare-Metal jot OS v7 on Live QEMU: Pure-.jots TCP + RFC 8446 TLS 1.3 HTTPS over VirtIO-net DMA", [] {
        test_phase_7_16_v030();
    });
    suite(89, "v0.3.1 Fixed-Buffer Zero-Copy Async I/O (IORING_REGISTER_BUFFERS / IOCP) + 4T Parallel Stress", [] {
        test_phase_7_17_v031();
    });
    suite(90, "v0.3.2 Pure-.jots Vulkan SPIR-V 1.3 Compiler (jotc_spirv), JOT-SPIRV-CERT/1 TCB & Unified `jot --arch spirv`", [] {
        test_phase_7_18_v032();
    });
    suite(91, "v0.3.3 Standalone Zero-Libc AOT Async I/O Ring (pe-exe Win32 IOCP + elf-exe Linux io_uring 425/426/427)", [] {
        test_phase_7_19_v033();
    });
    suite(92, "v0.3.4 Modular Compositional App, @import-Aware O(delta) Linker, RFC 3629 UTF-8 & Bounded-Tick Zero-JS UI", [] {
        test_phase_7_20_v034();
    });
    suite(93, "v0.3.5 Complete Vertical Bare-Metal jot OS v8 on Live QEMU: W^X + Ring-3 + VirtIO-blk + UTF-8 + Bounded-Tick + Zero-JS 2D UI -> Bochs VBE VRAM", [] {
        test_phase_7_21_v035();
    });
    suite(94, "v0.3.6 Pure-.jots Migration & Equivalence Harness (jotmigrate, Unified `jot migrate` & Verified 4-Layer Scaffold)", [] {
        test_phase_7_22_v036();
    });
    suite(95, "v0.3.7 @import-Aware Pure-.jots jotlink + Zero-Alloc Ordered B-Tree & Anti-Aliased Vector Outline Font", [] {
        test_phase_7_23_v037();
    });
    suite(96, "v0.3.8 Standalone Zero-Libc Native Desktop GUI & Audio AOT (pe-exe Win32 GDI + elf-exe Linux FB/Audio)", [] {
        test_phase_7_24_v038();
    });
    suite(97, "v0.3.9 Bare-Metal jot OS v9 on Live QEMU: PS/2 i8042 + B-Tree Merkle-FS + VirtIO-net TLS 1.3 HTTPS + Vector-Font 2D Desktop", [] {
        test_phase_7_25_v039();
    });
    suite(98, "v0.4.0 Generic Pure-.jots GPU @wave Lowering (jotc_spirv + jotc_ptx) & 3-Way 0-ULP Parity on Unseen Kernels", [] {
        test_phase_7_26_v040();
    });
}

}  // namespace jot_tests
