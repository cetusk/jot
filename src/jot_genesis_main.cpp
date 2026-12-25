// jot_genesis_main.cpp -- Phase 4.10D: the minimal C++ genesis seed of the pure-.jots toolchain
//
//   jot_genesis --info
//   jot_genesis <input.jots> <output> <pe-exe|elf-exe>
//
// Its one purpose is to turn stage1/jotc.jots into the first jotc; from there on every compiler, verifier and test runner is
// a .jots program (scripts/bootstrap_pure.{ps1,sh} delete this executable right after that step). It is the untrusted wave
// compiler and the Minimal TCB of Stage 0 and nothing else: JOT_GENESIS_ONLY leaves the hybrid verifier, the extended
// capability runtime (operations 9..71), the ARM64 / PTX / kernel backends, the kernel templates and the caches out.
//
// Trust: verify_ir() and certify_unit() (JOT-CERT/6) are the full, unrelaxed checks and must pass before a byte is written.
// The 3-tier hybrid verifier is NOT part of this program, so its images carry hybrid_schema=JOT-GENESIS/0, never
// JOT-HYBRID/<n>; the independent jothybrid judges the jotc that jotc built (bootstrap_pure).
//
// Exit status: 0 built, 1 usage, 2 refused or failed (nothing is written, an existing output keeps its bytes).
#ifndef JOT_GENESIS_ONLY
#define JOT_GENESIS_ONLY 1
#endif
#include "jot_aot_emit.hpp"
#include "jot_wave_compiler.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace jot;

constexpr std::string_view kUsage =
    "usage: jot_genesis <input.jots> <output> <pe-exe|elf-exe>\n"
    "       jot_genesis --info\n";

void say(std::FILE* to, std::string_view s) { std::fwrite(s.data(), 1, s.size(), to); }

int refuse(std::string_view stage, std::string_view why) {
    say(stderr, std::format("GENESIS REFUSED {}: {}\n", stage, why));
    return 2;
}

std::string first_of(const std::vector<Diagnostic>& ds) {
    if (ds.empty()) return "no diagnostic";
    return std::format("{} {} {}", ds.front().code, ds.front().where, ds.front().message);
}

int info() {
    say(stdout, std::format("jot_genesis: minimal bootstrap seed of the pure-.jots toolchain\n"
                            "schema={}\ncert_schema={}\nrecord_schema={}\nformats=pe-exe,elf-exe\nbasic_ops={}..{}\n"
                            "checks=sha256_self_test,verify_ir,certify_unit\nhybrid_verifier=none\nsha256_self_test={}\n",
                            aot::detail::kGenesisSchema, kCertSchema, aot::kAotRecordSchema, uint32_t(kCapOpMin), uint32_t(kCapOpMax),
                            sha256_self_test() ? "ok" : "FAILED"));
    return sha256_self_test() ? 0 : 2;
}

// Writes `bytes` next to `out` and renames the complete file over it.
std::string write_program(const fs::path& out, const std::vector<uint8_t>& bytes) {
    std::error_code ec;
    if (fs::exists(out, ec) && !fs::is_regular_file(out, ec)) return "the output exists and is not a regular file";
    fs::path tmp = out;
    tmp += ".genesis.tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        f.close();
        if (!f) {
            fs::remove(tmp, ec);
            return "cannot write the output";
        }
    }
#ifndef _WIN32
    fs::permissions(tmp, fs::perms(0755), ec);
#endif
    if (!ec) fs::rename(tmp, out, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::remove(tmp, ec);
        return why;
    }
    return {};
}

int build(const std::string& input, const std::string& output, aot::Format fmt) {
    std::error_code ec;
    if (fs::equivalent(input, output, ec) && !ec) return refuse("usage", "the output is the input");

    if (!sha256_self_test()) return refuse("sha256", "the FIPS 180-4 known-answer self-test failed");
    const auto ir = load_jots_with_imports(input);
    if (!ir) return refuse("parse", ir.error().str());

    const IrCheckResult irc = verify_ir(*ir);
    if (!irc.ok) return refuse("verify_ir", first_of(irc.diagnostics));

    const auto unit = compile_wave_unit(*ir);
    if (!unit) return refuse("compile", unit.error());

    const VerificationCertificate cert = certify_unit(*ir, unit->kernel.code, unit->fn_spans);
    if (!cert.verified || !cert.diagnostics.empty()) return refuse(kCertSchema, first_of(cert.diagnostics));

    aot::EmitInput in;
    in.arch = aot::Arch::X86_64;
    in.unit_name = irc.contract.unit;
    in.ir = &*ir;
    in.contract = irc.contract;
    in.code = unit->kernel.code;
    in.ir_root = merkle_root(*ir);
    in.sha256_code = cert.sha256_code;
    in.cert_digest = cert.cert_digest;
    in.cert_schema = std::string(kCertSchema);
    in.hybrid_schema = "JOT-GENESIS/0";
    in.verified = cert.sha256_ir == in.ir_root;
    in.uses_cap_gate = cert.uses_cap_gate;
    in.cap_slot_offset = cert.uses_cap_gate ? size_t(cert.cap_slot_offset) : 0;
    in.max_stack_bytes = cert.call_graph_max_stack;

    const auto plan = aot::detail::make_exe_plan(in);
    if (!plan) return refuse("contract", plan.error());
    if (plan->cfg.ext_ops != 0 || plan->cfg.ext_ops_hi != 0) {
        return refuse("contract", std::format("aot.genesis_basic_ops: '{}' uses capability operations outside {}..{} (ext_ops={:#x}, ext_ops_hi={:#x})",
                                              in.unit_name, uint32_t(kCapOpMin), uint32_t(kCapOpMax), plan->cfg.ext_ops, plan->cfg.ext_ops_hi));
    }
    const auto image = aot::emit_binary(in, fmt);
    if (!image) return refuse("emit", image.error());
    if (const std::string why = write_program(output, image->bytes); !why.empty()) return refuse("write", why);

    say(stdout, std::format("GENESIS BUILT {} ({} B) cert={} ir_root={}\n", output, image->bytes.size(), to_hex(in.cert_digest), to_hex(in.ir_root)));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + argc);
        if (args.size() == 1 && args[0] == "--info") return info();
        if (args.size() == 1 && (args[0] == "--help" || args[0] == "-h")) {
            say(stdout, kUsage);
            return 0;
        }
        if (args.size() == 3 && args[2] == "pe-exe") return build(args[0], args[1], aot::Format::PeExe);
        if (args.size() == 3 && args[2] == "elf-exe") return build(args[0], args[1], aot::Format::ElfExe);
        say(stderr, kUsage);
        return 1;
    } catch (const std::exception& e) {
        return refuse("internal", e.what());
    }
}
