// tests/jot_test_helpers.hpp -- Shared test helpers & process-wide PureToolsCache for modular test TUs
#pragma once

#include "jot_test_api.hpp"
#include "jot_aot_emit.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_tcb.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace jot_tests {

namespace fs = std::filesystem;

inline std::string get_env_str(const char* name) {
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

inline std::string find_on_path(std::string_view exe_name) {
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

inline std::pair<int, std::string> run_cmd_capture(const std::string& cmd) {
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

inline std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    check(in.is_open(), "cannot open " + p.string());
    return {std::istreambuf_iterator<char>{in}, {}};
}

inline void write_bytes_file(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary);
    check(f.is_open(), "cannot write " + p.string());
    f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
}

inline void make_exec_file(const fs::path& p) {
#ifndef _WIN32
    std::error_code ec;
    fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#else
    (void)p;
#endif
}

inline std::pair<int, std::string> quote_run_cmd(const std::string& exe, const std::vector<std::string>& args,
                                                 bool merge_stderr = true) {
    std::string cmd;
#ifdef _WIN32
    cmd = "\"\"" + exe + "\"";
    for (const auto& a : args) cmd += " \"" + a + "\"";
    cmd += "\"";
#else
    cmd = "\"" + exe + "\"";
    for (const auto& a : args) cmd += " \"" + a + "\"";
#endif
    if (merge_stderr) cmd += " 2>&1";
    return run_cmd_capture(cmd);
}

inline jot::UnitIR load_with_imports(const fs::path& p) {
    const std::string src = read_text(p);
    auto parsed = jot::parse_jots(src);
    if (!parsed) throw std::runtime_error("parse_jots(" + p.string() + "): " + parsed.error().str());
    auto res = jot::resolve_imports(std::move(*parsed), p);
    if (!res) throw std::runtime_error("resolve_imports(" + p.string() + "): " + res.error().str());
    return std::move(*res);
}

inline jot::aot::EmitInput make_cert_emit(const jot::UnitIR& ir, const jot::IrContract& contract,
                                          const jot::VerificationCertificate& cert, std::span<const uint8_t> code) {
    jot::aot::EmitInput in;
    in.arch = jot::aot::Arch::X86_64;
    in.unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("unit");
    in.ir = &ir;
    in.contract = contract;
    in.code = code;
    in.ir_root = cert.sha256_ir;
    in.sha256_code = cert.sha256_code;
    in.cert_digest = cert.cert_digest;
    in.cert_schema = std::string(jot::kCertSchema);
    in.hybrid_schema = std::string(jot::kHybridVerifierSchema.substr(0, jot::kHybridVerifierSchema.find(' ')));
    in.verified = cert.verified;
    in.uses_cap_gate = cert.uses_cap_gate;
    in.cap_slot_offset = cert.cap_slot_offset;
    in.max_stack_bytes = cert.call_graph_max_stack;
    return in;
}

inline jot::aot::EmitInput make_emit(const jot::UnitIR& ir, const jot::IrContract& contract,
                                     const jot::VerificationCertificate& cert, std::span<const uint8_t> code) {
    const auto hyb = jot::verify_hybrid(ir, code, cert);
    check(hyb.verified, "JOT-HYBRID/8 rejected unit");
    auto in = make_cert_emit(ir, contract, cert, code);
    in.verified = cert.verified && hyb.verified;
    return in;
}

// Process-wide cache for pure-.jots Stage 1 bootstrap (jotc1 -> jotc2 -> tools/* -> unified jot).
// Eliminates redundant 7x stage1/jotc.jots recompilations across Suites 81, 85, 87, 90, 91, 94, 95, 96, 98
// while keeping every individual `--suite <N>` invocation 100% self-contained.
struct PureToolsCache {
    fs::path dir;
    fs::path tools_dir;
    std::string native_fmt;
    std::string ext;
    fs::path jotc1;
    fs::path jotc2;
    fs::path jot_bin;
    std::vector<uint8_t> s1_pe_bytes;
    std::vector<uint8_t> s1_elf_bytes;
    std::unordered_map<std::string, fs::path> tools;

    PureToolsCache() {
        const fs::path root = repo_root();
#ifdef _WIN32
        native_fmt = "pe-exe";
        ext = ".exe";
        const long pid = static_cast<long>(_getpid());
#else
        native_fmt = "elf-exe";
        ext = "";
        const long pid = static_cast<long>(getpid());
#endif
        dir = fs::temp_directory_path() / ("jot_pure_cache_" + std::to_string(pid));
        tools_dir = dir / "tools";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(tools_dir, ec);

        jotc1 = dir / ("jotc1" + ext);
        jotc2 = tools_dir / ("jotc2" + ext);

        const jot::UnitIR s1_ir = load_with_imports(root / "stage1/jotc.jots");
        const auto s1_irv = jot::verify_ir(s1_ir);
        check(s1_irv.ok, "verify_ir(stage1/jotc.jots)");
        auto s1_cu = jot::compile_unit(s1_ir);
        check(s1_cu.has_value(), "compile_unit(stage1/jotc.jots)");
        const auto s1_cert = jot::certify_unit(s1_ir, s1_cu->code);
        check(s1_cert.verified, "JOT-CERT/6(stage1/jotc.jots)");
        const auto ei = make_emit(s1_ir, s1_irv.contract, s1_cert, s1_cu->code);
        auto pe = jot::aot::emit_binary(ei, jot::aot::Format::PeExe);
        auto elf = jot::aot::emit_binary(ei, jot::aot::Format::ElfExe);
        check(pe.has_value() && elf.has_value(), "emit stage1/jotc pe/elf failed");
        s1_pe_bytes = std::move(pe->bytes);
        s1_elf_bytes = std::move(elf->bytes);

#ifdef _WIN32
        write_bytes_file(jotc1, s1_pe_bytes);
#else
        write_bytes_file(jotc1, s1_elf_bytes);
#endif
        make_exec_file(jotc1);

        auto [r1, o1] = quote_run_cmd(jotc1.string(), {(root / "stage1/jotc.jots").string(), jotc2.string(), native_fmt});
        check(r1 == 0 && o1.contains("BUILT "), "PureToolsCache jotc1 -> jotc2 failed: " + o1);
        make_exec_file(jotc2);
    }

    ~PureToolsCache() {
        std::error_code ec;
        if (!dir.empty()) fs::remove_all(dir, ec);
    }

    PureToolsCache(const PureToolsCache&) = delete;
    PureToolsCache& operator=(const PureToolsCache&) = delete;

    static PureToolsCache& get() {
        static PureToolsCache inst;
        return inst;
    }

    const fs::path& ensure_tool(const std::string& name) {
        if (auto it = tools.find(name); it != tools.end()) return it->second;
        const fs::path dst = tools_dir / (name + ext);
        const fs::path src = repo_root() / ("tools/" + name + ".jots");
        auto [rb, ob] = quote_run_cmd(jotc2.string(), {src.string(), dst.string(), native_fmt});
        check(rb == 0 && ob.contains("BUILT "), "PureToolsCache jotc2 -> " + name + " failed: " + ob);
        make_exec_file(dst);
        return tools.emplace(name, dst).first->second;
    }

    const fs::path& ensure_jb_tool(const std::string& name) {
        if (auto it = tools.find(name); it != tools.end()) return it->second;
        const fs::path& jb = ensure_tool("jotbuild");
        const fs::path dst = tools_dir / (name + ext);
        const fs::path src = repo_root() / ("tools/" + name + ".jots");
        auto [rb, ob] = quote_run_cmd(jb.string(), {src.string(), "-o", dst.string(), "--format", native_fmt, "--diag"});
        check(rb == 0 && ob.contains("BUILT "), "PureToolsCache jotbuild -> " + name + " failed: " + ob);
        make_exec_file(dst);
        return tools.emplace(name, dst).first->second;
    }

    const fs::path& ensure_unified_jot() {
        if (!jot_bin.empty()) return jot_bin;
        const fs::path& jb = ensure_tool("jotbuild");
        (void)ensure_tool("jotverify");
        (void)ensure_tool("jotdesugar");
        (void)ensure_jb_tool("jotprobe");
        const fs::path dst = tools_dir / ("jot" + ext);
        auto [rj, oj] = quote_run_cmd(
            jb.string(), {(repo_root() / "tools/jot.jots").string(), "-o", dst.string(), "--format", native_fmt, "--diag"});
        check(rj == 0 && oj.contains("BUILT "), "PureToolsCache jotbuild -> jot failed: " + oj);
        make_exec_file(dst);
        jot_bin = dst;
        return jot_bin;
    }
};

}  // namespace jot_tests
