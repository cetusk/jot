// jot_main.cpp -- Stage 0 CLI (jot verify / fmt / view / build / run / probe / morph; `jot bench` lives in jot_bench.cpp)
//
//   jot verify <file.jots> [--json] [--cache-dir <dir>] [--no-cache]
//                            parse -> bijective .jots/.jotb round trip + Merkle hash -> encode ->
//                            Minimal TCB -> certificate + Silicon Provenance Map -> 3-tier hybrid
//                            verifier (tier1.algebra / tier2.smt / tier3.loop, Phase 1 Slice 1B),
//                            memoised in the size-capped LRU Merkle proof cache (.jot-cache).
//   jot probe [--json]       Live Silicon Physics Auto-Prober on a pinned P-core: CPUID topology /
//                            caches / ISA, verified FMA latency / throughput / load-bandwidth probes,
//                            derived GEMM blocking (mc, kc, nc).
//   jot fmt <file.jots> [--json]
//                            Phase S2: canonical text of one .jots file on stdout; @import directives are kept, not expanded.
//   jot view <file.jots> [--markdown|--json] [--arch x86_64|arm64|both] [--format text|md|json] [--no-hybrid] [--no-emu]
//                            Phase 2 Human-View Projector (one-way audit view, never consumed by the
//                            build): badges, decompiled C++23, register live ranges, port / roofline
//                            model, Silicon Provenance table, x86-64 vs ARM64 cross-ISA diff.
//   jot run <file.jots> [--sandbox <dir>] [--timeout-ms <N>] [--allow <csv>] [--file <relpath>] [--arg <val>...] [--json]
//                            Phase 2.4: parse -> verify -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8,
//                            proof cache) -> W^X RX load -> ffi_call_wave_supervised under the host CapPolicy (--allow caps,
//                            --sandbox fs root, captured stdio, --arg CLI args) and a SupervisoryWatchdog (--timeout-ms).
//                            Prints the result, captured stdout (hex / text), io_ops / io_bytes and the WatchdogReport;
//                            exits non-zero when --allow omits a granted capability, verification fails, a capability
//                            operation fails (sandbox / quota) or the watchdog trips.
//   jot build <file.jots> --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe|elf-kernel> [--arch x86_64|arm64] -o <out> [--emit-c-header <h>] [--emit-rs <rs>] [--json]
//                            Phase 2.5: parse -> verify_ir -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8) ->
//                            jot::aot::emit_binary (x86-64), or generic @wave -> AArch64 NEON -> ARM64 Minimal TCB -> ELF64 EM_AARCH64
//                            .o (arm64); optional C23 / C++23 header and Rust FFI bindings. Every artifact is built in memory and
//                            written all-or-nothing (sibling temporary + rename); capability units are refused (aot.requires_pure_unit).
//                            Phase S1: pe-exe / elf-exe emit a standalone console program (x86-64, zero CRT / libc) from a pure or
//                            capability unit whose parameters _start can provide; elf-exe is written with mode 0755.
//                            Phase 4.9B: elf-kernel emits a bootable bare-metal ELF64 (x86-64; PVH + Multiboot2, W^X paging, sealed
//                            Ring-0 HAL) from a unit granted nothing but serial / irq / mmio; run and the hosted formats refuse those.
//   Phase S2: verify / view / run / build splice @import files before anything else (load_jots_with_imports), so every hash and
//                            certificate covers them. Bench extension ("phase_s2"): cli_multi_greet + cli_multi_lib as one native
//                            executable with 0 / 1 / 2 arguments; on Linux the file of cap.fs_write_exec must have mode 0755 and run.
//   Phase 4.2 (docs/PHASE_4_2_SPEC.md): GPU PTX backend. `jot verify <unit> [--arch ptx]` (automatic for gpu.block units)
//                            certifies the emitted PTX with the independent JOT-PTX-CERT/1 TCB and runs the CTA/warp emulator;
//                            `jot build <unit> --format ptx [--arch ptx] [--sm sm_XX] -o <out.ptx>` writes the certified PTX
//                            behind a `// JOT-PTX-CERT/1` provenance header; `jot view <unit> --arch ptx` projects it;
//                            `jot bench --gpu` checks emulator / CPU JIT / live CUDA (nvcuda.dll, libcuda.so.1) parity and times it.
//   jot morph --bench [--json]
//   jot morph --demo [--port <P>] [--duration-sec <N>]
//                            Phase 4.9A (docs/PHASE_4_9A_SPEC.md): jot::MorphEngine (jot_morph.hpp) hot-swaps certified variants of
//                            kernels/morph/ under a pinned @axiom digest: headless benchmark with 5 live sabotage attempts, or a
//                            dashboard on 127.0.0.1 (default port 8765, 0: any free one) until POST /api/shutdown or N seconds.
#include "jot_cli.hpp"
#include "jot_morph.hpp"
#include "jot_rv64_emit.hpp"
#include "jot_specialize.hpp"

namespace {

using namespace jot;
using namespace jot_cli;

bool env_is_portable() {
#ifdef _WIN32
    char buf[64]{};
    const DWORD n = GetEnvironmentVariableA("JOT_PORTABLE", buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return false;
    const std::string_view v(buf, n);
    return !v.empty() && v != "0" && v != "false" && v != "FALSE";
#else
    const char* v = std::getenv("JOT_PORTABLE");
    if (!v || !*v) return false;
    const std::string_view sv(v);
    return sv != "0" && sv != "false" && sv != "FALSE";
#endif
}

// =====================================================================================
// Phase 4.2: PTX verification (`jot verify <unit> [--arch ptx]`)
// =====================================================================================
// Front end shared by verify / bench: parse (+ @import) -> canonical -> .jots/.jotb bijection -> Merkle root.
struct PtxFrontEnd {
    UnitIR ir;
    bool source_canonical = false;
    size_t jotb_bytes = 0;
    Digest merkle{};
    std::vector<std::string> steps;
};

std::expected<PtxFrontEnd, std::string> ptx_front_end(const std::filesystem::path& path) {
    PtxFrontEnd F;
    if (!sha256_self_test()) return std::unexpected(std::string("SHA-256 known-answer self-test FAILED"));
    F.steps.push_back("[sha256]      FIPS 180-4 known-answer self-test: OK");
    auto src = read_file(path);
    if (!src) return std::unexpected(src.error());
    auto ir = parse_jots(*src);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return std::unexpected(std::format("parse error: {}", ir.error().str()));
    }
    std::string lf = *src;
    std::erase(lf, '\r');
    F.source_canonical = lf == format_jots(*ir);
    auto merged = resolve_imports(std::move(*ir), path);
    if (!merged) {
        note_parse_error(merged.error(), path);
        return std::unexpected(std::format("import error: {}", merged.error().str()));
    }
    F.ir = std::move(*merged);
    F.steps.push_back(std::format("[parse]       OK  unit={}  directives={}  statements={}", F.ir.find("unit") ? F.ir.find("unit")->header : "?",
                                  F.ir.directives.size(), F.ir.statement_count()));
    const std::string canonical = format_jots(F.ir);
    auto reparsed = parse_jots(canonical);
    if (!reparsed || *reparsed != F.ir) return std::unexpected(std::string("canonical text does not re-parse to the same IR"));
    const std::vector<uint8_t> jotb = serialize_jotb(F.ir);
    auto back = deserialize_jotb(jotb);
    if (!back) return std::unexpected(std::format(".jotb decode failed: {}", back.error()));
    if (*back != F.ir || serialize_jotb(*back) != jotb || format_jots(*back) != canonical) return std::unexpected(std::string(".jotb round trip is not identical"));
    F.merkle = merkle_root(F.ir);
    if (merkle_root(*back) != F.merkle) return std::unexpected(std::string("Merkle root differs after round trip"));
    F.jotb_bytes = jotb.size();
    F.steps.push_back(std::format("[canonical]   source is byte-canonical .jots: {}", F.source_canonical ? "yes" : "NO (normalized)"));
    F.steps.push_back(std::format("[bijection]   .jots -> UnitIR -> .jotb ({} B) -> UnitIR -> .jots : IDENTICAL", F.jotb_bytes));
    F.steps.push_back(std::format("[merkle]      root = {}", to_hex(F.merkle)));
    return F;
}

std::string ptx_cert_line(const PtxCertificate& c) {
    return std::format("{} {}  insts={} shared_B={} regs={} bank_way={} barrier_uniform={} cert_digest={}", kPtxCertSchema, c.verified ? "VERIFIED" : "REJECTED",
                       c.inst_count, c.shared_bytes, c.reg_count, c.worst_bank_conflict_way, c.barrier_uniform ? "PASS" : "FAIL", to_hex(c.cert_digest));
}

// Phase 4.7 review: the findings of a pipeline that stopped before its certificate (run_pipeline's error): the verify_ir
// diagnostics of the unit (an ir.elem_bounds finding also stops the lowering), then the lowering error itself as `compile`.
std::vector<Diagnostic> pipeline_failure_diagnostics(const UnitIR& ir, const std::string& error) {
    std::vector<Diagnostic> out = verify_ir(ir).diagnostics;
    if (constexpr std::string_view kEncoder = "encoder: "; error.starts_with(kEncoder)) {
        out.push_back(Diagnostic{"compile", "encoder", error.substr(kEncoder.size())});
    }
    return out;
}

int cmd_verify_ptx(const std::filesystem::path& path, bool json, bool explicit_arch) {
    auto reject = [&](const std::string& why, const std::vector<Diagnostic>& diags = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.verify.ptx/1"))
                                      .add("file", jstr(path.string()))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .add("diagnostics", diagnostics_json(diags))  // Phase 4.7 review: + {file, line, fn, pc}
                                      .str());
        } else {
            for (const Diagnostic& d0 : diags) {
                const Diagnostic d = attributed(d0);
                jot_io::println("  [diag]        {} {}: {}", d.code, d.where, d.message);
                if (const std::string at = diag_location_text(d); !at.empty()) jot_io::println("                at {}", at);
            }
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  ({})", path.string());
        }
        return 2;
    };
    if (!json) jot_io::println("jot verify {}  --arch ptx{}", path.string(), explicit_arch ? "" : "  (GPU-native unit: gpu.block in @topology)");
    auto F = ptx_front_end(path);
    if (!F) return reject(F.error());
    const DiagAttribution attr(F->ir, path);  // Phase 4.7C
    if (!json) {
        for (const auto& st : F->steps) jot_io::println("  {}", st);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Diagnostic> refused;  // the findings of a certificate JOT-PTX-CERT/1 refused
    auto b = compile_ptx_unit(F->ir, {}, &refused);
    const double compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!b) return reject(b.error(), refused);
    const PtxCertificate& c = b->cert;
    // the independent TCB, re-run on the exact bytes under the contract re-derived from the IR
    const PtxCertificate again = verify_ptx_kernel(F->ir, b->ptx);
    const bool reverified = again.verified && again.cert_digest == c.cert_digest && ptx_certificate_binds(c, b->ptx) && ptx_certificate_intact(c);
    if (!reverified) return reject("independent re-verification of the emitted PTX did not reproduce the certificate");
    // deterministic emulator smoke: empty, 1-element and 37-element launches; the 37 run twice (bit-identical outputs)
    std::vector<PtxSmokeRun> smoke;
    for (uint64_t v : {uint64_t(0), uint64_t(1), uint64_t(37), uint64_t(37)}) smoke.push_back(ptx_emulator_smoke(*b, F->ir, v));
    bool emu_ok = true;
    for (const PtxSmokeRun& r : smoke) emu_ok &= r.ok();
    const bool deterministic = smoke[2].checksum == smoke[3].checksum && smoke[2].emu.steps == smoke[3].emu.steps;
    emu_ok &= deterministic;
    const bool ok = c.verified && emu_ok;
    if (json) {
        JArr runs;
        for (size_t i = 0; i + 1 < smoke.size(); ++i) {
            const PtxSmokeRun& r = smoke[i];
            runs.add(JObj()
                         .add("u64_params", jnum(r.scalar))
                         .add("grid", std::format("[{},{},{}]", r.launch.grid_dim[0], r.launch.grid_dim[1], r.launch.grid_dim[2]))
                         .add("code", jstr(r.error.empty() ? r.emu.code : std::string("error")))
                         .add("message", jstr(r.error.empty() ? r.emu.message : r.error))
                         .add("steps", jnum(r.emu.steps))
                         .add("barriers", jnum(r.emu.barriers))
                         .add("shuffles", jnum(r.emu.shuffles))
                         .add("checksum", jstr(std::format("{:016x}", r.checksum)))
                         .str());
        }
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.verify.ptx/1"))
                                  .add("file", jstr(path.string()))
                                  .add("unit", jstr(b->unit))
                                  .add("lowering", jstr(b->gpu_native ? "gpu-native" : "cross-isa-1d"))
                                  .add("target", jstr(c.target_sm))
                                  .add("ptx_version", jstr(c.ptx_version))
                                  .add("block", std::format("[{},{},{}]", c.block_dim[0], c.block_dim[1], c.block_dim[2]))
                                  .add("ir_root", jstr(to_hex(F->merkle)))
                                  .add("source_canonical", jbool(F->source_canonical))
                                  .add("jotb_bytes", jnum(uint64_t(F->jotb_bytes)))
                                  .add("cert_schema", jstr(kPtxCertSchema))
                                  .add("cert_verified", jbool(c.verified))
                                  .add("insts", jnum(c.inst_count))
                                  .add("shared_B", jnum(c.shared_bytes))
                                  .add("regs", jnum(uint64_t(c.reg_count)))
                                  .add("bank_way", jnum(uint64_t(c.worst_bank_conflict_way)))
                                  .add("barrier_uniform", jstr(c.barrier_uniform ? "PASS" : "FAIL"))
                                  .add("barriers", jnum(uint64_t(c.barrier_count)))
                                  .add("shfl", jnum(uint64_t(c.shfl_count)))
                                  .add("wcet_upper_cycles", c.wcet_bounded ? jnum(c.wcet_upper_cycles) : std::string("null"))
                                  .add("wcet_budget_cycles", jnum(c.wcet_budget_cycles))
                                  .add("sha256_ptx", jstr(to_hex(c.sha256_ptx)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("compile_us", jnum(compile_us))
                                  .add("emulator", runs.str())
                                  .add("emulator_deterministic", jbool(deterministic))
                                  .add("diagnostics", diagnostics_json(c.diagnostics))  // Phase 4.7C: + {file, line, fn, pc}
                                  .add("verdict", jstr(ok ? "VERIFIED" : "REJECTED"))
                                  .str());
        return ok ? 0 : 2;
    }
    jot_io::println("  [compile]     {} -> PTX {} {} ({} lines, {:.0f} us): {}", b->gpu_native ? "gpu-native @wave" : "cross-ISA 1D", c.ptx_version, c.target_sm,
                    std::count(b->ptx.begin(), b->ptx.end(), '\n'), compile_us, b->lowering);
    jot_io::println("  [launch]      block {}x{}x{}  grid ({}, {}, {})", c.block_dim[0], c.block_dim[1], c.block_dim[2], b->grid[0].text,
                    b->grid[1].text.empty() ? "1" : b->grid[1].text, b->grid[2].text.empty() ? "1" : b->grid[2].text);
    jot_io::println("  [tcb]         barriers={} (uniform: {}) shfl={} branches={} (thread-varying {}) shared accesses={} wcet={}{}", c.barrier_count,
                    c.barrier_uniform ? "PASS" : "FAIL", c.shfl_count, c.branch_count, c.varying_branch_count, c.shared_access_count,
                    c.wcet_bounded ? std::format("{} cycles/thread", c.wcet_upper_cycles) : std::string("unbounded"),
                    c.wcet_budget_cycles ? std::format(" <= budget {}", c.wcet_budget_cycles) : std::string());
    for (const PtxSharedInfo& x : c.shared) {
        jot_io::println("  [shared]      {:<10} {}[{}]  bytes [{}, {})", x.name, x.type, x.count, x.offset, x.offset + x.bytes);
    }
    jot_io::println("  [re-verify]   independent verify_ptx_kernel(IR contract, PTX bytes): identical cert_digest, sha256_ptx bound");
    for (size_t i = 0; i + 1 < smoke.size(); ++i) {
        const PtxSmokeRun& r = smoke[i];
        jot_io::println("  [emulator]    u64 params={:<3} grid {}x{}x{}  {}  steps={} barriers={} shuffles={} out={:016x}", r.scalar, r.launch.grid_dim[0],
                        r.launch.grid_dim[1], r.launch.grid_dim[2], r.error.empty() ? r.emu.code : "error: " + r.error, r.emu.steps, r.emu.barriers, r.emu.shuffles,
                        r.checksum);
        if (r.error.empty() && !r.emu.ok) jot_io::println("                {}", r.emu.message);
    }
    jot_io::println("  [emulator]    deterministic re-run: {}", deterministic ? "bit-identical" : "DIFFERS");
    if (!c.diagnostics.empty()) print_diagnostics(c.diagnostics);  // Phase 4.7C
    jot_io::println("");
    jot_io::println("{}", ptx_cert_line(c));
    jot_io::println("");
    jot_io::println("RESULT: {}  ({})", ok ? "VERIFIED" : "REJECTED", b->unit);
    return ok ? 0 : 2;
}


// Phase 4.2.5: jot verify <unit> --arch arm64 -- verify_ir, the ARM64 compiler (untrusted), then the ARM64 Minimal TCB
// (JOT-ARM64-CERT/1 leaf, /2 frame / call graph / real-time contract) re-run twice on the exact bytes. A unit with an
// @rt contract carries its zero_alloc capability gate and the static WCET bound of the machine code in the certificate.
int cmd_verify_arm64(const std::filesystem::path& path, bool json) {
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };
    auto reject = [&](const std::string& why, const std::vector<Diagnostic>& diags = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.verify.arm64/1"))
                                      .add("file", jstr(path.string()))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .add("diagnostics", diagnostics_json(diags))  // Phase 4.7C: + {file, line, fn, pc}
                                      .str());
        } else {
            for (const Diagnostic& d0 : diags) {
                const Diagnostic d = attributed(d0);
                jot_io::println("  [diag]        {} {}: {}", d.code, d.where, d.message);
                if (const std::string at = diag_location_text(d); !at.empty()) jot_io::println("                at {}", at);
            }
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  ({})", path.string());
        }
        return 2;
    };
    if (!json) jot_io::println("jot verify {}  --arch arm64", path.string());
    auto ir = load_jots_with_imports(path);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return reject(std::format("parse error: {}", ir.error().str()));
    }
    if (is_gpu_native_unit(*ir)) return reject("a gpu.block(...) unit has no CPU lowering: verify it with --arch ptx");
    const DiagAttribution attr(*ir, path);  // Phase 4.7C
    const IrCheckResult irc = verify_ir(*ir);
    if (!irc.ok) note_ir_diagnostics(*ir, irc.diagnostics, path);
    if (!irc.ok) return reject("verify_ir rejected the IR: " + first_diag(irc.diagnostics), irc.diagnostics);
    if (!json) jot_io::println("  [verify_ir]   VERIFIED  unit '{}'", irc.contract.unit);
    const auto t0 = std::chrono::steady_clock::now();
    auto u = compile_arm64_unit(*ir);
    const double compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!u) return reject(u.error());
    const Digest root = merkle_root(*ir);
    const Arm64Certificate c = verify_arm64_unit(*u, root);
    // the independent TCB, re-run under the policy re-derived from the IR alone
    Arm64VerifyPolicy pol = u->policy;
    pol.rt = arm64_rt_policy(*ir, u->params);
    const Arm64Certificate again = verify_arm64_machine_code(u->code, root, pol);
    const bool ok = c.verified && c.diagnostics.empty() && again.verified && again.cert_digest == c.cert_digest;
    if (!ok) return reject(std::format("ARM64 Minimal TCB rejected the machine code: {}", first_diag(c.diagnostics)), c.diagnostics);
    const bool has_wcet = c.rt.wcet_budget != 0;
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.verify.arm64/1"))
                                  .add("file", jstr(path.string()))
                                  .add("unit", jstr(irc.contract.unit))
                                  .add("lowering", jstr(u->lowering))
                                  .add("cert_schema", jstr(arm64_cert_schema(c)))
                                  .add("cert_verified", jbool(c.verified))
                                  .add("code_bytes", jnum(uint64_t(u->code.size())))
                                  .add("insts", jnum(uint64_t(c.inst_count)))
                                  .add("functions", jnum(uint64_t(c.fn_count)))
                                  .add("frame_bytes", jnum(uint64_t(c.frame_bytes)))
                                  .add("zero_alloc", jbool(c.rt.zero_alloc))
                                  .add("granted_caps", jstr(cap_mask_text(c.rt.granted_caps)))
                                  .add("wcet_upper_cycles", has_wcet ? jnum(c.wcet_upper_cycles) : std::string("null"))
                                  .add("wcet_budget_cycles", jnum(c.rt.wcet_budget))
                                  .add("ir_root", jstr(to_hex(root)))
                                  .add("sha256_code", jstr(to_hex(c.sha256_code)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("compile_us", jnum(compile_us))
                                  .add("verdict", jstr("VERIFIED"))
                                  .str());
        return 0;
    }
    jot_io::println("  [compile]     arm64 {} ({} B, {:.0f} us)", u->lowering, u->code.size(), compile_us);
    jot_io::println("  [tcb]         {} VERIFIED  insts={} functions={} frame={} B", arm64_cert_schema(c), c.inst_count, c.fn_count, c.frame_bytes);
    if (c.rt.zero_alloc) jot_io::println("  [tcb.rt]      zero_alloc: PASS  (capabilities {}; no allocator, no syscall)", cap_mask_text(c.rt.granted_caps));
    if (has_wcet) jot_io::println("  [tcb.wcet]    wcet_upper={} / {} cycles (PASS)", c.wcet_upper_cycles, c.rt.wcet_budget);
    jot_io::println("  [re-verify]   independent verify_arm64_machine_code(IR policy, code bytes): identical cert_digest");
    jot_io::println("  [sha256]      code = {}", to_hex(c.sha256_code));
    jot_io::println("  [cert]        {}", to_hex(c.cert_digest));
    jot_io::println("");
    jot_io::println("RESULT: VERIFIED  ({})", irc.contract.unit);
    return 0;
}

// v0.2.1: jot verify <unit> --arch rv64 -- verify_ir, untrusted RV64GC+RVV compiler, independent JOT-RV64-CERT/1 TCB
int cmd_verify_rv64(const std::filesystem::path& path, bool json) {
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };
    auto reject = [&](const std::string& why, const std::vector<Diagnostic>& diags = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.verify.rv64/1"))
                                      .add("file", jstr(path.string()))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .add("diagnostics", diagnostics_json(diags))
                                      .str());
        } else {
            for (const Diagnostic& d0 : diags) jot_io::println("  [diag]        {} {}: {}", d0.code, d0.where, d0.message);
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  ({})", path.string());
        }
        return 2;
    };
    if (!json) jot_io::println("jot verify {}  --arch rv64", path.string());
    auto ir = load_jots_with_imports(path);
    if (!ir) return reject(std::format("parse error: {}", ir.error().str()));
    if (is_gpu_native_unit(*ir)) return reject("a gpu.block(...) unit has no CPU lowering: verify it with --arch ptx");
    const IrCheckResult irc = verify_ir(*ir);
    if (!irc.ok) return reject("verify_ir rejected the IR: " + first_diag(irc.diagnostics), irc.diagnostics);
    if (!json) jot_io::println("  [verify_ir]   VERIFIED  unit '{}'", irc.contract.unit);
    const auto t0 = std::chrono::steady_clock::now();
    auto u = rv64::compile_rv64_unit(*ir);
    const double compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!u) return reject(u.error());
    const Digest root = merkle_root(*ir);
    const rv64::Rv64Certificate again = rv64::verify_rv64_machine_code(u->code, root, u->policy);
    const rv64::Rv64Certificate& c = u->cert;
    if (!c.verified || !again.verified || again.cert_digest != c.cert_digest) {
        return reject("RV64 Minimal TCB rejected the machine code: " + first_diag(c.diagnostics), c.diagnostics);
    }
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.verify.rv64/1"))
                                  .add("file", jstr(path.string()))
                                  .add("unit", jstr(u->unit))
                                  .add("lowering", jstr(u->lowering))
                                  .add("cert_schema", jstr(c.schema))
                                  .add("cert_verified", jbool(c.verified))
                                  .add("code_bytes", jnum(uint64_t(u->code.size())))
                                  .add("insts", jnum(c.inst_count))
                                  .add("rvv_insts", jnum(c.rvv_inst_count))
                                  .add("frame_bytes", jnum(uint64_t(c.frame_bytes)))
                                  .add("zero_alloc", jbool(c.rt.zero_alloc))
                                  .add("wcet_upper_cycles", jnum(c.wcet_upper_cycles))
                                  .add("wcet_budget_cycles", jnum(c.rt.wcet_budget))
                                  .add("ir_root", jstr(to_hex(root)))
                                  .add("sha256_code", jstr(to_hex(c.sha256_code)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("compile_us", jnum(compile_us))
                                  .add("verdict", jstr("VERIFIED"))
                                  .str());
        return 0;
    }
    jot_io::println("  [compile]     rv64 {} ({} B, {:.0f} us)", u->lowering, u->code.size(), compile_us);
    jot_io::println("  [tcb]         {} VERIFIED  insts={} rvv_insts={} frame={} B", c.schema, c.inst_count, c.rvv_inst_count, c.frame_bytes);
    if (c.rt.zero_alloc) jot_io::println("  [tcb.rt]      zero_alloc: PASS  (no allocator, no syscall)");
    if (c.rt.wcet_budget != 0) jot_io::println("  [tcb.wcet]    wcet_upper={} / {} cycles (PASS)", c.wcet_upper_cycles, c.rt.wcet_budget);
    jot_io::println("  [re-verify]   independent verify_rv64_machine_code(IR policy, code bytes): identical cert_digest");
    jot_io::println("  [sha256]      code = {}", to_hex(c.sha256_code));
    jot_io::println("  [cert]        {}", to_hex(c.cert_digest));
    jot_io::println("");
    jot_io::println("RESULT: VERIFIED  ({})", u->unit);
    return 0;
}

int cmd_verify(const std::filesystem::path& path, bool json, CacheOptions copt, std::string_view arch = {},
               uint64_t step_limit = 0, const std::filesystem::path& map_path = {}) {
    if (arch == "ptx") return cmd_verify_ptx(path, json, true);
    if (arch == "arm64") return cmd_verify_arm64(path, json);
    if (arch == "rv64") return cmd_verify_rv64(path, json);
    if (arch.empty()) {
        // Phase 4.2: a GPU-native unit (gpu.block in @topology) has no CPU lowering: verify its PTX
        if (auto ir = load_jots_with_imports(path); ir && is_gpu_native_unit(*ir)) return cmd_verify_ptx(path, json, false);
    }
    std::optional<aot::JotMap> ext_map;
    if (!map_path.empty()) {
        std::ifstream mf(map_path, std::ios::binary);
        if (!mf) {
            if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.verify/1")).add("verdict", jstr("REJECTED")).add("error", jstr("cannot read --map file")).str());
            else jot_io::println("  REJECTED: cannot read --map '{}'", map_path.string());
            return 2;
        }
        std::vector<uint8_t> mb((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        auto dec = aot::decode_jotmap(mb);
        if (!dec) {
            if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.verify/1")).add("verdict", jstr("REJECTED")).add("error", jstr(dec.error())).str());
            else jot_io::println("  REJECTED: invalid --map '{}': {}", map_path.string(), dec.error());
            return 2;
        }
        ext_map = std::move(*dec);
    }
    struct StepLimitScope {
        uint64_t prev;
        explicit StepLimitScope(uint64_t v) : prev(hv::p22::g_hybrid_step_limit) { hv::p22::g_hybrid_step_limit = v; }
        ~StepLimitScope() { hv::p22::g_hybrid_step_limit = prev; }
    } step_scope(step_limit);
    if (step_limit != 0) copt.enabled = false;
    if (json) {
        auto P = run_pipeline(path);
        if (!P) {
            JObj o;
            o.add("schema", jstr("jot.verify/1")).add("file", jstr(path.string())).add("verdict", jstr("REJECTED")).add("error", jstr(P.error()));
            // Phase 4.7 review: a unit that stops before a certificate still gets structured {file, line, fn, pc} diagnostics
            if (auto ir = load_jots_with_imports(path)) {
                const DiagAttribution attr(*ir, path, nullptr, nullptr, ext_map ? &*ext_map : nullptr);
                o.add("diagnostics", diagnostics_json(pipeline_failure_diagnostics(*ir, P.error())));
            }
            jot_io::println("{}", o.str());
            return 2;
        }
        const HybridRun H = run_hybrid(*P, copt);
        const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans, ext_map ? &*ext_map : nullptr);  // Phase 4.7C / v0.4.8
        jot_io::println("{}", pipeline_json(*P, &H));
        return P->ok() && H.rep.verified ? 0 : 2;
    }
    jot_io::println("jot verify {}", path.string());
    auto P = run_pipeline(path);
    if (!P) {
        jot_io::println("  REJECTED: {}", P.error());
        return 2;
    }
    const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans, ext_map ? &*ext_map : nullptr);  // Phase 4.7C / v0.4.8
    for (const auto& s : P->steps) jot_io::println("  {}", s);
    if ((P->irc.contract.granted_caps & kCapFfi) != 0) {
        jot_io::println("  [trust]       UNTRUSTED FFI BOUNDARY (@cap.grant(ffi): external native library code is outside the verified TCB)");
    }
    if (!P->kernel.regime_plan.empty()) jot_io::println("  [regime]      {}", P->kernel.regime_plan);
    for (const auto& l : P->kernel.loops) {
        jot_io::println("  [loop]        {:<22} @0x{:04x} ({} B, 64B-aligned: {})", l.name, l.offset, l.bytes,
                     l.offset % 64 == 0 ? "yes" : "no");
    }
    if (!P->irc.ok) print_diagnostics(P->irc.diagnostics);
    print_certificate(*P);
    print_provenance(*P);
    jot_io::println("");
    jot_io::println("Hybrid Verification  ({})", kHybridVerifierSchema);
    const HybridRun H = run_hybrid(*P, copt);
    print_tier("[tier1.algebra]", H.rep.tier1, H.hit);
    print_tier("[tier2.smt]", H.rep.tier2, H.hit);
    print_tier("[tier3.loop]", H.rep.tier3, H.hit);
    jot_io::println("  {:<14} {}  tiers 1/2/3 in {:.1f} us", "[hybrid]", H.rep.verdict(), H.rep.elapsed_us);
    if (!H.cache_enabled) {
        jot_io::println("  {:<14} DISABLED{}", "[cache]", P->ok() ? "  (--no-cache)" : "  (TCB rejected the unit)");
    } else {
        jot_io::println("  {:<14} {}  key={}  entry={} B  {}  ({} entries, {} B in {})", "[cache]", H.hit ? "HIT" : "MISS",
                     to_hex(H.key).substr(0, 16), H.entry_bytes,
                     H.hit ? "zero-trust re-check OK (blob HMAC-SHA256, sha256(code), TCB re-run, certify_unit IR re-bind, cert digest)"
                           : std::format("{}{}{}", H.corrupt_evicted ? "corrupt entry evicted, re-verified, " : "",
                                         H.stored ? "stored" : (H.rep.verified ? "not stored (quota)" : "not stored (REJECTED)"),
                                         H.evictions ? std::format(", {} LRU eviction(s)", H.evictions) : ""),
                     H.cache_entries, H.cache_bytes, H.cache_dir);
    }
    const bool ok = P->ok() && H.rep.verified;
    jot_io::println("");
    jot_io::println("RESULT: {}  ({})", ok ? "VERIFIED" : "REJECTED", P->kernel.unit_name);
    return ok ? 0 : 2;
}

// =====================================================================================
// Phase 4.5 §1.2: jot verify <file.jots> --only <name> -- focused single-function verification
// =====================================================================================
// The same front end and verify_ir over the whole unit, the same compiler and Minimal TCB (JOT-CERT/6) over the target and its
// callees (Phase 4.6R: neither its callers nor the entry; the entry's own totals need `jot verify <file>`), then the facts of ONE span:
// its instructions, frame, local.buf area, proof.stack_bound / call-graph bound, measured worst-case stack, static WCET and
// the diagnostics that belong to it. The 3-tier hybrid verifier (JOT-HYBRID/8) is not run (`jot verify <file>` runs it).
namespace only {
struct Target {
    size_t span = 0;          // FunctionSpan index (0: the entry unit)
    std::string name;         // the matched function name
    std::string match;        // "exact" | "prefix"
};

// The @fn names of a unit in directive order (== FunctionSpan order 1..n).
inline std::vector<std::string> fn_names(const UnitIR& ir) {
    std::vector<std::string> v;
    for (const Directive& d : ir.directives) {
        if (d.name == "fn") v.push_back(tcb_detail::fn_directive_name(d));
    }
    return v;
}

// exact match (the entry: "entry" or the unit name; then an @fn name), else the unique prefix match
inline std::expected<Target, std::string> resolve(const std::string& unit, const std::vector<std::string>& fns, const std::string& want) {
    if (want.empty()) return std::unexpected(std::string("--only needs a function name"));
    if (want == "entry" || want == unit) return Target{0, unit, "exact"};
    for (size_t i = 0; i < fns.size(); ++i) {
        if (fns[i] == want) return Target{i + 1, fns[i], "exact"};
    }
    std::vector<Target> hits;
    if (unit.starts_with(want)) hits.push_back(Target{0, unit, "prefix"});
    for (size_t i = 0; i < fns.size(); ++i) {
        if (fns[i].starts_with(want)) hits.push_back(Target{i + 1, fns[i], "prefix"});
    }
    if (hits.size() == 1) return hits.front();
    if (hits.empty()) {
        std::string known = "entry, " + unit;
        for (const std::string& f : fns) known += ", " + f;
        return std::unexpected(std::format("no function '{}' in unit '{}' (functions: {})", want, unit, known));
    }
    std::string c;
    for (const Target& t : hits) c += (c.empty() ? "" : ", ") + t.name;
    return std::unexpected(std::format("'{}' is ambiguous in unit '{}': {} candidates ({})", want, unit, hits.size(), c));
}

// Static WCET of one span (the Minimal TCB's own WcetAnalyzer over its own decode; a call costs 2 + wcet(callee), the gate
// 120, an operation of the freestanding HAL 200). The entry uses the certificate's argument facts; a helper knows nothing about its arguments (as in certify_unit).
inline std::optional<uint64_t> span_wcet(std::span<const uint8_t> code, const VerificationCertificate& cert, size_t si) {
    const std::vector<FunctionSpan>& S = cert.fn_spans;
    if (S.empty()) return cert.wcet_upper_cycles ? std::optional<uint64_t>(cert.wcet_upper_cycles) : std::nullopt;
    if (si == 0 && cert.wcet_upper_cycles != 0) return cert.wcet_upper_cycles;
    std::vector<std::optional<uint64_t>> memo(S.size());
    std::vector<uint8_t> busy(S.size(), 0);
    bool ok = true;
    const auto visit = [&](auto&& self, size_t i) -> uint64_t {
        if (memo[i]) return *memo[i];
        if (S[i].name == kCapGateSpanName) return memo[i].emplace(tcb_detail::kWcetGateCall);
        if (busy[i]) {
            ok = false;
            return 0;
        }
        busy[i] = 1;
        tcb_detail::Decoder dec(code.subspan(S[i].offset, S[i].size), S[i].has_spill_frame, S[i].offset, true);
        dec.run();
        if (dec.fatal || !dec.diags.empty()) ok = false;
        std::map<size_t, uint64_t> cost;
        for (size_t k = 0; ok && k < dec.insts.size(); ++k) {
            if (!dec.info[k].is_call) continue;
            size_t j = S.size();
            for (size_t q = 1; q < S.size(); ++q) {
                if (int64_t(S[q].offset) == dec.insts[k].target) j = q;
            }
            if (j == S.size()) {
                ok = false;
                break;
            }
            if (S[j].name == kCapGateSpanName) {  // the certificate checked `mov ecx, <op>` (B9 imm32) in front of every gate call
                const size_t m = k > 0 ? size_t(dec.insts[k - 1].offset) : code.size();
                cost[k] = m + 5 <= code.size() ? tcb_detail::gate_call_cost(code[m + 1]) : tcb_detail::kWcetHalCall;
            } else {
                cost[k] = tcb_detail::sat_add(2, self(self, j));
            }
        }
        uint64_t c = 0;
        if (ok) {
            auto w = tcb_detail::WcetAnalyzer(dec.insts, dec.info, cost, i == 0 && cert.rt.any() ? &cert.rt : nullptr, S[i].name).run();
            if (!w.diagnostics.empty()) ok = false;
            c = w.cycles;
        }
        busy[i] = 0;
        return memo[i].emplace(c);
    };
    const uint64_t c = visit(visit, si);
    if (!ok || c == 0) return std::nullopt;
    return c;
}

// IR obligations of the target body (the proof.* statements it carries)
struct Obligations {
    size_t terminates = 0, affine_bounds = 0, bounds = 0, loops = 0;
    std::optional<uint32_t> stack_bound;  // @fn proof.stack_bound(B)
};
inline Obligations obligations(const UnitIR& ir, size_t span) {
    Obligations o;
    const Directive* body = nullptr;
    size_t k = 0;
    for (const Directive& d : ir.directives) {
        if (span == 0 && d.name == "wave") body = &d;
        if (d.name == "fn" && ++k == span) body = &d;
    }
    if (!body) return o;
    const auto walk = [&](const auto& self, const std::vector<Stmt>& b) -> void {
        for (const Stmt& s : b) {
            o.terminates += s.head.starts_with("proof.terminates(");
            o.affine_bounds += s.head.starts_with("proof.affine_bounds(");
            o.bounds += s.head.starts_with("proof.bounds(");
            o.loops += s.head.starts_with("wave.for ") || s.head.starts_with("wave.while");
            if (s.head.starts_with("proof.stack_bound(")) {
                if (const auto v = tcb_detail::parse_uint(std::string_view(s.head).substr(18, s.head.size() - 19))) o.stack_bound = uint32_t(*v);
            }
            self(self, s.body);
        }
    };
    walk(walk, body->body);
    return o;
}

// Does diagnostic `d` belong to span `si` of `names` (pc inside the span, or a where / message naming the function)?
inline bool belongs(const Diagnostic& d, const std::vector<FunctionSpan>& S, size_t si, const std::vector<std::string>& names) {
    if (d.where.starts_with("pc=0x")) {
        uint64_t pc = 0;
        const std::string_view hx = std::string_view(d.where).substr(5);
        const auto r = std::from_chars(hx.data(), hx.data() + hx.size(), pc, 16);
        if (r.ec == std::errc{} && r.ptr != hx.data()) {
            if (S.empty()) return si == 0;
            for (size_t i = 0; i < S.size(); ++i) {
                if (pc >= S[i].offset && pc < uint64_t(S[i].offset) + S[i].size) return i == si;
            }
            return false;
        }
    }
    const auto names_fn = [&](const std::string& n) {
        const std::string tag = "@fn " + n;
        const auto hit = [&](const std::string& t) {
            for (size_t p = t.find(tag); p != std::string::npos; p = t.find(tag, p + 1)) {
                const size_t e = p + tag.size();
                if (e == t.size() || !(std::isalnum(static_cast<unsigned char>(t[e])) || t[e] == '_')) return true;
            }
            return false;
        };
        return hit(d.where) || hit(d.message) || d.message.find("function '" + n + "'") != std::string::npos ||
               d.message.find("worker '" + n + "'") != std::string::npos;
    };
    if (si > 0) return si < names.size() && names_fn(names[si]);
    if (d.where.starts_with("@wave")) return true;
    for (size_t i = 1; i < names.size(); ++i) {
        if (names_fn(names[i])) return false;  // a helper's finding
    }
    return true;  // @wave / @axiom / @silicon / unit-level findings belong to the entry
}
// What certify_unit checks from the entry down, for a target the entry does not call here: its depth and stack one call below an
// entry, its static WCET, and that a cap.parallel_for worker reaches no gate. Everything is decoded from the certified bytes.
// `whole` is the contract of the whole unit.
inline bool closure_ok(const Pipeline& P, const IrContract& whole, size_t target) {
    const std::vector<FunctionSpan>& S = P.cert.fn_spans;
    if (target == 0 || target >= S.size() || P.cert.fn_stack_bytes.size() != S.size()) return false;
    std::vector<std::optional<uint64_t>> depth(S.size()), local(S.size());
    std::vector<uint8_t> busy(S.size(), 0);
    bool ok = true, gate = false;
    const auto visit = [&](const auto& self, size_t i) -> void {
        if (depth[i]) return;
        if (busy[i]) {
            ok = false;
            return;
        }
        busy[i] = 1;
        uint64_t d = 0, l = 0;
        gate = gate || S[i].name == kCapGateSpanName;
        for (const DecodedInst& x : P.cert.listing) {
            if (S[i].name == kCapGateSpanName || x.offset < S[i].offset || x.offset >= uint64_t(S[i].offset) + S[i].size || !x.mnemonic.starts_with("call")) continue;
            size_t j = 0;
            for (size_t q = 1; q < S.size(); ++q) {
                if (int64_t(S[q].offset) == x.target) j = q;
            }
            if (j == 0) {
                ok = false;
                break;
            }
            self(self, j);
            if (!ok) break;
            d = std::max(d, *depth[j] + 1);
            l = std::max(l, *local[j]);
        }
        depth[i] = d;
        local[i] = l + S[i].local_bytes;
        busy[i] = 0;
    };
    visit(visit, target);
    if (!ok || !whole.has_call_graph || *depth[target] + 1 > whole.call_max_depth) return false;
    uint64_t limit = std::min<uint64_t>(whole.call_max_stack_bytes, kCallGraphMaxStack);
    if (*local[target] != 0) limit = std::min<uint64_t>(limit + *local[target], kCallGraphMaxStackLocal);
    if (uint64_t(P.cert.fn_stack_bytes[target]) + 8 > limit) return false;
    if (gate && std::ranges::any_of(whole.parallel_workers, [&](const auto& w) { return w.fn_index - 1 < whole.fns.size() && whole.fns[w.fn_index - 1].name == S[target].name; })) {
        return false;
    }
    if (whole.wcet_budget != 0) {
        const auto w = span_wcet(P.kernel.code, P.cert, target);
        if (!w || *w > whole.wcet_budget) return false;
    }
    return true;
}
}  // namespace only

}  // namespace

// Declared in jot_cli.hpp (run_pipeline uses it), so defined in jot_cli.
namespace jot_cli {
// Phase 4.6R: the target @fn and its transitive callees alone, behind an entry that calls none of them (stub_entry). The result
// counts only when the whole reduced unit is certified and the target stays within the limits the entry is held to (closure_ok);
// otherwise std::nullopt, and the caller compiles the real entry too, so every rejection comes from the unit as written.
std::optional<Pipeline> focused_pipeline(const Pipeline& whole, const std::filesystem::path& path, const std::string& target) {
    ModuleScope scope(whole.ir);
    if (!scope.is_fn(target)) return std::nullopt;
    auto entry = stub_entry(whole.irc.contract);
    if (!entry) return std::nullopt;
    scope.reach(target);
    Pipeline P = whole;
    P.ir = scope.module();
    P.skipped_fns = scope.skipped();
    P.focused = true;
    for (Directive& D : P.ir.directives) {
        if (D.name == "wave") D.body = std::move(*entry);
    }
    P.irc = verify_ir(P.ir);
    if (!P.irc.ok) return std::nullopt;
    const std::string notes = g_source_diag;
    auto r = finish_pipeline(std::move(P), path, scope.drops_ctx());
    if (r && r->ok()) {
        const std::vector<std::string> fns = only::fn_names(r->ir);
        const auto at = std::ranges::find(fns, target);
        if (at != fns.end() && only::closure_ok(*r, whole.irc.contract, size_t(at - fns.begin()) + 1)) return std::move(*r);
    }
    g_source_diag = notes;
    return std::nullopt;
}
}  // namespace jot_cli

namespace {

int cmd_verify_only(const std::filesystem::path& path, const std::string& want, bool json) {
    const auto reject = [&](const std::string& why, const std::string& target = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                   .add("schema", jstr("jot.verify.only/1"))
                                   .add("file", jstr(path.string()))
                                   .add("target", jstr(want))
                                   .add("matched_span", target.empty() ? std::string("null") : jstr(target))
                                   .add("verdict", jstr("REJECTED"))
                                   .add("error", jstr(why))
                                   .str());
        } else {
            jot_io::println("jot verify {} --only {}", path.string(), want);
            jot_io::println("  REJECTED: {}", why);
        }
        return 2;
    };
    const auto t0 = std::chrono::steady_clock::now();
    // the target is a name of the whole module; the pipeline then drops what it does not reach
    only::Target T;
    if (auto ir = load_jots_with_imports(path)) {
        if (is_gpu_native_unit(*ir)) {
            return reject("--only verifies one x86-64 function span; a gpu.block(...) unit is verified with `jot verify <file> --arch ptx`");
        }
        if (const Directive* u = ir->find("unit")) {
            auto r = only::resolve(u->header, only::fn_names(*ir), want);
            if (!r) return reject(r.error());
            T = std::move(*r);
        }
    }
    auto P = run_pipeline(path, &T.name);
    if (!P) return reject(P.error());
    const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans);  // Phase 4.7C
    const std::vector<std::string> fns = only::fn_names(P->ir);
    const std::string unit = P->kernel.unit_name;
    if (T.span != 0) {  // its span in the compiled module
        const auto at = std::ranges::find(fns, T.name);
        if (at == fns.end()) return reject(std::format("no function '{}' in unit '{}'", T.name, unit));
        T.span = size_t(at - fns.begin()) + 1;
    }
    const VerificationCertificate& C = P->cert;
    std::vector<std::string> names{unit};
    names.insert(names.end(), fns.begin(), fns.end());
    // the target span (a single-function unit: the whole buffer up to the capability gate)
    FunctionSpan sp;
    if (!C.fn_spans.empty()) {
        if (T.span >= C.fn_spans.size()) return reject(std::format("certificate has no span for '{}'", T.name), T.name);
        sp = C.fn_spans[T.span];
    } else {
        sp = FunctionSpan{unit, 0, uint32_t(C.uses_cap_gate ? C.cap_gate_offset : C.code_size)};
        sp.local_bytes = C.local_bytes;
    }
    uint64_t insts = 0;
    for (const DecodedInst& d : C.listing) insts += d.offset >= sp.offset && d.offset < uint64_t(sp.offset) + sp.size;
    const wave::FnStats* fs = T.span < P->fns.size() ? &P->fns[T.span] : nullptr;
    const uint32_t frame = T.span == 0 ? C.frame_bytes : fs ? fs->frame_bytes : 0u;
    const only::Obligations ob = only::obligations(P->ir, T.span);
    const IrContract& K = P->irc.contract;
    // stack bound: an @fn's proof.stack_bound(B); the entry's abi.call_graph(max_stack_bytes = S) (0: none declared)
    uint64_t stack_bound = 0;
    if (T.span == 0) stack_bound = K.has_call_graph ? K.call_max_stack_bytes : 0;
    else if (ob.stack_bound) stack_bound = *ob.stack_bound;
    else if (T.span - 1 < K.fns.size()) stack_bound = K.fns[T.span - 1].stack_bound;
    uint64_t worst = 0;
    if (T.span < C.fn_stack_bytes.size()) worst = C.fn_stack_bytes[T.span];
    else if (T.span == 0) worst = C.fn_spans.empty() ? uint64_t(C.frame_bytes) + 8u * uint64_t(std::popcount(C.saved_gprs)) : C.call_graph_max_stack;
    else if (fs) worst = fs->stack_bytes;
    const std::optional<uint64_t> wcet = only::span_wcet(P->kernel.code, C, T.span);
    std::vector<Diagnostic> diags;
    for (const Diagnostic& d : P->irc.diagnostics) {
        if (only::belongs(d, C.fn_spans, T.span, names)) diags.push_back(d);
    }
    for (const Diagnostic& d : C.diagnostics) {
        if (only::belongs(d, C.fn_spans, T.span, names)) diags.push_back(d);
    }
    // the TCB accepted the buffer, or it rejected it only for findings of other functions
    const bool tcb_ok = C.verified || diags.empty();
    const bool ok = tcb_ok && diags.empty() && P->provenance_ok;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string span_name = T.span == 0 ? unit : T.name;
    if (json) {
        JObj o;
        o.add("schema", jstr("jot.verify.only/1"))
            .add("file", jstr(path.string()))
            .add("unit", jstr(unit))
            .add("target", jstr(want))
            .add("matched_span", jstr(span_name))
            .add("match", jstr(T.match))
            .add("span_index", jnum(uint64_t(T.span)))
            .add("span_offset", jnum(uint64_t(sp.offset)))
            .add("span_bytes", jnum(uint64_t(sp.size)))
            .add("verdict", jstr(ok ? "VERIFIED" : "REJECTED"))
            .add("tcb_ir", jstr(P->irc.ok ? "VERIFIED" : "REJECTED"))
            .add("tcb_x64", jstr(C.verified ? "VERIFIED" : "REJECTED"))
            .add("cert_schema", jstr(kCertSchema))
            .add("inst_count", jnum(insts))
            .add("frame_bytes", jnum(uint64_t(frame)))
            .add("local_bytes", jnum(uint64_t(sp.local_bytes)))
            .add("stack_bound", jnum(stack_bound))
            .add("worst_stack_bytes", jnum(worst))
            .add("wcet_cycles", wcet ? jnum(*wcet) : std::string("null"))
            .add("obligations", JObj()
                                    .add("proof_terminates", jnum(uint64_t(ob.terminates)))
                                    .add("proof_affine_bounds", jnum(uint64_t(ob.affine_bounds)))
                                    .add("proof_bounds", jnum(uint64_t(ob.bounds)))
                                    .add("loops", jnum(uint64_t(ob.loops)))
                                    .add("proof_stack_bound", ob.stack_bound ? jnum(uint64_t(*ob.stack_bound)) : std::string("null"))
                                    .add("proof_zero_alloc", jbool(K.zero_alloc))
                                    .add("proof_wcet_cycles", K.wcet_budget ? jnum(K.wcet_budget) : std::string("null"))
                                    .str())
            .add("hybrid", jstr("SKIPPED"))
            .add("trust_boundary", jstr((K.granted_caps & kCapFfi) != 0 ? "untrusted_ffi" : "certified"))
            .add("skipped_fns", jnum(uint64_t(P->skipped_fns)))
            .add("elapsed_ms", jnum(ms))
            .add("diagnostics_count", jnum(uint64_t(diags.size())))
            .add("diagnostics", diagnostics_json(diags));
        jot_io::println("{}", o.str());
        return ok ? 0 : 2;
    }
    jot_io::println("jot verify {} --only {}", path.string(), want);
    if ((K.granted_caps & kCapFfi) != 0) {
        jot_io::println("  [trust]       UNTRUSTED FFI BOUNDARY (@cap.grant(ffi): external native library code is outside the verified TCB)");
    }
    jot_io::println("  [match]       {} match: '{}' -> span {} '{}' @0x{:04x} +{} B", T.match, want, T.span, span_name, sp.offset, sp.size);
    if (P->skipped_fns != 0) {
        jot_io::println("  [scope]       {} function(s) compiled; {} out of reach of '{}'{}: verify_ir only", fns.size() + (P->focused ? 0 : 1),
                        P->skipped_fns, span_name, P->focused || T.span == 0 ? "" : " and the entry");
    }
    jot_io::println("  [tcb.ir]      {}", P->irc.ok ? "VERIFIED" : "REJECTED");
    jot_io::println("  [tcb.x64]     {} {}  (whole buffer: {} insts, {} span(s))", kCertSchema, C.verified ? "VERIFIED" : "REJECTED", C.inst_count,
                    C.fn_spans.empty() ? size_t(1) : C.fn_spans.size());
    jot_io::println("  [span]        insts={}  frame={} B  local={} B  stack_bound={} B  worst_stack={} B  wcet={}", insts, frame, sp.local_bytes,
                    stack_bound, worst, wcet ? std::format("{} cycles", *wcet) : std::string("n/a"));
    jot_io::println("  [obligations] terminates x{}  affine_bounds x{}  bounds x{}  loops x{}{}{}", ob.terminates, ob.affine_bounds, ob.bounds, ob.loops,
                    K.zero_alloc ? "  zero_alloc" : "", K.wcet_budget ? std::format("  wcet_budget={}", K.wcet_budget) : std::string());
    jot_io::println("  [hybrid]      SKIPPED (focused run; `jot verify {}` runs {} over every span)", path.string(),
                    std::string_view(kHybridVerifierSchema).substr(0, std::string_view(kHybridVerifierSchema).find(' ')));
    if (!diags.empty()) print_diagnostics(diags);
    jot_io::println("");
    jot_io::println("RESULT: {}  ({}::{}, {} insts, stack {} B, {:.1f} ms)", ok ? "VERIFIED" : "REJECTED", unit, span_name, insts, worst, ms);
    return ok ? 0 : 2;
}

// =====================================================================================
// view (Phase 2 Human-View Projector)
// =====================================================================================
void print_usage(FILE* f) {
    jot_io::println(f, "usage: jot verify <file.jots> [--json] [--cache-dir <dir>] [--cache-max-bytes <n>] [--no-cache]");
    jot_io::println(f, "           resolve @import -> .jots/.jotb bijection -> verify_ir -> compile -> Minimal TCB (JOT-CERT/6) -> 3-tier hybrid (JOT-HYBRID/8)");
    jot_io::println(f, "       jot verify <file.jots> --only <fn | entry> [--json] [--no-cache]");
    jot_io::println(f, "           Phase 4.5: focused single-function run -- verify_ir -> compile -> JOT-CERT/6, then one span's insts / frame / stack / WCET /");
    jot_io::println(f, "           diagnostics (exact name, else a unique prefix; unknown or ambiguous: exit 2); the hybrid tiers are skipped");
    jot_io::println(f, "       jot fmt <file.jots> [--json]");
    jot_io::println(f, "           canonical text of one .jots file on stdout (@import directives are kept, not expanded)");
    jot_io::println(f, "       jot view <file.jots> [--markdown | --json] [--arch x86_64|arm64|both] [--format text|md|json] [--no-hybrid] [--no-emu]");
    jot_io::println(f, "           Human-View Projector: badges, decompiled C++23, live ranges, port model, provenance, x86-64 vs ARM64 NEON");
    jot_io::println(f, "       jot view <file.jots> --explain [--json]");
    jot_io::println(f, "           Phase 4.7C: proof justification per obligation (tier proofs + Tier 2 access witnesses), WCET per-loop / callee");
    jot_io::println(f, "           breakdown (req proof.wcet_cycles), inliner expand / skip decision log with reasons");
    jot_io::println(f, "       jot run <file.jots> [--sandbox <dir>] [--timeout-ms <N>] [--allow <csv>] [--file <relpath>] [--arg <val>...] [--set NAME=VALUE...] [--json]");
    jot_io::println(f, "               [--stdin-file <path>] [--env K=V...] [--env-pass NAME...] [--max-io-mb <MB>] [--max-io-ops <N>] [--max-alloc-mb <MB>]");
    jot_io::println(f, "               [--max-parallel-threads <1..32>] [--ffi SLOT=add_u64|fnv1a64|fill_u8...]   (Phase 4.4 host policy; 0 = unlimited)");
    jot_io::println(f, "               [--record <trace.jotlog>]   |   jot run --replay <trace.jotlog> [<file.jots>]   (Phase 4.7C JOT-TRACE/1 deterministic replay)");
    jot_io::println(f, "           verify + W^X load + execute under the host CapPolicy sandbox and a SupervisoryWatchdog");
    jot_io::println(f, "       jot build <file.jots> --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe|elf-kernel> [--arch x86_64|arm64] -o <out> [--emit-c-header <h>] [--emit-rs <rs>] [--emit-map] [--emit-source <out.jots>] [--portable | --cpu portable|native | --silicon-profile <host.json>] [--json]");
    jot_io::println(f, "               DEFAULT (local native x86-64): automatically probes the host CPU, specializes @silicon[...], widens eligible 256-bit SIMD loops to 512-bit AVX-512F on AVX-512F CPUs, and verifies under pinned L0 @axiom;");
    jot_io::println(f, "               pass --portable (or set JOT_PORTABLE=1) when building redistributable / reproducible cross-machine binaries; cross-OS and cross-ISA builds are always portable");
    jot_io::println(f, "               pe-exe / elf-exe: [--max-io-mb <MB> (256)] [--max-io-ops <N> (16777216)] [--max-alloc-mb <MB> (512)]   (0 = unlimited)");
    jot_io::println(f, "               [--sandbox <root>] [--net-loopback-only] [--env-allow <A,B,..>] [--max-parallel-threads <1..32>]   built into the program");
    jot_io::println(f, "           standalone AOT artifact of a verified pure unit (zero external assembler / linker) + C23 / Rust FFI bindings;");
    jot_io::println(f, "           pe-exe / elf-exe: standalone console program (x86-64; @cap.grant units allowed, no CRT / libc, no FFI headers);");
    jot_io::println(f, "           elf-kernel: bootable bare-metal ELF64 (x86-64 only; @cap.grant(serial, irq, mmio) units; qemu-system-x86_64 -cpu max -kernel <out>);");
    jot_io::println(f, "           arm64: generic @wave -> AArch64 NEON + ARM64 Minimal TCB, --format elf-obj | elf-so (AAPCS64 direct entry) | elf-exe (pure units; AArch64 _start, no libc) (EM_AARCH64)");
    jot_io::println(f, "       jot build <file.jots> --format ptx [--arch ptx] [--sm sm_75|sm_80|sm_86|sm_89] -o <out.ptx> [--json]");
    jot_io::println(f, "           Phase 4.2: GPU-native @wave or cross-ISA 1D unit -> JOT-PTX-CERT/1-certified PTX with a // JOT-PTX-CERT/1 provenance header");
    jot_io::println(f, "       jot verify <file.jots> --arch ptx   (automatic for gpu.block units)   |   jot view <file.jots> --arch ptx");
    jot_io::println(f, "           JOT-PTX-CERT/1 (barrier uniformity, 32-bank conflicts, shared / register budgets, GPU WCET) + CTA/warp emulator");
    jot_io::println(f, "       jot verify <file.jots> --arch arm64  (ARM64 Minimal TCB: JOT-ARM64-CERT, zero_alloc + static WCET of @rt units)");
    jot_io::println(f, "       jot bench --gpu [examples-dir] [--json]");
    jot_io::println(f, "           Phase 4.2 / 4.5: 5 GPU kernels + 4 cross-ISA units: emulator / CPU parity, live CUDA (nvcuda.dll / libcuda.so.1) parity + timing");
    jot_io::println(f, "       jot bench --io-ring [--json]");
    jot_io::println(f, "           v0.3.1: zero-libc kernel async I/O ring (Linux io_uring / Windows IOCP): sync vs async vs fixed-buffer zero-copy (1T & 4T)");
    jot_io::println(f, "       jot bench [examples-dir] [--json]");
    jot_io::println(f, "           certify every unit, check correctness, benchmark vs MSVC / GCC baselines; phase2_5: live AOT .dll / .so + 20-unit ARM64 parity; phase_s1 / phase_s2: standalone executables; phase_s3: self-hosted bootstrap");
    jot_io::println(f, "       jot morph --bench [--json]");
    jot_io::println(f, "           Phase 4.9A: static baseline vs live-morphing (kernels/morph: StreamFilter, CacheTriad, RealTimeWave2D) + 5 live sabotage attempts");
    jot_io::println(f, "       jot morph --demo [--port <0..65535> (8765)] [--duration-sec <N>]");
    jot_io::println(f, "           live comparison dashboard on 127.0.0.1 only; --port 0: any free port (see the printed URL); ends on POST /api/shutdown or after N s");
    jot_io::println(f, "       jot morph --swap <baseline.jots> <candidate.jots> [--json]");
    jot_io::println(f, "           general-purpose certified live-morph gate for arbitrary user @units under a pinned JOT-AXIOM/1 digest");
    jot_io::println(f, "       jot link <manifest.jotg> [--json] [--cache-dir <dir>] [--no-cache]");
    jot_io::println(f, "           v0.1.5 JOT-COMP-CERT/1 compositional Merkle DAG proof linker with O(delta) incremental verification");
    jot_io::println(f, "       jot opt <file.jots> [--write <out.jots>] [--iters <N>] [--bench-n <N>] [--no-unroll] [--no-fma] [--no-bench] [--json]");
    jot_io::println(f, "           v0.1.7 AI-driven proof-carrying @wave superoptimizer (untrusted L1..L3 e-graph + JOT-CERT/6 + JOT-HYBRID/8 + live W^X diff)");
    jot_io::println(f, "       jot probe [--json]");
    jot_io::println(f, "           Live Silicon Physics Auto-Prober (CPUID topology, FMA latency / throughput, GEMM blocking)");
    jot_io::println(f, "       jot specialize <unit.jots> [--probe | --silicon-profile <host.json>] [--verify] [--format <dll|elf-so|pe-exe|elf-exe>] [-o <out>] [--emit-source <out.jots>] [--json]");
    jot_io::println(f, "           v0.5.5: pin L0 @axiom digest, rewrite disposable @silicon[...] + widen eligible SIMD loops to AVX-512F on AVX-512F targets, re-verify (JOT-CERT/6 + JOT-HYBRID/8), emit specialized binary");
}

// Phase S2: the canonical text of ONE .jots file on stdout (LF line endings). @import directives are kept as they are and no
// imported file is opened; the input file is never written.
int cmd_fmt(const std::filesystem::path& path, bool json) {
#ifdef _WIN32
    std::fflush(stdout);
    _setmode(_fileno(stdout), _O_BINARY);  // canonical bytes: no CRLF translation
#endif
    auto fail = [&](const std::string& why) {
        if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.fmt/1")).add("result", jstr("ERROR")).add("error", jstr(why)).str());
        else jot_io::println(stderr, "jot fmt: {}", why);
        return 2;
    };
    const auto text = ir_detail::read_source(path);
    if (!text) return fail(text.error());
    const auto ir = parse_jots(*text);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    const std::string out = format_jots(*ir);
    if (json) {
        jot_io::println("{}", JObj()
                               .add("schema", jstr("jot.fmt/1"))
                               .add("file", jstr(path.string()))
                               .add("canonical", jbool(out == *text))
                               .add("text", jstr(out))
                               .str());
        return 0;
    }
    const bool ok = std::fwrite(out.data(), 1, out.size(), stdout) == out.size() && std::fflush(stdout) == 0;
    return ok ? 0 : fail("write error");
}

// Phase 4.7C (PHASE_4_7_SPEC section C5): `jot view <unit> --explain [--json]` -- why every check passed (each tier's
// discharged obligations and the Tier 2 witness of every region access), the WCET per-loop / callee breakdown of the
// certificate, and the inliner's expand / skip decision log. Explanation only: the verdicts are those of the projection.
std::string render_explain(const ProjectionReport& r, const std::vector<inl::Decision>& decisions, bool json) {
    if (json) {
        JArr arches;
        for (const ArchView& v : r.arches) {
            if (!v.available) continue;
            JArr tiers, wit, wcet;
            for (const auto& [name, proofs] : v.hybrid_proofs) {
                JArr ps;
                for (const std::string& p : proofs) ps.add(jstr(p));
                tiers.add(JObj().add("name", jstr(name)).add("proofs", ps.str()).str());
            }
            for (const ExplainWitness& w : v.witnesses) {
                wit.add(JObj()
                            .add("fn", w.fn.empty() ? std::string("null") : jstr(w.fn))
                            .add("line", w.line ? jnum(uint64_t(w.line)) : std::string("null"))
                            .add("access", jstr(w.head))
                            .add("region", jstr(w.region))
                            .add("index", jstr(w.index))
                            .add("store", jbool(w.store))
                            .add("proven", jbool(w.proven))
                            .add("witness", jstr(w.kind))
                            .str());
            }
            for (const auto& b : v.wcet_breakdown) {
                JArr loops, calls;
                for (const auto& l : b.loops) {
                    loops.add(JObj()
                                  .add("loop_pc", jnum(uint64_t(l.loop_pc)))
                                  .add("trip_bound", jnum(l.trip_bound))
                                  .add("body_cycles", jnum(l.body_cycles))
                                  .add("total_cycles", jnum(l.total_cycles))
                                  .str());
                }
                for (const auto& c : b.callee_breakdown) {
                    calls.add(JObj().add("pc", jnum(uint64_t(c.pc))).add("callee", jstr(c.callee)).add("cycles", jnum(c.cycles)).str());
                }
                wcet.add(JObj().add("fn", jstr(b.fn)).add("cycles", jnum(b.cycles)).add("loops", loops.str()).add("callee_breakdown", calls.str()).str());
            }
            arches.add(JObj()
                           .add("arch", jstr(v.arch))
                           .add("tcb_verified", jbool(v.tcb_verified))
                           .add("cert_digest", jstr(v.cert_digest))
                           .add("tcb_diagnostics", diagnostics_json(v.tcb_diagnostics))
                           .add("hybrid_verdict", jstr(v.hybrid_verdict))
                           .add("tiers", tiers.str())
                           .add("witnesses", wit.str())
                           .add("wcet", wcet.str())
                           .str());
        }
        JArr inl;
        for (const inl::Decision& d : decisions) {
            inl.add(JObj()
                        .add("caller", jstr(d.caller))
                        .add("callee", jstr(d.callee))
                        .add("call_line", d.call_line ? jnum(uint64_t(d.call_line)) : std::string("null"))
                        .add("inlined", jbool(d.inlined))
                        .add("skip_reason", d.inlined ? std::string("null") : jstr(d.skip_reason))
                        .str());
        }
        return JObj()
                   .add("schema", jstr("jot.explain/1"))
                   .add("unit", jstr(r.unit))
                   .add("merkle_root", jstr(r.merkle_root))
                   .add("ir_verdict", jstr(r.ir_verdict))
                   .add("ir_diagnostics", diagnostics_json(r.ir_diagnostics))
                   .add("wcet_budget_cycles", r.rt.budget ? jnum(r.rt.budget) : std::string("null"))
                   .add("arches", arches.str())
                   .add("inliner", inl.str())
                   .str() +
               "\n";
    }
    std::string o;
    auto line = [&](const std::string& t) { o += t + "\n"; };
    line(std::format("jot view --explain  unit '{}'  (IR merkle root {})", r.unit, r.merkle_root));
    line("");
    line("1. Proof justification (why every check passed)");
    line(std::format("  verify_ir           {}", r.ir_verdict));
    for (const Diagnostic& d : r.ir_diagnostics) line(std::format("    ! {} {}: {}", d.code, d.where, d.message));
    for (const ArchView& v : r.arches) {
        if (!v.available) {
            line(std::format("  [{}] unavailable: {}", v.arch, v.unavailable_reason));
            continue;
        }
        line(std::format("  [{}] Minimal TCB {}  cert_digest {}", v.arch, v.tcb_verified ? "VERIFIED" : "REJECTED", v.cert_digest));
        for (const Diagnostic& d0 : v.tcb_diagnostics) {
            const Diagnostic d = attributed(d0);
            line(std::format("    ! {} {}: {}{}", d.code, d.where, d.message, diag_location_text(d).empty() ? "" : "  at " + diag_location_text(d)));
        }
        line(std::format("  [{}] 3-Tier Hybrid {}", v.arch, v.hybrid_verdict));
        for (const auto& [name, proofs] : v.hybrid_proofs) {
            line(std::format("    {} ({} discharged obligation(s))", name, proofs.size()));
            for (const std::string& p : proofs) line("      - " + p);
        }
        if (!v.witnesses.empty()) {
            line(std::format("    tier2 access witnesses ({}):", v.witnesses.size()));
            line(std::format("      {:<16} {:>5}  {:<17} {:<6} {:<34} {}", "fn", "line", "witness", "proven", "access", "region[index]"));
            for (const ExplainWitness& w : v.witnesses) {
                std::string head = w.head;
                if (head.size() > 34) head = head.substr(0, 31) + "...";
                line(std::format("      {:<16} {:>5}  {:<17} {:<6} {:<34} {}[{}]{}", w.fn.empty() ? "@wave" : w.fn, w.line ? std::to_string(w.line) : "-", w.kind,
                                 w.proven ? "yes" : "no", head, w.region, w.index, w.store ? " (store)" : ""));
            }
        }
    }
    line("");
    line("2. WCET critical path");
    bool any = false;
    for (const ArchView& v : r.arches) {
        for (const auto& b : v.wcet_breakdown) {
            any = true;
            line(std::format("  [{}] {}: {} cycles{}", v.arch, b.fn, b.cycles,
                             r.rt.budget ? std::format(" (budget {} for the entry)", r.rt.budget) : std::string()));
            for (const auto& l : b.loops) {
                line(std::format("    loop @pc=0x{:04x}: trip_bound {} x body {} cycles = {} cycles", l.loop_pc, l.trip_bound, l.body_cycles, l.total_cycles));
            }
            for (const auto& c : b.callee_breakdown) {
                line(std::format("    call @pc=0x{:04x} -> {}: {} cycles", c.pc, c.callee.empty() ? "?" : c.callee, c.cycles));
            }
        }
    }
    if (!any) line(r.rt.budget ? "  (no WCET breakdown: the certificate derived no bound)" : "  (no req proof.wcet_cycles(N) declared: not analysed)");
    line("");
    line("3. Inliner decisions (call.direct sites)");
    if (decisions.empty()) line("  (no call.direct sites)");
    for (const inl::Decision& d : decisions) {
        line(std::format("  {:<20} -> {:<20} line {:>5}  {}{}", d.caller, d.callee, d.call_line ? std::to_string(d.call_line) : "-",
                         d.inlined ? "INLINED" : "SKIPPED", d.inlined ? std::string() : ": " + d.skip_reason));
    }
    return o;
}

// args[0] == "view". `--json` (already stripped by main) selects --format json unless --format is given.
int cmd_view(const std::vector<std::string>& args, bool json) {
    ProjectOptions opt;
    ProjectFormat fmt = json ? ProjectFormat::Json : ProjectFormat::Text;
    std::string file;
    bool bad = false;
    bool ptx_arch = false, arch_given = false;  // Phase 4.2: --arch ptx (default for GPU-native units)
    bool explain = false;                        // Phase 4.7C
    for (size_t i = 1; i < args.size() && !bad; ++i) {
        const std::string& a = args[i];
        if (a == "--explain") {
            explain = true;
        } else if (a == "--arch" || a == "--format") {
            if (i + 1 >= args.size()) {
                bad = true;
                break;
            }
            const std::string& v = args[++i];
            if (a == "--arch") {
                ptx_arch = v == "ptx";
                if (ptx_arch) arch_given = true;
                else if (v == "x86_64" || v == "x86-64" || v == "x64") opt.arch = ProjectArch::X86_64, arch_given = true;
                else if (v == "arm64" || v == "aarch64") opt.arch = ProjectArch::Arm64, arch_given = true;
                else if (v == "both") opt.arch = ProjectArch::Both, arch_given = true;
                else bad = true;
            } else {
                if (v == "text") fmt = ProjectFormat::Text;
                else if (v == "md" || v == "markdown") fmt = ProjectFormat::Markdown;
                else if (v == "json") fmt = ProjectFormat::Json;
                else bad = true;
            }
        } else if (a == "--markdown" || a == "--md") {
            fmt = ProjectFormat::Markdown;
        } else if (a == "--no-hybrid") {
            opt.run_hybrid = false;
        } else if (a == "--no-emu") {
            opt.run_emulator = false;
        } else if (a.starts_with("--") || !file.empty()) {
            bad = true;
        } else {
            file = a;
        }
    }
    if (bad || file.empty()) {
        print_usage(stderr);
        return 1;
    }
    auto fail = [&](const std::string& why) {
        if (fmt == ProjectFormat::Json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(why)).str());
        else jot_io::println(stderr, "jot view: {}", why);
        return 2;
    };
    auto ir = load_jots_with_imports(file);
    if (!ir) {
        note_parse_error(ir.error(), file);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    if (explain && (ptx_arch || is_gpu_native_unit(*ir))) return fail("--explain covers the x86-64 / ARM64 views (use `jot verify --arch ptx` for PTX)");
    if (ptx_arch || (!arch_given && is_gpu_native_unit(*ir))) {
        PtxProjectOptions popt;
        popt.run_emulator = opt.run_emulator;
        auto view = project_ptx_unit(*ir, fmt, popt);
        if (!view) return fail(view.error());
        std::fwrite(view->data(), 1, view->size(), stdout);
        if (view->empty() || view->back() != '\n') std::fputc('\n', stdout);
        return 0;
    }
    auto rep = project_unit(*ir, opt);
    if (!rep) return fail(rep.error());
    const DiagAttribution attr(*ir, file);  // Phase 4.7C
    const std::string out = explain ? render_explain(*rep, inline_decisions(*ir), fmt == ProjectFormat::Json) : render_projection(*rep, fmt);
    std::fwrite(out.data(), 1, out.size(), stdout);
    if (out.empty() || out.back() != '\n') std::fputc('\n', stdout);
    // The rendered audit view is always printed; the exit status reflects the verdicts it shows:
    // a rejected IR, TCB certificate or 3-tier hybrid proof is a failure (exit 1).
    bool ok = rep->ir_verdict == "VERIFIED";
    for (const ArchView& v : rep->arches) ok &= !v.available || (v.tcb_verified && v.hybrid_verdict != "REJECTED");
    return ok ? 0 : 1;
}

// =====================================================================================
// run (Phase 2.4): parse -> verify IR -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8) -> W^X RX load ->
// ffi_call_wave_supervised (capability sandbox + SupervisoryWatchdog)
// =====================================================================================
// Owned, 64-byte aligned argument storage for `jot run`.
struct RunBuf {
    std::unique_ptr<uint8_t[]> raw;
    uint8_t* p = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) {
        bytes = n;
        raw = std::make_unique<uint8_t[]>(n + 64);
        std::memset(raw.get(), 0, n + 64);
        p = raw.get() + ((64 - (reinterpret_cast<uintptr_t>(raw.get()) & 63)) & 63);
    }
};

// args[0] == "run". Exit codes: 0 ok, 1 usage, 2 verification / load failure, 5 host policy refusal (--allow omits a
// granted capability, or a gate check failed), 6 a capability operation failed (sandbox / bounds / quota / io), 7 the
// SupervisoryWatchdog tripped (deadline / cancel / quota) before the unit completed.
// Two spellings name the same file: an existing pair is compared by identity (std::filesystem::equivalent: hard links,
// 8.3 short names, symlinks), and every pair by its weakly-canonical spelling, case-folded on Windows (NTFS / FAT
// directories are case-insensitive), so `-o UNIT.JOTS` can never overwrite `unit.jots`.
bool paths_alias(const std::filesystem::path& a, const std::filesystem::path& b) {
    namespace fs = std::filesystem;
    std::error_code ea, eb, eq;
    if (fs::exists(a, ea) && fs::exists(b, eb) && fs::equivalent(a, b, eq) && !eq) return true;
    auto key = [](const fs::path& p) {
        std::error_code ec;
        fs::path c = fs::weakly_canonical(fs::absolute(p, ec), ec);
        if (ec) c = fs::absolute(p).lexically_normal();
        auto k = c.native();
#ifdef _WIN32
        for (auto& ch : k) ch = static_cast<std::remove_reference_t<decltype(ch)>>(std::towlower(static_cast<std::wint_t>(ch)));
#endif
        return k;
    };
    return key(a) == key(b);
}

// args[0] == "build". `--json` was already stripped by main.
// Phase 4.2: jot build <unit> --format ptx [--arch ptx] [--sm sm_75|sm_80|sm_86|sm_89] -o <out.ptx>
int cmd_build_ptx(const std::string& file, const std::string& out, const std::string& sm, bool json) {
    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.build/1"))
                                      .add("file", jstr(file))
                                      .add("arch", jstr("ptx"))
                                      .add("format", jstr(aot::kPtxFormatName))
                                      .add("result", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  (no artifact written)");
        }
        return 2;
    };
    if (!json) jot_io::println("jot build {}  --format ptx --arch ptx{}", file, sm.empty() ? std::string() : " --sm " + sm);
    std::vector<std::filesystem::path> imported;
    auto ir = load_jots_with_imports(file, &imported);
    if (!ir) {
        note_parse_error(ir.error(), file);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    for (const std::filesystem::path& f : imported) {
        if (paths_alias(std::filesystem::absolute(out).lexically_normal(), f)) return fail(std::format("output '{}' would overwrite an imported file", out));
    }
    PtxBuildOptions opt;
    opt.sm = sm;
    auto art = aot::emit_ptx(*ir, opt);
    if (!art) return fail(art.error());
    if (auto w = write_files_atomically({{out, art->text}}); !w) return fail(w.error());
    const PtxCertificate& c = art->build.cert;
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.build/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(art->build.unit))
                                  .add("arch", jstr("ptx"))
                                  .add("format", jstr(aot::kPtxFormatName))
                                  .add("target", jstr(c.target_sm))
                                  .add("ptx_version", jstr(c.ptx_version))
                                  .add("lowering", jstr(art->build.gpu_native ? "gpu-native" : "cross-isa-1d"))
                                  .add("output", jstr(out))
                                  .add("bytes", jnum(uint64_t(art->text.size())))
                                  .add("ptx_bytes", jnum(uint64_t(art->build.ptx.size())))
                                  .add("entry", jstr(art->build.entry))
                                  .add("cert_schema", jstr(kPtxCertSchema))
                                  .add("insts", jnum(c.inst_count))
                                  .add("shared_B", jnum(c.shared_bytes))
                                  .add("regs", jnum(uint64_t(c.reg_count)))
                                  .add("bank_way", jnum(uint64_t(c.worst_bank_conflict_way)))
                                  .add("barrier_uniform", jstr(c.barrier_uniform ? "PASS" : "FAIL"))
                                  .add("sha256_ptx", jstr(to_hex(c.sha256_ptx)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("ir_root", jstr(to_hex(c.ir_root)))
                                  .add("result", jstr("BUILT"))
                                  .str());
        return 0;
    }
    jot_io::println("  [verify]    {}", ptx_cert_line(c));
    jot_io::println("  [emit]      ptx {} -> {}  ({} B: provenance header {} B + certified PTX {} B, entry {})", c.target_sm, out, art->text.size(),
                    art->text.size() - art->build.ptx.size(), art->build.ptx.size(), art->build.entry);
    jot_io::println("  [sha256]    ptx = {}", to_hex(c.sha256_ptx));
    jot_io::println("  [ir_root]   {}", to_hex(c.ir_root));
    jot_io::println("");
    jot_io::println("RESULT: BUILT  {} ({})", out, art->build.entry);
    return 0;
}

// v0.2.1: jot build <unit> --arch rv64 --format elf-obj|elf-so|elf-exe -o <out>
int cmd_build_rv64(const std::string& file, const std::string& out, const std::string& fmt_s, bool json) {
    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.build/1"))
                                      .add("file", jstr(file))
                                      .add("arch", jstr("rv64"))
                                      .add("format", jstr(fmt_s))
                                      .add("result", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  (no artifact written)");
        }
        return 2;
    };
    if (!json) jot_io::println("jot build {}  --format {} --arch rv64", file, fmt_s);
    auto ir = load_jots_with_imports(file);
    if (!ir) return fail(std::format("parse error: {}", ir.error().str()));
    const IrCheckResult irc = verify_ir(*ir);
    if (!irc.ok) return fail("verify_ir rejected the IR");
    auto u = rv64::compile_rv64_unit(*ir);
    if (!u) return fail(u.error());
    std::expected<std::vector<uint8_t>, std::string> img =
        (fmt_s == "elf-obj") ? rv64::emit_rv64_elf_obj(*u)
        : (fmt_s == "elf-so") ? rv64::emit_rv64_elf_so(*u)
                              : rv64::emit_rv64_elf_exe(*u);
    if (!img) return fail(img.error());
    const std::string raw(reinterpret_cast<const char*>(img->data()), img->size());
    if (auto w = write_files_atomically({{out, raw}}); !w) return fail(w.error());
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.build/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(u->unit))
                                  .add("arch", jstr("rv64"))
                                  .add("format", jstr(fmt_s))
                                  .add("output", jstr(out))
                                  .add("bytes", jnum(uint64_t(img->size())))
                                  .add("code_bytes", jnum(uint64_t(u->code.size())))
                                  .add("insts", jnum(u->cert.inst_count))
                                  .add("rvv_insts", jnum(u->cert.rvv_inst_count))
                                  .add("cert_schema", jstr(u->cert.schema))
                                  .add("cert_digest", jstr(to_hex(u->cert.cert_digest)))
                                  .add("result", jstr("BUILT"))
                                  .str());
        return 0;
    }
    jot_io::println("  [verify]    {} VERIFIED  insts={} rvv_insts={} frame={} B", u->cert.schema, u->cert.inst_count, u->cert.rvv_inst_count, u->cert.frame_bytes);
    jot_io::println("  [emit]      EM_RISCV {} -> {}  ({} B, entry {})", fmt_s, out, img->size(), u->symbol);
    jot_io::println("  [cert]      {}", to_hex(u->cert.cert_digest));
    jot_io::println("");
    jot_io::println("RESULT: BUILT  {} ({})", out, u->symbol);
    return 0;
}

// v0.5.1 (M-2): parse and validate a jot.silicon_probe/1 JSON profile (fail-closed on malformed JSON or unsupported ISA)
std::expected<std::string, std::string> parse_silicon_profile_json(std::string_view text) {
    auto skip_ws = [&](size_t p) {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
        return p;
    };
    auto find_val = [&](std::string_view key) -> std::optional<size_t> {
        const std::string needle = std::format("\"{}\"", key);
        size_t p = 0;
        while ((p = text.find(needle, p)) != std::string_view::npos) {
            const size_t after = skip_ws(p + needle.size());
            if (after < text.size() && text[after] == ':') return skip_ws(after + 1);
            p += needle.size();
        }
        return std::nullopt;
    };
    auto read_str = [&](std::string_view key) -> std::optional<std::string> {
        const auto pos = find_val(key);
        if (!pos || *pos >= text.size() || text[*pos] != '"') return std::nullopt;
        std::string out;
        for (size_t i = *pos + 1; i < text.size(); ++i) {
            const char c = text[i];
            if (c == '"') return out;
            if (c == '\\' || uint8_t(c) < 0x20 || uint8_t(c) >= 0x7F) return std::nullopt;
            out.push_back(c);
        }
        return std::nullopt;
    };
    auto read_bool = [&](std::string_view key) -> std::optional<bool> {
        const auto pos = find_val(key);
        if (!pos) return std::nullopt;
        if (text.substr(*pos).starts_with("true")) return true;
        if (text.substr(*pos).starts_with("false")) return false;
        return std::nullopt;
    };
    auto read_u64 = [&](std::string_view key) -> std::optional<uint64_t> {
        const auto pos = find_val(key);
        if (!pos || *pos >= text.size() || text[*pos] < '0' || text[*pos] > '9') return std::nullopt;
        uint64_t v = 0;
        for (size_t i = *pos; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) {
            if (v > (UINT64_MAX - 9) / 10) return std::nullopt;
            v = v * 10 + uint64_t(text[i] - '0');
        }
        return v;
    };
    const size_t first = skip_ws(0);
    if (first >= text.size() || text[first] != '{') return std::unexpected("silicon_profile.invalid_json: expected JSON object");
    const auto schema = read_str("schema");
    if (!schema || *schema != "jot.silicon_probe/1") return std::unexpected("silicon_profile.invalid_schema: expected schema \"jot.silicon_probe/1\"");
    const auto avx2 = read_bool("avx2");
    const auto fma3 = read_bool("fma3");
    if (!avx2 || !fma3) return std::unexpected("silicon_profile.missing_isa: profile must specify boolean avx2 and fma3");
    if (!*avx2 || !*fma3) return std::unexpected("silicon_profile.incompatible_isa: host profile lacks required AVX2 + FMA3");
    const auto l1d = read_u64("l1d_bytes");
    const auto l2 = read_u64("l2_bytes");
    const auto line = read_u64("cache_line_bytes");
    if (!l1d || !l2 || !line || *l1d == 0 || *l2 == 0 || *line < 32 || *line > 256) {
        return std::unexpected("silicon_profile.invalid_cache: profile must include positive l1d_bytes, l2_bytes, and cache_line_bytes (32..256)");
    }
    std::string vendor = read_str("vendor").value_or("unknown");
    if (vendor.empty() || vendor.size() > 32) vendor = "unknown";
    std::string target = read_str("recommended_silicon").value_or("");
    if (target.empty()) {
        const bool avx512_os = read_bool("avx512_os_enabled").value_or(false);
        target = std::string(recommend_silicon_target(vendor, *l1d, avx512_os));
    }
    if (!lookup_silicon_target(target)) {
        return std::unexpected(std::format("silicon_profile.invalid_target: unsupported recommended_silicon '{}'", target));
    }
    return std::format("{}:l1d={}K:l2={}K:line={}B:target={}", vendor, *l1d / 1024, *l2 / 1024, *line, target);
}

std::expected<std::string, std::string> probe_native_silicon_tag() {
    SiliconPhysicsProfile p;
    p.vendor = probe_detail::cpu_vendor();
    probe_detail::read_isa(p);
    if (!p.avx2 || !p.fma3 || !p.ymm_os_enabled) {
        return std::unexpected(std::format("silicon_profile.incompatible_isa: host lacks OS-enabled AVX2 + FMA3 (avx2={} fma3={} xcr0=0x{:x})",
                                           p.avx2, p.fma3, p.xcr0));
    }
    int r[4]{};
    plat::cpuid(r, 0);
    const bool intel_leaf4 = r[0] >= 4 && probe_detail::read_cache_leaf(4, p);
    plat::cpuid(r, int(0x80000000u));
    const bool amd_leaf = !intel_leaf4 && static_cast<unsigned>(r[0]) >= 0x8000001Du && probe_detail::read_cache_leaf(0x8000001Du, p);
    if (!intel_leaf4 && !amd_leaf) {
        p.l1d_bytes = 32768;
        p.l2_bytes = 262144;
        p.cache_line_bytes = 64;
    }
    const std::string target(recommend_silicon_target(p.vendor, p.l1d_bytes, p.avx512_os_enabled));
    std::string vendor = p.vendor.empty() ? std::string("unknown") : p.vendor;
    return std::format("{}:l1d={}K:l2={}K:line={}B:target={}", vendor, p.l1d_bytes / 1024, p.l2_bytes / 1024,
                       p.cache_line_bytes ? p.cache_line_bytes : 64u, target);
}

int cmd_build(const std::vector<std::string>& args, bool json, const CacheOptions& copt) {
    std::string file, out, c_header, rs, fmt_s, arch_s, sm_s, cpu_s, profile_path, emit_source;
    bool fmt_given = false, arch_given = false, out_given = false, h_given = false, rs_given = false, sm_given = false;
    bool cpu_given = false, profile_given = false, portable_flag = false, emit_source_given = false;
    bool emit_map = false;  // Phase 4.7C: --emit-map writes the <out>.jotmap sidecar
    std::string bad;
    // Phase 4.4: standalone executable quotas (0: unlimited)
    std::optional<uint64_t> max_io_mb, max_io_ops, max_alloc_mb;
    // Phase 4.6B: restrictions built into the executable
    aot::exe::ExePolicy policy;
    for (size_t i = 1; i < args.size() && bad.empty(); ++i) {
        const std::string& a = args[i];
        if (a == "--emit-map") {
            if (emit_map) bad = std::format("{} given twice", a);
            emit_map = true;
            continue;
        }
        if (a == "--portable") {
            if (portable_flag) bad = std::format("{} given twice", a);
            portable_flag = true;
            continue;
        }
        if (a == "--net-loopback-only") {
            if (policy.net_loopback_only) bad = std::format("{} given twice", a);
            policy.net_loopback_only = true;
            continue;
        }
        if (a == "--sandbox" || a == "--env-allow" || a == "--max-parallel-threads") {
            if (i + 1 >= args.size()) {
                bad = std::format("{} needs a value", a);
                break;
            }
            const std::string& v = args[++i];
            if (a == "--sandbox") {
                if (!policy.sandbox_root.empty()) bad = std::format("{} given twice", a);
                else if (v.empty() || v.starts_with("--")) bad = "--sandbox needs a directory";
                else policy.sandbox_root = v;
            } else if (a == "--env-allow") {  // "" admits no variable at all
                if (policy.env_allow) bad = std::format("{} given twice", a);
                policy.env_allow.emplace();
                for (size_t pos = 0; !v.empty() && pos <= v.size();) {
                    const size_t comma = std::min(v.find(',', pos), v.size());
                    policy.env_allow->push_back(v.substr(pos, comma - pos));
                    if (policy.env_allow->back().empty()) bad = "--env-allow expects NAME[,NAME...]";
                    pos = comma + 1;
                }
            } else {
                const auto n = tcb_detail::parse_uint(v);
                if (policy.max_parallel_threads != 0) bad = std::format("{} given twice", a);
                else if (!n || *n < 1 || *n > kParallelMaxThreads) bad = std::format("--max-parallel-threads needs a value from 1 to {}", kParallelMaxThreads);
                else policy.max_parallel_threads = uint32_t(*n);
            }
            continue;
        }
        if (a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb") {
            auto& dst = a == "--max-io-mb" ? max_io_mb : a == "--max-io-ops" ? max_io_ops : max_alloc_mb;
            const auto v = i + 1 < args.size() ? tcb_detail::parse_uint(args[i + 1]) : std::nullopt;
            if (dst) bad = std::format("{} given twice", a);
            else if (!v || (a != "--max-io-ops" && *v > (1ULL << 20))) bad = std::format("{} needs a decimal value{}", a, a == "--max-io-ops" ? "" : " (MiB, 0..1048576)");
            else dst = *v, ++i;
            continue;
        }
        std::string* dst = nullptr;
        bool* seen = nullptr;
        if (a == "--format") dst = &fmt_s, seen = &fmt_given;
        else if (a == "--arch") dst = &arch_s, seen = &arch_given;
        else if (a == "-o" || a == "--output") dst = &out, seen = &out_given;
        else if (a == "--emit-c-header") dst = &c_header, seen = &h_given;
        else if (a == "--emit-rs") dst = &rs, seen = &rs_given;
        else if (a == "--emit-source") dst = &emit_source, seen = &emit_source_given;
        else if (a == "--sm") dst = &sm_s, seen = &sm_given;
        else if (a == "--cpu") dst = &cpu_s, seen = &cpu_given;
        else if (a == "--silicon-profile") dst = &profile_path, seen = &profile_given;
        if (dst) {
            if (*seen) bad = std::format("{} given twice", a);
            else if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1].starts_with("--")) bad = std::format("{} needs a value", a);
            else *dst = args[++i], *seen = true;
        } else if (a.starts_with("-")) {
            bad = std::format("unknown option '{}'", a);
        } else if (!file.empty()) {
            bad = std::format("unexpected argument '{}' (one <file.jots> per build)", a);
        } else {
            file = a;
        }
    }
    // Phase 4.2: --format ptx (optionally --arch ptx, --sm sm_75|sm_80|sm_86|sm_89)
    const bool ptx = fmt_given && fmt_s == aot::kPtxFormatName;
    if (bad.empty() && (ptx || (arch_given && arch_s == "ptx"))) {
        if (file.empty()) bad = "missing <file.jots>";
        else if (!ptx) bad = "--arch ptx emits --format ptx only";
        else if (!out_given) bad = "missing -o <out>";
        else if (arch_given && arch_s != "ptx") bad = std::format("--format ptx needs --arch ptx (got '{}')", arch_s);
        else if (h_given || rs_given) bad = "--format ptx has no C / Rust FFI bindings (load it through jot_cuda_runtime.hpp)";
        else if (sm_given && sm_s != "sm_75" && sm_s != "sm_80" && sm_s != "sm_86" && sm_s != "sm_89") bad = std::format("invalid --sm '{}' (sm_75|sm_80|sm_86|sm_89)", sm_s);
        else if (paths_alias(std::filesystem::absolute(out).lexically_normal(), std::filesystem::absolute(file).lexically_normal())) {
            bad = std::format("output '{}' would overwrite the source", out);
        }
        if (bad.empty()) return cmd_build_ptx(file, out, sm_s, json);
    }
    if (bad.empty() && arch_given && arch_s == "rv64") {
        if (file.empty()) bad = "missing <file.jots>";
        else if (!fmt_given || (fmt_s != "elf-obj" && fmt_s != "elf-so" && fmt_s != "elf-exe")) {
            bad = std::format("--arch rv64 emits --format elf-obj, elf-so or elf-exe (got '{}')", fmt_s);
        } else if (!out_given) bad = "missing -o <out>";
        else if (paths_alias(std::filesystem::absolute(out).lexically_normal(), std::filesystem::absolute(file).lexically_normal())) {
            bad = std::format("output '{}' would overwrite the source", out);
        }
        if (bad.empty()) return cmd_build_rv64(file, out, fmt_s, json);
    }
    if (bad.empty() && sm_given) bad = "--sm applies to --format ptx only";
    if (bad.empty() && cpu_given && cpu_s != "native" && cpu_s != "portable") {
        bad = std::format("invalid --cpu '{}' (native|portable)", cpu_s);
    }
    if (bad.empty() && portable_flag && ((cpu_given && cpu_s == "native") || profile_given)) {
        bad = "--portable cannot be combined with --cpu native or --silicon-profile";
    }
    if (bad.empty() && cpu_given && profile_given) {
        bad = "--cpu and --silicon-profile are mutually exclusive";
    }
    if (bad.empty() && (max_io_mb || max_io_ops || max_alloc_mb) && fmt_given && fmt_s != "pe-exe" && fmt_s != "elf-exe") {
        bad = "--max-io-mb / --max-io-ops / --max-alloc-mb apply to --format pe-exe / elf-exe only";
    }
    if (bad.empty() && policy.any() && fmt_given && fmt_s != "pe-exe" && fmt_s != "elf-exe") {
        bad = "--sandbox / --net-loopback-only / --env-allow / --max-parallel-threads apply to --format pe-exe / elf-exe only";
    }
    // the program hands the root to CreateFileA, whose code page is not known here
    if (bad.empty() && fmt_s == "pe-exe" && std::ranges::any_of(policy.sandbox_root, [](char c) { return uint8_t(c) >= 0x80; })) {
        bad = "--sandbox takes an ASCII path for --format pe-exe";
    }
    std::optional<aot::Format> fmt;
    std::optional<aot::Arch> arch = aot::Arch::X86_64;
    if (bad.empty()) {
        if (file.empty()) bad = "missing <file.jots>";
        else if (!fmt_given) bad = "missing --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe|elf-kernel>";
        else if (!out_given) bad = "missing -o <out>";
        else if (!(fmt = aot::parse_format(fmt_s))) bad = std::format("invalid --format '{}' (coff|dll|elf-obj|elf-so|pe-exe|elf-exe|elf-kernel)", fmt_s);
        else if (arch_given && !(arch = aot::parse_arch(arch_s))) bad = std::format("invalid --arch '{}' (x86_64|arm64)", arch_s);
        else if (*arch == aot::Arch::Arm64 && *fmt != aot::Format::ElfObj && *fmt != aot::Format::ElfSo && !aot::is_exe(*fmt)) {
            bad = std::format("--arch arm64 emits --format elf-obj, elf-so or elf-exe (got '{}')", fmt_s);
        }
    }
    if (bad.empty()) {
        // every output must be a distinct path, and none may overwrite the source
        std::vector<std::filesystem::path> outs{std::filesystem::absolute(out).lexically_normal()};
        if (h_given) outs.push_back(std::filesystem::absolute(c_header).lexically_normal());
        if (rs_given) outs.push_back(std::filesystem::absolute(rs).lexically_normal());
        if (emit_source_given) outs.push_back(std::filesystem::absolute(emit_source).lexically_normal());
        if (emit_map) outs.push_back(std::filesystem::absolute(out + ".jotmap").lexically_normal());  // Phase 4.7.5B: the sidecar too
        const std::filesystem::path src = std::filesystem::absolute(file).lexically_normal();
        for (size_t i = 0; i < outs.size() && bad.empty(); ++i) {
            if (paths_alias(outs[i], src)) bad = std::format("output '{}' would overwrite the source", outs[i].string());
            for (size_t j = i + 1; j < outs.size() && bad.empty(); ++j) {
                if (paths_alias(outs[i], outs[j])) bad = std::format("two outputs share the path '{}'", outs[i].string());
            }
        }
    }
    if (!bad.empty()) {
        if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.build/1")).add("result", jstr("USAGE")).add("error", jstr(bad)).str());
        jot_io::println(stderr, "jot build: {}", bad);
        print_usage(stderr);
        return 1;
    }
    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.build/1"))
                                      .add("file", jstr(file))
                                      .add("arch", jstr(aot::arch_name(*arch)))
                                      .add("format", jstr(aot::format_name(*fmt)))
                                      .add("result", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  (no artifact written)");
        }
        return 2;
    };
    if (aot::is_exe(*fmt)) {
        if (*arch != aot::Arch::X86_64 && *fmt != aot::Format::ElfExe) {
            return fail(std::format("aot.unsupported_format: --format {} is x86-64 only", aot::format_name(*fmt)));
        }
        if (h_given || rs_given) {
            return fail(std::format("aot.exe_no_ffi_headers: --format {} is a program, not a library: it has no FFI header", aot::format_name(*fmt)));
        }
    }
    if (aot::is_kernel(*fmt) && (h_given || rs_given)) {
        return fail(std::format("aot.exe_no_ffi_headers: --format {} is a bootable image, not a library: it has no FFI header", aot::format_name(*fmt)));
    }
    if (!json) jot_io::println("jot build {}  --format {} --arch {}", file, aot::format_name(*fmt), aot::arch_name(*arch));
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };

    // no output may overwrite an imported file either (a broken import is reported by the pipeline below)
    if (std::vector<std::filesystem::path> imported; load_jots_with_imports(file, &imported)) {
        for (const std::string& o : {out, c_header, rs, emit_map ? out + ".jotmap" : std::string()}) {
            for (const std::filesystem::path& f : imported) {
                if (!o.empty() && paths_alias(std::filesystem::absolute(o).lexically_normal(), f)) {
                    return fail(std::format("output '{}' would overwrite an imported file", o));
                }
            }
        }
    }

    // ---- parse -> verify_ir -> compile -> certify (-> hybrid-verify) ------------------------------
    std::optional<Pipeline> P;             // x86-64
    UnitIR arm_ir;                         // arm64
    IrCheckResult arm_irc;
    std::optional<Arm64CompiledUnit> arm_u;
    Arm64Certificate arm_cert;
    aot::EmitInput in;
    std::string verify_line;
    std::string cpu_mode = "portable";
    std::string silicon_tag;
    std::string silicon_target;
    std::string emitted_source_text;
    int widened_loops = 0;
    if (auto gir = load_jots_with_imports(file); gir && is_gpu_native_unit(*gir)) {
        return fail("aot.gpu_native_unit: a gpu.block(...) unit has no CPU lowering; build it with --format ptx");
    }
    const bool is_local_native_fmt =
#ifdef _WIN32
        (*fmt == aot::Format::PeDll || *fmt == aot::Format::PeExe || *fmt == aot::Format::CoffObj);
#else
        (*fmt == aot::Format::ElfSo || *fmt == aot::Format::ElfExe || *fmt == aot::Format::ElfObj);
#endif
    const bool want_portable = portable_flag || (cpu_given && cpu_s == "portable") ||
                               (!cpu_given && !profile_given && env_is_portable());
    if (*arch == aot::Arch::X86_64) {
        if (profile_given) {
            auto prof_txt = ir_detail::read_source(profile_path);
            if (!prof_txt) return fail(std::format("silicon_profile.read_failed: {}", prof_txt.error()));
            auto tag = parse_silicon_profile_json(*prof_txt);
            if (!tag) return fail(tag.error());
            silicon_tag = *tag;
            cpu_mode = "profile";
        } else if ((cpu_given && cpu_s == "native") || (!want_portable && is_local_native_fmt)) {
            auto tag = probe_native_silicon_tag();
            if (!tag) {
                if (cpu_given && cpu_s == "native") return fail(tag.error());
                cpu_mode = "portable";
            } else {
                silicon_tag = *tag;
                cpu_mode = "native";
            }
        }
        if (!silicon_tag.empty()) {
            if (const size_t tpos = silicon_tag.rfind(":target="); tpos != std::string::npos) {
                silicon_target = silicon_tag.substr(tpos + 8);
            }
        }

        // v0.5.5: Under native/profile mode, attempt verified host specialization + AVX-512F loop widening
        // under pinned L0 @axiom digest; gracefully fall back to @silicon-only or baseline if a custom unit
        // constraint (e.g. tight WCET or legacy template) rejects the rewritten candidate.
        bool built_specialized = false;
        if (!silicon_target.empty() && lookup_silicon_target(silicon_target)) {
            if (auto raw_src = read_file(file); raw_src) {
                if (auto base_ir = load_jots_with_imports(file); base_ir) {
                    const Digest base_axiom = compute_axiom_digest(*base_ir);
                    auto try_candidate = [&](const SpecializeResult& sr) -> bool {
                        if (!sr.error.empty()) return false;
                        auto parsed = parse_jots(sr.text);
                        if (!parsed) return false;
                        auto resolved = resolve_imports(std::move(*parsed), file);
                        if (!resolved) return false;
                        if (compute_axiom_digest(*resolved) != base_axiom) return false;
                        Pipeline P0;
                        P0.path = file;
                        P0.ir = std::move(*resolved);
                        P0.canonical = format_jots(P0.ir);
                        P0.jotb = serialize_jotb(P0.ir);
                        P0.merkle = merkle_root(P0.ir);
                        P0.irc = verify_ir(P0.ir);
                        if (!P0.irc.ok) return false;
                        auto P_res = finish_pipeline(std::move(P0), file, false);
                        if (!P_res || !P_res->irc.ok || !P_res->cert.verified || !P_res->provenance_ok) return false;
                        const HybridRun H = run_hybrid(*P_res, copt);
                        if (!H.rep.verified) return false;
                        P = std::move(*P_res);
                        in = aot_input_x86(*P, true);
                        widened_loops = sr.widened_loops;
                        emitted_source_text = sr.text;
                        verify_line = std::format("verify_ir VERIFIED | {} VERIFIED ({} insts) | {} VERIFIED{}", kCertSchema, P->cert.inst_count,
                                                  hybrid_schema_tag(), H.hit ? " (proof cache hit)" : "");
                        return true;
                    };
                    const SpecializeResult sr_wide = specialize_source_for_target(*raw_src, silicon_target, true);
                    if (sr_wide.widened_loops > 0 && try_candidate(sr_wide)) {
                        built_specialized = true;
                    } else if (!emit_source.empty()) {
                        const SpecializeResult sr_sil = (sr_wide.widened_loops > 0)
                                                            ? specialize_source_for_target(*raw_src, silicon_target, false)
                                                            : sr_wide;
                        if (try_candidate(sr_sil)) built_specialized = true;
                    }
                }
            }
        }
        if (!built_specialized) {
            auto p = run_pipeline(file);
            if (!p) return fail(p.error());
            P = std::move(*p);
            if (!P->irc.ok) return fail("verify_ir rejected the IR: " + first_diag(P->irc.diagnostics));
            if (!P->cert.verified) return fail(std::format("Minimal TCB ({}) rejected the machine code: {}", kCertSchema, first_diag(P->cert.diagnostics)));
            if (!P->provenance_ok) return fail("the encoder's Silicon Provenance Map disagrees with the TCB's instruction boundaries");
            const HybridRun H = run_hybrid(*P, copt);
            if (!H.rep.verified) return fail(std::format("3-tier hybrid verifier ({}) verdict {}", hybrid_schema_tag(), H.rep.verdict()));
            in = aot_input_x86(*P, true);
            if (emit_source_given) emitted_source_text = P->canonical;
            verify_line = std::format("verify_ir VERIFIED | {} VERIFIED ({} insts) | {} VERIFIED{}", kCertSchema, P->cert.inst_count, hybrid_schema_tag(),
                                      H.hit ? " (proof cache hit)" : "");
        }
    } else {
        auto ir = load_jots_with_imports(file);
        if (!ir) {
            note_parse_error(ir.error(), file);
            return fail(std::format("parse error: {}", ir.error().str()));
        }
        arm_ir = std::move(*ir);
        arm_irc = verify_ir(arm_ir);
        if (!arm_irc.ok) note_ir_diagnostics(arm_ir, arm_irc.diagnostics, file);
        if (!arm_irc.ok) return fail("verify_ir rejected the IR: " + first_diag(arm_irc.diagnostics));
        if (arm_irc.contract.granted_caps != 0 && aot::is_exe(*fmt)) {
            return fail(std::format("aot.unsupported_format: '{}' is @cap.grant({}): --arch arm64 executables carry pure @cap.grant(none) units only "
                                    "(capability programs are x86-64 only)", arm_irc.contract.unit, cap_mask_text(arm_irc.contract.granted_caps)));
        }
        if (arm_irc.contract.granted_caps != 0) {
            return fail(std::format("aot.requires_pure_unit: '{}' is @cap.grant({}): standalone AOT artifacts carry pure @cap.grant(none) units only",
                                    arm_irc.contract.unit, cap_mask_text(arm_irc.contract.granted_caps)));
        }
        auto cu = compile_arm64_unit(arm_ir);
        if (!cu) return fail(cu.error());
        arm_u = std::move(*cu);
        arm_cert = verify_arm64_unit(*arm_u, merkle_root(arm_ir));
        if (!arm_cert.verified || !arm_cert.diagnostics.empty()) {
            return fail(std::format("ARM64 Minimal TCB rejected the machine code: {}", first_diag(arm_cert.diagnostics)));
        }
        in = aot_input_arm64(arm_ir, arm_irc, *arm_u, arm_cert);
        verify_line = std::format("verify_ir VERIFIED | ARM64 Minimal TCB {} VERIFIED ({} insts, {}, frame {} B, {} function(s){})", arm64_cert_schema(arm_cert),
                                  arm_cert.inst_count, arm_u->lowering, arm_cert.frame_bytes, arm_cert.fn_count,
                                  arm_cert.rt.wcet_budget != 0 ? std::format(", wcet {} / {} cycles", arm_cert.wcet_upper_cycles, arm_cert.rt.wcet_budget)
                                                               : std::string());
    }

    // ---- emit (in memory) -> write every artifact or none ----------------------------------------
    if (!silicon_tag.empty()) {
        in.silicon_profile = silicon_tag;
    } else if (profile_given) {
        auto prof_txt = ir_detail::read_source(profile_path);
        if (!prof_txt) return fail(std::format("silicon_profile.read_failed: {}", prof_txt.error()));
        auto tag = parse_silicon_profile_json(*prof_txt);
        if (!tag) return fail(tag.error());
        in.silicon_profile = *tag;
    } else if (cpu_given && cpu_s == "native") {
        auto tag = probe_native_silicon_tag();
        if (!tag) return fail(tag.error());
        in.silicon_profile = *tag;
    }
    if (max_io_mb) in.exe_max_io_bytes = *max_io_mb ? (*max_io_mb << 20) : UINT64_MAX;
    if (max_io_ops) in.exe_max_io_ops = *max_io_ops ? *max_io_ops : UINT64_MAX;
    if (max_alloc_mb) in.exe_max_alloc_bytes = *max_alloc_mb ? (*max_alloc_mb << 20) : UINT64_MAX;
    in.exe_policy = policy;
    std::string policy_text;
    if (!policy.sandbox_root.empty()) policy_text += std::format(" sandbox={}", policy.sandbox_root);
    if (policy.net_loopback_only) policy_text += " net=loopback";
    if (policy.env_allow) {
        policy_text += " env=";
        for (const std::string& name : *policy.env_allow) policy_text += (policy_text.ends_with('=') ? "" : ",") + name;
    }
    if (policy.max_parallel_threads) policy_text += std::format(" threads<={}", policy.max_parallel_threads);
    if (!policy_text.empty()) policy_text.erase(0, 1);
    auto bin = aot::emit_binary(in, *fmt);
    if (!bin) return fail(bin.error());
    std::vector<std::pair<std::filesystem::path, std::string>> files;
    files.emplace_back(out, std::string(bin->bytes.begin(), bin->bytes.end()));
    if (h_given) {
        auto h = aot::emit_c_header(in);
        if (!h) return fail(h.error());
        files.emplace_back(c_header, std::move(*h));
    }
    if (rs_given) {
        auto r = aot::emit_rust_ffi(in);
        if (!r) return fail(r.error());
        files.emplace_back(rs, std::move(*r));
    }
    if (emit_source_given) {
        if (emitted_source_text.empty()) {
            auto raw_src = read_file(file);
            if (!raw_src) return fail(raw_src.error());
            emitted_source_text = *raw_src;
        }
        files.emplace_back(emit_source, emitted_source_text);
    }
    std::string map_path;  // Phase 4.7C: the non-executable PC-to-line sidecar (never inside the PE / ELF image)
    size_t map_rows = 0;
    if (emit_map) {
        if (!P) return fail("--emit-map: the .jotmap table is built from the x86-64 provenance map (--arch x86_64)");
        std::vector<FunctionSpan> spans = P->fn_spans;
        if (spans.empty()) spans.push_back(FunctionSpan{P->kernel.unit_name, 0, uint32_t(P->kernel.code.size())});
        const aot::JotMap m = aot::jotmap_from(P->kernel.unit_name, P->cert.sha256_code, P->kernel.provenance, P->kernel.src_files, spans, file);
        const std::vector<uint8_t> img = aot::encode_jotmap(m);
        map_path = out + ".jotmap";
        map_rows = m.rows.size();
        files.emplace_back(map_path, std::string(img.begin(), img.end()));
    }
    if (auto w = write_files_atomically(files, aot::is_exe(*fmt)); !w) return fail(w.error());

    const std::string cert_digest = to_hex(in.cert_digest), ir_root = to_hex(in.ir_root), granted = cap_mask_text(in.contract.granted_caps);
    if (json) {
        JArr exports;
        for (const std::string& e : bin->exports) exports.add(jstr(e));
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.build/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(in.unit_name))
                                  .add("arch", jstr(aot::arch_name(*arch)))
                                  .add("format", jstr(aot::format_name(*fmt)))
                                  .add("output", jstr(out))
                                  .add("bytes", jnum(uint64_t(bin->bytes.size())))
                                  .add("text_bytes", jnum(uint64_t(bin->text_bytes)))
                                  .add("rodata_bytes", jnum(uint64_t(bin->rodata_bytes)))
                                  .add("cert_bytes", jnum(uint64_t(bin->cert_bytes)))
                                  .add("granted_caps", jstr(granted))
                                  .add("policy", policy_text.empty() ? std::string("null") : jstr(policy_text))
                                  .add("symbol", jstr(bin->symbol_name))
                                  .add("exports", exports.str())
                                  .add("cert_schema", jstr(in.cert_schema))
                                  .add("hybrid_schema", in.hybrid_schema.empty() ? std::string("null") : jstr(in.hybrid_schema))
                                  .add("cert_digest", jstr(cert_digest))
                                  .add("ir_root", jstr(ir_root))
                                  .add("sha256_code", jstr(to_hex(in.sha256_code)))
                                  .add("code_bytes", jnum(uint64_t(in.code.size())))
                                  .add("c_header", h_given ? jstr(c_header) : std::string("null"))
                                  .add("rust_ffi", rs_given ? jstr(rs) : std::string("null"))
                                  .add("jotmap", emit_map ? jstr(map_path) : std::string("null"))
                                  .add("emit_source", emit_source_given ? jstr(emit_source) : std::string("null"))
                                  .add("cpu_mode", jstr(cpu_mode))
                                  .add("silicon_target", silicon_target.empty() ? std::string("null") : jstr(silicon_target))
                                  .add("widened_loops", jnum(uint64_t(widened_loops)))
                                  .add("silicon_profile", in.silicon_profile.empty() ? std::string("null") : jstr(in.silicon_profile))
                                  .add("result", jstr("BUILT"))
                                  .str());
        return 0;
    }
    jot_io::println("  [verify]    {}", verify_line);
    jot_io::println("  [emit]      {} {} -> {}  ({} B: text {} B, rodata {} B, provenance {} B; verified body {} B)", aot::format_name(*fmt),
                    aot::arch_name(*arch), out, bin->bytes.size(), bin->text_bytes, bin->rodata_bytes, bin->cert_bytes, in.code.size());
    std::string ex;
    for (const std::string& e : bin->exports) ex += (ex.empty() ? "" : ", ") + e;
    if (!ex.empty()) jot_io::println("  [exports]   {}", ex);
    jot_io::println("  [caps]      @cap.grant({})", granted);
    if (!policy_text.empty()) jot_io::println("  [policy]    {}", policy_text);
    if (!in.silicon_profile.empty()) {
        jot_io::println("  [silicon]   {} (mode={}, widened_loops={})", in.silicon_profile, cpu_mode, widened_loops);
    }
    jot_io::println("  [cert]      {}  cert_digest = {}", in.cert_schema, cert_digest);
    jot_io::println("  [ir_root]   {}", ir_root);
    if (h_given) jot_io::println("  [c_header]  {}  ({} B, C23 / C++23)", c_header, files[1].second.size());
    if (rs_given) jot_io::println("  [rust_ffi]  {}  ({} B, unsafe extern \"C\")", rs, files[h_given ? 2 : 1].second.size());
    if (emit_map) jot_io::println("  [jotmap]    {}  ({} B, {} rows, JOT-MAP/1 sidecar: non-executable, outside the image)", map_path, files.back().second.size(), map_rows);
    jot_io::println("");
    jot_io::println("RESULT: BUILT  {} ({})", out, bin->symbol_name);
    return 0;
}

// ---- Phase 4.4: built-in host functions `jot run --ffi SLOT=NAME` can register for cap.ffi_call ---------------------
namespace run_ffi {
inline uint64_t fn_add_u64(uint64_t a, uint64_t b, uint64_t, uint64_t) { return a + b; }
inline uint64_t fn_fnv1a64(uint64_t buf, uint64_t len, uint64_t, uint64_t) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(buf));
    for (uint64_t i = 0; i < len; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
inline uint64_t fn_fill_u8(uint64_t buf, uint64_t len, uint64_t v, uint64_t) {
    if (len) std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(buf)), int(v & 0xff), size_t(len));
    return len;
}
// add_u64(a, b) | fnv1a64(ReadBuf a0 [len a1]) | fill_u8(WriteBuf a0 [len a1], byte a2)
inline std::optional<FfiSlot> builtin(std::string_view name) {
    FfiSlot f;
    f.name = std::string(name);
    if (name == "add_u64") {
        f.fn = &fn_add_u64;
    } else if (name == "fnv1a64") {
        f.fn = &fn_fnv1a64;
        f.args[0] = FfiArgPolicy{FfiArgKind::ReadBuf, 1};
    } else if (name == "fill_u8") {
        f.fn = &fn_fill_u8;
        f.args[0] = FfiArgPolicy{FfiArgKind::WriteBuf, 1};
    } else {
        return std::nullopt;
    }
    return f;
}
}  // namespace run_ffi

// ---- Phase 4.7C (PHASE_4_7_SPEC section C6): fault PC attribution for `jot run` -------------------------------------------
// While the verified unit runs, a vectored exception handler (Windows) / SA_SIGINFO handler (Linux) names the source of any
// unexpected fault whose RIP lies inside the unit's code: `<unit>:<fn> (<file>:<line>)` from the .jotmap table of its
// provenance. It only reports -- the fault then takes its previous course (the handler continues the search / restores the
// previous disposition) -- and it touches nothing the verifiers bound. The message is formatted before the call; the
// handler only looks it up and writes it (no allocation).
namespace run_fault {
// Phase 4.7.5: one Guard at a time (a nested or concurrent one stays inert); the handler reads only what an armed Guard
// published, and prints the faulting offset itself (pc = rip - base), formatted without allocation.
struct Span {
    uint32_t from = 0, to = 0;  // [from, to) code offsets
    std::string text;           // "jot run: fault in verified code at <unit>:<fn> (<file>:<line>) pc=0x" (the handler adds the pc)
};
inline std::vector<Span> g_spans;
inline uintptr_t g_base = 0;
inline size_t g_size = 0;
inline std::atomic<bool> g_armed{false};
inline std::atomic<bool> g_owned{false};  // a Guard holds the globals
inline void report(uintptr_t rip) noexcept {
    if (!g_armed.load(std::memory_order_acquire) || rip < g_base || rip - g_base >= g_size) return;
    const uint32_t off = uint32_t(rip - g_base);
    for (const Span& s : g_spans) {
        if (off < s.from || off >= s.to) continue;
        char hex[16];  // at least 4 digits, then '\n'
        size_t n = 0;
        for (int sh = 28; sh >= 0; sh -= 4) {
            const uint32_t d = (off >> sh) & 15u;
            if (n == 0 && d == 0 && sh >= 16) continue;
            hex[n++] = "0123456789abcdef"[d];
        }
        hex[n++] = '\n';
#ifdef _WIN32
        const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
        DWORD w = 0;
        WriteFile(err, s.text.data(), DWORD(s.text.size()), &w, nullptr);
        WriteFile(err, hex, DWORD(n), &w, nullptr);
#else
        ssize_t w = ::write(2, s.text.data(), s.text.size());
        w = ::write(2, hex, n);
        (void)w;
#endif
        return;
    }
}
#ifdef _WIN32
inline LONG CALLBACK veh(EXCEPTION_POINTERS* e) {
    switch (e->ExceptionRecord->ExceptionCode) {
        case EXCEPTION_ACCESS_VIOLATION:
        case EXCEPTION_ILLEGAL_INSTRUCTION:
        case EXCEPTION_PRIV_INSTRUCTION:
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_INT_OVERFLOW:
        case EXCEPTION_DATATYPE_MISALIGNMENT:
        case EXCEPTION_IN_PAGE_ERROR: report(uintptr_t(e->ContextRecord->Rip)); break;
        default: break;  // EXCEPTION_STACK_OVERFLOW: no call on the exhausted stack; the default handling reports it
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#elif defined(__x86_64__)
inline constexpr int kSignals[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE};
inline struct sigaction g_old[4];
inline void on_signal(int sig, siginfo_t* info, void* uc) {
    report(uintptr_t(static_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RIP]));
    for (size_t i = 0; i < 4; ++i) {
        if (kSignals[i] != sig) continue;
        sigaction(sig, &g_old[i], nullptr);  // a fault re-executes its instruction under the old disposition
        if (info == nullptr || info->si_code <= 0) raise(sig);  // a sent signal does not come back by itself: pending until return
    }
}
#endif
// Armed for the lifetime of the object: the code at [base, base + size) is described by `m`.
class Guard {
public:
    Guard(const void* base, size_t size, const aot::JotMap& m) {
        bool idle = false;
        if (!g_owned.compare_exchange_strong(idle, true, std::memory_order_acq_rel)) return;  // another Guard is armed
        owner_ = true;
        g_armed.store(false, std::memory_order_release);
        g_spans.clear();
        for (size_t i = 0; i < m.rows.size(); ++i) {
            const uint32_t to = i + 1 < m.rows.size() ? m.rows[i + 1].pc : uint32_t(size);
            const std::string where = m.describe(m.rows[i].pc);
            if (where.empty()) continue;
            g_spans.push_back(Span{m.rows[i].pc, to, std::format("jot run: fault in verified code at {} pc=0x", where)});
        }
        if (g_spans.empty()) g_spans.push_back(Span{0, uint32_t(size), std::format("jot run: fault in verified code at {} pc=0x", m.unit)});
        g_base = uintptr_t(base);
        g_size = size;
#ifdef _WIN32
        h_ = AddVectoredExceptionHandler(1, veh);
#elif defined(__x86_64__)
        struct sigaction sa {};
        sa.sa_sigaction = on_signal;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        alt_.resize(64 * 1024);
        stack_t st{};
        st.ss_sp = alt_.data();
        st.ss_size = alt_.size();
        alt_ok_ = sigaltstack(&st, &old_alt_) == 0;
        for (size_t i = 0; i < 4; ++i) sigaction(kSignals[i], &sa, &g_old[i]);
#endif
        g_armed.store(true, std::memory_order_release);
    }
    ~Guard() {
        if (!owner_) return;
        g_armed.store(false, std::memory_order_release);
#ifdef _WIN32
        if (h_ != nullptr) RemoveVectoredExceptionHandler(h_);
#elif defined(__x86_64__)
        for (size_t i = 0; i < 4; ++i) {  // only a disposition that is still ours: a handler installed since then stays
            struct sigaction now {};
            if (sigaction(kSignals[i], nullptr, &now) == 0 && (now.sa_flags & SA_SIGINFO) != 0 && now.sa_sigaction == on_signal) {
                sigaction(kSignals[i], &g_old[i], nullptr);
            }
        }
        if (alt_ok_) sigaltstack(&old_alt_, nullptr);
#endif
        g_owned.store(false, std::memory_order_release);
    }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

private:
    bool owner_ = false;
#ifdef _WIN32
    PVOID h_ = nullptr;
#elif defined(__x86_64__)
    std::vector<char> alt_;
    stack_t old_alt_{};
    bool alt_ok_ = false;
#endif
};
}  // namespace run_fault

int cmd_run(const std::vector<std::string>& args_in, bool json, const CacheOptions& copt) {
    // Phase 4.7C (PHASE_4_7_SPEC section C6): --record <trace.jotlog> writes a JOT-TRACE/1 log of every capability call;
    // --replay <trace.jotlog> [<file.jots>] re-runs the recorded command line with no operating-system side effect, every gate
    // call answered from the log, and checks that the run ends bit-identically.
    std::string record_path, replay_path;
    std::vector<std::string> args;
    for (size_t i = 0; i < args_in.size(); ++i) {
        if ((args_in[i] == "--record" || args_in[i] == "--replay") && i > 0) {
            if (i + 1 >= args_in.size() || !record_path.empty() || !replay_path.empty()) {
                jot_io::println(stderr, "jot run: {} needs a log path (and --record / --replay exclude each other)", args_in[i]);
                return 1;
            }
            std::string& dst = args_in[i] == "--record" ? record_path : replay_path;
            dst = args_in[i + 1];
            ++i;
            continue;
        }
        args.push_back(args_in[i]);
    }
    std::optional<CapTrace> trace;
    if (!replay_path.empty()) {
        std::ifstream lf(replay_path, std::ios::binary);
        if (!lf) {
            jot_io::println(stderr, "jot run: --replay: cannot read '{}'", replay_path);
            return 1;
        }
        const std::string img((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        auto t = cap_trace_parse(img);
        if (!t || t->cli_args.empty()) {
            jot_io::println(stderr, "jot run: --replay '{}': {}", replay_path, t ? std::string("no recorded command line") : t.error());
            return 1;
        }
        if (args.size() > 2 || (args.size() == 2 && args[1].starts_with("--"))) {
            jot_io::println(stderr, "jot run: --replay re-runs the recorded command line; only the unit path may be given");
            return 1;
        }
        std::vector<std::string> again{args[0]};
        again.insert(again.end(), t->cli_args.begin(), t->cli_args.end());
        if (args.size() == 2) again[1] = args[1];  // the unit at another path (its merkle root must match)
        args = std::move(again);
        trace = std::move(*t);
    } else if (!record_path.empty()) {
        trace.emplace();
    }
    std::vector<std::string> recorded_rest;  // the command line after the unit path, as recorded
    std::string file, sandbox, relpath, allow_csv, stdin_file;
    bool allow_given = false, have_file = false;
    uint64_t timeout_ms = 0;
    std::vector<std::string> cli;
    std::map<std::string, std::string> sets;  // --set NAME=VALUE scalar overrides
    // Phase 4.4 host policy knobs (0 / unset: the CapPolicy default)
    std::map<std::string, std::string> envs;  // --env K=V
    std::vector<std::string> env_pass;        // --env-pass NAME (read from the live environment)
    std::optional<uint64_t> max_io_mb, max_io_ops, max_alloc_mb, max_threads;
    std::vector<std::pair<uint64_t, FfiSlot>> ffis;  // --ffi SLOT=NAME
    bool trace_lines = false;                        // v0.4.9 (L-3): --trace-lines source-line provenance trace
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::optional<std::string> {
            if (i + 1 >= args.size()) return std::nullopt;
            return args[++i];
        };
        if (a == "--trace-lines") {
            trace_lines = true;
            continue;
        }
        if (a == "--sandbox" || a == "--timeout-ms" || a == "--allow" || a == "--file" || a == "--arg" || a == "--set" || a == "--stdin-file" ||
            a == "--env" || a == "--env-pass" || a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb" || a == "--ffi" ||
            a == "--max-parallel-threads") {
            auto v = next();
            if (!v) {
                jot_io::println(stderr, "jot run: {} needs a value", a);
                return 1;
            }
            recorded_rest.push_back(a);
            recorded_rest.push_back(*v);
            if (a == "--sandbox") sandbox = *v;
            else if (a == "--stdin-file") stdin_file = *v;
            else if (a == "--env-pass") env_pass.push_back(*v);
            else if (a == "--env") {
                const size_t eq = v->find('=');
                if (eq == std::string::npos || eq == 0) {
                    jot_io::println(stderr, "jot run: --env expects NAME=VALUE");
                    return 1;
                }
                envs[v->substr(0, eq)] = v->substr(eq + 1);
            } else if (a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb") {
                auto t = tcb_detail::parse_uint(*v);
                if (!t || (a != "--max-io-ops" && *t > (1ULL << 20))) {
                    jot_io::println(stderr, "jot run: {} expects a decimal integer{}", a, a == "--max-io-ops" ? "" : " (MiB, 0..1048576)");
                    return 1;
                }
                (a == "--max-io-mb" ? max_io_mb : a == "--max-io-ops" ? max_io_ops : max_alloc_mb) = *t;
            } else if (a == "--max-parallel-threads") {
                max_threads = tcb_detail::parse_uint(*v);
                if (!max_threads || *max_threads < 1 || *max_threads > kParallelMaxThreads) {
                    jot_io::println(stderr, "jot run: --max-parallel-threads expects a value from 1 to {}", kParallelMaxThreads);
                    return 1;
                }
            } else if (a == "--ffi") {
                const size_t eq = v->find('=');
                const auto slot = eq == std::string::npos ? std::nullopt : tcb_detail::parse_uint(std::string_view(*v).substr(0, eq));
                const auto fn = eq == std::string::npos ? std::nullopt : run_ffi::builtin(std::string_view(*v).substr(eq + 1));
                if (!slot || *slot >= kFfiSlots || !fn) {
                    jot_io::println(stderr, "jot run: --ffi expects SLOT=NAME (SLOT 0..63, NAME one of add_u64, fnv1a64, fill_u8)");
                    return 1;
                }
                ffis.emplace_back(*slot, *fn);
            }
            else if (a == "--allow") allow_csv = *v, allow_given = true;
            else if (a == "--file") relpath = *v, have_file = true;
            else if (a == "--arg") cli.push_back(*v);
            else if (a == "--set") {
                const size_t eq = v->find('=');
                if (eq == std::string::npos || eq == 0) {
                    jot_io::println(stderr, "jot run: --set expects NAME=VALUE");
                    return 1;
                }
                sets[v->substr(0, eq)] = v->substr(eq + 1);
            } else {
                auto t = tcb_detail::parse_uint(*v);
                if (!t) {
                    jot_io::println(stderr, "jot run: --timeout-ms expects a decimal integer");
                    return 1;
                }
                timeout_ms = *t;
            }
        } else if (!a.starts_with("--") && file.empty()) {
            file = a;
        } else {
            jot_io::println(stderr, "jot run: unknown option '{}'", a);
            print_usage(stderr);
            return 1;
        }
    }
    if (file.empty()) {
        print_usage(stderr);
        return 1;
    }
    const auto allowed = parse_allow_csv(allow_csv);
    if (!allowed || (allow_given && allow_csv.empty())) {
        jot_io::println(stderr, "jot run: --allow '{}': {} (expected 'none' or distinct tokens of stdio, fs_read, fs_write, clock, args, watchdog, env, alloc, net, parallel, ffi, random, tty)",
                        allow_csv, allowed ? std::string("empty capability list") : allowed.error());
        return 1;
    }
    auto out = [&](std::string_view s) {
        if (!json) jot_io::println("{}", s);
    };
    auto fail_json = [&](int code, std::string_view stage, const std::string& err) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.run/1"))
                                      .add("file", jstr(file))
                                      .add("stage", jstr(stage))
                                      .add("error", jstr(err))
                                      .add("exit_code", jnum(code))
                                      .add("result", jstr("FAILED"))
                                      .str());
        } else {
            jot_io::println("  {}: {}", stage, err);
            jot_io::println("RESULT: FAILED ({})", stage);
        }
        return code;
    };
    if (!record_path.empty()) {
        // the log is written after the run: it must never replace an input of the run (the unit, an @import, the stdin file)
        namespace fs = std::filesystem;
        std::vector<fs::path> inputs;
        if (!load_jots_with_imports(file, &inputs)) inputs.clear();  // the pipeline below reports why
        inputs.emplace_back(file);
        if (!stdin_file.empty()) inputs.emplace_back(stdin_file);
        for (const auto& f : inputs) {
            if (paths_alias(record_path, f)) return fail_json(1, "record", std::format("the log '{}' would overwrite the input '{}'", record_path, f.string()));
        }
    }
    out(std::format("jot run {}", file));
    // ---- 1..4: parse, verify IR, compile, certify (JOT-CERT/6) -----------------------------------------------------
    auto P = run_pipeline(file);
    if (!P) return fail_json(2, "pipeline", P.error());
    if (trace && trace->replay && trace->merkle_root != P->merkle) {
        return fail_json(2, "replay", std::format("the unit's IR merkle root {} is not the recorded {}", to_hex(P->merkle), to_hex(trace->merkle_root)));
    }
    if (trace && !trace->replay) {
        trace->merkle_root = P->merkle;
        trace->cli_args = {file};
        trace->cli_args.insert(trace->cli_args.end(), recorded_rest.begin(), recorded_rest.end());
    }
    if (!P->ok()) {
        std::string why;
        for (const auto& d : P->irc.diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        for (const auto& d : P->cert.diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        return fail_json(2, "tcb", why.empty() ? std::string("REJECTED") : why);
    }
    const IrContract& c = P->irc.contract;
    if ((c.granted_caps & kFreestandingCapsMask) != 0) {
        return fail_json(2, "freestanding", std::format("cap.policy_denied: '{}' is @cap.grant({}): {} exist(s) in a bare-metal image only "
                                                        "(jot build --format elf-kernel)", c.unit, cap_mask_text(c.granted_caps),
                                                        cap_mask_text(c.granted_caps & kFreestandingCapsMask)));
    }
    out(std::format("  [tcb]       VERIFIED  {}  cert {}..  code={} B  @cap.grant({})", kCertSchema, to_hex(P->cert.cert_digest).substr(0, 16),
                    P->cert.code_size, cap_mask_text(c.granted_caps)));
    // ---- 5: 3-tier hybrid verification (JOT-HYBRID/8), served by the proof cache when possible ---------------------
    const HybridRun H = run_hybrid(*P, copt);
    if (!H.rep.verified) {
        std::string why;
        for (const TierReport* t : {&H.rep.tier1, &H.rep.tier2, &H.rep.tier3}) {
            for (const auto& d : t->diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        }
        return fail_json(2, "hybrid", why.empty() ? std::string("REJECTED") : why);
    }
    out(std::format("  [hybrid]    VERIFIED  {}  tiers 1/2/3 {:.1f} / {:.1f} / {:.1f} us{}", kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')),
                    H.rep.tier1.elapsed_us, H.rep.tier2.elapsed_us, H.rep.tier3.elapsed_us,
                    H.cache_enabled ? (H.hit ? "  (proof cache HIT)" : "  (proof cache MISS, stored)") : "  (cache disabled)"));
    // ---- 6: W^X RX load (zero-trust re-verification, sealed dispatch slot) -----------------------------------------
    auto u = load_verified(*P);
    if (!u) return fail_json(2, "load", u.error());
    out(std::format("  [load]      W^X RW -> RX{}", P->cert.uses_cap_gate ? std::format(", dispatch slot 0x{:04x} sealed read-only", P->cert.cap_slot_offset)
                                                                          : std::string()));
    // ---- arguments: --file -> the first read-only u8 region sized by a u64 parameter (the sandbox-relative path);
    //      other extents and scalars take defaults (--set NAME=VALUE overrides a scalar) ----------------------------
    const size_t np = c.params.size();
    std::vector<uint64_t> sval(np, 0);
    std::vector<bool> sset(np, false);
    auto pidx = [&](std::string_view name) -> int {
        for (size_t i = 0; i < np; ++i) {
            if (c.params[i].name == name) return int(i);
        }
        return -1;
    };
    int path_region = -1;
    if (have_file) {
        for (size_t i = 0; i < np && path_region < 0; ++i) {
            const auto& p = c.params[i];
            const int li = pidx(tcb_detail::trim(p.len_expr));
            if (p.is_region && !p.is_mut && p.elem_size == 1 && li >= 0 && !c.params[size_t(li)].is_region) {
                path_region = int(i);
                sval[size_t(li)] = relpath.size();
                sset[size_t(li)] = true;
            }
        }
        if (path_region < 0) return fail_json(1, "arguments", "--file: the unit has no read-only u8 region sized by a u64 parameter");
    }
    for (const auto& [name, v] : sets) {
        const int i = pidx(name);
        if (i < 0 || c.params[size_t(i)].is_region) return fail_json(1, "arguments", std::format("--set {}: no scalar parameter of that name", name));
        const std::string& t = c.params[size_t(i)].type_text;
        uint64_t bits = 0;
        if (t == "f64" || t == "f32") {
            char* end = nullptr;
            const double d = v.empty() ? 0.0 : std::strtod(v.c_str(), &end);
            if (v.empty() || !end || end == v.c_str() || *end != '\0') {
                return fail_json(1, "arguments", std::format("--set {}={}: not a number", name, v));
            }
            bits = t == "f64" ? std::bit_cast<uint64_t>(d) : uint64_t(std::bit_cast<uint32_t>(float(d)));
        } else if (t == "bool") {
            // Phase 4.4.5: exactly true / false / 1 / 0 (anything else was silently false)
            if (v != "true" && v != "false" && v != "1" && v != "0") {
                return fail_json(1, "arguments", std::format("--set {}={}: bool expects true, false, 1 or 0", name, v));
            }
            bits = v == "true" || v == "1";
        } else {
            // Phase 4.4.5: the value must fit the declared integer width (u8..u64 / i8..i64), all 20 u64 digits accepted
            const bool sgn = t.starts_with("i");
            unsigned width = 64;
            if ((t.starts_with("u") || sgn) && t.size() > 1 && std::all_of(t.begin() + 1, t.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
                width = unsigned(std::stoul(t.substr(1)));
                if (width != 8 && width != 16 && width != 32 && width != 64) width = 64;
            }
            const uint64_t umax = width == 64 ? UINT64_MAX : (uint64_t(1) << width) - 1;
            const uint64_t smag = uint64_t(1) << (width - 1);  // |min| of the signed type; max is smag - 1
            const bool neg = !v.empty() && v[0] == '-';
            if (neg && !sgn) return fail_json(1, "arguments", std::format("--set {}={}: {} is unsigned", name, v, t));
            const std::string_view digits = neg ? std::string_view(v).substr(1) : std::string_view(v);
            const bool plain = !digits.empty() && std::all_of(digits.begin(), digits.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
            auto m = v == "u64_max" ? std::optional<uint64_t>(UINT64_MAX) : plain ? tcb_detail::parse_u64_literal(digits) : std::nullopt;
            if (!m) return fail_json(1, "arguments", std::format("--set {}={}: not an integer", name, v));
            if (neg ? *m > smag : *m > (sgn ? smag - 1 : umax)) {
                return fail_json(1, "arguments", std::format("--set {}={}: out of range for {}", name, v, t));
            }
            bits = neg ? uint64_t(0) - *m : *m;  // two's complement of the magnitude (the type's minimum included)
        }
        sval[size_t(i)] = bits;
        sset[size_t(i)] = true;
    }
    // defaults: the dimension of a read-only data region 1024, the capacity of a written buffer 4096, other u64 64,
    // f64 1e-12, f32 1e-6, signed / bool 0
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (!p.is_region) continue;
        const int li = pidx(tcb_detail::trim(p.len_expr));
        if (li < 0 || sset[size_t(li)]) continue;
        sval[size_t(li)] = p.is_mut ? 4096 : 1024;
        sset[size_t(li)] = true;
    }
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (p.is_region || sset[i]) continue;
        const std::string& t = p.type_text;
        sval[i] = t == "f64" ? std::bit_cast<uint64_t>(1e-12) : t == "f32" ? uint64_t(std::bit_cast<uint32_t>(1e-6f)) : t == "u64" ? 64u : 0u;
    }
    std::vector<RunBuf> bufs(np);
    std::vector<GenericArg> gargs;
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (!p.is_region) {
            const std::string& t = p.type_text;
            gargs.push_back(t == "f64"   ? GenericArg::f64(std::bit_cast<double>(sval[i]))
                            : t == "f32" ? GenericArg::f32(std::bit_cast<float>(uint32_t(sval[i])))
                            : t == "bool" ? GenericArg::boolean(sval[i] != 0)
                            : (!t.empty() && t[0] == 'i') ? GenericArg::i64(int64_t(sval[i]))
                                                          : GenericArg::u64(sval[i]));
            continue;
        }
        const std::string le(tcb_detail::trim(p.len_expr));
        uint64_t count = 0;
        if (const int li = pidx(le); li >= 0) count = sval[size_t(li)];
        else if (auto k = tcb_detail::parse_uint(le)) count = *k;
        else return fail_json(1, "arguments", std::format("region {}: extent '{}' is neither a literal nor a parameter", p.name, le));
        if (count > (uint64_t(64) << 20) / std::max<size_t>(1, p.elem_size)) return fail_json(1, "arguments", std::format("region {}: {} elements is too large", p.name, count));
        bufs[i].alloc(size_t(count) * p.elem_size);
        uint8_t* b = bufs[i].p;
        if (int(i) == path_region) {
            std::memcpy(b, relpath.data(), relpath.size());
        } else if (!p.is_mut) {
            for (size_t k = 0; k < count; ++k) {
                if (p.elem_type == "f64") {
                    const double v = 1.0 + 0.5 * double(k);
                    std::memcpy(b + 8 * k, &v, 8);
                } else if (p.elem_type == "f32") {
                    const float v = 1.0f + 0.5f * float(k % 4096);
                    std::memcpy(b + 4 * k, &v, 4);
                } else if (p.elem_type == "u8" || p.elem_type == "i8") {
                    b[k] = uint8_t('a' + k % 26);
                } else if (p.elem_size == 8) {
                    const uint64_t v = k;
                    std::memcpy(b + 8 * k, &v, 8);
                }
            }
        }
        gargs.push_back(GenericArg::region_bytes(b, p.elem_size, size_t(count), p.is_mut, std::max<uint32_t>(64, p.req_align)));
    }
    CapPolicy pol;
    pol.allowed_caps = *allowed;
    if (!sandbox.empty()) pol.fs_sandbox_root = sandbox;
    pol.capture_stdio = true;
    pol.cli_args = cli;
    pol.env_overrides = envs;
    pol.env_allowlist = env_pass;
    if (max_io_mb) pol.max_io_bytes = *max_io_mb ? (*max_io_mb << 20) : UINT64_MAX;
    if (max_io_ops) pol.max_io_ops = *max_io_ops ? *max_io_ops : UINT64_MAX;
    if (max_alloc_mb) pol.max_alloc_bytes = *max_alloc_mb ? (*max_alloc_mb << 20) : UINT64_MAX;
    if (max_threads) pol.max_parallel_threads = uint32_t(*max_threads);
    for (const auto& [slot, f] : ffis) pol.ffi_table[size_t(slot)] = f;
    if (trace) pol.trace = &*trace;  // Phase 4.7C
    if (!stdin_file.empty() && !(trace && trace->replay)) {  // a replay answers cap.stdio_read from the log
        // Phase 4.4.5: a regular file of at most 64 MiB (no FIFO / device / directory that blocks or never ends), read
        // completely (a read error is reported, never a silently truncated stdin)
        constexpr uintmax_t kStdinFileMax = uintmax_t(64) << 20;
        std::error_code fec;
        if (!std::filesystem::is_regular_file(stdin_file, fec) || fec) {
            return fail_json(1, "--stdin-file", std::format("'{}' is not a regular file", stdin_file));
        }
        const uintmax_t fsz = std::filesystem::file_size(stdin_file, fec);
        if (fec || fsz > kStdinFileMax) {
            return fail_json(1, "--stdin-file", std::format("'{}' exceeds the 64 MiB limit or has no size", stdin_file));
        }
        std::ifstream sf(stdin_file, std::ios::binary);
        if (!sf) return fail_json(1, "--stdin-file", std::format("cannot read '{}'", stdin_file));
        pol.stdin_data.assign(std::istreambuf_iterator<char>(sf), std::istreambuf_iterator<char>());
        if (sf.bad() || pol.stdin_data.size() > kStdinFileMax) {
            return fail_json(1, "--stdin-file", std::format("read error on '{}'", stdin_file));
        }
    }
    WatchdogConfig wc;
    wc.deadline_ms = trace && trace->replay ? 0 : timeout_ms;  // a replay trips the watchdog where the recording did
    std::string argline;
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        argline += argline.empty() ? "" : ", ";
        if (p.is_region) argline += std::format("{}[{}]{}", p.name, gargs[i].count, int(i) == path_region ? std::format("=\"{}\"", relpath) : "");
        else if (p.type_text == "f64") argline += std::format("{}={}", p.name, std::bit_cast<double>(sval[i]));
        else argline += std::format("{}={}", p.name, sval[i]);
    }
    out(std::format("  [policy]    --allow {}{}{}  (effective caps = granted & allowed = {})", allow_given ? cap_mask_text(*allowed) : std::string("(none given)"),
                    sandbox.empty() ? std::string() : "  --sandbox " + sandbox, timeout_ms ? std::format("  --timeout-ms {}", timeout_ms) : std::string(),
                    cap_mask_text(c.granted_caps & *allowed)));
    if (const uint32_t loose = c.granted_caps & *allowed & kUnconfinableCapsMask; loose != 0) {  // Phase 4.10C
        out(std::format("  [policy]    {}: a child process or loaded library is not confined by --sandbox", cap_mask_text(loose)));
    }
    out(std::format("  [args]      {}", argline));
    // ---- 7: supervised execution (Phase 4.7C: under the fault-attribution guard) ------------------------------------
    std::vector<FunctionSpan> fspans = P->fn_spans;
    if (fspans.empty()) fspans.push_back(FunctionSpan{P->kernel.unit_name, 0, uint32_t(P->kernel.code.size())});
    const aot::JotMap fmap = aot::jotmap_from(P->kernel.unit_name, P->cert.sha256_code, P->kernel.provenance, P->kernel.src_files, fspans, file);
    std::optional<run_fault::Guard> fault_guard;
    fault_guard.emplace(u->address(), u->size(), fmap);
    auto r = ffi_call_wave_supervised(*u, c, gargs, pol, wc);
    fault_guard.reset();
    if (!r) return fail_json(5, "supervised call refused", r.error());
    const std::string& rt = c.ret_type;
    std::string result;
    const bool u64_fail = (rt == "u64" || rt == "i64") && r->value.gpr_bits == UINT64_MAX;
    if (rt == "f64") result = std::format("{}", std::bit_cast<double>(r->value.xmm0_bits));
    else if (rt == "f32") result = std::format("{}", std::bit_cast<float>(uint32_t(r->value.xmm0_bits)));
    else if (rt == "void") result = "void";
    else if (!rt.empty() && rt[0] == 'i') result = std::format("{}", int64_t(r->value.gpr_bits));
    else result = std::format("{}", r->value.gpr_bits);
    const CapTelemetry& io = r->io;
    const WatchdogReport& w = r->watchdog;
    int code = !io.last_error.empty() ? 6 : w.tripped ? 7 : 0;
    // ---- Phase 4.7C: write the JOT-TRACE/1 log, or check the replay against it --------------------------------------
    std::string trace_note, replay_verdict;
    if (trace && !trace->replay) {
        if (w.tripped && trace->watchdog_seq == UINT64_MAX) {  // first seen after the last gate call
            trace->watchdog_seq = trace->seq;
            trace->watchdog_reason = uint8_t(w.reason);
        }
        trace->result_gpr = r->value.gpr_bits;
        trace->result_xmm = r->value.xmm0_bits;
        trace->stdout_sha = sha256(std::string_view(io.stdout_captured));
        trace->stderr_sha = sha256(std::string_view(io.stderr_captured));
        trace->watchdog_tripped = w.tripped;
        trace->exit_code = uint8_t(code);
        const std::string img = cap_trace_serialize(*trace);
        std::ofstream lf(record_path, std::ios::binary | std::ios::trunc);
        lf.write(img.data(), std::streamsize(img.size()));
        lf.close();
        if (!lf) return fail_json(1, "record", std::format("cannot write '{}'", record_path));
        trace_note = std::format("{} capability call(s) -> {} ({} B, JOT-TRACE/1, sha256 {}..)", trace->entries.size(), record_path, img.size(),
                                 to_hex(sha256(std::string_view(img))).substr(0, 16));
    } else if (trace) {
        std::string why = trace->divergence;
        if (why.empty() && trace->pos != trace->entries.size()) {
            why = std::format("the replay made {} of the {} recorded capability calls", trace->pos, trace->entries.size());
        }
        if (why.empty() && (r->value.gpr_bits != trace->result_gpr || r->value.xmm0_bits != trace->result_xmm)) why = "the result differs from the recording";
        if (why.empty() && sha256(std::string_view(io.stdout_captured)) != trace->stdout_sha) why = "the captured stdout differs from the recording";
        if (why.empty() && sha256(std::string_view(io.stderr_captured)) != trace->stderr_sha) why = "the captured stderr differs from the recording";
        if (why.empty() && uint8_t(w.tripped) != trace->watchdog_tripped) why = "the watchdog verdict differs from the recording";
        if (why.empty() && uint8_t(code) != trace->exit_code) why = "the exit code differs from the recording";
        replay_verdict = why.empty() ? std::string("BIT-IDENTICAL") : "DIVERGED: " + why;
        trace_note = std::format("{} of {} recorded capability call(s) replayed from {}, no host side effects: {}", trace->pos, trace->entries.size(),
                                 replay_path, replay_verdict);
        if (!why.empty()) code = 8;
    }
    if (json) {
        JArr outs;
        for (size_t i = 0; i < np; ++i) {
            if (!c.params[i].is_region || !c.params[i].is_mut) continue;
            const std::string_view sv(reinterpret_cast<const char*>(bufs[i].p), std::min<size_t>(bufs[i].bytes, 64));
            outs.add(JObj().add("region", jstr(c.params[i].name)).add("bytes", jnum(uint64_t(bufs[i].bytes))).add("head_hex", jstr(bytes_hex(sv))).str());
        }
        JArr tlines;
        if (trace_lines) {
            for (const auto& fn : fmap.fns) {
                uint32_t first_line = 0;
                std::string fname = file;
                for (const auto& row : fmap.rows) {
                    if (row.pc >= fn.offset && row.pc < fn.offset + fn.size && row.line > 0) {
                        first_line = row.line;
                        if (row.file_id < fmap.files.size()) fname = fmap.files[row.file_id];
                        break;
                    }
                }
                tlines.add(JObj()
                               .add("fn", jstr(fn.name))
                               .add("file", jstr(fname))
                               .add("line", jnum(uint64_t(first_line)))
                               .add("pc", jnum(uint64_t(fn.offset)))
                               .add("bytes", jnum(uint64_t(fn.size)))
                               .str());
            }
        }
        JObj resp;
        resp.add("schema", jstr("jot.run/1"))
            .add("file", jstr(file))
            .add("unit", jstr(P->kernel.unit_name))
            .add("cert_schema", jstr(kCertSchema))
            .add("cert_digest", jstr(to_hex(P->cert.cert_digest)))
            .add("hybrid_schema", jstr(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' '))))
            .add("hybrid_verdict", jstr(H.rep.verdict()))
            .add("granted_caps", jstr(cap_mask_text(c.granted_caps)))
            .add("allowed_caps", jstr(cap_mask_text(*allowed)))
            .add("arguments", jstr(argline))
            .add("result", jstr(result))
            .add("result_is_u64_max", jbool(u64_fail))
            .add("stdout_bytes", jnum(uint64_t(io.stdout_captured.size())))
            .add("stdout_hex", jstr(bytes_hex(io.stdout_captured, 4096)))
            .add("stdout_text", jstr(bytes_text(io.stdout_captured, 4096)))
            .add("stderr_bytes", jnum(uint64_t(io.stderr_captured.size())))
            .add("stderr_text", jstr(bytes_text(io.stderr_captured, 4096)))
            .add("io_ops", jnum(io.io_ops))
            .add("io_bytes", jnum(io.io_bytes))
            .add("last_error", jstr(io.last_error))
            .add("last_error_code", jnum(io.last_error_code))  // Phase 4.7C: cap.last_error() word
            .add("last_error_kind", jstr(cap_err_kind_name(uint32_t(io.last_error_code >> 32))))
            .add("trace", trace ? JObj()
                                      .add("mode", jstr(trace->replay ? "replay" : "record"))
                                      .add("path", jstr(trace->replay ? replay_path : record_path))
                                      .add("calls", jnum(uint64_t(trace->entries.size())))
                                      .add("verdict", trace->replay ? jstr(replay_verdict) : std::string("null"))
                                      .str()
                                : std::string("null"))
            .add("watchdog", JObj()
                                 .add("tripped", jbool(w.tripped))
                                 .add("reason", jstr(watchdog_reason_name(w.reason)))
                                 .add("elapsed_us", jnum(w.elapsed_us))
                                 .add("deadline_ms", jnum(timeout_ms))
                                 .str())
            .add("outputs", outs.str());
        if (trace_lines) resp.add("trace_lines", tlines.str());
        resp.add("exit_code", jnum(code));
        jot_io::println("{}", resp.str());
        return code;
    }
    if (trace_lines) {
        jot_io::println("  [trace-lines] {} span(s), {} provenance row(s) in unit {}", fmap.fns.size(), fmap.rows.size(), P->kernel.unit_name);
        for (const auto& fn : fmap.fns) {
            uint32_t first_line = 0;
            std::string fname = file;
            for (const auto& row : fmap.rows) {
                if (row.pc >= fn.offset && row.pc < fn.offset + fn.size && row.line > 0) {
                    first_line = row.line;
                    if (row.file_id < fmap.files.size()) fname = fmap.files[row.file_id];
                    break;
                }
            }
            jot_io::println("    [trace] {}:{} in {} (pc=0x{:04x}, {} B)", fname, first_line, fn.name, fn.offset, fn.size);
        }
    }
    jot_io::println("  [result]    {}{}", result, u64_fail ? "  (u64_max: the unit reports a failed capability operation)" : "");
    for (size_t i = 0; i < np; ++i) {
        if (!c.params[i].is_region || !c.params[i].is_mut) continue;
        const std::string_view sv(reinterpret_cast<const char*>(bufs[i].p), bufs[i].bytes);
        jot_io::println("  [out]       {} ({} B): {}", c.params[i].name, bufs[i].bytes, bytes_hex(sv, 32));
    }
    jot_io::println("  [stdout]    {} B captured", io.stdout_captured.size());
    if (!io.stdout_captured.empty()) {
        jot_io::println("              hex : {}", bytes_hex(io.stdout_captured));
        jot_io::println("              text: \"{}\"", bytes_text(io.stdout_captured));
    }
    if (!io.stderr_captured.empty()) {
        jot_io::println("  [stderr]    {} B captured", io.stderr_captured.size());
        jot_io::println("              text: \"{}\"", bytes_text(io.stderr_captured));
    }
    jot_io::println("  [io]        io_ops={}  io_bytes={}  last_error={}  last_error_code=0x{:016x} ({})", io.io_ops, io.io_bytes,
                    io.last_error.empty() ? std::string("(none)") : io.last_error, io.last_error_code, cap_err_kind_name(uint32_t(io.last_error_code >> 32)));
    if (!trace_note.empty()) jot_io::println("  [{}]    {}", trace->replay ? "replay" : "record", trace_note);
    jot_io::println("  [watchdog]  tripped={}  reason={}  elapsed={} us{}", w.tripped ? "yes" : "no", watchdog_reason_name(w.reason), w.elapsed_us,
                    timeout_ms ? std::format("  (deadline {} ms)", timeout_ms) : std::string("  (no deadline)"));
    jot_io::println("RESULT: {}", code == 0   ? std::string("OK")
                                  : code == 6 ? std::format("CAPABILITY FAILURE ({})", io.last_error)
                                  : code == 8 ? std::string("REPLAY DIVERGED")
                                              : std::string("WATCHDOG TRIPPED"));
    return code;
}

int cmd_probe(bool json) {
    g_json = json;
    auto p = probe_silicon();
    if (!p) {
        if (json) {
            jot_io::println("{}", JObj().add("schema", jstr("jot.silicon_probe/1")).add("result", jstr("FAILED")).add("error", jstr(p.error())).str());
        } else {
            jot_io::println("probe failed: {}", p.error());
        }
        return 2;
    }
    if (json) {
        jot_io::println("{}", profile_json(*p));
    } else {
        say("jot probe  (Phase 1.2 Live Silicon Physics Auto-Prober, unprivileged Ring 3)");
        print_profile(*p);
    }
    return 0;
}

std::filesystem::path find_examples();

// Phase 4.9A / v0.5.3: jot morph --bench [--json] | --demo [--port <P>] [--duration-sec <N>] | --swap <base.jots> <cand.jots> [--json]
int cmd_morph(const std::vector<std::string>& args, bool json) {
    bool bench = false, demo = false, swap = false;
    uint16_t port = 8765;
    uint32_t duration = 0;
    std::string base_file, cand_file;
    const auto number = [](const std::string& s, auto& out) {
        const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
        return !s.empty() && r.ec == std::errc() && r.ptr == s.data() + s.size();
    };
    bool demo_option = false, ok = true;
    for (size_t i = 1; ok && i < args.size(); ++i) {
        const bool value = i + 1 < args.size();
        if (args[i] == "--bench") bench = true;
        else if (args[i] == "--demo") demo = true;
        else if (args[i] == "--swap") {
            if (swap || i + 2 >= args.size()) {
                ok = false;
            } else {
                swap = true;
                base_file = args[++i];
                cand_file = args[++i];
            }
        } else if (args[i] == "--port") ok = demo_option = value && number(args[++i], port);
        else if (args[i] == "--duration-sec") ok = demo_option = value && number(args[++i], duration);
        else ok = false;
    }
    const int modes = int(bench) + int(demo) + int(swap);
    if (!ok || modes != 1 || (!demo && demo_option) || (demo && json)) {
        print_usage(stderr);
        return 1;
    }
    if (swap) return run_morph_swap(base_file, cand_file, json);
    const std::filesystem::path root = find_examples().parent_path();  // the checkout: kernels/ is next to examples/
    return bench ? run_morph_bench(json, root) : run_morph_demo(port, duration, root);
}

// v0.1.5: jot link <manifest.jotg> [--json] [--cache-dir <dir>] [--no-cache]
int cmd_link(const std::string& manifest_path, bool json, const CacheOptions& copt) {
    const auto text = read_file(manifest_path);
    if (!text) {
        if (json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(text.error())).str());
        else jot_io::println(stderr, "jot link: {}", text.error());
        return 1;
    }
    const std::filesystem::path base_dir = std::filesystem::path(manifest_path).parent_path();
    const auto manifest = comp::parse_graph_manifest(*text, base_dir);
    if (!manifest) {
        if (json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(manifest.error())).str());
        else jot_io::println(stderr, "jot link: {}", manifest.error());
        return 1;
    }
    std::unique_ptr<ProofCache> cache;
    if (copt.enabled) cache = std::make_unique<ProofCache>(copt.dir, copt.max_bytes);
    const comp::CompBuildResult built = comp::verify_and_link_graph(*manifest, cache.get());
    const comp::CompLinkCertificate& c = built.cert;
    if (json) {
        JArr diags;
        for (const Diagnostic& d : c.diagnostics) {
            diags.add(JObj().add("code", jstr(d.code)).add("where", jstr(d.where)).add("message", jstr(d.message)).str());
        }
        jot_io::println("{}", JObj()
                                  .add("schema", jstr(c.schema))
                                  .add("graph", jstr(c.graph_name))
                                  .add("verdict", jstr(c.verified ? "VERIFIED" : "REJECTED"))
                                  .add("nodes", std::to_string(c.node_count))
                                  .add("edges", std::to_string(c.edge_count))
                                  .add("cached_nodes", std::to_string(c.cached_nodes))
                                  .add("reverified_nodes", std::to_string(c.reverified_nodes))
                                  .add("total_fn_spans", std::to_string(c.total_fn_spans))
                                  .add("aggregate_caps", jstr(cap_mask_text(c.aggregate_caps)))
                                  .add("aggregate_zero_alloc", c.aggregate_zero_alloc ? "true" : "false")
                                  .add("aggregate_max_wcet", std::to_string(c.aggregate_max_wcet))
                                  .add("aggregate_max_stack", std::to_string(c.aggregate_max_stack))
                                  .add("graph_merkle_root", jstr(to_hex(c.graph_merkle_root)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("elapsed_ms", std::format("{:.2f}", built.total_ms))
                                  .add("diagnostics", diags.str())
                                  .str());
        return c.verified ? 0 : 2;
    }
    jot_io::println("jot link {}  ({})", manifest_path, c.schema);
    jot_io::println("  graph={}  nodes={} (cached={} reverified={})  edges={}  spans={}  elapsed={:.2f} ms",
                    c.graph_name, c.node_count, c.cached_nodes, c.reverified_nodes, c.edge_count, c.total_fn_spans, built.total_ms);
    jot_io::println("  caps={}  zero_alloc={}  max_wcet={} cycles  max_stack={} B",
                    cap_mask_text(c.aggregate_caps), c.aggregate_zero_alloc ? "yes" : "no", c.aggregate_max_wcet, c.aggregate_max_stack);
    jot_io::println("  graph_merkle_root={}", to_hex(c.graph_merkle_root));
    jot_io::println("  cert_digest={}", to_hex(c.cert_digest));
    for (const Diagnostic& d : c.diagnostics) {
        jot_io::println("  ! {:26} {:18} {}", d.code, d.where, d.message);
    }
    jot_io::println("RESULT: {}  ({})", c.verified ? "VERIFIED" : "REJECTED", c.graph_name);
    return c.verified ? 0 : 2;
}

// =====================================================================================
// v0.1.7: Proof-Carrying @wave Superoptimizer (`jot opt <file.jots>`)
// =====================================================================================
int cmd_opt(const std::vector<std::string>& args, bool json) {
    std::string file, write_path;
    waveopt::OptConfig cfg;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if ((a == "--write" || a == "-o" || a == "--iters" || a == "--bench-n") && i + 1 < args.size()) {
            const std::string& v = args[++i];
            if (a == "--write" || a == "-o") {
                write_path = v;
            } else if (a == "--iters") {
                if (auto n = tcb_detail::parse_uint(v); n && *n >= 1 && *n <= 64) cfg.max_iters = uint32_t(*n);
                else {
                    jot_io::println(stderr, "jot opt: --iters expects 1..64");
                    return 1;
                }
            } else if (a == "--bench-n") {
                if (auto n = tcb_detail::parse_uint(v); n && *n >= 16 && *n <= 65536) cfg.bench_n = *n;
                else {
                    jot_io::println(stderr, "jot opt: --bench-n expects 16..65536");
                    return 1;
                }
            }
        } else if (a == "--no-unroll") {
            cfg.allow_unroll = false;
        } else if (a == "--no-fma") {
            cfg.allow_fma = false;
        } else if (a == "--no-bench") {
            cfg.run_live_bench = false;
        } else if (!a.starts_with("-") && file.empty()) {
            file = a;
        } else {
            jot_io::println(stderr, "jot opt: unknown option '{}'", a);
            print_usage(stderr);
            return 1;
        }
    }
    if (file.empty()) {
        print_usage(stderr);
        return 1;
    }
    auto ir = load_jots_with_imports(file);
    if (!ir) {
        note_parse_error(ir.error(), file);
        if (json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(ir.error().str())).str());
        else jot_io::println(stderr, "jot opt: {}", ir.error().str());
        return 1;
    }
    const waveopt::SuperoptResult R = waveopt::superoptimize_unit(*ir, cfg);
    if (!R.ok) {
        if (json) jot_io::println("{}", JObj().add("result", jstr("FAILED")).add("error", jstr(R.error)).str());
        else jot_io::println(stderr, "jot opt: {}", R.error);
        return 2;
    }
    const waveopt::OptCandidate& base = R.candidates[size_t(R.baseline_index)];
    const waveopt::OptCandidate& win = R.candidates[size_t(R.winner_index)];
    if (!write_path.empty()) {
        const auto wr = write_files_atomically({{write_path, win.canonical_text}});
        if (!wr) {
            if (json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(wr.error())).str());
            else jot_io::println(stderr, "jot opt: {}", wr.error());
            return 1;
        }
    }
    if (json) {
        JArr carr;
        for (const auto& c : R.candidates) {
            carr.add(JObj()
                         .add("name", jstr(c.name))
                         .add("passes", jstr(c.passes))
                         .add("verified", c.verified ? "true" : "false")
                         .add("wave_stmts", std::to_string(c.wave_stmts))
                         .add("inst_count", std::to_string(c.inst_count))
                         .add("code_bytes", std::to_string(c.code_bytes))
                         .add("measured_ns", std::format("{:.2f}", c.measured_ns))
                         .add("diff_ok", c.diff_ok ? "true" : "false")
                         .add("reject_code", jstr(c.reject_code))
                         .str());
        }
        jot_io::println("{}", JObj()
                                  .add("schema", jstr(R.schema))
                                  .add("unit", jstr(R.unit))
                                  .add("axiom_digest", jstr(to_hex(R.base_axiom_digest)))
                                  .add("winner", jstr(win.name))
                                  .add("baseline_stmts", std::to_string(base.wave_stmts))
                                  .add("winner_stmts", std::to_string(win.wave_stmts))
                                  .add("baseline_insts", std::to_string(base.inst_count))
                                  .add("winner_insts", std::to_string(win.inst_count))
                                  .add("baseline_bytes", std::to_string(base.code_bytes))
                                  .add("winner_bytes", std::to_string(win.code_bytes))
                                  .add("speedup", std::format("{:.3f}", R.speedup))
                                  .add("candidates_verified", std::to_string(R.candidates_verified))
                                  .add("candidates_rejected", std::to_string(R.candidates_rejected))
                                  .add("elapsed_ms", std::format("{:.2f}", R.total_ms))
                                  .add("candidates", carr.str())
                                  .add("result", jstr("VERIFIED"))
                                  .str());
        return 0;
    }
    jot_io::println("jot opt {}  ({})", file, R.schema);
    jot_io::println("  unit={}  axiom_digest={}  elapsed={:.2f} ms", R.unit, to_hex(R.base_axiom_digest), R.total_ms);
    for (size_t i = 0; i < R.candidates.size(); ++i) {
        const auto& c = R.candidates[i];
        const char* mark = (int(i) == R.winner_index) ? "*" : " ";
        if (c.verified) {
            jot_io::println("  {} {:16} stmts={:3} insts={:3} code={:4} B  time={:7.1f} ns  diff={}  [VERIFIED]",
                            mark, c.name, c.wave_stmts, c.inst_count, c.code_bytes, c.measured_ns,
                            c.diff_checked ? (c.diff_ok ? "OK" : "FAIL") : "n/a");
        } else {
            jot_io::println("    {:16} REJECTED ({}: {})", c.name, c.reject_code, c.reject_msg);
        }
    }
    jot_io::println("  winner={}  stmts: {} -> {}  insts: {} -> {}  code: {} -> {} B  speedup={:.2f}x",
                    win.name, base.wave_stmts, win.wave_stmts, base.inst_count, win.inst_count, base.code_bytes, win.code_bytes, R.speedup);
    if (!write_path.empty()) jot_io::println("  wrote certified .jots -> {}", write_path);
    jot_io::println("RESULT: VERIFIED  ({})", R.unit);
    return 0;
}

// =====================================================================================
// v0.5.4 (M-4): Host-Specialized Verified Compilation (`jot specialize`)
// =====================================================================================
int cmd_specialize(const std::vector<std::string>& args, bool json, const CacheOptions& copt) {
    std::string file, out, fmt_s, profile_path, emit_source;
    bool probe_given = false, profile_given = false, verify_given = false;
    bool fmt_given = false, out_given = false, emit_source_given = false;
    std::string bad;
    for (size_t i = 1; i < args.size() && bad.empty(); ++i) {
        const std::string& a = args[i];
        if (a == "--probe") {
            if (probe_given) bad = "--probe given twice";
            probe_given = true;
        } else if (a == "--verify") {
            verify_given = true;
        } else if (a == "--silicon-profile" || a == "--format" || a == "-o" || a == "--output" || a == "--emit-source" || a == "--tools-dir") {
            if (i + 1 >= args.size() || args[i + 1].empty()) {
                bad = std::format("{} requires an argument", a);
                break;
            }
            const std::string& v = args[++i];
            if (a == "--silicon-profile") {
                if (profile_given) bad = "--silicon-profile given twice";
                profile_given = true;
                profile_path = v;
            } else if (a == "--format") {
                if (fmt_given) bad = "--format given twice";
                fmt_given = true;
                fmt_s = v;
            } else if (a == "-o" || a == "--output") {
                if (out_given) bad = "-o / --output given twice";
                out_given = true;
                out = v;
            } else if (a == "--emit-source") {
                if (emit_source_given) bad = "--emit-source given twice";
                emit_source_given = true;
                emit_source = v;
            }
            // --tools-dir is accepted for CLI parity with the pure .jots toolchain
        } else if (!a.empty() && a[0] != '-' && file.empty()) {
            file = a;
        } else {
            bad = std::format("unexpected argument '{}'", a);
        }
    }
    (void)verify_given;
    if (bad.empty() && file.empty()) bad = "missing <unit.jots>";
    if (bad.empty() && probe_given && profile_given) bad = "--probe and --silicon-profile are mutually exclusive";
    if (bad.empty() && !out_given && !emit_source_given) bad = "missing -o <out> or --emit-source <out.jots>";
    std::optional<aot::Format> fmt;
    if (bad.empty() && out_given) {
        if (!fmt_given) {
#ifdef _WIN32
            fmt_s = "dll";
#else
            fmt_s = "elf-so";
#endif
        }
        if (fmt_s != "dll" && fmt_s != "elf-so" && fmt_s != "pe-exe" && fmt_s != "elf-exe") {
            bad = std::format("invalid --format '{}' (dll|elf-so|pe-exe|elf-exe)", fmt_s);
        } else {
            fmt = aot::parse_format(fmt_s);
        }
    }
    if (bad.empty()) {
        const std::filesystem::path src_p = std::filesystem::absolute(file).lexically_normal();
        if (out_given && paths_alias(std::filesystem::absolute(out).lexically_normal(), src_p)) {
            bad = std::format("output '{}' would overwrite the source", out);
        }
        if (emit_source_given && paths_alias(std::filesystem::absolute(emit_source).lexically_normal(), src_p)) {
            bad = std::format("--emit-source '{}' would overwrite the source", emit_source);
        }
        if (out_given && emit_source_given &&
            paths_alias(std::filesystem::absolute(out).lexically_normal(), std::filesystem::absolute(emit_source).lexically_normal())) {
            bad = "output and --emit-source share the same path";
        }
    }
    if (!bad.empty()) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.specialize/1"))
                                      .add("verdict", jstr("USAGE"))
                                      .add("error", jstr(bad))
                                      .str());
        } else {
            jot_io::println(stderr, "jot specialize: {}", bad);
            print_usage(stderr);
        }
        return 1;
    }

    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.specialize/1"))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("source", jstr(file))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println(stderr, "jot specialize: REJECTED: {}", why);
        }
        return 2;
    };

    // 1. Resolve target silicon profile (either --silicon-profile <host.json> or --probe)
    std::string silicon_tag;
    if (profile_given) {
        auto prof_txt = ir_detail::read_source(profile_path);
        if (!prof_txt) return fail(std::format("silicon_profile.read_failed: {}", prof_txt.error()));
        auto tag = parse_silicon_profile_json(*prof_txt);
        if (!tag) return fail(tag.error());
        silicon_tag = *tag;
    } else {
        auto tag = probe_native_silicon_tag();
        if (!tag) return fail(tag.error());
        silicon_tag = *tag;
    }
    const size_t tpos = silicon_tag.rfind(":target=");
    if (tpos == std::string::npos) return fail("silicon_profile.missing_target: profile tag has no target");
    const std::string target = silicon_tag.substr(tpos + 8);
    if (!lookup_silicon_target(target)) {
        return fail(std::format("silicon_profile.invalid_target: unsupported target '{}'", target));
    }

    // 2. Load raw source & baseline IR; pin L0 @axiom digest
    auto raw_src = read_file(file);
    if (!raw_src) return fail(raw_src.error());
    std::string src_lf = *raw_src;
    std::erase(src_lf, '\r');
    auto base_ir = load_jots_with_imports(file);
    if (!base_ir) {
        note_parse_error(base_ir.error(), file);
        return fail(std::format("parse error: {}", base_ir.error().str()));
    }
    if (is_gpu_native_unit(*base_ir)) {
        return fail("specialize.gpu_native_unit: gpu.block(...) units are not x86-64 CPU units");
    }
    const Digest base_axiom = compute_axiom_digest(*base_ir);

    // 3-5. Rewrite disposable @silicon[...] + widen eligible 256-bit SIMD loops to 512-bit AVX-512F,
    // verify L0 @axiom invariance, and run full zero-trust verification (verify_ir + JOT-CERT/6 + JOT-HYBRID/8).
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };
    auto verify_candidate = [&](const SpecializeResult& sr, std::optional<Pipeline>& out_P, std::optional<HybridRun>& out_H,
                                Digest& out_axiom) -> std::string {
        if (!sr.error.empty()) return sr.error;
        auto spec_parsed = parse_jots(sr.text);
        if (!spec_parsed) {
            note_parse_error(spec_parsed.error(), file);
            return std::format("specialize.parse_error: {}", spec_parsed.error().str());
        }
        auto spec_ir = resolve_imports(std::move(*spec_parsed), file);
        if (!spec_ir) {
            note_parse_error(spec_ir.error(), file);
            return std::format("specialize.import_error: {}", spec_ir.error().str());
        }
        out_axiom = compute_axiom_digest(*spec_ir);
        if (out_axiom != base_axiom) {
            return std::format("specialize.axiom_drift: L0 @axiom digest changed ({} != {})",
                               to_hex(out_axiom).substr(0, 16), to_hex(base_axiom).substr(0, 16));
        }
        Pipeline P0;
        P0.path = file;
        P0.ir = std::move(*spec_ir);
        P0.canonical = format_jots(P0.ir);
        P0.jotb = serialize_jotb(P0.ir);
        P0.merkle = merkle_root(P0.ir);
        P0.irc = verify_ir(P0.ir);
        auto P_res = finish_pipeline(std::move(P0), file, false);
        if (!P_res) return P_res.error();
        if (!P_res->irc.ok) return "verify_ir rejected specialized IR: " + first_diag(P_res->irc.diagnostics);
        if (!P_res->cert.verified) return std::format("Minimal TCB ({}) rejected specialized code: {}", kCertSchema, first_diag(P_res->cert.diagnostics));
        if (!P_res->provenance_ok) return "encoder Silicon Provenance Map disagrees with TCB instruction boundaries";
        HybridRun H0 = run_hybrid(*P_res, copt);
        if (!H0.rep.verified) return std::format("3-tier hybrid verifier ({}) verdict {}", hybrid_schema_tag(), H0.rep.verdict());
        out_P = std::move(*P_res);
        out_H = std::move(H0);
        return {};
    };

    SpecializeResult sr = specialize_source_for_target(src_lf, target, true);
    std::optional<Pipeline> opt_P;
    std::optional<HybridRun> opt_H;
    Digest spec_axiom{};
    std::string v_err = verify_candidate(sr, opt_P, opt_H, spec_axiom);
    if (!v_err.empty() && sr.widened_loops > 0) {
        // Safe fallback: if widening violates a custom tight contract (e.g. WCET), retry @silicon-only specialization
        SpecializeResult sr_fb = specialize_source_for_target(src_lf, target, false);
        std::string fb_err = verify_candidate(sr_fb, opt_P, opt_H, spec_axiom);
        if (fb_err.empty()) {
            sr = std::move(sr_fb);
            v_err.clear();
        }
    }
    if (!v_err.empty()) return fail(v_err);
    const std::string& source_target = sr.source_target;
    const std::string& rewritten = sr.text;
    const int widened_loops = sr.widened_loops;
    Pipeline& P = *opt_P;
    const HybridRun& H = *opt_H;

    // 6. Emit rewritten source and/or verified binary atomically
    std::vector<std::pair<std::filesystem::path, std::string>> files;
    if (emit_source_given) {
        files.emplace_back(emit_source, rewritten);
    }
    uint64_t out_bytes = 0;
    if (out_given) {
        aot::EmitInput in = aot_input_x86(P, true);
        in.silicon_profile = silicon_tag;
        auto bin = aot::emit_binary(in, *fmt);
        if (!bin) return fail(bin.error());
        out_bytes = uint64_t(bin->bytes.size());
        files.emplace_back(out, std::string(bin->bytes.begin(), bin->bytes.end()));
    }
    if (auto w = write_files_atomically(files, out_given && aot::is_exe(*fmt)); !w) return fail(w.error());

    const std::string axiom_hex = to_hex(spec_axiom);
    const std::string code_hex = to_hex(P.cert.sha256_code);
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.specialize/1"))
                                  .add("verdict", jstr("VERIFIED"))
                                  .add("source", jstr(file))
                                  .add("output", out_given ? jstr(out) : std::string("null"))
                                  .add("format", out_given ? jstr(aot::format_name(*fmt)) : std::string("null"))
                                  .add("emit_source", emit_source_given ? jstr(emit_source) : std::string("null"))
                                  .add("source_target", jstr(source_target))
                                  .add("target", jstr(target))
                                  .add("widened_loops", jnum(uint64_t(widened_loops)))
                                  .add("silicon_profile", jstr(silicon_tag))
                                  .add("axiom_digest", jstr(axiom_hex))
                                  .add("axiom_preserved", "true")
                                  .add("verified", "true")
                                  .add("cert_schema", jstr(kCertSchema))
                                  .add("hybrid_schema", jstr(hybrid_schema_tag()))
                                  .add("sha256_code", jstr(code_hex))
                                  .add("code_bytes", jnum(uint64_t(P.kernel.code.size())))
                                  .add("output_bytes", jnum(out_bytes))
                                  .str());
        return 0;
    }
    jot_io::println("jot specialize {}  (jot.specialize/1)", file);
    jot_io::println("  [target]    {} -> {}  (widened_loops={})", source_target, target, widened_loops);
    jot_io::println("  [silicon]   {}", silicon_tag);
    jot_io::println("  [axiom]     {}  (L0 preserved)", axiom_hex);
    jot_io::println("  [verify]    verify_ir VERIFIED | {} VERIFIED ({} insts) | {} VERIFIED{}",
                    kCertSchema, P.cert.inst_count, hybrid_schema_tag(), H.hit ? " (proof cache hit)" : "");
    if (emit_source_given) jot_io::println("  [source]    {}  ({} B)", emit_source, rewritten.size());
    if (out_given) jot_io::println("  [emit]      {} -> {}  ({} B, code {} B)", aot::format_name(*fmt), out, out_bytes, P.kernel.code.size());
    jot_io::println("RESULT: VERIFIED  ({} -> {})", source_target, target);
    return 0;
}

std::filesystem::path find_examples() {
    namespace fs = std::filesystem;
    if (fs::exists(fs::path("examples") / "dot_f32.jots")) return "examples";
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const fs::path p = fs::path(buf).parent_path().parent_path() / "examples";
        if (fs::exists(p / "dot_f32.jots")) return p;
    }
#else
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const fs::path p = self.parent_path().parent_path() / "examples";
        if (fs::exists(p / "dot_f32.jots")) return p;
    }
#endif
    return "examples";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 0 && argv && argv[0]) jot::set_jot_exe_dir(argv[0]);
    jot::import_search_dirs().clear();
    std::vector<std::string> args;
    bool json = false;
    CacheOptions copt;
    bool bad_opt = false;
    {
        // Phase 4.7.5B: the global flags --json / --no-cache / --cache-dir / --cache-max-bytes / -I <dir> are taken out of the command line,
        // but never when they are the value of a `jot run` option (--arg --json passes "--json" to the program)
        static constexpr std::string_view kRunValueOpts[] = {"--arg",     "--env",        "--env-pass",   "--file",       "--stdin-file",
                                                             "--record",  "--replay",     "--set",        "--allow",      "--sandbox",
                                                             "--timeout-ms", "--max-io-mb", "--max-io-ops", "--max-alloc-mb", "--ffi",
                                                             "--max-parallel-threads"};
        const std::vector<std::string> raw(argv + 1, argv + argc);
        const bool run = !raw.empty() && raw[0] == "run";
        for (size_t i = 0; i < raw.size(); ++i) {
            const std::string& a = raw[i];
            if (run && i > 0 && i + 1 < raw.size() && std::ranges::find(kRunValueOpts, std::string_view(a)) != std::end(kRunValueOpts)) {
                args.push_back(a);
                args.push_back(raw[++i]);
            } else if (a == "--json") {
                json = true;
            } else if (a == "--no-cache") {
                copt.enabled = false;
            } else if (a == "-I" || a == "--include") {
                if (i + 1 >= raw.size() || raw[i + 1].empty()) {
                    bad_opt = true;
                    break;
                }
                jot::import_search_dirs().push_back(std::filesystem::path(raw[++i]));
            } else if (a.size() > 2 && a[0] == '-' && a[1] == 'I') {
                jot::import_search_dirs().push_back(std::filesystem::path(a.substr(2)));
            } else if (a == "--cache-dir" || a == "--cache-max-bytes") {
                if (i + 1 >= raw.size()) {
                    bad_opt = true;
                    break;
                }
                if (a == "--cache-dir") {
                    copt.dir = raw[i + 1];
                } else if (auto v = tcb_detail::parse_uint(raw[i + 1])) {
                    copt.max_bytes = *v;
                } else {
                    bad_opt = true;
                }
                ++i;
            } else {
                args.push_back(a);
            }
        }
    }
    struct SourceDiagFlush {  // Phase 4.3 §2.6: the source excerpts, after the command's own output (stderr, never --json)
        bool json;
        ~SourceDiagFlush() {
            if (!json && !g_source_diag.empty()) {
                std::fflush(stdout);
                std::fputs(g_source_diag.c_str(), stderr);
                std::fflush(stderr);
            }
        }
    } source_diag_flush{json};
    try {
        if (!bad_opt && !args.empty() && args[0] == "verify") {
            // Phase 4.5 + v0.4.8 (T-1): jot verify <file.jots> [--only|--fn <name>] [--arch ptx|arm64|rv64] [--step-limit <N>] [--map <file.jotmap>]
            std::string want_only, arch, map_file, file_arg;
            uint64_t step_limit = 0;
            bool ok_v = true;
            for (size_t i = 1; i < args.size(); ++i) {
                const std::string& a = args[i];
                if ((a == "--only" || a == "--fn") && i + 1 < args.size()) {
                    want_only = args[++i];
                } else if (a == "--arch" && i + 1 < args.size()) {
                    arch = args[++i];
                } else if (a == "--step-limit" && i + 1 < args.size()) {
                    if (auto v = tcb_detail::parse_uint(args[++i]); v && *v > 0) step_limit = *v;
                    else ok_v = false;
                } else if (a == "--map" && i + 1 < args.size()) {
                    map_file = args[++i];
                } else if (!a.empty() && a[0] != '-' && file_arg.empty()) {
                    file_arg = a;
                } else {
                    ok_v = false;
                }
            }
            if (!ok_v || file_arg.empty()) {
                print_usage(stderr);
                return 1;
            }
            if (!want_only.empty()) {
                if (!arch.empty()) {
                    print_usage(stderr);
                    return 1;
                }
                return cmd_verify_only(file_arg, want_only, json);
            }
            if (!arch.empty() && arch != "ptx" && arch != "arm64" && arch != "rv64") {
                print_usage(stderr);
                return 1;
            }
            return cmd_verify(file_arg, json, copt, arch, step_limit, map_file);
        }
        if (!bad_opt && args.size() == 2 && args[0] == "fmt") return cmd_fmt(args[1], json);
        if (!bad_opt && args.size() == 2 && args[0] == "link") return cmd_link(args[1], json, copt);
        if (!bad_opt && !args.empty() && args[0] == "opt") return cmd_opt(args, json);
        if (!bad_opt && !args.empty() && args[0] == "view") return cmd_view(args, json);
        if (!bad_opt && !args.empty() && args[0] == "run") return cmd_run(args, json, copt);
        if (!bad_opt && !args.empty() && args[0] == "build") return cmd_build(args, json, copt);
        if (!bad_opt && !args.empty() && args[0] == "specialize") return cmd_specialize(args, json, copt);
        if (args.size() == 1 && args[0] == "probe") return cmd_probe(json);
        if (!bad_opt && !args.empty() && args[0] == "morph") return cmd_morph(args, json);
        if (!args.empty() && args[0] == "bench" && std::find(args.begin(), args.end(), std::string("--io-ring")) != args.end()) {
            std::erase(args, std::string("--io-ring"));
            if (args.size() <= 1) return cmd_bench_io_ring(json);
        }
        if (!args.empty() && args[0] == "bench" && std::find(args.begin(), args.end(), std::string("--gpu")) != args.end()) {
            std::erase(args, std::string("--gpu"));
            if (args.size() <= 2) return cmd_bench_gpu(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
        if (!args.empty() && args[0] == "bench" && args.size() <= 2) {
            return cmd_bench(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
    } catch (const std::exception& e) {
        if (json) jot_io::println("{}", JObj().add("result", jstr("FATAL")).add("error", jstr(e.what())).str());
        else jot_io::println("fatal: {}", e.what());
        return 4;
    }
    print_usage(stdout);
    return 1;
}
