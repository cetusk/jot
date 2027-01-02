# jot — Repository Guide for Coding Agents

`jot` is an AI-native 4-layer synthesis language (`L0 @axiom` → `L1 @topology` → `L2 @wave` → `L3 @silicon`) and zero-LLVM / zero-linker native compiler toolchain targeting **x86-64 AVX2 / AVX-512F**, **ARM64 NEON**, **RISC-V 64 (`RV64GC` + `RVV 1.0`)**, **NVIDIA PTX**, **Vulkan SPIR-V 1.3**, and **WebAssembly 1.0**, verified by independent zero-trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-COMP-CERT/1`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-RV64-CERT/1`, `JOT-PTX-CERT/1`, `JOT-SPIRV-CERT/1`, `JOT-WASM-CERT/1`) and a self-hosted Stage 1 compiler (`stage1/jotc.jots`).

## Skill Reference

Read [skills/jot/SKILL.md](skills/jot/SKILL.md) before authoring `.jots` units, `@import` libraries, real-time / GPU kernels, or Stage 0 / Stage 1 compiler modifications.

## Codebase Map

| Directory | Role |
|---|---|
| `src/` | Minimal C++ genesis seed (`jot_genesis_main.cpp`, `-DJOT_GENESIS_ONLY`, ~23% of `src/`) + full Stage 0 C++23 reference compiler/verifier/runtimes (`jot_tcb.hpp`, `jot_hybrid_verify.hpp`, `jot_morph.hpp`, `jot_kernel_emit.hpp`, `jot_cap_proc.hpp`, `jot_main.cpp`, `jot_bench.cpp`) |
| `stage1/` | Self-hosted pure-`.jots` optimizing compiler `jotc` (9 files, 612–628 / 1,608 KiB Linux RSS) + independent `JOT-S1-CERT/1` machine-code verifier |
| `tools/` | Pure-`.jots` self-hosted toolchain (21 tools): `jotfmt`, `jotview`, `jotdesugar` (L-1/L-2 deterministic surface-to-canonical desugarer), `jotbuild` (`ExePolicy`/`.jotmap`/FFI/`elf-kernel`/`proc`/`exec`/`--cpu`/`--silicon-profile`), `jotverify` (IR/bounds/CDCL SAT-SMT + freestanding HAL), `jothybrid` (3-tier machine-code hybrid verifier + HMAC-SHA256 Merkle proof cache), `jotc_ptx` (`JOT-PTX-CERT/1`), `jotc_spirv` (`JOT-SPIRV-CERT/1` + SPIR-V 1.3 compute emitter), `jotc_arm64` (`JOT-ARM64-CERT/2` + `EM_AARCH64` ELF), `jotc_rv64` (`JOT-RV64-CERT/1` + `RVV 1.0` VLA `EM_RISCV` ELF), `jotc_wasm` (Wasm 1.0 + `JOT-WASM-CERT/1`), `jotlink` (`JOT-COMP-CERT/1` Merkle DAG linker), `jotopt` (`JOT-SUPEROPT/1` proof-carrying `@wave` superoptimizer + LICM), `jotmigrate` (`JOT-MIGRATE/1` differential equivalence & verified scaffold harness), plus `jotbuild`-compiled `jotprobe` (Ring-3 silicon auto-prober `jot.silicon_probe/1`), `jotrun`, `jotmorph`, `jotos` (local static server), `jotbridge` (zero-API-key Subscription AI CLI loopback bridge & MCP JSON-RPC 2.0 server), `jottest` (14-suite zero-C++ self-test runner), and unified `jot` CLI driver |
| `os/` & `web/` | Pure-`.jots` autonomous cognitive browser `jot OS` (`os/jot_os_browser.jots` + `os/brain/{genome,dag_opt,dag_emit,evo_map}.jots`, sharing `kernels/os_sched_ipc.jots`), hierarchical self-optimizing OS core (`os/jot_os_opt.jots` + `os/opt/{opt_buf,micro_sched,micro_ipc,micro_compute,macro_gov}.jots`), and multitasking capability desktop + SHA-256 vault kernel (`os/jot_os_desk.jots`, sharing `kernels/os_sched_ipc.jots` + `lib/crypto.jots`) + modular zero-CDN original desktop shell & OS system services (`web/{index.html,style.css,os_sys.js,os_data.js,os_vault.js,os_touch.js,os_browser.js,os_studio.js,host.js,opt.js,desk.js,worker.js}`) |
| `stdlib/` | Verified single-unit containers & algorithms for C++ hosts (`Vec`, `RingBuf`, `HashMap`, Shell / LSD radix sort, UTF-8 search) |
| `lib/` | Pure-`.jots` `@import` standard library (32 modules: `math`, `linalg`, `fft`, `strbuf`, `prng`, `strconv`, `bytes`, `utf8`, `tick`, `text2d`, `vfont`, `btree`, `sort`, `dynvec`, `json`, `ecs`, `spatial`, `crypto`, `x509`, `tls13`, `net_baremetal`, `deflate`, `png`, `http`, `https_client`, `kv`, `cli`, `gfx2d`, `audio`, `ui`, `regex`, `csv_toml`; 9 bundled in SHA-256-verified browser VFS) |
| `kernels/` | Certified HPC, AI, hard real-time (`proof.wcet_cycles` / `proof.zero_alloc`), GPU PTX/SPIR-V (`gpu_tensorcore_gemm_bf16`, `gpu_tensorcore_gemm_bf16_tiled`, `gpu_pathtracer_4k`, `gpu_shared_reduce_f32`, `gpu_custom_loop_shared_f32`), live-morphing (`kernels/morph/`), and microkernel scheduler/IPC/Ring-3 W^X/VirtIO/Merkle-FS (`os_sched_ipc.jots`, `os_ring3_virtio.jots`, `os_merkle_blkfs.jots`) kernels |
| `examples/` | Standalone zero-libc CLI & native GUI/audio applications (`pe-exe` / `elf-exe`, incl. `app_standalone_bf16_mmap.jots`, `app_standalone_desktop.jots`, `app_btree_vfont.jots`), TLS 1.3 & X.509 v3 PKI Root-CA chain demos (`x509_verify_chain.jots`, `cli_tls13_pki_client.jots`), kernel async I/O ring demos (`cli_async_io_ring.jots`, `cli_async_io_ring_fixed.jots`), native verified apps (`app_native_pathtracer`, `app_native_llm`, `app_native_desktop`, `app_gpu_ai_bridge`), compositional DAGs (`comp_rt_pipeline.jotg`, `app_modular_tick.jotg`), superoptimizer benchmarks (`opt_redundant_dsp.jots`), bare-metal QEMU Ring-3/VirtIO-blk/VirtIO-net DMA/PS/2/B-Tree/UDP DNS/TCP+TLS 1.3 HTTPS/Bochs VBE LFB/Zero-JS 2D UI/Shell+Editor/Merkle-FS microkernels (`jot_os_kernel{,_v2,_v3,_v4,_v5,_v6,_v7,_v8,_v9,_v10}.jots`), and language units |
| `tests/` | Modular 3-TU parallel adversarial verification suite (`tests/jot_adversarial_tests.cpp` + `tests/jot_tests_phase5.cpp` + `tests/jot_tests_phase7.cpp` + `tests/jot_test_helpers.hpp` with process-wide `PureToolsCache`, 119 suites + 3,607 Win / 3,604 Linux `--review` checks; supports `--suite <N>`) |
| `scripts/` | Dual-OS builds (`build.ps1`, `build_linux.sh`), 3-stage bootstrap (`bootstrap_stage1.{ps1,sh}`), zero-C++ genesis pure bootstrap (`bootstrap_pure.{ps1,sh}`), browser OS Wasm build (`build_os_web.{ps1,sh}`) & one-command launcher (`run_os_demo.{ps1,sh}`), hygiene & WSL wrappers (`check_hygiene.ps1`, `safe_wsl.ps1`) |
| `docs/` | Architecture, protocol specification, roadmap, phase specs, and benchmark report |

## Verification & Build Commands

```powershell
# Windows x86-64 (MSVC /W4 /WX, 0 warnings)
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
.\bin\jot.exe verify path\to\unit.jots                  # IR + JOT-CERT/6 + JOT-HYBRID/8
.\bin\jot.exe verify path\to\unit.jots --fn helper      # modular single-fn check (--step-limit <N>, --map <.jotmap>)
.\bin\jot.exe link examples\comp_rt_pipeline.jotg [--json]  # JOT-COMP-CERT/1 compositional Merkle DAG proof linker (O(delta) incremental)
.\bin\jot.exe opt examples\opt_redundant_dsp.jots [--write out.jots] [--json]  # JOT-SUPEROPT/1 AI-driven proof-carrying @wave superoptimizer
.\bin\jot.exe view path\to\unit.jots --explain [--json]  # why each tier passed: proof provenance, WCET path, inliner trace
.\bin\jot.exe run app.jots --sandbox .\work --allow stdio,fs_read --record run.jotlog   # sandboxed run + JOT-TRACE/1 capability log
.\bin\jot.exe run --replay run.jotlog                  # deterministic replay of the recorded run
.\bin\jot.exe build app.jots --format pe-exe -o app.exe --emit-map   # host-native auto-probe + AVX-512F widening by default (+ app.exe.jotmap); pass --portable or JOT_PORTABLE=1 for redistributable AVX2, --emit-source out.jots to inspect IR
.\bin\jot.exe specialize examples\dot_f64.jots --probe --verify --format dll -o dot_local.dll [--json]  # M-4 local re-synthesis + auto-widening under pinned JOT-AXIOM/1
.\bin\jot.exe build examples\jot_os_kernel.jots --format elf-kernel -o jot_os.elf --emit-map   # zero-linker QEMU x86-64 verified microkernel (automatically portable)
.\bin\jot.exe morph --bench                              # certified live-morphing benchmark + 5/5 sabotage rejection
.\bin\jot.exe morph --swap base.jots cand.jots [--json] # general-purpose certified morph swap under pinned JOT-AXIOM/1 digest
.\bin\jot.exe morph --demo --port 0                     # interactive zero-CDN live-morphing browser dashboard
.\bin\jot_tests.exe                                     # 119 adversarial suites (--suite <N> for one, --review for full sweep)
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_stage1.ps1
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1   # minimal C++ genesis -> delete C++ -> 22 pure-.jots programs + 14-suite jot test
```

```bash
# Linux x86-64 (GCC 13 -Wall -Wextra -Werror, 0 warnings)
CXX=g++-13 bash scripts/build_linux.sh
./bin/jot verify path/to/unit.jots
./bin/jot_tests
bash scripts/bootstrap_stage1.sh
CXX=g++-13 bash scripts/bootstrap_pure.sh
```

## Engineering Invariants

1. **Zero-trust Minimal TCBs**: Never relax a TCB check (`jot_tcb.hpp`, `jot_arm64_tcb.hpp`, `jot_ptx_tcb.hpp`, `jot_spirv_emit.hpp` `JOT-SPIRV-CERT/1`, `JOT-S1-CERT/1`) or `JOT-HYBRID/8` obligation to make code pass. Fix the code generator or the `@axiom`/`@wave` contract instead.
2. **Stage 0 / Stage 1 Synchronization**: Language, runtime, `DISPATCH_EXT_*`, and inliner changes must stay aligned between `src/` and `stage1/`, preserving the cross-OS fixed point `SHA-256(jotc2) == SHA-256(jotc3)` and Linux Peak RSS budgets (`fft_radix4_f32 <= 768 KiB`, self-compile `<= 1,800 KiB`).
3. **Dual-OS Zero Warnings**: Both MSVC (`/W4 /WX`) and GCC 13 (`-Wall -Wextra -Werror`) must compile cleanly with 0 warnings.
4. **Zero-Bloat Repository Hygiene**: Never commit `bin/`, `.jot-cache/`, `.obj`, `.o`, `.lib`, `.a`, or temporary generator scripts. Run `scripts/check_hygiene.ps1` before committing.
5. **Removable Optimization by Construction**: Keep `L0 @axiom` pure and hardware-agnostic, keep `L1..L3` lowering heuristics disposable and replaceable, and keep the self-hosted verifiers (`jotverify`, `jothybrid`, Minimal TCBs) strictly independent of code-generator tricks so optimizations can be safely stripped and re-synthesized as compute and hardware evolve.
