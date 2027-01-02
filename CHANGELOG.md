# Changelog

[English](CHANGELOG.md) · [日本語](CHANGELOG.ja.md)

All notable changes to **jot** are documented in this file. Each release summary explains what was added, why it matters, and how it is verified.

---

## [v0.5.5] - 2027-01-02 — Default Host-Native Specialization & Sound Zero-Trust AVX-512F Auto-Widening

`v0.5.5` makes host-aware silicon optimization the default experience in `jot build` and adds a sound, zero-trust automatic 256-bit → 512-bit AVX-512F loop-widening pass across both Stage 0 (`src/`) and the pure-`.jots` toolchain (`tools/`) — without relaxing a single Minimal TCB check (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`), preserving Dual-OS zero warnings and the Stage 1 cross-OS fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

### Highlights

- **Default Native Host Auto-Probe & Specialization in `jot build` (`src/jot_main.cpp`, `tools/jot.jots`, `tools/build/jb.jots`)**:
  - Local native x86-64 user-mode builds (`dll`/`pe-exe`/`coff` on Windows; `elf-so`/`elf-exe`/`elf-obj` on Linux) now automatically probe the host CPU, specialize `@silicon[...]`, widen eligible SIMD loops under pinned `L0 @axiom`, and bind `silicon_profile=...` into `JOT-AOT/1`.
  - Added `--portable` (alias for `--cpu portable`), `JOT_PORTABLE=1` environment override, and `--emit-source <out.jots>` (saves the exact specialized IR for auditing or `jothybrid` verification); mutual exclusion (`--portable` with `--cpu` or `--silicon-profile`) fails closed.
  - Cross-OS builds, bare-metal `elf-kernel`, cross-ISA targets (`arm64`, `rv64`, `ptx`, `spirv`, `wasm`), and low-level `tools/jotbuild.jots` remain 100% deterministic and automatically portable so `bootstrap_pure.{ps1,sh}` and release archives stay bit-identical across Windows and Linux.
  - Non-widened native builds keep original `source_sha256` while binding `silicon_profile=...`, preserving full compatibility with `jothybrid orig.jots --binary out`.
- **Sound Zero-Trust Automatic 256-bit → 512-bit AVX-512F Loop Widening (`src/jot_specialize.hpp`, `tools/common/specialize.jots`, `src/jot_hybrid_verify.hpp`)**:
  - Implemented matching canonical source-to-source loop wideners in Stage 0 and pure `.jots` (automatically invoked by both `jot build` native/profile mode and `jot specialize`, reporting `"widened_loops":<N>` in JSON):
    - **Shape 1 (Elementwise, 0 `iter` vars)**: widens `v<8,f32>` (`step 8`) → `v<16,f32>` (`step 16`, `unroll(auto)`) and `v<4,f64>` (`step 4`) → `v<8,f64>` (`step 8`, `unroll(auto)`) with a 0/1-trip `wave.if` residual; sound under **both `strict_ieee` and `bounded_reassoc`** (0-ULP bit-for-bit identical for all `N >= 0`).
    - **Shape 2 (Single-accumulator Reduction, 1 `iter` var)**: widens `fadd`/`ffma` accumulators feeding `reduce.add` **only under `bounded_reassoc`** (never under `strict_ieee`), emitting `reduce.add` + 0/1-trip `wave.if`/`wave.else` residual + scalar `fadd`, sinking `idx.align_down(N, W)` past the 512-bit loop, and inserting `abi.spill_frame(auto, max_scratch=256)` when absent.
    - Switches `no_evex` → `evex_avx512f` **only when `widened_loops > 0`**; falls back cleanly to `@silicon`-only / baseline if any unit-specific constraint rejects the widened candidate.
  - Extended Stage 0 `JOT-HYBRID/8` (`src/jot_hybrid_verify.hpp`) with exact Higham `reduce.add` depths for 512-bit vectors, `wave.if (...) -> (...)` / `wave.else` in `DepthInterp`, and Tier 3 `zero_trip` `hi256_zero` tracking across `vextractf64x4`.
- **Adversarial Suite 119 & Dual-OS Verification (`119 / 119 suites`)**:
  - Added **Suite 119** (`tests/jot_tests_phase7.cpp`) covering default native vs `--portable` / `--cpu portable` / `JOT_PORTABLE=1` / cross-OS / mutual exclusion, profile-driven AVX-512F auto-widening on `axpy_f32` / `dot_f64` / `norm_l2_f64` (pinned `L0 @axiom`, `jotverify` + `jothybrid` + adversarial EVEX rejection against original `no_evex` source), `strict_ieee` reduction non-widening soundness, and conditional live AVX-512F DLL execution across 18 edge lengths `N ∈ {0..100}` (0-ULP bit-exact on `axpy_f32`, `<= 1e-11` and `+0.0` at `N=0` on `dot_f64`).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): `119 / 119` suites PASS, `bootstrap_stage1` fixed point & Linux Peak RSS budgets (`512 / 1,536 KiB`) untouched, `bootstrap_pure` PASS (22 pure-`.jots` programs + 14-suite `jottest`).

---

## [v0.5.4] - 2027-01-02 — `@silicon[...]` Parameterization + Phased AVX-512F EVEX (`M-3`) & Local Re-Synthesis `jot specialize` (`M-4`)

`v0.5.4` completes the final milestones of the `v0.5.x` microarchitecture & specialization roadmap (**`M-3`** and **`M-4`**) across both Stage 0 (`src/`) and the self-hosted pure-`.jots` toolchain (`tools/`), plus fixes the Windows CP1252 CI path-encoding failure on non-ASCII test paths — preserving unchanged zero-trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`), Dual-OS zero warnings, and the Stage 1 cross-OS fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

### Highlights

- **`M-3` — Real `@silicon[...]` Microarchitectural Parameterization & Phased AVX-512F (EVEX / 512-bit ZMM) (`src/` + `tools/{verify,build,hybrid,jotprobe}/`)**:
  - Wired `@silicon[...]` into a 6-target canonical microarchitecture table across Stage 0 (`src/jot_ir.hpp`, `src/jot_tcb.hpp`, `src/jot_wave_compiler.hpp`, `src/jot_x64_encoder.hpp`, `src/jot_hybrid_verify.hpp`) and pure-`.jots` tools (`tools/jotprobe.jots`, `tools/verify/`, `tools/build/`, `tools/hybrid/`): `x86_64.avx2_generic`, `x86_64.avx2_golden_cove`, `x86_64.avx2_zen4`, `x86_64.avx512_generic`, `x86_64.avx512_spr`, and `x86_64.avx512_zen5`.
  - Added target-driven `unroll(auto)` (2 / 4 / 8 based on FMA accumulator width) and `code.dsb_align(auto)` (32B / 64B loop alignment) so the same L0/L2 IR automatically lowers to host-appropriate loop geometry.
  - Added phased **AVX-512F (EVEX / ZMM0..ZMM15, unmasked `k0`)** FP512 support (`v<16,f32>`, `v<8,f64>`, `load.vec<16>`, `store.vec<16>`, `load.vec<8>`/`store.vec<8>` on `f64`, `splat<16,f32>`, `splat<8,f64>`, `fadd`/`fsub`/`fmul`/`fdiv`/`fmin`/`fmax`/`fsqrt`/`ffma`, `reduce.add`/`reduce.max` via `vextractf64x4`, and 64-byte ZMM spill slots).
  - Enforced strict zero-trust EVEX gating across Stage 0 `JOT-CERT/6` (`JOT-EVEX512F/1`), `JOT-HYBRID/8` (512-bit Tier 1 ZMM emulation + Tier 2 64B SMT bounds), pure `jotverify` (`evex_avx512f XOR no_evex`, `ir.avx512_forbidden`), pure `jotbuild` (`emit_exe.jots` strict `evex_head` TCB), and pure `jothybrid` (`xd_evex` + 512-bit ZMM bank): `0x62` EVEX bytes remain strictly hard-rejected (`hazard.evex`) on all `avx2_*` targets and whenever `no_evex` is declared.
- **`M-4` — Official Local Re-Synthesis & Proof Workflow `jot specialize` (`src/jot_main.cpp`, `tools/jot.jots`)**:
  - Added `jot specialize <unit.jots> [--probe | --silicon-profile <host.json>] [--verify] [--format <dll|elf-so|pe-exe|elf-exe>] [-o <out>] [--emit-source <out.jots>] [--json] [--tools-dir <dir>]` to both Stage 0 and the pure-`.jots` unified `jot` driver.
  - Probes the host (or validates a provided `jot.silicon_probe/1` JSON profile), pins the input unit's canonical `JOT-AXIOM/1` digest, rewrites the disposable `@silicon[...]` target (and `no_evex` ↔ `evex_avx512f` when appropriate), re-verifies `JOT-AXIOM/1` digest invariance before compiling, runs verification + profile-provenance AOT build (`--silicon-profile`), and emits a structured `jot.specialize/1` JSON receipt.
- **Windows CI UTF-8 Path Fix & Adversarial Suite 118 (`118 / 118 suites`)**:
  - Fixed the `ci / Windows / MSVC` Suite 115 failure on English CP1252 GitHub Actions runners (`tests/jot_tests_phase7.cpp` now formats non-ASCII paths via `path_to_utf8(p)` instead of `p.string()`).
  - Added **Suite 118** (`tests/jot_tests_phase7.cpp`) covering `M-3` (6 targets, `unroll(auto)`, `code.dsb_align(auto)`, 512-bit EVEX lowering/verification + strict `avx2_*` sabotage rejection + conditional live AVX-512F dot product guarded by `probe_silicon().avx512_os_enabled`) and `M-4` (`jot specialize` across Stage 0 and pure-`.jots`).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): `118 / 118` suites PASS, `bootstrap_stage1` fixed point & Linux Peak RSS budgets (`512 / 1,536 KiB`) untouched, `bootstrap_pure` PASS (22 pure-`.jots` programs + 14-suite `jottest`).

---

## [v0.5.3] - 2027-01-02 — Pure Zero-Trust GPU Runtime (`G-1`), PTX TensorCore/WarpShuffle (`G-2`) & General-Purpose `jot morph --swap` (`M-5` / `D-2b`)

`v0.5.3` completes the remaining high-priority GPU and live-morphing milestones from real-world pure-`jot` LLM training feedback (`G-1`, `G-2`, `D-2b` / `M-5`) across both Stage 0 and the self-hosted pure-`.jots` toolchain — preserving unchanged zero-trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-PTX-CERT/1`), Dual-OS zero warnings, and the Stage 1 cross-OS fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

### Highlights

- **`G-2` — Pure `jotc_ptx` TensorCore MMA, `cp.async` & Warp Shuffle (`src/` + `tools/ptx/`)**:
  - Extended pure `tools/ptx/` (`ptx_ir.jots`, `ptx_codegen.jots`, `ptx_tcb.jots`) and Stage 0 (`src/jot_tcb.hpp`, `src/jot_ptx_compiler.hpp`) with BF16/FP16 TensorCore MMA (`gpu.mma_m16n8k16_bf16`, `gpu.mma_m16n8k16_f16`), asynchronous shared-memory barriers (`gpu.cp_async_commit`, `gpu.cp_async_wait_all`), and warp-level shuffles (`gpu.shfl_xor`, `gpu.shfl_down`).
  - Pure `jotc_ptx` certifies both `kernels/gpu_tensorcore_gemm_bf16.jots` and `kernels/gpu_tensorcore_gemm_bf16_tiled.jots` on `sm_89` (`VERIFIED JOT-PTX-CERT/1`), rejects `sm_75` fail-closed, and matches Stage 0 bit-for-bit on CPU CTA/warp emulation (identical `cert_digest`).
- **`G-1` — Pure-Toolchain & Standalone `@cap.grant(gpu)` + Pre-Loaded PTX Runtime (`src/` + `tools/{verify,build,hybrid}/`)**:
  - Added 5 low-overhead pre-loaded GPU capability ops (`CapOpId 113..117`: `cap.gpu_load_ptx`, `cap.gpu_launch`, `cap.gpu_sync`, `cap.gpu_memset32`, `cap.gpu_unload`) alongside `cap.gpu_info`..`cap.gpu_dispatch_ptx` (`84..89`) across Stage 0, `jotverify`, `jotbuild` (`pe-exe`/`elf-exe` standalone zero-libc `DISPATCH_EXT2`), and `jothybrid` (Tier 1/2/3).
  - Supports up to **16 kernel arguments**, `f64` scalar args (kind `5`), packed VRAM byte sub-slice offsets `(byte_off << 8) | kind` with overlap/alias rejection (`cap.gpu_alias`), generation-tagged module/buffer handles, and fail-closed `JOT-PTX-CERT/1` / standalone PTX verification (`cap.gpu_cert_denied`), with dynamic CUDA (`nvcuda.dll` / `libcuda.so.1`) and deterministic CPU fallback (`CUDA_VISIBLE_DEVICES=-1`).
  - Fixed Linux PIE `elf-exe` startup gate relocation mask (`0x001FFFDF`) in `tools/build/jb.jots` and `tools/hybrid/bin_extract.jots` so standalone `@cap.grant(gpu)`-only binaries execute cleanly under PIE ASLR.
- **`M-5` (`D-2b`) — General-Purpose `jot morph --swap` API (`src/jot_morph.hpp`, `src/jot_main.cpp`, `tools/jotmorph.jots`, `tools/morph/engine.jots`)**:
  - Added `jot morph --swap <baseline.jots> <candidate.jots> [--json]` to both Stage 0 and pure `jotmorph` / unified `jot` driver for arbitrary user `@unit`s.
  - Pins the baseline's canonical `JOT-AXIOM/1` digest, verifies and W^X-seals Generation 1, then gates the candidate through `JOT-AXIOM/1` digest equality (`morph.axiom_mismatch` fail-closed before compiling), full IR/TCB/Hybrid verification, sealed W^X `RW -> RX` loading, and atomic generation swap (`jot.morph.swap/1` JSON schema).
- **Adversarial Suite 117 & Dual-OS Verification (`117 / 117 suites`)**:
  - Added **Suite 117** (`tests/jot_tests_phase7.cpp`) covering `G-2`, `G-1`, and `M-5` across Stage 0 and pure-`.jots` tools (CPU-only zero-GPU deterministic execution).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): `117 / 117` suites PASS, `bootstrap_stage1` fixed point & Linux Peak RSS budgets (`512 / 1,536 KiB`) untouched, `bootstrap_pure` PASS (22 pure-`.jots` programs + 14-suite `jottest`).

---

## [v0.5.2] - 2027-01-02 — LLM & GPU Pipeline Usability, Soundness & PTX Op Parity (`S-1`..`S-3`, `G-3`, `V-1`, `D-1`, `D-2a`, `D-3`, `D-4`)

`v0.5.2` delivers 9 high-impact items from real-world pure-`jot` LLM training and GPU compute feedback (`S-1`..`S-3`, `G-3`, `V-1`, `D-1`, `D-2a`, `D-3`, `D-4`) across both Stage 0 and the self-hosted pure-`.jots` toolchain — preserving unchanged zero-trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-PTX-CERT/1`), zero warnings on Dual-OS, and the Stage 1 cross-OS fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

### Highlights

- **Soundness & Modular Verification (`S-1`, `S-2`, `S-3`, `V-1`)**:
  - **`S-1`**: Hardened `proof.stack_bound(auto)` across Stage 0 (`src/jot_desugar.hpp`) and pure `tools/common/desugar.jots` with conservative Win64/SysV frame/spill/alignment headroom and explicit local-buffer accounting; added `-I <dir>` and `$JOT_LIB_PATH` search paths to `tools/jotdesugar.jots`.
  - **`S-2`**: Enforced function-wide cross-branch SSA duplicate rejection (`ir.dup_ssa`) with exact `(first defined at line <L1>)` diagnostics in both Stage 0 (`src/jot_tcb.hpp`) and pure `tools/verify/verify_ir.jots`.
  - **`S-3`**: Fixed `jot verify <file> --only <fn>` in `tools/jot.jots` so `@import "lib/..."` resolves consistently across modular single-function verification and transparent desugaring.
  - **`V-1`**: Added `--only <fn>` alias (matching `--fn`), `--step-limit <N>`, and `--allow-deferred` forwarding/help to pure `tools/jothybrid.jots` and `tools/jot.jots`.
- **PTX Op Parity & UTF-8 BOM Tolerance (`G-3`, `D-1`)**:
  - **`G-3`**: Achieved CPU/PTX parity in both Stage 0 (`src/jot_ptx_compiler.hpp` + `src/jot_ptx_tcb.hpp`) and pure `tools/ptx/` (`ptx_ir.jots`, `ptx_codegen.jots`, `ptx_tcb.jots`): `flog.fast` (0-ULP `strict_ieee` matching CPU `LogFast`, plus `lg2.approx.f32 * ln2` under `bounded_reassoc` strictly gated by `allow_approx` in `JOT-PTX-CERT/1`), scalar/bitcast casts (`cast.u32_to_f32`, `cast.u64_to_f32`, `cast.u64_to_f64`, `cast.i64_to_f32`, `cast.u32_to_f64`, `cast.f32_to_u32_trunc`, `cast.f32_to_u64_trunc`, `cast.f64_to_u64_trunc`, `cast.bitcast_{f32_to_u32,u32_to_f32,f64_to_u64,u64_to_f64}`), and `true` / `false` / `const.bool` literals.
  - **`D-1`**: Transparent UTF-8 BOM (`EF BB BF`) skipping across Stage 0 and pure parsers, desugarers, and `jotc_ptx` lexers/TCBs.
- **Ergonomics & Release Packaging (`D-2a`, `D-3`, `D-4`)**:
  - **`D-2a`**: Bundled `kernels/morph/*.jots` into Linux and Windows release archives (`.github/workflows/release.yml`) and fixed Windows backslash path detection in `tools/morph/engine.jots`.
  - **`D-3`**: Added side-effect discard surface syntax (`_:T = <rhs>` and `wave.drop(...)`) in Stage 0 and pure `jotdesugar`.
  - **`D-4`**: Added line-number-preserving multi-line `@axiom` / `@fn` signature joining in Stage 0 and pure `jotdesugar`.
- **Adversarial Suite 116 & Dual-OS Verification (`116 / 116 suites`)**:
  - Added **Suite 116** (`tests/jot_tests_phase7.cpp`) verifying all 9 items across Stage 0 and pure-`.jots` tools, including 32-lane 0-ULP CPU vs. Stage 0 PTX vs. Pure `jotc_ptx` emulation parity for `flog.fast`.
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): `116 / 116` suites PASS, `bootstrap_stage1` fixed point & Linux Peak RSS budgets (`512 / 1,536 KiB`) untouched, `bootstrap_pure` PASS (22 pure-`.jots` programs + 14-suite `jottest`).

---

## [v0.5.1] - 2027-01-02 — Production Hardening (`F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`) & `M-2` Pure `jot probe` / Profile-Driven Builds

`v0.5.1` resolves all 11 items from the post-`v0.5.0` real-world feedback audit (`F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`) and delivers **`M-2`** — the pure-`.jots` Ring-3 silicon auto-prober (`tools/jotprobe.jots`, `jot probe [--json]`) and opt-in profile-driven builds (`jot build --cpu native` / `--silicon-profile <host.json>`) verified by the unchanged zero-trust Minimal TCBs, `JOT-HYBRID/8`, and cross-OS Stage 1 fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

### Highlights

- **Stage A — P0 Security, Soundness & ABI Fixes (`F-1`..`F-5`)**:
  - **`F-1`**: Hardened Windows `.cmd`/`.bat` launch in `cap.proc_spawn` against shell metacharacter injection (`&`, `|`, `^`, `<`, `>`, `%`, `!`, newlines).
  - **`F-2`**: Full UTF-8 non-ASCII path support (UTF-8 ↔ UTF-16LE conversion on Windows; native UTF-8 on Linux) across `cap.fs_read`, `cap.fs_write`, `cap.mmap_open_ro`, and `cap.self_exe_path`.
  - **`F-3`**: Raised `tools/jotopt.jots` limits to `65,536` lines / `4 MiB` with fail-closed `capacity_exceeded` reporting instead of silent truncation.
  - **`F-4`**: Enforced fail-closed `ensures` verification on capability-bearing units (`@cap.grant(...)`) in both Stage 0 and pure `jotverify`.
  - **`F-5`**: Fixed 6-argument C ABI FFI callback trampolines (`cap.ffi_callback_addr(<fn>)`) on Win64 (`[rsp+40]`/`[rsp+48]`) and SysV AMD64 (`r8`/`r9`), and expanded user callback capacity to 64 with `ffi_open` handle deduplication.
- **Stage B — Pure-Toolchain Parity, Scale & Stdlib Accuracy (`R-1`..`R-4`, `C-1`..`C-2`)**:
  - **`R-1`**: Full pure-`.jots` (`jotverify` + `jotbuild` + `jothybrid`) parity for `flog.fast`, `vec.shuffle`, `cast.v8f32_{lo,hi}_to_v4f64`, `cast.v4f64_to_v8f32`, vector `bit.shl`/`shr`/`sar`, `cast.f32_to_f16`, `cast.f16_to_f32`, and `cast.i32_to_f64`.
  - **`R-2`**: Expanded `jothybrid` region tracking past 112 regions, enabled `@const` table DCE in `jotbuild`, and added full `call.table` lowering/verification parity.
  - **`R-3`**: Fixed `jotdesugar --tree` temporary `*.ds.tmp.jots` cleanup, raised `@enum` capacity past 128 items, and deduplicated relative `@import` paths (`./leaf.jots` == `leaf.jots`).
  - **`R-4`**: Completed 0-ULP `< 1e-323` subnormal & tie-to-even rounding in `lib/strconv.jots` `strconv_parse_f64` (bit-exact vs. `std::strtod`).
  - **`C-1` / `C-2`**: Enabled `jothybrid` verification of `@cap.grant(none)` `pe-exe`/`elf-exe` binaries with helper `@fn`s and direct `region.slice -> cap.*` arguments; tightened `jotverify` type/proof/return/SSA checks while preserving freestanding HAL ops (`examples/jot_os_kernel_v7.jots`); added explicit capacity diagnostics in `jotbuild` (`ERROR 5`/`7` incl. `ffi_callbacks 65 > 64`) and `jothybrid`; updated `skills/jot/SKILL.md`.
- **Stage D — `M-2`: Pure-`.jots` `jot probe` & Opt-In Profile-Driven Builds**:
  - Added `cap.cpu_probe` (`CapOpId 112`, gated by `clock`, zero OS syscalls/imports — executes Ring-3 `CPUID`, `XGETBV(0)`, and cache-hierarchy leaf queries into a 128-byte record) across Stage 0, `jotverify`, `jotbuild`, and `jothybrid`.
  - Created pure-`.jots` `tools/jotprobe.jots` (22nd pure bootstrap program, `jotverify` 0 deferred, `jothybrid VERIFIED`): probes CPUID topology, AVX2/FMA3/AVX-512/BMI2, L1D/L2/L3 cache hierarchy, and live AVX2 4-way `ffma` + L1D bandwidth micro-probes, emitting `jot.silicon_probe/1` JSON (`jot probe --json`) with derived `gemm_blocking` (`mr`, `nr`, `kc`, `mc`, `nc`) and `recommended_silicon`.
  - Added opt-in `jot build --cpu portable|native` and `--silicon-profile <host.json>` in both Stage 0 (`src/jot_main.cpp`) and pure toolchain (`tools/jot.jots` + `tools/jotbuild.jots`): default `jot build` remains 100% deterministic, bit-identical portable AVX2 (`default == --cpu portable`), while `--cpu native` / `--silicon-profile` validate profiles fail-closed, bind `silicon_profile=...` into `JOT-AOT/1` (covered by `record_sha256=`), and pass unchanged `jothybrid` verification.
- **Adversarial Suite 115 & Dual-OS Verification (`115 / 115 suites`)**:
  - Added **Suite 115** (`tests/jot_tests_phase7.cpp`) covering `F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`, and `M-2` across both Stage 0 and pure-`.jots` tools.
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): `115 / 115` suites PASS, `bootstrap_stage1` fixed point & RSS budgets untouched, `bootstrap_pure` PASS (22 pure-`.jots` programs + 14-suite `jottest`).

---

## [v0.5.0] - 2027-01-01 — Application-Scale Soundness, Scale Ceilings, Native OS/FFI, SIMD/Optimizer & Glaux 394k-LOC Case Study

`v0.5.0` completes all 13 items from the application-scale feedback audit (`S-1`..`S-6`, `P-1`..`P-4`, `D-1`..`D-3`) plus microarchitecture groundwork **`M-1`** (found during the ~394k-LOC pure-`.jots` rewrite of the **Glaux** AI DAW), while preserving the zero-trust Minimal TCBs, `JOT-HYBRID/8`, and the cross-OS Stage 1 self-hosting fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`, Linux Peak RSS `<= 768 KiB` / `<= 1,800 KiB`).

### Highlights

- **Stage 1 — P0 Verification & Desugar Soundness (`S-1`..`S-5`, Suite 111)**:
  - **`S-1`**: Dynamic `region.slice_mut` offset/len SMT verification + `const.load` dynamic bounds parity across Stage 0 and pure `jotverify`.
  - **`S-2`**: Fail-closed `ensures` verification in pure units (rejecting unverified `ensures` clauses instead of silently skipping them).
  - **`S-3`**: `cap.win_present` framebuffer dimension/size bounds checks (`width * height * 4 <= len`) in both Stage 0 and pure `jotverify`/`jothybrid`.
  - **`S-4`**: Exact BigInt IEEE-754 floating-point & `ffma` emulation in `tools/hybrid/tier1_emu.jots` (fixing 1-ULP rounding edge cases vs. hardware FMA3).
  - **`S-5`**: 4,096-entry `@const` table limit in `jotdesugar`, unary `-` handling in `eval()`, and recursive `--tree` desugaring across `@import` graphs.
- **Stage 2 — Acceptance Parity, Dead-Function DCE & Scale Ceilings (`S-6`, `P-1`, Suite 112)**:
  - **`S-6`**: Full Stage 0 / pure-tool acceptance parity for `fexp.fast`, multi-value `wave.case`, `wave.for`, and numeric casts (`cast.u32_to_f64`, `cast.i64_to_f32`, `cast.bf16_to_f32`, `cast.f32_to_bf16`).
  - **`P-1`**: Reachability-driven dead-function DCE in `jotbuild` and raised application-scale ceilings: 256 `@import` files, call depth 64 / 64 KiB cumulative stack, 28K symbols (`jotbuild`), and 32 MiB `jothybrid` scratch banks.
- **Stage 3 — Native OS/GUI Capabilities & Practical FFI (`P-2`, `P-3`, Suite 113)**:
  - **`P-2`**: Official standalone samples (`app_standalone_desktop`, `app_standalone_bf16_mmap`) green end-to-end; stereo PCM audio ring support in `cap.win_audio_write`; UTF-8 paths + exclusive file locking + unconfined read-only `mmap`; new `cap.self_exe_path` (`CapOpId 111`); up to 20 concurrent child processes + `.cmd` launch support in `cap.proc_spawn`.
  - **`P-3`**: Arbitrary user `@fn` C ABI FFI callbacks via `cap.ffi_callback_addr(<fn_name>)` (trampolines verified across Stage 0, `jotverify`, `jotbuild`, and `jothybrid`), 512 Windows FFI symbol slots with handle deduplication, and `GetLastError()` preservation in `cap.last_error()`.
- **Stage 4 — Optimizer, SIMD/Codegen, Diagnostics & Stdlib (`P-4`, `M-1`, `D-1`..`D-3`, Suite 114)**:
  - **`P-4` / `M-1`**: Fixed `tools/jotopt.jots` `const.load` LICM bug and >1,024-char line truncation; eliminated redundant `+ 0.0` / `+ 0` in `eval()` while preserving `-0.0` sign bits (`fmul(%x, 1.0)`); added `vec.shuffle`, `splat<8,u32>`, vector `bit.shl`/`shr`/`sar`, `cast.v8f32_{lo,hi}_to_v4f64`, `cast.v4f64_to_v8f32`, `flog.fast` (`f32` & `v<8,f32>`), compact 10-inst branchless 0-ULP `u64_to_fp`, `cmp.*(lit, lit)`, `cast.bitcast_u64_to_f64(lit)`, and constant-folded `wave.if` dead-arm elimination (`if_const` in `tools/build/codegen_x64.jots`).
  - **`D-1`**: `jothybrid` now verifies `@cap.grant(none)` standalone `pe-exe`/`elf-exe` binaries (auto-initializing `r9 = &KernelCtx` in `em_direct`), recognizes `test reg, reg` + `jb` 0-trip `wave.for` headers, raises default step limits (`3M -> 10M` IR / `12M -> 40M` machine), adds explicit `tcb.inst_limit` (>262,144 insts), and reports truthful `tier1.step_limit` / `cap.call_budget` when all differential runs exhaust budgets. Documented in [docs/JOTHYBRID_MOCK_SPEC.md](docs/JOTHYBRID_MOCK_SPEC.md).
  - **`D-2`**: Actionable diagnostics (`ir.unknown_callee` prints callee name; `jotbuild` `ERROR 5` explains `dll/elf-so requires @cap.grant(none)`; `ERROR 8` prints failing `fn=<name>`); transitive cross-`@import` `proof.stack_bound(auto)`; const-only `@import` files; automatic `\xNN` escaping for raw UTF-8 in `utf8("...")`; parameter/const LHS in `proof.bounds(...)`; reachability-scoped `ir.cap_ungranted` (unreachable imported `@fn`s no longer fail); raised pure-tool ceilings (`@const` 256 KiB, `local.buf` 8 KiB / 16 KiB frame).
  - **`D-3`**: Upgraded `lib/strconv.jots` `strconv_parse_f64` to 128-bit Eisel-Lemire (`imul.hi_u64` 192-bit product, tie-to-even, subnormals, 0-ULP exact vs. `std::strtod`, `jotverify` 0 deferred); modeled `region.slice` / `region.slice_mut` extents in `tools/verify/sat_smt.jots` so `region.slice_mut` + `cap.arena_{read,write}` verifies with 0 deferred.
- **Documentation & Case Study**:
  - Added the **Glaux AI DAW** (~394k LOC / 462 files / 29 verified units) real-world case study and comparison visual (`docs/assets/jot-case-study-glaux.svg`) to `README.md` and `README.ja.md`.
  - Recorded `v0.5.x` microarchitecture & `@silicon` roadmap (`M-2`..`M-5`: pure `jot probe --json`, `--cpu native` / `--silicon-profile`, parameterized `@silicon[...]` + phased AVX-512, `jot specialize`, general `jot morph` API) in `docs/ROADMAP.md`.
- **Dual-OS Verification (`114 / 114 suites`)**:
  - Windows MSVC (`/W4 /WX`, 0 warnings): full `114 / 114` adversarial suites PASS, `bootstrap_pure.ps1` PASS (21 pure-`.jots` programs, 14-suite `jottest`).
  - Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings): full `114 / 114` adversarial suites PASS, `bootstrap_stage1.sh` cross-OS fixed point & RSS budgets PASS, `bootstrap_pure.sh` PASS.

---

## [v0.4.13] - 2026-12-29 — Stage F: Ergonomics, Diagnostics & `@fn`-Wide Optimization (`D-1`, `D-2`, `D-3`)

`v0.4.13` completes Stage F — the final stage of the `JOT_FEEDBACK_V049.md` roadmap (**`D-1`** `jothybrid` 8192 cap call budget, dedicated `cap.call_budget` diagnostic, and `--fn <name>` live differential execution; **`D-2`** unsigned big-`u64` constants, transitive call-graph `proof.stack_bound(auto)`, cross-`@import` `@const`/`@enum`/`@layout` sharing, transparent auto-desugar in pure `jot verify`/`jot build`, `cast.f32_to_u64_trunc` + `region.slice`/`region.slice_mut` end-to-end parity, and clean `jotbuild` spacing/`call_depth > 64` diagnostics; **`D-3`** `@fn`-wide dead-pure elimination, LICM, and desugared `axiom_digest` parity in `jotopt`), completing all 12 items (`V-1`..`V-5`, `A-1`..`A-4`, `D-1`..`D-3`) while preserving cross-OS Stage 1 fixed-point parity and Minimal TCB / `JOT-HYBRID/8` soundness.

### Highlights

- **`D-1` `jothybrid` Cap Call Budget & `--fn <name>` Live Differential Runs**:
  - Raised Tier 1 capability call budget in `tools/hybrid/tier1_emu.jots` from `4096` to `8192` and added dedicated `cap.call_budget` diagnostics (`"capability call budget exceeded (8192)"` in `tools/hybrid/bin_extract.jots`) so budget exhaustion is never misreported as `cfg.zero_trip`.
  - Updated `--fn <name>` modular verification in `tools/hybrid/tier1_emu.jots` to execute live Tier 1 differential runs (`min(budget, 8)`, reporting `diff_runs > 0`) against the target function's machine code instead of `0 differential runs`.
- **`D-2` Inline Desugaring, Auto-Stack, Cross-`@import` Sugar, `cast.f32_to_u64_trunc` + `region.slice[_mut]` Parity & Diagnostics**:
  - **`D-2a` Unsigned MSB-Set `u64` Constants**: Fixed `src/jot_desugar.hpp` and `tools/common/desugar.jots` so `@const u64` values with bit 63 set (`0xFFFFFFFFFFFFFFFF`, `0x8000000000000001`) emit unsigned decimal literals instead of signed negative numbers.
  - **`D-2b` Transitive `proof.stack_bound(auto)`**: Replaced fixed `1024 B` placeholder expansion with a 3-pass call-graph stack analyzer (`ds_pass4_stack` in `tools/common/desugar.jots` + `src/jot_desugar.hpp`) accounting for `local.buf` frame bytes, callee stack bounds across arbitrary call chains, and safety headroom.
  - **`D-2c` Cross-`@import` `@const`/`@enum`/`@layout` Sharing**: Added recursive `@import` sugar declaration collection (`collect_sugar_decls`/`collect_imported_sugar` in `src/jot_desugar.hpp` & `src/jot_ir.hpp`, and `tools/jotdesugar.jots`) so constants, enums, and layouts defined in imported modules expand transparently in importers.
  - **`D-2d` Transparent Auto-Desugar in Pure `jot`**: Hooked `jo_ds_maybe` / `jo_ds_cleanup` into `jo_cverify` and `jo_build` inside `tools/jot.jots` so `jot verify` and `jot build` accept sugared `.jots` sources directly without invoking `jotdesugar` manually and clean up temporary files automatically.
  - **`D-2e` `cast.f32_to_u64_trunc` & `region.slice` / `region.slice_mut` Parity**: Implemented saturating `cast.f32_to_u64_trunc` across Stage 0 (`src/jot_wave_compiler.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_arm64_wave_compiler.hpp`) and pure tools (`tools/build/{lexer,codegen_x64}.jots`, `tools/hybrid/{bin_extract,tier1_emu}.jots`), and added zero-overhead `region.slice`/`region.slice_mut` codegen, mutability/SMT bounds verification (`tools/verify/{vlib,sat_smt,verify_bounds,verify_scalar_bounds}.jots`), and live slice redirection in `tools/hybrid/tier1_emu.jots`.
  - **`D-2f` `jotbuild` Diagnostics**: Fixed trailing space formatting after `stack=... B > limit=... B` and `wcet=... > budget=...` and added explicit `(call_depth=<N> > 64) ` reporting via dedicated `Work[121174]` in `tools/build/emit_exe.jots`.
- **`D-3` `@fn`-Wide `jotopt` & Desugared `axiom_digest` Parity**:
  - Upgraded pure-`.jots` `tools/jotopt.jots` buffer capacities (`262144` bytes / `2048` lines), fixed `jo_hash_axiom` to locate start-of-line `@axiom ` with brace-depth tracking and full-size SHA-256 hashing on desugared multi-`@fn` files, and extended dead-pure elimination and indent-agnostic LICM (`jo_dce_block`, `jo_licm_hoist`) across all `@fn` helper blocks as well as `@wave`.
- **Adversarial Suite 110 (`kTotalSuites = 110`)**:
  - Added **Suite 110** (`tests/jot_tests_phase7.cpp`, 16 checks covering `D-1a/b/c`, `D-2a/b/c/d/e/f`, and `D-3` across both Stage 0 and pure-`.jots` tools, including live native execution and adversarial mutability/OOB/budget/call-depth rejection).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings, Suites 110/109/108/107/106/105/85/57 PASS) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings, Suites 110/109/108/107/106/105/85/57 PASS, `bootstrap_pure.sh` **76/76 PASS**, bit-identical cross-OS Stage 1 fixed points).

---

## [v0.4.12] - 2026-12-29 — Stage E2: Rich Native GUI/Audio, `jothybrid` `win`/`mmap`/`atomic` & Practical External FFI (`A-2`, `A-3`)

`v0.4.12` completes Stage E2 of the `JOT_FEEDBACK_V049.md` roadmap (**`A-2`** full native window input events, real-time OS PCM audio playback & pacing, pure-`.jots` `jothybrid` verification of `win`/`mmap`/`atomic`, and official example parity; **`A-3`** practical external C ABI FFI with 12 mixed int/`f64`/pointer arguments, bounds-checked region pointers, C ABI callback trampolines, and function-pointer calls), preserving cross-OS Stage 1 fixed-point parity and Minimal TCB / `JOT-HYBRID/8` soundness.

### Highlights

- **`A-2` Rich Native GUI/Audio, `jothybrid` `win`/`mmap`/`atomic` & Official Samples**:
  - Extended `cap.win_*` across both Stage 0 (`src/jot_cap_native.hpp`) and standalone zero-libc AOT (`src/jot_aot_exe_runtime.hpp`, regenerated `DISPATCH_EXT2_{WIN,LINUX}` in `tools/build/emit_exe.jots`) with 9 input event kinds (`KeyDown`, `KeyUp`, `MouseMove`, `MouseDown` L/R/M, `MouseUp`, `Quit`, `Char` via `WM_CHAR`/`TranslateMessage`, `MouseWheel`, `Resize` + Shift/Ctrl/Alt modifiers) and real OS 48 kHz 16-bit mono PCM audio playback (Windows lazy `winmm.dll` `waveOut*`, Linux lazy `libasound.so.2` ALSA `snd_pcm_*`) with deterministic real-time pacing (`flags & 2`, Win32 `Sleep` / Linux `SYS_nanosleep` while keeping `flags == 1` headless fast).
  - Extended pure-`.jots` `jothybrid` (`tools/hybrid/{bin_extract,x64_dec,tier1_emu,tier2_smt}.jots`) to verify `win` (`1<<18`, ops `72..76`), `mmap` (`1<<19`, ops `77..80`), `gpu` (`1<<20`), `atomic` (`kCapParallel`, ops `81..82`), and FFI ops `107..110` across all 3 tiers (Tier 1 differential, Tier 2 QF_BV capability proofs, Tier 3 CFG/loop termination) while rejecting missing/tampered `@cap.grant(...)` headers.
  - Added `cast.bf16_to_f32` / `cast.f32_to_bf16` codegen (`gen_bf16` in `tools/build/codegen_x64.jots`) so pure `jotbuild` compiles `examples/app_standalone_bf16_mmap.jots` end-to-end; verified all 5 official examples (`app_standalone_desktop`, `app_standalone_bf16_mmap`, `app_stdlib_pack`, `app_native_desktop`, `app_native_llm`).
- **`A-3` Practical External C ABI FFI (`CapOpId 107..110`, Explicit Untrusted Boundary)**:
  - Added 4 new FFI capability ops across Stage 0 (`src/jot_ir.hpp`, `src/jot_aot_emit.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_aot_exe_runtime.hpp`) and pure-`.jots` toolchain (`tools/verify/{vlib,verify_ir,sat_smt}.jots`, `tools/hybrid/`, `tools/build/{lexer,emit_exe,jb}.jots`):
    - `cap.ffi_call_ex(sym, Args, argc, fp_mask)` & `cap.ffi_call_ptr(fn_ptr, Args, argc, fp_mask)`: up to 12 mixed integer/`f64` XMM/pointer arguments (Win64 + SysV AMD64) and optional `f64` XMM return (`fp_mask >> 63`), plus standalone zero-libc Win64 AOT dispatch.
    - `cap.ffi_region_ptr(Reg, byte_off, byte_len)`: strict writable bounds-checked pointer extraction (including empty-slice region validation + static bit-precise SMT slice bounds verification in both Stage 0 and pure `jotverify`).
    - `cap.ffi_callback_addr(mode)`: 4 certified C ABI callback trampolines (`0: cmp_i64_asc`, `1: cmp_i64_desc`, `2: cb_add2`, `3: cb_store_ctx`) usable directly with OS `qsort` and callback-driven C APIs.
  - Fixed a real soundness gap caught by Suite 109 in `tools/verify/sat_smt.jots` (stale `VL_TEXT` upper bound `22294 -> 23385` and unconditional SMT slice bounds queries for `'r'`/`'w'` signatures including `cap.ffi_region_ptr`).
- **Adversarial Suite 109 (`kTotalSuites = 109`)**:
  - Added **Suite 109** (`tests/jot_tests_phase7.cpp`: 31 checks Win / 28 checks Linux covering all 9 window events, headless vs paced PCM audio in Stage 0 and standalone AOT, pure `jothybrid` on `win`/`mmap`/`atomic` + missing-cap tamper rejection, all 5 official examples, and live OS `pow`/`snprintf`/`qsort`/callback/`ffi_call_ptr`/static OOB rejection across Stage 0 + standalone pure-`.jots` `pe-exe`).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings, Suites 109/108/105/99/57 PASS, `bootstrap_pure.sh` **76/76 PASS**, bit-identical cross-OS Stage 1 fixed points).

---

## [v0.4.11] - 2026-12-29 — Stage E1: Scale Limits, Multi-Unit Linked Exe & All 32 Stdlib Modules Green (`A-1`, `A-4`)

`v0.4.11` completes Stage E1 of the `JOT_FEEDBACK_V049.md` roadmap (**`A-1`** scale limits & multi-unit `.jotg` single-executable builds, **`A-4`** all 31 hosted `lib/*.jots` modules verified with 0 deferred + `net_baremetal` fixed + auto-relative `<exe_dir>/lib/` + `vfont`/`gfx2d` fixes), keeping `stage1/` untouched to preserve cross-OS Stage 1 fixed-point parity and Linux Peak RSS budgets, and without relaxing any Minimal TCB or `JOT-HYBRID/8` obligation.

### Highlights

- **`A-1` Scale Limits & Multi-Unit `.jotg` Single-Executable Build**:
  - Raised `tools/build/` (`jotbuild`) scale capacities with mathematically disjoint `Work`/`Out` maps (zero `.jotmap` collision): `slots` `480 -> 2,048`, `ir_alloc` `2,040 -> 3,500`, `new_vreg` `512 -> 1,024` (16-word interference rows), `local.buf` `4 -> 16`, `@const` tables `255 -> 1,024`, const pool `256 KiB -> 1.5 MiB`, `abi.call_graph` `max_depth` `16 -> 64` (synchronized with Stage 0 `src/jot_tcb.hpp` `kCallGraphMaxDepth = 64`), and `e_jump` relocated to `Out[470016]`.
  - Raised `tools/hybrid/` (`jothybrid`) capacities: `256 -> 2,048` functions (`.jotmap` and Tier 1 function tables), call depth `16 -> 64` (`tc_calls`/`tc_run` & interpreter stack), accurate `tier1.unsupported` classification when static `@axiom` region totals exceed the 7.27 MiB Tier 1 page-table bank (still `REJECTED` exit 1), and sound abstract dataflow meet for `rbp` `fp_valid` at control-flow joins in `tools/hybrid/x64_dec.jots` (preserving strict `sp_depth` `tcb.stack_join` rejection while fixing `elf-so` `std/x509` false positives when `rbp` is reused as a GPR after `local.buf` address calculation).
  - Implemented multi-unit `.jotg` single-executable linking in `tools/jot.jots` (`jo_graph_link_exe`, `jo_g_merge_pass`): `jot build app.jotg --format pe-exe|elf-exe -o app` verifies the DAG via `jotlink`, merges dependency `@import`/`@const`/`@type`/`@fn` into the entry unit, runs strict `jotverify`, and builds a single certified native executable.
- **`A-4` All 32 `lib/*.jots` Modules Verified (0 Refuted, 0 Deferred), Auto-Relative `<exe_dir>/lib/` & `vfont`/`gfx2d` Fixes**:
  - Audited and fixed all 32 `lib/*.jots` modules (`bytes`, `cli`, `deflate`, `regex`, `sort`, `spatial`, `tls13`, `x509`, `fft`, `https_client`, `vfont`, `gfx2d`, plus 6 genuine `u64`-wrap buffer-overflow fixes in freestanding `lib/net_baremetal.jots`): all **31/31 hosted stdlib modules** now pass strict 0-deferred `jotverify` (and key modules pass `jotbuild` + `jothybrid` on both Windows `dll` and Linux `elf-so`). Removed obsolete `--allow-deferred` flags for `jotos`, `cli_zpack`, and `app_kvdb`.
  - Fixed `lib/vfont.jots` glyph table off-by-1 count on `'3'` (which had shifted `'4'..'M'` and broken `'G'`/`'L'`/`'K'`), closed `'0'`, added `vfont_draw_text_long` (`max_steps = 1024`), and extended `lib/gfx2d.jots` (`gfx_rect` `512 -> 4096`, `gfx_clear` `65536 -> 16777216`, `gfx_line` `1024 -> 4096`, plus `gfx_text`).
  - Added automatic `<exe_dir>/lib/` and `<parent_of_exe_dir>/lib/` discovery (`jo_pack_auto_incs`) in `tools/jot.jots` and full `-I` / `JOT_LIB_PATH` / `std/` resolution in `tools/jotlink.jots`, so `jot verify` / `jot link` / `jot build` resolve `@import "std/..."` out-of-the-box with zero `-I` flags or environment setup.
- **Adversarial Suite 108 (`kTotalSuites = 108`)**:
  - Added **Suite 108** (`tests/jot_tests_phase7.cpp`, 48 checks: 616 fns, call depth 32, 900 ops/fn, 400 live SSA, 500 `@const` tables + 540 KiB pool, all 31 hosted stdlib modules strict 0-deferred + hybrid verification, live `vfont`/`gfx2d` rendering verification, and isolated auto-relative `<exe_dir>/lib/` + multi-unit `.jotg` single-exe build & execution).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings, **108/108 suites PASS**) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings, Suites 108/107/99/95/58/56 PASS, `bootstrap_pure.sh` **76/76 PASS**, bit-identical cross-OS `jothybrid` & Stage 1 fixed points).

---

## [v0.4.10] - 2026-12-29 — Stage D: P0 Verification & Codegen Soundness (`V-1`..`V-5`)

`v0.4.10` resolves all five P0 soundness & verifier-parity findings (`V-1`..`V-5`) from the external real-world `jot-test` feedback audit (`JOT_FEEDBACK_V049.md`), closing every silent bypass across both Stage 0 (`src/`) and the pure-`.jots` self-hosted toolchain (`stage1/`, `tools/`) without relaxing any Minimal TCB or `JOT-HYBRID/8` obligation.

### Highlights

- **`V-1` Struct Region Bounds Verification (`ir.elem_bounds`)**:
  - Extended scalar bounds checking in Stage 0 (`src/jot_tcb.hpp`) and pure-`.jots` `tools/verify/{verify_bounds,verify_scalar_bounds,vlib}.jots` to statically check row indices of `struct.load_field`, `struct.store_field`, `struct.load_elem`, and `struct.store_elem` against `region<StructTy, N>` extent `N` (both constant and dynamic indices, rejecting unguarded or out-of-bounds accesses).
  - Caught and fixed a genuine missing `proof.bounds(%i < M)` / `proof.bounds(%j < M)` witness on `Bd:region<Body, M>` inside `kernels/ode_rk4_nbody_f64.jots`.
- **`V-2` `local_arg` Stale Slot Stack-Window Rejection (`stage1/`, `tools/build/`)**:
  - Fixed `local_arg` in `stage1/codegen_x64.jots` and `tools/build/codegen_x64.jots` by passing `OP_OPERANDS[kw]` rules, adding `id == 74` (`cap.win_poll_event`) to fixed-size locals, and gating length-slot reads (`%has_len`) so ops without a length operand never consume stale leftover constants from `Work[96..100]`.
  - Verified new cross-OS bit-identical Stage 1 fixed points (`SHA-256(jotc2) == SHA-256(jotc3)`): `pe-exe: 18be8249...`, `elf-exe: 85fcf75f...`.
- **`V-3` Strict `eval(...)` Desugarer Parity (`/` & `%`, Scientific Notation, Fail-Closed Syntax Errors)**:
  - Added integer `/` (`udiv.checked`/`sdiv.checked`) and `%` (`urem.checked`/`srem.checked`, rejected on floats) at multiplicative precedence, plus `1e-3 -> 1.0e-3` scientific-notation normalization in both Stage 0 (`src/jot_desugar.hpp`) and pure-`.jots` (`tools/common/desugar.jots`, `tools/jotdesugar.jots`).
  - Made pure `jotdesugar` fail closed (exit 2) on unsupported operators (`&&`, `||`, `==`, `!=`, `<`, `>`), float `%`, unmatched parentheses, and malformed expressions instead of silently emitting broken IR.
- **`V-4` Strict `ensures` Contract Verification & Rare-Input Concrete Refutation**:
  - Extended Stage 0 (`src/jot_tcb.hpp`) and pure-`.jots` (`tools/verify/{verify_scalar_bounds,vlib}.jots`) `ensures` checking to reject unknown bare identifiers in pure-unit implications (`=>`) and `<ident> <relop>` clauses (`ir.ensures_unknown_ident`), concretely refute false `ensures result <relop> <num>` postconditions (`ir.ensures_false`), and seed the `@wave` simulator with literal constants appearing in `@wave` (catching rare-input triggers like `12345.5`).
- **`V-5` Unknown Callee Rejection, Standalone `jothybrid` Zero-Deferred Default & `.jotmap` Verdict Invariance**:
  - Added `ir.unknown_callee` in Stage 0 (`src/jot_tcb.hpp`) and pure `tools/verify/verify_ir.jots` for `call.direct` targeting an undeclared `@fn` (even in dead/unreachable functions).
  - Updated standalone `tools/jothybrid.jots` to reject `deferred > 0` by default (matching `jotverify`, with explicit `--allow-deferred` opt-in), populated `@cap.grant` (`vb_scan_caps`) and `@const` (`vb_scan_consts`) metadata in `verify_scalar_bounds.jots` so `jothybrid` matches `jotverify` 0-deferred proofs on `@const`/capability units, and moved `.jotmap` auto-loading (`hm_auto`) after `hy_tiers` so loading a `.jotmap` never clobbers the `O` binary `.rodata` buffer read by `tier1_emu`.
- **Adversarial Suite 107 (`kTotalSuites = 107`)**:
  - Added **Suite 107** (`tests/jot_tests_phase7.cpp`, 44 checks across Stage 0 and pure-`.jots` tools covering `V-1`..`V-5`).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings, **107/107 suites PASS**) and Linux WSL2 GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings, Suites 107/106/103/56 PASS, `bootstrap_pure.sh` **76/76 PASS**, bit-identical cross-OS Stage 1 fixed points).

---

## [v0.4.9] - 2026-12-29 — Stage C: Maintainability Sugar (`L-1`), Ergonomics & Spec Clarity (`L-2`), LICM + Practical Stdlib (`linalg`/`strbuf`/`fft`) + Debug Trace (`L-3`)

`v0.4.9` completes Stage C — the final stage of the external real-world migration feedback roadmap (**`L-1`**, **`L-2`**, **`L-3`**) — across both Stage 0 (`src/`) and the pure-`.jots` self-hosted toolchain (`tools/`, `lib/`), without relaxing any Minimal TCB or `JOT-HYBRID/8` obligation.

### Highlights

- **Deterministic Surface Desugarer (`L-1` & `L-2`) — Untrusted Pre-Pass Outside All TCBs**:
  - Implemented `src/jot_desugar.hpp` (Stage 0, zero-overhead fast bypass for canonical `.jots`, excluded from minimal Genesis seed) and pure-`.jots` `tools/common/desugar.jots` + standalone 21st pure-`.jots` program `tools/jotdesugar.jots` (wired into unified `jot desugar` via `tools/jot.jots` and `tools/run/proclib.jots`).
  - **`L-1` Maintainability Sugar**: `//` line comments outside string literals, typed scalar constants (`@const u64|i64|u32|i32 NAME = <int>`), `@layout Name { field: offset, ... }` (auto `Name.SIZE`), `@enum Name { A = 0, B, ... }`, `@slice Name = Base[off, len]` (`BASE`/`LEN`/`END`), `@const f32|f64 TBL = [...]` (exact IEEE-754 LE hex table), and element-indexed `const.load<f64>(TBL, idx)` / `const.load<f32>(TBL, idx)` lowered to `const.load<u64|u32>` + `cast.bitcast_*`.
  - **`L-2` Ergonomics & Spec Clarity**: `%r:T = eval(<infix>)` deterministic recursive-descent precedence lowering (strict left-to-right IEEE-754 for `f32`/`f64`), `%u:u32 = cast.f64_to_u32_trunc(x)` exact saturating 5-op lowering (bit-exact across all 6 backends), direct parameter `wave.switch (param)`, multi-value `wave.case v1, v2 { ... }` (with local SSA `__c<k>` alpha-renaming), `proof.stack_bound(auto)` transitive call-graph bound inference, and explicit `const.load<T>(TBL, idx)` element-index semantics in `skills/jot/SKILL.md`.
- **Proof-Carrying LICM, 3 New Practical Stdlib Modules & Source-Line Execution Trace (`L-3`)**:
  - **`L-3a` Proof-Carrying LICM**: Added `apply_licm_pass` (`egraph_licm` candidate) in Stage 0 `src/jot_wave_superopt.hpp` and `jo_licm_hoist` in pure-`.jots` `tools/jotopt.jots` (hoisting pure loop-invariant definitions out of `wave.for`/`wave.while` loops while pinning `JOT-SUPEROPT/1` `axiom_digest`).
  - **`L-3b` New Practical Stdlib Modules (`lib/`, 29 → 32 modules)**: Added `lib/linalg.jots` (`dot`, `norm2`, `axpy`, `matvec`, `matmul`, `solve2x2`, `solve3x3`), `lib/strbuf.jots` (constant-time branchless bounded string builder with decimal/hex64 formatting), and `lib/fft.jots` (in-place radix-2 Cooley-Tukey FFT/IFFT), all verified with **0 deferred** under pure `jotverify` and `JOT-HYBRID/8`.
  - **`L-3c` Execution Trace (`--trace-lines`)**: Added `--trace-lines` to `jot run` (`src/jot_main.cpp`) emitting source-attributed function/PC spans in both text (`[trace-lines]`) and JSON (`"trace_lines":[...]`).
- **Adversarial Suite 106 (`kTotalSuites = 106`)**:
  - Added **Suite 106** (`tests/jot_tests_phase7.cpp`, 14 checks across Stage 0 and pure-`.jots` `jotdesugar`, `jot desugar`, `jotopt`, `jotverify`, and live execution of `std/linalg` + `std/strbuf` + `std/fft`).
  - Verified on Windows MSVC (`/W4 /WX`, 0 warnings, **106/106 suites PASS**, `bootstrap_pure.ps1` PASS) and Linux GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings, **21 pure-`.jots` programs**, `bootstrap_pure.sh` **76/76 PASS**, bit-identical cross-OS Stage 1 fixed points `pe-exe: f0993d0b...` / `elf-exe: b4d20445...`).

---

## [v0.4.8] - 2026-12-29 — Stage B2: Modular `jothybrid` (`--fn`/`--step-limit`/`.jotmap` PC Attribution) & Dynamic Native Library FFI (`@cap.grant(ffi)`)

`v0.4.8` delivers the Stage B2 scalability and native-interoperability milestones (**`T-1`** and **`P-2`**) across both Stage 0 (`src/`) and the pure-`.jots` self-hosted toolchain (`tools/`).

### Highlights

- **Modular Verification, Step-Budget Override & `.jotmap` PC Attribution (`T-1`)**:
  - Added `--fn <name>` (modular function-level verification mode bypassing whole-program Tier 1 differential iteration while keeping full TCB + Tier 2 SMT + Tier 3 CFG checks and rejecting unknown functions with `modular.unknown_fn`), `--step-limit <N>` (Tier 1 step-budget override), and `--map <file.jotmap>` (plus automatic `<binary>.jotmap` discovery) across Stage 0 (`src/jot_cli.hpp`, `src/jot_main.cpp`, `src/jot_hybrid_verify.hpp`), pure-`.jots` `tools/jothybrid.jots`, `tools/hybrid/{tier1_emu,tier3_cfg}.jots`, and unified `tools/jot.jots`.
  - Pure-`.jots` `jothybrid` decodes `JOT-MAP/1` binary maps and attributes machine-code PC diagnostics to `file:line` and function names in both text (`(<file>:<line> in <fn>)`) and JSON (`"fn"`, `"file"`, `"line"`).
  - Unified `tools/jot.jots` now emits `<artifact>.jotmap` during `jot verify` so every machine-code diagnostic carries source-level PC attribution automatically.
- **Dynamic Native Library FFI (`@cap.grant(ffi)`) & Explicit Trust Boundary (`P-2`)**:
  - Added `cap.ffi_open`, `cap.ffi_sym`, `cap.ffi_call_u64`, and `cap.ffi_close` (`CapOpId 103..106`, `kCapFfi`) with generation-tagged library/symbol handles, automatic symbol invalidation on `ffi_close` (rejecting use-after-close with `cap.bad_handle`), sandbox relative-path enforcement, and re-entrancy guards across Stage 0 (`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_aot_exe_runtime.hpp`) and the pure-`.jots` toolchain (`tools/build/`, `tools/verify/`, `tools/hybrid/`).
  - Implemented live `LoadLibraryA` / `GetProcAddress` / `FreeLibrary` (Windows) and `dlopen` / `dlsym` / `dlclose` (Linux) in Stage 0 `jot run`, plus standalone zero-libc `pe-exe` `emit_dispatch_v048` in `DISPATCH_EXT2_WIN` (and fail-closed `kErrFfiDenied` in static zero-libc `elf-exe`).
  - Every verifier (`jot verify`, `jotverify`, `jothybrid`) now explicitly prints `[trust] UNTRUSTED FFI BOUNDARY` in text output and `"trust_boundary":"untrusted_ffi"` (vs `"certified"`) in JSON whenever `@cap.grant(ffi)` is present.
- **Adversarial Suite 105 (`kTotalSuites = 105`)**:
  - Added **Suite 105** (`tests/jot_tests_phase7.cpp`, 20 checks on Windows / 17 on Linux), verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings) with bit-identical Stage 1 fixed points (`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`) and 14-suite zero-C++ `bootstrap_pure.{ps1,sh}`.

---

## [v0.4.7] - 2026-12-29 — Stage B1: Pure-`.jots` `mmap`/`atomic` AOT, Bundled Stdlib (`-I`/`std/`), Unified Arity/Diagnostics, Symbolic `urem` & Loop-Free/Dead-Cap Units

`v0.4.7` delivers the Stage B1 developer-experience and self-contained toolchain milestones (**`P-1(mmap)`**, **`P-3`**, **`T-2`**, **`T-3`**, **`T-4`**) across both Stage 0 and the pure-`.jots` self-hosted toolchain.

### Highlights

- **Pure-`.jots` Standalone `cap.mmap_*` + `cap.atomic_*` AOT & Capability Matrix (`P-1`)**:
  - Extended `tools/build/{lexer,parser,codegen_x64,emit_exe,jb}.jots` with `mmap` capability parsing, `cap.mmap_{open_ro,size,read,close}` (`77..80`), `cap.atomic_{add,cas}` (`81..82`), and unified `DISPATCH_EXT2_{WIN,LINUX}` (`v038` + `v033` + `v016` with `ExeConstV016` + 64-byte NOP tail alignment).
  - Fixed `atomic_add`/`atomic_cas` capability bit (`kCapParallel`) in `tools/verify/vlib.jots` and added a full Stage 0 / Stage 1 OS capability matrix to `README.md` / `README.ja.md`.
- **Self-Contained Releases & Module Resolution (`P-3`)**:
  - Updated `.github/workflows/release.yml` to bundle `lib/*.jots` and `skills/jot/SKILL.md` directly inside Linux and Windows release archives.
  - Added repeatable `-I <dir>` / `-I<dir>`, `JOT_LIB_PATH` (`;` on Windows, `:` on Linux), executable-relative `lib/` lookup, and `@import "std/<mod>[.jots]"` normalization across Stage 0 (`src/jot_ir.hpp`, `src/jot_main.cpp`) and pure-`.jots` tools (`tools/common/jotir.jots`, `tools/jotverify.jots`, `tools/jothybrid.jots`, `tools/build/{imports,jb}.jots`, `tools/jotbuild.jots`, `tools/jot.jots`).
- **Frontend Op Arity Unification & Rich Numeric Diagnostics (`T-2`)**:
  - Added unified scalar operation arity checks (`ir.op_arity`) to both Stage 0 (`src/jot_tcb.hpp`) and pure-`.jots` `tools/verify/{vlib,verify_ir}.jots`.
  - Enriched `tools/build/emit_exe.jots` certifier failures to report exact `stack=<actual> B > limit=<limit> B` (with offending `fn` id) and `wcet=<actual> > budget=<budget>`, enabled detailed diagnostics by default in `tools/jotbuild.jots`, and fixed `tools/jot.jots` (`jo_artifact`) so `ERROR 8` certifier errors are never overwritten by `pe-exe`/`elf-kernel` fallback.
- **General Symbolic `urem.checked` SMT Lemma (`T-3`)**:
  - Added the sound contract `d != 0 => res < d; d == 0 => res == fb` for both constant and symbolic divisors in Stage 0 (`src/jot_hybrid_verify.hpp` `SymWalk`, `src/jot_tcb.hpp` `IndexFacts` with `axiom_positive_params`) and pure-`.jots` `tools/verify/sat_smt.jots` (`se_div`), proving symbolic `urem.checked(%i, D, 0) < D` with `0 deferred`.
- **Loop-Free Pure `@wave` Units & Unused-`@fn` Capability Handling (`T-4`)**:
  - Allowed loop-free non-empty straight-line `@wave` units in both Stage 0 (`src/jot_tcb.hpp`) and pure-`.jots` `tools/verify/verify_ir.jots` (requiring loop witnesses only when loops exist).
  - Updated pure-`.jots` `tools/hybrid/tier1_emu.jots` (`t1_bind`) to scan all parsed IR function bodies for granted `cap.*` ops, eliminating false `bind.used_caps` rejections when unused `@fn`s remain from `@import` libraries.
- **Adversarial Suite 104 (`kTotalSuites = 104`)**:
  - Added **Suite 104** (`tests/jot_tests_phase7.cpp`, 20 checks across Stage 0 and pure-`.jots` tools), verified on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings) with bit-identical Stage 1 fixed points (`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`) and 14-suite zero-C++ `bootstrap_pure.{ps1,sh}`.

---

## [v0.4.6] - 2026-12-29 — Stage A: P0 Verification Soundness (`S-1`–`S-5`), Strict 0-Deferred Default & Unified Verification Gate

`v0.4.6` closes all five P0 verification soundness gaps (`S-1` through `S-5`) across both Stage 0 (`src/jot_tcb.hpp`) and the pure-`.jots` self-hosted toolchain (`tools/jotverify.jots`, `tools/jothybrid.jots`, `tools/jot.jots`), ensuring that `VERIFIED` (exit `0`) guarantees no unproven dynamic or out-of-bounds constant region access, no unvalidated/refuted `ensures` postconditions, no silent deferred SMT obligations, and no unverified bypass through `jothybrid` or `jot build`.

### Highlights

- **Sound Automatic Region Bounds Verification (`S-1` & `S-2`)**:
  - **Stage 0 (`src/jot_tcb.hpp`) & Pure-`.jots` (`tools/verify/verify_scalar_bounds.jots`)**: every constant and dynamic `load`/`store` (`load.scalar`, `store.scalar`, `load.vec`, `store.vec`, `store.vec_nt`, `load.masked`, `store.masked`) now automatically generates and checks a sound `0 <= idx + lanes <= region_extent` proof obligation against the region's declared extent.
  - Constant out-of-bounds indices (e.g. `store.scalar(A, 100, v)` on `region_mut<u64, 8>`) and oversized witnesses (e.g. `proof.bounds(%idx < 200000000)` on an 8-element region) are rejected statically with `ir.elem_bounds`; `proof.bounds` acts strictly as a solver hint rather than a gating requirement for checking.
  - Added sound upper-bound propagation for `idx.align_down`, `bit.shl`, `bit.shr`, `iadd`, `select.scalar`, `urem.checked`, `udiv.checked`, `cast.zext<u64>`, and `local_mut<T, N>` stack buffers (`tools/verify/sat_smt.jots`), achieving **0 deferred** across the self-hosted compiler, browser OS, and core tools.
- **`ensures` Postcondition Validation & Concrete Refutation (`S-3`)**:
  - Unknown function identifiers in `@axiom` `ensures` clauses (e.g. `ensures banana(cheese) == 42`) are rejected with `ir.ensures_unknown_ident`.
  - False scaling/postcondition claims (e.g. `ensures forall(i in 0..N: Out'[i] == 3.0 * In[i])` on a `2.0 *` kernel) are refuted via concrete `@wave` evaluation (`EnsuresWaveSim` in Stage 0 and `vb_ens_scale` in `verify_scalar_bounds.jots`) with `ir.ensures_refuted`.
- **Fail-Closed Zero-Deferred Default (`S-4`)**:
  - `jotverify` now defaults to **rejecting** any unit with `smt_deferred > 0` (`tier2.deferred`, exit `1`). Explicit opt-in `--allow-deferred` is required to accept incomplete SMT obligations.
  - Synchronized `win`, `mmap`, `gpu`, `io_ring`, and `atomic` capability tokens/operations into pure-`.jots` `tools/verify/verify_ir.jots` / `vlib.jots`.
- **Unified Gate Across `jothybrid` and `jot build` (`S-5`)**:
  - Pure-`.jots` `tools/jothybrid.jots` now executes `vb_run_scalar` + `so_run` before Tier 1–3 machine-code checks and rejects IR/SMT-refuted binaries (`tier2 ir.verify_failed`) even when called standalone.
  - Pure-`.jots` `tools/jot.jots` gates x86-64 `jot build` on `jotverify` by default (bypassable only via explicit `--unsafe-skip-verify`; forwards `--allow-deferred`).
- **Stage 1 Capacity Upgrade & Adversarial Suite 103 (`kTotalSuites = 103`)**:
  - Doubled Stage 1 `call.direct` fixup table (`8,192 -> 16,384` slots in `stage1/{codegen_x64,runtime_x64,emit_exe}.jots`) with verified cross-OS 3-stage fixed point (`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`).
  - Added **Suite 103** (`tests/jot_tests_phase7.cpp`, 27 checks covering all 10 `S-1`–`S-5` probes on both Stage 0 and pure-`.jots` tools). Full Dual-OS verification: **103/103 suites PASS** on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 14.3 (`-Wall -Wextra -Werror`, 0 warnings), plus 14-suite zero-C++ `bootstrap_pure.{ps1,sh}`.

---

## [v0.4.5] - 2026-12-29 — Bare-Metal `jot OS v10` (RFC 1035 UDP DNS + Multi-File B-Tree FS + Shell/Editor) & 14-Suite Zero-C++ `tools/jottest.jots`

`v0.4.5` completes the `v0.4.2`–`v0.4.5` vertical milestone series by delivering **bare-metal `jot OS v10`** (`examples/jot_os_kernel_v10.jots`, `81,768 B`, `proof.zero_alloc()`) — adding real RFC 1035 UDP DNS resolution over VirtIO-net DMA (`jot.local -> 10.0.2.100`), a multi-file B-Tree directory catalog (`JOTV10FS`), and a pure-`.jots` shell/editor with wildcard glob matching and 2-sector VirtIO-blk SHA-256 persistence — alongside expanding the zero-C++ self-hosted test runner (`tools/jottest.jots`) from **11 to 14 suites** (`76/76` live checks with QEMU, `74 passed / 2 skipped` without QEMU).

### Highlights

- **Bare-Metal `jot OS v10` (`examples/jot_os_kernel_v10.jots`, `81,768 B` ELF64, `proof.zero_alloc()`)**:
  - **Pure-`.jots` RFC 1035 UDP DNS Resolver** (`v10_dns_build_query`, `v10_dns_parse_reply`, `v10_dns_resolve`): constructs full Ethernet + IPv4 + UDP (with pseudo-header checksum) + RFC 1035 DNS A-record query packets over VirtIO-net DMA, parses compressed RFC 1035 DNS replies, resolves `jot.local -> 10.0.2.100`, and gates live TCP + RFC 8446 TLS 1.3 HTTPS (`TLS_CHACHA20_POLY1305_SHA256`) on DNS resolution.
  - **Multi-File B-Tree Directory Catalog (`JOTV10FS`) & Pure-`.jots` Shell/Editor** (`v10_run_fs_shell`, `v10_glob_match`, `v10_decode_cmd`): validates UTF-8 shell/editor commands from Sector 0, runs `ls *.jots` wildcard glob matching (`boot.jots`, `note.jots`, `net.cfg` → `2` matches), indexes 12 directory/inode keys across multi-level B-Tree splits, persists both the `JOTV10FS` directory catalog + SHA-256 digest (Sector 1) and the `JOTEDIT!` editor body + SHA-256 digest (Sector 2) via VirtIO-blk DMA with byte-for-byte readback, and renders the vector-font shell window to Bochs VBE VRAM.
- **14-Suite Zero-C++ Self-Hosted Test Runner (`tools/jottest.jots`, `tools/test/s_nextgen.jots`, `tools/test/harness.jots`)**:
  - Added 3 new pure-`.jots` suites (`nextgen`, `rv64_spirv`, `standalone_ext2`; +6 checks → **76 checks total** with QEMU, **74 passed / 2 skipped** without QEMU) covering `jot link` (`JOT-COMP-CERT/1`), `jot opt` (`JOT-SUPEROPT/1`), `jot migrate --scaffold-spec` (`JOT-MIGRATE/1`), `jot build/verify --arch rv64` (`EM_RISCV`), `jot build --arch spirv` (structured GPU loop + shared memory `JOT-SPIRV-CERT/1`), and pure-`jotbuild` standalone AOT + live execution of `app_standalone_desktop.jots` (`JOT_HEADLESS=1`) and `cli_async_io_ring_fixed.jots` (`--sandbox`).
  - Cross-OS bit-identical `jottest` binaries (`pe-exe: 1423a4bf...`, `elf-exe: 2d621fba...`) verified by pure-`.jots` `jothybrid` (`tier1 11,126 / tier2 1,741 / tier3 1,891 obligations`), with Stage 1 fixed points (`pe-exe: a72036de...`, `elf-exe: 20c3272a...`) and `jot_os_pure.elf` (`66851ff99d...`) preserved byte-for-byte.
- **Adversarial Suite 102 (`kTotalSuites = 102`) & Dual-OS Verification**:
  - Added **Suite 102** (`tests/jot_tests_phase7.cpp`) verifying `jot_os_kernel_v10.jots` (`verify_ir` `zero_alloc` + `JOT-CERT/6` + `ElfKernel`), live QEMU 10.1.2 full-stack boot against a dual UDP DNS + OpenSSL 3 TLS 1.3 HTTPS peer with host `disk.img` Sectors 1 & 2 cryptographic audit, and 14-suite zero-C++ `jot test` (`nextgen,rv64_spirv,standalone_ext2` `6/6 PASS`).
  - Updated Suite 58 (`157/157` Win, `158/158` Linux) and `scripts/bootstrap_pure.{ps1,sh}` for the 14-suite runner; Dual-OS verified with 0 warnings on MSVC `/W4 /WX` and GCC 14.3 `-Wall -Wextra -Werror`.

---

## [v0.4.4] - 2026-12-29 — Generic Pure-`.jots` GPU Structured Control Flow, Shared Memory & Loops (`jotc_spirv` + `jotc_ptx`)

`v0.4.4` elevates the pure-`.jots` Vulkan SPIR-V 1.3 compiler (`tools/jotc_spirv.jots`) to full parity with pure-`.jots` `jotc_ptx` on structured GPU kernels: arbitrary unseen `@wave` kernels combining `gpu.block(BX, 1, 1)`, workgroup shared memory (`gpu.shared` + `shared.load/store`), uniform `gpu.barrier()`, nested value-yielding `wave.if`/`wave.else`, and bounded `wave.for ... iter(...)` loops now lower generically to `JOT-SPIRV-CERT/1`-verified SPIR-V 1.3 and `JOT-PTX-CERT/1`-verified PTX with bit-exact 3-way 0-ULP parity (CPU == SPIR-V 1.3 == PTX, zero GPU execution).

### Highlights

- **Generic Structured GPU Lowering in Pure-`.jots` `tools/jotc_spirv.jots`**:
  - Parses `@topology` `gpu.block(BX, 1, 1)` and `gpu.shared(Name, f32, K)` declarations, automatically emitting `OpExecutionMode LocalSize BX 1 1`, `OpTypeArray`/`OpTypePointer Workgroup`/`OpVariable Workgroup` (bound into `OpEntryPoint`), and PushConstant scalar parameter bindings.
  - Added single-pass structured control-flow & integer/float lowering (`spv_parse_struct_line`, `spv_parse_struct_assign`, `spv_parse_struct_for`, `spv_emit_struct_hdr`, `spv_emit_struct_op`): `gpu.tid_x/bid_x/bdim_x`, integer ALU/bitwise (`iadd`/`isub`/`imul`/`bit.*`), typed `cmp.*` (`OpFOrd*` vs `OpU*`/`OpI*`), `shared.load/store`, `gpu.barrier` (`OpControlBarrier Workgroup`), nested `wave.if`/`wave.else` (`OpSelectionMerge` + Function-scope slots), and bounded `wave.for ... iter(...)` (`OpLoopMerge` + `OpBranchConditional`), while preserving the straight-line elementwise path untouched.
  - Verified `tools/jotc_spirv.jots` itself under Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8` (6,326/6,326 SMT bounds witnesses proved) and pure-`.jots` `jotc2` self-compilation.
- **Unseen Structured Kernel & Adversarial Suite 101 (`kTotalSuites = 101`)**:
  - Added **`kernels/gpu_custom_loop_shared_f32.jots`** (3 SSBOs, `gpu.shared(Tile, f32, 32)`, nested `wave.if`/`wave.else` with `f32` `cmp.gt`, `gpu.barrier()`, `wave.for 0..32 iter(%acc)`).
  - Added **Suite 101** (`tests/jot_tests_phase7.cpp`) proving 3-way 0-ULP parity (CPU C++ reference == pure-`.jots` `jotc_spirv` via `emulate_spirv_compute` == pure-`.jots` `jotc_ptx` via `emulate_ptx_grid`) on BOTH `kernels/gpu_custom_loop_shared_f32.jots` AND a runtime-synthesized unseen kernel (`dyn_shared_weighted_f32.jots`, `block=16`, `shared=64 B`, `loop=16`, `cmp.lt`, `fsub`/`fmax`) with strictly zero GPU execution, plus Suite 98 regression check.

---

## [v0.4.3] - 2026-12-29 — Practical Pure-`.jots` Stdlib (`regex`, `csv_toml`, `https_client`), Spec-Driven `jot migrate` & Multi-Node `jot build <graph.jotg>`

`v0.4.3` expands the pure-`.jots` `@import` standard library to **29 modules** and adds end-to-end spec-driven migration scaffolding plus single-command compositional graph building in the unified pure-`.jots` `jot` driver.

### Highlights

- **3 New Zero-Alloc Pure-`.jots` `@import` Standard Library Modules (`lib/` → 29 modules)**:
  - **`lib/regex.jots`**: Zero-alloc linear-time Thompson NFA bitset regex engine (`regex_compile`, `regex_match_at`, `regex_search`, `regex_glob_match`) supporting `^`, `$`, `.`, `[a-z]`, `[^x]`, `\d`/`\w`/`\s`/`\D`, `*`, `+`, `?` with zero backtracking (ReDoS-proof even on pathological `a*a*a*a*a*a*b`).
  - **`lib/csv_toml.jots`**: Zero-alloc RFC 4180 CSV field scanner/unescaper (`csv_next_field`, `csv_unescape`) and TOML section/key parser (`toml_find_key` supporting `#` comments, `[section]`, quoted strings, `u64`, and booleans).
  - **`lib/https_client.jots`**: Pure-`.jots` HTTPS request/response composition layer (`https_build_get_request`, `https_parse_response`, `https_tls13_open_response`) composing `lib/http.jots` + `lib/tls13.jots` ChaCha20-Poly1305 AEAD decryption.
  - **`examples/app_stdlib_pack.jots`**: Verified `proof.zero_alloc()` integration unit exercising all 3 modules under `JOT-CERT/6` + `JOT-HYBRID/8` (200 µs live W^X run).
- **Spec-Driven Verified Scaffolding (`tools/jotmigrate.jots --scaffold-spec <spec.json>`)**:
  - Parses JSON specs (`unit`, `wcet`, `scale`, `bias`) and emits ready-to-verify 4-layer `.jots` units (`Out[i] = In[i] * scale + bias`) with `proof.zero_alloc()` and `proof.wcet_cycles(<wcet>)`, reporting `JOT-MIGRATE/1` `SCAFFOLD_SPEC` JSON metadata.
- **Unified Multi-Node Graph Build (`tools/jot.jots`: `jot build <graph.jotg>`)**:
  - Detects `.jotg` manifests in `jot build`, runs pure-`.jots` `jotlink` (`JOT-COMP-CERT/1`) fail-closed first, then iterates every `@node <name> <relpath>` and invokes pure-`.jots` `jotbuild` to emit every verified node binary (`JOT-GRAPH-BUILD/1 BUILT nodes=<k>`).
- **Adversarial Suite 100 (`kTotalSuites = 100`) & Dual-OS Verification**:
  - Added **Suite 100** (`tests/jot_tests_phase7.cpp`) verifying `examples/app_stdlib_pack.jots`, pure-`.jots` `jot migrate --scaffold-spec` end-to-end verification + live W^X execution, pure-`.jots` `jot build examples/app_modular_tick.jotg`, and fail-closed rejection on malformed `.jotg` manifests.
  - Verified on both Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 14.3.0 (`-Wall -Wextra -Werror`, 0 warnings), with `bootstrap_pure` fixed points (`pe-exe: a72036de...`, `elf-exe: 20c3272a...`) and Suite 58 (`154/154`) intact.

---

## [v0.4.2] - 2026-12-29 — Complete Pure-`.jots` Toolchain Sync: `cap.win_*` & `cap.io_ring_*` Standalone AOT in `jotbuild`

`v0.4.2` closes the standalone AOT capability gap between Stage 0 C++ and the pure-`.jots` self-hosted toolchain (`tools/jotbuild.jots`): pure-`.jots` `jotbuild` (compiled from zero-C++ `jotc2`) now directly emits `JOT-S1-CERT/1`-certified, zero-libc standalone Windows PE32+ and Linux ELF64 executables for BOTH native GUI/audio (`cap.win_*`, `CapOpId 72..76`, `@cap.grant(win)`) and kernel async I/O rings (`cap.io_ring_*`, `CapOpId 94..101`, Win32 IOCP / Linux `io_uring` syscalls `425/426/427`) — with zero changes to `stage1/jotc.jots` (preserving the cross-OS fixed point `SHA-256(jotc2) == SHA-256(jotc3)`) and byte-identical `jot_os_pure.elf` (`66851ff99d...`).

### Highlights

- **Pure-`.jots` `tools/build/` Full Capability & Self-Certifier Sync (`lexer.jots`, `parser.jots`, `layout.jots`, `codegen_x64.jots`, `emit_exe.jots`, `jb.jots`)**:
  - Extended `KEYWORDS` (2-line split, 266 keywords), `OP_*`, `INL_KW`, and `CAP_NEED32` (102 entries) with all 5 `cap.win_*` (`72..76`, `kCapWin = 1<<18`) and 8 `cap.io_ring_*` (`94..101`, `fs_read`/`fs_write`) operations, plus `@cap.grant(win)` parsing and `JOT-S1-CERT/1` machine-code certifier validation (`cert_call`, `cert_gate`).
  - Added optimal-DP dictionary-compressed `DISPATCH_EXT2_WIN` (`2,968 B`, Win32 GDI/WaveOut + IOCP) and `DISPATCH_EXT2_LINUX` (`2,704 B`, Linux FB/Audio + `io_uring 425/426/427`), chained cleanly with `DISPATCH_HI` (`proc`/`exec`), `ExePolicy` (`--sandbox`), and `DISPATCH_EXT` via dedicated non-overlapping `.data`/`.bss` layout, dedicated `sym=6` read-only capability mask slot, and dynamic Linux PIE gate relocation (`gate - 4305`).
  - Preserved `stage1/jotc.jots` byte-for-byte untouched and eliminated unreachable `blob_len` branches so pure-`.jots` `jotc2` compiles `tools/jotbuild.jots` cleanly within its static IR budget.
- **Adversarial Suite 99 (`kTotalSuites = 99`) & Dual-OS Live Verification**:
  - Added **Suite 99** (`tests/jot_tests_phase7.cpp`) verifying zero-C++ unified `jot build` (invoking pure-`.jots` `jotbuild`) compiling and live-running `examples/app_standalone_desktop.jots` (`JOT_HEADLESS=1` -> `frames=4 audio=256 lit=6720 PASS`), `examples/cli_async_io_ring_fixed.jots` (`reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1`), and `examples/cli_async_io_ring.jots`, plus fail-closed rejection when `win` or `fs_write` grants are missing and byte-identity check on `jot_os_pure.elf`.
  - Verified on both Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 14.3.0 (`-Wall -Wextra -Werror`, 0 warnings, live Linux `io_uring` + headless FB/Audio), with cross-OS bit-identical pure `jot` and `jottest` PE/ELF digests.

---

## [v0.4.1] - 2026-12-29 — Whole-Repository Optimization: `lib/net_baremetal.jots`, 5-TU Parallel Build & `PureToolsCache`

`v0.4.1` consolidates and optimizes the entire repository across `.jots` modularity, C++ build parallelism, adversarial test execution speed, and documentation consistency — removing ~2,020 lines of duplicated code across bare-metal kernels and tests with zero TCB relaxations and byte-identical Stage 1 / bare-metal fixed points.

### Highlights

- **Shared Bare-Metal Networking Standard Library (`lib/net_baremetal.jots`, 26th `@import` module)**:
  Extracted the zero-alloc Ethernet + ARP + RFC 793 TCP + RFC 8446 TLS 1.3 (`X25519` + `HKDF-SHA256` + `ChaCha20-Poly1305`) HTTPS client shared by `examples/jot_os_kernel_v7.jots` (**1,766 → 255 lines, -85.6%**) and `examples/jot_os_kernel_v9.jots` (**2,087 → 577 lines, -72.4%**) into reusable `lib/net_baremetal.jots` (`1,510 lines`), eliminating **~1,510 lines of duplicated `.jots` code** while preserving identical ELF64 binary sizes (`57,504 B` / `78,048 B`) and live QEMU 10.1.2 OpenSSL 3 TLS 1.3 HTTPS verification (Suites 88 & 97).
- **3-TU Parallel Test Split & Process-Wide `PureToolsCache` (`tests/jot_test_helpers.hpp`, `tests/jot_tests_phase5.cpp`, `tests/jot_tests_phase7.cpp`)**:
  Split `tests/jot_tests_phase5.cpp` (7,100 lines) into `tests/jot_tests_phase5.cpp` (Suites 64–79, 2,874 lines) and `tests/jot_tests_phase7.cpp` (Suites 80–98, 3,605 lines) backed by shared `tests/jot_test_helpers.hpp` (`make_cert_emit`, `make_emit`, `quote_run_cmd`, `PureToolsCache`). Eliminated **~510 lines of test boilerplate** and 8 redundant per-suite `stage1/jotc.jots` hybrid-verify + bootstrap cycles (building `jotc1 -> jotc2`, `jotbuild`, and unified `jot` lazily once per process while keeping every `--suite <N>` self-contained).
- **5-TU Parallel Windows MSVC Build (`scripts/build.ps1`) & Documentation Sync**:
  Upgraded `scripts/build.ps1` to compile all 5 translation units (`jot_main.cpp`, `jot_bench.cpp`, `jot_adversarial_tests.cpp`, `jot_tests_phase5.cpp`, `jot_tests_phase7.cpp`) in a single `/MP5` pass before linking `jot.exe` and `jot_tests.exe`, matching Linux 5-TU parallel compilation (`160.2 s` Windows MSVC `/W4 /WX`, 0 warnings). Synchronized `README.md`, `README.ja.md`, and `AGENTS.md` to 26 stdlib modules, 33 kernels, and 98 adversarial suites.
- **Full Dual-OS & Zero-C++ Verification**:
  Verified on Windows MSVC (`/W4 /WX`, 0 warnings, all 15 targeted refactored suites + Suite 32 PASS) and Linux GCC 14.3.0 (`-Wall -Wextra -Werror`, 0 warnings, all 15 targeted refactored suites PASS including live QEMU 10.1.2 `jot OS v4/v5/v6/v7/v8/v9` with `lib/net_baremetal.jots` TLS 1.3 HTTPS + live `qemu-riscv64` 7 runs PASS, plus full zero-C++ `scripts/bootstrap_pure.sh` with unchanged `SHA-256(jotc2) == SHA-256(jotc3)` fixed points and 11-suite `jot test` PASS).

---

## [v0.4.0] - 2026-12-29 — Generic Pure-`.jots` GPU `@wave` Lowering (`jotc_spirv` + `jotc_ptx`) & 3-Way 0-ULP Parity on Unseen Kernels

`v0.4.0` eliminates the last hardcoded-kernel boundary in the pure-`.jots` GPU toolchain: `tools/jotc_spirv.jots` now includes a generic pure-`.jots` `@wave` arithmetic lowering pass that compiles arbitrary unseen 1D elementwise `.jots` GPU kernels directly into `JOT-SPIRV-CERT/1`-verified Vulkan SPIR-V 1.3 compute binaries, achieving bit-exact 0-ULP parity with both pure-`.jots` `jotc_ptx` and IEEE-754 CPU references.

### Highlights

- **Generic Pure-`.jots` SPIR-V 1.3 `@wave` Lowering (`tools/jotc_spirv.jots`)**:
  Parses `@axiom` storage-buffer parameters (`region<f32>` / `region_mut<f32>`, up to 4 SSBO bindings), dynamically parses arbitrary elementwise `@wave` SSA statements (`load.scalar<f32>`, `const.f32` via IEEE-754 `f64 -> f32` bit conversion, `fadd`, `fsub`, `fmul`, `fdiv`, `ffma`, `fmax`, `fmin`, `store.scalar`), emits complete SPIR-V 1.3 compute binaries (`GLSL.std.450` + dynamic `OpConstant`s + bounds-checked `gid < N` guard + exact SSA ID bound), and verifies every emitted module with the independent pure-`.jots` `JOT-SPIRV-CERT/1` TCB (`spv_tcb_verify`) while preserving byte-exact outputs for `gpu_shared_reduce_f32` and `axpy_f32`. Certified through full 3-tier `JOT-HYBRID/8` (`10,080` instructions, `1,624 B` worst-case stack).
- **Unseen GPU Kernel (`kernels/gpu_custom_relu_fma_f32.jots`) & Anti-Hardcoding Dynamic Verification**:
  Added `kernels/gpu_custom_relu_fma_f32.jots` (`Out[i] = fmax(fma(A[i], B[i], C[i]) - 0.5, 0.0)`, verified `wcet = 2,544 <= 4,000` cycles/thread) and **Suite 98** (`kTotalSuites = 98`), proving zero-C++ `jotc2` self-compilation of `jotc_spirv`, `jotc_ptx`, `jotbuild`, and unified `jot`, Stage 0 `JOT-SPIRV-CERT/1` + `JOT-PTX-CERT/1` cross-verification, and **3-way 0-ULP bit-exact parity** (CPU IEEE-754 == pure-`.jots` `jotc_spirv` SPIR-V 1.3 == pure-`.jots` `jotc_ptx` PTX) on BOTH `gpu_custom_relu_fma_f32.jots` AND a runtime-synthesized unseen kernel (`dyn_clamp_mul_f32.jots`).
- **Full Dual-OS & Zero-C++ Pure Bootstrap Verification**:
  Verified with 0 warnings on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror`, plus full Linux `scripts/bootstrap_pure.sh` (all **20 pure-`.jots` programs**, `jotc2 == jotc3` cross-OS fixed point, and 11-suite zero-C++ `jot test`).

---

## [v0.3.9] - 2026-12-29 — Bare-Metal `jot OS v9`: Interactive PS/2 i8042 Input, B-Tree Merkle-FS, Live VirtIO-net TLS 1.3 HTTPS & Vector-Font 2D Desktop

`v0.3.9` unifies every bare-metal OS capability into a single zero-linker, `proof.zero_alloc()` pure-`.jots` ELF64 microkernel (`examples/jot_os_kernel_v9.jots`) — hardware W^X paging, Ring-3 IPC, PS/2 i8042/COM1 hardware input polling, VirtIO-blk DMA + B-Tree Merkle-FS, VirtIO-net DMA + live RFC 8446 TLS 1.3 HTTPS, and a zero-JS scalable vector-font 2D graphical desktop blitted to Bochs VBE LFB VRAM.

### Highlights

- **Bare-Metal Hardware Input Polling (`cap.hal_input_poll()`, `CapOpId = 102`)**:
  Added `kOpHalInputPoll` (`kCapOpLast = 102`, under `irq` grant) across `src/jot_ir.hpp`, `src/jot_aot_emit.hpp`, `src/jot_kernel_emit.hpp` (polling PS/2 i8042 status/data ports `0x64`/`0x60` and COM1 RX `0x3FD`/`0x3F8` non-blockingly in Ring-0 with zero impact on earlier kernels), and `src/jot_hybrid_verify.hpp`.
- **Complete Unified Bare-Metal OS (`examples/jot_os_kernel_v9.jots`)**:
  Combines hardware W^X + PIT IRQ0 + multi-process Ring-3 `iretq`/`syscall`/`sysret` IPC (`[P1][P2]`), `cap.hal_input_poll()`, strict RFC 3629 UTF-8 decoding (`lib/utf8.jots`) + Bounded-Tick event loop (`lib/tick.jots`), CLRS order-4 B-Tree indexing (`lib/btree.jots`) + SHA-256 Merkle Superblock persistence (`JOTV9OS!`) over real VirtIO-blk DMA, live Ethernet/ARP/TCP/RFC 8446 TLS 1.3 (`X25519` + `ChaCha20-Poly1305`) HTTPS GET over real VirtIO-net DMA, and a zero-JS 2D window compositor (`lib/text2d.jots` + `lib/vfont.jots`) blitted to real Bochs VBE VRAM (`cap.hal_fb_blit`) — all in one zero-alloc verified ELF64 binary.
- **Live QEMU 10.1.2 Full-Stack Verification & Adversarial Suite 97**:
  Added **Suite 97** (`kTotalSuites = 97`) verifying `JOT-CERT/6` (`zero_alloc=PASS`), fail-closed rejection of `cap.hal_input_poll()` without `irq`, and live QEMU 10.1.2 full-stack boot with VirtIO-blk + VirtIO-net SLIRP + live host OpenSSL 3 TLS 1.3 HTTPS server + Bochs VBE (`wx=1 in_ok=1 utf8_ok=1 btree_ok=1 blk_rt=1 arp_ok=1 tcp_ok=1 tls13_ok=1 https_ok=1 vfont_ok=1 fb_ok=1 p1_exit=1042 p2_ipc=966 PASS` + host `disk.img` SHA-256 & B-Tree persistence verification). Verified on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.3.8] - 2026-12-29 — Standalone Zero-Libc Native Desktop GUI & PCM Audio AOT (`pe-exe` Win32 GDI + `elf-exe` Linux Framebuffer/Audio)

`v0.3.8` eliminates the `jot run` host-runtime boundary for graphical desktop and PCM audio applications: pure-`.jots` apps using `@cap.grant(win)` now compile directly into self-contained zero-libc `pe-exe` and `elf-exe` native binaries with zero browser, zero JavaScript, and zero C/C++ runtime host.

### Highlights

- **Standalone Zero-Libc `cap.win_*` AOT Dispatcher (`src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`)**:
  Added `V038Win` / `V038State` / `ExeConstV038` / `emit_dispatch_v038` for `CapOpId 72..76` (`cap.win_open`, `cap.win_present`, `cap.win_poll_event`, `cap.win_close`, `cap.win_audio_write`), gated on `cfg.ext_ops_v038 != 0` so non-GUI binaries have 0-byte impact:
  - **Windows `pe-exe`**: dynamically resolves `GetEnvironmentVariableA` (`kernel32.dll`), `CreateWindowExA` / `PeekMessageA` / `DispatchMessageA` / `GetDC` / `ReleaseDC` / `DestroyWindow` / `IsWindow` (`user32.dll`), and `StretchDIBits` (`gdi32.dll`) for interactive Win32 GDI blitting, and automatically switches to deterministic zero-popup headless mode when `flags & 1` or `JOT_HEADLESS=1`.
  - **Linux `elf-exe`**: standalone zero-libc framebuffer + PCM audio runtime with strict capability/bounds/handle-generation checks and deterministic FNV-1a pixel frame hashing.
- **Standalone Verified Desktop Demo (`examples/app_standalone_desktop.jots`)**:
  Unites `lib/vfont.jots` (anti-aliased vector outline font), `lib/text2d.jots` (zero-JS 2D window chrome), `lib/strconv.jots`, `cap.win_open` / `cap.win_present` / `cap.win_poll_event` / `cap.win_audio_write` / `cap.win_close`, certified through full 3-tier `JOT-HYBRID/8`.
- **Adversarial Suite 96 & Dual-OS Verification**:
  Added **Suite 96** (`kTotalSuites = 96`) verifying 3-tier `JOT-HYBRID/8`, zero-libc `pe-exe` & `elf-exe` emission, direct standalone execution under `JOT_HEADLESS=1` (`JOT-STANDALONE-DESKTOP frames=4 audio=256 lit=... PASS`), fail-closed rejection without `@cap.grant(win)`, and zero-impact `stage1/jotc` compatibility on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.3.7] - 2026-12-29 — `@import`-Aware Pure-`.jots` Linker (`jotlink`), Zero-Alloc B-Tree (`lib/btree.jots`) & Anti-Aliased Vector Outline Font (`lib/vfont.jots`)

`v0.3.7` pushes pure-`jot` general-purpose engineering further by eliminating import blindness in the self-hosted Merkle DAG linker (`tools/jotlink.jots`) and adding two zero-allocation, fully verified foundational pure-`.jots` libraries (`lib/btree.jots` and `lib/vfont.jots`, bringing `lib/` to **25 modules**).

### Highlights

- **`@import`-Aware Pure-`.jots` Compositional Linker (`tools/jotlink.jots`)**:
  Parses `@import "..."` directives inside every graph node (supporting both repo-root `"lib/..."` and manifest-relative `"./..."` paths), reads and SHA-256 hashes every imported dependency directly into the compositional Merkle root (`MerkleIn`), reports `imports_resolved` in both JSON and text outputs, and rejects missing imports fail-closed (`JOT-COMP-CERT/1 REJECTED error=import_missing`). Certified through full 3-tier `JOT-HYBRID/8` without increasing region count or stack budget.
- **Zero-Alloc Ordered B-Tree (`lib/btree.jots`) & Scalable Anti-Aliased Vector Outline Font (`lib/vfont.jots`)**:
  - `lib/btree.jots`: Iterative CLRS order-4 B-Tree (`btree_init`, `btree_split_child`, `btree_insert`, `btree_get`, `btree_range_count`, `btree_min_key`, `btree_max_key`, `btree_verify_order`) with zero dynamic allocation and static step-budget proofs.
  - `lib/vfont.jots`: Scalable anti-aliased vector outline font rasterizer covering `'0'..'9'`, `'A'..'Z'`, and space (`vfont_blend_px`, `vfont_stroke_seg`, `vfont_draw_seg_at`, `vfont_draw_glyph`, `vfont_draw_text`) at arbitrary pixel scales.
  - `examples/app_btree_vfont.jots`: Hard real-time (`proof.zero_alloc()` + `proof.wcet_cycles(8000000)`, verified `7,023,256` cycles, `808 B` max stack) demonstration uniting both libraries.
- **Adversarial Suite 95 & Dual-OS Verification**:
  Added **Suite 95** (`kTotalSuites = 95`) verifying `examples/app_btree_vfont.jots` (3-tier `JOT-HYBRID/8` + live execution with 20 inserts, `>= 4` B-Tree splits, ordering verification, and dual-scale AA vector rendering), `tools/jotlink.jots` 3-tier verification + zero-C++ `jotc2` build, `jot link examples/app_modular_tick.jotg --json` (`imports_resolved: 4`), 1-byte import-tamper Merkle sensitivity, and fail-closed `error=import_missing` rejection on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.3.6] - 2026-12-29 — Pure-`.jots` Migration & Differential Equivalence Harness (`jotmigrate` / `jot migrate`)

`v0.3.6` completes the 100% pure-`jot` stack roadmap (`v0.3.2`–`v0.3.6`), adding a self-hosted zero-C++ migration and bit-exact equivalence verification harness (`tools/jotmigrate.jots`, bringing the pure-`.jots` self-hosted suite to **20 programs**), integrated into the unified pure-`.jots` `jot` CLI (`jot migrate`) and documented in `docs/MIGRATION_TO_PURE_JOT.md`.

### Highlights

- **Pure-`.jots` Migration & Equivalence Verifier (`tools/jotmigrate.jots`, `JOT-MIGRATE/1`)**:
  Built directly by zero-C++ `jotc2` into standalone zero-libc `pe-exe` / `elf-exe` and certified through full 3-tier `JOT-HYBRID/8`:
  - `jot migrate --scaffold <unit> -o <out.jots> [--json]`: generates a complete 4-layer (`@axiom` / `@topology` / `@wave` / `@silicon`) real-time `proof.zero_alloc()` + `proof.wcet_cycles` `.jots` skeleton that passes full 3-tier verification immediately out of the box.
  - `jot migrate --diff <legacy_ref.bin> <jot_cand.bin> [--json]`: performs exact byte-by-byte & FIPS 180-4 SHA-256 equivalence checking (`EQUIVALENT` exit 0 vs `DIVERGENT` exit 1 with exact `diff_bytes` and `first_diff` byte offset).
- **Unified Pure-`.jots` CLI & Zero-C++ Pure Bootstrap (20 Programs)**:
  Wired `jot migrate` into `tools/run/proclib.jots` and `tools/jot.jots`, updated `scripts/bootstrap_pure.{ps1,sh}` and Suite 58 to build and SHA-256-audit all **20 pure-`.jots` programs** (`stage1/jotc` + 19 `tools/`), and published `docs/MIGRATION_TO_PURE_JOT.md`.
- **Adversarial Suite 94 & Full Dual-OS Verification**:
  Added **Suite 94** (`kTotalSuites = 94`) verifying `tools/jotmigrate.jots` + `tools/jot.jots` 3-tier `JOT-HYBRID/8`, zero-C++ `jotc2` self-compilation, out-of-the-box 3-tier verification of `--scaffold` output, exact-match `EQUIVALENT`, 1-byte bit-flip `DIVERGENT` (`first_diff=1337`), and length-mismatch `DIVERGENT` (`first_diff=4090`). Verified on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings) plus full Linux `scripts/bootstrap_pure.sh` (20 pure-`.jots` programs + 11-suite zero-C++ `jot test`).

---

## [v0.3.5] - 2026-12-29 — Complete Vertical Bare-Metal `jot OS v8`: Zero-JS 2D Window Compositor, UTF-8 & Bounded-Tick on Live QEMU

`v0.3.5` proves the complete 100% pure-`jot` vertical stack from bare-metal x86-64 hardware all the way to a graphical multi-window desktop in a single zero-linker `45.6 KB` ELF64 kernel (`examples/jot_os_kernel_v8.jots`) with zero C/C++ runtime, zero JavaScript, zero browser, and zero dynamic allocation (`proof.zero_alloc()`).

### Highlights

- **Vertical Bare-Metal Desktop Kernel (`examples/jot_os_kernel_v8.jots`)**:
  Unifies hardware W^X paging + PIT IRQ0 + multi-process Ring-3 `iretq`/`syscall`/`sysret` IPC (`[P1][P2]`), real VirtIO-blk legacy PCI Split-Virtqueue DMA (`cap.hal_blk_rw`), strict RFC 3629 multi-byte UTF-8 boot-command decoding (`lib/utf8.jots`), Bounded-Tick event ring & deterministic FNV-1a state digest (`lib/tick.jots`), SHA-256 Merkle Superblock persistence (`JOTV8OS!`, `lib/crypto.jots`), and a zero-JS 2D graphical window compositor (`lib/text2d.jots` + `lib/gfx2d.jots`) blitted to real Bochs VBE LFB VRAM (`cap.hal_fb_blit`) with hardware readback checksum verification. Passes full 3-tier verification (`verify_ir` + `JOT-CERT/6` 6,624 instructions / 1,672 B worst-case stack / `zero_alloc=PASS` + `JOT-HYBRID/8`).
- **Live QEMU 10.1.2 Verification & Adversarial Suite 93**:
  Added **Suite 93** (`kTotalSuites = 93`) booting `jot_os_kernel_v8.elf` live on QEMU 10.1.2 with both a valid multi-byte UTF-8 boot command (`"JOT V8 日"`, 10 B / 8 codepoints -> `utf8_ok=1 tick_ev=8 blk_rt=1 ui_ok=1 fb_ok=1 PASS` + host `disk.img` sector 1 SHA-256 & `tick_state_digest` verification) and an adversarial invalid UTF-8 surrogate payload (`0xED 0xA0 0x80` -> bare-metal fail-closed `utf8_ok=0 FAIL`). Verified on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.3.4] - 2026-12-29 — Modular Pure-`.jots` App Foundation: `@import`-Aware Compositional Linker, RFC 3629 UTF-8, Bounded-Tick & Zero-JS Text UI

`v0.3.4` eliminates the scaling bottlenecks for writing large resident applications 100% in pure `.jots`, upgrading `jot link` (`JOT-COMP-CERT/1`) to resolve `@import` dependencies automatically inside multi-unit `.jotg` graphs with $O(\Delta)$ incremental verification, and adding three zero-allocation standard library modules (`lib/utf8.jots`, `lib/tick.jots`, `lib/text2d.jots`).

### Highlights

- **`@import`-Aware Compositional Proof Linking (`src/jot_compositional.hpp`)**:
  Graph nodes in `.jotg` manifests now automatically invoke `resolve_imports` before verification and Merkle root hashing, enabling large multi-module apps sharing `@import "lib/..."` modules to verify incrementally with $O(\Delta)$ cache hits when only one module's `L1..L3` lowering changes.
- **Zero-Alloc Resident App Standard Library (`lib/utf8.jots`, `lib/tick.jots`, `lib/text2d.jots`)**:
  - `lib/utf8.jots`: Strict RFC 3629 1/2/3/4-byte UTF-8 decoder/encoder/validator rejecting overlong sequences, UTF-16 surrogates (`0xD800..0xDFFF`), out-of-range codepoints (`> 0x10FFFF`), and truncated trails.
  - `lib/tick.jots`: Standard **Bounded-Tick Architecture** (`tick_init`, `tick_push_event`, `tick_pop_event`, `tick_begin`, `tick_state_digest`) providing a deterministic 16-slot event ring + FNV-1a state digest compatible with `proof.zero_alloc()` and `proof.wcet_cycles`.
  - `lib/text2d.jots`: Hard real-time zero-JS ARGB32 window chrome and UTF-8 text renderer (`text_rect_fast`, `text_outline_fast`, `text_glyph1`, `text_draw_utf8`, `text_draw_window`).
- **Modular Real-Time App Graph & Adversarial Suite 92 (`examples/mod_app_{input,render}.jots`, `examples/app_modular_tick.jotg`)**:
  Both modules pass full 3-tier verification (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`) with `proof.zero_alloc()` and hard WCET bounds (`586,535` and `878,682` cycles). Added **Suite 92** (`kTotalSuites = 92`) verifying compositional linking, 2/2 cache hits + 1/2 $O(\Delta)$ incremental re-verification, 1–4 byte UTF-8 decoding + 4/4 malformed UTF-8 rejection, and live framebuffer rendering. Verified on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.3.3] - 2026-12-29 — Standalone Zero-Libc AOT Kernel Async I/O Ring (`pe-exe` Win32 IOCP & `elf-exe` Linux `io_uring`)

`v0.3.3` removes the C++ host runtime bottleneck for high-throughput asynchronous I/O: units using `cap.io_ring_*` (`CapOpId 94..101`, including `IORING_REGISTER_BUFFERS` fixed-buffer zero-copy ops) now compile directly via `jot build --format pe-exe|elf-exe` into **zero-libc, zero-`liburing`, zero-C++ standalone native executables** that speak directly to the OS kernel async ring.

### Highlights

- **Zero-Libc Standalone Async I/O Ring Dispatcher (`emit_dispatch_v033` in `src/jot_aot_exe_runtime.hpp`, wired in `src/jot_aot_emit.hpp`)**:
  - **Linux (`elf-exe`)**: Hand-assembled x86-64 dispatcher invokes raw kernel syscalls **`SYS_io_uring_setup (425)`**, **`SYS_io_uring_enter (426)`**, **`SYS_io_uring_register (427)`** (`IORING_REGISTER_BUFFERS` / `IORING_UNREGISTER_BUFFERS`), `SYS_mmap (9)` (`IORING_OFF_SQ_RING` / `IORING_OFF_SQES`), and submits true **`IORING_OP_READ_FIXED (4)` / `IORING_OP_WRITE_FIXED (5)` / `IORING_OP_READ (22)` / `IORING_OP_WRITE (23)`** SQEs directly (with automatic raw `SYS_pread64`/`SYS_pwrite64` fallback only if seccomp blocks `io_uring`).
  - **Windows (`pe-exe`)**: Dynamically resolves native `kernel32.dll` **`CreateIoCompletionPort`**, **`PostQueuedCompletionStatus`**, and **`GetQueuedCompletionStatus`** alongside `OVERLAPPED` offset-addressed `ReadFile`/`WriteFile` with zero CRT or C++ dependency.
  - Emitted strictly on demand (`cfg.ext_ops_v033 != 0`), preserving **zero byte impact** on all existing Stage 0 / Stage 1 images and the `SHA-256(jotc2) == SHA-256(jotc3)` cross-OS fixed point.
- **Standalone Execution Verification (Adversarial Suite 91)**:
  Added **Suite 91** (`kTotalSuites = 91`): compiles both `examples/cli_async_io_ring_fixed.jots` and `examples/cli_async_io_ring.jots` to standalone `pe-exe` and `elf-exe` binaries after full 3-tier verification (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`), executes both standalone native binaries directly as OS processes (zero `jot` host), and confirms bit-exact output (`JOT-IO-RING-FIXED/1 PASS` / `JOT-IO-RING/1 PASS`) and persisted disk bytes. Verified on Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (Suites 91/89/86, 0 warnings).

---

## [v0.3.2] - 2026-12-29 — Pure-`.jots` Vulkan SPIR-V 1.3 Compiler (`jotc_spirv`), Independent `JOT-SPIRV-CERT/1` TCB & Unified `jot --arch spirv`

`v0.3.2` completes **100% pure-`.jots` self-hosted coverage across all 6 target backends** (x86-64 AVX2, ARM64 NEON, RISC-V 64 RVV 1.0, NVIDIA PTX, WebAssembly 1.0, and **Vulkan SPIR-V 1.3**), adding `tools/jotc_spirv.jots` (binary SPIR-V 1.3 emitter + independent zero-trust `JOT-SPIRV-CERT/1` Minimal TCB verifier) and wiring `--arch spirv` directly into the unified pure-`.jots` `jot` CLI driver.

### Highlights

- **Pure-`.jots` Vulkan SPIR-V 1.3 Compiler & Independent `JOT-SPIRV-CERT/1` TCB (`tools/jotc_spirv.jots`)**:
  - Emits valid Khronos SPIR-V 1.3 compute binaries (`0x07230203`, `0x00010300`, `OpCapability Shader`, `GLSL.std.450`, `OpMemoryModel Logical GLSL450`, `OpEntryPoint GLCompute`, `OpExecutionMode LocalSize`, `StorageBuffer` bindings, `PushConstant` scalars, `Workgroup` shared memory, `OpControlBarrier`, structured `OpSelectionMerge` / `OpLoopMerge`).
  - Includes an independent pure-`.jots` `JOT-SPIRV-CERT/1` Minimal TCB (`spv_tcb_verify`, also exposed via `--verify-spv`) that validates header/magic/version/bound, instruction framing, opcode whitelist, SSA result-ID uniqueness, storage-class whitelist, `Workgroup` shared memory bounds (`<= 49,152 B`), `LocalSize` bounds (`1..1024`), and single closed `OpFunction`..`OpFunctionEnd`.
  - Passes full 3-tier verification (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`) and builds directly via zero-C++ `jotc2` as part of the **19-program pure-`.jots` bootstrap** (`scripts/bootstrap_pure.{ps1,sh}`).
- **Unified Pure-`.jots` Driver (`tools/jot.jots`, `tools/run/proclib.jots`) & Adversarial Suite 90**:
  - Wired `jot verify --arch spirv` and `jot build --arch spirv -o <out.spv>` into the standalone zero-C++ `jot` driver.
  - Added **Suite 90** (`kTotalSuites = 90`): bootstraps pure-`.jots` `jotc_spirv` + `jot` from `jotc2`, emits `gpu_shared_reduce_f32.spv` and `axpy_f32.spv`, cross-verifies with Stage 0 `JOT-SPIRV-CERT/1`, live-executes both binaries in the lockstep multi-thread workgroup emulator (`128` threads / `4` barriers bit-exact), and confirms **5/5 adversarial sabotage rejection** via `jotc_spirv --verify-spv`. Verified on Windows MSVC `/W4 /WX` (0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (`bootstrap_pure.sh` 19 pure-`.jots` programs, 70/70 PASS, 0 warnings).

---

## [v0.3.1] - 2026-12-28 — Fixed-Buffer Zero-Copy Async I/O (`IORING_REGISTER_BUFFERS` / IOCP) & `jot bench --io-ring`

`v0.3.1` extends `jot`'s zero-libc kernel async I/O ring (`v0.2.8`) with **registered fixed-buffer zero-copy I/O (`cap.io_ring_register_buf` / `cap.io_ring_submit_fixed_read` / `cap.io_ring_submit_fixed_write`)** and a built-in multi-threaded **`jot bench --io-ring [--json]`** benchmark, eliminating per-operation kernel page-pinning overhead on Linux `io_uring` (`SYS_io_uring_register 427`) and Windows `IOCP`.

### Highlights

- **Zero-Libc Fixed-Buffer Registration & Zero-Copy Submission (`src/jot_io_ring.hpp`)**:
  - **Linux**: Invokes raw `SYS_io_uring_register (427)` with `IORING_REGISTER_BUFFERS (0)` / `IORING_UNREGISTER_BUFFERS (1)` (up to 8 pre-registered `iovec` slots per ring, unregistered automatically on `close()`), and submits true **`IORING_OP_READ_FIXED (4)` / `IORING_OP_WRITE_FIXED (5)`** SQEs referencing `sqe.buf_index`.
  - **Windows**: Pre-validates and pins registered buffer slots (`VirtualLock` / `VirtualUnlock` on `close()`), dispatching overlapped `ReadFile` / `WriteFile` directly against registered IOCP slots.
- **Static Capability Enforcement & `JOT-HYBRID/8` Support (`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`)**:
  Added 3 capability ops (`CapOpId 99..101`, `kCapOpLast = 101`, Suite 57 synced): `cap.io_ring_register_buf(ring, Buf, len) -> buf_idx`, `cap.io_ring_submit_fixed_read(ring, fd, buf_idx, len, offset, tag) -> 1` (`@cap.grant(fs_read)`), and `cap.io_ring_submit_fixed_write(ring, fd, buf_idx, len, offset, tag) -> 1` (`@cap.grant(fs_write)`), modeled deterministically in `CapHost` for full 3-tier `JOT-HYBRID/8` certification.
- **Verified Demo (`examples/cli_async_io_ring_fixed.jots`), Multi-Thread Benchmark (`jot bench --io-ring`) & Adversarial Suite 89**:
  - `examples/cli_async_io_ring_fixed.jots` passes all 3 tiers (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`), registers 4 buffers, executes batched zero-copy fixed writes/reads, and verifies SHA-256 bit-exactness.
  - Added `jot bench --io-ring [--json]` in `src/jot_bench.cpp` / `src/jot_main.cpp`, benchmarking 1T (2 MiB / 512 × 4 KiB) and 4T (8 MiB / 2,048 × 4 KiB) across sync, standard async ring, and fixed-buffer zero-copy modes (Windows 4T IOCP fixed-zero-copy **1,674.9 MiB/s / 428.8 kIOPS**, **+45.6%** over sync; Linux 1T `io_uring` fixed-zero-copy **+30.1%** over standard `io_uring`).
  - Added **Suite 89** (`kTotalSuites = 89`) covering 3-tier certification, fail-closed capability checks, live OS fixed-buffer registration (`fixed_reg=1` on both Windows IOCP and Linux `SYS_io_uring_register 427`), and a 4-thread parallel zero-copy stress test. Verified on Windows MSVC `/W4 /WX` (Suites 89/86/57, 0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (Suites 89/86/57, 0 warnings).

---

## [v0.3.0] - 2026-12-28 — Bare-Metal `jot OS v7` Live TCP + RFC 8446 TLS 1.3 HTTPS over VirtIO-net DMA

`v0.3.0` achieves a bare-metal verified networking milestone: a single **57,504-byte zero-linker, zero-libc, `proof.zero_alloc()` x86-64 ELF64 kernel (`examples/jot_os_kernel_v7.jots`)** boots directly on live QEMU 10.1.2, brings up hardware W^X paging, PIT timer IRQ0, multi-process Ring-3 `iretq`/`syscall`/`sysret` IPC (`[P1][P2]`), and real VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA, then runs a **pure-`.jots` Ethernet + ARP + IPv4 + RFC 793 TCP + RFC 8446 TLS 1.3 (`X25519` + `HKDF-SHA256` + `ChaCha20-Poly1305`) HTTPS client** against a real host OpenSSL 3 TLS 1.3 HTTPS server.

### Highlights

- **Pure-`.jots` Bare-Metal RFC 793 TCP + RFC 8446 TLS 1.3 Microkernel (`examples/jot_os_kernel_v7.jots`)**:
  - Implements zero-allocation Ethernet/ARP (including live ARP request reply), RFC 1071 IPv4/TCP pseudo-header checksums, full RFC 793 TCP 3-way handshake (`SYN` → `SYN-ACK` → `ACK`), segmented `PSH+ACK` transmission, in-order `RxQ` stream reassembly (`8 KiB`), and `FIN+ACK` teardown over `cap.hal_net_tx` / `cap.hal_net_rx`.
  - Imports `lib/tls13.jots` (`lib/crypto.jots`) directly into Ring-0 with `proof.zero_alloc()`, executing RFC 7748 X25519 ECDHE key exchange, SHA-256 transcript hashing, HKDF-SHA256 key schedule, `TLS_CHACHA20_POLY1305_SHA256` AEAD record sealing/opening, constant-time Server `Finished` MAC verification, encrypted `GET / HTTP/1.1`, and `HTTP/1.1 200 OK` + `"JOT-OS-V7-BAREMETAL-HTTPS-OK"` payload verification.
  - Certified by `JOT-CERT/6` (`9,266` x86-64 instructions, `0` diagnostics, `proof.zero_alloc() = PASS`, call-graph depth `13`, worst-case stack `3,248 B`, `ElfKernel = 57,504 B`).
- **Live QEMU 10.1.2 + Host OpenSSL 3 TLS 1.3 Verification (Adversarial Suite 88)**:
  Added **Suite 88** (`kTotalSuites = 88`): spawns an ephemeral Node.js OpenSSL 3 `TLSv1.3` (`TLS_CHACHA20_POLY1305_SHA256`) HTTPS server, boots `jot_os_kernel_v7.elf` in live `qemu-system-x86_64` via SLIRP `guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:<port>`, and confirms both kernel serial telemetry (`[P1][P2]` + `[JOT-OS-V7] BOOT ... wx=1 arp_ok=1 tcp_ok=1 tls13_ok=1 https_ok=1 p1_exit=1042 p2_ipc=966 PASS`, `isa-debug-exit rc=1`) and host OpenSSL 3 server logs (`SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256 method=GET url=/`). Verified on Windows MSVC `/W4 /WX` (0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (Suite 88 + Suite 84 live QEMU PASS, 0 warnings).

---

## [v0.2.9] - 2026-12-28 — Unified Pure-`.jots` `jot` CLI Driver (`link`, `opt`, `--arch rv64`)

`v0.2.9` wires the three pure-`.jots` next-generation tools (`jotlink`, `jotopt`, `jotc_rv64`) directly into the zero-C++ unified pure-`.jots` `jot` CLI driver (`tools/jot.jots` + `tools/run/proclib.jots`), so the standalone zero-C++ release binary (`jot` / `jot.exe`) now dispatches `jot link`, `jot opt`, `jot verify --arch rv64`, and `jot build --arch rv64` natively with zero C++ toolchain involvement.

### Highlights

- **Zero-Offset-Shift Process Table Extension (`tools/run/proclib.jots`)**:
  Added `@const bytes PL_EXT_TOOLS = utf8("jotlink|jotopt|jotc_rv64")` (`tool id 13, 14, 15`) without shifting any byte offset in `PL_TEXT`, preserving full compatibility across `jotrun`, `jotmorph`, `jottest`, and `jot` (`jothybrid` verified).
- **Unified Pure-`.jots` Driver Dispatch (`tools/jot.jots`)**:
  Added `jo_ext_eq` over `@const bytes JO_EXT = utf8("link|opt|rv64")`, routing `jot link` → `jotlink`, `jot opt` → `jotopt`, and `jot verify|build --arch rv64` → `jotc_rv64` while preserving all existing subcommands and `JOT-S1-CERT/1` + `jothybrid` verification (`jot pe-exe = 67,584 B`, `elf-exe = 68,080 B`).
- **Verification**: Added adversarial **Suite 87** (`kTotalSuites = 87`), verified on Windows MSVC `/W4 /WX` (Suite 87 + Suite 58 + `bootstrap_pure.ps1`, 0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (Suite 87 + `bootstrap_pure.sh`, 0 warnings).

---

## [v0.2.8] - 2026-12-28 — Zero-Libc Kernel Async I/O Rings (`cap.io_ring_*`: Linux `io_uring` / Windows `IOCP`)

`v0.2.8` closes the remaining async I/O limitation in `jot`'s hosted runtime by introducing capability-gated, zero-dependency **kernel asynchronous I/O rings (`cap.io_ring_*`)**—backed directly by **Linux kernel `io_uring`** (raw syscalls `SYS_io_uring_setup 425` / `SYS_io_uring_enter 426` + `mmap` SQ/CQ/SQE rings with zero `liburing` dependency) and **Windows `IOCP`** (`CreateIoCompletionPort` + `ReOpenFile(..., FILE_FLAG_OVERLAPPED)` + `GetQueuedCompletionStatusEx`)—fully certified under `JOT-CERT/6` + `JOT-HYBRID/8`.

### Highlights

- **Zero-Dependency Kernel Async I/O Ring Backend (`src/jot_io_ring.hpp`)**:
  - **Linux**: Defines exact 64-byte `IoUringSqe` / 16-byte `IoUringCqe` kernel UAPI structures directly without `liburing`, maps SQ/CQ/SQE rings (supporting `IORING_FEAT_SINGLE_MMAP`), submits batched `IORING_OP_READ` (`22`) / `IORING_OP_WRITE` (`23`) requests with release/acquire ring barriers (`std::atomic_ref`), and reaps kernel completions via `SYS_io_uring_enter` (falling back gracefully to a `pread`/`pwrite` completion queue only if seccomp denies `io_uring_setup`).
  - **Windows**: Creates a native `CreateIoCompletionPort` (`IOCP`), reopens sandbox-confined file handles with `ReOpenFile(..., FILE_FLAG_OVERLAPPED)` (reopening the exact same kernel file object with zero TOCTOU symlink risk), dispatches true overlapped `ReadFile` / `WriteFile` operations, and reaps batched completions via `GetQueuedCompletionStatusEx`.
- **Capability Vocabulary & `JOT-HYBRID/8` Verification (`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`)**:
  Added 5 capability-gated async ring operations (`CapOpId 94..98`): `cap.io_ring_open(entries)`, `cap.io_ring_submit_read(ring, fd, Buf, len, offset, tag)` (`@cap.grant(fs_read)`), `cap.io_ring_submit_write(ring, fd, Buf, len, offset, tag)` (`@cap.grant(fs_write)`), `cap.io_ring_wait(ring, OutEvents, max_events, min_complete, timeout_ms)` (`cap_extent` 16-byte event stride proven by Tier 2 SMT), and `cap.io_ring_close(ring)`. Reusing `kCapFsRead | kCapFsWrite` preserves `kHostedCapsMask == 0x1f1fff` and `kKnownCapsMask == 0x1fffff` unchanged.
- **Verified Async I/O Ring Demo (`examples/cli_async_io_ring.jots`) & Adversarial Suite 86**:
  `cli_async_io_ring.jots` passes all 3 tiers (`JOT-CERT/6` + `JOT-HYBRID/8`, `2,521` insts, 0 diagnostics), submits concurrent batched async writes and reads over `cap.io_ring_*`, validates all 512 bytes with pure-`.jots` RFC 6234 SHA-256 (`crypto_ct_eq`), and verifies host disk persistence. Added **Suite 86** (`kTotalSuites = 86`, synced Suite 57 `kCapOpLast == 98`) including fail-closed capability grant tests and a 16-op concurrent scatter/gather stress test, passing both Windows MSVC `/W4 /WX` (**live `Windows IOCP`** + Suite 57 `208/208 PASS`, 0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (**live `Linux io_uring (syscalls 425/426)`** + Suite 57, 0 warnings).

---

## [v0.2.7] - 2026-12-28 — Pure-`.jots` Self-Hosted Next-Gen Toolchain (`jotlink`, `jotopt`, `jotc_rv64`) & Zero-C++ Live `qemu-riscv64` Parity

`v0.2.7` advances `jot` toward 100% self-hosted independence by implementing three flagship next-generation tools directly in pure `.jots`—compiled and certified by the zero-C++ Stage 1 compiler `jotc2` (18 pure-`.jots` programs total, zero C++, zero LLVM, zero linker)—and proving that RISC-V 64 + RVV 1.0 (`LMUL=m2, tu, mu`) machine code emitted by pure-`.jots` `jotc_rv64` executes live and bit-exact on official `qemu-riscv64 10.1.2` across `VLEN=128/256/512`.

### Highlights

- **Pure-`.jots` Compositional Merkle DAG Proof Linker (`tools/jotlink.jots`)**:
  Implements `JOT-COMP-CERT/1` in pure `.jots` (`@import "lib/crypto.jots"`, `"lib/strconv.jots"`): parses `@graph` / `@node` / `@edge` manifests, resolves relative (`../`) and absolute paths safely across Windows & Linux, verifies structural `@unit`/`@axiom`/`@wave`/`@silicon` contracts, runs Kahn's topological cycle detection (failing closed with `cycle_detected` / `unknown_edge_node`), and computes SHA-256 node digests + compositional Merkle root (`--json` supported). Certified by Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8` AND pure-`.jots` CDCL SAT-SMT `jotverify` (`68 proved, 0 refuted`).
- **Pure-`.jots` Proof-Carrying `@wave` Superoptimizer (`tools/jotopt.jots`)**:
  Implements `JOT-SUPEROPT/1` in pure `.jots`: hashes `L0 @axiom` before and after transformation with constant-time `crypto_ct_eq`, runs iterative fixed-point dead SSA statement elimination inside `@wave` while preserving all side-effecting calls (`cap.*`, `call.*`, `store.*`), supports `--write <out.jots>` and `--json`, and reduces `examples/opt_redundant_dsp.jots` (`35 -> 30` lines, `eliminated=5`) with Stage 0 `JOT-HYBRID/8` independently confirming the rewritten unit `VERIFIED`. Certified by pure-`.jots` `jotverify` (`54 proved, 0 refuted`).
- **Pure-`.jots` Zero-LLVM RISC-V 64 (`RV64GC` + `RVV 1.0`) Compiler & TCB (`tools/jotc_rv64.jots`)**:
  Emits genuine VLA `RVV 1.0` (`LMUL=m2, tu, mu`) and scalar `RV64IM` machine code (`axpy_f32`, `dot_f64` with ordered `vfredosum.vs`, `fnv1a_hash_u8`), verifies every emitted word with an independent pure-`.jots` `JOT-RV64-CERT/1` Minimal TCB decoder (forbidding `ecall`/`ebreak`, indirect `jalr`, invalid `vset*vli`), and emits zero-linker `EM_RISCV` (`e_machine=243`, `EF_RISCV_FLOAT_ABI_DOUBLE=4`) ELF64 `ET_REL` (`.o`) objects with `.text`, `.note.jot.cert`, `.symtab`, `.strtab`, and `.shstrtab`. Certified by pure-`.jots` `jotverify` (`60 proved, 0 refuted`).
- **Zero-C++ Pure Bootstrap Expansion (`scripts/bootstrap_pure.{ps1,sh}` & Suite 58 / 85)**:
  Expanded the zero-C++ bootstrap and official release artifacts from 15 to **18 pure-`.jots` programs** while keeping `jotc2 == jotc3` cross-OS fixed points bit-identical (`pe-exe: a72036de...`, `elf-exe: 20c3272a...`). Added adversarial **Suite 85** (`kTotalSuites = 85`), passing Windows MSVC `/W4 /WX` (Suite 85 + Suite 58 `148/148 PASS`, 0 warnings) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (**Suite 85 `9/9 PASS` including 7 LIVE `qemu-riscv64 10.1.2` runs across `VLEN=128/256/512` bit-exact** + `bootstrap_pure.sh`, 0 warnings).

---

## [v0.2.6] - 2026-12-28 — Bare-Metal `jot OS v6` on Live QEMU SLIRP: Real VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA (ARP + ICMP Ping)

`v0.2.6` completes the core bare-metal hardware I/O triad for `jot`'s zero-linker microkernel (`--format elf-kernel`): **storage** (`v0.2.4` VirtIO-blk DMA), **graphics** (`v0.2.4` Bochs VBE LFB), and now **live Ethernet networking** via real **VirtIO-net legacy PCI split-virtqueue RX/TX DMA**—demonstrating pure-`.jots` ARP resolution and IPv4/ICMP Echo Request-Reply (PING) live against QEMU 10.1.2's SLIRP router (`10.0.2.15 ↔ 10.0.2.2`) with zero C, zero libc, zero linker, and full 3-tier `JOT-CERT/6` + `JOT-HYBRID/8` verification.

### Highlights

- **Real VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA (`cap.hal_net_tx` / `cap.hal_net_rx`)** (`src/jot_ir.hpp`, `src/jot_aot_emit.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_kernel_emit.hpp`):
  Added freestanding HAL capabilities `cap.hal_net_tx(Frame, len)` (`CapOpId 92`, `@cap.grant(mmio)`) and `cap.hal_net_rx(Buf, cap, poll_iters)` (`CapOpId 93`, `@cap.grant(mmio)`). Strictly gated on `ExeConfig::hal_ops_v024` bit 2 (0-byte impact on `jot_os_kernel` through `v5`), `jot_kernel_emit.hpp` allocates guarded `.bss` RX/TX split-virtqueue rings (`32 KiB` each) and `16 KiB` DMA packet buffers (`4 × 2048 B` RX + `2048 B` TX), probes legacy VirtIO-net PCI (`0x1AF4:0x1000`), enables PCI I/O + Bus Master DMA (`0x0005`), negotiates `GUEST_FEATURES = 0` (exact 10-byte legacy `virtio_net_hdr`), pre-posts 4 RX descriptors on queue 0, transmits frames on queue 1 with bounded `used.idx` polling, and automatically strips/re-posts RX frames on receive.
- **Deterministic SLIRP ARP/ICMP Model in `CapHost` (`JOT-HYBRID/8`)** (`src/jot_hybrid_verify.hpp`):
  Modeled deterministic ARP reply and ICMP Echo Reply loopback inside `CapHost` so `jot_os_kernel_v6.jots` passes full 3-tier `JOT-CERT/6` (`zero_alloc=PASS`, `2,394` insts) + `JOT-HYBRID/8` (`IR == x86-64 machine code`) with cross-OS bit-identical `cert_digest` (`09a0cf521be943c0476c92b7cb4aa673e5b3975073ef1bad9ca00510afc290b9`).
- **Verified Bare-Metal `jot OS v6` Live ARP & ICMP Ping** (`examples/jot_os_kernel_v6.jots`):
  Zero-linker `ElfKernel = 26,576 B`. Booted live on `qemu-system-x86_64 10.1.2` (`-netdev user,id=n0 -device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56`), `jot OS v6` executes Ring-3 IPC (`[P1][P2]`), sends a 42-byte Ethernet+ARP request to `10.0.2.2`, receives the live gateway ARP reply (`arp_ok=1`), constructs a 64-byte IPv4+ICMP Echo Request with pure-`.jots` RFC 1071 checksums (`v6_inet_csum`), and validates the live ICMP Echo Reply plus all 22 payload bytes (`"JOT-OS-V6-VIRTIO-PING!"`, `icmp_ok=1`).
- **Verification**: Added adversarial **Suite 84** (`kTotalSuites = 84`, synced Suite 57 `kCapOpLast == 93`), passing Windows MSVC `/W4 /WX` (Suite 84, 82, 57) and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (Suite 84 live QEMU SLIRP ARP+ICMP PASS, Suite 82 live QEMU `v5` zero-regression PASS, 0 warnings).

---

## [v0.2.5] - 2026-12-28 — Live 3-ISA Bit-Exact Parity via Official `qemu-aarch64` & `qemu-riscv64` (`RVV 1.0` VLA `VLEN=128/256/512`)

`v0.2.5` closes the ARM64 & RISC-V 64 "accomplice bug" gap between our zero-LLVM compilers and internal emulators by executing all 7 certified compute, scalar, and hard real-time kernels live under official **`qemu-aarch64 10.1.2`** and **`qemu-riscv64 10.1.2`** across **three independent hardware vector widths (`VLEN=128`, `256`, `512`)**—proving **0-ULP bit-exact parity** (`x86-64 AVX2 == ARM64 NEON == RISC-V 64 RVV 1.0`) and catching two real RVV 1.0 silicon bugs on the first run.

### Highlights

- **Zero-Linker Cross-ISA QEMU Execution Harness** (`src/jot_cross_isa_harness.hpp`):
  Added W^X 64 KiB-page-safe static ELF64 harness emitters (`emit_arm64_qemu_harness` for `EM_AARCH64`, `emit_rv64_qemu_harness` for `EM_RISCV`) that wrap byte-identical `JOT-ARM64-CERT/2` and `JOT-RV64-CERT/1` certified machine code, refuse unverified certificates fail-closed, provision exact AAPCS64 / LP64D GPR+FPR arguments and 64-byte-aligned buffers, verify callee-saved register canaries (`x20` / `s1`, exiting `77` on clobber), and stream return registers plus post-call memory directly over raw Linux `write`/`exit_group` syscalls.
- **Two Real RVV 1.0 Hardware Bugs Caught & Fixed via Live `qemu-riscv64`** (`src/jot_rv64_emit.hpp`, `src/jot_rv64_tcb.hpp`):
  Running live `qemu-riscv64 -cpu rv64,v=true,vlen=128` immediately exposed two subtle hardware spec discrepancies invisible to a fixed-`VLEN=256` emulator:
  1. **`LMUL=m1` clamping on 128-bit RVV silicon** (`vl` clamped to `4` for `e32`): upgraded the RVV 1.0 emitter and `JOT-RV64-CERT/1` to **`LMUL=m2` with even-aligned vector register groups (`v2..v26`, scratch `v28/v30`)**, so a single binary executes full 256-bit `vec<f32,8>` / `vec<f64,4>` waves identically on `VLEN=128`, `256`, `512`, and wider RVV 1.0 hardware.
  2. **Tail-agnostic (`vta=1`) masked tail clobber**: switched `vset*vli` to **`tu, mu` (Tail/Mask Undisturbed)** so hardware `load.masked` / `mask.lt_u32` preserve zero-filled inactive tail lanes bit-for-bit.
  Also added dead-operand vector register reuse (in-place `vfmacc.vv`, immediate mask reclamation in `select`) and fail-closed exhaustion checks so complex multi-buffer kernels like `rt_rigid_step_f32` fit cleanly inside 13 `m2` vector groups with zero stack spills.
- **Verification**: Added adversarial **Suite 83** (`kTotalSuites = 83`), verifying **7/7** certified kernels (`axpy_f32`, `clamp_sum_f32`, `dot_f64`, `fnv1a_hash_u8`, `binary_search_u64`, `rt_pid_control_f32`, `rt_rigid_step_f32`) bit-exact across **x86-64 AVX2 native == `qemu-aarch64 10.1.2` (7/7) == `qemu-riscv64 10.1.2` (7/7, 15 `VLEN=128/256/512` runs)** alongside Suite 79 on both Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.2.4] - 2026-12-28 — Bare-Metal `jot OS v5` on Live QEMU: Real VirtIO-blk Legacy PCI Split-Virtqueue DMA & Bochs VBE Linear Framebuffer

`v0.2.4` advances `jot`'s zero-linker bare-metal microkernel (`--format elf-kernel`) from PCI device discovery to **live hardware DMA storage and linear framebuffer graphics** on real `qemu-system-x86_64` hardware—while preserving byte-exact zero regression on earlier kernels (`jot_os_kernel` through `v4`) and keeping every Ring-0 privileged instruction strictly confined to the kernel emitter's capability dispatcher.

### Highlights

- **Real VirtIO-blk Legacy PCI Split-Virtqueue 512B Sector DMA (`cap.hal_blk_rw`)** (`src/jot_ir.hpp`, `src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_kernel_emit.hpp`):
  Added freestanding HAL capability `cap.hal_blk_rw(Buf, len, sector, is_write)` (CapOpId `90`, requires `@cap.grant(mmio)`). Only when a unit uses `hal_blk_rw` (`ExeConfig::hal_ops_v024`), `jot_kernel_emit.hpp` allocates guarded identity-mapped `.bss` DMA pages (`dma_vring` 32 KiB for `qsz <= 1024`, `dma_data` 4 KiB bounce page), probes legacy VirtIO-blk PCI (`0x1AF4:0x1001`), enables PCI I/O Space & Bus Master DMA (`0x0005`), initializes the split-virtqueue via BAR0 I/O ports (`reset → ACK|DRIVER → features → PFN → DRIVER_OK`), builds 3-descriptor chains (`virtio_blk_outhdr → 512B bounce → status`), notifies queue 0, polls `used.idx` with `mfence`/`pause`, and checks `VIRTIO_BLK_S_OK == 0`.
- **Real Bochs VBE 32bpp Linear Framebuffer Blit & Hardware VRAM Readback (`cap.hal_fb_blit`)** (`src/jot_kernel_emit.hpp`, `src/jot_hybrid_verify.hpp`):
  Added freestanding HAL capability `cap.hal_fb_blit(Pixels, bytes, width, height)` (CapOpId `91`, requires `@cap.grant(mmio)`). Probes Bochs VGA (`0x1234:0x1111`), enables PCI Memory Space, dynamically maps BAR0 LFB (`0xC0000000..0xFE000000`) into `pd_high` using two W^X `NX | Uncached | RW` 2 MiB huge pages + `cr3` TLB reload, programs Bochs VBE DISPI (`0x01CE`/`0x01CF`) for `width × height × 32bpp LFB`, blits the verified pixel buffer to VRAM, issues `mfence`, and reads back every pixel from hardware VRAM to return an order-sensitive deterministic checksum matching `CapHost` (`JOT-HYBRID/8`).
- **Verified Bare-Metal `jot OS v5` Microkernel & Live QEMU Host-Disk Persistence Proof** (`examples/jot_os_kernel_v5.jots`):
  Full 3-tier `VERIFIED` (`JOT-CERT/6` `zero_alloc=PASS`, `4,317` insts + `JOT-HYBRID/8`, zero-linker `ElfKernel = 35,048 B`). Booted live on `qemu-system-x86_64 10.1.2` (`-vga std -drive ... -device virtio-blk-pci,disable-modern=on`), `jot OS v5` executes multi-process Ring-3 IPC (`[P1][P2]`), DMA-reads a host-seeded sector `0`, computes its pure-`.jots` RFC 6234 SHA-256 digest, DMA-writes a certified `"JOTBLK5!" || SHA-256(sector0) || (sector0[40..511] ^ 0x5A)` block to real disk sector `1`, verifies byte-exact DMA readback (`crypto_ct_eq`), renders a `64×64` ARGB32 pattern to the Bochs VBE linear framebuffer with hardware VRAM readback checksum verification (`fb_ok=1`), and persists sector `1` onto the host filesystem—verified cryptographically on the host after QEMU exits.
- **Verification**: Added adversarial **Suite 82** (`kTotalSuites = 82`), verifying full 3-tier verification, fail-closed `@cap.grant(mmio)` enforcement, zero regression on `jot_os_kernel_v4` (`37,416 B`) and `v3` (`25,744 B`), and live QEMU 10.1.2 boot + host disk persistence across Windows MSVC `/W4 /WX` and Linux GCC 14.3.0 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.2.3] - 2026-12-28 — Stage 1 Self-Hosted Sync (16-Slot `local.buf`, Zero-C++ CDCL SMT Verification & Stage-1 Standalone Zero-Libc TLS 1.3 PKI Binaries)

`v0.2.3` synchronizes the pure-`.jots` self-hosted compiler (`stage1/jotc.jots`) and zero-C++ CDCL SAT-SMT verifier (`tools/jotverify.jots`) with the `v0.2.2` X.509 v3 PKI & authenticated TLS 1.3 stack—achieving a new cross-OS bit-identical 3-stage fixed point with **0 KiB Linux Peak RSS regression** while enabling Stage 1 itself (zero C++, zero LLVM, zero linker, zero OpenSSL) to self-certify and emit standalone zero-libc Windows `pe-exe` (`74,752 B`) and Linux static-PIE `elf-exe` (`76,456 B`) authenticated TLS 1.3 PKI HTTPS clients that interoperate live with OpenSSL 3.

### Highlights

- **Stage 1 `local.buf` Expansion (`4 → 16` Slots) with Zero RSS Overhead** (`stage1/codegen_x64.jots`, `stage1/runtime_x64.jots`):
  Relocated Stage 1's per-function parameter/local-buffer descriptor tables (`reg[32]`, `local_n[16]`, `local_off[16]`, `local_size[16]`) to `Work[139392..139471]` inside an already-touched 4 KiB page, lifting the per-function `local.buf` limit from `4` to `16` without allocating a single extra memory page on Linux. Reached a verified cross-OS bit-identical 3-stage fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`): `pe-exe = a72036de6d0851401ac09dbd7237d41abd1820d2569a8c8a7f4d9e9cb6955838` (`310,272 B`) and `elf-exe = 20c3272a7c2093e17196f9eaf0d224e8042ea2eea714451425f787aa8565e4ac` (`314,408 B`), updated in lockstep across `scripts/bootstrap_pure.{ps1,sh}` and `tests/jot_adversarial_tests.cpp`.
- **Zero-C++ CDCL SAT-SMT Hardening of `lib/x509.jots`** (`lib/x509.jots`):
  Running our pure-`.jots` CDCL SAT-SMT verifier `tools/jotverify.jots` (built by `jotc2` with zero C++) against `examples/x509_verify_chain.jots` and `examples/cli_tls13_pki_client.jots` surfaced 4 real `u64` wraparound / empty-region edge cases (`voff + vlen`, `poff + plen`, and `CN == 0`). Tightening those guards yielded **`VERIFIED`** with **0 refuted** across all 3 units (`v022_x509_chain`: 80 proved / 0 refuted; `cli_tls13_pki_client`: 200 proved / 0 refuted; `v011_x509_verify`: 80 proved / 0 refuted).
- **Stage-1 Zero-Libc Authenticated TLS 1.3 PKI Binaries** (`examples/cli_tls13_pki_client.jots`, `examples/x509_verify_chain.jots`):
  Pure-`.jots` `jotc2` now self-certifies (`JOT-S1-CERT/1`) `v011_x509_verify` (`zero_alloc`), `v022_x509_chain` (`zero_alloc`), and `cli_tls13_pki_client` (`11,815 insts, 105 fns`), and deterministically emits standalone zero-libc `pe-exe` (`74,752 B`) and static-PIE `elf-exe` (`76,456 B`) binaries that execute live against OpenSSL 3 3-tier PKI TLS 1.3 servers (passing valid wildcard-SAN sessions and failing closed on rogue Root CA and wrong-hostname MITM attacks).
- **Verification**: Added adversarial **Suite 81** (`kTotalSuites = 81`), verified `PASS` alongside full `scripts/bootstrap_stage1.ps1`, `scripts/bootstrap_pure.{ps1,sh}` (15 pure-`.jots` tools + 11 `jot test` suites), and Linux Peak RSS budgets on both Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.2.2] - 2026-12-28 — Pure-`.jots` RFC 5280 X.509 v3 PKI Root-CA Chain Validation & Authenticated RFC 8446 TLS 1.3 Client

`v0.2.2` closes the X.509 PKI authentication gap in `jot`'s zero-libc networking stack. Without linking OpenSSL, BoringSSL, or any C library, pure-`.jots` verified code now performs full **RFC 5280 X.509 v3 certificate path validation** from end-entity leaf through intermediate CAs to a pinned Root CA trust anchor—enforcing ECDSA P-256 signatures, issuer/subject DN chaining, `BasicConstraints` (`cA=TRUE`), `pathLenConstraint`, `UTCTime`/`GeneralizedTime` validity windows, and RFC 6125 `SubjectAltName` (exact and single-label wildcard `dNSName`, strict SAN-overrides-CN, and CN fallback)—together with **RFC 8446 §4.4.2–4.4.3 TLS 1.3 `Certificate` and `CertificateVerify` (`ecdsa_secp256r1_sha256` / `0x0403`)** authentication live against OpenSSL 3.

### Highlights

- **Full Pure-`.jots` RFC 5280 X.509 v3 Chain & RFC 8446 `CertificateVerify` Verifier** (`lib/x509.jots`):
  Extended `lib/x509.jots` (preserving full backward compatibility with `x509_verify_cert_p256`) with `x509_parse_time_unix` (strict DER `UTCTime` / `GeneralizedTime` → exact Gregorian Unix timestamp), `x509_parse_extensions` (`BasicConstraints` OID `2.5.29.19` `cA` & `pathLenConstraint`, `SubjectAltName` OID `2.5.29.17`), `x509_parse_der_p256_at` / `x509_parse_der_p256_full` (verifying `ecdsa-with-SHA256` OID `1.2.840.10045.4.3.2` in both outer `Certificate` and `TBSCertificate`), `x509_match_dns_label` / `x509_match_hostname` (RFC 6125 case-insensitive exact & left-most wildcard `*.domain.tld`, strict SAN-overrides-CN, and Subject CN fallback), `x509_verify_chain_p256` (top-down 1..4-cert path validation with trust-anchor self-verification, SHA-256 wire-root deduplication, DN chaining, wall-clock validity, `cA=TRUE`, and RFC 5280 §6.1.4 `pathLenConstraint`), and `x509_verify_tls13_cert_verify_p256` (130-byte RFC 8446 §4.4.3 `64×0x20 || "TLS 1.3, server CertificateVerify" || 0x00 || TranscriptHash` ECDSA P-256 verification).
- **RFC 8446 TLS 1.3 Handshake Parsers & Authenticated PKI HTTPS Client** (`lib/tls13.jots`, `examples/x509_verify_chain.jots`, `examples/cli_tls13_pki_client.jots`):
  Added `tls13_parse_cert_chain` (handshake type `11`) and `tls13_find_cert_verify` (handshake type `15`) to `lib/tls13.jots`. Authored `examples/x509_verify_chain.jots` (`@cap.grant(none)`, `proof.zero_alloc()`) and `examples/cli_tls13_pki_client.jots` (`@cap.grant(stdio, net, args, clock, fs_read)`), which loads a pinned Root CA DER from disk, checks wall-clock certificate validity via `cap.clock_wall_ns()`, validates the full 3-tier `Leaf → Intermediate CA → Root CA` chain and `CertificateVerify` signature before verifying `Finished` and exchanging encrypted HTTP/1.1 traffic with OpenSSL 3.
- **Verification**: Added adversarial **Suite 80** (`kTotalSuites = 80`), verifying `JOT-CERT/6` (`proof.zero_alloc()`), exact & wildcard SAN matching, SAN-overrides-CN, CN fallback, **8/8** offline RFC 5280 / RFC 8446 rejection cases (rogue Root CA, expired & not-yet-valid certs, non-CA intermediate `cA=FALSE`, `pathLenConstraint=0` violation, 1-bit tampered Intermediate/Leaf/`CertificateVerify`), and **4/4** live OpenSSL 3 TLS 1.3 3-tier PKI interop & MITM rejection tests (valid connection PASS + rogue Root CA / wrong hostname / expired leaf rejected live with `TLS13_PKI FAIL_CHAIN`) on both Windows MSVC `/W4 /WX` and Linux GCC 13 `-Wall -Wextra -Werror` (0 warnings).

---

## [v0.2.1] - 2026-12-28 — Zero-LLVM RISC-V 64 (`RV64GC` + `RVV 1.0`) Backend, `JOT-RV64-CERT/1` Minimal TCB & Zero-Linker `EM_RISCV` ELF64

`v0.2.1` expands `jot` into a **6-target zero-LLVM compiler** (**x86-64 AVX2**, **ARM64 NEON**, **RISC-V 64 `RV64GC + RVV 1.0`**, **NVIDIA PTX**, **Vulkan SPIR-V 1.3**, and **WebAssembly 1.0**), closing the RISC-V / RVV architecture frontier without adding any external assembler, linker, or LLVM dependency. Pure `L0 @axiom / L2 @wave` units—including SIMD vector kernels, scalar control-flow algorithms, and hard real-time `proof.wcet_cycles` / `proof.zero_alloc()` kernels—now compile directly into 32-bit `RV64IMFD + RVV 1.0` (`VLEN=256`) machine code, receive independent zero-trust verification via `JOT-RV64-CERT/1`, execute deterministically in an architectural RV64+RVV emulator with bit-exact parity, and emit standalone W^X `EM_RISCV` ELF64 binaries.

### Highlights

- **Independent RISC-V 64 Minimal TCB & Deterministic RV64GC+RVV Emulator** (`src/jot_rv64_tcb.hpp`):
  Implemented `verify_rv64_machine_code()` (`JOT-RV64-CERT/1`) strictly decoupled from the encoder: decodes fixed 32-bit little-endian RV64IMFD + RVV 1.0 words, enforces a strict opcode whitelist, rejects `ecall` (`hazard.syscall`), `ebreak`/CSR (`hazard.trap`/`hazard.privileged`), indirect `jalr` (`hazard.indirect_branch`), platform register clobbers (`gp`/`tp`), unsaved LP64D callee-saved `s0..s11`/`fs0..fs11` writes (`abi.nonvolatile_reg`), unverified stack accesses (`abi.stack_oob`/`abi.stack_escape`), out-of-bounds branches (`cfi.branch_out_of_bounds`), missing `ret`, and static `proof.wcet_cycles` / `proof.zero_alloc()` violations, binding everything into a SHA-256 `Rv64Certificate`. Paired with `emulate_rv64()` featuring bounds-checked memory regions, guard-checked stack, LP64D callee-saved return canaries, exact IEEE-754 FMA, and `VLEN=256` RVV 1.0 state.
- **Untrusted Generic `@wave` → RV64GC + RVV 1.0 Compiler & Zero-Linker `EM_RISCV` ELF64 Emitter** (`src/jot_rv64_emit.hpp`):
  Lowers generic `@wave` SSA directly to LP64D RV64IMFD + RVV 1.0 (`vsetivli`, hardware strip-mined `vsetvli` masked tails, `vle32.v`/`vse32.v`/`vle64.v`/`vse64.v`, `vfmacc.vv`, `vfmin`/`vfmax`, `vfredosum.vs`/`vfredmax.vs`, `vmflt.vv`, `vmerge.vvm`) with scope-aware liveness reclamation and verified canonical callee-saved stack frames. Emits deterministic, zero-linker `EM_RISCV` (`243`, `EF_RISCV_FLOAT_ABI_DOUBLE`) ELF64 artifacts (`elf-obj` `.o`, W^X `elf-so` `.so` with `PT_DYNAMIC`, and W^X static PIE `elf-exe`) carrying `.note.jot.cert` provenance records.
- **CLI Integration** (`src/jot_main.cpp`):
  Added `jot verify <file.jots> --arch rv64 [--json]` (`schema: jot.verify.rv64/1`) and `jot build <file.jots> --arch rv64 --format elf-obj|elf-so|elf-exe -o <out> [--json]`.
- **Verification**: Added adversarial **Suite 79** (`7/7 PASS`, `kTotalSuites = 79`), verifying 7 existing pure `.jots` kernels (`axpy_f32`, `clamp_sum_f32`, `dot_f64`, `fnv1a_hash_u8`, `binary_search_u64`, `rt_pid_control_f32`, `rt_rigid_step_f32` — bit-exact across edge sizes), **6/6** `JOT-RV64-CERT/1` sabotage rejections, and deterministic `EM_RISCV` ELF64 emission on both Windows MSVC `/W4 /WX` and Linux GCC 13 `-Wall -Wextra -Werror` (0 warnings, cross-OS bit-identical `cert_digest`).

---

## [v0.2.0] - 2026-12-28 — Live Zero-Trust GPU Execution (Ada Tensor Core BF16 GEMM 35.5 TFLOP/s & Zero-SDK Vulkan 1.3 Compute Runtime)

`v0.2.0` brings `jot`'s zero-LLVM GPU stack from CPU-emulated certification onto **real physical silicon across both NVIDIA CUDA (`sm_89` Ada Lovelace Tensor Cores) and Khronos Vulkan 1.3 Compute (`vulkan-1.dll` / `libvulkan.so.1`)**, while preserving 100% deterministic CPU-only fallback for CI runners and `CUDA_VISIBLE_DEVICES=-1` sessions. All live hardware measurements below were collected on a dedicated local **NVIDIA GeForce RTX 4070 Ti SUPER** (`sm_89`, 66 SMs, 16 GB GDDR6X, Driver 610.88 / CUDA 13.3, Vulkan 1.4.341), reported separately from Google Colab Tesla T4 shared-cloud benchmarks.

### Highlights

- **Zero-SDK Vulkan 1.3 Compute Driver Runtime** (`src/jot_vulkan_runtime.hpp`):
  Added a standalone, header-free Khronos Vulkan Compute runtime (`jot::vk::VulkanCompute`) that dynamically resolves `vulkan-1.dll` (Windows) or `libvulkan.so.1` (Linux) with zero Vulkan SDK build dependencies. Every call to `dispatch_verified_spirv()` independently re-verifies raw SPIR-V 1.3 words with the Minimal TCB `JOT-SPIRV-CERT/1` (`spirv::verify_spirv_kernel`) **before** `vkCreateShaderModule`, failing closed on any uncertified or sabotaged binary without ever touching the GPU driver. Honors `JOT_VULKAN_DISABLE=1` and `CUDA_VISIBLE_DEVICES=-1`.
- **Live Hardware Acceleration for `@cap.grant(gpu)` Dual-ISA Bridge** (`src/jot_cap_gpu.hpp`):
  Upgraded `cap.gpu_dispatch_ptx` so certified binary SPIR-V 1.3 kernels dispatch directly on live Vulkan 1.3 hardware when available and seamlessly fall back to the lockstep CPU SPIR-V emulator when no GPU is present or GPU probing is disabled—preserving generation-tagged `GpuBuffer` safety, strict write non-aliasing, and zero-trust `cap.gpu_cert_denied` enforcement.
- **Register-Forwarded Ada Lovelace Tensor Core BF16 GEMM (`35.54 TFLOP/s` Bit-Exact)** (`src/jot_ptx_compiler.hpp`, `kernels/gpu_tensorcore_gemm_bf16.jots`, `kernels/gpu_tensorcore_gemm_bf16_tiled.jots`):
  Added a sound, disposable L3 compiler optimization (`detect_mma_reg_tiles` / `try_mma_reg_forward`) in `jot_ptx_compiler.hpp` that forwards private `gpu.mma_m16n8k16_{bf16,f16}` accumulator outputs directly into warp registers—eliminating 32 `st.shared.f32`/`ld.shared.f32` instructions and 4-way bank conflicts per K-step without altering `L0 @axiom`, `L2 @wave`, or `JOT-PTX-CERT/1`. Authored a multi-CTA 4-warp `64×32` tiled BF16 Tensor Core GEMM (`kernels/gpu_tensorcore_gemm_bf16_tiled.jots`) with 2×2 register-level fragment reuse.
- **Live RTX 4070 Ti SUPER (`sm_89` / Vulkan `1.4.341`) Measurements** (`src/jot_bench.cpp` `jot bench --gpu`):
  - `gpu_tensorcore_gemm_bf16_tiled` (zero-LLVM PTX `sm_89`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`): **`29.96 TFLOP/s`** (`71.7 µs`) at `1024³`, **`35.54 TFLOP/s`** (`483.3 µs`) at `2048³`, **`33.05 TFLOP/s`** (`4.16 ms`) at `4096³` — **`max|gpu-ref| = 0` (bit-exact)** (up from `16.4–18.2 TFLOP/s` before register forwarding, and `4.2×` faster than FP32 `gpu_gemm_f32`'s `8.46 TFLOP/s`).
  - `gpu_pathtracer_4k`: **`0.295 ms`** on live Vulkan 1.3 (`max_ch_diff = 0` vs CPU emulator AND `0` vs live CUDA `sm_89`).
  - `gpu_shared_reduce_f32` (`Workgroup` shared memory + `OpControlBarrier` + `PushConstant` + `wave.if`/`wave.for`): **`0.116 ms`** on live Vulkan 1.3 (`max|vk-ref| = 0`, matching live CUDA `sm_89` with `0` error).
  - Full `jot bench --gpu` suite: **55/55** CUDA parity cases PASS (`gpu_gemm_f32` `8,456 GFLOP/s`, `gpu_flash_attn_f32` `1,440 GFLOP/s`, `gpu_rigid_step_f32` `1,725 GB/s`, `gpu_physics_broadphase_f32` `295–330 Gpair/s`, `GpuRtBridge` 300/300 & 60/60 frames BIT-EXACT).
- **Verification**: Added adversarial **Suite 78** (`kTotalSuites = 78`), verified `PASS` on Windows MSVC `/W4 /WX` (both live RTX 4070 Ti SUPER CUDA+Vulkan AND `CUDA_VISIBLE_DEVICES=-1` CPU-fallback modes) and Linux GCC `-Wall -Wextra -Werror` (0 warnings, CPU-fallback mode).

---

## [v0.1.9] - 2026-12-28 — Real Zero-Trust Bare-Metal `jot OS v4` on QEMU (Multi-Process Ring-3 IPC, Merkle Block Store & VirtIO-blk/gpu/net)

`v0.1.9` completes the 5-stage pure-`jot` breakthrough roadmap by upgrading `jot`'s zero-linker bare-metal x86-64 OS kernel (`--format elf-kernel`) from a single Ring-3 test stub into a multi-process, capability-isolated microkernel booting live in `qemu-system-x86_64` with preemptive PIT IRQ0 timer ticks, two hardware-guarded Ring-3 task stacks communicating over a Ring-0 `syscall`/`sysretq` IPC gate, a zero-alloc RFC 6234 SHA-256 Merkle content-addressed block store with constant-time tamper detection, and full PCIe VirtIO-blk / VirtIO-gpu / VirtIO-net device discovery.

### Highlights

- **Multi-Process Isolated Ring-3 (`CPL=3`) Stacks & Hardware IPC Gate** (`src/jot_kernel_emit.hpp`, `src/jot_hybrid_verify.hpp`):
  Expanded the bare-metal ELF64 page table layout to provision two separate Ring-3 user stacks (`guard | user_stack | guard | user_stack1 | guard`, both `P|RW|U|NX`, audited by the boot-time W^X self-check) alongside a 96-byte, 3-entry W^X `P|U` RX user code page (`task_id=0` `v3` legacy, `task_id=1` Ring-3 producer on `user_stack`, `task_id=2` Ring-3 consumer on `user_stack1`). Added `HalState::ipc_msg` and hardware `IA32_LSTAR` syscalls `SYS_IPC_SEND` (`eax=2`, printing `[P1]`) and `SYS_IPC_RECV` (`eax=3`, printing `[P2]`), with exact parity in the `JOT-HYBRID/8` freestanding reference host model.
- **Zero-Alloc Verified SHA-256 Merkle Content-Addressed Block Store & VirtIO-net Frame Kernel** (`kernels/os_merkle_blkfs.jots`):
  Added a standalone pure-`.jots` `proof.zero_alloc()` kernel importing `lib/crypto.jots` (`crypto_sha256`, `crypto_ct_eq`) that hashes 64-byte storage blocks into a SHA-256 Merkle root, verifies authentic reads, flips 1 bit adversarially to prove immediate constant-time tamper rejection (`mfs_tamper=1`), and builds/verifies an RFC 1071 IPv4/UDP header checksum (`net_csum=1`).
- **Live QEMU Bare-Metal `jot OS v4` Microkernel** (`examples/jot_os_kernel_v4.jots`):
  Verified `jot_os_kernel_v4.jots` end-to-end through `verify_ir`, `JOT-CERT/6` (`proof.zero_alloc()`), and `JOT-HYBRID/8`, emitted a standalone **37,416 B** zero-linker ELF64 kernel image, and booted it live in `qemu-system-x86_64` with `-device virtio-blk-pci`, `-device virtio-gpu-pci`, and `-device virtio-net-pci`, confirming preemptive PIT IRQ0 timer ticks (`ticks>=2`), W^X CR3 paging (`wx=1`), all three VirtIO PCIe devices (`vblk=1 vgpu=1 vnet=1`), cross-task Ring-3 IPC (`[P1][P2]`, `p1_exit=1017 p2_ipc=439`), Merkle block-store authentication & tamper rejection (`mfs_ok=1 mfs_tamper=1`), and IPv4 checksum validation (`net_csum=1 PASS`).
- **Verification**: Added adversarial **Suite 77** (`PASS` on both Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror` with LIVE QEMU boot of both `jot_os_kernel_v4` and backward-compatible `jot_os_kernel_v3` Suite 71).

---

## [v0.1.8] - 2026-12-28 — Full-Feature SPIR-V 1.3 Compute, Dual-ISA GPU Bridge & Tensor/Graph Autodiff

`v0.1.8` elevates `jot`'s zero-LLVM GPU and differentiable AI stack from straight-line elementwise shaders to full structured compute kernels and multi-kernel reverse-mode tensor graphs. Pure `.jots` GPU kernels can now combine structured conditionals, loops, `Workgroup` shared memory, workgroup barriers, and `PushConstant` scalars across both Vulkan SPIR-V 1.3 and NVIDIA PTX `sm_89`, dispatch either ISA through the zero-trust `@cap.grant(gpu)` bridge, and synthesize multi-unit matrix/reduction backward graphs linked by `JOT-COMP-CERT/1`—all deterministically verified on CPU without requiring physical GPU hardware.

### Highlights

- **Full-Feature Zero-LLVM SPIR-V 1.3 Compute + Lockstep Workgroup Emulator** (`src/jot_spirv_emit.hpp`, `kernels/gpu_shared_reduce_f32.jots`):
  Upgraded `SpirvEmitter`, the independent `JOT-SPIRV-CERT/1` Minimal TCB (`verify_spirv_kernel`), and `emulate_spirv_compute` to support structured control flow (`wave.if`/`wave.else` → `OpSelectionMerge`/`OpBranchConditional`, `wave.for [iter]` → `OpLoopMerge`/`OpBranchConditional`), `Workgroup` shared memory (`gpu.shared` + `shared.load`/`shared.store`, enforcing `max_shared_bytes` with `spv.shared_overflow`), and `PushConstant` scalar `@axiom` arguments. Replaced sequential thread stepping with a lockstep multi-thread workgroup interpreter that synchronizes all workgroup invocations at `OpControlBarrier` and fails closed on barrier divergence. Verified bit-matching cross-ISA parity between SPIR-V 1.3 and PTX `sm_89` on the shared-memory reduction kernel `kernels/gpu_shared_reduce_f32.jots`.
- **Dual-ISA Zero-Trust `@cap.grant(gpu)` Bridge** (`src/jot_cap_gpu.hpp`):
  `cap.gpu_dispatch_ptx` now auto-detects both NVIDIA PTX text (`JOT-PTX-CERT/1`) and binary SPIR-V 1.3 (`0x07230203`, verified by `JOT-SPIRV-CERT/1` before lockstep `emulate_spirv_compute` execution with `PushConstant` scalar forwarding and generation-tagged `GpuBuffer` writeback), rejecting sabotaged binaries in either ISA with `cap.gpu_cert_denied` while strictly honoring `CUDA_VISIBLE_DEVICES=-1`.
- **Tensor & Multi-Kernel Compositional Reverse-Mode Autodiff** (`src/jot_autodiff.hpp`):
  Added `synthesize_gemm_backward_jots(M, N, K)` (synthesizing standalone `gemm_bwd_da` for $dA = dC\,B^\top$, `gemm_bwd_db` for $dB = A^\top\,dC$, and a `JOT-COMP-CERT/1` `.jotg` compositional manifest linking both zero-alloc units) and `synthesize_row_center_backward_jots(N)` (non-elementwise coupled row-reduction Jacobian transpose $dX_i = dY_i - \frac{1}{N}\sum_j dY_j$). Every synthesized backward unit is independently verified by `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`, executed natively in W^X AVX2 memory, and checked against numerical central finite differences within `< 2e-3`.
- **Verification**: Added adversarial **Suite 76** (`6/6 PASS` on Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror`) while keeping Suite 72 (`v0.1.4`) and Suite 75 (`v0.1.7`) 100% green.

---

## [v0.1.7] - 2026-12-28 — AI-Driven Proof-Carrying `@wave` Superoptimizer (`JOT-SUPEROPT/1` / `jot opt`)

`v0.1.7` operationalizes `jot`'s **Removable Optimization by Construction** architecture across arbitrary `.jots` units. Instead of trusting complex compiler optimization passes inside a monolithic TCB, `jot opt` treats its entire E-graph algebraic rewriter, FMA contractor, and loop/cache schedule explorer as completely untrusted—promoting a re-synthesized `L1..L3` candidate only after it preserves the cryptographic `L0 @axiom` digest, passes independent `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8` verification, matches the baseline under live W^X differential execution, and beats the baseline on real host silicon timing.

### Highlights

- **Untrusted E-Graph & Schedule Re-Synthesizer (`JOT-SUPEROPT/1`)** (`src/jot_wave_superopt.hpp`):
  Added `jot::waveopt::superoptimize_unit`, an iterative multi-pass `L1..L3` re-synthesizer supporting cross-scope constant folding (`u64`/`f32`/`f64`), algebraic identities (`+0`, `*1`, `*0`, `x-x`), power-of-2 strength reduction (`imul`/`udiv.checked`/`urem.checked` → `bit.shl`/`bit.shr`/`bit.and`), local SSA common subexpression elimination, copy propagation, dead SSA elimination, `fp.mode(bounded_reassoc)`-gated `fmul`+`fadd` → `ffma` contraction, loop unroll search (`unroll(2)` / `unroll(4)`), and `tier.residency` schedule exploration.
- **Zero-Trust 4-Stage Proof Gate + Live W^X Differential Oracle**:
  Every synthesized candidate is re-parsed from its canonical `.jots` text and audited through (1) bit-identical `compute_axiom_digest` L0 contract pinning (`opt.axiom_drift`), (2) `verify_ir` static bounds/aliasing checks, (3) `JOT-CERT/6` machine-code TCB certification, (4) `JOT-HYBRID/8` 3-tier verification, and (5) live W^X RX differential equivalence (`opt.diff_mismatch`, exact bitwise equality under `strict_ieee` / integer ops, tight relative bound under `bounded_reassoc`) plus interleaved `steady_clock` host benchmarking.
- **`jot opt` CLI & Flagship DSP Benchmark Unit** (`src/jot_main.cpp`, `examples/opt_redundant_dsp.jots`):
  Added `jot opt <file.jots> [--write <out.jots>] [--iters N] [--bench-n N] [--no-unroll] [--no-fma] [--no-bench] [--json]`. On `examples/opt_redundant_dsp.jots`, `jot opt` compresses statements `32 -> 11` (and non-unrolled x86-64 code `41 -> 23` instructions, `196 -> 106 B`) while discovering an independently verified 4x-unrolled FMA schedule delivering **~1.38–1.39× measured speedup** on both Windows and Linux in `< 100 ms`.
- **Verification**: Added adversarial **Suite 75** (`6/6 PASS` on Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror`), confirming end-to-end optimization on both `bounded_reassoc` and `strict_ieee` kernels (exact `0.0` diff) plus **4/4 fail-closed sabotage rejections** (`AxiomMutation` → `opt.axiom_drift`, `UnsoundFmaStrictIeee` → `opt.hybrid_rejected`, `DropBoundsProof` → `opt.ir_rejected`/`opt.hybrid_rejected`, and memory-safe `WrongAlgebraicRewrite` → `opt.diff_mismatch`).

---

## [v0.1.6] - 2026-12-28 — Standalone Zero-Libc AOT Parity (`mmap`, Lock-Free Atomics & Parallel BF16)

`v0.1.6` brings read-only memory-mapped file I/O (`cap.mmap_*`) and hardware lock-free atomics (`cap.atomic_*`) directly into `jot`'s zero-linker, zero-libc standalone executables (`--format pe-exe` on Windows and static PIE `--format elf-exe` on Linux). Certified pure-`.jots` AI and systems applications can now map large read-only weight or asset files, decode BF16 tensors across OS worker threads via `cap.parallel_for`, and coordinate shared counters with hardware `lock xadd`/`lock cmpxchg` inside self-contained ~12–13 KiB binaries with no C++ host, no `libc`, and zero byte perturbation to existing Stage 1 fixed-point binaries.

### Highlights

- **Zero-Libc Standalone `cap.mmap_*` Runtime (ops `77..80`)** (`src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`):
  Added an isolated, opt-in x86-64 machine-code dispatcher (`emit_dispatch_v016`, emitted only when a unit grants `mmap` or uses `cap.atomic_*`, keeping all existing `DISPATCH_HI` / Stage 1 images byte-identical). Implements `cap.mmap_open_ro`, `cap.mmap_size`, `cap.mmap_read`, and `cap.mmap_close` natively on both Windows (`CreateFileA`, `GetFileSizeEx`, `CreateFileMappingA`, `MapViewOfFile`, `UnmapViewOfFile`, `CloseHandle`) and Linux (raw `openat(AT_FDCWD, O_RDONLY|O_NOFOLLOW)`, `fstat`, `mmap(PROT_READ)`, `munmap`, `close`), enforcing relative-path sandbox validation (rejecting `..`, drive letters, absolute paths, and NUL bytes) and generation-tagged handle slots.
- **Zero-Libc Hardware Lock-Free Atomics (`cap.atomic_add` / `cap.atomic_cas`, ops `81..82`)** (`src/jot_aot_exe_runtime.hpp`):
  Added `Asm::lock_cmpxchg` and zero-syscall `lock xadd` / `lock cmpxchg` dispatch inside `emit_dispatch_v016` with strict 8-byte alignment and region-bounds validation (unaligned or out-of-bounds offsets fail closed with `UINT64_MAX`).
- **Flagship Standalone Parallel BF16 + `mmap` + Atomics App** (`examples/app_standalone_bf16_mmap.jots`):
  Added a pure-`.jots` standalone application (`@cap.grant(mmap, parallel, stdio)`) that maps a binary BF16 weight file, rejects a `../escape.bin` sandbox traversal attempt, decodes BF16 values across 4 parallel OS worker threads (`cast.bf16_to_f32`), exercises `cap.atomic_add` and `cap.atomic_cas` alongside an adversarial unaligned access check, and prints `PASS mmap=64 atomic=42 cas=99 bf16_ok=1 sb_denied=1`.
- **Verification**: Added adversarial **Suite 74** (`PASS` on both Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror`), verifying `app_standalone_bf16_mmap.jots` end-to-end through `JOT-CERT/6` + `JOT-HYBRID/8`, emitting both `pe-exe` (`13,312 B`) and static PIE `elf-exe` (`12,232 B`), executing the standalone zero-libc binary live on each host OS, and preserving the cross-OS Stage 1 fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`) and Linux Peak RSS budgets (`fft_radix4_f32 = 512 KiB`, `jotc = 1,408 KiB`).

---

## [v0.1.5] - 2026-12-28 — Compositional Merkle Proof Linking (`JOT-COMP-CERT/1`) & $O(\Delta)$ Incremental Verification

`v0.1.5` breaks the monolithic single-unit verification and 2,048-span scale ceiling without weakening any Minimal TCB. Instead of re-verifying an entire multi-unit program on every edit, `jot` now separates each unit's pure `L0 @axiom` contract summary from its replaceable `L1..L3` implementation, verifies units in parallel behind HMAC-authenticated Merkle proof certificates, and links arbitrary DAGs of certified units in microseconds.

### Highlights

- **Compositional Merkle Proof Linker (`JOT-COMP-CERT/1`)** (`src/jot_compositional.hpp`):
  Added `compute_axiom_digest(ir)` (canonical SHA-256 of `@axiom` + `@cap.grant`, strictly invariant under `L1 @topology` / `L2 @wave` / `L3 @silicon` rewrites), parallel multi-core node verification (`verify_and_link_graph`), and an independent compositional graph TCB (`link_verified_graph`). The linker verifies every node's `JOT-CERT/6` + `JOT-HYBRID/8` cryptographic binding, pinned edge contract digests (`comp.axiom_mismatch`), DAG acyclicity (`comp.cycle_detected`), transitive capability attenuation (`comp.cap_escalation`), transitive `proof.zero_alloc()` propagation (`comp.zero_alloc_violation`), compositional worst-case WCET sum (`comp.wcet_exceeded`), and max call-path stack depth (`comp.stack_exceeded`).
- **$O(\Delta)$ Incremental Proof Scaling**:
  When an AI agent rewrites `L1..L3` optimizations inside one unit of a multi-unit graph while preserving its `L0 @axiom` contract, only the modified unit is re-compiled and re-verified (`reverified_nodes == 1`); all unchanged units hit their HMAC-authenticated Merkle proof certificates (`cached_nodes == N - 1`, 0 ms SMT re-run) and the graph linker re-certifies the updated `graph_merkle_root` in microseconds.
- **Zero-Trust Multi-Unit Native Runtime (`CompositionalRuntime`)**:
  Loads every certified unit in a `JOT-COMP-CERT/1` graph into W^X RX memory only after validating certificate integrity and SHA-256 code binding, enabling native execution across arbitrarily many independently verified x86-64 AVX2 units.
- **`jot link` CLI & Real-Time Compositional Manifest** (`src/jot_main.cpp`, `examples/comp_rt_pipeline.jotg`):
  Added `jot link <manifest.jotg> [--json] [--cache-dir <dir>] [--no-cache]` and a real-time 3-kernel DAG manifest linking `rt_pid_control_f32`, `rt_rigid_step_f32`, and `rt_audio_biquad_f32` under strict compositional WCET, stack, and zero-alloc budgets.
- **Verification**: Added adversarial **Suite 73** (`9/9 PASS` on Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror`), proving 12-unit parallel verification, 1/12 $O(\Delta)$ incremental re-verification, native 12-stage W^X pipeline execution, and 6/6 adversarial rejections (contract drift, cycle, capability escalation, zero-alloc violation, WCET overflow, and 1-byte code tampering).

---

## [v0.1.4] - 2026-12-28 — Zero-Trust GPU Rendering & High-Perf AI (CPU-Verified Edition)

`v0.1.4` completes the zero-trust GPU and AI compute stack in `jot`, adding direct pure-`.jots` Tensor Core lowering, a zero-LLVM Vulkan SPIR-V 1.3 compute backend with its own independent Minimal TCB, a capability-gated host-to-GPU dispatch bridge, and compile-time reverse-mode automatic differentiation. Every GPU and AI feature in this release is deterministically verified on CPU without requiring physical GPU hardware during CI.

### Highlights

- **Direct `.jots` → PTX `sm_89` Tensor Core & Async Copy Lowering** (`src/jot_ptx_compiler.hpp`, `kernels/gpu_tensorcore_gemm_bf16.jots`):
  Pure `.jots` GPU kernels can now directly emit NVIDIA Ampere/Ada warp-level Tensor Core instructions (`gpu.mma_m16n8k16_bf16` / `gpu.mma_m16n8k16_f16` → `mma.sync.aligned.m16n8k16.row.col.f32.{bf16.bf16,f16.f16}.f32`) and `cp.async` synchronization (`gpu.cp_async_commit`, `gpu.cp_async_wait_all`), along with `u32`/`u64`/`f32` conversions and bitcasts. The flagship 16×8×16 BF16 GEMM kernel compiles to PTX, passes independent `JOT-PTX-CERT/1` certification, and matches the reference matrix multiply within `< 1e-4` on the deterministic CTA/warp emulator.
- **Zero-LLVM Vulkan SPIR-V 1.3 Compute Backend + Independent Minimal TCB (`JOT-SPIRV-CERT/1`)** (`src/jot_spirv_emit.hpp`, `kernels/gpu_pathtracer_4k.jots`):
  `jot` now compiles pure `@wave` GPU kernels directly into binary SPIR-V 1.3 (`0x07230203`) without `glslang`, `spirv-tools`, or Vulkan SDK headers. An independent raw-word Minimal TCB (`verify_spirv_kernel`) validates the binary header, opcode whitelist, SSA uniqueness, and compute execution mode, and a deterministic CPU workgroup interpreter (`emulate_spirv_compute`) executes certified modules. The dual-backend PBR raytracer (`gpu_pathtracer_4k.jots`) compiles to both PTX `sm_89` and SPIR-V 1.3 and produces matching pixels (`<= 1` LSB channel delta across 1,024 rendered pixels), while sabotaged SPIR-V binaries (corrupted magic or illegal opcodes) are rejected.
- **Zero-Trust Host-to-GPU Capability Bridge (`@cap.grant(gpu)`, ops `84..89`)** (`src/jot_cap_gpu.hpp`, `examples/app_gpu_ai_bridge.jots`):
  Hosted `.jots` applications can now allocate generation-tagged device buffers, transfer data, and dispatch PTX kernels via `cap.gpu_info`, `cap.gpu_alloc`, `cap.gpu_upload`, `cap.gpu_download`, `cap.gpu_free`, and `cap.gpu_dispatch_ptx`. Every dispatched kernel is independently certified by `JOT-PTX-CERT/1` before execution; uncertified or sabotaged PTX (such as an injected `trap;`) fails closed with `cap.gpu_cert_denied`, and writable buffer aliasing is rejected.
- **Zero-Trust Compile-Time Reverse-Mode Automatic Differentiation** (`src/jot_autodiff.hpp`):
  `jot::autodiff::synthesize_reverse_grad_jots` transforms differentiable pure `f32` `@wave` loops into standalone reverse-mode adjoint `.jots` units (`_grad`). Because the AD synthesizer is untrusted by design, its output is independently verified end-to-end by `verify_ir`, `JOT-CERT/6`, and `JOT-HYBRID/8` before executing natively on x86-64 AVX2, matching analytical gradients within `< 1e-4`.
- **Verification**: Added adversarial **Suite 72** (`9/9 PASS` on Windows MSVC `/W4 /WX` and Linux GCC `-Wall -Wextra -Werror`) and preserved the cross-OS Stage 1 fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).

---

## [v0.1.3] - 2026-12-27 — Real Bare-Metal `jot OS` on QEMU

`v0.1.3` upgrades `jot`'s zero-linker x86-64 bare-metal kernel target (`--format elf-kernel`) from Ring-0-only execution to genuine hardware privilege separation, booting a formally verified pure-`.jots` microkernel inside `qemu-system-x86_64` with real Ring-3 user execution and PCIe VirtIO device discovery.

### Highlights

- **Real Hardware Ring-3 (`CPL=3`) `iretq` + `syscall`/`sysretq` Gate & W^X User Pages** (`src/jot_kernel_emit.hpp`):
  The bare-metal ELF kernel image now initializes a 64-bit TSS (`IST1`/`RSP0`), GDT Ring-3 code/data segments, `IA32_STAR`/`IA32_LSTAR`/`IA32_FMASK` MSRs, and 4-level x86-64 page tables enforcing W^X isolation (RX user code page `P|U`, RW+NX user stack `P|RW|U|NX`, and supervisor-only `U=0` kernel pages).
- **Freestanding HAL Expansion (`kOpHalRing3Exec = 83` & PCIe/VBE Ports)** (`src/jot_ir.hpp`):
  Added `cap.hal_ring3_exec` (under `@cap.grant(irq)`) to transition into unprivileged Ring-3 code and handle hardware `syscall` traps, and expanded the static HAL I/O port allowlist to include PCIe configuration space (`0xCF8..0xCFF`) and QEMU/Bochs VBE (`0x1CE..0x1CF`).
- **Live QEMU Microkernel Verification** (`examples/jot_os_kernel_v3.jots`, Suite 71):
  Verified `jot_os_kernel_v3.jots` end-to-end through `JOT-CERT/6` (`proof.zero_alloc()`) and `JOT-HYBRID/8`, emitted a standalone zero-linker ELF64 kernel image, and booted it live in `qemu-system-x86_64` with `-device virtio-blk-pci` and `-device virtio-gpu-pci`, confirming Ring-3 syscalls, W^X CR3 paging, and PCIe VirtIO enumeration (`[R3][JOT-OS-V3] BOOT ... wx=1 ... vblk=1 vgpu=1 r3_sys=2 r3_exit=4207 PASS`).
- **Spec-Parity Restoration**: Restored `kMaxUnitFunctionSpans = 2048` and `kCapHandleSlots = 64` to maintain exact Stage 0 / Stage 1 / standalone parity across all CI suites.

---

## [v0.1.2] - 2026-12-27 — Native Graphics/Audio, Sandbox `mmap`, Atomics & Flagship Native Apps

`v0.1.2` expands `jot` beyond CLI utilities and browser Wasm into standalone native desktop graphics, PCM audio, multi-gigabyte read-only asset/model mapping, and lock-free shared-memory concurrency—all protected by explicit capability grants and static/runtime bounds checks.

### Highlights

- **Native Window, Input & PCM Audio Capability (`@cap.grant(win)`, ops `72..76`)** (`src/jot_cap_native.hpp`, `src/jot_cap_io.hpp`):
  Added `cap.win_open`, `cap.win_present`, `cap.win_poll_event`, `cap.win_close`, and `cap.win_audio_write` with dynamic Win32 GDI (`user32`/`gdi32`) and Linux X11 (`dlopen("libX11.so.6")`) backends plus deterministic headless offscreen rendering for CI—requiring zero extra link flags.
- **Sandbox-Confined Zero-Copy Read-Only `mmap` (`@cap.grant(mmap)`, ops `77..80`)**:
  Added `cap.mmap_open_ro`, `cap.mmap_size`, `cap.mmap_read`, and `cap.mmap_close` backed by `CreateFileMapping`/`MapViewOfFile` (Windows) and `mmap(PROT_READ)` (Linux), strictly confined inside `SandboxFs` so path escapes (`..`), symlinks, and reserved device names are denied.
- **Lock-Free Atomics (`@cap.grant(parallel)`, ops `81..82`)**:
  Added 8-byte aligned, bounds-checked `cap.atomic_add` and `cap.atomic_cas` (`std::memory_order_seq_cst`) for multi-threaded pure-`.jots` workloads.
- **Three Verified Flagship Pure-`.jots` Native Applications** (Suite 70, `22/22 PASS`):
  - `examples/app_native_pathtracer.jots`: Multi-core parallel PBR sphere raytracer presenting frames through `cap.win_present`.
  - `examples/app_native_llm.jots`: Zero-copy `mmap` BF16 Transformer inference engine using `cast.bf16_to_f32` and `cap.parallel_for`.
  - `examples/app_native_desktop.jots`: Zero-browser native desktop compositor with event dispatch, audio synthesis, and atomic counters.

---

## [v0.1.1] - 2026-12-27 — Language Core v2

`v0.1.1` strengthens the core `jot` language, verification throughput, and pure-`.jots` cryptography stack to support AI inference, zero-copy slicing, safe indirect dispatch, and X.509 certificate verification.

### Highlights

- **Multi-Core Parallel Modular Verification**: Parallelized `SymWalk` and `tier2_machine` verification across function spans to accelerate hybrid verification of larger multi-function modules.
- **Branchless IEEE-754 `f16` & `bf16` Conversions**: Added `cast.f32_to_f16`, `cast.f16_to_f32`, `cast.f32_to_bf16`, and `cast.bf16_to_f32` with bit-exact NaN/Inf/subnormal handling for AI tensor workloads.
- **Bounds-Proved Zero-Copy Slicing (`region.slice` / `region.slice_mut`)**: Enabled safe sub-region views without copying buffers while proving slice containment statically in the verifier.
- **Static-Allowlist CFI Indirect Calls (`call.table`)**: Added control-flow-integrity-checked indirect dispatch restricted to compile-time allowlists of verified `@fn` targets.
- **Pure-`.jots` ASN.1 DER X.509 v3 & NIST P-256 ECDSA (`lib/x509.jots`, `examples/x509_verify_p256.jots`)**: Implemented zero-dependency X.509 certificate parsing and P-256 ECDSA signature verification directly in `.jots` (Suite 69).

---

## [v0.1.0] - 2026-12-27 — Initial Release

Initial public release of the **jot** 4-layer synthesis language (`L0 @axiom` → `L1 @topology` → `L2 @wave` → `L3 @silicon`), zero-LLVM / zero-linker native compiler toolchain, independent Minimal TCBs, and interactive `jot OS` browser desktop.

### Highlights

- **Self-Hosted Pure-`.jots` Toolchain**: Minimal C++ genesis seed bootstrapping 15 pure-`.jots` tools (`jotc`, `jotfmt`, `jotview`, `jotbuild`, `jotverify`, `jothybrid`, `jotc_ptx`, `jotc_arm64`, `jotc_wasm`, `jotrun`, `jotmorph`, `jotos`, `jotbridge`, `jottest`, `jot`) reaching a bit-identical cross-OS 3-stage fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).
- **Multi-Target Native & GPU Codegen**: Direct lowering and independent Minimal TCBs for **x86-64 AVX2** (`JOT-CERT/6` + `JOT-HYBRID/8`), **ARM64 NEON** (`JOT-ARM64-CERT/2`), **NVIDIA PTX** (`JOT-PTX-CERT/1` including FP16/BF16, `cp.async`, and `mma.sync` verification), and **WebAssembly 1.0** (`JOT-WASM-CERT/1`).
- **Interactive `jot OS` & 4-Layer `jot Studio` (`web/`, `os/`)**: Zero-CDN Wasm desktop running on GitHub Pages with Merkle-chunked SHA-256 Vault, real-time 4-layer `.jots` Studio, verified Wasm apps, and multi-provider AI integration (Browser Built-in AI, local Ollama, zero-API-key Subscription CLI bridge, and optional session BYOK).
- **Pure-`.jots` Standard Library & Networking (`lib/`, `examples/`)**: 20 `@import` modules including RFC 7748 X25519 and RFC 8446 TLS 1.3 AEAD verified against OpenSSL, hard real-time WCET/zero-alloc kernels, certified live code morphing (`jot morph`), and initial bare-metal QEMU microkernel foundations (Suites 1–68).
