# jot Phase 2 Specification — Multi-Core P-Core Spatial Topology, AOT Non-Temporal Multi-Versioning, Custom ARM64 NEON Backend, and Human-View Projector

Phase 2 completes the four architectural pillars from `docs/ROADMAP.md` (Phase 2) while strictly preserving `jot`'s Stage-0 principles: zero external dependencies (no LLVM, no OpenMP, no external solvers), zero intermediate repository artifacts (`/W4 /WX`), and 100% Minimal TCB zero-trust verification.

---

## 1. Multi-Core Spatial Topology, Lock-Free Ownership Channels, and $dI/dt$ Soft-Ramp (`src/jot_multicore.hpp`)

### 1.1 Physical P-Core Discovery & Persistent Worker Pool (`PcoreTopologyPool`)
- Uses Win32 `GetLogicalProcessorInformationEx(RelationProcessorCore)` intersected with `GetProcessAffinityMask` to enumerate every distinct **physical core** in the highest `EfficiencyClass` (Golden Cove P-cores on Alder Lake; all physical cores on non-hybrid hosts).
- Selects **one logical thread per physical P-core** (lowest set bit of each core's `GroupMask[0].Mask`) to eliminate SMT execution-port contention. On i7-12700K this yields `8` physical Golden Cove P-cores.
- Spawns `max_workers - 1` persistent background worker threads (worker 0 runs on the calling thread or its own pinned worker, ensuring every participating thread is explicitly pinned via `SetThreadAffinityMask` to its distinct physical P-core) with RAII graceful shutdown.

### 1.2 Lock-Free Cache-Line Ownership Channel (`CacheLineChannel<T, Capacity>`)
- Single-Producer / Single-Consumer (SPSC) ring buffer (`Capacity` power of two >= 2):
  - `head_` and `tail_` live on separate `alignas(64)` cache lines (`std::atomic<uint64_t>` with `memory_order_acquire` / `memory_order_release`).
  - Every slot `slots_[i]` is `alignas(64)` (zero false sharing between adjacent slots or producer/consumer indices).
  - Non-blocking `try_push(T)` / `try_pop(T&)` operations; zero heap allocation after construction.

### 1.3 Static Non-Contention Partition Proof (`OwnershipPartition`, `proof.no_race`)
- Before dispatching any multi-core mutable kernel, `build_no_race_partition(...)` computes per-worker work ranges `[start_w, end_w)` and mutable output byte spans `[out_lo_w, out_hi_w)` and passes them through an independent `verify_no_race_partition(spans)`:
  - Every active worker's output span `[out_lo_w, out_hi_w)` is non-empty (`out_lo_w < out_hi_w`).
  - Spans are strictly sorted and non-overlapping (`out_hi_{w-1} <= out_lo_w`).
  - **Cache-line non-contention (`cache_line_clean`)**: For every consecutive pair `(w-1, w)`, `(out_hi_{w-1} - 1) / 64 < out_lo_w / 64` (no two workers EVER write to the same 64-byte cache line — zero false sharing!).
    - For `gemm_f32`: partition `M` in multiples of `lcm(6, rows_per_64B_line)` when `M` is large, or ensure row strips never share a 64B line (`(end_w * ldc * 4) % 64 == 0` for `ldc % 16 == 0`, or pad/adjust split to exact 64B line boundary, gracefully clamping active worker count `<= available_clean_strips`).
    - For `spmv_csr_f32`: partition `NRows` in multiples of `16` floats (`64 B` cache line of `Y`!) so every worker writes strictly disjoint 64-byte cache lines of `Y`.
    - For `axpy_f32` / `axpy_f32_aot`: partition `N` in multiples of `16` floats (`64 B` cache line of `Y`!).

### 1.4 $dI/dt$ Soft-Ramp Wave (`SoftRampConfig`, `safety.ramp_wave`)
- Prevents instantaneous all-core AVX2/FMA current step (`Vdroop` / overshoot) when activating multiple P-cores:
  - `SoftRampConfig { bool enabled = true; double step_us = 4.0; uint32_t initial_cores = 1; }`
  - Dispatches workers in geometrically expanding waves (`1 -> 2 -> 4 -> 8` cores), spacing wave launches by `step_us` microseconds via serialized `RDTSCP` delay (no OS sleep jitter).
  - Records a `MultiCoreTelemetry` telemetry struct: `requested_cores`, `active_cores`, `no_race_verified`, `cache_line_disjoint`, `ramp_enabled`, `ramp_span_us`, per-worker `start_offset_us`, `exec_us`, `cpu_id`, and `migrated_count`.

### 1.5 Multi-Core Verified Dispatchers
- `ffi_call_gemm_f32_mt(pool, unit, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, mc, kc, nc, threads, ramp, telemetry*)`:
  - Runs the full FFI gate (non-NULL, alignment/strides, overflow, `C` disjoint from `A` and `B`, `MXCSR FTZ/DAZ == 0`, finite `alpha/beta`) ONCE at ingress.
  - Each physical P-core worker maintains its own private `GemmWorkspace` (zero cross-core packing contention).
  - Executes the TCB + 3-Tier verified `gemm_micro_6x16_f32` kernel on its disjoint row strip `[m_lo, m_hi)`.
- `ffi_call_spmv_csr_f32_mt(pool, unit, csr, X, len_x, Y, threads, ramp, telemetry*)`:
  - Runs full `SealedCsrMatrix` + `X`/`Y` FFI gate ONCE, then partitions rows across P-cores on 16-row (64B) boundaries, calling the verified `@wave` `spmv_csr_f32` kernel on each worker's sub-row slice via an offset `row_ptr` view (Wait: `row_ptr[r]` holds absolute indices into `col_idx`/`val`, so `spmv_csr_f32` with `row_ptr + r_lo`, `nrows = r_hi - r_lo`, `Y + r_lo` works with ZERO changes to `spmv_csr_f32`!! Verify `Y + r_lo` is 32B aligned: `r_lo` multiple of 16 floats = 64 bytes -> ALWAYS 64B aligned!).

---

## 2. AOT Cache-Regime Multi-Versioning & Non-Temporal Streaming (`vmovntps`)

### 2.1 Minimal TCB Extension (`src/jot_tcb.hpp`)
- Whitelist `vmovntps m256, ymm` (`VEX.256.0F 2B`, `L=1`, `pp=0`, `W=0`, memory-only destination, `writes_mem = true`, `access_bytes = 32`).
- Enforce weak-ordering safety invariant whenever `vmovntps` appears in a unit:
  - Every `ret` must be preceded by `sfence` (`0F AE F8`) before `vzeroupper` (canonical exit sequence: `sfence; vzeroupper; ret` — no branch may target `vzeroupper` or `ret`, bypassing `sfence`!).
  - Diagnostics: `abi.sfence_missing`, `abi.sfence_bypass`.
  - Add `bool uses_nt_stores = false;` to `VerificationCertificate` (hashed into `cert_digest`, bump tag to `JOT-CERT/4` or fold cleanly into `JOT-CERT/4` & `kProofCacheBlobVersion = 4`).

### 2.2 AOT Multi-Versioned `axpy_f32_aot` (`examples/axpy_f32_aot.jots` + `src/jot_x64_encoder.hpp`)
- Template name: `uop.template(axpy_f32.aot_regime_nt)` (`abi::KernelAbi::AxpyF32` — identical ABI to `axpy_f32_raw(rcx=N, rdx=X, r8=Y, r9=&KernelCtx{alpha}) -> void`!).
- Single verified code unit with 0-cycle runtime dispatch on `N`:
  - **L1 regime (`N <= 4096`)**: 4× unrolled AVX2 `vmovaps` load + `vfmadd231ps` + `vmovaps` store.
  - **L2/L3 regime (`4097 <= N <= 2097152`)**: 4× unrolled AVX2 + `prefetcht0 [X + 512]` / `prefetcht0 [Y + 512]`.
  - **DRAM streaming regime (`N > 2097152`, > 8 MiB per vector)**: 4× unrolled AVX2 + **`vmovntps`** (non-temporal streaming store bypassing RFO cache allocation, `tier.residency(Y, nt_bypass)`)!
  - Masked tail (`vmaskmovps`) for `N % 8`, followed by `sfence; vzeroupper; ret`.
- Verified across all 3 tiers in `src/jot_hybrid_verify.hpp` (Tier 1 exact `strict_ieee` FMA per element, Tier 2 affine bounds & 32B alignment for all `vmovaps`/`vmovntps`, Tier 3 termination + concrete oracle across all 3 regime thresholds + `sfence` verification!).

---

## 3. Custom ARM64 (AArch64 NEON / ASIMD) Backend + Independent Minimal TCB + Architectural Emulator

### 3.1 Independent Minimal ARM64 TCB (`src/jot_arm64_tcb.hpp`)
- Zero dependencies on x86-64 encoder or ARM64 encoder.
- `verify_arm64_machine_code(std::span<const uint8_t> code, const Digest& ir_hash = {}) -> Arm64Certificate`:
  - Must be non-empty and `code.size() % 4 == 0` (fixed 32-bit little-endian instructions).
  - Decodes every 32-bit word into `Arm64DecodedInst { size_t offset; uint32_t word; std::string mnemonic; Arm64Flow flow; int64_t target; }`.
  - **Strict Whitelisted Safe Subset** (everything else hard-rejected):
    - Integer scalar: `movz`/`movn`/`movk`, `add`/`sub`/`adds`/`subs` (imm & shifted-reg), `and`/`orr`/`eor` (imm & reg), `lsl`/`lsr`/`ubfm`, `cmp`, `csel`, `nop`
    - Branches: `b`, `b.cond`, `cbz`, `cbnz`, `ret` (`0xD65F03C0` ONLY)
    - Load/Store (base register ONLY, post-index / unsigned imm offset / reg offset — NO `sp` base, NO PC-relative literal loads): `ldr`/`str` (`q` 128-bit, `s` 32-bit, `w` 32-bit, `x` 64-bit), `prfm`
    - NEON/ASIMD (`4×f32` / `16B`): `dup v.4s, v.s[0]`, `eor v.16b`, `fadd v.4s`, `fsub v.4s`, `fmul v.4s`, `fmla v.4s`, `fminnm v.4s`, `fmaxnm v.4s`, `faddp v.4s`, `faddp s`, `fmov`
    - Scalar FP (`f32`): `fadd s`, `fsub s`, `fmul s`, `fmadd s`, `fminnm s`, `fmaxnm s`, `fmov s, wzr`
  - **Hard Security & ABI Rejections**:
    - `svc`, `hvc`, `smc`, `brk`, `hlt`, `msr`, `mrs`, `sys`, `dc`, `ic` (`hazard.privileged` / `hazard.syscall` / `hazard.rowhammer`)
    - `bl`, `blr`, `br`, `retaa`, `retab` (`hazard.indirect_branch` / `abi.call`)
    - `adr`, `adrp`, `ldr (literal)` (`abi.pc_relative`)
    - Any instruction referencing AAPCS64 callee-saved GPRs `x19..x28`, `x29 (fp)`, `x30 (lr)` (except `ret`), `sp` (reg 31 where SP is encoded), or callee-saved SIMD `v8..v15` (`abi.nonvolatile_reg` / `abi.stack`)
    - Branch target outside `[0, code.size())` or not 4-byte aligned (`cfi.branch_out_of_bounds`)
    - Final instruction not `ret` (`abi.no_ret`)
  - Computes SHA-256 bound `cert_digest` under `"JOT-ARM64-CERT/1"` and provides `arm64_certificate_intact(cert)`.

### 3.2 Deterministic AArch64 NEON Architectural Emulator (`src/jot_arm64_tcb.hpp`)
- `emulate_arm64(code, cert, state, mem_regions, max_steps = 1'000'000)`:
  - Refuses to execute unverified or tampered certificates (`!cert.verified || !arm64_certificate_intact(cert)`).
  - Executes the exact decoded 32-bit AArch64 instruction words with:
    - Bounds-checked & write-permission-checked virtual memory regions (catches ANY 1-byte out-of-bounds read/write!).
    - Pre-populated AAPCS64 callee-saved canaries (`x19..x29`, `sp`, `v8..v15`), verified unchanged on `ret`!
    - Exact IEEE-754 `float` / `std::fma` NEON semantics (`fmla` fused multiply-add, `fminnm`/`fmaxnm` IEEE-754-2008 minNum/maxNum!).

### 3.3 Custom ARM64 NEON Cross-ISA Compiler (`src/jot_arm64_encoder.hpp`)
- Zero external dependencies. Encodes clean 32-bit AArch64 instructions + full Silicon Provenance Map.
- `compile_unit_arm64(const UnitIR& ir) -> std::expected<Arm64CompiledKernel, std::string>`:
  - Consumes the **exact same ISA-independent Layer 0 (`@axiom`) + Layer 1 (`@topology`) + Layer 2 (`@wave`)** of our existing `.jots` units — NO ARM64-specific `.jots` duplication needed!
  - Supports cross-ISA retargeting to target `arm64.neon_neoverse_v2` (`W = 4` `f32` per 128-bit NEON register, `4×` unrolled loops = `16` floats/iter using `v0..v7, v16..v31` volatile registers!) for:
    - `axpy_f32` / `axpy_f32_aot` (`x0=N, x1=X, x2=Y, s0=alpha`) -> `void`
    - `clamp_sum_f32` (`x0=N, x1=A, s0=lo, s1=hi`) -> `s0`
    - `wave_dot_f32` & `dot_f32` (`x0=N, x1=A, x2=B`) -> `s0`
    - `spmv_csr_f32` (`x0=NRows, x1=row_ptr, x2=col_idx, x3=val, x4=X, x5=Y`) -> `void` (exact sealed CSR loop using scalar loads + NEON `fmla` 4-wide accumulation!)
  - All 5 cross-ISA ARM64 units MUST pass `verify_arm64_machine_code()` AND produce verified results on `emulate_arm64()` matching the x86-64 host execution within Higham error bounds across edge sizes `N in {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 33, 65}`!

---

## 4. Human-View Projector (`src/jot_projector.hpp`, CLI `jot view`)

One-way inspection compiler (`*.jots` -> human-readable audit view; never consumed by the build pipeline):
- CLI: `jot.exe view <file.jots> [--arch x86_64|arm64|both] [--format text|md|json]`
- Produces `ProjectionReport` containing:
  1. **Verification & Safety Badge Summary**: unit name, IR Merkle root, `cap.grant`, `fp.mode`, `abi.spill_frame` / leaf status, TCB status, 3-Tier Hybrid status.
  2. **Decompiled C++23 / Mathematical Audit View**: reconstructed from `@axiom` + `@wave` with explicit `__restrict`, alignment assertions, and Higham rounding bound comments.
  3. **Register Live-Range Timeline**: computed directly from TCB decoded instructions (`first_pc .. last_pc` intervals per physical GPR & SIMD register, live-count peak, spill count).
  4. **Execution Port Utilization & Roofline Model**: classifies hot-loop instructions onto Golden Cove ports (`P0/P1` FMA/Vec, `P2/P3/P10` Load, `P4/P7/P8/P9` Store, `P0156` ALU/Branch) or Neoverse V2 pipes (`V0/V1` ASIMD, `L0/L1` Load, `S0/S1` Store, `I0..I3` Int), computes bottleneck port, theoretical II, and DSB fit.
  5. **Bidirectional Silicon Provenance Table**: `PC | Bytes | TCB Disasm | L2 @wave | L0 @axiom`.
  6. **Cross-ISA Diff (`--arch both`)**: side-by-side comparison of `x86_64.avx2_golden_cove` vs `arm64.neon_neoverse_v2` synthesized from the exact same L0/L1/L2 IR (instruction count, code size, register footprint, vector width, emulated parity status).

---

## 5. CLI & Benchmark Telemetry (`src/jot_main.cpp`)
- Add `jot.exe view <file.jots> [--arch x86_64|arm64|both] [--format text|md|json]`
- Extend `jot.exe bench --json` with:
  - `axpy_f32_aot` verified unit (now **11/11 x86-64 units** TCB + 3-Tier Hybrid VERIFIED!).
  - `aot_nt`: `axpy_f32_aot` vs `axpy_f32` vs MSVC across L1 (`4 KiB`), L2 (`256 KiB`), and DRAM (`32 MiB` / `64 MiB` working set where `vmovntps` shines!).
  - `multicore`:
    - `gemm_mt`: `512×512×512` and `1024×1024×1024` across `1, 2, 4, 8` physical P-cores (with $dI/dt$ soft-ramp + `proof.no_race` verified cache-line partition), reporting wall `ms`, aggregate `GFLOP/s`, scaling efficiency, `no_race_verified`, `cache_line_disjoint`, `ramp_span_us`, and max error!
    - `spmv_mt`: large L3 CSR SpMV (`16384 rows`, `~1M nnz`) across `1, 2, 4, 8` physical P-cores vs MSVC!
  - `arm64_cross_isa`: all 5 cross-ISA units (`axpy_f32`, `clamp_sum_f32`, `wave_dot_f32`, `dot_f32`, `spmv_csr_f32`) synthesized to `arm64.neon_neoverse_v2`, TCB-verified by `jot_arm64_tcb.hpp`, and validated on `emulate_arm64()` against x86-64 outputs!

---

## 6. Acceptance Criteria
1. `scripts\build.ps1` compiles with `/W4 /WX`, zero warnings, zero intermediate files in repo.
2. `jot_tests.exe --review` passes all existing 13 suites + new Phase 2 suites (multi-core `proof.no_race` & channel stress, `vmovntps`/`sfence` TCB negative tests, ARM64 TCB negative tests & cross-ISA emulation parity, Human-View Projector determinism) + all Astra Phase 2 cross-review checks (`0 failures`).
3. Multi-core `gemm_f32_mt` (`1024×1024×1024` on 8 physical P-cores) achieves strong multi-core scaling (`>= 4.5×` over 1 P-core, `>= 550 GFLOP/s` on i7-12700K) with zero false-sharing cache lines and Higham-verified accuracy.
4. All 5 ARM64 NEON units pass the independent ARM64 Minimal TCB and execute identically to x86-64 within Higham bounds on the AArch64 emulator.
5. `jot.exe view examples/wave_dot_f32.jots --arch both` renders a complete human-readable audit view with C++ pseudocode, register live ranges, port utilization, provenance map, and x86-64 vs ARM64 cross-ISA diff.
