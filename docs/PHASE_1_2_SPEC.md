# jot Phase 1.2 Specification — Verified `abi.spill_frame`, `6×16` Register-Tiled GEMM, Silicon Auto-Prober, and Port-Scheduled Superoptimizer

Phase 1.2 deepens single-core numerical throughput and hardware-grounded compilation while preserving the zero-dependency C++23 Stage-0 build, zero intermediate repository artifacts, and 100% Minimal TCB verification.

---

## 1. Verified Structured Stack Frame (`abi.spill_frame`)

### 1.1 Motivation
Win64 leaf kernels are restricted to volatile registers (`6` YMM: `ymm0..ymm5`, `7` GPR). Dense 2D register-tiled matrix multiplication (`MR=6 × NR=16` `f32`) requires `12` accumulator YMM registers plus `3–4` operand registers (`15–16` YMM total) to saturate Golden Cove's dual 256-bit FMA pipelines (`2 × 4-cycle latency = 8+` independent chains).

Rather than allowing arbitrary stack manipulation, the Minimal TCB introduces an opt-in **canonical structured frame grammar** (`abi.spill_frame`) that preserves Win64 ABI compliance, stack-overflow immunity, and strict CFI.

### 1.2 Canonical `.jots` Syntax (`@silicon`)
Inside `@silicon[x86_64.avx2_golden_cove]`:
```text
abi.spill_frame(save_gpr=[rbx, rsi, rdi], save_xmm=[xmm6..xmm15], scratch=0)
```
Rules enforced by `verify_ir()`:
- `save_gpr`: bracketed list (possibly `[]`) of distinct Win64 callee-saved GPRs in strictly ascending register-index order from `{rbx(3), rbp(5), rsi(6), rdi(7), r12(12), r13(13), r14(14), r15(15)}`. `rsp` is never allowed.
- `save_xmm`: bracketed list or `xmmA..xmmB` range (possibly `[]`) of distinct Win64 callee-saved XMM registers (`xmm6..xmm15`) in strictly ascending order.
- `scratch`: non-negative integer, multiple of `16`, `<= 1024`.
- Let `P = popcount(save_gpr)` and `X = popcount(save_xmm)`.
- Expected `frame_bytes`:
  - If `X == 0 && scratch == 0`: `frame_bytes = 0`.
  - Otherwise: `raw = 16 * X + scratch`; `frame_bytes = raw + ((P % 2 == 0) ? 8 : 0)`.
  - Invariant: `frame_bytes <= 4096` (strictly below one 4 KiB Windows guard page, guaranteeing `__chkstk` is never required) and `(8 + 8 * P + frame_bytes) % 16 == 0` (exact Win64 16-byte stack alignment for `vmovaps [rsp + off], xmmK`).
- `abi.reg_graph` may reference a Win64 non-volatile GPR iff it appears in `save_gpr`, and `xmm6..15`/`ymm6..15` iff it appears in `save_xmm`. `rsp` is never permitted in `abi.reg_graph`.
- Units **without** `abi.spill_frame` remain under the existing strict zero-stack, volatile-only leaf policy with zero behavioral change.

### 1.3 Minimal TCB Machine-Code Frame Verifier (`src/jot_tcb.hpp`)
`verify_machine_code(code, ir_hash, bool allow_spill_frame = false)` verifies:
1. **Canonical Prologue (starting at instruction index `0`)**:
   - `P >= 0` instructions `push r64` (`0x50..0x57` or `0x41 0x50..0x57`) of distinct Win64 callee-saved GPRs in strictly ascending GPR index order.
   - If `frame_bytes > 0`: one `sub rsp, imm8/imm32` (`48 83 EC imm8` or `48 81 EC imm32`) with `0 < frame_bytes <= 4096` and `(8 + 8*P + frame_bytes) % 16 == 0`.
   - `X >= 0` instructions `vmovaps [rsp + off], xmmK` (`VEX.128.0F 29`, `L=0`, base=`rsp`, no index) saving distinct `xmm6..xmm15` in strictly ascending XMM index order at exact offsets `off = 16 * slot_idx` (`slot_idx = 0..X-1`), with `16 * X <= frame_bytes`.
   - **Prologue CFI**: No branch target may point to instruction `0` or any instruction inside `[0, prologue_end)`.
2. **Body (`[prologue_end, epilogue_start)`)**:
   - No `push`, `pop`, `call`, `enter`, `leave`, `pushf`, `popf`, or any write to `rsp`.
   - Any memory operand with `base == rsp` must have `index == -1`, `disp >= 16 * X`, and `disp + access_bytes <= frame_bytes` (strictly within the declared scratch area; never overlaps saved XMM slots or caller stack). `rsp` is forbidden as a non-memory operand.
   - Every non-volatile GPR referenced in the body must be in `saved_gprs`; every `xmm6..15`/`ymm6..15` referenced must be in `saved_xmms`.
   - `writes_memory` tracks **body memory writes** (excluding prologue XMM saves to `[rsp + off]`), so read-only spill-frame units (such as the 10-chain FMA throughput micro-probe) do not trigger false `abi.write_to_readonly` diagnostics.
3. **Canonical Epilogue (immediately preceding EVERY `ret`)**:
   - Exact sequence:
     1. If any `VEX.L=1` instruction exists in the unit: `vzeroupper` (`C5 F8 77`)
     2. `X` instructions `vmovaps xmmK, [rsp + 16*slot_idx]` (`VEX.128.0F 28`) restoring the exact `saved_xmms` in strictly ascending order from their exact prologue offsets
     3. If `frame_bytes > 0`: `add rsp, frame_bytes` (`48 83 C4 imm8` or `48 81 C4 imm32`) matching prologue `frame_bytes`
     4. `P` instructions `pop r64` (`0x58..0x5F` or `0x41 0x58..0x5F`) restoring `saved_gprs` in strictly reverse order
     5. `ret` (`0xC3`)
   - **Epilogue CFI**: `epilogue_start >= prologue_end`. Branches may target `epilogue_start` (the first instruction of the epilogue), but NEVER any subsequent instruction inside the epilogue or `ret` itself.
4. **Certificate & Loader Binding**:
   - `VerificationCertificate` adds `bool uses_spill_frame`, `uint16_t saved_gprs`, `uint16_t saved_xmms`, `uint32_t frame_bytes`, all hashed into `cert_digest`.
   - `certify_unit()` checks exact equality between the IR `abi.spill_frame` contract and the decoded certificate frame metadata.
   - `ExecutableUnit::load()` re-verifies with `verify_machine_code(code, cert.sha256_ir, cert.uses_spill_frame)` and confirms `again.cert_digest == cert.cert_digest`.

---

## 2. Shared ABI Vocabulary (`src/jot_ir.hpp`)

Two POD types added to `namespace jot::abi`:

```cpp
struct alignas(64) GemmMicroCtx {
    const float* A_panel;   // offset 0:  packed MR=6 x K (stride 6 floats / k, 32B-aligned)
    const float* B_panel;   // offset 8:  packed K x NR=16 (stride 16 floats / k, 32B-aligned)
    float* C_tile;          // offset 16: C output tile (row-major, ldc_bytes row stride)
    uint64_t K;             // offset 24: inner dimension (>= 1)
    uint64_t ldc_bytes;     // offset 32: row stride of C in bytes (= ldc * 4)
    float alpha;            // offset 40: scalar multiplier
    float beta;             // offset 44: C accumulation weight
    uint64_t flags;         // offset 48: bit 0 = beta_is_zero (do not read C_tile)
    uint64_t reserved;      // offset 56: must be 0
};
static_assert(sizeof(GemmMicroCtx) == 64);

struct GemmSchedule {
    uint8_t k_unroll = 4;             // 1, 2, or 4
    uint8_t a_bcast_regs = 2;         // 1 (ymm2) or 2 (ping-pong ymm2/ymm3)
    uint8_t issue_order = 0;          // 0 = row-major (r0..5 x b0,b1), 1 = col-split (all b0 then all b1), 2 = paired-2row
    uint16_t prefetch_a_bytes = 0;    // 0, 192, or 384 (prefetcht0 on A_panel)
    uint16_t prefetch_b_bytes = 256;  // 0, 256, or 512 (prefetcht0 on B_panel)
    bool hoist_b_loads = true;        // load B0/B1 before first A broadcast
    double predicted_cyc_per_k = 0.0;
    double predicted_flop_per_cyc = 0.0;
};
```

And `KernelAbi` adds:
- `GemmMicro6x16F32 = 8` — `gemm_micro_6x16_f32_raw(rcx=&GemmMicroCtx) -> void`
- `ProbeFmaLatency = 9` — `probe_fma_latency(rcx=iters) -> xmm0`
- `ProbeFmaThroughput = 10` — `probe_fma_throughput(rcx=iters) -> xmm0`
- `ProbeLoadBw = 11` — `probe_load_bw(rcx=buf, rdx=bytes, r8=reps) -> xmm0`

---

## 3. Register-Tiled `gemm_f32` (`6×16` AVX2 Micro-Kernel + L1/L2 Blocking)

### 3.1 Micro-Kernel (`examples/gemm_micro_6x16_f32.jots` + `src/jot_x64_encoder.hpp`)
- Template name: `uop.template(gemm_micro_6x16_f32.avx2_fma)`.
- Accepts an optional `abi::GemmSchedule` parameter in `emit_gemm_micro_6x16_f32(const abi::GemmSchedule& sched = {})` so the superoptimizer can synthesize and benchmark exact scheduled variants through the same Minimal TCB!
- Frame: `abi.spill_frame(save_gpr=[rbx, rsi, rdi], save_xmm=[xmm6..xmm15], scratch=0)` (`P=3`, `X=10`, `frame_bytes=160`).
- Register allocation:
  - `ymm4..ymm15`: 12 accumulators (`6 rows × 2 × 8 f32`), zeroed on entry via `vxorps`.
  - `ymm0, ymm1`: `B_panel[k, 0..7]` and `B_panel[k, 8..15]` (`vmovaps` aligned).
  - `ymm2, ymm3`: `vbroadcastss` of `A_panel[k*6 + r]`.
  - `rcx`: `&GemmMicroCtx` (preserved or saved); `rdx`: `A_panel` cursor; `r8`: `B_panel` cursor; `r9`: `K` counter; `r10`: `C_tile`; `r11`: `ldc_bytes`; `rbx, rsi, rdi`: precomputed row pointers (`C+ldc`, `C+2*ldc`, `C+3*ldc` or `C_row` helpers) so the epilogue writes all 6 rows cleanly without `imul` in the hot path!
- Unrolled main loop (`k_unroll ∈ {1, 2, 4}`) + 1× cleanup loop for arbitrary `K >= 1`.
- Store epilogue:
  - Scales all 12 accumulators by `alpha` (`vbroadcastss ymm2, [rcx+40]`; skip if `alpha == 1.0` or always multiply cleanly — multiplying `alpha` once at tile end is `12` instructions amortized over `K` steps, zero precision surprise!).
  - Checks `flags & 1` (`beta_is_zero`):
    - If `beta_is_zero`: `vmovups [C_row + 0/32], ymmAcc` (never reads `C_tile`, safe for uninitialized/NaN `C`!).
    - Else: `vbroadcastss ymm3, [rcx+44]`, `vfmadd231ps ymmAcc, ymm3, [C_row + 0/32]` (or `vmulps` + `vaddps`), `vmovups [C_row + 0/32], ymmAcc`.
  - Note: `C_tile` uses `vmovups` because arbitrary row stride `ldc` need not be a multiple of 8 floats!

### 3.2 Packed L1/L2 Blocked Driver (`ffi_call_gemm_f32` in `src/jot_runtime_win64.hpp`)
- FFI gate checks:
  - `unit.loaded() && unit.abi() == KernelAbi::GemmMicro6x16F32`
  - `M == 0 || N == 0` → safe no-op return (`K == 0` → scales `C` by `beta` or zeroes `C` if `beta == 0`)
  - Non-NULL `A, B, C`, `lda >= K`, `ldb >= N`, `ldc >= N`, overflow checks, `C` disjoint from `A` and `B` (`A == B` is allowed for $A \cdot A$!).
  - `lfence` speculation barrier before dispatch.
- Blocking parameters `(MC, KC, NC)` default to `SiliconPhysicsProfile::derived` (e.g., Golden Cove: `MC=72, KC=256, NC=192`).
- Packing:
  - `pack_a_panel`: packs `[mc × kc]` into `MR=6` micro-panels (32-byte aligned, zero-padded for `m_rem < 6`).
  - `pack_b_panel`: packs `[kc × nc]` into `NR=16` micro-panels (32-byte aligned, zero-padded for `n_rem < 16`).
- Edge-tile safety:
  - Interior full `6×16` tiles call `gemm_micro_6x16_f32` directly on `C_tile`.
  - Partial edge tiles (`m_rem < 6 || n_rem < 16`) use a 32-byte aligned stack `float edge_c[6 * 16]` (preloaded from valid `C` entries only when `beta != 0`, zero-filled otherwise) and write back strictly `[0..m_rem) × [0..n_rem)` — zero out-of-bounds reads/writes even against `PAGE_NOACCESS` guard pages.

### 3.3 3-Tier Hybrid Verification (`src/jot_hybrid_verify.hpp`)
- Tier 1: Recognizes `gemm_micro_6x16_f32` Higham error obligation $\gamma_{K+2}$ (with `bounded_reassoc` vs `strict_ieee` awareness) and `abi.spill_frame` contract.
- Tier 2: Validates `GemmMicroCtx` pointer dereferences, `A_panel`/`B_panel` affine offsets (`6*4*u` and `16*4*u`), and `vmovaps`/`vmovups` alignment invariants.
- Tier 3: Inductive `K`-loop termination (`dec/sub` + `jnz/ja`) and concrete golden-oracle check across `K ∈ {1, 2, 3, 4, 5, 7, 8, 16, 33}` (both `beta == 0` and `beta != 0`).

---

## 4. Live Silicon Physics Auto-Prober (`src/jot_silicon_probe.hpp`)

100% unprivileged Ring-3 prober using `CPUID` + TCB-verified `ExecutableUnit` micro-kernels:
1. **Topology & Cache Hierarchy**:
   - CPU vendor & brand string (`__cpuid`).
   - Hybrid P-core / E-core logical & physical counts (`GetLogicalProcessorInformationEx`).
   - Deterministic cache parameters (`__cpuidex(regs, 4, subleaf)`): exact `l1d_bytes`, `l2_bytes`, `l3_bytes`, `cache_line_bytes`.
   - ISA support: `avx2`, `fma3`, `bmi1`, `bmi2`, `avx512f_hw`, `avx512_os_enabled` (`XCR0`).
2. **Verified Micro-Benchmark Physics**:
   - `probe_fma_latency`: 256-bit `vfmadd231ps ymm0, ymm1, ymm0` dependent chain (`8×` unrolled inside loop) + `probe_add_chain` reference → measured `fma_latency_cyc` (Golden Cove ≈ `4.0 cyc`).
   - `probe_fma_throughput`: 10-way independent `vfmadd231ps` chains (`ymm0..ymm9`, `ymm10=0.0`, using `abi.spill_frame(save_xmm=[xmm6..xmm10])`) → measured `peak_fma_flop_per_cyc` (Golden Cove ≈ `31–32 FLOP/cyc` → `inferred_fma_ports = 2`).
   - `probe_load_bw`: 4× unrolled `vmovaps` read sweep over `{16 KiB, 32 KiB, 64 KiB, 256 KiB, 1 MiB, 2 MiB, 8 MiB, 32 MiB}` → `l1d_bw_b_per_cyc`, `l2_bw_b_per_cyc`, `l3_bw_b_per_cyc`, `dram_bw_gb_s`, plus full sweep points for dashboard plotting.
3. **Derived Blocking Profile**:
   - Computes `(gemm_mc, gemm_kc, gemm_nc)` directly from probed `(l1d_bytes, l2_bytes, l3_bytes)` and `(MR=6, NR=16)`.

---

## 5. Port-Scheduled Micro-Kernel Superoptimizer (`src/jot_superopt.hpp`)

Zero-dependency Golden Cove port-model branch-and-bound scheduler + empirical validator:
- **Search Space**:
  - `k_unroll ∈ {1, 2, 4}`
  - `a_bcast_regs ∈ {1, 2}`
  - `issue_order ∈ {0 (row-major), 1 (col-split), 2 (paired-2row)}`
  - `hoist_b_loads ∈ {false, true}`
  - `prefetch_b_bytes ∈ {0, 256, 512}`
  - `prefetch_a_bytes ∈ {0, 192}`
- **Static Silicon Physics Evaluator (Branch-and-Bound)**:
  - Simulates steady-state `k`-loop execution across two iterations on `(fma_ports, load_ports=3, uop_issue_width=5, fma_latency_cyc, load_to_use_cyc=5)` with exact dependency graph and YMM register liveness (`<= 16`).
  - Lower bound pruning: prunes candidates whose resource/critical-path lower bound exceeds the best known schedule by `> 12%` (still retaining top-K diverse schedules for live validation).
- **Live Silicon Validation**:
  - Emits top-`K` (default `K = 4`) candidates via `emit_gemm_micro_6x16_f32(sched)`, certifies EVERY candidate through `verify_machine_code(..., allow_spill_frame=true)` + `ExecutableUnit::load()`, runs interleaved `CycleTimer` micro-benchmarks on a packed `(6×256) × (256×16)` tile, verifies exact numerical output against reference, and selects the empirical winner!

---

## 6. CLI & Telemetry (`src/jot_main.cpp`)
- New subcommand: `jot.exe probe [--json]` — prints probed Silicon Physics Profile and derived GEMM blocking.
- `jot.exe bench [--json]` extended with:
  - `silicon_probe`: full probed hardware profile & bandwidth sweep
  - `superopt`: search space stats, evaluated/pruned counts, top candidates (predicted vs measured FLOP/cyc), winning `GemmSchedule`
  - `gemm`: `gemm_f32` benchmark across L1 (`48×48×48`), L2 (`192×192×192`, `256×256×256`), and L3/large (`512×512×512`) square + non-multiple edge (`127×131×113`) matrices vs MSVC `/O2 /arch:AVX2 /fp:precise` and `/fp:fast` (both naive and cache-blocked C++ baselines!), with Higham max relative error & peak FLOP/core cycle!
  - `gemm_micro_6x16_f32` included in verified units list (10/10 units verified!).

---

## 7. Acceptance Criteria
1. `scripts\build.ps1` compiles cleanly with `/W4 /WX`, zero warnings, zero intermediate files in repo.
2. `jot_tests.exe --review` passes all existing 11 suites + new Phase 1.2 suites (including Astra's independent `--review-p12` soundness tests on `abi.spill_frame`, `gemm_f32`, `probe`, `superopt`).
3. `gemm_f32` beats MSVC `/O2 /arch:AVX2 /fp:fast` decisively across all benchmark sizes and reaches **>= 20 FLOPs / core cycle** (`>60%` of Golden Cove theoretical FMA peak) on `256×256×256` / `512×512×512`.
4. Live `jot probe` accurately reports Golden Cove `L1D=48 KiB`, `L2=1.25 MiB`, `L3=25 MiB`, `FMA latency ≈ 4.0 cyc`, `FMA peak ≈ 28–32 FLOP/cyc`.
