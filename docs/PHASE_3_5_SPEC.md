# jot Phase 3.5 Specification — Extreme Speed & Ultra-Low-Memory Optimization Pass (x86-64 Perfection)

Before expanding Stage 1 `jotc` to multiple architectures (Phase 4), Phase 3.5 polishes our x86-64 implementation — both **pure `.jots` kernels** and **self-hosted `stage1/jotc` code generation & memory footprint** — targeting **#1 execution speed** and **ultra-low memory consumption** across every workload measured in Phase S5 and Phase 3.1–3.4.

---

## 1. Six Targeted Kernel & Stdlib Optimizations (Zero `malloc`, Zero YMM Spills)

Every optimized kernel MUST preserve its exact `@axiom` signature and contract, pass **Stage 0 `jot verify --no-cache` (`JOT-CERT/6` + `JOT-HYBRID/8`)**, pass **Stage 1 `jotc2 <file> --verify` (`JOT-S1-CERT/1`)**, emit **cross-OS bit-identical `.dll` / `.so`**, pass **ARM64 cross-ISA parity**, AND keep **all 39 existing test suites (926 review checks)** passing without modifying `tests/jot_adversarial_tests.cpp`!
*(Important: inspect existing mutation-based test helpers in `tests/jot_adversarial_tests.cpp` for each touched `.jots` file so preserved identifier/statement patterns continue to match cleanly!)*

### 1.1 `kernels/flash_attn_tile_f32.jots` — True FlashAttention-2 Block Tiling (`BR=4 × BC=4` / `BR=4 × BC=8`, `0 B` Heap!)
- **Current bottleneck (EPYC 7B12)**: `432.8 µs` vs PyTorch SDPA `134.1 µs` (`3.23×` gap), because the current kernel streams `1 query × 1 KV row` at a time (rescaling `O` every single KV row and re-reading `K`/`V` per query).
- **Optimization**:
  - Process **4 query rows (`i..i+3`) × 4 (or 8) KV rows (`j..j+3/7`)** per outer tile (with clean `1`-row query tail for `Nq % 4 != 0` and `1`-key tail for `Nkv % BC != 0`)!
  - **Score Tile (`4 × BC`)**: inner `d` loop loads `K[j+c, d..d+7]` ONCE and reuses it across all 4 queries (`Q[i+0..3]`) — **4× less `K` bandwidth**!
  - **Online Softmax per Block**: computes block max `m_new[0..3]`, `alpha[0..3] = fexp.fast(m_old - m_new)`, and `p[r][c] = fexp.fast(s[r][c] - m_new)` — **0 bytes extra heap / 0 `Nq × Nkv` score matrix** (pure registers / tiny stack)!
  - **Fused Output Update (`O = alpha * O + P * V`)**: rescales `O[i+0..3, d..d+7]` **ONCE per `BC`-key block** (`4×`–`8×` fewer `O` load/store passes!) and reuses each loaded `V[j+c, d..d+7]` vector across all 4 query outputs (**4× less `V` bandwidth**!).
  - **Zero YMM spills** in hot loops on both Stage 0 and Stage 1!
- **Target**: **3×–4× speedup** (`432.8 µs → <= 140 µs` on EPYC 7B12, competing directly with or beating PyTorch BLAS SDPA `134.1 µs` while using **0 B extra heap**!).

### 1.2 `kernels/gemm_f32.jots` — OpenBLAS-Beating `unroll(4)` K-Loop + Prefetch + Fast Packing
- **Current bottleneck (EPYC 7B12)**: `74.1 / 81.7 GF/s` at `512³ / 1024³` vs OpenBLAS `83.9 / 89.4 GF/s` (`8–11%` gap); `Pack` = 336 KiB.
- **Optimization**:
  - Upgrade the `6×16` micro-kernel K-loop from `unroll(2)` → **`unroll(4)`** (still **0 YMM spills**, 0 `imul`, pointer cursors advancing `96 B` & `256 B` per unrolled round, 48 FMAs + 24 `vbroadcastss [mem]` per branch!).
  - Interleave **`hint.prefetch_t0`** on upcoming `Pack` (`A_pack` / `B_pack`) cache lines inside the K-loop AND prefetch the 6 destination `C` rows before the micro-kernel store-back!
  - Accelerate `pack_b` (full `16`-float vector copy via `2 × load.vec<8>` + `2 × store.vec<8>` on interior columns, falling back to masked tail only on the last partial column panel!) and unroll `pack_a` (`4×` K unroll for interior `mr == 6` panels!).
  - Keep exact signature (`Pack: region_mut<f32, 83968>` = 336 KiB, zero `malloc`) and preserve Suite 37's `store.vec<8>(C, %w0, %t00, align=4)` and `ffma(%a5, %b1, %c51)` forms!
- **Target**: Close & surpass OpenBLAS on EPYC (`512³ / 1024³` → **85–92+ GF/s**) AND push local Core i7-12700K 8 P-core past **850–900+ GFLOP/s**!

### 1.3 `kernels/stencil_heat2d_f32.jots` — Adaptive L1/L3 Direct Sweep + Large-Grid Strip Blocking
- **Current bottleneck (EPYC 7B12)**: `75.4 / 343.9 µs` (`512²` / `1024²`) vs Clang `52.9 / 209.5 µs` (`1.4–1.6×` gap) caused by `BW=256` strip overhead when 3 rows (`3 * W * 4 B <= 12 KiB`) already fit comfortably inside L1d!
- **Optimization**:
  - Add a clean fast path when `W <= 1024` (3 active rows `<= 12 KiB`, 100% L1d-resident): **direct `unroll(4)` AVX2 FMA row sweep** (zero strip-loop overhead, zero unnecessary `prefetcht0`, pointer-cursor strength reduction!).
  - For `W > 1024`: horizontal strip blocking with **`BW = 1024`** (`unroll(4)` + `hint.prefetch_t0` for `r + 2`), preserving L1d residency on huge grids (`2048²+`)!
  - Preserve Suite 38's mutation patterns and boundary-copy guarantees!
- **Target**: **`512² <= 50 µs` and `1024² <= 200 µs` on EPYC — #1 OVERALL, beating Clang, GCC, and Rust!**

### 1.4 `kernels/q8_gemv_f32.jots` — Faster 4-Row Q8_0 Decode (`2×` Block Unroll + Prefetch + Lean Reduction)
- **Current bottleneck (EPYC 7B12)**: `296.2 µs` vs Clang `247.0 µs` (`1.20×` gap).
- **Optimization**:
  - Unroll the inner `NB` block loop **`2×`** (handling 64 INT8 elements per iteration with `hint.prefetch_t0` ahead on the 4 weight rows and hoisted `X_q`/`X_s` loads), minimizing GPR address recomputation and keeping **0 YMM spills**!
  - Eliminate redundant `imul` / index calculations via stride accumulation (`base += 64` per 2-block step).
- **Target**: **`<= 230 µs` on EPYC — #1 OVERALL, beating Clang (`247 µs`), Rust (`278 µs`), and GCC (`674 µs`)!**

### 1.5 `kernels/fft_radix4_f32.jots` — Fused 8-Point Base Pass (`h=1, 2, 4` in One Pass!)
- **Current bottleneck (EPYC 7B12)**: `11.6 µs` (`N=4096`) and `441.8 µs` (`N=65536`) — already `2.6×` faster than PyTorch and `2.1×` faster than Clang/GCC, with 3 separate memory passes spent on small stages `h=1, 2, 4`.
- **Optimization**:
  - For `N >= 8`, fuse stages **`h=1`, `h=2`, and `h=4`** into a **single in-register 8-point Radix-2/4 pass** (loading each 8-element chunk `Re[k..k+7], Im[k..k+7]` ONCE, executing all 3 butterfly levels in registers using `c45 = 0.70710678f`, and storing ONCE — eliminating 2 full memory passes!).
  - Keep Radix-4 stages (`q >= 8`) zero-spill with pointer cursors and add `hint.prefetch_t0` for large strides (`N >= 16384`).
- **Target**: **`N=4096 <= 8.0 µs` and `N=65536 <= 330 µs` on EPYC** (`~3.8×` faster than PyTorch / `~3.1×` faster than Clang & GCC!).

### 1.6 `stdlib/str_utf8_search.jots` — Compact 364-Byte `@const bytes` UTF-8 DFA
- **Current bottleneck (EPYC 7B12)**: `str_utf8_mixed_64k` = `55.1 µs` vs Clang `29.1 µs` (`1.90×` gap — the ONLY remaining Phase S5 stdlib gap!).
- **Optimization**:
  - Keep the existing **32-byte AVX2 `byte.ascii_mask32` + `byte.eq_mask32` fast paths** intact (preserving 3.64 µs ASCII speed and Suite 35's `masks >= 3 && broadcast && equal` check!).
  - Replace the branch-heavy multi-byte UTF-8 validator with Bjoern Hoehrmann's **table-driven UTF-8 DFA** stored in a tiny **`@const bytes` table (256B byte-class + 108B transition = 364 B total in `.rodata`!)** — 2 table lookups per non-ASCII byte, **zero unpredictable multi-byte range branches**!
  - Verify compatibility with `JotStr` (`src/jot_stdlib.hpp`), Stage 0 `JOT-HYBRID/8`, Stage 1 `JOT-S1-CERT/1`, ARM64, and Suites 24/25/35/36!
- **Target**: **`str_utf8_mixed_64k <= 28 µs` on EPYC — #1 OVERALL on BOTH ASCII AND mixed UTF-8!**

---

## 2. Stage 1 Codegen & Low-Memory Optimization (`stage1/` & `src/`)

### 2.1 Eliminate the 1 GPR Stack Reload in `q8_gemm_f32`'s K-Loop (Zero Stack Accesses in Hot Loops!)
- In Phase 3.3, `q8_gemm_f32`'s inner K-loop had 0 YMM spills, 0 FP ops, and **1 GPR stack reload per iteration**.
- Tighten `stage1/runtime_x64.jots` register allocation / loop-carried GPR coalescing (and/or `kernels/q8_gemm_f32.jots` K-loop pointer structure) so `q8_gemm_f32`'s inner K-loop executes with **ZERO GPR stack reloads AND ZERO YMM spills**!

### 2.2 Low-Memory Footprint & Peak RSS Tightening (`stage1/jotc.jots` & Kernel Stack Frames)
- **Compiler Working-Set & Peak RSS**:
  - `stage1/jotc.jots` currently reserves `Src=512 KiB`, `Work=512 KiB`, `Out=512 KiB` (1.5 MiB VA total, zero `malloc`).
  - Audit and verify actual touched resident pages & peak RSS when compiling single kernels (`<= 1.5 MiB` RSS) and self-compiling `stage1/jotc.jots` (`<= 2.5 MiB` RSS — **50×–200× lower RAM than GCC / Clang / Rustc**!).
  - Minimize unnecessary sparse page touches in `stage1/layout.jots` / `codegen_x64.jots` / `runtime_x64.jots` (e.g., avoid touching high `Out` scratch pages when small kernels don't need them) without sacrificing determinism or compilation speed!
- **Kernel Stack & Binary Footprint**:
  - Keep every kernel's verified stack frame minimal (`<= 640 B`, zero unused scratch slots) and every shared library ultra-compact (`<= 16 KiB` `.so`, `<= 8 KiB` `.dll`, zero external dependencies, zero `malloc`!).
- **Stage 1 Budget**: keep `stage1/jotc` strictly within `fn_count <= 511`, `max_depth <= 16`, `max_stack_bytes <= 4096`.

---

## 3. Quality, Verification & Cross-Review Gates (Phase 3.5)

1. **Zero Regressions**:
   - All **39/39 existing test suites** and **926/926 review checks** PASS on Windows MSVC (`/W4 /WX`, 0 warnings) and WSL Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings).
   - Stage 1 3-stage fixed-point bootstrap (`scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh`) PASSES with `SHA-256(jotc2) == SHA-256(jotc3)` and cross-OS byte equality across all 13 stdlib/benchmark units, 4 CLI examples, and all 11 HPC/AI kernels!
2. **Independent QA & Suite 40 (`test_phase_3_5_perf_and_low_memory` + `review_phase_3_5`, written by GPT-6.3 Astra)**:
   - Verifies exact numerical / UTF-8 correctness on all 6 optimized units across edge cases (`flash_attn` `Nq=0..67`, `Nkv=0..131`, `D=1..128`, large logits; `gemm` `unroll(4)` & `prefetcht0` & vectorized packing across odd/large shapes; `stencil` both `W <= 1024` direct path and `W > 1024` strip path; `q8_gemv` odd/even `NB` & `-128` extremes; `fft` fused 8-point base pass across all powers of two `1..4096`; `str_utf8_search` exhaustive invalid/valid UTF-8 boundaries, overlongs, surrogates, 4-byte planes, embedded NUL, and 364B `@const` DFA!).
   - Machine-code inspection confirms:
     - `gemm_f32` K-loop has **`unroll(4)` (48 FMAs, 24 `vbroadcastss [mem]`), `prefetcht0`, 0 YMM spills, 0 `imul`**!
     - `q8_gemm_f32` K-loop has **0 YMM spills AND 0 GPR stack accesses**!
     - `flash_attn_tile_f32` has **0 YMM spills** and **`4`-query tiled reuse**!
     - All 11 kernels + `str_utf8_search` pass **ARM64 cross-ISA parity**!
   - Memory footprint gate: verifies `stage1/jotc` compiles a kernel with **`< 4 MiB` peak RSS** (and self-compiles with `< 6 MiB` peak RSS), and all 11 kernels have verified stack frames `<= 640 B` and zero dynamic heap allocation!
3. **Final Before/After Speed & Peak RSS Showdown**:
   - Run Google Colab AMD EPYC 7B12 (comparing Speed AND Peak RSS vs OpenBLAS / FFTW3 / PyTorch / GCC 13 / Clang 18 / Rust 1.75) + Local Core i7-12700K (1 P-core & 8 P-core), update `docs/SELF_HOSTING_BENCHMARK_REPORT.md` with before/after charts, and push to `origin/main`!
