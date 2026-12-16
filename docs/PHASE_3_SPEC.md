# jot Phase 3 Specification — Scientific Computing, Tensor Algebra & AI Kernels on Self-Hosted `jotc`

Phase 3 turns `jot`'s verified self-hosted compiler (`stage1/jotc` + `JOT-S1-CERT/1`) into a high-performance **scientific computing, dense/sparse tensor algebra, and AI inference kernel engine** written in **100% pure canonical `.jots`** (zero hardcoded C++ templates, zero LLVM/external linkers, zero `malloc`), verified by both Stage 0 (`JOT-CERT/6` + `JOT-HYBRID/8`) and Stage 1 (`JOT-S1-CERT/1`), and benchmarked head-to-head against GCC 13, Clang 18, Rust 1.75, and OpenBLAS / NumPy / PyTorch CPU.

---

## Phase 3 Slice Overview

| Slice | Focus | New Compiler / TCB Capabilities | Pure `.jots` Certified Kernels (`kernels/`) |
| :--- | :--- | :--- | :--- |
| **3.1** | **Dense Linear Algebra & NT Streaming** | `store.vec_nt<8>` (`vmovntps`) + `fence.store()` (`sfence`) in Stage 0 & Stage 1 + `JOT-S1-CERT/1`; `vbroadcastss/d` memory-operand fusion; 15 allocatable YMMs (`ymm5` freed) for 0-spill `6×16` tiling; `kMaxFunctionSpans = 1024` | `kernels/gemm_f32.jots` (BLIS-packed `6×16` blocked SGEMM), `kernels/gemv_f32.jots` (4-row shared-X AVX2 FMA GEMV), `kernels/triad_nt_f32.jots` (NT-stream STREAM Triad) |
| **3.2** | **Sparse Algebra, FFT & PDE Stencils** | Stage 1 `gather<8>` (`vgatherdps`), vector shuffle/permute (`vperm2f128`/`vshufps`/`vaddsubps`) + TCB support | `kernels/spmv_csr_f32.jots`, `kernels/fft_radix4_f32.jots`, `kernels/stencil_heat2d_f32.jots` |
| **3.3** | **AI Inference & Quantized Kernels** | AVX2 INT8 dot-product (`vpmaddubsw`/`vpmaddwd`), verified minimax `exp` / `rsqrt` refinement | `kernels/q8_gemv_f32.jots`, `kernels/q8_gemm_f32.jots`, `kernels/rmsnorm_f32.jots`, `kernels/softmax_f32.jots`, `kernels/flash_attn_tile_f32.jots` |
| **3.4** | **Colab HPC & AI Showdown** | Multi-compiler & OpenBLAS / PyTorch CPU benchmark harness | Reproducible Colab EPYC / Xeon benchmark report + visual charts |

---

## Slice 3.1 Detailed Specification — Dense Linear Algebra & Non-Temporal Streaming

### 1. Language, Stage 0 & Stage 1 Compiler Extensions

#### 1.1 Generic Non-Temporal Vector Stores & Store Fence (`store.vec_nt<8>`, `fence.store`)
Add two first-class canonical `@wave` statements to **Stage 0** (`src/jot_wave_compiler.hpp`, `src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_arm64_wave_compiler.hpp`, `src/jot_projector.hpp`) AND **Stage 1** (`stage1/`):
- **Syntax**:
  - `store.vec_nt<8>(R, idx, val)` — stores `val: v<8,f32>` to mutable `region_mut<f32, ...>` `R` at element index `idx: u64` using `vmovntps ymmword ptr [R + idx*4], val` (`VEX.256.0F.WIG 2B /r`).
  - `fence.store()` — emits canonical `sfence` (`0F AE F8`).
- **Static Safety Rules**:
  - `store.vec_nt<8>(R, ...)` **MUST** require `req proof.align(R, 32)` (or larger power of two) on entry parameter `R` (compile-time rejection otherwise; refused inside `@fn` without alignment proof, matching `align=32` rules in `stage1/README.md`).
  - On x86-64: if a function emits any `store.vec_nt<8>`, the compiler emits `sfence` before returning (either via explicit `fence.store()` immediately preceding `wave.return_void` or validated directly against `fence.store()` placement so `sfence` lands immediately before the epilogue head / `vzeroupper; ret` with zero branches jumping past it).
  - On ARM64 (`src/jot_arm64_wave_compiler.hpp`): `store.vec_nt<8>` lowers cleanly to standard 2×128-bit NEON stores (`st1`/`stnp`) and `fence.store()` lowers to `dmb ishst` (or canonical barrier verified by `jot_arm64_tcb.hpp`), preserving 100% cross-ISA equivalence!
- **Stage 1 Independent Minimal TCB (`JOT-S1-CERT/1` in `stage1/emit_exe.jots`)**:
  - Whitelist `vmovntps m256, ymm` (`VEX.256.0F.WIG 2B /r`, memory operand ONLY, `L=1`, `W=0`) and canonical `sfence` (`0F AE F8`) in `X64_FACTS`.
  - Track `nt_stores_used` per function during raw machine-code decoding (`cert_body`).
  - If `nt_stores_used != 0`: **independently prove** that `sfence` (`0F AE F8`) immediately precedes the epilogue head (`sfence; [epilogue]; [vzeroupper;] ret`), and that **NO** intra-function branch targets any instruction at or after that `sfence` (other than the `sfence` itself). Violation → `ERROR 8` and zero bytes written!

#### 1.2 Broadcast-from-Memory Fusion (`vbroadcastss` / `vbroadcastsd`)
- In both Stage 0 (`src/jot_wave_compiler.hpp`) and Stage 1 (`stage1/codegen_x64.jots`, `stage1/runtime_x64.jots`):
  - When `splat<8,f32>(%x)` consumes a single-use `load.scalar<f32>(R, idx)` with no intervening memory write/call/branch, fuse them into a single **`vbroadcastss ymm, dword ptr [mem]`** (`VEX.256.66.0F38.W0 18 /r`).
  - Similarly, fuse single-use `splat<4,f64>(load.scalar<f64>(R, idx))` into **`vbroadcastsd ymm, qword ptr [mem]`** (`VEX.256.66.0F38.W0 19 /r`).
  - Whitelist memory-operand `vbroadcastss` and `vbroadcastsd` in `JOT-S1-CERT/1` (`X64_FACTS`), enforcing memory operand size (4 B / 8 B) and `L=1, W=0`.

#### 1.3 Zero-Spill `6×16` Register-Tiled YMM Allocation in Stage 1 (`stage1/runtime_x64.jots`)
- Currently `stage1` reserves both `xmm4` and `xmm5` as parallel-copy scratch registers, leaving 14 allocatable YMM registers (`ymm0..3, ymm6..15`).
- Upgrade `stage1/runtime_x64.jots` so **`ymm5` is allocatable** whenever the parallel-move resolver does not need a second scratch register (or break pure YMM cycles via a single 32B frame scratch slot when all 15 allocatable YMMs are live, keeping `ymm4` as the fast scratch register), giving **15 allocatable YMM registers (`ymm0..3, ymm5..15`)**!
- Result: a **`6×16` SGEMM micro-kernel** (`12` YMM accumulators `c00..c51` + `2` B vector loads `b0, b1` + `1` broadcast A `a` = **15 YMM registers**) compiles with **ZERO YMM spills** in the K-loop on **both** Stage 0 and Stage 1!
- Also ensure pointer-cursor optimization (`cursor_loop`) supports the `6×16` K-loop (`A_pack` advancing by `6 * 4 = 24 B` per k-step and `B_pack` advancing by `16 * 4 = 64 B` per k-step, with `unroll(2)` or `unroll(4)` -> `+48 B` / `+128 B` per unrolled step, using `[rA + disp8]` and `[rB + disp8]` addressing with zero `imul` inside the K-loop!).

#### 1.4 Function-Span Headroom & `@fn` Parameter Count
- Raise Stage 0 `kMaxFunctionSpans` in `src/jot_tcb.hpp` from `512` to `1024` (keeping `kCallGraphMaxDepth = 16` and `kCallGraphMaxStack = 4096` unchanged).
- Keep `stage1/jotc` comfortably within its self-hosted limits (`fn_count <= 511`, `max_depth <= 16`, `max_stack_bytes <= 4096`) and preserve 100% compatibility with all existing 36 test suites and 699 review checks!
- If `@fn` needs up to **6 parameters** (currently Stage 1 limits `@fn` to 4 parameters in `rcx, rdx, r8, r9`, while Stage 0 supports up to 4 GPR + 4 FP or more — wait: check `src/jot_wave_compiler.hpp` first; if Stage 0 `@fn` uses 4 GPR regs `rcx, rdx, r8, r9`, we can keep `@fn` at `<= 4` GPR params + scalar params OR pack tile dimensions cleanly so Stage 0 and Stage 1 stay 100% compatible without ABI divergence!).
  - **Clean Design Choice**: Keep `@fn` at `<= 4` GPR params (identical across Stage 0 and Stage 1!) by either:
    - Keeping the hot `6×16` K-loop directly inside `@wave` (zero call overhead!) OR passing packed `(rows_cols_packed: u64)` to small packing helpers `pack_a` / `pack_b`. Even better: keeping `pack_a`, `pack_b`, and the `6×16` micro-kernel as clean modular `@fn`s (with `<= 4` GPR args, e.g. `pack_a_panel(A, Pack, packed_dims, base_off)` or inlined inside `@wave`) guarantees zero call ABI changes and maximum speed!

---

### 2. Pure `.jots` Certified HPC Kernels (`kernels/`)

All three kernels MUST be **100% pure canonical `.jots`** (`@cap.grant(none)`), pass **Stage 0 `jot verify --no-cache`** (`JOT-CERT/6` + `JOT-HYBRID/8`), pass **Stage 1 `jotc <file> --verify`** (`JOT-S1-CERT/1`), emit **cross-OS bit-identical `dll` and `elf-so`** via `jotc2`/`jotc3`, AND match exact FP reference oracles on edge cases (`0`, `1`, odd/prime sizes, non-multiples of 6/8/16, large matrices up to `512×512+`)!

#### 2.1 `kernels/gemm_f32.jots` — BLIS-Style Blocked, Packed `6×16` AVX2 FMA SGEMM
- **Unit & Signature**:
  ```
  @unit gemm_f32
  @cap.grant(none)
  @axiom spec(M:u64, N:u64, K:u64, A:region<f32, M*K>, B:region<f32, K*N>, C:region_mut<f32, M*N>, Pack:region_mut<f32, 83968>) -> void
  ```
  - `fp.mode(bounded_reassoc, ftz_daz=off)`
  - `req region.disjoint` for all pairs among `A, B, C, Pack`
  - `req proof.align(Pack, 32)` (notice `A`, `B`, `C` do NOT require 32B alignment — works on arbitrary row-major matrices with any `M, N, K`!)
  - Computes `C[i*N + j] = sum_{k=0..K-1} A[i*K + k] * B[k*N + j]` (row-major `M×K` × `K×N` → `M×N`).
- **Cache-Blocking & Packing Architecture (BLIS 5-loop)**:
  - `MC = 72` (`12 × MR`, `MR = 6`), `KC = 256`, `NC = 256` (`16 × NR`, `NR = 16`).
  - `Pack[0 .. 18431]` (`72 * 256 = 18,432` floats = 72 KiB): packed `A` micro-panels of layout `panel_p[k * 6 + r]` (6 contiguous floats per `k`, zero-padded for partial tail rows `r >= mr`).
  - `Pack[18432 .. 83967]` (`256 * 256 = 65,536` floats = 256 KiB): packed `B` micro-panels of layout `panel_q[k * 16 + c]` (16 contiguous floats per `k`, 32B-aligned, zero-padded for partial tail cols `c >= nr`).
  - **Hot `6×16` Micro-Kernel** (for every `6×16` tile):
    - 12 `v<8,f32>` accumulators (`%c00, %c01, ..., %c50, %c51`) initialized to `0.0` (on `k0 == 0`) or loaded from `C` (on `k0 > 0`, for accumulation across `KC` blocks!).
    - Inner `wave.for %k = 0 to %kc step 1 unroll(2)`:
      - Loads `%b0 = load.vec<8>(Pack, b_off, align=32)` and `%b1 = load.vec<8>(Pack, b_off + 8, align=32)`.
      - For `r = 0..5`: broadcasts `Pack[a_off + r]` via fused `vbroadcastss` and performs `ffma(%ar, %b0, %c_r0)` and `ffma(%ar, %b1, %c_r1)`.
    - Zero YMM spills in the K-loop on both Stage 0 and Stage 1!
    - Clean store-back: fast full `6×16` vector `store.vec<8>` when `mr == 6 && nr == 16`, and exact bounds-safe masked/scalar store when `mr < 6 || nr < 16`.
  - **Correctness Contract**:
    - Works for ANY `M >= 0, N >= 0, K >= 0` (including `0`, `1×1×1`, `5×13×7`, `6×16×32`, `73×257×259`, `256×256×256`, `512×512×512`).
    - Max relative error vs double-precision reference `<= 1e-5` (Higham `gamma_f32(K)` bound).

#### 2.2 `kernels/gemv_f32.jots` — 4-Row Shared-X AVX2 FMA Matrix-Vector Multiply
- **Unit & Signature**:
  ```
  @unit gemv_f32
  @cap.grant(none)
  @axiom spec(M:u64, N:u64, A:region<f32, M*N>, X:region<f32, N>, Y:region_mut<f32, M>) -> void
  ```
  - `fp.mode(bounded_reassoc, ftz_daz=off)`
  - Computes `Y[r] = sum_{k=0..N-1} A[r*N + k] * X[k]` for `r in 0..M`.
- **Optimization Architecture**:
  - Outer loop processes **4 rows at a time** (`%r = 0 to align_down(M, 4) step 4`):
    - Inner vector loop (`step 8 unroll(2)`) loads `X[k..k+7]` ONCE and multiplies against 4 rows `A[(r+0)*N + k]`, `A[(r+1)*N + k]`, `A[(r+2)*N + k]`, `A[(r+3)*N + k]` into 4 (or 8 unrolled) `v<8,f32>` accumulators!
    - Masked tail for `N % 8 != 0`, horizontal `reduce.add` into `Y[r..r+3]`.
  - Clean 1-row cleanup loop for `M % 4 != 0`.

#### 2.3 `kernels/triad_nt_f32.jots` — Verified Non-Temporal STREAM Triad
- **Unit & Signature**:
  ```
  @unit triad_nt_f32
  @cap.grant(none)
  @axiom spec(N:u64, A:region_mut<f32, N>, B:region<f32, N>, C:region<f32, N>, scalar:f32) -> void
  ```
  - `fp.mode(strict_ieee, ftz_daz=off)`
  - `req region.disjoint` for all pairs among `A, B, C`
  - `req proof.align(A, 32)`, `req proof.align(B, 32)`, `req proof.align(C, 32)`
  - `ensures fenced(writes(A)) before return`
- **Optimization Architecture**:
  - Main vector loop (`step 8 unroll(4)`): `load.vec<8>(B, align=32)`, `load.vec<8>(C, align=32)`, `ffma(splat(scalar), c, b)`, **`store.vec_nt<8>(A, idx, res)`** (`vmovntps`!).
  - Cleanup loop (`step 8`) with `store.vec_nt<8>` + masked tail (`store.masked<8>` for `N % 8 != 0`).
  - Trailing **`fence.store()`** (`sfence`) immediately before `wave.return_void` — independently verified by BOTH Stage 0 `JOT-CERT/6` AND Stage 1 `JOT-S1-CERT/1`!

---

### 3. Quality, Verification & Cross-Review Gates (Slice 3.1)

1. **Zero Regressions**:
   - All existing **36/36 test suites** and **699/699 review checks** PASS on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings).
   - Stage 1 3-stage fixed-point bootstrap (`scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh`) PASSES with `SHA-256(jotc2) == SHA-256(jotc3)` and cross-OS byte equality!
   - `jot verify --no-cache stage1/jotc.jots` → `VERIFIED` AND `jotc2 stage1/jotc.jots --verify` → `VERIFIED` (cross-OS identical `cert=` and `ir_root=`).
2. **New Phase 3.1 Verification & Tests (Suite 37 + `review_phase_3_1`, written independently by GPT-6.3 Astra)**:
   - Stage 0 `jot verify --no-cache` PASSES on all 3 kernels (`kernels/gemm_f32.jots`, `kernels/gemv_f32.jots`, `kernels/triad_nt_f32.jots`).
   - Stage 1 `jotc2 <kernel> --verify` PASSES on all 3 kernels with cross-OS identical `cert=` and `ir_root=`.
   - Stage 1 `jotc2` builds `dll` + `elf-so` for all 3 kernels; dynamic loading (`LoadLibrary` / `dlopen`) executes and matches double-precision reference oracles across edge sizes (`0`, `1`, prime/odd dimensions, multi-block `M, N, K > MC/NC/KC`) AND matches Stage 0 outputs!
   - Machine-code inspection confirms:
     - `triad_nt_f32` actually emits `vmovntps` (`0F 2B`) and `sfence` (`0F AE F8`) before epilogue/ret, AND negative TCB tests verify `JOT-S1-CERT/1` rejects: (a) `store.vec_nt<8>` without `proof.align(R, 32)`, (b) tampered/missing `sfence` when `vmovntps` is present, (c) branch bypassing `sfence`!
     - `gemm_f32` actually emits `vbroadcastss ymm, [mem]` (`0F38 18` memory form) and has **zero YMM stack spills** inside the `6×16` inner K-loop!
   - `scripts/bootstrap_stage1.ps1` and `scripts/bootstrap_stage1.sh` extended (or clean verification step) to also certify & cross-check the 3 `kernels/*.jots` libraries!

---

## Slice 3.2 Detailed Specification — Sparse Linear Algebra (`vgatherdps`), Radix-4 FFT & 2D PDE Stencil

### 1. Stage 0 & Stage 1 Compiler / TCB Extensions

#### 1.1 Stage 1 `gather<8>` (`vgatherdps`) + Sealed CSR Region Syntax + `JOT-S1-CERT/1` VSIB Verification
Bring `jot`'s verified zero-bounds-check `vgatherdps` SpMV path natively into self-hosted **Stage 1 `jotc`** (`stage1/`):
- **Parser (`stage1/parser.jots`)**:
  - Accept `region<csr_ptr<...>, ...>` and `region<index<...>, ...>` in `@axiom` parameter lists (lowering element type to `u32`, matching Stage 0's `src/jot_wave_compiler.hpp`).
  - Parse `%v:v<8,f32> = gather<8>(R, %idx, %mask)` where `R` is `region<f32, ...>` (or `region_mut<f32, ...>`), `%idx` is `v<8,u32>`, and `%mask` is `mask<8>`.
- **Codegen & Register Allocation (`stage1/codegen_x64.jots`, `stage1/runtime_x64.jots`)**:
  - Lower `gather<8>(R, %idx, %mask)` to:
    1. Zero `dst` (`vxorps ymm_dst, ymm_dst, ymm_dst`) so inactive lanes deterministically evaluate to `+0.0`.
    2. Materialize a private scratch mask register (all-ones via `vpcmpeqd ymm_msk, ymm_msk, ymm_msk` when `%mask` is `mask.all_true<8>()`, or `vmovdqa ymm_msk, ymm_mask` otherwise, since `vgatherdps` clears the mask register as lanes complete).
    3. Emit **`vgatherdps ymm_dst, dword ptr [rBase + ymm_idx*4], ymm_msk`** (`VEX.256.66.0F38.W0 92 /r` with VSIB byte `scale=2 (4B), index=ymm_idx, base=rBase`).
  - **Strict Hardware `#UD` Prevention**: enforce pairwise-distinct YMM coloring `(dst != idx && dst != msk && idx != msk)` in interference/coloring (if `rBase` is `rbp`/`r13`, encode `mod=01 disp8=0` so VSIB never uses `mod=00, base=101b`).
- **Stage 1 Independent Minimal TCB (`JOT-S1-CERT/1` in `stage1/emit_exe.jots`)**:
  - Decode `vgatherdps` (`map=2 [0F38], pp=1 [66], opc=0x92, W=0, L=1`) with dedicated VSIB validation matching Stage 0 (`src/jot_tcb.hpp`):
    - Reject non-memory ModRM (`mod == 3`), missing SIB (`rm != 4`), baseless `mod == 0 && base == 5` (no absolute disp32 gather), or `W == 1`.
    - Reject hardware `#UD` aliasing: `reg == vvvv || reg == vsib_index || vvvv == vsib_index` -> `ERROR 8`!
    - Track both `reg` (`dst`) and `vvvv` (`mask`) as written by `vgatherdps` for Win64 non-volatile `xmm6..15` preservation checks!
- **Stage 1 Compatibility Check**:
  - Both the existing **`examples/spmv_csr_f32.jots`** AND the new **`kernels/spmv_csr_f32.jots`** MUST compile and pass `jotc2 <file> --verify` (`JOT-S1-CERT/1`) and produce `dll` + `elf-so` matching Stage 0 bit-for-bit!

#### 1.2 Software Prefetch Hint (`hint.prefetch_t0`) in Stage 0, Stage 1 & `JOT-S1-CERT/1`
Add a clean, non-faulting software prefetch statement to **Stage 0** (`src/jot_wave_compiler.hpp`, `src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_arm64_wave_compiler.hpp`, `src/jot_projector.hpp`) AND **Stage 1** (`stage1/`):
- **Syntax**: `hint.prefetch_t0(R, idx)` — prefetches `&R[idx]` into L1/L2 cache using `prefetcht0 byte ptr [R + idx*elem_bytes]` (`0F 18 /1`).
- **Safety**: `prefetcht0` is architecturally non-faulting on x86-64 (never raises `#PF`/`#GP` even past region end, never writes memory, never changes observable state).
- **Stage 0 & Stage 1 TCB**: whitelist `0F 18 /1` (`prefetcht0`, memory operand only, never RIP-relative in Stage 1) in `JOT-S1-CERT/1` (`X64_FACTS`), and confirm `src/jot_tcb.hpp` / `src/jot_hybrid_verify.hpp` accept and emulate `prefetcht0` as a side-effect-free no-op! On ARM64 (`src/jot_arm64_wave_compiler.hpp`), lower cleanly as a side-effect-free no-op (or `prfm` if whitelisted in `jot_arm64_tcb.hpp`).

---

### 2. Pure `.jots` Certified Phase 3.2 Kernels (`kernels/`)

All three kernels MUST be **100% pure canonical `.jots`** (`@cap.grant(none)`), pass **Stage 0 `jot verify --no-cache`** (`JOT-CERT/6` + `JOT-HYBRID/8`), pass **Stage 1 `jotc <file> --verify`** (`JOT-S1-CERT/1`), emit **cross-OS bit-identical `dll` and `elf-so`**, AND pass ARM64 compilation + ARM64 TCB + ARM64 emulator parity (where supported by Stage 0 ARM64)!

#### 2.1 `kernels/spmv_csr_f32.jots` — High-Throughput Sealed-CSR `vgatherdps` SpMV
- **Unit & Signature**:
  ```
  @unit spmv_csr_f32
  @cap.grant(none)
  @axiom spec(NRows:u64, row_ptr:region<csr_ptr<NNZ>, NRows+1>, col_idx:region<index<X>, NNZ>, val:region<f32, NNZ>, X:region<f32, NCols>, Y:region_mut<f32, NRows>) -> void
  ```
  - `fp.mode(bounded_reassoc, ftz_daz=off)`, sealed `row_ptr` / `col_idx` / `val`, `req region.disjoint` for all pairs.
- **Optimization Architecture**:
  - 2× unrolled `vgatherdps` + `ffma` inner vector loop (`step 8 unroll(2)`) with `hint.prefetch_t0(col_idx, %k + 32)` and `hint.prefetch_t0(val, %k + 32)` for long rows, plus clean masked tail (`load.masked<8>` + `gather<8>` + `ffma` + `reduce.add`) for `row_len % 8 != 0`.
  - Handles empty rows (`row_len == 0` -> `Y[r] = 0.0`), short rows (`1..7`), long rows (`> 1000`), and `NRows == 0`.

#### 2.2 `kernels/fft_radix4_f32.jots` — Split-Complex AVX2 Radix-4 / Radix-2 1D FFT
- **Unit & Signature**:
  ```
  @unit fft_radix4_f32
  @cap.grant(none)
  @axiom spec(N:u64, Re:region_mut<f32, N>, Im:region_mut<f32, N>, TwRe:region<f32, N>, TwIm:region<f32, N>) -> void
  ```
  - `fp.mode(bounded_reassoc, ftz_daz=off)`, `req proof.pow2(N)`, `req proof.align(Re, 32)`, `req proof.align(Im, 32)`, `req proof.align(TwRe, 32)`, `req proof.align(TwIm, 32)`, `req region.disjoint(...)`, `req proof.size(N <= 1048576)`.
  - **Twiddle Table Contract (standard packed power-of-two table, `N` floats each)**:
    - For every butterfly half-size `h = 1, 2, 4, ..., N/2` and `j in 0..h`:
      `TwRe[h + j] = cos(-2*pi*j / (2*h))`, `TwIm[h + j] = sin(-2*pi*j / (2*h))` (`TwRe[0] = 1, TwIm[0] = 0`).
    - Notice for every `h >= 8`, `TwRe[h .. h + h)` is **contiguous and 32-byte aligned**!
- **Algorithm & Optimization Architecture**:
  - Computes in-place forward DFT: `X[k] = sum_{n=0..N-1} x[n] * exp(-2*pi*i * k * n / N)` for any power-of-two `N >= 1` (`N = 1, 2, 4, 8, 16, 32, ..., 65536+`).
  - Step 1: In-place bit-reversal permutation (`N >= 2`).
  - Step 2: Small stages (`h = 1, 2, 4`, scalar/fused in-cache passes).
  - Step 3: Large stages (`h >= 8`):
    - **AVX2 Radix-4 stages** (`q = h`, span `4*q` whenever `4*q <= N`): processes 8 butterflies in parallel using contiguous 32B-aligned `load.vec<8>` for `(a0, a1, a2, a3)` and loads ONLY `W1 = (TwRe[2*q + j], TwIm[2*q + j])`, deriving `W2 = W1*W1` and `W3 = W1*W2` in YMM registers (or reading `TwRe[q + j]` / `TwRe[2*q + j]`) — **2× less memory traffic than Radix-2**, zero YMM spills inside Stage 1's 15 YMMs!
    - Final **AVX2 Radix-2 stage** when remaining `2*h == N` (odd `log2(N)`).
  - Verified against double-precision O(N²) DFT oracle (`max_rel_err <= 1e-4` across `N = 1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096`, plus Parseval energy preservation!).

#### 2.3 `kernels/stencil_heat2d_f32.jots` — Cache-Blocked 2D 5-Point Heat / Poisson PDE Stencil
- **Unit & Signature**:
  ```
  @unit stencil_heat2d_f32
  @cap.grant(none)
  @axiom spec(H:u64, W:u64, U_in:region<f32, H*W>, U_out:region_mut<f32, H*W>, c_center:f32, c_orth:f32) -> void
  ```
  - `fp.mode(bounded_reassoc, ftz_daz=off)`, `req region.disjoint(U_in, U_out)`, `req proof.align(U_in, 4)`, `req proof.align(U_out, 4)`.
- **Contract & Optimization Architecture**:
  - Boundary cells (`r == 0 || r == H-1 || c == 0 || c == W-1`): copied unchanged `U_out[r*W + c] = U_in[r*W + c]`.
  - Interior cells (`1 <= r < H-1`, `1 <= c < W-1`):
    `U_out[r*W + c] = c_center * U_in[r*W + c] + c_orth * (U_in[(r-1)*W + c] + U_in[(r+1)*W + c] + U_in[r*W + c - 1] + U_in[r*W + c + 1])`.
  - **Horizontal Strip Cache Blocking (`BW = 256`) + AVX2 FMA**:
    - Sweeps interior column strips of width `BW = 256` vertically over `r = 1 .. H - 2` so rows `r-1`, `r`, `r+1` remain L1d-resident!
    - Vector inner loop (`step 8 unroll(2)`) with `load.vec<8>(U_in, ..., align=4)` + `hint.prefetch_t0(U_in, (r + 2)*W + c)` + `ffma` + `store.vec<8>(U_out, ..., align=4)` + masked tail for `(c_end - c) % 8 != 0`.
  - Handles degenerate shapes cleanly: `H = 0`, `W = 0`, `1×1`, `2×2`, `3×3`, `3×17`, `19×33`, `128×128`, `512×512`.

---

### 3. Quality, Verification & Cross-Review Gates (Slice 3.2)

1. **Zero Regressions**:
   - All existing **37/37 suites** and **767/767 review checks** PASS on Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings).
   - Stage 1 3-stage fixed-point bootstrap (`scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh`) PASSES with `SHA-256(jotc2) == SHA-256(jotc3)`, cross-OS byte equality, and `stage1/jotc` staying well within limits (`fn_count <= 511`, `depth <= 16`, `stack <= 4096 B`).
2. **New Phase 3.2 Verification & Tests (Suite 38 + `review_phase_3_2`, written independently by GPT-6.3 Astra)**:
   - Stage 0 `jot verify --no-cache` AND Stage 1 `jotc2 <kernel> --verify` PASS on all 3 new `kernels/*.jots` AND `examples/spmv_csr_f32.jots`, with cross-OS identical `cert=` / `ir_root=` and `.dll` / `.so`!
   - Machine-code & TCB checks:
     - `spmv_csr_f32` emits `vgatherdps` (`0F38 92`) with pairwise-distinct `(dst, index, mask)` AND `prefetcht0` (`0F 18 /1`).
     - `JOT-S1-CERT/1` rejects tampered/invalid VSIB encodings (`dst == mask`, `dst == index`, `index == mask`, `W == 1`, baseless `mod=0, base=5`) with `ERROR 8`!
     - `fft_radix4_f32` matches double-precision O(N²) DFT oracle across `N = 1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096` (including odd and even `log2(N)`!), preserves Parseval's identity, and leaves canaries untouched.
     - `stencil_heat2d_f32` matches exact 5-point PDE reference across degenerate (`0×0`, `1×5`, `2×2`, `3×3`), prime (`19×37`), and large (`256×256`, `512×512`) grids, preserving boundary cells and canaries.
   - ARM64 parity verified for all Phase 3.2 kernels supported by Stage 0 ARM64 compiler!
