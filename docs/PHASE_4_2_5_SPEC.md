# jot Phase 4.2.5 Specification — Pre-Multi-Arch Blocker Clearance, ARM64 Standalone AOT/WCET & GPU Register-Tiled Optimization

Before starting Phase 4.3 (RISC-V RV64/RVV + Stage 1 Multi-Arch), Phase 4.2.5 clears every structural blocker and ISA gap identified in our architectural audit, and applies high-impact GPU register-tiling optimizations verified live on NVIDIA Tesla T4 and independent `qemu-aarch64`.

---

## 1. Blocker Clearance — Unblocking Stage 1 (`stage1/jotc`) for Multi-Arch Expansion

1. **Expand Stage 1 VA Arenas (Demand-Paged, Zero RSS Regression)**:
   - Raise `stage1/jotc.jots` (and `layout.jots` / `imports.jots` / `parser.jots` / `codegen_x64.jots` / `runtime_x64.jots` / `emit_exe.jots`) `Src`, `Work`, and `Out` VA reservations from `512 KiB` (`65536` `u64` words) → **`1 MiB` (`131072` `u64` words, `max_bytes = 1048576`)**, raising the single-file source limit and maximum executable/library output size cleanly past 512 KiB!
   - Preserve lazy demand-paging (`wipe` only non-zero slots) so Linux Peak RSS stays **`<= 768 KiB`** for compiling a single kernel and **`<= 1,800 KiB`** for self-compiling `stage1/jotc.jots`!
2. **Coordinate Lifting Obsolete Phase 3.x / S3 Hardcoded Test Pins**:
   - Update Suite 37 (`tests/jot_adversarial_tests.cpp:9636`) and Suite 40 (`tests/jot_adversarial_tests.cpp:11000`) from the obsolete `<= 511` compiler function cap to **`<= 2047`** (matching Phase 4.0's proven capacity!).
   - Update any Phase S3 pin that hardcodes `524288` (`512 KiB`) for `Src`/`Work`/`Out` on `stage1/jotc.jots` to match `1048576` (`1 MiB`), and permit modular additional `@import` files in `stage1/` (while verifying all existing 9 core files remain present and passing 3-stage fixed point `SHA-256(jotc2) == SHA-256(jotc3)` across Windows & Linux!).
   - *(Note: Opus 5.5 may ONLY touch those exact obsolete pin assertions in `tests/jot_adversarial_tests.cpp` — DO NOT touch any other existing tests, and leave Suite 43 completely for GPT-6.3 Astra!)*

---

## 2. Gap Closure — ARM64 Standalone AOT (`elf-so` / `elf-exe`) & ARM64 Static WCET (`JOT-ARM64-CERT/2`)

### 2.1 ARM64 Standalone `elf-so` & `elf-exe` (`src/jot_aot_emit.hpp` + `src/jot_aot_exe_runtime.hpp`)
- Extend `jot::aot` (`jot build <unit.jots> --arch arm64 --format elf-so|elf-exe`) with zero external linker and zero libc:
  1. **ARM64 `elf-so` (`EM_AARCH64`, `ET_DYN`)**:
     - Emits a clean, position-independent AArch64 shared library exporting `jot_<unit>` (AAPCS64 direct entry — no Win64 thunk needed!), `jot_<unit>_cert_digest`, `jot_<unit>_ir_root`, `.dynsym` / `.dynstr` / `.hash` / `.dynamic` / `.note.jot.cert`, strict W^X (`PF_R` + `PF_R|PF_X`, zero relocations!).
     - Loadable via `dlopen` / `dlsym` on Linux AArch64 (and verifiable via `qemu-aarch64`!).
  2. **ARM64 `elf-exe` (`EM_AARCH64`, `ET_EXEC`)**:
     - Emits a static Linux AArch64 executable (`PT_LOAD` W^X, no `PT_INTERP`, zero libc!) with a tiny AArch64 `_start` (and `__jot_cap_dispatch` using Linux AArch64 `svc #0` syscalls: `read=63`, `write=64`, `openat=56`, `close=57`, `exit_group=94`, `mmap=222`, `mprotect=226`, `clock_gettime=113`) invoking the `JOT-ARM64-CERT/2`-verified pure/entry body (whose own code continues to strictly forbid `svc`/`hvc`/`smc` via `hazard.syscall`!).
     - Deterministic byte-for-byte output across Windows and Linux hosts!

### 2.2 ARM64 Static Machine-Code WCET Proof (`src/jot_arm64_tcb.hpp`)
- Extend `verify_arm64_machine_code()` (`JOT-ARM64-CERT/2`) with a conservative, deterministic static WCET analyzer matching x86-64 (`jot_tcb.hpp`) and GPU PTX (`jot_ptx_tcb.hpp`):
  - Computes `wcet_upper_cycles` over verified AArch64 basic blocks, bounded loops (rejecting unbounded loops & irreducible cycles when `max_wcet_cycles > 0`), and acyclic `bl` call graphs.
  - Enforces `req proof.wcet_cycles(N)` and `req proof.zero_alloc()` identically on `--arch arm64` (`wcet.budget_exceeded`, `wcet.unbounded_loop`, `rt.forbidden_cap`), reporting `wcet_upper` in `Arm64Certificate`, `jot verify --arch arm64`, and `jot view --arch arm64`!
  - All 3 Phase 4.1 real-time kernels (`rt_pid_control_f32`, `rt_rigid_step_f32`, `rt_audio_biquad_f32`) MUST pass ARM64 static WCET verification!

---

## 3. GPU Kernel Optimization Pass (`kernels/gpu_*.jots` & `src/jot_ptx_compiler.hpp`)

All optimized GPU kernels MUST continue to pass **`JOT-PTX-CERT/1` (`barrier_uniform=PASS`, `bank_way=1` [or `0`], `zero_alloc`)**, deterministic `emulate_ptx_grid()` bit/ULP parity, live CUDA parity, and cross-OS byte-identical PTX output!

### 3.1 `kernels/gpu_gemm_f32.jots` — `64×64×16` Register-Tiled Shared-Memory SGEMM (`4×4` Outputs/Thread!)
- **Current bottleneck (Tesla T4)**: `555 GF/s` (`3.87 ms` at `1024³`) with basic `16×16` tile (1 output/thread, 2 shared loads per 1 FMA).
- **Optimization**:
  - Keep `gpu.block(16, 16, 1)` (256 threads), expand CTA output tile to **`64 × 64`** (`gpu.grid(ceil_div(N, 64), ceil_div(M, 64), 1)`), with each thread computing a **`4 × 4` register micro-tile (`16` FP32 accumulators in registers!)**!
  - Shared tiles: `TileA` = `64 × 17` (`1088` floats = `4,352 B`) and `TileB` = `16 × 65` (`1040` floats = `4,160 B`), total `8,512 B` shared — **1-way bank-conflict-free**!
  - Each `K`-step of `16`: each of the 256 threads loads `4` elements of `A` and `4` elements of `B` into shared memory (zero-padded on OOB for arbitrary `M, N, K`!), `gpu.barrier()`, then runs `16` inner `k` steps each loading `4` floats from `TileA` + `4` floats from `TileB` → **`16` `fma.rn.f32` instructions** (**4× higher FMA-to-shared ratio!**), `gpu.barrier()`.
  - Keep register count `<= 96` (high occupancy) and strict IEEE FMA accuracy matching CPU reference (`<= 1e-4` rel err).
- **Target**: **`>= 1,600–2,200+ GFLOP/s` on Tesla T4** (`3×–4×` speedup over Phase 4.2, smashing basic `nvcc` 16×16 by `2.5×–3.5×`!) and **`>= 3.5–5.0+ TFLOP/s` on RTX 3070 Ti**!

### 3.2 `kernels/gpu_reduce_sum_f32.jots` — `4×` Coalesced Elements/Thread Reduction
- **Current bottleneck (Tesla T4)**: `431.9 µs` (`156.0 GB/s` for 16M floats) because each thread only loads 1 float (`65,536` blocks launched).
- **Optimization**:
  - Have each of the 256 threads accumulate **`4` coalesced floats** (`i`, `i + 256`, `i + 512`, `i + 768`, i.e., `1024` elements per block, `gpu.grid(ceil_div(N, 1024), 1, 1)`) before the `gpu.warp_reduce_add` + bank-conflict-free `WarpSums[32]` reduction!
  - Cuts block count & BlockOut writes by **4×**, boosting DRAM bandwidth toward **`230–265+ GB/s` on Tesla T4** (`1.5×–1.7×` faster, directly rivaling PyTorch `torch.sum` `255 µs`!) while keeping `JOT-PTX-CERT/1` `bank_way=1`, `barrier_uniform=PASS`, and static GPU WCET proof!

### 3.3 `kernels/gpu_flash_attn_f32.jots` & `src/jot_ptx_compiler.hpp` — Fast Hardware `ex2.approx` under `bounded_reassoc`
- **Current bottleneck (Tesla T4)**: `770.5 µs` (`1024×1024×64`) vs `nvcc` `529.7 µs`, because `jot_ptx_compiler.hpp` emitted the 20-instruction Cody-Waite polynomial for `fexp.fast` even when the unit explicitly opts into `fp.mode(bounded_reassoc)`!
- **Optimization**:
  - In `src/jot_ptx_compiler.hpp`: when `fp.mode(bounded_reassoc)` is declared on a GPU unit, lower `fexp.fast(x)` to NVIDIA's single-cycle SFU **`mul.f32 %t, %x, 1.44269504f; ex2.approx.f32 %r, %t;`** (with clamp to `[-87.33654, 88.72284]` so NaN/Inf/underflow behavior stays safe, and matching `emulate_ptx_grid()` semantics within `1e-5`!). Under `fp.mode(strict_ieee)`, keep exact polynomial lowering!
  - Preserve `gpu_flash_attn_f32`'s `0 B` score matrix, `1-way` bank-conflict-free `Ks`/`Vs` shared tiles, `barrier_uniform=PASS`, and accuracy `<= 1e-5` vs double-precision reference!
- **Target**: **`<= 480 µs` on Tesla T4 (`1024×1024×64`) — beating `nvcc -O3` (`529.7 µs`)!**

---

## 4. Quality, Verification & Cross-Review Gates (Phase 4.2.5)

1. **Zero Regressions**:
   - Windows MSVC (`/W4 /WX`, 0 warnings) & WSL Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings): all **42 existing suites + new Suite 43** PASS with 0 failures!
   - Stage 1 3-stage fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`) PASSES on both Windows and Linux with Peak RSS `<= 768 KiB` (single kernel) / `<= 1,800 KiB` (self-compile)!
2. **Independent QA & Suite 43 (`test_phase_4_2_5_consolidation` + `review_phase_4_2_5`, written by GPT-6.3 Astra)**:
   - Verifies Stage 1 `1 MiB` VA arena expansion + Peak RSS cap + `2,047` function headroom.
   - Verifies ARM64 `elf-so` and `elf-exe` binary ELF64 structure (`EM_AARCH64`, W^X, zero relocations, `.note.jot.cert`, cross-OS byte equality) AND ARM64 static WCET positive & negative rejections (budget exceeded, unbounded loop, irreducible cycle, `zero_alloc` + forbidden cap)!
   - Verifies all 3 optimized GPU kernels (`gpu_gemm_f32` `64×64×16` register-tiled across odd shapes `1×1×1`, `17×19×23`, `64×64×32`, `65×67×33`; `gpu_reduce_sum_f32` `4×` across `0, 1, 255, 1023, 1024, 1025, 4099`; `gpu_flash_attn_f32` accuracy `<= 1e-5` vs fp64 & `ex2.approx` safe clamp) across `JOT-PTX-CERT/1`, `emulate_ptx_grid()`, AND live CUDA!
3. **Google Colab Dual Verification (using `scripts/safe_colab.sh` ONLY!)**:
   - **Colab CPU (`jot-cpu`)**: install `qemu-user-static`, execute our zero-linker **ARM64 `elf-exe` & `elf-so`** natively under independent **`qemu-aarch64-static`** (proving bit-exact parity with x86-64!) AND confirm Stage 1 Peak RSS after 1 MiB VA expansion!
   - **Colab GPU (`jot-gpu`, Tesla T4)**: live before-vs-after GPU showdown proving the `64×64` register-tiled `gpu_gemm_f32` (`555 GF/s → multi-TFLOP/s`), `4×` `gpu_reduce_sum_f32`, and `ex2.approx` `gpu_flash_attn_f32` speedups against `nvcc 13.0 -O3` and PyTorch CUDA!
