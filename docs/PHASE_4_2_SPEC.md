# jot Phase 4.2 Specification — Direct GPU PTX Backend, Independent GPU Minimal TCB (`JOT-PTX-CERT/1`) & CPU/GPU Real-Time Bridge

Phase 4.2 extends `jot`'s zero-dependency, zero-LLVM, Zero-Trust Minimal TCB architecture to **NVIDIA GPUs (PTX 7.0+ / `sm_75`–`sm_89`)** — compiling canonical `.jots` `@wave` IR directly to verified PTX, proving **barrier uniformity, shared-memory bounds, bank-conflict freedom, and register occupancy** in an independent GPU Minimal TCB (`JOT-PTX-CERT/1`), emulating full CTA/warp execution deterministically on CPU, and launching verified kernels directly on real NVIDIA hardware via dynamic `libcuda.so.1` / `nvcuda.dll` Driver API loading (**zero CUDA SDK / zero `nvcc` build dependency**).

---

## 1. GPU-Native Canonical `.jots` Primitives & `.jotb` Bijection (`src/jot_ir.hpp`)

All new syntax MUST round-trip bit-for-bit through `.jots` ↔ `.jotb` binary bijection and `jot fmt`, while preserving 100% compatibility with all 41 existing suites (1,034 review checks).

### 1.1 `@axiom` Real-Time & GPU Proof Clauses
- `req proof.barrier_uniform()` — requires static proof that every `gpu.barrier()` (`bar.sync 0`) executes under thread-uniform control flow (never inside a `tid`- or non-uniform-data-dependent branch).
- `req proof.bank_conflict_free()` — requires static proof that strided `shared.load` / `shared.store` accesses across 32-thread warps are 1-way bank-conflict-free (e.g., padded `16 × 17` tiles or contiguous lane-indexed access).
- Compatible with existing `req proof.zero_alloc()` and `req proof.wcet_cycles(N)` from Phase 4.1!

### 1.2 `@topology` GPU Spatial Declarations
- `gpu.block(bx, by, bz)` — static CTA threadblock dimensions (`bx >= 1, by >= 1, bz >= 1`, `bx * by * bz <= 1024`, multiple of 32 for warp-aligned kernels).
- `gpu.shared(Name, T, Count)` — statically sized CTA shared-memory tile (`T` in `{f32, f64, i32, u32}`, `Count * sizeof(T) <= 49152` bytes total across all tiles in the unit).
- `tier.residency(R, gpu_global)` / `tier.residency(Tile, gpu_shared)` — explicit GPU memory tier residency.

### 1.3 `@wave` GPU Thread, Shared-Memory & Warp Intrinsics
- Thread / Block coordinates (all return `u64` zero-extended from `u32` PTX special regs):
  - `gpu.tid_x()`, `gpu.tid_y()`, `gpu.tid_z()`
  - `gpu.bid_x()`, `gpu.bid_y()`, `gpu.bid_z()`
  - `gpu.bdim_x()`, `gpu.bdim_y()`, `gpu.bdim_z()`
  - `gpu.gdim_x()`, `gpu.gdim_y()`
- Shared-memory access (statically bounds-checked against `gpu.shared(Name, T, Count)`):
  - `shared.load<T>(Name, idx)` → `T`
  - `shared.store<T>(Name, idx, val)` → `void`
- CTA Barrier & Warp-Level Collectives:
  - `gpu.barrier()` → emits `bar.sync 0;`
  - `gpu.warp_reduce_add(x:f32)` → emits 5-stage `shfl.sync.bfly.b32` (`offset = 16, 8, 4, 2, 1`, full mask `0xffffffff`) butterfly sum across the 32-lane warp!
  - `gpu.warp_reduce_max(x:f32)` → emits 5-stage `shfl.sync.bfly.b32` + `max.f32` butterfly maximum across the 32-lane warp!
- `@silicon[nvidia.ptx_sm75]` (or `nvidia.ptx_sm80`, `nvidia.ptx_sm86`) optional GPU silicon block (with `gpu.max_regs(N)` and `proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)`).

---

## 2. Independent GPU Minimal TCB & Deterministic Warp Emulator (`src/jot_ptx_tcb.hpp`)

Following `jot`'s **Untrusted Generator × Trusted Verifier** separation (identical to `jot_tcb.hpp` and `jot_arm64_tcb.hpp`): **`src/jot_ptx_tcb.hpp` MUST NOT include or call `src/jot_ptx_compiler.hpp`!** It depends ONLY on `jot_ir.hpp` and `jot_tcb.hpp`.

### 2.1 `verify_ptx_kernel()` — Schema `JOT-PTX-CERT/1`
Parses and independently verifies raw PTX text produced by the untrusted compiler (or any external source!):
1. **Header & Entry Validation**:
   - Deterministic `.version 7.0` (or `7.x` / `8.x`), `.target sm_75` (or `sm_80`/`sm_86`/`sm_89`), `.address_size 64`.
   - Exactly one `.visible .entry jot_<unit>(...)` with typed `.param` declarations matching the unit's `@axiom` signature (global pointers `.u64`, scalars `.u64`/`.u32`/`.f32`/`.f64`).
   - `.maxntid bx, by, bz` present and `1 <= bx*by*bz <= 1024`.
2. **Strict Instruction Whitelist & Hazard Filter**:
   - **Permitted**: `mov`, `ld.param`, `ld.global`, `st.global`, `ld.shared`, `st.shared`, `add`, `sub`, `mul`, `mad`, `fma`, `div`, `sqrt`, `ex2.approx`, `min`, `max`, `neg`, `abs`, `and`, `or`, `xor`, `not`, `shl`, `shr`, `setp`, `selp`, `cvt`, `bra`, `@%p bra`, `@!%p bra`, `bar.sync`, `shfl.sync.bfly`, `shfl.sync.down`, `membar.cta`, `ret`.
   - **Hard Rejections** (must return explicit diagnostic codes):
     - `gpu.hazard_trap`: `trap`, `brkpt`, `exit` (unstructured early exit that can deadlock `bar.sync`)
     - `gpu.hazard_syscall`: `vprintf`, `malloc`, `free`, `call` (external/indirect calls), inline asm
     - `gpu.hazard_indirect_branch`: `brx.idx`, indirect targets, branch to undefined label
     - `gpu.hazard_shared_limit`: total `.shared` bytes `> policy.max_shared_bytes` (default `49152` B) or malformed `.shared` array declaration
     - `gpu.hazard_reg_limit`: declared virtual registers exceeding `policy.max_regs` (default `128`)
     - `gpu.hazard_barrier_divergence`: **Static Uniformity Dataflow Analysis** over the PTX CFG!
       - Tracks `uniform` vs `thread_varying` taint for every virtual register and predicate:
         - `.param`, `ctaid.*`, `ntid.*`, `nctaid.*`, constants → **uniform**.
         - `tid.*`, `laneid`, any instruction reading a `thread_varying` register or `ld.global`/`ld.shared` from a varying address → **thread_varying**.
       - Computes post-dominators (or structured control-dependence regions) of every conditional branch `@%p bra L`.
       - If **any `bar.sync` lies inside the control-dependent region of a `thread_varying` branch** → **HARD REJECT `gpu.hazard_barrier_divergence`!**
     - `gpu.hazard_bank_conflict`: **Static 32-Bank Conflict Checker** (enforced when `policy.require_bank_conflict_free` / `req proof.bank_conflict_free()` is set):
       - Inspects affine shared-memory addresses `base + stride * tid.x + ...` for 4-byte (`f32`/`u32`) elements: checks `gcd(stride_words, 32) == 1` (or uniform broadcast `stride_words == 0`) so all 32 warp lanes hit distinct banks (or broadcast)!
       - Records `worst_bank_conflict_way` in `PtxCertificate` and **HARD REJECTS `gpu.hazard_bank_conflict`** when `worst_bank_conflict_way > 1` and `require_bank_conflict_free` is set!
     - `gpu.hazard_wcet`: when `policy.max_wcet_cycles > 0`, computes a conservative static cycle bound over the PTX CFG and rejects with `gpu.hazard_wcet_exceeded` if exceeded or if a loop is unbounded!
3. **SHA-256 Bound `PtxCertificate`**:
   - Schema `"JOT-PTX-CERT/1"`, `unit`, `target_sm`, `block_dim[3]`, `shared_bytes`, `inst_count`, `reg_count`, `barrier_count`, `barrier_uniform`, `worst_bank_conflict_way`, `wcet_upper_cycles`, `ir_root`, `sha256_ptx`, `cert_digest`.

### 2.2 `emulate_ptx_grid()` — Deterministic Architectural Warp/CTA Emulator
- Executes ANY `JOT-PTX-CERT/1`-verified PTX kernel on CPU across `grid_dim = (gx, gy, 1)` × `block_dim = (bx, by, bz)`:
  - Enforces **strict bounds & read-only protection** on every global region (`ld.global` / `st.global` OOB or write to read-only region immediately fails with diagnostic!).
  - Enforces **strict shared-memory bounds** on every `ld.shared` / `st.shared`!
  - Implements **true lockstep CTA execution with `bar.sync 0`** (advances all threads in a CTA up to `bar.sync 0`, verifies ALL `bx*by*bz` threads arrive at the exact same barrier PC before releasing — immediately trapping divergence if any thread reaches `ret` while siblings wait at `bar.sync`!).
  - Implements exact `shfl.sync.bfly.b32` / `shfl.sync.down.b32` across 32-lane warps and IEEE-754 `f32`/`f64` FMA semantics!
  - Enforces a step-count watchdog (`max_steps_per_thread`) so infinite loops never hang tests!

---

## 3. Direct `@wave` → PTX Compiler (`src/jot_ptx_compiler.hpp`)

Zero-LLVM, deterministic direct emitter from canonical `jot` IR (`ir::Unit`) to PTX 7.0+ (`sm_75` default, selectable `sm_75` / `sm_80` / `sm_86` / `sm_89`):
1. **GPU-Native Path** (units with `gpu.block(...)` in `@topology`):
   - Lowers `@wave` SSA directly to typed PTX virtual registers (`%r*`, `%rd*`, `%f*`, `%fd*`, `%p*`), `.shared` arrays, `gpu.tid_*` / `gpu.bid_*` special registers (`%tid.x`, `%ctaid.x`, etc.), `shared.load`/`shared.store`, `gpu.barrier()` (`bar.sync 0`), `gpu.warp_reduce_add/max` (`shfl.sync.bfly.b32`), `ffma` (`fma.rn.f32`), `fexp.fast` (same exact Cody-Waite polynomial as CPU OR `ex2.approx` when `bounded_reassoc`), and structured control flow (`wave.for`, `wave.if/else`, `wave.while`).
2. **Automatic Cross-ISA Lowering of Existing Pure 1D CPU `.jots` Units (`--arch ptx`)**:
   - Compiles existing pure 1D-parallel CPU kernels (at minimum: `examples/axpy_f32.jots`, `kernels/rt_pid_control_f32.jots`, `kernels/rt_rigid_step_f32.jots`, `kernels/triad_nt_f32.jots`) directly into verified 256-thread/block PTX kernels by mapping the outer `wave.for %i = 0 to N` across global thread IDs `gid = bid_x * 256 + tid_x` with guard `if (gid < N)`!
3. **Every emitted PTX string is immediately certified by `verify_ptx_kernel()` before returning** — unverified PTX can NEVER reach disk or GPU hardware!

---

## 4. Zero-Dependency Dynamic CUDA Driver Runtime & CPU/GPU Real-Time Bridge (`src/jot_cuda_runtime.hpp`)

- **Zero compile-time CUDA SDK dependency**: dynamically opens `libcuda.so.1` (Linux) / `nvcuda.dll` (Windows) via `dlopen` / `LoadLibraryA`. Compiles cleanly with MSVC `/W4 /WX` and GCC 13.3 `-Wall -Wextra -Werror` on any machine!
- **`CudaDriver` singleton**:
  - `available()` → returns `true` iff driver loads, `cuInit(0) == 0`, and `device_count >= 1`.
  - Queries device name, compute capability `(major, minor)`, total VRAM, SM count, max threads/block, shared memory/block.
- **`CudaKernel` & `CudaBuffer<T>`**:
  - `load_verified_ptx(const PtxBuildResult&)` — **ONLY accepts a `JOT-PTX-CERT/1`-verified PTX result** (verifies `cert.verified && sha256(ptx) == cert.sha256_ptx` before calling `cuModuleLoadDataEx`!).
  - Supports asynchronous execution on a dedicated `CUstream`, pinned host buffers (`cuMemAllocHost`), and GPU hardware event timing (`cuEventElapsedTime` in ms/µs)!
- **`GpuRtBridge` (Phase 4.1 × Phase 4.2 Integration)**:
  - Connects `jot::RtTripleBuffer<T>` + pinned staging buffers + async CUDA stream + event synchronization so a hard real-time CPU producer and GPU compute kernel operate deterministically without blocking locks!

---

## 5. Four 100% Pure `.jots` GPU-Native Kernels (`kernels/gpu_*.jots`)

All four kernels MUST pass `jot verify --arch ptx` (`JOT-PTX-CERT/1`), `emulate_ptx_grid()` numerical parity against C++ reference, `jot build --format ptx`, AND execute live on real NVIDIA GPU hardware (when available) with exact numerical accuracy!

1. **`kernels/gpu_gemm_f32.jots`** — **Shared-Memory Tiled SGEMM (`16×16` CTA, Bank-Conflict-Free `16×17` Padded Shared Tiles)**
   - Signature: `spec(M:u64, N:u64, K:u64, A:region<f32, M*K>, B:region<f32, K*N>, C:region_mut<f32, M*N>) -> void`
   - `gpu.block(16, 16, 1)`, `gpu.shared(TileA, f32, 272)` (`16 * 17`), `gpu.shared(TileB, f32, 272)` (`16 * 17`), `req proof.barrier_uniform()`, `req proof.bank_conflict_free()`, `req proof.zero_alloc()`.
   - Loops over `K` in tiles of 16: cooperatively loads `A` and `B` into `TileA`/`TileB` (zero-padding OOB for arbitrary `M, N, K`!), `gpu.barrier()`, 16× FMA accumulation in registers, `gpu.barrier()`, stores `C[row * N + col]`.
2. **`kernels/gpu_flash_attn_f32.jots`** — **GPU Cooperative Online FlashAttention (`0 B` Score Matrix, Shared-Memory K/V Tiling + `fexp.fast`)**
   - Signature: `spec(Nq:u64, Nkv:u64, D:u64, Q:region<f32, Nq*D>, K:region<f32, Nkv*D>, V:region<f32, Nkv*D>, O:region_mut<f32, Nq*D>) -> void`
   - `gpu.block(32, 1, 1)` (1 warp per query row, or cooperative warp-per-row), `req proof.barrier_uniform()`, `req proof.zero_alloc()`, uses `gpu.warp_reduce_add` for fast `Q·K` dot products across `D` + online softmax (`m_i`, `l_i`) with `fexp.fast`!
3. **`kernels/gpu_rigid_step_f32.jots`** — **Massively Parallel Real-Time SoA Rigid-Body / Particle Stepper (Up to 1,048,576+ Bodies)**
   - Signature: `spec(N:u64, PosX:region_mut<f32, N>, PosY:region_mut<f32, N>, VelX:region_mut<f32, N>, VelY:region_mut<f32, N>, Params:region<f32, 8>) -> void`
   - `gpu.block(256, 1, 1)`, `req proof.zero_alloc()`, `req proof.wcet_cycles(...)`, 100% branchless physics integration + AABB wall bounce (exact bit-consistent semantics with Phase 4.1 `rt_rigid_step_f32.jots`!).
4. **`kernels/gpu_reduce_sum_f32.jots`** — **Warp-Shuffle (`shfl.sync.bfly`) + Shared-Memory Parallel Reduction**
   - Signature: `spec(N:u64, X:region<f32, N>, BlockOut:region_mut<f32, G>) -> void` (or `spec(N:u64, X:region<f32, N>, BlockOut:region_mut<f32, N>) -> void` where each block writes its partial sum to `BlockOut[bid_x]`, with `gpu.block(256, 1, 1)`, `gpu.shared(WarpSums, f32, 32)`, `gpu.warp_reduce_add`, `gpu.barrier()`, `req proof.barrier_uniform()`, `req proof.bank_conflict_free()`, `req proof.zero_alloc()`!).

---

## 6. CLI & AOT Emitter Integration (`src/jot_main.cpp`, `src/jot_aot_emit.hpp`, `src/jot_projector.hpp`)

- `jot build <unit.jots> --format ptx [--arch ptx] [--sm sm_75|sm_80|sm_86] -o <out.ptx>`: compiles, certifies with `JOT-PTX-CERT/1`, and writes deterministic PTX with embedded `// JOT-PTX-CERT/1 ...` provenance header.
- `jot verify <unit.jots> [--arch ptx]`: auto-selects PTX verification for GPU-native units (those with `gpu.block(...)`), or explicitly verifies cross-ISA PTX lowering when `--arch ptx` is passed; prints `JOT-PTX-CERT/1 VERIFIED` with `insts`, `shared_B`, `regs`, `bank_way`, `barrier_uniform=PASS`, `cert_digest`.
- `jot view <unit.jots> --arch ptx`: projects verified PTX disassembly, shared-memory layout, bank-conflict & barrier-uniformity analysis, and provenance!
- `jot bench --gpu`: runs real NVIDIA GPU execution & timing if `CudaDriver::available()`, otherwise runs deterministic `emulate_ptx_grid()` verification cleanly.

---

## 7. Quality, Verification & Cross-Review Gates (Phase 4.2)

1. **Zero Regressions**:
   - All **41/41 existing test suites** and **1,034/1,034 review checks** PASS unmodified on Windows MSVC (`/W4 /WX`, 0 warnings) and WSL Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings).
   - Stage 1 3-stage fixed-point bootstrap (`SHA-256(jotc2) == SHA-256(jotc3)`) remains bit-identical and PASSING on both OSes!
2. **Independent QA & Suite 42 (`test_phase_4_2_gpu_ptx` + `review_phase_4_2`, written by GPT-6.3 Astra)**:
   - Positive & negative `JOT-PTX-CERT/1` TCB tests:
     - **Rejects** `trap`/`exit`/`vprintf`/`brx.idx` (`gpu.hazard_trap` / `syscall` / `indirect_branch`).
     - **Rejects** `bar.sync 0` inside a `tid.x`-divergent branch (`gpu.hazard_barrier_divergence`)!
     - **Rejects** 2-way/32-way bank-conflicting `ld.shared` stride when `proof.bank_conflict_free()` is required (`gpu.hazard_bank_conflict`)!
     - **Rejects** shared memory exceeding `max_shared_bytes` or register budget exceeded or GPU WCET exceeded!
   - Full `emulate_ptx_grid()` numerical parity across edge cases (including non-multiple-of-16 `gpu_gemm_f32` e.g. `17×19×23` & `32×32×32`, `gpu_flash_attn_f32` `4×37×32` & `8×64×64`, `gpu_rigid_step_f32` `0, 1, 255, 256, 257, 1024`, `gpu_reduce_sum_f32` `0, 1, 31, 32, 257, 1024`) AND cross-ISA auto-lowered PTX (`axpy_f32`, `rt_pid_control_f32`, `rt_rigid_step_f32`, `triad_nt_f32`)!
   - `.jots` ↔ `.jotb` round-trip & `jot fmt` idempotency for all 4 `gpu_*.jots` kernels!
   - `jot build --format ptx` deterministic byte-for-byte output across Windows and Linux!
   - Live CUDA Driver execution check when `CudaDriver::available()` (runs cleanly on Colab GPU & RTX 3070 Ti; gracefully runs emulator-only on CPU-only environments).
3. **Google Colab Real-GPU Showdown (`jot-gpu` ONLY — NVIDIA T4 / L4!)**:
   - Compiles all 4 `gpu_*.jots` + auto-lowered CPU kernels directly to `JOT-PTX-CERT/1`-verified PTX on Colab, executes live on real NVIDIA GPU silicon via `libcuda.so.1`, verifies exact parity with CPU, and benchmarks throughput & compile speed against **PyTorch CUDA / cuBLAS / `nvcc -O3`**!
