# jot Phase 4.0 + 4.1 Specification — Stage 1 Scale Expansion & Hard Real-Time Kernel Foundation

Phase 4 establishes `jot`'s next-generation architecture in strict dependency order:
**Phase 4.0 (Stage 1 Scale) → Phase 4.1 (Hard Real-Time Core) → Phase 4.2 (GPU Backend) → Phase 4.3 (Multi-Arch Stage 1: ARM64/RISC-V) → Phase 4.4 (Game/Physics Engine Foundation)**.

Phase 4.0 removes Stage 1's 511-function ceiling while preserving its sub-MiB Peak RSS, and Phase 4.1 builds the **formally verified Hard Real-Time foundation** — static machine-code Worst-Case Execution Time (WCET) proof, zero-allocation enforcement, deterministic sub-microsecond frame pacing, lock-free triple buffering, and three 100% pure `.jots` constant-time real-time kernels.

---

## 1. Phase 4.0 — Stage 1 Function Capacity Scaling (`511 → 2,047` Functions, Ultra-Low RSS Preserved)

Currently `stage1/jotc` uses **491 / 511** function slots (`Work[4096..8191]`, 8 words × 512). Before adding Phase 4 subsystems to `stage1/`, expand capacity cleanly without regressing Peak RSS on small kernels:

1. **Stage 0 (`src/jot_tcb.hpp`)**:
   - Raise `kMaxFunctionSpans` from `1024` → **`2048`**.
2. **Stage 1 (`stage1/jotc.jots`, `stage1/layout.jots`, `stage1/parser.jots`, `stage1/codegen_x64.jots`, `stage1/runtime_x64.jots`, `stage1/emit_exe.jots`, `stage1/README.md`)**:
   - Expand `Work` (and `Out` if needed for larger self-hosted images) from `65536` → **`131072` `u64` words (1 MiB VA reservation)** — keeping `arena.reserve_va(..., align = 64)` demand-paged so small units never fault unused high pages!
   - Relocate/expand the function table, call-fixup table, and `tcb_certify` per-function tables (callees, frame/depth/color, span map) so Stage 1 cleanly supports up to **`2,047` functions** (`fn_count <= 2047`) and up to **`1,024` segments**!
   - Keep `stage1/jotc` itself compact, strictly passing Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8`, Stage 1 `--verify` (`JOT-S1-CERT/1`), and cross-OS 3-stage fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`).
   - **Low-Memory Invariant**: Linux Peak RSS MUST stay **`< 1.5 MiB`** for compiling a single kernel (target `~500–700 KiB`) and **`< 3.0 MiB`** for self-compiling `stage1/jotc.jots` (target `~1.2–1.8 MiB`).
   - Preserve exact 9-file layout of `stage1/` (`jotc`, `layout`, `lexer`, `imports`, `parser`, `codegen_x64`, `sha256`, `runtime_x64`, `emit_exe`) so all existing Phase S3/S4/S5/3.x tests pass unmodified!

---

## 2. Phase 4.1A — Hard Real-Time Contracts & Static Machine-Code WCET Proof

### 2.1 Canonical `.jots` Syntax & `.jotb` Bijection
Add two optional, zero-ambiguity real-time proof requirements inside `@axiom spec(...) { ... }`:

1. **`req proof.zero_alloc()`**:
   - Asserts that the unit performs zero dynamic heap allocation and invokes no blocking/unbounded I/O capabilities (`stdio`, `fs_read`, `fs_write`, `args` are **FORBIDDEN** when `proof.zero_alloc()` is declared; only `none`, `clock`, and `watchdog` are permitted!).
2. **`req proof.wcet_cycles(N)`** (where `N` is a positive `u64` integer literal, `1 <= N <= 1000000000000`):
   - Declares a **hard static Worst-Case Execution Time (WCET) upper bound** of `N` CPU cycles for one invocation of the unit, assuming worst-case loop counts derived from the unit's own `req proof.size(...)` / constant loop bounds / `proof.terminates(max_steps = K)`!
   - Every loop (`wave.for` and `wave.while`) inside a unit with `req proof.wcet_cycles(N)` MUST have a statically decidable finite upper iteration bound `B` (`B >= 0`):
     - For `wave.for %i = lo to hi step s`: `B = ceil(max_hi / s)` where `max_hi` is either a constant literal or statically bounded by `req proof.size(Param <= C)` (or affine combination of bounded parameters like `M * N`, `N / 8`, `(N + 7) / 8`) or explicit `proof.terminates(steps = C)` where `C` evaluates to a concrete constant bound under the `@axiom` `req proof.size(...)` constraints!
     - For `wave.while`: `B = max_steps` from its mandatory `proof.terminates(max_steps = K)` (must resolve to a concrete constant under `req proof.size(...)`).
     - If any loop in a `proof.wcet_cycles(N)` unit cannot be bounded to a finite constant (e.g., parameter has no `req proof.size(P <= C)` and `steps` is unbounded), verification MUST **REJECT** the unit with a clear diagnostic (`wcet.unbounded_loop`)!
   - Both `req proof.zero_alloc()` and `req proof.wcet_cycles(N)` MUST round-trip identically through `.jots` ↔ `.jotb` binary bijection (`src/jot_ir.hpp`) and `jot fmt`!

### 2.2 Deterministic Static Machine-Code WCET Analyzer (Stage 0 TCB + Stage 1 Certifier)
Implement a **sound, conservative, deterministic WCET upper-bound analyzer** in BOTH:
- **Stage 0 Minimal TCB (`src/jot_tcb.hpp`)**: integrated into `verify_machine_code` (part of `JOT-CERT/6` / `TcbCert` report) AND exposed in `jot verify` & `jot view`!
- **Stage 1 Certifier (`stage1/emit_exe.jots` / `JOT-S1-CERT/1`)**: independent machine-code WCET verification directly on emitted x86-64 bytes when `req proof.wcet_cycles(N)` or `req proof.zero_alloc()` is present!

#### Sound Per-Instruction Worst-Case Cost Model (Conservative Upper Bound, Zero Speculation):
To remain sound across modern x86-64 microarchitectures (Golden Cove, Zen 2/3/4, Xeon) without relying on speculative execution or branch prediction:
- Each decoded x86-64 instruction receives a deterministic conservative cycle cost `cost(inst)`:
  - Scalar ALU / `mov` / `lea` / `cmov` / `jcc` / `jmp` / `push` / `pop` / `ret` / `nop`: **1 cycle** (+ **4 cycles** if it has a memory operand, modeling L1d access latency).
  - Scalar `imul`: **4 cycles** (+ 4 if memory operand).
  - Checked `div` / `idiv`: **26 cycles** (worst-case 64-bit integer divide).
  - VEX SIMD ALU / `vmov*` / `vadd*` / `vsub*` / `vmul*` / `vfmadd*` / `vmax*` / `vmin*` / `vblend*` / `vperm*` / `vbroadcast*` / `vpmov*` / `vpmaddwd` / `vpaddd` / `vcvtdq2ps` / `vcvttps2dq`: **4 cycles** (+ **4 cycles** if memory operand).
  - `vdivss` / `vdivsd` / `vdivps` / `vdivpd` / `vsqrtss` / `vsqrtsd` / `vsqrtps` / `vsqrtpd`: **16 cycles** (+ 4 if memory operand).
  - `vgatherdps`: **20 cycles**.
  - `vmovntps` / `sfence` / `prefetcht0`: **4 cycles** (`sfence`: **16 cycles**).
  - `call rel32` to internal `@fn`: `2 + wcet(callee)` (exact DAG composition because the call graph is statically proved acyclic!).
  - `call __jot_cap_gate`: **120 cycles** (only allowed for `clock` / `watchdog` under `proof.zero_alloc()`).
- **Control-Flow Graph (CFG) Upper Bound**:
  - For straight-line / forward-branch DAGs (`if/else`, `switch`): `wcet(if) = cond_cost + max(wcet(then), wcet(else))` — taking the **maximum** over all forward paths!
  - For loops (identified by verified backward jump edges / IR loop structure): `wcet(loop) = init_cost + max_iters * (body_max_path_cost + latch_cost) + exit_cost`.
  - **Verification Gate**:
    - `wcet_upper_cycles` is computed deterministically (identical formula in Stage 0 and Stage 1).
    - If `req proof.wcet_cycles(N)` is present and `wcet_upper_cycles > N`: **HARD REJECT** (`wcet.budget_exceeded` in Stage 0; error code 8 in Stage 1)!
    - If `req proof.zero_alloc()` is present and any forbidden I/O capability (`stdio`, `fs_read`, `fs_write`, `args`) is granted/used: **HARD REJECT** (`rt.forbidden_cap`)!
  - **Provenance & CLI Output**:
    - `jot verify <file>`: prints `wcet_upper=<C> / <N> cycles (PASS)` when `proof.wcet_cycles` is present (and `zero_alloc=PASS` when `proof.zero_alloc()` is present).
    - `jotc <file> --verify`: appends `wcet=<C>/<N>` (or `zero_alloc`) cleanly when declared, while leaving existing non-RT `--verify` output format **100% unchanged** so all 40 existing suites remain untouched!
    - `jot view <file>`: displays a concise **Real-Time WCET Analysis** section (declared budget, proven worst-case cycles, headroom %, zero-alloc status).

---

## 3. Phase 4.1B — Zero-Jitter Real-Time Host Runtime (`src/jot_realtime.hpp`)

Create a self-contained, zero-external-dependency, cross-OS (Windows + Linux) header `src/jot_realtime.hpp` providing four foundational real-time primitives that Phase 4.2 (GPU) and Phase 4.4 (Game Engine) will build directly upon:

1. **`RtClock` (Deterministic Monotonic + Calibrated TSC Timer & Hybrid Sub-µs Pacer)**:
   - `now_ns()`: high-resolution monotonic nanoseconds (`QueryPerformanceCounter` on Windows; `clock_gettime(CLOCK_MONOTONIC)` on Linux).
   - `rdtscp()`: serialized hardware cycle counter (`__rdtscp` / inline asm).
   - `calibrate_tsc_hz()`: fast ~2 ms calibration returning measured TSC frequency in Hz.
   - `wait_until_ns(uint64_t target_ns, uint64_t spin_margin_ns = 150'000)`: hybrid sleep-then-spin pacer! If `target_ns - now_ns() > spin_margin_ns`, sleeps conservatively (`std::this_thread::sleep_for` leaving `spin_margin_ns` headroom), then spins with `_mm_pause()` until `now_ns() >= target_ns` — achieving **sub-microsecond deadline landing** without wasting 100% CPU during long frames!
   - `prefault_and_lock(void* ptr, size_t bytes)`: touches every 4 KiB page and attempts best-effort `VirtualLock` / `mlock` (gracefully ignoring OS privilege limits) so zero minor page faults occur during real-time execution.

2. **`RtTripleBuffer<T>` (Lock-Free, Wait-Free, Zero-Allocation Frame Handoff)**:
   - Three `alignas(64)` slots (`slots_[3]`) + single `alignas(64) std::atomic<uint8_t>` packed state (ready index + dirty bit).
   - `write_slot()` / `publish()`: writer mutates its private back slot and atomically swaps with the middle buffer (zero locks, zero syscalls, never blocks).
   - `acquire_latest()` / `read_slot()`: reader atomically swaps its front slot with the published middle buffer if dirty (always gets the freshest complete frame, zero tearing, zero locks).
   - Ready to bridge CPU simulation ↔ GPU submission (Phase 4.2) and physics ↔ rendering (Phase 4.4)!

3. **`RtFixedStep` (Exact Integer-Nanosecond Fixed-Timestep Accumulator)**:
   - `step_ns` (e.g., `8'333'333 ns` for 120 Hz or `100'000 ns` for 10 kHz), `max_substeps` (spiral-of-death clamp, default 4).
   - Pure integer arithmetic (`uint64_t` accumulator) — zero cumulative floating-point timestamp drift over millions of ticks!
   - Returns `{substeps_to_run, alpha_f32, clamped}`.

4. **`RtFramePacer` & `RtFrameStats` (Zero-Allocation Deterministic Frame Loop Harness)**:
   - Pre-allocates sample buffer BEFORE the real-time loop starts (**zero heap allocations inside the loop**).
   - Executes `num_frames` ticks at `period_ns`, invokes a verified kernel callable per tick, enforces deadline, and computes:
     - `work_ns`: `min`, `p50`, `p99`, `p99_9`, `max`
     - `period_jitter_ns`: `p50`, `p99`, `p99_9`, `max` (`|actual_start - scheduled_start|`)
     - `deadline_misses`: count of frames where `work_end_ns > scheduled_start_ns + period_ns`
     - `total_frames`, `period_ns`, `wcet_budget_cycles`, `proven_wcet_cycles`

---

## 4. Phase 4.1C — Three 100% Pure `.jots` Hard Real-Time Kernels (`kernels/rt_*.jots`)

All three kernels MUST:
- Be 100% pure canonical `.jots` (`@cap.grant(none)`), declaring BOTH **`req proof.zero_alloc()`** and **`req proof.wcet_cycles(N)`** (with concrete `req proof.size(...)` bounds)!
- Pass **Stage 0 `jot verify --no-cache` (`JOT-CERT/6` + `JOT-HYBRID/8` + static WCET proof)**, **Stage 1 `jotc <file> --verify` (`JOT-S1-CERT/1` + independent static WCET proof)**, emit **cross-OS bit-identical `.dll` / `.so`**, AND pass **ARM64 NEON cross-ISA parity**!
- Have **0 YMM spills**, **0 B heap**, **verified stack frame `<= 512 B`**, and **0 data-dependent branches** in inner loops!

### 4.1 `kernels/rt_pid_control_f32.jots` — Multi-Channel 10 kHz Vectorized PID + Anti-Windup Controller
- **Signature**:
  `spec(N:u64, Setpoint:region<f32, N>, Meas:region<f32, N>, Gains:region<f32, 8>, State:region_mut<f32, 2*N>, Out:region_mut<f32, N>) -> void`
  - `req proof.size(N <= 4096)`, `req proof.zero_alloc()`, `req proof.wcet_cycles(...)`
  - `Gains[0..7]`: `[kp, ki_dt, kd_inv_dt, i_min, i_max, out_min, out_max, alpha_d]` (derivative low-pass smoothing factor `alpha_d` in `[0, 1]`).
  - `State[0..N-1]`: integral accumulator `integ[i]`; `State[N..2*N-1]`: previous error `prev_err[i]`.
  - Per channel `i in 0..N`:
    1. `err = Setpoint[i] - Meas[i]`
    2. `integ_new = clamp(State[i] + ki_dt * err, i_min, i_max)` (branchless `fmin`/`fmax` anti-windup!)
    3. `deriv = (err - State[N + i]) * kd_inv_dt`
    4. `u = clamp(kp * err + integ_new + alpha_d * deriv, out_min, out_max)`
    5. Store `State[i] = integ_new`, `State[N + i] = err`, `Out[i] = u`.
  - Vectorized 8-wide AVX2 (`unroll(2)`/`unroll(4)` + masked tail), **zero data-dependent branches**, **0 YMM spills**!

### 4.2 `kernels/rt_rigid_step_f32.jots` — Deterministic Branchless SoA Symplectic Euler Rigid-Body / Particle Stepper
- **Signature**:
  `spec(N:u64, PosX:region_mut<f32, N>, PosY:region_mut<f32, N>, VelX:region_mut<f32, N>, VelY:region_mut<f32, N>, Params:region<f32, 8>) -> void`
  - `req proof.size(N <= 65536)`, `req proof.zero_alloc()`, `req proof.wcet_cycles(...)`
  - `Params[0..7]`: `[dt, gx, gy, drag, bound_min_x, bound_max_x, bound_min_y, bound_max_y]` (with restitution factor `e = 0.8f` or `Params` fixed constant — let's make `Params` 8 floats: `[dt, gx, gy, damp, min_x, max_x, min_y, max_y]` where `damp = 1.0 - drag*dt` and wall bounce flips velocity by `-0.8f`!).
  - Per body `i in 0..N` (8-wide AVX2, **100% branchless** using `vcmpps` + `vblendvps` / `select` + `fmin`/`fmax`!):
    1. `vx = (VelX[i] + gx * dt) * damp`, `vy = (VelY[i] + gy * dt) * damp`
    2. `px = PosX[i] + vx * dt`, `py = PosY[i] + vy * dt`
    3. Branchless AABB wall bounce: if `px < min_x` or `px > max_x`, clamp `px` to `[min_x, max_x]` and negate-damp `vx = -0.8f * vx` (same for `py` / `vy`).
    4. Store `PosX[i]`, `PosY[i]`, `VelX[i]`, `VelY[i]`.
  - Direct SoA precursor to Phase 4.4 Game/Physics ECS!

### 4.3 `kernels/rt_audio_biquad_f32.jots` — Hard Real-Time Audio 2-Stage Cascaded Biquad Filter + Soft Limiter
- **Signature**:
  `spec(N:u64, In:region<f32, N>, Out:region_mut<f32, N>, Coeff:region<f32, 12>, State:region_mut<f32, 8>) -> void`
  - `req proof.size(N <= 4096)`, `req proof.zero_alloc()`, `req proof.wcet_cycles(...)`
  - Direct Form II Transposed 2-stage cascaded biquad filter (`Coeff[0..4] = {b0, b1, b2, a1, a2}` for stage 1, `Coeff[5..9] = {b0, b1, b2, a1, a2}` for stage 2, `Coeff[10] = limit_thresh`, `Coeff[11] = makeup_gain`; `State[0..3]` = `{z1_s1, z2_s1, z1_s2, z2_s2}` persisted across frames!).
  - Branchless soft-clip / clamp limiter `y = clamp(y * makeup_gain, -limit_thresh, limit_thresh)` (zero NaN/denormal explosions, constant time per sample, deterministic across frames!).

---

## 5. Quality, Verification & Cross-Review Gates (Phase 4.0 + 4.1)

1. **Zero Regressions**:
   - All **40/40 existing test suites** and **992/992 review checks** PASS unmodified on Windows MSVC (`/W4 /WX`, 0 warnings) and WSL Linux GCC 13.3 (`-Wall -Wextra -Werror`, 0 warnings).
   - 3-stage Stage 1 fixed-point bootstrap (`SHA-256(jotc2) == SHA-256(jotc3)`) PASSES on both Windows and Linux with cross-OS byte equality across all existing units + all 3 new `rt_*.jots` kernels!
2. **Independent QA & Suite 41 (`test_phase_4_1_realtime` + `review_phase_4_1`, written by GPT-6.3 Astra)**:
   - **Phase 4.0 Scale Test**: dynamically generates a valid `>= 600`-function `.jots` module (`> 511` old ceiling!), compiles & verifies it with Stage 1 `jotc2`, and confirms valid execution + Peak RSS `< 2.5 MiB`!
   - **WCET Positive & Negative TCB Tests (Stage 0 AND Stage 1)**:
     - Accepts all 3 `rt_*.jots` kernels and confirms `proven_wcet_cycles <= declared_max_cycles`.
     - **Rejects** a mutated unit whose `proof.wcet_cycles(10)` budget is below its actual WCET (both Stage 0 AND Stage 1!).
     - **Rejects** a `@realtime` / `proof.wcet_cycles` unit with an unbounded loop (missing `req proof.size(...)`) or a forbidden I/O capability (`@cap.grant(stdio)` with `req proof.zero_alloc()`).
   - **Bit-Exact & Numerical Parity**:
     - All 3 `rt_*.jots` kernels match C++ reference within `1e-5`, match across Stage 0 / Stage 1 `.dll`/`.so` / ARM64 NEON, and produce bit-identical multi-frame replay!
   - **Runtime Harness Tests (`src/jot_realtime.hpp`)**:
     - `RtTripleBuffer` single- and multi-threaded zero-tearing stress test (10,000 publishes/acquires).
     - `RtFixedStep` exact integer accumulation & `max_substeps` spiral-of-death clamp test.
     - `RtFramePacer` 500-frame live run of `rt_rigid_step_f32` & `rt_pid_control_f32` verifying **0 deadline misses** and valid latency percentiles!
3. **Google Colab Real-Time Showdown (`jot-cpu` ONLY!)**:
   - Live `jotc2 -> jotc3` fixed point + Peak RSS check (confirming 2,047-fn capacity keeps `< 1.5 MiB` single-kernel RSS & `< 2.5 MiB` self-compile RSS!).
   - Live 10,000-frame Hard Real-Time pacing & throughput showdown (`rt_pid_control_f32`, `rt_rigid_step_f32`, `rt_audio_biquad_f32`) comparing `jotc3` vs GCC 13.3 `-O3` / Clang 18.1 `-O3` / Rust 1.75 `-O3`!
