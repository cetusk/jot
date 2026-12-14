# jot Phase 2.4 Specification — Capability-Gated I/O (`@cap.grant(...)`) and Independent Supervisory Watchdog (`SupervisoryWatchdog`)

Phase 2.4 equips `jot` with minimal-privilege, sandboxed I/O (`stdio`, `fs_read`, `fs_write`, `clock`, `args`) and an independent cooperative **Supervisory Watchdog** thread for safe cancellation of long-running or converging workloads — while keeping raw `syscall` / `sysenter` / `int` / port I/O **permanently forbidden** and preserving 100% Minimal TCB verification (`JOT-CERT/6`), `JOT-HYBRID/8`, and cross-OS compatibility (Windows MSVC + Linux/Colab GCC 13).

---

## 1. Capability Lattice (`@cap.grant(...)`)

Every `.jots` unit/module declares its exact capability set at top level:
- Pure compute units (all 25 existing units): `@cap.grant(none)` — **zero** I/O, **zero** syscalls, **zero** indirect branches, **zero** cap gate stub.
- Capability-granted units: `@cap.grant(<c1>, <c2>, ...)` where each `<ci>` is a distinct token from:

| Capability Token | Bit (`CapMask`) | Permitted `@wave` / `@fn` Ops |
| :--- | :---: | :--- |
| `stdio` | `1 << 0` | `cap.stdio_write(Buf, %len)`, `cap.stdio_read(Buf, %cap)` |
| `fs_read` | `1 << 1` | `cap.fs_read(PathBuf, %path_len, OutBuf, %out_cap)` |
| `fs_write` | `1 << 2` | `cap.fs_write(PathBuf, %path_len, DataBuf, %data_len)` |
| `clock` | `1 << 3` | `cap.clock_ns()` |
| `args` | `1 << 4` | `cap.args_copy(%idx, OutBuf, %out_cap)` |
| `watchdog` | `1 << 5` | `cap.watchdog_poll()` |

Rules enforced by `verify_ir()` (`src/jot_tcb.hpp`):
- `none` cannot be combined with any other capability (`ir.cap_conflict`).
- Duplicate or unknown capability tokens are rejected (`ir.cap_unknown` / `ir.cap_duplicate`).
- `IrContract` stores `uint32_t granted_caps` (0 for `none`), authenticated in `compute_contract_mac()` and `same_contract()`.
- Units with any I/O capability (`stdio | fs_read | fs_write | clock | args`) MUST have `abi.spill_frame(...)` (explicit or `auto`) so `rsp` is 16-byte aligned at every capability call site. (`watchdog`-only units may remain zero-spill leaf units because `cap.watchdog_poll()` is a pure load with no call!)

---

## 2. Sealed Hardware-Immutable Capability Gate (`src/jot_tcb.hpp`, `src/jot_cap_io.hpp`)

To invoke trusted host C++ capability handlers without ever allowing arbitrary indirect branches (`FF /2`) or raw syscalls (`0F 05`):

1. **Zero Indirect Branches in User Code**:
   - Inside user `@wave` / `@fn` bodies, every `cap.*` I/O operation lowers to a **direct `call rel32`** (`E8 cd`) targeting the unit's single compiler-generated **`__jot_cap_gate`** stub inside the SAME RX buffer.
   - Every `call __jot_cap_gate` MUST be immediately preceded by **`mov r10d, <CAP_OP_ID>`** (`41 BA <imm32>`, where `<CAP_OP_ID>` is in `{1..6}` corresponding to `stdio_write=1, stdio_read=2, fs_read=3, fs_write=4, clock_ns=5, args_copy=6`).
   - Minimal TCB (`verify_x64()`) decodes EVERY `call __jot_cap_gate` site and proves statically that `(1u << cap_bit(CAP_OP_ID))` is a subset of `contract.granted_caps`! Attempting to invoke an ungranted capability is rejected at verification time (`cap.ungranted_op`) — before RX mapping ever happens!
2. **Canonical Sealed `__jot_cap_gate` Stub + Read-Only Target Slot**:
   - Placed as the final span of the code buffer (64-byte aligned), ONLY when `(granted_caps & kIoCapsMask) != 0`.
   - Exact canonical bytes verified by `verify_x64()`:
     * `FF 15 02 00 00 00` (`call qword ptr [rip + 2]`, loading the 8-byte slot right after `ret` / padding!) -> `C3` (`ret`) -> `90` (pad to 8B) -> `<8-byte immutable pointer slot>` (zeroed in the compiled buffer; populated exclusively by `load_verified_unit()` with `&jot::cap_dispatch_trampoline` BEFORE `VirtualProtect(PAGE_EXECUTE_READ)` / `mprotect(PROT_READ|PROT_EXEC)`!).
     * Wait: keep `ret` reachable cleanly and keep the 8-byte pointer slot strictly outside executable instruction decoding (recorded as `cert.cap_slot_offset = code.size() - 8`, excluded from code decode just as a verified 8-byte read-only data footer, hashed in `JOT-CERT/6` with the zeroed template bytes so `sha256_code` & `cert_digest` stay 100% deterministic across runs while `load_verified_unit()` patches ONLY those 8 bytes to `&jot::cap_dispatch_trampoline` before sealing W^X RX!).
     * Even cleaner: **`jmp qword ptr [rip + 2]`** (`FF 25 02 00 00 00`) or **`call qword ptr [rip + 2]`** followed by `ret`? With **`jmp qword ptr [rip + 2]`** (6 bytes) + `90 90` (2 bytes pad) + `8-byte slot` = **16 bytes total**, calling `__jot_cap_gate` with `call rel32` leaves `rsp % 16 == 8` (exact Win64 callee entry alignment!), tail-jumps straight into `JOT_MS_ABI uint64_t cap_dispatch_trampoline(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)` (with `cap_op_id` in `r10d` or passed via `KernelCtx`!), and `cap_dispatch_trampoline`'s `ret` returns directly to the caller!
     * **Wait — portable GCC Linux check!** On Linux GCC 13, `cap_dispatch_trampoline` is called from Win64-ABI JIT code, so if `cap_dispatch_trampoline` takes its arguments cleanly in Win64 ABI (`rcx = &KernelCtx`, `rdx = op_id`, `r8 = a0`, `r9 = a1`, or `rcx..r9` + stack? Better: keep it **4 register args max**: `rcx = &KernelCtx`, `rdx = arg0`, `r8 = arg1`, `r9 = arg2`, and put `cap_op_id` in `r10` OR pack `(op_id, a0, a1, a2)`? Even simpler: `cap.fs_read` has 4 args `(PathPtr, PathLen, OutPtr, OutCap)`! So put a tiny **`CapCallFrame` in `KernelCtx::cap_args[4]`** — caller stores `a0..a3` into `[r_ctx + offsetof(cap_args)]`, sets `ecx = CAP_OP_ID` (`mov ecx, imm32` — easily verified by TCB!), sets `rdx = r_ctx`, and calls `__jot_cap_gate`, which calls a small 2-arg `JOT_MS_ABI uint64_t cap_dispatch_trampoline(uint32_t op_id, abi::KernelCtx* ctx)` — **2 integer register args (`rcx`, `rdx`), ZERO stack args, ZERO GCC `ms_abi` shadow-space issues, 100% trivial on BOTH Windows MSVC AND Linux GCC 13!!**)
     * Let's double-check that! Calling a C++ function annotated `extern "C" JOT_MS_ABI uint64_t jot_cap_dispatch(uint32_t op_id, abi::KernelCtx* ctx)` from JIT code via `jmp qword ptr [rip + 2]` when `rsp % 16 == 8` (and caller reserved 32B Win64 shadow space inside its verified spill frame? YES! Or `__jot_cap_gate` does `sub rsp, 40; call qword ptr [rip + 6]; add rsp, 40; ret` — wait: `sub rsp, 40` keeps 16-byte alignment AND gives `jot_cap_dispatch` full 32B Win64 home space automatically!!):
       ```asm
       ; Canonical 20-byte __jot_cap_gate (verified byte-for-byte by TCB):
       48 83 ec 28          sub rsp, 40
       ff 15 06 00 00 00    call qword ptr [rip + 6]
       48 83 c4 28          add rsp, 40
       c3                   ret
       90                   nop    ; pad to 16B
       <8-byte sealed RO slot: &jot_cap_dispatch>
       ```
       Count the exact bytes!
       - `0..3`: `48 83 ec 28` (`sub rsp, 40`) — 4 B
       - `4..9`: `ff 15 06 00 00 00` (`call [rip + 6]`, next RIP = 10, target slot = 10 + 6 = **16**!) — 6 B
       - `10..13`: `48 83 c4 28` (`add rsp, 40`) — 4 B
       - `14`: `c3` (`ret`) — 1 B
       - `15`: `90` (`nop`) — 1 B
       - `16..23`: `<8-byte immutable pointer slot>` (8-byte aligned!)
       **TOTAL = 24 BYTES, 16-BYTE ALIGNED STACK, 32-BYTE WIN64 SHADOW SPACE INCLUDED, ZERO SYSCALLS, ZERO ARBITRARY INDIRECT CALLS, ZERO GCC `ms_abi` STACK BUGS!!**
       AND on Linux GCC 13, `jot_cap_dispatch` is simply a `JOT_MS_ABI` function (callee side — GCC compiles `ms_abi` *callees* cleanly and preserves all Win64 non-volatile registers automatically!), or even safer, we wrap the Linux callee with a 12-line naked/asm thunk saving Win64 non-volatiles and calling a normal SysV C++ `jot_cap_dispatch_impl(uint32_t op_id, KernelCtx* ctx)` so GCC NEVER touches `ms_abi` codegen at all! YES — THAT'S 100% BULLETPROOF ON BOTH OSes!

3. **Defense-in-Depth Sandbox & Quotas (`src/jot_cap_io.hpp`)**:
   - `CapPolicy`:
     * `uint32_t allowed_caps = 0;` (host MUST explicitly opt in; runtime effective mask = `contract.granted_caps & policy.allowed_caps`!)
     * `std::filesystem::path fs_sandbox_root;` (REQUIRED for `fs_read` / `fs_write`; empty root rejects ALL file ops!)
     * `uint64_t max_io_ops = 1024;`, `uint64_t max_io_bytes = 1 << 20;` (1 MiB default quota; exceeding fails safely with `cap.quota_exceeded` and returns sentinel `u64_max` while recording error in `CapContext`!)
     * `bool capture_stdio = false;` (`std::string stdin_buf`, `std::string stdout_buf` for deterministic testing; real `stdin`/`stdout` when `capture_stdio == false`).
     * `std::vector<std::string> cli_args;` (for `cap.args_copy`).
   - **Strict Path Sandbox (`resolve_sandbox_path`)**:
     * Rejects empty paths, NUL bytes, absolute paths (`/`, `\`, `C:`, `\\?\`), any `..` path component, and after `weakly_canonical` verifies the resolved path is strictly lexically inside `canonical(fs_sandbox_root)` (blocking symlinks escaping the sandbox!).
   - **Pointer Bounds Validation in `jot_cap_dispatch`**:
     * Every buffer `(ptr, len)` passed by JIT code to `stdio_write`, `stdio_read`, `fs_read`, `fs_write`, `args_copy` MUST lie completely inside one of the caller's live region arguments recorded in `ctx->region_bounds[]` (and mutable regions for output buffers!) — **even a buggy or tampered JIT buffer length cannot read/write outside its declared regions!**

---

## 3. Independent Supervisory Watchdog (`src/jot_watchdog.hpp`)

- **`SupervisoryWatchdog`**:
  - Spawns a lightweight independent supervisor thread (`std::thread`) guarding a single execution window (`WatchdogConfig { uint64_t deadline_ms = 0; uint64_t check_interval_us = 200; double max_freq_drop_pct = 0.0; }`).
  - Owns an aligned `std::atomic<uint64_t> trip_reason{0}` (`0 = OK`, `1 = DeadlineExceeded`, `2 = ManualCancel`, `3 = ThermalTrip`, `4 = QuotaExceeded`).
  - Provides `cancel()` (thread-safe, immediate store of `2`) and RAII shutdown on scope exit (`~SupervisoryWatchdog()` wakes and joins supervisor thread cleanly in < 1 ms via `std::condition_variable` — never detached, never leaked!).
- **Cooperative Polling in `@wave` SSA (`cap.watchdog_poll()`)**:
  - `%stop:bool = cap.watchdog_poll()` requires `@cap.grant(... watchdog ...)`.
  - Compiles to a pure read-only load of `ctx->watchdog_flag` (`mov r, [r_ctx + kWatchdogFlagOffset]; mov r, [r]; test r, r; setne r8; movzx r, r8`) — ~1 ns in L1D, zero syscalls, zero calls!
- **Supervised FFI Ingress (`ffi_call_wave_supervised`)**:
  - Wires `CapContext` + `SupervisoryWatchdog` into `abi::KernelCtx`, enforces all Phase 2.1–2.3 FFI checks PLUS `policy.allowed_caps >= contract.granted_caps`, runs `_mm_lfence()` + RX unit, disarms watchdog cleanly on return, and returns `SupervisedResult { GenericResult value; WatchdogReport watchdog; CapTelemetry io; }`.

---

## 4. Three Showcase Canonical `.jots` Units (All Template-Free `@wave` SSA)

1. **`examples/cap_stdio_clock_report.jots`**:
   - `@cap.grant(stdio, clock)` — records `t0 = cap.clock_ns()`, computes a verified `f64` sum over `A:region<f64, N>`, records `t1 = cap.clock_ns()`, writes an 8-byte little-endian summary + ASCII tag into `Out:region_mut<u8, 32>`, emits it via `cap.stdio_write(Out, 16)`, and returns `t1 - t0`!
2. **`examples/cap_fs_checksum.jots`**:
   - `@cap.grant(fs_read, stdio)` — reads a sandboxed file via `cap.fs_read(Path, PathLen, Buf, Cap)`, computes a 64-bit FNV-1a checksum over the bytes read (`0..nread`), writes an 8-byte checksum tag via `cap.stdio_write(Out, 8)`, and returns the checksum (or `u64_max` on read error)!
3. **`examples/watchdog_converge_f64.jots`**:
   - `@cap.grant(watchdog)` — iterative Newton-Raphson / damped fixed-point solver (`wave.while` with `proof.terminates(max_steps = 1000000)` + `cap.watchdog_poll()`) over `N` steps/targets, writing converged results into `Out:region_mut<f64, N>` and returning iterations completed (exiting immediately and cleanly when `cap.watchdog_poll()` returns `true`)!

---

## 5. `JOT-CERT/6`, `JOT-CACHE/6`, `JOT-HYBRID/8`, Projector & `jot run` CLI

- **`JOT-CERT/6` (`src/jot_tcb.hpp`) & `JOT-CACHE/6` (`src/jot_cache.hpp`)**:
  - Binds `granted_caps`, `used_caps`, `uses_cap_gate`, `cap_gate_offset`, `cap_slot_offset`, `uses_watchdog` into `cert_digest` and proof cache entries.
- **`JOT-HYBRID/8` (`src/jot_hybrid_verify.hpp`)**:
  - Upgrades schema prefix to `"JOT-HYBRID/8 "`.
  - Verifies **ALL 28/28 x86-64 units** (`20 examples + 5 stdlib + 3 Phase 2.4 units`):
    * Tier 1: capability-subset check (`used_caps ⊆ granted_caps`), pure-unit isolation, cap-op buffer/argument well-formedness, watchdog exit semantics.
    * Tier 2 (CDCL SAT/AIG): bit-precise proof that buffer lengths passed to `cap.stdio_*` / `cap.fs_*` are bounded by region sizes, and `cap_op_id` mask checks are UNSAT to bypass!
    * Tier 3: CFG reachability of watchdog early-exit path, canonical `__jot_cap_gate` span verification, and loop ranking!
- **`src/jot_projector.hpp`**:
  - Projects `@cap.grant(...)`, `cap.*` ops, and adds a **Capability & Watchdog Audit Table** in text / `--markdown` / `--json`.
- **`src/jot_main.cpp`**:
  - Adds `jot run <file.jots> [--sandbox <dir>] [--timeout-ms <N>]` CLI subcommand!
  - Adds `"phase2_4"` section to `jot bench` & `jot bench --json` verifying all 28/28 units, testing capability sandbox/quota/ungranted rejections, testing real deadline & manual-cancel watchdog interruption, and measuring `cap.watchdog_poll()` per-iteration overhead!
