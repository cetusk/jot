# `jothybrid` Deterministic OS Mock & Verification Boundary Specification (`JOT-S1-HYBRID/1`)

`tools/jothybrid.jots` (and its Stage 0 counterpart `src/jot_hybrid_verify.hpp`) independently verifies emitted x86-64 machine code against its canonical `.jots` source across three tiers:

1. **Tier 1 (Differential IR vs. Machine Emulation)**: Runs both the IR interpreter (`t1_ir`) and the concrete x86-64 machine-code emulator (`t1_machine`) over deterministic pseudo-random and boundary inputs, checking return values, output regions, and capability traces.
2. **Tier 2 (Machine-Level QF_BV SMT)**: Proves capability mask conformance (`granted_caps`), memory/slice bounds, division safety, alignment, and `@const` pool integrity via the pure-`.jots` CDCL/AIG solver (`tools/verify/sat_smt.jots`).
3. **Tier 3 (CFG, Reducibility & Loop Termination)**: Verifies control-flow reducibility, single-entry loops, latch ranking (including `test reg, reg` + `jb` 0-trip `wave.for` headers), epilogue mirroring, `vzeroupper` before `ret`, and call-graph acyclicity.

Because Tier 1 executes machine code inside a deterministic, sandboxed software emulator without touching the host OS, every `@cap.grant(...)` operation routes through the deterministic **`CapHost`** mock (`tools/hybrid/tier1_emu.jots`). Both `t1_ir` and `t1_machine` observe identical mock state and identical return values/side effects per differential run.

---

## 1. Execution Budgets & Diagnostic Codes

| Budget / Flag | Default | CLI Override | Exhaustion Behavior |
|---|---|---|---|
| **IR step limit** (`t1_ir`) | `10,000,000` steps/run | `--step-limit <N>` | Run skipped; if **0** differential runs complete across the corpus, emits `tier1.step_limit` (never `cfg.zero_trip`). |
| **Machine step limit** (`t1_machine`) | `4 × IR limit` (`40,000,000` steps/run) | `4 × --step-limit` | If `t1_ir` succeeded and `t1_machine` exceeds the budget, immediately emits `tier1.step_limit` with faulting PC. |
| **Capability call budget** | `8,192` calls/run | — | Emits dedicated `cap.call_budget` (`"capability call budget exceeded (8192)"`); never misreported as `cfg.zero_trip`. |
| **Decoded instruction table** | `262,144` x86-64 insts | — | Explicit `tcb.inst_limit` diagnostic if exceeded. |
| **Modular single-function check** | Whole unit (`@wave`) | `--fn <name>` | Runs live Tier 1 differential runs (up to `min(budget, 8)`) directly on `<name>`'s machine code span. |
| **Standalone `@cap.grant(none)` binaries** | `pe-exe` / `elf-exe` / `elf-kernel` | `--binary <path>` | `bx_code1` extracts the certified entry from the startup stub and `em_direct` initializes `r9 = &KernelCtx` (`0x30000000000`) automatically even when `abi.reg_graph` omits `ctx=>r9`. |

---

## 2. Deterministic `CapHost` Mock Semantics by Capability

| Capability Token | Ops Covered | Deterministic Mock Model in `CapHost` |
|---|---|---|
| `stdio` | `stdio_write[_at]`, `stdio_read`, `stderr_write` | Captures written bytes into a deterministic digest/trace buffer; `stdio_read` serves deterministic corpus bytes and returns exact byte count written into the target region. |
| `fs_read`, `fs_write` | `fs_read`, `fs_write`, `fs_write_exec`, `fs_open`, `fs_fd_read[_at]`, `fs_fd_write[_at]`, `fs_seek`, `fs_close`, `fs_stat`, `fs_mkdir`, `fs_remove`, `fs_readdir`, `fs_sync`, `fs_rename`, `fs_truncate` | In-memory mock file descriptor table (virtual handles, deterministic file lengths/contents, seek cursors, `stat`/`readdir` records). Never touches the host filesystem. |
| `clock` | `clock_ns`, `clock_wall_ns`, `sleep_ns` | Monotonic deterministic counter advancing per call; `sleep_ns` advances virtual time without sleeping. |
| `args`, `env` | `args_count`, `args_copy`, `env_get`, `self_exe_path` | Serves deterministic synthetic CLI arguments, environment variables, and executable path string. |
| `alloc` | `arena_create`, `arena_grow`, `arena_len`, `arena_read`, `arena_write`, `arena_free` | Deterministic handle-indexed virtual byte arenas inside `CapHost` scratch banks (exact read-after-write round-trip, bounds-checked, UAF/invalid-handle error codes). |
| `net` | `net_tcp_{listen,accept,connect}`, `net_local_port`, `net_send[_at]`, `net_recv[_at]`, `net_close`, `net_udp_{bind,send_to,recv_from}`, `net_poll`, `net_resolve` | Deterministic mock socket handles, loopback-style deterministic recv payloads, readiness bitmasks (`net_poll`), and deterministic IPv4 resolution. |
| `parallel` | `parallel_for`, `atomic_add`, `atomic_cas` | `parallel_for` executes the worker `@fn` deterministically across chunks `0..count`; `atomic_add` / `atomic_cas` perform exact read-modify-write on the target region element in `CapHost` memory. |
| `random` | `random_bytes` | Fills destination region from the per-run deterministic PRNG stream seeded by the run seed. |
| `tty` | `tty_mode`, `tty_read_key`, `tty_size` | Returns deterministic terminal geometry (`80×24`) and synthetic key events without touching host console state. |
| `win` | `win_open`, `win_present`, `win_poll_event`, `win_close`, `win_audio_write` | Virtual window handle table; validates framebuffer/audio region bounds (`width * height * 4` / `frames * channels * 2`), hashes presented pixels into the capability trace, and serves deterministic input events. |
| `mmap` | `mmap_open_ro`, `mmap_size`, `mmap_read`, `mmap_close` | Virtual read-only mapping table with deterministic file sizes and byte contents. |
| `io_ring` | `io_ring_{open,submit_read,submit_write,wait,close,register_buf,submit_fixed_read,submit_fixed_write}` | Synchronous deterministic completion queue mirroring mock FD contents and registered fixed buffer slots. |
| `proc`, `exec` | `proc_{spawn,io,wait,kill,close}`, `exec_{load,call,free}` | Deterministic mock child process handles (synthetic stdout/exit status) and sealed code-load handles. |
| `ffi` | `ffi_{call,open,sym,call_u64,close,call_ex,region_ptr,callback_addr,call_ptr}` | Deterministic mock library/symbol handles and deterministic scalar/XMM return values derived from `(sym, args)`. **Trust boundary**: `jothybrid` certifies the `.jots` code up to the sealed `__jot_cap_gate` boundary; foreign DLL/SO bodies loaded at runtime are explicitly outside the TCB (`UNTRUSTED FFI BOUNDARY`). |
| `watchdog` | `watchdog_poll` | Deterministic countdown / non-tripping poll unless configured to test watchdog cancellation. |
| `serial`, `irq`, `mmio` | `hal_*` (freestanding `elf-kernel`) | Deterministic virtual COM1 trace, PIT tick counter, IRQ stats, and mock port/MMIO registers. |
| Error state | `cap.last_error()` | Returns the exact `(kind << 32) | code` latched by the most recent mock capability call in both `t1_ir` and `t1_machine`. |

---

## 3. Trust Boundary Summary

- **Verified by `jothybrid`**: Every instruction inside the certified `.text` span (`@wave` and all reachable `@fn` helpers), `@const` `.rodata` pool digest, `JOT-AOT/1` certificate & `ir_root` binding, stack frame / non-volatile register preservation, W^X & hazard freedom, and exact equivalence against the `.jots` IR under identical `CapHost` traces.
- **Explicitly outside the TCB**: The OS kernel, dynamic libraries loaded via `@cap.grant(ffi)`, and the small platform startup/capability-gate wrapper around the certified entry (of which `jothybrid` verifies the single call into the certified entry point).
