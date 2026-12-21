# Phase 4.7 Specification: Practical Runtime OS Capabilities & Language/IR Ergonomics

Phase 4.7 eliminates the core runtime and language ergonomics gaps that stood between `jot` and writing full-featured, production-grade zero-libc applications (interactive TUIs, multi-client network servers, crash-safe storage engines, cryptographic utilities, and binary compressors/encoders), while maintaining full Dual-OS zero-warning cleanliness, Zero-Trust Minimal TCB soundness, and Stage 0 / Stage 1 parity.

**Core Invariant**: Never relax any Minimal TCB (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) or sandbox security check. Every new capability obeys the exact same sealed `__jot_cap_gate` + capability-grant lattice + bounds/quota/sandbox discipline established in Phases 2.4, 4.4, and 4.6.

---

## Execution Structure

- **Phase 4.7A**: Practical Runtime OS Capabilities (`random`, `tty`, `clock_wall_ns`, `fs_sync`/`fs_rename`/`fs_truncate`, zero-copy `*_at` offset I/O, `net_poll`, `net_resolve`, standalone quota defaults + Stage 1 `--max-io-ops`/`--max-io-mb`/`--max-alloc-mb` parity).
- **Phase 4.7B**: Language & IR Ergonomics (`@const` directly passable as read-only `region<u8, K>`, dominating-guard `proof.bounds` inference, `call.direct` region length subtyping `caller >= callee`, `req region.disjoint_all(...)`, `kWhileMaxSteps = 1ULL << 40`, $O(1)$ dynamic `struct.load_elem`/`store_elem` up to 4,096 elements, `@fn` inliner support for `const.load`/`struct.load_field`, `cap.parallel_for` callable from `@fn`, Stage 1 4 MiB VA reservation).
- **Phase 4.7 QA**: Independent QA & Specification Compliance Suite 49 + `review_phase_4_7` (GPT-6.3 Astra) across both Windows MSVC and Linux GCC 13.

---

## Part A: Practical Runtime OS Capabilities (`Phase 4.7A`)

### A1. Capability Lattice Extension (`src/jot_ir.hpp`, `src/jot_tcb.hpp`, `stage1/`)

Add two new capability tokens to `CapBit` (extending `kKnownCapsMask`, `kIoCapsMask`, `kCapTokenCount = 13`):
- `kCapRandom = 1u << 11` — `@cap.grant(random)` (OS CSPRNG)
- `kCapTty = 1u << 12` — `@cap.grant(tty)` (interactive raw terminal / console I/O)

Neither `random` nor `tty` is permitted under `proof.zero_alloc()` or `proof.wcet_cycles()`.

### A2. Offset-Slice Signature Kinds (`'r'`, `'w'`) in `kCapOps`

Extend `CapOpInfo::sig` in `src/jot_ir.hpp` (and matching IR/hybrid/Stage 1 checks):
- `'r'`: read-only `region<T, N>` (or `local_mut<T, N>`) paired with the **next two** `u64` arguments `(%off, %len)` — statically verified by `JOT-HYBRID/8` (`off + len <= region_bytes`, no `u64` overflow) and runtime-checked by `in_bounds(ptr + off, len, writable=false)` (with overflow check on `ptr + off` and `off + len`).
- `'w'`: writable `region_mut<T, N>` (or `local_mut<T, N>`) paired with the **next two** `u64` arguments `(%off, %len)` — verified with `off + len <= region_bytes` and `in_bounds(ptr + off, len, writable=true)`.

### A3. New Capability Operations (`kOp*` IDs 39..53, all `<= 6` args)

All operations execute strictly through `__jot_cap_gate` and return `kCapFailure` (`UINT64_MAX`) on bounds, sandbox, quota, handle, or OS error.

| ID | Name | Grant Bit | Sig | Semantics & Dual-OS Implementation |
|---:|---|---|---|---|
| 39 | `cap.random_bytes(Out, %len)` | `random` | `Wu` | Fills `Out[0..%len)` with OS CSPRNG bytes (`BCryptGenRandom` on Windows via `bcrypt.dll` / `RtlGenRandom` fallback; `getrandom` syscall `318` with `/dev/urandom` fallback on Linux). Charges `%len` to `io_bytes`. Returns `%len` on success. |
| 40 | `cap.clock_wall_ns()` | `clock` | `""` | Returns Unix epoch nanoseconds (`GetSystemTimeAsFileTime` minus `11644473600 * 1e7` ticks on Windows; `clock_gettime(CLOCK_REALTIME)` syscall `228` on Linux). |
| 41 | `cap.fs_sync(%fd)` | `fs_write` | `u` | Flushes open writable generation-tagged FD (`FlushFileBuffers` on Windows; `fsync` syscall `74` on Linux). Returns `0` on success. |
| 42 | `cap.fs_rename(OldPath, %old_len, NewPath, %new_len)` | `fs_write` | `RuRu` | Atomic rename within sandbox (component-wise no-follow & device/wildcard checks on BOTH paths; `MoveFileExA(..., MOVEFILE_REPLACE_EXISTING \| MOVEFILE_WRITE_THROUGH)` on Windows; `renameat` syscall `264` on Linux). Returns `0` on success. |
| 43 | `cap.fs_truncate(%fd, %new_len)` | `fs_write` | `uu` | Truncates/extends open writable generation-tagged FD (`SetFilePointerEx` + `SetEndOfFile` preserving/clamping cursor on Windows; `ftruncate` syscall `77` on Linux). Charges growth bytes to `io_bytes` quota. Returns `0` on success. |
| 44 | `cap.stdio_write_at(Buf, %off, %len)` | `stdio` | `ruu` | Writes `Buf[%off .. %off + %len)` to stdout without shift-copying. Returns bytes written. |
| 45 | `cap.fs_fd_read_at(%fd, Buf, %off, %cap)` | `fs_read` | `uwuu` | Reads up to `%cap` bytes from `%fd` into `Buf[%off .. %off + %cap)`. Returns bytes read (`0` on EOF). |
| 46 | `cap.fs_fd_write_at(%fd, Buf, %off, %len)` | `fs_write` | `uruu` | Writes `Buf[%off .. %off + %len)` to `%fd`. Returns bytes written. |
| 47 | `cap.net_send_at(%sock, Buf, %off, %len)` | `net` | `uruu` | Sends `Buf[%off .. %off + %len)` on `%sock` (respecting non-blocking total-deadline & partial-byte accounting). Returns bytes sent. |
| 48 | `cap.net_recv_at(%sock, Buf, %off, %cap, %timeout_ms)` | `net` | `uwuuu` | Receives up to `%cap` bytes into `Buf[%off .. %off + %cap)` with total timeout `%timeout_ms`. Returns bytes received (`0` on peer close / timeout per `net_recv` contract). |
| 49 | `cap.net_poll(Socks, %count, EventsOut, %timeout_ms)` | `net` | `RuWu` | Multiplexes `%count` (`<= 64`) sockets. `Socks` holds `%count` pairs `(handle:u64, req_events:u64)` (`%count * 16` bytes; bit 0 = `READ`, bit 1 = `WRITE`). `EventsOut` holds `%count` `u64` entries (`%count * 8` bytes; bit 0 = `READ`, bit 1 = `WRITE`, bit 2 = `ERR`, bit 3 = `HUP`). Uses `WSAPoll` (Windows) / `poll` syscall `7` (Linux). Validates every socket handle; enforces watchdog / capped timeout. Returns ready socket count (`0..%count`) or `kCapFailure`. |
| 50 | `cap.net_resolve(Host, %host_len, OutIps, %max_ips)` | `net` | `RuWu` | Resolves IPv4 addresses for `Host[0..%host_len)` (`<= 255` bytes) into `OutIps[0..%max_ips)` (`u64` entries holding IPv4 in host-order `0xAABBCCDD` matching `cap.net_tcp_connect`). When `net_loopback_only` is active, only `"localhost"` and `"127.0.0.1"` succeed (returning `0x7F000001`); all external names fail with `cap.sandbox_denied`. When unrestricted, resolves literal IPv4 + `getaddrinfo` (Windows `ws2_32.dll`) / `/etc/hosts` + direct UDP DNS query via `/etc/resolv.conf` (Linux zero-libc). Returns resolved count (`0..%max_ips`) or `kCapFailure`. |
| 51 | `cap.tty_mode(%raw_enable)` | `tty` | `u` | `%raw_enable = 1`: enables raw non-canonical no-echo input + ANSI/VT100 output mode (saving original console/termios state; Windows `GetConsoleMode`/`SetConsoleMode` with `ENABLE_VIRTUAL_TERMINAL_PROCESSING`, Linux `ioctl(TCGETS/TCSETS)`). `%raw_enable = 0`: restores saved state. On redirected/captured/non-TTY streams, returns `0` cleanly (no-op). Returns `1` if real TTY switched, `0` if non-TTY no-op. |
| 52 | `cap.tty_read_key(%timeout_ms)` | `tty` | `u` | Timed single-byte/key read (`0..255` byte; returns `UINT64_MAX - 1` on timeout/no-key; `kCapFailure` on EOF/error). Under `capture_stdio`, consumes next byte from `stdin_data` (or `kCapFailure` at EOF). |
| 53 | `cap.tty_size(Out)` | `tty` | `P` | Writes `Out[0] = cols`, `Out[1] = rows` (`u64[2]`, 16 bytes) via `GetConsoleScreenBufferInfo` (Windows) / `ioctl(TIOCGWINSZ)` (Linux), falling back cleanly to `(80, 24)` when non-TTY / captured. Returns `0`. |

*Note on `net_poll` / `net_resolve` byte-length check*: in `kCapOps`, `Socks` is read with `16 * %count` bytes and `EventsOut` is written with `8 * %count` bytes (for `net_poll`); `OutIps` is written with `8 * %max_ips` bytes (for `net_resolve`). Encode explicit scaled buffer bounds in `jot_ir.hpp`, `jot_hybrid_verify.hpp`, `jot_cap_io.hpp`, and `jot_aot_exe_runtime.hpp` so bounds proofs and runtime checks agree to the exact byte!

### A4. Practical Standalone Quotas & Stage 1 Build Flags

- Raise default standalone `aot::exe::kMaxIoOps` from `65,536` to `16,777,216` (still strictly bounded by default, while supporting long-running simulations/apps out of the box).
- Support `--max-io-ops 0` in BOTH Stage 0 `jot build` and Stage 1 `stage1/jotc` as explicit opt-in to `UINT64_MAX` (unlimited ops for long-running servers/games).
- Add `--max-io-ops <N>`, `--max-io-mb <M>`, and `--max-alloc-mb <M>` CLI flags to Stage 1 `stage1/jotc` (synchronized with Stage 0 `jot build`), and sync all new Phase 4.7A capability opcodes (`39..53`) and `DISPATCH_EXT_*` runtime blobs into `stage1/`.

---

## Part B: Language & IR Ergonomics + Stage 0/1 Parity (`Phase 4.7B`)

### B1. `@const` Tables Directly Passable as Read-Only `region<u8, K>`

- Allow any `@const bytes NAME = ...` (size `K` bytes) to be passed directly wherever a read-only `region<u8, ...>` argument is accepted:
  - Capability calls (`cap.stdio_write(BANNER, 12)`, `cap.stdio_write_at(BANNER, 4, 8)`, `cap.net_send(%s, HDR, 32)`, `cap.fs_open(PATH, 10, 0)`, etc.).
  - Direct `@fn` calls (`call.direct(helper, BANNER, ...)` where parameter is `region<u8, M>` with `M <= K`).
- **Immutability invariant**: passing a `@const` table to ANY `region_mut` parameter or writable capability slot (`W`, `w`, `Q`, `P`, `O`) MUST be statically rejected by `verify_ir`, `JOT-HYBRID/8`, and Stage 1!
- Runtime `in_bounds` / `bounds` validates `@const` addresses strictly against the unit's immutable `.rodata` `const_pool` span (`writable == false` only!).

### B2. Dominating-Guard `proof.bounds` Inference

- In `verify_ir`, `JOT-HYBRID/8`, and Stage 1, automatically recognize dominating unsigned upper-bound guards:
  - `wave.if (cmp.lt(%i, Len))` (then-branch proves `%i < Len`)
  - `wave.cond(cmp.lt(%i, Len))` (loop body proves `%i < Len`)
  - `select.scalar(cmp.lt(%i, Len), %i, %fallback)` where `%fallback < Len` (proves result `< Len`)
  - `bit.and(%i, mask)` where `mask` is a literal constant `< Len` (proves result `< Len`)
- When a load/store/struct-element access is dominated by such a guard for the accessed region's extent `Len`, no redundant manual `proof.bounds(%i < Len)` statement is required. Explicit `proof.bounds(...)` continues to work identically.

### B3. `call.direct` Region Length Subtyping & `req region.disjoint_all(...)`

- **Region subtyping**: at `call.direct(fn, ...)`, allow passing a region of literal length `CallerLen` to a parameter expecting literal length `CalleeLen` whenever `CallerLen >= CalleeLen` (preserving mutability & element-type checks).
- **`req region.disjoint_all(A, B, C, ...)`**: accepted in `@axiom` (2 or more region names); deterministically expands during IR canonicalization / verification into all pairwise `region.disjoint(X, Y)` contracts (`n*(n-1)/2` pairs), supported in both Stage 0 and Stage 1.

### B4. Scalable Loops, $O(1)$ Dynamic Struct Array Access, Inliner & Stage 1 4 MiB VA

1. **`kWhileMaxSteps`**: raise from `16,777,216` (`2^24`) to `1ULL << 40` (`1,099,511,627,776`) in both Stage 0 (`src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`) and Stage 1 (`stage1/`). Hardware step-counter decrement stays 64-bit; `JOT-HYBRID/8` and `JOT-CERT/6` still strictly enforce bounded termination.
2. **$O(1)$ Dynamic `struct.load_elem` / `struct.store_elem`**:
   - Replace $O(K)$ linear branch-chain lowering in `src/jot_wave_compiler.hpp` and `stage1/codegen_x64.jots` with direct $O(1)$ address computation (`base + struct_idx * sizeof(S) + field_off + elem_idx * sizeof(Elem)`) after bounds verification.
   - Raise the dynamic `array<T, K>` element cap from `64` to `4096` in Stage 0 and Stage 1.
3. **`@fn` Inliner Expansion (`src/jot_inline.hpp`, `stage1/`)**:
   - Permit inlining small leaf `@fn` helpers that contain `const.load` and `struct.load_field` (maintaining the 512-stmt literal cap and all Zero-Trust TCB invariants).
4. **`cap.parallel_for` Callable from `@fn`**:
   - Allow verified `@fn` helpers (not just top-level `@wave`) to invoke `cap.parallel_for` when the enclosing module grants `parallel` and the worker `@fn` remains pure and non-recursive (verified in Stage 0 & Stage 1).
5. **Stage 1 4 MiB VA Reservation**:
   - Raise Stage 1 `stage1/jotc` `Src`/`Work`/`Out` virtual address reservations from `1 MiB` → `4 MiB` (demand-paged via `VirtualAlloc`/`mmap` so untouched pages consume zero physical RAM, preserving Linux Peak RSS budgets `fft_radix4_f32 <= 768 KiB` and self-compile `<= 1,800 KiB`).

---

## Acceptance & Verification Gates

All gates MUST pass on **both Windows (MSVC `/W4 /WX`, 0 warnings) and Linux WSL (GCC 13 `-Wall -Wextra -Werror`, 0 warnings)**:

1. **Adversarial Test Suite**: **49/49 suites** + **100% `--review`** checks pass (including new Suite 49 + `review_phase_4_7` by GPT-6.3 Astra).
2. **Stage 1 Bootstrap & Peak RSS**:
   - Cross-OS fixed point `SHA-256(jotc2) == SHA-256(jotc3)` matches identically between Windows and Linux for both `pe-exe` and `elf-exe` (static PIE `ET_DYN`).
   - Linux Peak RSS budgets preserved: `fft_radix4_f32 <= 768 KiB`, Stage 1 self-compile `<= 1,800 KiB`.
3. **Stage 0 / Stage 1 Parity**: Every new Phase 4.7A capability (`39..53`) and Phase 4.7B language feature works identically in Stage 0 and Stage 1.
4. **Repository Hygiene**: `scripts/check_hygiene.ps1` passes cleanly with zero stray processes or untracked artifacts.
