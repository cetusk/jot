# Phase 4.6 Specification: Security Hardening, Verifier Speed (10x–100x) & False-Rejection Elimination

Phase 4.6 hardens `jot`'s security boundary (host sandbox, standalone executables, proof cache, binary emitters, and Minimal TCBs), eliminates algorithmic verification bottlenecks in Stage 0 (`JOT-HYBRID/8`, `Allocator`, `jot verify --only`), and resolves all 9 real-application false rejections and Stage 0/1 parity gaps uncovered while building practical zero-libc applications (`app_sci_navier_stokes_2d`, `app_3d_viewer`, `app_tetris`).

**Core Invariant**: Zero-trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) MUST NEVER be weakened or relaxed to make code pass. Every performance optimization and false-rejection fix must be mathematically sound, and every security hardening must close the attack surface completely on both Windows and Linux.

---

## Execution Structure

Phase 4.6 is delivered in two synchronized implementation passes followed by an independent adversarial QA pass:

- **Phase 4.6A**: Verifier 10x–100x Speedup + 9 Real-App False Rejections + TCB Soundness Fixes (`H6`) + Stage 0/1 Parity.
- **Phase 4.6B**: Security & Sandbox Hardening (`C1`, `C2`, `H1–H5`, `M1–M5`) across Stage 0 runtime, proof cache, AOT emitters, and Stage 1 parity (`elf-exe` static PIE, `pe-exe` `.rdata` IAT / `NO_SEH`, guard pages, `DISPATCH_EXT_*` sync).
- **Phase 4.6 QA**: Independent adversarial Suite 48 + `--review` checks covering forgery attempts, sandbox escapes, TOCTOU, socket DoS, TCB edge cases, verifier performance budgets, and all 9 previously rejected patterns on both Windows MSVC and Linux GCC 13.

---

## Part A: Verifier 10x–100x Speedup, 9 False Rejections & TCB Soundness (`Phase 4.6A`)

### A1. Stage 0 `JOT-HYBRID/8` & `BvSolver` Speedup (`src/jot_sat.hpp`, `src/jot_hybrid_verify.hpp`)

Target: `jot verify examples/app_tetris.jots` drops from **426 s → <= 15 s** (ideally <= 5 s), `app_3d_viewer.jots` from **121 s → <= 8 s**, and `app_sci_navier_stokes_2d.jots` from **55 s → <= 5 s**, with identical soundness and zero missed counterexamples.

1. **`BvSolver::prove()` sparse mapping & COI slicing (`src/jot_sat.hpp`)**:
   - Check trivial structural `goal == kFalse` (and `goal == kTrue` if unassumed) **before** allocating `sat::Solver` or `node_var`.
   - Replace per-query `std::vector<int32_t> node_var(g.size(), -1)` ($O(|AIG|)$ per query $\Rightarrow O(K^2)$) with a reusable member vector + touched-node reset list (`O(|COI|)` per query).
   - **Sound Cone-of-Influence (COI) assumption slicing**: collect the AIG input-variable support of `property`; first prove `property` using only assumptions whose input support intersects the transitive connected component of `property`'s inputs. If UNSAT, `property` is mathematically guaranteed UNSAT under the full assumption set; if SAT (or unknown), fall back to proving under full `assumptions_`.
2. **Modular per-`@fn` `SymWalk` & sound Houdini fast-path (`src/jot_hybrid_verify.hpp`)**:
   - Verify each `@fn` modularly once with fresh symbolic parameters in its own fresh `BvSolver` (proving internal bounds/div/cap obligations under the `@fn`'s own contracts & literal region extents).
   - At `call.direct` sites inside callers, skip re-walking the callee body if the callee was already modularly discharged and its return value / side effects do not require caller-context propagation; only inline-walk into a callee when modular proof was incomplete (e.g., symbolic region extent passed from caller) or return constraints are needed to discharge a caller obligation.
   - **Sound Houdini fast-path**: for `wave.while` loops, try proving the body once with empty candidate invariants first; run the iterative Houdini refinement loop only if an obligation fails without loop invariants (proving with fewer assumptions strictly implies proving with more).
3. **Machine-level query deduplication & shared preconditions (`src/jot_hybrid_verify.hpp`)**:
   - Factor `preconditions()` once in `verify_hybrid()` instead of running it 3 times (once per tier).
   - Deduplicate `tier2_machine` spill-slot SAT queries by `(span_idx, disp, width, aligned_op)` and prove `fbase % 16 == 0` once per span (not per `call` instruction), using a fresh `BvSolver` per span.
   - Deduplicate `p24::tier2` cap mask and ctx store bound proofs per unique `(op)` / `(disp, width)`.
   - Pass a shared `ParseCache` to `IrInterp` in `p22::differential`, and when `M.trip < 0` (dimensionless standalone apps), test `kNs = {1}` instead of 18 identical dimension iterations.

### A2. Register Allocator & `jot verify --only` Speedup (`src/jot_wave_compiler.hpp`, `src/jot_main.cpp`)

Target: `jot verify examples/app_sci_navier_stokes_2d.jots --only <fn>` (which imports `lib/math.jots`) drops from **32–61 s → <= 1.0 s** (ideally <= 0.5 s).

1. **`Allocator` fast uncolorability & relief scoring (`src/jot_wave_compiler.hpp`)**:
   - Before invoking backtracking DSATUR (`color_all`), perform a `forbid`-aware feasibility pre-check so vertices/cliques with `popcount(regmask & ~forbid[v]) == 0` or clique size exceeding available registers fail immediately instead of exhausting 50,000 backtracking steps.
   - In `Allocator::relieve()`, eliminate `O(|cand|)` full `dce() + build()` rebuilds per round: compute lightweight live-pressure reduction scores (`range_len` / per-instruction live counts) and probe only top-K (e.g., `K <= 8`) candidates, preserving identical or better spill quality.
2. **Reachable-closure scoping in `cmd_verify_only` (`src/jot_main.cpp`)**:
   - When `--only <target>` is passed, validate the IR and compile/certify only `<target>` and its transitive callees (preserving full call-graph stack/depth/WCET soundness for `<target>`), skipping compilation of unreachable imported `@fn` bodies and skipping the 64-trial `.jotb` tamper loop for `--only`.
   - Phase 4.6R: an `@fn` target is compiled and certified with its transitive callees only, behind a stub entry under the unit's own `@axiom` / `@topology` / `@silicon`; its callers and the entry are not compiled and count in `skipped_fns`. Depth, stack, worker-purity and WCET limits are checked on the certified bytes. When the reduced unit does not pass, the real entry is compiled too, so every rejection comes from the unit as written. An entry target keeps everything the entry reaches.

### A3. 9 Real-Application False Rejections & Stage 0/1 Parity

Every fix below is strictly sound and keeps Stage 0 and Stage 1 aligned:

1. **3a — Three-operand `imul` (`0x69`/`0x6B`) & `movsxd` (`0x63`) `ctx` taint (`src/jot_hybrid_verify.hpp`)**:
   - Explicitly handle `0x69`/`0x6B` (`imul reg, rm, imm`) in both `s2::ctx_step` and `p24::ctx_holders` so overwriting `x.reg` does not preserve stale `ctx` taint from `x.reg` (only propagates from `x.rm` if not memory, or `escaped` if memory). Also handle `0x63` (`movsxd`) in `s2::ctx_step`.
2. **3b — Branch/loop/`local.buf`-compatible `ctx` tracking (`src/jot_hybrid_verify.hpp`)**:
   - Replace `p24::ctx_map`'s straight-line `passes_ctx` / `spill_slots` bailout with sound interprocedural CFG forward `must`/`may` tracking aligned with `s2::ctx_flow`, allowing cap-using helpers called inside `wave.if`/`wave.switch`, after loops, or alongside `local.buf` (`lea r, [rsp + off]` disjoint from spill slots).
3. **3c — Zero-iter `wave.while` support (`src/jot_hybrid_verify.hpp`)**:
   - Introduce `is_while_head(h)` (`h == "wave.while" || h.starts_with("wave.while ")`) across all 13 `wave.while` sites in `jot_hybrid_verify.hpp`, allowing 0 carried `iter(...)` variables when `yield_arity == 0 && results.empty()`, and counting them properly in `p22::tier3` step budgets.
4. **3d — `local.buf` passed to capability calls (`src/jot_hybrid_verify.hpp`)**:
   - Accept `local_mut<T, N>` bindings in `p24::ir_cap_ops` and resolve active-frame `local.buf` stack slices in `p22::Emu::host_call` (strictly bounded to the verified `local.buf` slice, never exposing saved registers or return addresses).
   - Phase 4.6R, run time (host, Stage 0 and Stage 1 executables): for a unit that uses `local.buf` the dispatcher also admits a buffer inside `[stack_lo, stack_hi)`: `stack_hi` is the address of the unit's return address, `stack_lo` the `rsp` of the gate's caller clamped to `[stack_hi - max_stack_bytes, stack_hi]` (the certified call-graph bound). Every other unit has the empty window `[0, 0)`.
5. **3e — Non-power-of-two structs with array/nested fields (`src/jot_hybrid_verify.hpp`)**:
   - In `p23::tier1_strides`, recursively enumerate all valid scalar leaf offsets (including nested structs and elements `0..K-1` of `array<Elem, K>`), and recognize `0x69`/`0x6B` `imul reg, rm, imm` alongside `lea`. Also fix `fill_region` to initialize full array fields beyond byte 8.
6. **3f — `call.direct` inside `wave.switch` binding order (`src/jot_hybrid_verify.hpp` / `src/jot_wave_compiler.hpp`)**:
   - Align `p22::tier1_dispatch` call-site comparison with `Lowerer::lower_branch`'s `wave.switch` arm ordering (e.g., canonical `wave.default` + `wave.case` traversal or multiset matching with exact per-site target verification).
7. **3g — Practical literal region element limit (`src/jot_hybrid_verify.hpp`)**:
   - Raise `kMaxLiteralElems` from `1 << 17` (`131,072`) to `1 << 22` (`4,194,304`, capped by safe total corpus memory budget e.g. 32 MiB) so practical framebuffers (`512x384 = 196,608` pixels) verify cleanly, and emit an accurate limit diagnostic if exceeded instead of `"is not evaluable"`.
8. **3h — Scope-aware diagnostic source attribution (`src/jot_main.cpp`)**:
   - In `note_ir_diagnostics` and `note_compile_error`, extract `@fn <name>` / `@wave` / `@axiom` scope before scanning directives, preferring the matching directive (and entry-file directives over imported libraries when unscoped), eliminating false `lib/strconv.jots:2` misattribution.
9. **3i — Stage 0 / Stage 1 `max_stack_bytes` & `proof.stack_bound` parity (`src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`, `stage1/parser.jots`, `stage1/emit_exe.jots`)**:
   - Keep **per-frame** `kSpillMaxFrame = 4096` strictly unchanged (preserves zero-`__chkstk` guard-page soundness).
   - Align whole-call-graph `kCallGraphMaxStack` and `kFnStackBoundMax` to **`16384` B** in **both** Stage 0 (`src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`) and Stage 1 (`stage1/emit_exe.jots`).
   - Teach Stage 1 (`stage1/parser.jots` + `stage1/emit_exe.jots`) to parse and enforce `abi.call_graph(max_depth=..., max_stack_bytes=...)` and per-`@fn` `proof.stack_bound(B)` identically to Stage 0.

### A4. TCB Soundness Edge-Case Fixes (`H6`)

1. **Stage 0 `parallel.race_write` `wave.while` wraparound (`src/jot_tcb.hpp`)**:
   - Only record `g.ge.insert(v)` / monotonicity across a `wave.while` increment when the loop condition proves the increment cannot wrap around `2^64` (e.g., `cmp.lt(v, bound)` with positive step `s` where `bound + s` cannot overflow or `v < bound` strictly bounds the pre-increment value).
2. **Stage 1 `JOT-S1-CERT/1` instruction-boundary bitmap bounds (`stage1/emit_exe.jots`)**:
   - Reject any verified code span with `end > 524288` (512 KiB bitmap capacity) instead of silently masking `(pos >> 6) & 8191`, preventing bitmap wraparound aliasing on crafted/oversized inputs.

---

## Part B: Security & Sandbox Hardening (`Phase 4.6B`)

### B1. Critical Security Fixes (`C1`, `C2`)

1. **C1 — Authenticated `.jot-cache` Proof Cache (`src/jot_cache.hpp`, `src/jot_main.cpp`)**:
   - Authenticate on-disk `.jcert` entries using a per-installation/per-user keyed HMAC-SHA256 (stored with restrictive file permissions or derived from an unforgeable secret key; if no valid key/MAC matches, treat as a cache miss and re-run full `JOT-HYBRID/8`!).
   - Never call `mint_mac()` on a `HybridReport` loaded from disk unless its keyed HMAC verified cleanly over the full serialized payload (including code hash, IR Merkle root, all 3 tier digests, and verifier schema version).
   - Use constant-time comparison with a `volatile` barrier (`ct_memeq`) and zeroize internal SHA-256 buffers (`buf_`, `w[64]`) in `Sha256::finish()`.
   - Replace `std::random_device` in `contract_key()` with OS CSPRNG (`BCryptGenRandom` on Windows, `getrandom`/`/dev/urandom` on Linux).
2. **C2 — Standalone `pe-exe` / `elf-exe` Optional Sandbox Policy & Safe FS/Net Primitives (`src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`, `src/jot_main.cpp`, `stage1/`)**:
   - Embed an optional read-only `ExePolicy` block inside `.rodata` (populated via `jot build --sandbox <root>`, `--net-loopback-only`, `--env-allow <VAR1,VAR2>`, `--max-parallel-threads <N>`). Default (when omitted) preserves backwards-compatible CLI behavior while still applying unconditional hygiene checks below.
   - **Unconditional hygiene in standalone runtime** (even without `--sandbox`):
     - Reject `*` and `?` wildcard characters in `kOpFsReaddir` path inputs before calling `FindFirstFileA`.
     - Open files with `O_CLOEXEC` on Linux; verify opened descriptors are regular files (`S_ISREG` / `FILE_TYPE_DISK`) for `fs_read`/`fs_write`/`fs_open` (blocking FIFOs, pipes, device nodes such as `CONIN$`, `CONOUT$`, `CLOCK$`, `COM0`..`COM9`, `LPT0`..`LPT9`, `NUL`, `AUX`, `PRN`, trailing dot/space tricks).
   - **When `--sandbox <root>` / `--net-loopback-only` / `--env-allow` is configured**:
     - Restrict FS paths beneath `<root>` (rejecting `..`, absolute escapes, and symlinks/reparse points).
     - When `--net-loopback-only` is active, reject connections to non-loopback destinations (blocking SSRF to `169.254.169.254`, RFC1918, external hosts).
     - When `--env-allow` is active, only return whitelisted environment variables from `kOpEnvGet`.

### B2. High-Severity Hardening (`H1–H5`)

1. **H1 — Host FS Sandbox Symlink/Rename TOCTOU Elimination (`src/jot_cap_io.hpp`)**:
   - Linux: traverse sandbox directories fd-relative using `openat` + `O_NOFOLLOW | O_CLOEXEC` (or `openat2` with `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS` when supported by kernel, with component-wise `openat(..., O_NOFOLLOW | O_DIRECTORY)` fallback); use `fchmod(fd, 0755)` instead of path-based `fs::permissions` in `kOpFsWriteExec`.
   - Windows: open with `FILE_FLAG_OPEN_REPARSE_POINT` (rejecting reparse points/symlinks), remove `FILE_SHARE_DELETE` from `kOpFsOpen`, verify `GetFileType(h) == FILE_TYPE_DISK`, and verify `GetFinalPathNameByHandleW` still resides strictly within the canonical sandbox root after opening.
   - Expand Windows reserved device-name blocklist to include `CONIN$`, `CONOUT$`, `CLOCK$`, `COM0`, `LPT0`, and strip trailing dots/spaces before checking.
2. **H2 — Non-Blocking Sockets & Total-Deadline DoS Defense (`src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`)**:
   - Set `O_NONBLOCK` / `FIONBIO` on all created and accepted sockets in both host and standalone runtimes.
   - Enforce a **total operation deadline** (not per-chunk reset — defeats slowloris) across `kOpNetSend`, `kOpNetRecv`, `kOpNetTcpAccept`, `kOpNetUdpSendTo`, `kOpNetUdpRecvFrom`.
   - Handle `POLLERR | POLLHUP | POLLNVAL` explicitly in `wait_sock` (never spin on dead sockets), charge partial transferred bytes to `io_bytes` even on timeout/error, and set `SO_EXCLUSIVEADDRUSE` on Windows listening sockets.
3. **H3 — Static PIE Linux ELF64 Executables (`src/jot_aot_emit.hpp`, `stage1/emit_exe.jots`)**:
   - Emit Linux `elf-exe` (both Stage 0 x86-64/ARM64 and Stage 1 x86-64) as **static PIE (`ET_DYN`, base `0`, zero relocations)** using RIP/PC-relative addressing so the Linux kernel applies full ASLR to every standalone `jot` binary.
4. **H4 — `cap.ffi_call` Aliasing, Alignment, Accounting & Reentrancy (`src/jot_cap_io.hpp`)**:
   - Validate pairwise non-overlap between all writable FFI buffer arguments and all other FFI buffer arguments.
   - Validate element alignment of every FFI buffer argument.
   - Charge FFI buffer bytes to `io_bytes` quota.
   - Guard against reentrant FFI calls into the `jot` runtime via `ActiveScope` reentrancy detection.
5. **H5 — `cap.parallel_for` Thread Policy, Watchdog & Leak-Free Cleanup (`src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`)**:
   - Add `CapPolicy::max_parallel_threads` (default bounded, e.g., `16` or hardware concurrency, configurable via CLI/API) and enforce it before dispatching workers.
   - Propagate `SupervisoryWatchdog` cancellation/deadline checks into `cap.parallel_for` worker loops.
   - On worker thread/stack creation failure in `jot_aot_exe_runtime.hpp`, immediately clean up all previously created handles and `mmap`/`VirtualAlloc` 8 MiB worker stacks without leaking.
   - Phase 4.6R: the persistent pool also stops and releases every worker the failing call had already started (exit flag, wake-up, wait for the thread, then its event and handle / stack) and restores `spawned`, before it returns `UINT64_MAX`.

### B3. Medium-Severity Binary, Handle & Cache Hardening (`M1–M5`)

1. **M3 — Binary Emitter Hardening (`src/jot_aot_emit.hpp`, `stage1/emit_exe.jots`)**:
   - Move PE32+ IAT thunks into read-only `.rdata` (or mark IAT section read-only via proper `DataDirectory[IMAGE_DIRECTORY_ENTRY_IAT]` so Windows loader protects it post-binding) and set `IMAGE_DLLCHARACTERISTICS_NO_SEH (0x0400)` in `DllCharacteristics` (Stage 0 + Stage 1).
   - Add `PT_GNU_RELRO` and `DF_BIND_NOW` (`DT_FLAGS` / `DT_FLAGS_1`) to emitted ELF `.so` libraries (Stage 0 + Stage 1).
   - Set PE DLL `SizeOfStackCommit` >= `0x10000` (64 KiB) to avoid premature guard traps.
   - Add a leading low `PROT_NONE` / `PAGE_NOACCESS` guard page (in addition to the trailing guard page) on dynamic arenas and standalone Linux `_start` provisioned regions.
2. **M4 — Generation-Tagged Handles & Page-Committed Arena Accounting (`src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`)**:
   - Encode generation bits in FD and Arena handles (e.g., `(gen << 16) | slot`, strictly non-zero and monotonically incremented on close/free) so closed handles cannot suffer ABA aliasing after slot reuse.
   - Charge arena memory quotas against actual page-committed bytes (using runtime OS page size where available) and cap per-arena VA reservation to a safe bound (e.g., `4 GiB`, matching `DynArena` spec, instead of 256 GiB).
3. **M5 — Atomic Cache Writes (`src/jot_cache.hpp`)**:
   - Write `.jot-cache` temp files using randomized unique names with `O_CREAT | O_EXCL | O_NOFOLLOW` (Linux) / `CREATE_NEW | FILE_FLAG_OPEN_REPARSE_POINT` (Windows) before atomic rename, and read via open fd (`fstat` + `read`) to eliminate TOCTOU.

---

## Acceptance & Verification Gates

All gates MUST pass on **both Windows (MSVC `/W4 /WX`, 0 warnings) and Linux WSL (GCC 13 `-Wall -Wextra -Werror`, 0 warnings)**:

1. **Adversarial Test Suite**: **48/48 suites** + **100% `--review`** checks pass (including new Suite 48 testing C1, C2, H1–H6, M1–M5, verifier speed budgets, and all 9 previously rejected patterns).
2. **Verifier Performance Budgets**:
   - `jot verify examples/app_tetris.jots`: **<= 15 s** (down from 426 s).
   - `jot verify examples/app_3d_viewer.jots`: **<= 8 s** (down from 121 s).
   - `jot verify examples/app_sci_navier_stokes_2d.jots --only ns_step`: **<= 1.5 s** (down from 32–61 s).
3. **Stage 1 Bootstrap & Peak RSS**:
   - Cross-OS fixed point `SHA-256(jotc2) == SHA-256(jotc3)` matches between Windows and Linux for both `pe-exe` and `elf-exe` (now static PIE `ET_DYN`!).
   - Linux Peak RSS budgets preserved: `fft_radix4_f32 <= 768 KiB`, Stage 1 self-compile `<= 1,800 KiB`.
   - `readelf -h` confirms `Type: DYN (Position-Independent Executable file)` on Linux `elf-exe` from both Stage 0 and Stage 1.
4. **Repository Hygiene**: `scripts/check_hygiene.ps1` passes cleanly with zero untracked artifacts or `bin/` binaries.
