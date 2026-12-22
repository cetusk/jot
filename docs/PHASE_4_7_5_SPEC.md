# Phase 4.7.5 Specification: Whole-Codebase Audit, Soundness/Security Brush-Up & RSS Recovery

Phase 4.7.5 consolidates and hardens the entire `jot` toolchain (Stage 0, Stage 1, Runtime, Replay, `lib/`, Docs, Scripts, and CI) based on a 4-way whole-codebase audit performed after Phases 4.5–4.7 and before Phase 4.8.

**Core Invariant**: Zero-Trust Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) MUST ONLY become stricter or more complete — never weakened.

---

## Execution Structure

- **Phase 4.7.5A**: Critical & High Soundness, Security, Replay, Verifier Speed (`app_realtime_physics_sim` 4–5 min -> <= 10 s), and Stage 1 Linux Peak RSS Recovery (`fft_radix4_f32` 724 KiB -> <= 620 KiB, self-compile 1,708 KiB -> <= 1,620 KiB).
- **Phase 4.7.5B**: `lib/` Bug Fixes, Medium Cross-Backend/Runtime Polish, Code Deduplication (`jot_main.cpp` split, shared CSPRNG/atomic writer/region parser), Docs/Skills/Scripts/CI Sync.
- **Phase 4.7.5 QA**: Independent QA & Regression Suite 50 (`review_phase_4_7_5`) by GPT-6.3 Astra on Dual-OS (Windows MSVC `/W4 /WX` & Linux GCC 13 `-Wall -Wextra -Werror`, 0 warnings).

---

## Part A: Critical/High Soundness, Security, Replay, Speed & Stage 1 RSS (`Phase 4.7.5A`)

### A1. Stage 0 Verifier Soundness & Performance (`src/jot_hybrid_verify.hpp`, `src/jot_tcb.hpp`, `src/jot_sat.hpp`, `src/jot_inline.hpp`)
1. **[Critical] `SymWalk::block` standalone `-> void` `call.direct`** (`src/jot_hybrid_verify.hpp:17389-17393`):
   - Replace `parse_def(h)` with `call_or_def(h)`; guard `put(...)` when `d.lhs.empty()` and skip pushing a `Deferred` return value for void calls (`18117-18121`) so non-inlined `-> void` `@fn` bodies always receive full Tier 2 SAT verification.
2. **[Critical] `SymWalk` enum region verification** (`src/jot_hybrid_verify.hpp:17384-17393, 18093-18100`):
   - Verify `enum.store(R, %i, Variant, %v)` in `SymWalk::block` (`access(..., true)`) and `enum.tag`/`enum.payload` in `SymWalk::def` (`access(..., false)` + typed fresh value).
3. **[High] `check_scalar_guards` vector/typed stores & block scoping** (`src/jot_tcb.hpp:1817-1894`):
   - Match `store.scalar(`, `store.scalar<`, `store.vec<`, `store.vec_nt<`, and `store.masked<` (extracting lane count `<N>` for vector stores).
   - Scope `compared`/`plus`/`konst`/`vtype` per block (never leaking across `wave.if`/`wave.else` siblings) and pass scoped `SsaTypes` into `ssa_binds`.
4. **[High] `app_realtime_physics_sim.jots` 4–5 min -> <= 10 s verification speedup** (`src/jot_hybrid_verify.hpp:13112-13148, 15296-15309, 20114-20121, 21014-21018`):
   - Collapse `kNs` to `{1}` when `M.const_extents()` (`M.trip < 0`) in `p23::differential` and `p23::tier3 (b)` (matching `p22::differential`).
   - Scale `corpus_reps` by `max(max_elems / kCorpusElems, total_literal_bytes / 32768)` and cap cumulative differential step work once minimum coverage floor across all host classes is met.
   - Cache `wave.cond`, `wave.return`, `call.direct`, and `cap.*` via `call_of(s)` (`ParseCache`) in `IrInterp::block`.
5. **[Medium/Low] Verifier & Inliner precision fixes**:
   - `src/jot_tcb.hpp:3520-3529` & `src/jot_hybrid_verify.hpp:8025-8037`: enforce static byte-size check when `cap.parallel_for` passes a symbolic caller region to a literal-extent worker.
   - `src/jot_inline.hpp:165, 221`: add `|| nx == '='` and `"align"` keyword guard so parameter named `align` cannot rewrite `align=32`.
   - `src/jot_hybrid_verify.hpp:16880-16886` & `src/jot_sat.hpp:719-727, 831-844`: prioritize `affine_bound` over `dominating_guard` for `wave.for` IVs; filter counterexample output to COI of the failed property even on fallback.

### A2. Runtime, Security, Replay & Cache Critical/High Fixes (`src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`, `src/jot_cache.hpp`, `src/jot_main.cpp`, `src/jot_aot_emit.hpp`)
1. **[Critical] `JOT-TRACE/1` (`--replay`) `parallel_for` + `local.buf` & divergence handling** (`src/jot_cap_io.hpp:1863-1871`):
   - Pass `caller_rsp` from `dispatch()` into `replay_one()` and onward to `dispatch_live()`.
   - Return `fail(c, "cap.replay_divergence")` immediately when `r != e.ret`.
   - Record effective thread count / `hw_concurrency` in `JOT-TRACE/1` so `threads == 0` replays deterministically across machines.
2. **[Critical] `JOT-TRACE/1` `trace_buffer()` / `replay_one()` bounds, FFI & failed-call fixes** (`src/jot_cap_io.hpp:1794-1840, 1888-1890, 1943-1946`):
   - Skip `e.writes` snapshot when `c->telemetry.failures != failures` or `r == kNetTimeout`.
   - Use `slice_in_bounds` in `trace_buffer()` and `replay_one()` (`kOpStdioWriteAt` `u64` overflow protection).
   - For `kOpFfiCall`, record `Scalar` arguments in `trace_scalars()` (consulting `c.policy->ffi_table`), validate `len > 0 && len <= (1ULL << 32)` before `memcpy` (preventing `memcpy(nullptr, ..., 0)` UB), and validate `q.len_idx`.
   - Clamp variable-length read snapshots (`stdio_read`, `fs_read`, `fs_fd_read*`, `args_copy`, `env_get`, `fs_readdir`, `net_recv*`, `net_udp_recv_from`, `net_resolve`) to actual written bytes instead of full `out_cap`.
3. **[Critical] Standalone Linux `fail` fabricated `EPERM` & clobbered `-errno`** (`src/jot_aot_exe_runtime.hpp:2690-2703, 4057, 4072, 5081-5083, 5180, 5490-5512, 5814-5840`):
   - Never pass sentinel `-1` in `rax` to `fail`; use explicit `fail_as(kErrSandboxDenied)` / `fail_as(kErrIoError)` with `rax = 0`.
   - Preserve `rax` (`-errno` / negated `SO_ERROR`) across `sys_close(rbp)` in `walk_parent` and `close_sock()` in `kOpNetTcpConnect`.
4. **[High] Generation-tagged socket handles (eliminate ABA reuse)** (`src/jot_cap_io.hpp:372`, `src/jot_aot_exe_runtime.hpp:306` + Stage 1 sync):
   - Host: add `uint64_t gen = 1;` to `CapResources::Sock` and issue `cap_handle(gen, slot)` across all socket ops (`net_tcp_listen`/`accept`/`connect`/`udp_bind`/`net_poll`/`net_close`).
   - Standalone: pack `u32 kind | u32 closes` into `socks[i][1]` (zero `ExtState` growth!) and use `tagged_slot` / `tagged_handle` consistently.
   - *(Note: update the 1 raw-socket pin at `tests/jot_adversarial_tests.cpp:15005` if needed, documenting the exact line for Astra.)*
5. **[High] Standalone Windows `kOpNetUdpBind` `SO_EXCLUSIVEADDRUSE`** (`src/jot_aot_exe_runtime.hpp:2552-2562`):
   - Apply `SO_EXCLUSIVEADDRUSE` to both TCP and UDP listening/bound sockets on Windows (matching host `jot_cap_io.hpp:1396-1400`).
6. **[High] `cap.last_error()` parity across Host / Standalone Win / Standalone Linux** (`src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`):
   - Restrict `UINT64_MAX - 1` -> `kErrTimeout` mapping ONLY to `{kOpNetRecv, kOpNetRecvAt, kOpNetUdpRecvFrom, kOpTtyReadKey}` (never `parallel_for` / `ffi_call`).
   - Preserve `SO_ERROR` / `ETIMEDOUT` after `close_sock` in host `kOpNetTcpConnect` & `kOpNetSend`.
   - Use explicit `fail_as(...)` across standalone `net_resolve`, `addr_check`, `fs_truncate`, `arena_read/write`, `args_copy`, `env_get`, `ffi_call`, and map `NTSTATUS` in Windows `--sandbox` `nt_open` / `fs_rename` so sandboxed Windows file ops report accurate `NotFound`/`AccessDenied`/`AlreadyExists`/`SandboxDenied`.
7. **[High] `run_fault::Guard` thread-safety, nesting & signal hygiene** (`src/jot_main.cpp:3836-3936`):
   - Guard against concurrent/nested `Guard`, disarm before mutating globals, format the actual faulting `rip - g_base` hex offset, only restore/re-raise `on_signal` cleanly without dropping unrelated handlers, and avoid unsafe calls on `EXCEPTION_STACK_OVERFLOW`.
8. **[High] `jot_cache.hpp` Windows cache-key TOCTOU & `FlushFileBuffers`** (`src/jot_cache.hpp:645-668, 729-768`):
   - Open Windows cache key with `CreateFileW(..., FILE_FLAG_OPEN_REPARSE_POINT)` first and inspect ACL via `GetSecurityInfo(h, ...)` on the open handle; call `FlushFileBuffers(h)` in `write_new()`; on Linux verify parent dir ownership/mode and support `rename` fallback when hard links are unsupported (e.g. drvfs).

### A3. Stage 1 TCB Parity Fixes & Massive Linux Peak RSS Recovery (`stage1/`)
1. **[High] `JOT-S1-CERT/1` `used_caps` over-reporting fix** (`stage1/emit_exe.jots:1153-1155`):
   - Change `bit.or(%t35, %need_)` to `bit.or(%t35, %t24)` (`need & granted_caps`), matching Stage 0 `src/jot_tcb.hpp:6224`.
2. **[High] `JOT-S1-CERT/1` calling-function guard-page check (`frame + 8 <= 4096`)** (`stage1/emit_exe.jots:1553, 1748-1788`):
   - Reject any calling function (`has_calls` / `depth > 0`) with `frame > 4088`, matching Stage 0 `src/jot_tcb.hpp:6354`.
3. **[High] Stage 1 dominating-guard parity** (`stage1/codegen_x64.jots:1346-1370, 6119-6149, 7438-7748`):
   - Check `load.vec` / `store.vec` with lane counts, stop accepting swapped `cmp.gt(L, %i)` as a bounds guard, add `cmp.lt(..., 65535)` defensive guard in `node_bound`, scope `cmp_with`, and check inlined callees whose callee extent was symbolic.
4. **[Medium] Stage 1 `--diag` off-by-one & unused table** (`stage1/emit_exe.jots:2170`, `stage1/parser.jots:4`):
   - Remove erroneous `isub(%t78, 1)` on 0-based `parallel_worker` index; remove unused `FIELD_AT`.
5. **[P0 RSS Recovery] Reclaim 100–200+ KiB of Linux Peak RSS**:
   - Bound `cert_graph` (`stage1/emit_exe.jots:1795`) and `cert_wcet` (`2584`) to `max_fn` instead of `2048` (reclaims **~80–84 KiB** on `fft_radix4_f32` and **~40 KiB** on self-compile; 100% TCB-equivalent!).
   - Guard cold-page writes in `Work` and `Out` (`ONI` under `--only`, `cert_latch`/`local_window`, `fn_begin` when no `@fn`s, `Work[2064]` under `--diag`, `cursor_loop` bounded by node count, `cg_emit` label clear) — reclaims **~32 KiB** on `fft`.
   - Compress `DISPATCH_EXT_WIN` & `DISPATCH_EXT_LINUX` in `.rodata` (LZ77/RLE-zero decoded directly in `emit_blob`) and skip redundant `inl_close` copies for straight-line leaf `@fn`s — reclaims **~20–50+ KiB**!
   - **Target Linux Peak RSS**: `fft_radix4_f32 <= 620 KiB` (was 724 KiB; budget 768 KiB), self-compile `<= 1,620 KiB` (was 1,708 KiB; budget 1,800 KiB).

---

## Part B: `lib/` Fixes, Medium Parity, Refactoring & Docs/CI Polish (`Phase 4.7.5B`)

### B1. Standard Library (`lib/*.jots`) Bug Fixes & Dead-Code Removal
1. `lib/bytes.jots:59-95` (`bytes_find_sub`): return `0` cleanly when `M == 0` (fixes `N=0, M=0` returning `UINT64_MAX`); remove redundant `bit.xor`+`bit.or` at `206-251`.
2. `lib/json.jots:467, 632, 638, 737, 743`: prevent depth underflow on unmatched `}`/`]` when `%dep == 0`; check `%st != 0` and pass `%tc = min(to, N)`.
3. `lib/spatial.jots:1-40, 97-118`: guard `g == 0` underflow and portable `NaN` clamping (`cmp.lt` / `select` instead of relying on x86 `maxss` operand order); bound prefix-sum loop to `%cells`.
4. `lib/strconv.jots:11-12, 79, 293`: remove unused `imul`/`isub` dead ops in `strconv_ndigits_u64` and stale `iadd(..., 0)` workarounds; handle `NaN`/`Inf` cleanly even if `digits > 9`.
5. `lib/ecs.jots:98`: widen tight `proof.stack_bound(64)` on `ecs_spawn` to `128`.

### B2. Medium Cross-Backend, Runtime & CLI Polish
1. **ARM64 & PTX parity**:
   - `src/jot_arm64_tcb.hpp:153,160,1934,2240`: align cumulative `max_stack_bytes` cap to `16384` (keeping single-frame `kArm64MaxFrameBytes = 4096`), matching x86-64.
   - `src/jot_ptx_tcb.hpp:2695-2707`: support `req region.disjoint_all(...)` in `ptx_policy_for_unit`.
2. **Runtime & CLI medium fixes**:
   - `src/jot_aot_exe_runtime.hpp:4487-4521, 4658-4665` & `src/jot_cap_io.hpp:1694`: case-insensitive DNS QNAME echo compare, `/etc/resolv.conf` leading whitespace & `#comment` handling, skip UDP DNS when `max == 0`, consistent case-insensitive `"localhost"` / `"localhost."` loopback matching.
   - `src/jot_aot_emit.hpp:2664, 2733-2779`: fix `decode_jotmap` signed left-shift UB (`sh == 63`), reject `nf/nfn >= 65536` and `pc`/`line` overflow instead of truncating, and emit row on every function-span start.
   - `src/jot_main.cpp:10851-10872`: stop stripping `--json` / `--no-cache` / `--cache-*` when they appear as values of `--arg` / `--env` / `--file`.
   - `src/jot_cap_sys.hpp:91-95, 116-118`: clamp pre-1970 timestamps in `wall_ns()` (also standalone), roll back console input mode on partial `TtyState::raw()` failure, preserve `GetLastError()` across `SetFilePointerEx` in `kOpFsTruncate` (`jot_cap_io.hpp:1628`), and preserve `errno` across `closedir` in `SandboxFs::list()` (`jot_cap_fs.hpp:333`).
   - `src/jot_main.cpp:3332-3353`: replace `splitmix64` temp naming with shared `os_random` + `O_EXCL|O_NOFOLLOW` atomic writer, and include `.jotmap` in `paths_alias`.
3. **Code Consolidation & Build-Time Cleanup**:
   - Extract `cmd_bench` / `cmd_bench_gpu` out of `src/jot_main.cpp` (10,927 -> ~4,000 lines) into `src/jot_bench.hpp` (or `.cpp` built by `build.ps1` / `build_linux.sh`) for cleaner maintenance and faster incremental rebuilds.
   - Unify `os_random` (`jot_crypto.hpp` / `jot_cap_sys.hpp`), `filetime_to_unix_ns` (`jot_cap_fs.hpp` / `jot_cap_sys.hpp`), and `parse_fn_regions` (`jot_tcb.hpp`).
   - Reuse `M.tcb_contract` in `hv::preconditions()` (avoid double `verify_ir`), remove redundant `BvSolver` on constant `offset % 64 == 0` in `p23::tier2`.

### B3. Documentation, Skills, Scripts & CI Synchronization
1. Update `README.md` to Phase 4.7 (49/49 -> 50/50 suites, static PIE, sandbox, `--explain`, `--record/--replay`, links to `PHASE_4_6_SPEC.md` & `PHASE_4_7_SPEC.md`, remove `将来はセルフホスティング`).
2. Fix inaccuracies in `skills/jot/SKILL.md` (`lib/bytes`, `lib/json`, `lib/math` ULP note, `lib/sort` `bsearch_u64`), `stage1/README.md` (`1..54`, `4096` segments, `12` params, `ERROR 7`, updated RSS), and `AGENTS.md` (add `stdlib/`, `--explain`, `--record/--replay`, `--sandbox`).
3. Mark `docs/ARCHITECTURE.md` (v0.3) and `docs/PROTOCOL_SPEC.md` (v0.3) explicitly as historical early-design snapshots pointing to current phase specs & `skills/jot/SKILL.md`.
4. Clean up scripts & CI:
   - Remove hardcoded `/home/keiichi/.local/bin/colab` from `scripts/check_hygiene.ps1` and `scripts/safe_colab.sh`; add `-SkipWsl` to `scripts/check_hygiene.ps1`.
   - Extend `scripts/bootstrap_stage1.ps1` and `scripts/bootstrap_stage1.sh` to verify Stage 1 builds of `app_tetris`, `app_3d_viewer`, and `app_sci_navier_stokes_2d`, plus `--diag` and `ET_DYN` PIE check.
   - Add `--suite <N>` filtering to `tests/jot_adversarial_tests.cpp` and add a scheduled/dispatchable `--review` job (plus promoting fast Phase 4.6/4.7 security/guard/explain checks) to `.github/workflows/ci.yml`.

---

## Acceptance Gates

- **Dual-OS Zero Warnings**: Windows MSVC (`/W4 /WX`, 0 warnings) & Linux GCC 13 (`-Wall -Wextra -Werror`, 0 warnings).
- **Tests**: **50/50 suites** + **100% `--review`** PASS on both OSes (including Astra's new Suite 50 covering all 4.7.5A + 4.7.5B fixes).
- **Verifier Speed**: `jot verify examples/app_realtime_physics_sim.jots --no-cache` **<= 10 s** (down from 4–5 min!).
- **Stage 1 Bootstrap & Peak RSS**: Cross-OS `SHA-256(jotc2) == SHA-256(jotc3)` match; Linux Peak RSS `fft_radix4_f32 <= 620 KiB` (budget 768), self-compile `<= 1,620 KiB` (budget 1,800).
- **Hygiene**: `scripts/check_hygiene.ps1` PASS cleanly.
