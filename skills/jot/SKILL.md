---
name: jot
description: Author, verify, optimize, and debug .jots programs, L0-L3 contracts, @import libraries, hard real-time WCET kernels, GPU PTX kernels, and Stage 1 compiler modules in jot.
---

# jot Language & Verification Reference

`jot` is a canonical, zero-ambiguity SSA synthesis protocol (`.jots` text ⇄ `.jotb` binary graph bijection) structured into four explicit layers:

- **L0 `@axiom`**: Mathematical signature, floating-point mode (`strict_ieee` / `bounded_reassoc`), region disjointness, alignment, size, `proof.zero_alloc()`, `proof.wcet_cycles(N)`, and `ensures` contracts.
- **L1 `@topology`**: Cache residency, contiguous layout, P-core pinning, or GPU launch geometry (`gpu.block`, `gpu.grid`, `gpu.shared`).
- **L2 `@wave`**: Explicit SSA computation (`wave.for`, `wave.while`, `wave.if`/`wave.else`, `wave.switch`, checked divisions, SIMD vectors, capability calls) with inline `proof.terminates` and `proof.affine_bounds` / `proof.bounds` witnesses.
- **L3 `@silicon[target]`**: Target ISA (`x86_64.avx2_golden_cove` or `nvidia.ptx_sm75`), register/ABI contract, spill frame, acyclic call graph bounds, `uop.lower(wave_ssa)`, and `proof.hazard_free(...)`.

The compiler is untrusted: every emitted binary is independently re-verified from its raw machine-code bytes by a Minimal TCB (`JOT-CERT/6`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) and, on Stage 0, the 3-tier hybrid verifier (`JOT-HYBRID/8`).

## CLI Workflow

| Task | Command |
|---|---|
| Canonical format | `jot fmt file.jots` |
| Focused single-function check | `jot verify file.jots --only <fn_name> [--json]` (`schema: jot.verify.only/1`) |
| Full CPU verify (IR + TCB + Hybrid) | `jot verify file.jots [--no-cache] [--json]` |
| Cross-ISA ARM64 / GPU PTX verify | `jot verify file.jots --arch arm64` / `jot verify file.jots --arch ptx` |
| Stage 1 self-hosted verify | `jotc file.jots --verify [--only <fn_name>] [--diag]` (`--diag`: `ERROR 8 (certifier:<reason> pc=0x.. fn=N) file:line`) |
| Human-View audit projection | `jot view file.jots [--arch x86_64\|arm64\|both\|ptx] [--markdown\|--json]` |
| Why it verified (proof witnesses, WCET per loop / callee, inliner log) | `jot view file.jots --explain [--json]` (`schema: jot.explain/1`) |
| Supervised capability run | `jot run file.jots --allow <caps> [--timeout-ms N] [--json]` |
| Deterministic record / replay | `jot run file.jots ... --record t.jotlog`, then `jot run --replay t.jotlog [file.jots]` (`JOT-TRACE/1`; exit 8 when the replay diverges) |
| PC-to-line sidecar | `jot build file.jots ... --emit-map` writes `<out>.jotmap` (`JOT-MAP/1`, outside the image) |
| Standalone AOT build (zero linker) | `jot build file.jots --format pe-exe\|elf-exe\|dll\|elf-so\|elf-obj\|coff\|ptx -o out` |
| Confine a standalone executable (`ExePolicy` in `.rodata`) | `jot build file.jots --format pe-exe\|elf-exe --sandbox <root> --net-loopback-only --env-allow A,B --max-parallel-threads N -o out` |
| Stage 1 standalone build | `jotc file.jots out pe-exe\|elf-exe\|dll\|elf-so` |

## Directive Order & Verified Module Skeleton

Top-level directives appear in canonical order: `@import` → `@module` → `@unit` → `@cap.grant` → `@type` → `@const` → `@fn` → `@axiom` → `@topology` → `@wave` → `@silicon`.

```jots
@module sample_mod
@unit sample_scale
@cap.grant(none)
@fn add_one(x:u64) -> u64 {
  proof.stack_bound(64)
  %r:u64 = iadd(x, 1)
  wave.return(%r)
}
@axiom spec(N:u64, In:region<u64,N>, Out:region_mut<u64,N>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: In -> Out, oracle: spec(0,In,Out) == 0)
  req region.disjoint(In, Out)
  req proof.align(In, 8)
  req proof.align(Out, 8)
  req proof.size(N <= 65536)
  req proof.zero_alloc()
  req proof.wcet_cycles(2000000)
  ensures writes(Out)
}
@topology topo(N, In, Out) {
  tier.residency(In, l2_stream)
  tier.residency(Out, l2_stream)
  layout.synthesize(In, contiguous<align=8>)
  layout.synthesize(Out, contiguous<align=8>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(N, In, Out) verifies_algebraic(spec) {
  %z:u64 = const.u64(0)
  wave.for %i = 0 to N step 1 unroll(1) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:u64 = load.scalar<u64>(In, %i)
    %w:u64 = call.direct(add_one, %v)
    store.scalar(Out, %i, %w)
  }
  wave.return(%z)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(N=>rcx, In=>rdx, Out=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
```

## Core `.jots` Syntax & Contract Rules

- **Explicit SSA & types**: Every value is `%name:Type = op(...)`. Built-in types: `bool`, `i8..i64`, `u8..u64`, `f32`, `f64`, `v<8,f32>`, `v<4,f64>`, `v<8,i32|u32>`, `v<4,i64|u64>`, `mask<8>`, `mask<4>`, `region<T,N>`, `region_mut<T,N>`, `local_mut<T,N>`.
- **Explicit casts only**: `cast.sext<T>`, `cast.zext<T>`, `cast.trunc<T>`, `cast.u64_to_f64`, `cast.i64_to_f64`, `cast.i32_to_f32`, `cast.u32_to_f32`, `cast.f64_to_u64_trunc`, `cast.f64_to_i64_trunc`, `cast.f32_to_i32_trunc`, `cast.f32_to_f64`, `cast.f64_to_f32`, `cast.bitcast_f32_to_u32`, `cast.bitcast_u32_to_f32`, `cast.bitcast_f64_to_u64`, `cast.bitcast_u64_to_f64`, `cast.v8f32_to_v8i32_trunc`, `cast.v8i32_to_v8f32`.
- **Loops & termination**:
  - `wave.for %i = lo to hi step S [unroll(U)] [iter(%acc = %init) -> (%out)]` requires leading `proof.terminates(steps = ...)` and `proof.affine_bounds(...)` for indexed accesses.
  - `wave.while iter(...) -> (...)` requires leading `proof.terminates(max_steps = K)` (`K` from 1 to `2^40`, a `u64` parameter, or a parameter `+` / `*` a constant), `wave.cond(%go)`, and `wave.yield(...)`.
- **Bounds of indices (`%i < Len`)**: write `proof.bounds(%i < Len)`, or let one of these guards prove it (no statement needed):
  - the then-block of `wave.if (%c)` and the body behind `wave.cond(%c)`, with `%c:bool = cmp.lt(%i, Len)`;
  - `%j:u64 = select.scalar(%c, %i, %fallback)` with `%fallback < Len`; `%j:u64 = bit.and(%i, MASK)` with a literal `MASK < Len`.

  Only the unsigned `cmp.lt` of exactly that value counts. A `wave.else` block, code behind the block, and `%i + 1` get nothing from it.
- **Checked integer division**: Always use `udiv.checked`, `urem.checked`, `sdiv.checked`, `srem.checked` (unguarded `div`/`idiv` is rejected by TCB as `hazard.div_trap`).
- **Regions, aliasing, and standalone entries**:
  - Every region pair where at least one is `region_mut` requires `req region.disjoint(A, B)`; `req region.disjoint_all(A, B, C, ...)` states every pair of two or more different regions.
  - `call.direct` takes a region of literal length `L` for a parameter of literal length `M <= L` (same element type; `region_mut` also for `region`, never the reverse).
  - Every written `region_mut` must be listed in `ensures writes(...)`.
  - Standalone `pe-exe`/`elf-exe` entries (up to 12 params via `KernelCtxExt`) must self-provision all regions via constant length or `req arena.reserve_va(R, max_bytes = M, align = A)` paired with `req proof.size(N <= ...)`.
- **Structs & fixed arrays** (explicit byte offsets, no space after comma in `array<T,K>`):
  ```jots
  @type struct Kin {
    field pos:array<f64,3> @offset(0)
    field vel:array<f64,3> @offset(24)
    layout size=48 align=8
  }
  ```
  Access fields and array elements via `struct.load_field`, `struct.store_field`, `struct.load_elem`, `struct.store_elem` (nested paths supported; dynamic indices work up to `array<T,4096>`, cost one address computation, and need `proof.bounds` or a guard).
- **Static byte tables & local stack buffers**:
  - `@const bytes Msg = utf8("hello\n")` with `const.len(Msg)` / bounds-safe `const.load<T>(Msg, %i)`.
  - A table of `K` bytes is a read-only `region<u8, K>` argument: `cap.stdio_write(Msg, 6)`, `cap.fs_open(PATH, 10, 0)`, `cap.net_send(%s, HDR, 32)`, `call.direct(helper, Msg, %n)` for `region<u8, M>` with `M <= K`, and `In` of `cap.parallel_for`. Passing it to a `region_mut` or to a buffer that an operation writes is rejected (`ir.const_mutable`).
  - `%buf:local_mut<u64,N> = local.buf<u64,N>()` requires `abi.spill_frame(auto, ...)` and frame `<= 4096 B` (call graph `<= 16384 B`); local pointers cannot escape to external regions or return values. A `local.buf` (or a slice handed down to an `@fn`) may be a `cap.*` buffer when its length is a constant inside it.
- **Cross-function `@fn` inlining (Stage 0 & Stage 1)**:
  - Leaf pure `@fn` helpers (`<= 24` statements, `<= 8` scalar/region args, single exit, no `cap.*`/`local.buf`/`wave.while`/`wave.switch`/SIMD args/parallel worker; `const.load` and `struct.load_field` are fine) inline automatically at `call.direct` sites up to 32 sites and 512 caller statements (including materialized integer literals) while preserving all `FunctionSpan` definitions for TCB verification.
- **Capabilities & hard real-time (`@cap.grant(...)`)**:
  - Grants: `none`, `stdio`, `fs_read`, `fs_write`, `clock`, `args`, `watchdog`, `env`, `alloc`, `net`, `parallel`, `ffi`, `random`, `tty`.
  - Every `cap.*` operation returns a `u64`; failure is `18446744073709551615` (`2^64 - 1`).
  - `cap.last_error()` (any I/O grant) returns `(kind << 32) | os_errno` of the last operation and does not clear it; a success resets it to 0 (`2^64 - 2` timeouts report kind 10). Kinds: 1 PermissionDenied, 2 BadContext, 3 QuotaExceeded, 4 BufferBounds, 5 SandboxDenied, 6 BadHandle, 7 NotFound, 8 AccessDenied, 9 AlreadyExists, 10 Timeout, 11 IoError, 12 WatchdogTripped, 13 FfiDenied, 14 InvalidArg. Forbidden under `proof.zero_alloc()` and `proof.wcet_cycles(N)`.
  - Offset slices `cap.stdio_write_at(Buf, %off, %len)`, `fs_fd_read_at(%fd, Buf, %off, %cap)`, `fs_fd_write_at(%fd, Buf, %off, %len)`, `net_send_at(%sock, Buf, %off, %len)`, `net_recv_at(%sock, Buf, %off, %cap, %timeout_ms)` work on the bytes `[off, off + len)` of `Buf` without a copy. The verifier needs `off + len <= |Buf|` for constants and loop counters; any other run-time offset or length needs `Buf` sized by a capacity parameter (`region_mut<u8, Cap>`), where the gate checks it.
  - `random`: `cap.random_bytes(Out, %len)` (operating-system CSPRNG). `clock`: `cap.clock_wall_ns()` (Unix epoch, not monotonic). `fs_write`: `cap.fs_sync(%fd)`, `cap.fs_truncate(%fd, %new_len)`, `cap.fs_rename(Old, %old_len, New, %new_len)` (atomic replace: write a temporary file, `fs_sync`, `fs_close`, `fs_rename`).
  - `net`: `cap.net_poll(Socks, %count, Events, %timeout_ms)` with at most 64 `(handle, mask)` pairs of `u64` in `Socks` and one `u64` per socket in `Events` (1 read, 2 write, 4 error, 8 hang-up); `cap.net_resolve(Host, %host_len, OutIps, %max_ips)` (IPv4 as host-order `u64`; loopback-only policies resolve `localhost` and `127.0.0.1` only).
  - `tty`: `cap.tty_mode(1)` raw keys and VT output, `cap.tty_mode(0)` restore (also done at exit; both return 0 when stdin is no terminal), `cap.tty_read_key(%timeout_ms)` one byte or `2^64 - 2` on timeout, `cap.tty_size(Out)` columns and rows (80 x 24 without a terminal).
  - Standalone programs stop at 16,777,216 capability operations, 256 MiB of I/O and 512 MiB of arenas; `jot build` and `jotc` take `--max-io-ops <N>`, `--max-io-mb <M>`, `--max-alloc-mb <M>` (`0` = unlimited).
  - `proof.zero_alloc()` permits only `none`, `clock`, `watchdog`.
  - `proof.wcet_cycles(N)` rejects unbounded loops and blocking ops (`cap.sleep_ns`, I/O, `net`, `parallel`, `random`, `tty`, `cap.clock_wall_ns`); only `cap.clock_ns` is bounded.
  - `cap.parallel_for(worker, count, threads, In, Out, extra)` uses a persistent worker pool on host & standalone PE/ELF; workers have signature `(begin:u64, end:u64, In:region<T,N>, Out:region_mut<U,M>, extra:u64) -> u64` and are statically checked against out-of-slice writes (`parallel.race_write`). An `@fn` may call it, too: `In` and `Out` are then parameters of that `@fn` with literal lengths, and every call path from the `@wave` must hand it two regions the `@axiom` declares disjoint.
- **GPU PTX units (`@silicon[nvidia.ptx_sm75]`)**:
  - Must be `@cap.grant(none)`, specify `gpu.block(bx, by, bz)` and `gpu.grid(...)` in `@topology`, declare shared tiles via `gpu.shared(Name, T, Count)`, keep `gpu.barrier()` CTA-uniform, and keep shared accesses 1-way bank-conflict-free (`gpu.max_regs(R)` in `@silicon`).

## Real TCB / Verifier Diagnostics Reference

| Code | Trigger & Resolution |
|---|---|
| `abi.undeclared_reg` | Machine code touches a register outside `abi.reg_graph`; declare it in `clobber(...)` / `save(...)` or enable `abi.spill_frame(auto, max_scratch=K)`. |
| `abi.call_graph` / `abi.fn_span_mismatch` | `@module` with `@fn` requires `abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true)` and `proof.stack_bound(B)` on every `@fn` (`D <= 16`, `S, B <= 16384`, every single frame `<= 4096`). Both stages check their own frames against `B` and `S`: leave headroom over the byte count one stage reports. |
| `ir.disjoint_missing` | Missing `req region.disjoint(A, B)` between a `region_mut` and another region parameter. |
| `ir.ensures_missing` | Missing `ensures` clause (including `ensures writes(...)` for mutated regions). |
| `ir.uop_template_missing` | Missing `uop.lower(wave_ssa)` (or template declaration) inside `@silicon`. |
| `ir.elem_bounds` | Out-of-bounds or unproved struct array element index in `struct.load_elem` / `struct.store_elem`; add `proof.bounds(%k < K)` or a dominating guard. |
| `ir.const_mutable` | An `@const` table passed where the callee or the operation may write; copy it into a `region_mut` or `local.buf` first. |
| `wcet.unbounded_loop` / `wcet.budget_exceeded` | Loop lacks a statically provable upper bound or exceeds `proof.wcet_cycles(N)`; add `req proof.size(N <= K)` and tighten loop bounds. |
| `wcet.blocking_cap` | Blocking capability (`cap.sleep_ns`, I/O) used in a `proof.wcet_cycles` unit. |
| `parallel.race_write` | `cap.parallel_for` worker writes outside its `[begin, end)` partition of `Out`. |
| `gpu.hazard_barrier_divergence` | `gpu.barrier()` inside thread-dependent control flow (`gpu.tid_*`); hoist to CTA-uniform flow. |
| `gpu.hazard_bank_conflict` | Warp lanes collide on the 32 shared-memory banks; pad stride (e.g. `+1` column) or adjust lane mapping. |
| `aot.exe_requires_self_provisioned_params` | Standalone `pe-exe`/`elf-exe` has a dynamically sized region without `req arena.reserve_va(...)` or an unbound scalar parameter. |

## Standard Library (`@import "lib/..."`)

| Module | Key Functions |
|---|---|
| `lib/math.jots` | `f64` & `f32` elementary math without `libm`: `math_exp_f64`, `math_log_f64`, `math_log2_f64`, `math_sin_f64`, `math_cos_f64`, `math_tan_f64`, `math_atan_f64`, `math_atan2_f64`, `math_tanh_f64`, `math_pow_f64` (and `*_f32`). Accuracy contract (tested): relative error `<= 1e-12` (`f64`) / `<= 1e-6` (`f32`) on the normal domain; `sin`/`cos`/`exp`/`log`/`atan2` measure `<= 2.22e-16` (1 ULP), but `math_pow_f64` reaches ~`1.2e-15` (several ULP) and `math_log2_f64` is only held to the `1e-12` contract. Not correctly rounded. |
| `lib/prng.jots` | Deterministic `splitmix64` / `xoshiro256**` PRNG |
| `lib/strconv.jots` | `u64` / `i64` / `f64` parsing and formatting (fixed & scientific) |
| `lib/bytes.jots` | Byte-slice helpers: `bytes_eq`, `bytes_copy`, `bytes_find_byte`, `bytes_find_sub` (empty needle -> `0`), `bytes_trim_ascii_ws`, `bytes_utf8_valid`. No hashing yet (`examples/fnv1a_hash_u8.jots` is a standalone FNV-1a unit) |
| `lib/sort.jots` | Deterministic in-place heap sort `sort_u64_asc[_n]` / `sort_f64_asc[_n]` and binary search `bsearch_u64` on a sorted `u64` slice |
| `lib/dynvec.jots` | Handle-based `DynArena` growable vectors (`@cap.grant(alloc)`) |
| `lib/json.jots` | RFC-8259 parser side only: `json_validate`, `json_find_key`, `json_extract_string` (+ `json_unescape`), `json_parse_f64_array[_value]`, plus the string escaper `json_escape`. There is no general serializer: write the JSON text with `strconv_*` and `json_escape` |
| `lib/ecs.jots` | Zero-heap generational SoA ECS: `ecs_make_handle`, `ecs_handle_id`, `ecs_handle_gen`, `ecs_init`, `ecs_count`, `ecs_alive(..., Cap)`, `ecs_dense_slot(..., Cap)`, `ecs_spawn`, `ecs_despawn` |
| `lib/spatial.jots` | Deterministic O(N) 3D Uniform Grid CSR broadphase: `spatial_clamp_coord`, `spatial_cell_id`, `spatial_build_grid(N, Pos, Grid, Bodies, inv_cell, g, PosLen, GridLen, BodLen)` |
