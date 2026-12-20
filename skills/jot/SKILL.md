---
name: jot
description: Write, verify, optimize, and debug .jots programs, contracts, libraries, HPC/RT/GPU kernels, and Stage 1 compiler modules in jot. Use for IR syntax, proof obligations, TCB/hybrid rejections, WCET, and zero-libc standalone builds.
license: Apache-2.0
---

# Writing and Verifying `.jots` Programs

`jot` is a zero-ambiguity, SSA-based systems and kernel language with no implicit conversions, no operator precedence, and no hidden heap allocations. Every program is verified by an independent Minimal TCB over the emitted machine code bytes (`JOT-CERT/6`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) and a 3-tier hybrid verifier (`JOT-HYBRID/8`).

## The Fast Iteration Loop

1. Write the `.jots` module (`@import`, `@type`, `@const`, `@fn`, `@unit`, `@axiom`, `@topology`, `@wave`, `@silicon`).
2. Format canonically if needed: `jot fmt file.jots`.
3. Verify fast during editing:
   - Single helper focus: `jot verify file.jots --only <fn_name>` (or `--json`).
   - Full unit + hybrid proof: `jot verify file.jots --no-cache`.
   - Stage 1 standalone check with source locations: `jotc file.jots --verify --diag` (or `--verify --only <fn_name>`).
4. Run under supervised sandbox: `jot run file.jots --allow <caps> --json`.
5. Build standalone zero-libc binary or library:
   - `jot build file.jots --format pe-exe|elf-exe|dll|elf-so|ptx -o out`.
   - `jotc file.jots out elf-exe|pe-exe|dll|elf-so`.

Never weaken `@axiom` contracts, drop `req region.disjoint(...)`, remove `proof.terminates` / `proof.affine_bounds`, or silence TCB checks to get a green build.

## Canonical Unit Skeleton

```jots
@import "lib/math.jots"
@module my_mod
@cap.grant(none)

@fn helper(x:f64, y:f64) -> f64 {
  proof.stack_bound(128)
  %s:f64 = fadd(x, y)
  wave.return(%s)
}

@unit my_kernel
@axiom spec(N:u64, In:region<f64, N>, Out:region_mut<f64, N>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: In -> Out, oracle: spec(0, In, Out) == Out)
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
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=4>(N, In, Out) verifies_algebraic(spec) {
  wave.for %i = 0 to N step 1 unroll(1) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:f64 = load.scalar<f64>(In, %i)
    %r:f64 = call.direct(helper, %v, %v)
    store.scalar(Out, %i, %r)
  }
  wave.return_void
}
@silicon[x86_64.avx2_fma] lowers(pipe<W=4>) verifies_hybrid(spec) {
  abi.reg_graph(in(N=>rcx, In=>rdx, Out=>r8, ctx=>r9), clobber(rax, r10, r11, ymm0..ymm5))
  abi.spill_frame(auto, max_scratch = 512)
  abi.call_graph(max_depth = 8, max_stack_bytes = 2048)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch)
}
```

## Essential Language & Contract Rules

- **SSA names & types**: Every definition is `%name:Type = op(...)`. Types: `bool`, `i8..i64`, `u8..u64`, `f32`, `f64`, `v<8,f32>`, `v<4,f64>`, `v<8,i32|u32>`, `v<4,i64|u64>`, `mask<8>`, `mask<4>`, `region<T, N>`, `region_mut<T, N>`, `local_mut<T, N>`.
- **No implicit coercions**: Use explicit `cast.*` (`cast.u64_to_f64`, `cast.f64_to_u64_trunc`, `cast.bitcast_f64_to_u64`, `cast.sext_i32_to_i64`, etc.).
- **Every loop needs proofs**:
  - `wave.for %i = lo to hi step S [unroll(U)] [iter(%acc = %init) -> (%out)]`: MUST begin with `proof.terminates(steps = ...)` and `proof.affine_bounds(...)` for every region indexed by `%i`.
  - `wave.while iter(...) -> (...)`: MUST begin with `proof.terminates(max_steps = K)` and include `wave.cond(%go)` + `wave.yield(...)`.
- **Divisions are checked**: Use `udiv.checked`, `urem.checked`, `sdiv.checked`, `srem.checked` (raw trapping `div` without guard is rejected by TCB as `hazard.div_trap`).
- **Regions & aliasing**:
  - Any pair of regions where at least one is `region_mut` MUST declare `req region.disjoint(A, B)`.
  - Every `region_mut` written in `@wave` MUST appear in `ensures writes(...)`.
  - Standalone `pe-exe`/`elf-exe` units require self-provisioned params (fixed-size `region_mut<T, K>` or `req arena.reserve_va(R, max_bytes = M, align = A)` + `req proof.size(N <= ...)`). Up to 12 parameters supported via `KernelCtxExt`.
- **Structs & arrays**: `@type struct Name { field:T, arr:array<f64, 4> }` (no space after comma inside `array<T,K>`). Use `load.field` / `store.field` / `load.elem` / `store.elem`.
- **Local stack buffers**: `%buf:local_mut<u64, N> = local.buf<u64, N>()` requires `abi.spill_frame(auto, ...)` and total frame `<= 4096 B` (call graph `<= 16384 B`). Local addresses must never escape to external regions or return values.
- **Capabilities (`@cap.grant(...)`)**: `none`, `stdio`, `fs_read`, `fs_write`, `clock`, `args`, `watchdog`, `env`, `alloc`, `net`, `parallel`, `ffi`.
  - `proof.zero_alloc()` permits ONLY `none`, `clock`, `watchdog`.
  - `proof.wcet_cycles(N)` forbids unbounded loops and blocking capabilities (`cap.sleep_ns`, I/O, `net`, `parallel`).
- **Parallel workers (`cap.parallel_for`)**:
  - Worker `@fn` signature: `(begin:u64, end:u64, In:region<T, N>, Out:region_mut<U, M>, extra:u64) -> u64`.
  - Workers must be pure (no writes outside `[begin, end)` of `Out`, statically verified against `parallel.race_write`).
- **GPU PTX kernels (`@silicon[nvidia.ptx_sm75]`)**:
  - Must be `@cap.grant(none)`, declare `gpu.block(bx, by, bz)` and `gpu.grid(...)` in `@topology`, use `gpu.shared(Name, T, Count)` for shared tiles, keep all `gpu.barrier()` control-flow uniform across the CTA, and avoid 32-bank conflicts.

## Common Diagnostics & Fixes

| Diagnostic | Cause & Fix |
|---|---|
| `abi.undeclared_reg` | Code uses a register not listed in `abi.reg_graph(..., clobber(...))` or needs `abi.spill_frame(auto, max_scratch = K)`. |
| `abi.call_graph` / `abi.fn_span_mismatch` | `@module` with `@fn` requires `abi.call_graph(max_depth = D, max_stack_bytes = S)` in `@silicon` and `proof.stack_bound(B)` in every `@fn`. |
| `ir.region_alias` / `ir.missing_writes` | Add missing `req region.disjoint(A, B)` or add written region to `ensures writes(...)`. |
| `wcet.unbounded_loop` / `wcet.budget_exceeded` | Bound input size with `req proof.size(N <= K)` and ensure every loop has a statically provable upper bound within `proof.wcet_cycles(B)`. |
| `wcet.blocking_cap` | Remove blocking ops (`cap.sleep_ns`, I/O) from a `proof.wcet_cycles` unit. |
| `parallel.race_write` | Worker `@fn` writes outside its `[begin, end)` slice or calls a helper that mutates shared output outside partition bounds. |
| `gpu.hazard_barrier_divergence` | `gpu.barrier()` sits inside a `wave.if` / loop whose condition depends on `gpu.tid_*`. Hoist `gpu.barrier()` to CTA-uniform control flow. |
| `gpu.bank_conflict` | Pad shared-memory stride (e.g., `+1` column) or align lane indexing so warp lanes map to distinct banks (`addr / 4 % 32`). |
| `aot.exe_requires_self_provisioned_params` | For `pe-exe`/`elf-exe`, every region param must have a constant size or `req arena.reserve_va(...)`, and every scalar param must be bound to an arena capacity. |

## Standard Libraries (`@import "lib/..."`)

- `lib/math.jots`: 1-ULP `f64` elementary functions (`math_sin`, `math_cos`, `math_exp`, `math_log`, `math_atan2`, `math_tan`, `math_pow`, `math_tanh`)
- `lib/prng.jots`: Deterministic `xoshiro256**` / `splitmix64` PRNG
- `lib/strconv.jots`: `u64`/`i64`/`f64` parse & format (fixed + scientific fallback)
- `lib/bytes.jots`: Byte slice compare/find/copy/hash utilities
- `lib/sort.jots`: Deterministic in-place sorting (`u64`/`f64`)
- `lib/dynvec.jots`: Handle-based `DynArena` growable vectors (`@cap.grant(alloc)`)
- `lib/json.jots`: RFC-8259 streaming JSON parser & emitter
- `lib/ecs.jots` *(Phase 4.5)*: Zero-heap generational-handle SoA ECS (`ecs_spawn`, `ecs_despawn`, `ecs_alive`, `ecs_dense_slot`)
- `lib/spatial.jots` *(Phase 4.5)*: Deterministic O(N) 3D Uniform Grid broadphase (`spatial_cell_id`, `spatial_build_grid`)
