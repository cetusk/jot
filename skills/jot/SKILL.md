---
name: jot
description: Author, verify, optimize, and debug .jots programs, L0-L3 contracts, @import libraries, hard real-time WCET kernels, GPU PTX kernels, and Stage 1 compiler modules in jot.
---

# jot Language & Verification Reference

`jot` is a canonical, zero-ambiguity SSA synthesis protocol (`.jots` text ⇄ `.jotb` binary graph bijection) structured into four explicit layers:

- **L0 `@axiom`**: Mathematical signature, floating-point mode (`strict_ieee` / `bounded_reassoc`), region disjointness, alignment, size, `proof.zero_alloc()`, `proof.wcet_cycles(N)`, and `ensures` contracts.
- **L1 `@topology`**: Cache residency, contiguous layout, P-core pinning, or GPU launch geometry (`gpu.block`, `gpu.grid`, `gpu.shared`).
- **L2 `@wave`**: Explicit SSA computation (`wave.for`, `wave.while`, `wave.if`/`wave.else`, `wave.switch`, checked divisions, SIMD vectors, capability calls) with inline `proof.terminates` and `proof.affine_bounds` / `proof.bounds` witnesses.
- **L3 `@silicon[target]`**: Target ISA (`x86_64.avx2_generic`, `x86_64.avx2_golden_cove`, `x86_64.avx2_zen4`, `x86_64.avx512_generic`, `x86_64.avx512_spr`, `x86_64.avx512_zen5`, or `nvidia.ptx_sm75..sm89`), register/ABI contract, spill frame, acyclic call graph bounds, `code.dsb_align(32|64|auto)`, `uop.lower(wave_ssa)`, and `proof.hazard_free(...)` (`no_evex` on `avx2_*` targets; `evex_avx512f` opt-in on `avx512_*` targets).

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
| Deterministic record / replay | `jot run file.jots ... --record t.jotlog`, then `jot run --replay t.jotlog [file.jots]` (`JOT-TRACE/1`; exit 8 when the replay diverges; a log path that names an input of the run is refused) |
| PC-to-line sidecar | `jot build file.jots ... --emit-map` writes `<out>.jotmap` (`JOT-MAP/1`, outside the image) |
| Standalone AOT build (zero linker; host-native auto-probe + AVX-512F widening by default; use `--portable` / `JOT_PORTABLE=1` for distributable AVX2) | `jot build file.jots --format pe-exe\|elf-exe\|dll\|elf-so\|elf-obj\|coff\|ptx [--portable \| --cpu portable\|native \| --silicon-profile host.json] [--emit-source out.jots] -o out` |
| Host silicon probe (`jot.silicon_probe/1`) | `jot probe [--json]` |
| Local host specialization (`jot.specialize/1`) | `jot specialize file.jots [--probe \| --silicon-profile host.json] [--verify] [--format dll\|elf-so\|pe-exe\|elf-exe] [-o out] [--emit-source out.jots] [--json]` |
| General-purpose certified live swap (`jot.morph.swap/1`) | `jot morph --swap base.jots cand.jots [--json]` |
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

- **Explicit SSA & types**: Every value is `%name:Type = op(...)`. Built-in types: `bool`, `i8..i64`, `u8..u64`, `f32`, `f64`, `v<8,f32>`, `v<4,f64>`, `v<8,i32|u32>`, `v<4,i64|u64>`, `v<16,f32>` & `v<8,f64>` (AVX-512F targets with `evex_avx512f` only; rejected as `ir.avx512_forbidden` on `avx2_*`), `mask<8>`, `mask<4>`, `region<T,N>`, `region_mut<T,N>`, `local_mut<T,N>`.
- **Explicit casts only**: `cast.sext<T>`, `cast.zext<T>`, `cast.trunc<T>`, `cast.u64_to_f64`, `cast.i64_to_f64`, `cast.i32_to_f32`, `cast.u32_to_f32`, `cast.f64_to_u64_trunc`, `cast.f64_to_i64_trunc`, `cast.f32_to_i32_trunc`, `cast.f32_to_f64`, `cast.f64_to_f32`, `cast.f32_to_f16`, `cast.f16_to_f32`, `cast.f32_to_bf16`, `cast.bf16_to_f32` (branchless IEEE-754 RNE, `u16` storage), `cast.bitcast_f32_to_u32`, `cast.bitcast_u32_to_f32`, `cast.bitcast_f64_to_u64`, `cast.bitcast_u64_to_f64`, `cast.v8f32_to_v8i32_trunc`, `cast.v8i32_to_v8f32`.
- **Loops & termination**:
  - `wave.for %i = lo to hi step S [unroll(U|auto)] [iter(%acc = %init) -> (%out)]` requires leading `proof.terminates(steps = ...)` and `proof.affine_bounds(...)` for indexed accesses. `unroll(auto)` selects the target's FMA accumulator unroll factor (`2`/`4`/`8`) from `@silicon[...]`.
  - `wave.while iter(...) -> (...)` requires leading `proof.terminates(max_steps = K)` (`K` from 1 to `2^40`, a `u64` parameter, or a parameter `+` / `*` a constant), `wave.cond(%go)`, and `wave.yield(...)`.
- **Bounds of indices (`%i < Len`)**: write `proof.bounds(%i < Len)`, or let one of these guards prove it (no statement needed):
  - the then-block of `wave.if (%c)` and the body behind `wave.cond(%c)`, with `%c:bool = cmp.lt(%i, Len)`;
  - `%j:u64 = select.scalar(%c, %i, %fallback)` with `%fallback < Len`; `%j:u64 = bit.and(%i, MASK)` with a literal `MASK < Len`.

  Only the unsigned `cmp.lt` of exactly that value counts. A `wave.else` block, code behind the block, and `%i + 1` get nothing from it.
- **Checked integer division**: Always use `udiv.checked`, `urem.checked`, `sdiv.checked`, `srem.checked` (unguarded `div`/`idiv` is rejected by TCB as `hazard.div_trap`).
- **Regions, aliasing, and standalone entries**:
  - Every region pair where at least one is `region_mut` requires `req region.disjoint(A, B)`; `req region.disjoint_all(A, B, C, ...)` states every pair of two or more different regions.
  - `call.direct` takes a region of literal length `L` for a parameter of literal length `M <= L` (same element type; `region_mut` also for `region`, never the reverse).
  - **Zero-copy sub-region views (`region.slice` / `region.slice_mut`)**: `%sub:region<T,Len> = region.slice(Parent, %off)` (or `region.slice_mut` from a mutable parent/local buffer; immutable parents reject `region.slice_mut` with `ir.slice_mutable`). Tier 2 SMT proves `%off + Len <= |Parent|` with no `u64` wrap.
  - **Zero-trust CFI table dispatch (`call.table`)**: `%r:Ret = call.table(%idx, [fn0, fn1, ...], args...)` (1..64 `@fn` targets with identical signatures, checked by `ir.call_table` and Tier 2 SMT `%idx < K`). Lowers to direct `E8 rel32` call cascades with zero indirect branches (`no_indirect_branch` / `wx_cfi` intact).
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
  - Grants: `none`, `stdio`, `fs_read`, `fs_write`, `clock`, `args`, `watchdog`, `env`, `alloc`, `net`, `parallel`, `ffi`, `random`, `tty`, `proc`, `exec`, `win`, `mmap`, `gpu`.
  - Every `cap.*` operation returns a `u64`; failure is `18446744073709551615` (`2^64 - 1`).
  - `cap.last_error()` (any I/O grant) returns `(kind << 32) | os_errno` of the last operation and does not clear it; a success resets it to 0 (`2^64 - 2` timeouts report kind 10). Kinds: 1 PermissionDenied, 2 BadContext, 3 QuotaExceeded, 4 BufferBounds, 5 SandboxDenied, 6 BadHandle, 7 NotFound, 8 AccessDenied, 9 AlreadyExists, 10 Timeout, 11 IoError, 12 WatchdogTripped, 13 FfiDenied, 14 InvalidArg. Forbidden under `proof.zero_alloc()` and `proof.wcet_cycles(N)`.
  - Offset slices `cap.stdio_write_at(Buf, %off, %len)`, `fs_fd_read_at(%fd, Buf, %off, %cap)`, `fs_fd_write_at(%fd, Buf, %off, %len)`, `net_send_at(%sock, Buf, %off, %len)`, `net_recv_at(%sock, Buf, %off, %cap, %timeout_ms)` work on the bytes `[off, off + len)` of `Buf` without a copy. The verifier needs `off + len <= |Buf|` for constants and loop counters; any other run-time offset or length needs `Buf` sized by a capacity parameter (`region_mut<u8, Cap>`), where the gate checks it.
  - `random`: `cap.random_bytes(Out, %len)` (operating-system CSPRNG). `clock`: `cap.clock_wall_ns()` (Unix epoch, not monotonic). `fs_write`: `cap.fs_sync(%fd)`, `cap.fs_truncate(%fd, %new_len)`, `cap.fs_rename(Old, %old_len, New, %new_len)` (atomic replace: write a temporary file, `fs_sync`, `fs_close`, `fs_rename`).
  - `net`: `cap.net_poll(Socks, %count, Events, %timeout_ms)` with at most 64 `(handle, mask)` pairs of `u64` in `Socks` and one `u64` per socket in `Events` (1 read, 2 write, 4 error, 8 hang-up); `cap.net_resolve(Host, %host_len, OutIps, %max_ips)` (IPv4 as host-order `u64`; loopback-only policies resolve `localhost` and `127.0.0.1` only).
  - `tty`: `cap.tty_mode(1)` raw keys and VT output, `cap.tty_mode(0)` restore (also done at exit; both return 0 when stdin is no terminal), `cap.tty_read_key(%timeout_ms)` one byte or `2^64 - 2` on timeout, `cap.tty_size(Out)` columns and rows (80 x 24 without a terminal).
  - Standalone programs stop at 16,777,216 capability operations, 256 MiB of I/O and 512 MiB of arenas; `jot build` and `jotc` take `--max-io-ops <N>`, `--max-io-mb <M>`, `--max-alloc-mb <M>` (`0` = unlimited).
  - `proof.zero_alloc()` permits only `none`, `clock`, `watchdog` and the freestanding `serial`, `irq`, `mmio`.
  - `proof.wcet_cycles(N)` rejects unbounded loops and blocking ops (`cap.sleep_ns`, I/O, `net`, `parallel`, `random`, `tty`, `cap.clock_wall_ns`, `cap.hal_serial_write`, `cap.hal_wait_irq`, `cap.hal_halt`); only `cap.clock_ns` and the other `cap.hal_*` operations are bounded.
  - Freestanding grants `serial`, `irq`, `mmio` (Stage 0 only; never mixed with hosted grants) build with `jot build unit.jots --format elf-kernel -o out.elf` into a bootable x86-64 image and nowhere else: `cap.hal_serial_write(Buf, %len)`, `cap.hal_ticks()`, `cap.hal_wait_irq()`, `cap.hal_irq_stats(Out, 8)`, `cap.hal_port_in(%port, %width)`, `cap.hal_port_out(%port, %width, %v)`, `cap.hal_mmio_read32(%addr)`, `cap.hal_mmio_write32(%addr, %v)`, `cap.hal_halt(%code)`, `cap.hal_ring3_exec(%arg0)` (multi-process hardware `iretq` to Ring-3 `CPL=3` W^X user code with two hardware-guarded isolated user stacks `user_stack` / `user_stack1` + `IA32_LSTAR` `syscall`/`sysretq` IPC gate `SYS_IPC_SEND`/`SYS_IPC_RECV`), `cap.hal_blk_rw(Buf, %len, %sector, %is_write)` (real legacy VirtIO-blk PCI `0x1AF4:0x1001` split-virtqueue 512B sector DMA), `cap.hal_fb_blit(Pixels, %bytes, %w, %h)` (real Bochs VGA `0x1234:0x1111` VBE DISPI 32bpp linear framebuffer blit + hardware VRAM readback checksum), `cap.hal_net_tx(Frame, %len)` and `cap.hal_net_rx(Buf, %cap, %poll_iters)` (real legacy VirtIO-net PCI `0x1AF4:0x1000` RX/TX split-virtqueue DMA Ethernet I/O). Ports (`COM1`, `PIT`, `PIC`, `CMOS`, PCIe `0xCF8..0xCFF`, VBE `0x1CE..0x1CF`) and MMIO outside the allowlist are refused and counted. See `examples/jot_os_kernel_v6.jots`, `examples/jot_os_kernel_v5.jots`, `examples/jot_os_kernel_v4.jots`, and `kernels/os_merkle_blkfs.jots`.
  - `cap.parallel_for(worker, count, threads, In, Out, extra)` uses a persistent worker pool on host & standalone PE/ELF; workers have signature `(begin:u64, end:u64, In:region<T,N>, Out:region_mut<U,M>, extra:u64) -> u64` and are statically checked against out-of-slice writes (`parallel.race_write`). An `@fn` may call it, too: `In` and `Out` are then parameters of that `@fn` with literal lengths, and every call path from the `@wave` must hand it two regions the `@axiom` declares disjoint.
  - `win` (hosted `jot run`): `cap.win_open(Title, title_len, w, h, flags)` (`flags & 1` = headless/offscreen), `cap.win_present(h, Pixels:region<u32,M>, pixel_count)`, `cap.win_poll_event(h, OutEvent:region_mut<u64,4>)` (`1` event `[type, code, x, y]`, `0` empty, `2` closed), `cap.win_audio_write(h, Samples:region<i16,S>, count)`, `cap.win_close(h)`. Native Win32 GDI / Linux X11 with zero extra link flags.
  - `mmap` (hosted `jot run` & standalone zero-libc `pe-exe`/`elf-exe`, sandbox-confined): `cap.mmap_open_ro(Path, path_len)`, `cap.mmap_size(h)`, `cap.mmap_read(h, off, Out, len)`, `cap.mmap_close(h)` for zero-copy read-only multi-GB model/asset access (rejects `..`, absolute paths, drive letters, and NUL bytes).
  - Lock-free atomics (`parallel` grant, hosted `jot run` & standalone zero-libc `pe-exe`/`elf-exe`): `cap.atomic_add(Buf:region_mut<u64,N>, off_bytes, delta)` and `cap.atomic_cas(Buf, off_bytes, expected, desired)` (8-byte aligned, hardware `lock xadd`/`lock cmpxchg`, bounds-checked).
  - `gpu` (hosted `jot run`, zero-trust `JOT-PTX-CERT/1`-gated host-to-GPU bridge, ops 84..89): `cap.gpu_info(Out:region_mut<u64,4>)`, `cap.gpu_alloc(bytes)`, `cap.gpu_upload(h, dst_off, Src, len)`, `cap.gpu_download(h, src_off, Dst, len)`, `cap.gpu_free(h)`, `cap.gpu_dispatch_ptx(Ptx, ptx_len, Args, arg_count, grid_packed, block_packed)` (`Args` = `u64[2]` `{kind, val}` pairs: `0=u64, 1=gpu_buf_ro, 2=gpu_buf_rw, 3=f32, 4=u32`). Every dispatched PTX kernel is independently verified by `JOT-PTX-CERT/1` before execution (sabotaged PTX fails closed with `cap.gpu_cert_denied`), handles are generation-tagged, and writable buffers are strictly non-aliasing. See `examples/app_gpu_ai_bridge.jots`.
- **GPU PTX & Vulkan SPIR-V 1.3 units (`@silicon[nvidia.ptx_sm75..sm89]`)**:
  - Must be `@cap.grant(none)`, specify `gpu.block(bx, by, bz)` and `gpu.grid(...)` in `@topology`, declare shared tiles via `gpu.shared(Name, T, Count)`, keep `gpu.barrier()` CTA-uniform, and keep shared accesses 1-way bank-conflict-free (`gpu.max_regs(R)` in `@silicon`).
  - `sm_80..sm_89` Tensor Core & async copy lowering: `gpu.mma_m16n8k16_bf16(Out, base_idx, a0..a3, b0..b1, c0..c3)`, `gpu.mma_m16n8k16_f16(...)`, `gpu.cp_async_commit()`, `gpu.cp_async_wait_all()` (see `kernels/gpu_tensorcore_gemm_bf16.jots`).
  - Dual-backend Vulkan SPIR-V 1.3 compute backend (`jot::spirv::compile_spirv_unit` + independent `JOT-SPIRV-CERT/1` TCB + lockstep multi-thread workgroup emulator `emulate_spirv_compute` supporting `wave.if`/`wave.else`, `wave.for [iter]`, `gpu.shared` `Workgroup` memory + `OpControlBarrier` sync & barrier-divergence detection, and `PushConstant` scalars; see `kernels/gpu_pathtracer_4k.jots` and `kernels/gpu_shared_reduce_f32.jots`). `@cap.grant(gpu)` `cap.gpu_dispatch_ptx` auto-detects and certifies both PTX (`JOT-PTX-CERT/1`) and binary SPIR-V 1.3 (`JOT-SPIRV-CERT/1`).
- **Compile-time reverse-mode autodiff (`src/jot_autodiff.hpp`)**:
  - `synthesize_reverse_grad_jots(fwd_ir)` (elementwise `f32`), `synthesize_gemm_backward_jots(M, N, K)` (`dA = dC @ B^T`, `dB = A^T @ dC` + `JOT-COMP-CERT/1` `.jotg` graph), and `synthesize_row_center_backward_jots(N)` (coupled row-reduction Jacobian) emit standalone `.jots` adjoint units independently verified by `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`.
- **Compositional Merkle proof linking (`src/jot_compositional.hpp`, `jot link`)**:
  - Multi-unit `.jotg` manifests (`@graph`, `@node <id> <path>`, `@edge <from> -> <to> calls <k> [expect_axiom <hex>]`, `@budget wcet=<N> stack=<S> zero_alloc=<0|1> allow_caps=<csv>`) verify units in parallel behind HMAC-authenticated Merkle proof certificates (`JOT-COMP-CERT/1`), enforcing contract digest pinning, DAG acyclicity, capability attenuation, transitive `zero_alloc`, compositional WCET sum, and max stack depth with $O(\Delta)$ incremental re-verification on `L1..L3` rewrites. See `examples/comp_rt_pipeline.jotg`.
- **Proof-carrying `@wave` superoptimizer (`src/jot_wave_superopt.hpp`, `jot opt`)**:
  - `jot opt <file.jots> [--write <out.jots>] [--json]` runs an untrusted multi-pass E-graph / algebraic / CSE / DCE / FMA / loop-unroll / cache-residency re-synthesizer (`JOT-SUPEROPT/1`) gated by bit-identical `compute_axiom_digest`, `verify_ir`, `JOT-CERT/6`, `JOT-HYBRID/8`, and live W^X differential equivalence + interleaved host timing. See `examples/opt_redundant_dsp.jots`.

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
| `lib/crypto.jots` | Constant-time SHA-256 (RFC 6234), HMAC-SHA-256 (RFC 4231), HKDF (RFC 5869), ChaCha20 / Poly1305 / AEAD_CHACHA20_POLY1305 (RFC 8439), `crypto_ct_eq`, `crypto_memzero` |
| `lib/x509.jots` | Pure-`.jots` RFC 5280 ASN.1 DER X.509 v3 PKI parser & constant-time NIST P-256 (`secp256r1`) ECDSA verifier: `x509_p256_ecdsa_verify`, `x509_parse_der_p256[_full|_at]`, `x509_parse_time_unix`, `x509_match_hostname` (RFC 6125 SAN exact/wildcard & CN fallback), `x509_verify_cert_p256`, `x509_verify_chain_p256` (Root-CA chain + `BasicConstraints` + `pathLenConstraint`), `x509_verify_tls13_cert_verify_p256`; imports `lib/crypto.jots` |
| `lib/tls13.jots` | Pure-`.jots` RFC 7748 X25519 + RFC 8446 TLS 1.3 key schedule, AEAD record codec (`TLS_CHACHA20_POLY1305_SHA256`), `ClientHello`/`ServerHello`, and handshake `Certificate` / `CertificateVerify` parsers (`tls13_parse_cert_chain`, `tls13_find_cert_verify`); imports `lib/crypto.jots` |
| `lib/deflate.jots` | CRC-32, Adler-32, raw DEFLATE / zlib (RFC 1950/1951) compressor (LZ77 hash chains + fixed Huffman, stored fallback) and a bounds-checked inflater for all three block types |
| `lib/png.jots` | RGB24 / 8-bit PNG encoder (adaptive filters, one zlib IDAT) and strict decoder (every chunk CRC, multi-IDAT, all 5 filters); imports `lib/deflate.jots` |
| `lib/http.jots` | HTTP/1.x request parser, case-insensitive header lookup, response-head writer, strict RFC 4648 Base64 |
| `lib/kv.jots` | Crash-safe WAL frame codec (`JKV1`, CRC-32), open-addressing key index, WAL replay with torn-tail / mid-stream corruption detection; imports `lib/deflate.jots`, `lib/bytes.jots` |
| `lib/cli.jots` | Argument helpers: `cli_eq`, `cli_starts_with`, `cli_is_flag`, `cli_find_eq`, strict `cli_parse_u64`; imports `lib/bytes.jots`, `lib/strconv.jots` |
| `lib/linalg.jots` | Bounded `f64` linear algebra: `linalg_dot_f64`, `linalg_norm2_f64`, `linalg_axpy_f64`, `linalg_matvec_f64`, `linalg_matmul_f64`, `linalg_solve2x2_f64`, `linalg_solve3x3_f64` |
| `lib/strbuf.jots` | Bounded mutable string/byte builder: `sb_init`, `sb_len`, `sb_push_byte`, `sb_push_slice`, `sb_push_u64`, `sb_push_hex64`, `sb_eq_slice` |
| `lib/fft.jots` | Pure-`.jots` in-place radix-2 Cooley-Tukey complex FFT / IFFT: `fft_bitrev`, `fft_radix2_f64(Re, Im, n, inv)` (power-of-2 `2..1024`); imports `lib/math.jots` |

### Phase 4.8A library contracts (`crypto`, `deflate`, `png`, `http`, `kv`, `cli`)

Shared conventions:
- Every region parameter is followed by its capacity (`D:region<u8,N>, N:u64`). Logical lengths and offsets are separate `u64` arguments, clamped to the capacity; nothing is read or written outside a region, whatever the arguments. Pass a region together with a literal capacity, or with your own capacity parameter: Stage 1 refuses a region passed with a computed length (error 5). To address part of a buffer, pass the whole region and an offset (`*_at`, `off`, `koff`, `voff`).
- `UINT64_MAX` (`18446744073709551615`) is the error result of every function that returns a length. Results of `0/1` mean false / true.
- The workspaces are fixed shapes: `H:region_mut<u32,65536>` (256 KiB, compressor hash heads and chains), `W:region_mut<u16,66048>` (129 KiB, inflate Huffman tables). They are scratch space: no state survives between calls, so one workspace can serve every call of a thread.
- All loops are hardware step-budget loops: every function verifies inside `@fn` call graphs under Stage 0 (`JOT-CERT/6` + `JOT-HYBRID/8`) and Stage 1 (`JOT-S1-CERT/1`). The deepest chains need about 1.6 KiB of stack under Stage 1; declare `abi.call_graph(max_stack_bytes = 16384)` in the calling entry.
- Hidden helpers (`deflate_inflate_*`, `http_at`, `kv_ld`, `png_chunks`, ...) are internal: call only the functions listed below.

**`lib/crypto.jots`**: all routines are constant-time in the data (no secret-dependent branches or table indices).
- `crypto_sha256(Msg, N, msg_len, Out32:region_mut<u8,32>)`. Streaming: `crypto_sha256_init(Ctx:region_mut<u64,32>)`, `crypto_sha256_update(Ctx, Msg, N, off, len, 0)`, `crypto_sha256_final(Ctx, Out32)` (`Ctx` 256 B; the last argument of `update` is an XOR mask for HMAC pads, pass `0`).
- `crypto_hmac_sha256(Key, KN, key_len, Msg, N, msg_len, Out32)`; keys longer than 64 bytes are hashed first.
- `crypto_hkdf_extract(Salt, SN, salt_len, Ikm, IN, ikm_len, Prk32:region_mut<u8,32>)` (an empty salt means 32 zero bytes); `crypto_hkdf_expand(Prk32:region<u8,32>, Info, IN, info_len, Out, M, out_len) -> u64` returns `out_len`, or `UINT64_MAX` when `out_len > 8160` or `out_len > M`.
- `crypto_chacha20_xor(Key32:region<u8,32>, Nonce12:region<u8,12>, counter, In, N, Out, M, len)`: RFC 8439 32-bit block counter that wraps modulo 2^32 (OpenSSL carries into the nonce instead: keep `counter + ceil(len / 64) <= 2^32`). `Out` may not alias `In`.
- `crypto_poly1305(Key32, Msg, N, msg_len, Tag16:region_mut<u8,16>)` (130-bit arithmetic in 64-bit limbs with `imul.hi_u64`).
- `crypto_aead_encrypt(Key32, Nonce12, Aad, AN, aad_len, Plain, PN, plain_len, Cipher, CN, Tag16)`: ciphertext length `min(plain_len, PN, CN)`.
- `crypto_aead_decrypt(Key32, Nonce12, Aad, AN, aad_len, Cipher, CN, cipher_len, Tag16:region<u8,16>, Plain, PN) -> u64`: `1` when authentic (plaintext written), `0` otherwise. The tag is compared with `crypto_ct_eq`; on failure no plaintext is produced and `Plain[0, min(cipher_len, PN))` is zeroed with `crypto_memzero`. `cipher_len > CN` or `> PN` also returns `0`.
- `crypto_ct_eq(A, N, B, M, len) -> u64` (`0` when `len` exceeds either region), `crypto_memzero(Buf, N, len)`.

**`lib/deflate.jots`**:
- `deflate_crc32(D, N, len)` (`"123456789"` -> `0xCBF43926`), `deflate_adler32(D, N, len)` (`"Wikipedia"` -> `0x11E60398`); incremental `deflate_crc32_update(crc, D, N, off, len)` works on the raw register (start `0xFFFFFFFF`, XOR the result with `0xFFFFFFFF`), `deflate_adler32_update(adler, D, N, off, len)` (start `1`).
- `zlib_compress(In, N, in_len, Out, M, H)`, `deflate_compress_raw(...)` (same arguments) and `zlib_compress_at(In, N, in_len, Out, M, at, H)` (stream written at `Out[at..]`, returns the bytes written) return the compressed size or `UINT64_MAX` when `Out` is too small. Greedy LZ77 over a 32 KiB window (hash of 3 bytes, chains of 32, nice length 128) with the fixed Huffman code; when that is larger than storing, stored blocks are emitted instead (worst case `in_len + 5 * (floor(in_len / 65535) + 1) + 6` bytes for zlib). zlib header `78 01`, big-endian Adler-32 trailer.
- `zlib_decompress(In, N, in_len, Out, M, W)` and `deflate_decompress_raw(...)` decode stored, fixed and dynamic blocks (any zlib level 0..9, strategy and window size). They return the decompressed size, or `UINT64_MAX` for any error: truncated input, `BTYPE = 3`, bad `LEN/NLEN`, an incomplete or over-subscribed code (RFC 1951 allows one exception, a single distance code of one bit), a distance past the start of the output, output beyond `M`, bad `CMF/FLG/FCHECK`, `FDICT = 1`, a wrong Adler-32 or bytes after the trailer (`zlib_decompress` requires the stream to end exactly at `in_len`).

**`lib/png.jots`** (RGB24, 8 bits per channel, color type 2, no interlace):
- `png_encode_rgb24(Pixels, PN, width, height, Out, M, Work, WN, H) -> u64`: the PNG size, or `UINT64_MAX`. Needs `1 <= width, height <= 2^24`, `PN >= 3 * width * height`, `WN >= height * (3 * width + 1)` (filtered scanlines) and `M >= 57 + zlib size`. Each row takes the filter (None / Sub / Up / Average / Paeth) with the smallest sum of absolute differences; the chunks are signature, `IHDR`, one `IDAT`, `IEND`, each with its CRC-32.
- `png_decode_rgb24(Png, N, png_len, OutPixels, M, MetaOut:region_mut<u64,2>, Work, WN, W) -> u64`: `width * height * 3` with `MetaOut = [width, height]` and the pixels in `OutPixels[0, 3wh)`, or `UINT64_MAX` with `MetaOut = [0, 0]`. Needs `M >= height * (3 * width + 1)` (the scanlines are unfiltered in place) and `WN >=` the total `IDAT` payload. It checks the signature and the CRC of every chunk, requires `IHDR` first (length 13, depth 8, color type 2, methods 0, interlace 0), concatenates all `IDAT`s, skips `PLTE` and ancillary chunks, rejects any other critical chunk, requires `IEND`, needs the zlib stream to give exactly `height * (3 * width + 1)` bytes and rejects filter types above 4.

**`lib/http.jots`**:
- `http_parse_request(Buf, N, len, MetaOut:region_mut<u64,16>) -> u64`: `1` parsed, `0` incomplete (no `CRLF CRLF` yet), `UINT64_MAX` malformed. On success `MetaOut` = `[0]` method (1 GET, 2 HEAD, 3 POST, 4 PUT, 5 DELETE, 6 OPTIONS, 7 PATCH, 8 CONNECT, 9 TRACE, 0 another upper-case token), `[1]` path offset, `[2]` path length, `[3]` query offset, `[4]` query length (after `?`), `[5]` Content-Length (0 when absent), `[6]` body offset (end of the header block), `[7]` keep-alive (HTTP/1.1 default on, HTTP/1.0 off, `Connection: close` / `keep-alive` override), `[8]` version (10 / 11), `[9]` header count, `[10]` `Transfer-Encoding` present, `[11]` method length, `[12]` Content-Length present, `[13]` full request size `[6] + [5]` (compare it with the bytes received), `[14]` request-line length; everything else is 0, and all of it is 0 unless the result is `1`. Malformed: request line other than `METHOD SP target SP HTTP/1.0|HTTP/1.1` (method 1..16 upper-case letters, target `/...` or `*` of visible ASCII), a header line without a token name and `:`, control characters (also bare CR / LF) in a value, obsolete line folding, a non-decimal or longer than 15 digit Content-Length, conflicting duplicates, Content-Length together with Transfer-Encoding.
- `http_find_header(Buf, N, hdr_end, Name, NN, name_len, ValMetaOut:region_mut<u64,2>) -> u64`: `1` with `ValMetaOut = [value offset, value length]` (OWS trimmed) for the first header whose name matches case-insensitively, else `0` and `[0, 0]`. Pass `MetaOut[6]` as `hdr_end`.
- `http_write_response_head(Out, M, status, ContentType, CN, ct_len, body_len, keep_alive) -> u64`: writes `HTTP/1.1 <status> <reason>`, `Content-Type` (omitted when `ct_len = 0`), `Content-Length`, `Connection: keep-alive|close` and the blank line; returns the length, or `UINT64_MAX` when `status` is outside 100..999, `ct_len > CN` or the head does not fit `M`. Unlisted codes get the reason `Unknown`.
- `http_base64_encode(In, N, in_len, Out, M) -> u64` (padded, `4 * ceil(n / 3)` bytes); `http_base64_decode(In, N, in_len, Out, M) -> u64` returns the decoded size, or `UINT64_MAX` for a length that is not a multiple of 4, a character outside the alphabet (also whitespace), `=` anywhere but the last one or two positions, non-zero pad bits, or output beyond `M` (an error can leave partial output).

**`lib/kv.jots`**: frame = `[magic u32 LE 0x4A4B5631 (bytes "1VKJ")][op u8: 1 PUT, 2 DEL][pad u8 = 0][klen u16 LE][vlen u32 LE][crc32 u32 LE][key][value]`, 16 + klen + vlen bytes; the CRC-32 covers bytes 0..11, the key and the value. A DEL frame has `vlen = 0`.
- `kv_encode_frame(op, Key, KN, koff, klen, Val, VN, voff, vlen, Out, M, at) -> u64`: writes the frame at `Out[at..]`; size or `UINT64_MAX` (bad op, DEL with a value, `klen > 65535`, a range outside `Key` / `Val`, or no room).
- `kv_decode_frame(Buf, N, off, len, MetaOut:region_mut<u64,8>) -> u64`: the frame size (`MetaOut = [op, key_off, klen, val_off, vlen, size, end, 0]`), `0` when the frame is truncated (fewer than 16 header bytes, or a valid header whose body runs past `len`), `UINT64_MAX` when corrupt (magic, op, pad, DEL with a value, CRC). `MetaOut[6]` holds the declared end of every frame whose header is valid.
- Index: `Idx:region_mut<u64,IN>` = `[slots (power of two), live, tombstones, 0]` then 4 words per slot; it stores offsets into the data region (the WAL), not copies of the keys or values. `kv_index_init(Idx, IN) -> u64` uses the largest power of two with `4 + 4 * slots <= IN` (`UINT64_MAX` when `IN < 8`). `kv_index_put(Idx, IN, Data, DN, koff, klen, voff, vlen) -> u64`: `1` inserted, `2` replaced, `UINT64_MAX` full (at most `7/8` of the slots live; when tombstones use up the room, the index is rehashed in place and drops them) or out of range. `kv_index_room(Idx, IN, Data, DN, Key, KN, koff, klen) -> u64`: `1` when a put of that key will succeed (the key is live, or a slot is free), else `0`; ask before appending the frame to the log. `kv_index_get(Idx, IN, Data, DN, Key, KN, koff, klen, ValMetaOut:region_mut<u64,2>) -> u64`: `1` with `[val_off, vlen]` or `0` and `[0, 0]`. `kv_index_del(...) -> u64` (same arguments as `get` without `ValMetaOut`): `1` removed, `0` absent. `kv_index_count(Idx, IN)` = live keys. Keys hash with FNV-1a 64 and probe linearly.
- `kv_replay_wal(Wal, N, wal_len, Idx, IN, MetaOut:region_mut<u64,4>) -> u64` applies frames from offset 0 to an initialized index and returns `valid_end`, the offset after the last frame applied. `MetaOut = [frames applied, status, live keys, valid_end]` with status `0` clean (the log ends exactly at `valid_end`), `1` torn tail (a truncated last frame, or a last frame whose declared end is `wal_len` and whose CRC fails, with no valid frame anywhere behind it), `2` mid-stream corruption (an invalid frame with data behind it, or one whose damaged length hides a later valid frame), `3` index full. Truncate only for status `1`; with status `2` do not write, and do not trust a value either: a later frame may have replaced it. `kv_replay_from(Wal, N, start, frames0, wal_len, Idx, IN, MetaOut)` continues a replay at `start`.

**`lib/cli.jots`**: `cli_eq(Arg, AN, arg_len, Lit, LN, lit_len)` and `cli_starts_with(Arg, AN, arg_len, Prefix, PN, pre_len)` (byte-exact), `cli_is_flag(Arg, AN, arg_len)` (`1` when `arg_len >= 2` and `Arg[0] = '-'`, `--` included), `cli_find_eq(Arg, AN, arg_len)` (index of the first `=`, else `UINT64_MAX`), `cli_parse_u64(Arg, AN, arg_len, OutVal:region_mut<u64,1>) -> u64`: `1` with the value for 1..20 decimal digits that fit in `u64` (leading zeros allowed), else `0` with `OutVal[0] = 0` (no sign, no whitespace, no overflow).

---

## Stage C Surface Syntax, Ergonomics & Spec Clarifications (`v0.4.9`)

All surface-syntax constructs below are lowered deterministically by the untrusted canonicalizer (`src/jot_desugar.hpp` in Stage 0, `tools/common/desugar.jots` in pure-`.jots` tools) into 100% canonical `L0..L3` `.jots` BEFORE verification; existing canonical files take a zero-overhead bypass and every desugared file still passes the exact same Minimal TCB and `JOT-HYBRID/8` checks.

- **Line comments**: `// ...` outside `"..."` string literals is stripped (preserving line numbers).
- **Compile-time scalar constants**: `@const u64 HEADER_SIZE = 44` (also `i64`, `u32`, `i32`; decimal or `0x` hex). Substituted at whole-identifier boundaries outside strings.
- **Named layouts, enums, and static sub-region slices**:
  - `@layout Hdr { magic:0, size:8, flags:16 }` expands `Hdr.magic -> 0`, `Hdr.size -> 8`, `Hdr.flags -> 16`, and auto-generates `Hdr.SIZE -> 24` unless explicitly specified.
  - `@enum State { IDLE=0, RUN, DONE=10 }` expands `State.IDLE -> 0`, `State.RUN -> 1`, `State.DONE -> 10`.
  - `@slice Payload = Buf[64, 1024]` expands `Payload.BASE -> 64`, `Payload.LEN -> 1024`, `Payload.END -> 1088` — use this pattern to partition a single region cleanly without exceeding the 8-region ABI limit.
- **Native `f32` / `f64` constant tables**: `@const f32 COEFF = [1.0, -2.5, 0.25]` and `@const f64 WEIGHTS = [0.5, 3.141592653589793]` lower deterministically to IEEE-754 little-endian `@const bytes <Name> = hex(...)`.
- **`const.load<T>(TBL, idx)` indexing rule**: `idx` is always an **element index** (byte offset `idx * sizeof(T)`), NOT a raw byte offset. For `@const f64 WEIGHTS = [a, b, c]`, `const.load<f64>(WEIGHTS, 1)` loads `b` (bytes `8..15`), and `const.len(WEIGHTS)` returns the raw byte length (`24`).
- **Surface infix expressions**: `%y:f64 = eval(a * b + c)` and `%k:u64 = eval((a + b) * c ^ 7)` expand left-to-right with standard operator precedence (`|` < `^` < `&` < `<<`,`>>` < `+`,`-` < `*`,`/` < unary `-` < parens) into canonical SSA temps without reassociating floating-point operations.
- **Automatic stack bound inference**: `proof.stack_bound(auto)` inside `@fn` computes a conservative 64-byte-aligned transitive stack bound from `local.buf` allocations and `call.direct` callees (still certified against `abi.call_graph(max_stack_bytes=...)`).
- **`wave.switch` & cast ergonomics**:
  - Direct parameter switch `wave.switch (p)` (without `%` prefix) is automatically bound to a temporary `%__swN:u64 = iadd(p, 0)`.
  - Multi-value case arms `wave.case 1, 2, 3 { ... }` expand into canonical single-value `wave.case` arms.
  - `%u:u32 = cast.f64_to_u32_trunc(%x)` lowers to exact saturating IEEE-754 unsigned 32-bit truncation (`[0, 4294967295]`, NaN -> `0`) across all 6 target architectures.
- **Debug source-line trace & proof-carrying LICM**:
  - `jot run unit.jots --trace-lines [--json]` prints `.jotmap`-attributed function/source-line provenance spans alongside execution telemetry.
  - `jot opt` (`JOT-SUPEROPT/1`) performs proof-carrying Loop-Invariant Code Motion (LICM) + constant folding + CSE + DCE under strict L0 `@axiom` digest pinning (line-capacity fail-closed above 16,384 lines).

## v0.5.0 & v0.5.1 Additions (Soundness, SIMD, Scale, UTF-8, FFI & Silicon Probe)

- **Static & Hybrid Soundness (`jotverify`, `jothybrid`)**:
  - `region.slice_mut` requires a mutable parent region (`region_mut` / `local_mut`); `const.load` dynamic indices require a dominating bounds fact.
  - `region.slice` / `region.slice_mut` results can be passed directly into `cap.*` operations (`cap.stdio_write`, `cap.fs_fd_write`, `cap.arena_*`) with full `jothybrid` parity.
  - Pure `@cap.grant(none)` `pe-exe` and `elf-exe` binaries with helper `@fn`s verify cleanly under `jothybrid` (no false `tcb.branch_target`).
  - `jotverify` strictly rejects unknown `proof.*` clauses (`ir.unknown_op`), FP ops on integer types (`ir.type_mismatch`), return-type mismatches (`ir.type_mismatch`), and same-function SSA redefinitions across closed scopes (`ir.dup_ssa`).
  - `cap.win_present` statically checks framebuffer extent `>= width * height`; `ensures` postconditions fail closed in pure units and are also checked in capability-bearing units.
  - Bare-metal HAL capabilities (`cap.hal_ring3_exec`, `cap.hal_blk_rw`, `cap.hal_fb_blit`, `cap.hal_net_tx`, `cap.hal_net_rx`, `cap.hal_input_poll`) are fully recognized by `jotverify` (including `lib/net_baremetal.jots`).
- **SIMD, Casts & Dispatch (Full Parity in Stage 0 + Pure `jotbuild` + `jothybrid`)**:
  - `flog.fast(%x)` (scalar `f32` and `v<8,f32>`), `vec.shuffle(%v, imm8)` (`v<8,f32>`, `v<4,f64>`, `v<8,u32>`, `v<8,i32>`), `cast.v8f32_lo_to_v4f64`, `cast.v8f32_hi_to_v4f64`, `cast.v4f64_to_v8f32`, and vector shifts `bit.shl` / `bit.shr` / `bit.sar` on `v<8,u32>` / `v<8,i32>`.
  - `cast.f32_to_f16`, `cast.f16_to_f32` (exact IEEE-754 RNE), `cast.i32_to_f64`, `cast.u64_to_f32`, `cast.u64_to_f64`, `cast.f32_to_u64_trunc`, `cast.bitcast_*(literal)`, and literal-first `cmp.*(lit, x)`.
  - `call.table(%idx, [fn0, fn1, ...], args...)` bounded static jump-table dispatch in Stage 0, pure `jotbuild`, and `jothybrid`.
- **Scale, DCE & Diagnostics**:
  - `jotbuild` verified code ceiling: **2 MiB** (`2,097,152` bytes), with reachability dead-code & dead-`@const`-table elimination.
  - `jothybrid` limits: **262,144** certified instructions, **2,048** region slots (`@const` + `local.buf` + params), and explicit `[counter actual/limit]` diagnostics when capacity is reached.
  - `jotbuild --diag` reports exact reason + `actual > limit` for `ERROR 5` / `ERROR 7` / `ERROR 8` (e.g. `code_bytes`, `ffi_callbacks 65 > 64`, `local_vars`, `ir_nodes`, `functions`, `stack`, `call_depth`, `wcet`).
  - `jotdesugar`: **16 MiB** source buffer, up to **4,096** `@const` / `@enum` / `@layout` entries (fail-closed on overflow), and clean `--tree -o <out_dir>` import-tree expansion without leaving `*.ds.tmp.jots` files in the source tree. Duplicate relative `@import` paths are normalized and deduplicated by canonical path + SHA-256 content hash.
- **Capabilities, Windows UTF-8, FFI & Standard Library**:
  - **Windows UTF-8 paths**: All file, directory, and process capabilities (`fs_*`, `mmap_open_ro`, `ffi_open`, `proc_spawn`, `self_exe_path`, `args_copy`) convert UTF-8 cleanly via `MultiByteToWideChar` / `*W` Win32 APIs.
  - **Safe `proc_spawn`**: Rejects `.cmd` / `.bat` metacharacters (`& | < > ^ % ! \r \n`) with fail-closed `kCapDenied`.
  - **FFI upgrades**: Up to **64** C ABI callbacks per unit, **12**-argument callbacks (stack args `arg4..arg11` preserved cleanly on Win64 & SysV), and `cap.ffi_open` handle deduplication by canonical library path.
  - **`cap.self_exe_path(Out, cap)`** (`@cap.grant(fs_read)`): Writes the running executable's UTF-8 path into `Out`.
  - **`lib/strconv.jots`**: 0-ULP IEEE-754 `strconv_parse_f64` (exact BigInt tie-to-even + `< 1e-323` subnormal handling).
- **Hardware Probe & Profile-Driven Build (`M-2`)**:
  - `cap.cpu_probe(Out, cap)` (`@cap.grant(none)` or any unit — read-only CPUID/topology query returning vendor, ISA mask, cores, and L1D/L2/L3 cache geometry).
  - `jot probe [--json]`: Pure-`.jots` microarchitectural probe emitting `jot.probe/1` JSON (CPUID features, cache sizes, live FMA latency/throughput & cache bandwidth, recommended GEMM tile and `@silicon[...]` target).
  - `jot build unit.jots [--portable | --cpu portable|native | --silicon-profile <host.json>] [--emit-source <out.jots>]`: As of `v0.5.5`, local native x86-64 builds (`dll`/`pe-exe`/`coff` on Windows; `elf-so`/`elf-exe`/`elf-obj` on Linux) automatically probe the host CPU, specialize `@silicon[...]`, and widen eligible SIMD loops (256-bit → 512-bit AVX-512F with `wave.if` residual) under pinned `L0 @axiom` + independent verification. Pass `--portable` (or set `JOT_PORTABLE=1`) whenever building redistributable / cross-machine / reproducible binaries; cross-OS formats, `elf-kernel`, and cross-ISA targets (`arm64`, `rv64`, `ptx`, `spirv`, `wasm`) remain automatically portable.
  - **Auto-widening soundness**: Elementwise loops (`v<8,f32>` → `v<16,f32>`, `v<4,f64>` → `v<8,f64>`) widen under both `strict_ieee` and `bounded_reassoc` (0-ULP bit-exact); single-accumulator reductions (`reduce.add`) widen **only** under `bounded_reassoc` (never under `strict_ieee`), inserting `abi.spill_frame(auto, max_scratch=256)` if absent. Both `jot build` and `jot specialize` fall back cleanly to `@silicon`-only / baseline if any unit constraint (e.g. tight `proof.wcet_cycles`) rejects the widened candidate, and `--emit-source <out.jots>` writes the exact verified IR for `jothybrid`.

## v0.5.2 Additions (LLM/GPU Usability, PTX Parity & Modular Verification)

- **Surface Sugar & Ergonomics (`jotdesugar` & Stage 0)**:
  - **Side-effect discard**: `_:T = <rhs>` (e.g. `_:u64 = cap.stdio_write(Msg, 5)`) and `wave.drop(<expr>)` desugar deterministically into unique dummy SSA bindings.
  - **Multi-line signatures**: Multi-line `@axiom` and `@fn` parameter lists are joined while preserving exact 1-based source line numbers for diagnostics.
  - **UTF-8 BOM tolerance**: Leading UTF-8 BOM (`EF BB BF`) is transparently skipped by Stage 0 and pure parsers, desugarers, and `jotc_ptx` lexers/TCBs.
  - **Include paths & auto stack**: `jotdesugar` supports `-I <dir>` and `$JOT_LIB_PATH`; `proof.stack_bound(auto)` computes conservative Win64/SysV stack bounds across `@import` graphs; `jot verify <file> --only <fn>` resolves `@import "lib/..."` cleanly.
- **Diagnostics & Modular Hybrid Verification**:
  - `ir.dup_ssa` detects function-wide cross-branch SSA redefinitions and reports `(first defined at line <L1>)` in both Stage 0 and pure `jotverify`.
  - Pure `jothybrid` accepts `--only <fn>` (alias of `--fn`), `--step-limit <N>`, and `--allow-deferred` (also forwarded by `jot verify`).
- **PTX Op Parity (Stage 0 & Pure `jotc_ptx`)**:
  - `flog.fast` lowers to 0-ULP `strict_ieee` (matching CPU `LogFast`) or `lg2.approx.f32 * ln2` under `bounded_reassoc` (strictly gated by `allow_approx` in `JOT-PTX-CERT/1`).
  - Full PTX support for `cast.u32_to_f32`, `cast.u64_to_f32`, `cast.u64_to_f64`, `cast.i64_to_f32`, `cast.u32_to_f64`, `cast.f32_to_u32_trunc`, `cast.f32_to_u64_trunc`, `cast.f64_to_u64_trunc`, `cast.bitcast_{f32_to_u32,u32_to_f32,f64_to_u64,u64_to_f64}`, and `true` / `false` / `const.bool` literals.

## v0.5.3 Additions (Pure Zero-Trust GPU Runtime, PTX TensorCore/WarpShuffle & General `jot morph --swap`)

- **`G-2` — Pure `jotc_ptx` TensorCore MMA, `cp.async` & Warp Shuffle**:
  - Both Stage 0 and pure `jotc_ptx` support `gpu.mma_m16n8k16_bf16`, `gpu.mma_m16n8k16_f16` (requiring `sm_80+` / `sm_89`), `gpu.cp_async_commit()`, `gpu.cp_async_wait_all()` (`cp.async.wait_group 0;`), `gpu.shfl_xor(%v, lane_mask)`, and `gpu.shfl_down(%v, delta)`, independently certified by `JOT-PTX-CERT/1`.
- **`G-1` — Pure-Toolchain & Standalone `@cap.grant(gpu)` + Pre-Loaded PTX Runtime**:
  - `@cap.grant(gpu)` is supported end-to-end across Stage 0, pure `jotverify`, pure `jotbuild` (`pe-exe`/`elf-exe`), and pure `jothybrid` (Tier 1/2/3).
  - Pre-loaded low-overhead GPU ops (`CapOpId 113..117`):
    - `cap.gpu_load_ptx(PtxBuf, len) -> mod_handle` (verifies once with `JOT-PTX-CERT/1` / standalone PTX gate; fails closed with `~0ULL` / `cap.gpu_cert_denied`).
    - `cap.gpu_launch(mod_handle, ArgsBuf, arg_count, grid_packed, block_packed) -> threads` (up to **16 args**; `kind 0=u64, 1=RO buf, 2=RW buf, 3=f32, 4=u32, 5=f64`; VRAM byte sub-slice offsets via `(byte_off << 8) | kind`; rejects overlapping same-offset RO/RW with `cap.gpu_alias`).
    - `cap.gpu_sync() -> 0`, `cap.gpu_memset32(buf_handle, elem_off, u32_val, elem_count) -> elem_count`, `cap.gpu_unload(mod_handle) -> 0`.
  - Dynamic CUDA (`nvcuda.dll` / `libcuda.so.1`) with deterministic CPU fallback when `CUDA_VISIBLE_DEVICES=-1`.
- **`M-5` (`D-2b`) — General-Purpose `jot morph --swap`**:
  - `jot morph --swap <baseline.jots> <candidate.jots> [--json]` works for any self-contained user `@unit` in both Stage 0 and pure `jotmorph` / `jot`: pins `L0 @axiom` (`JOT-AXIOM/1` digest), rejects axiom changes before compiling (`morph.axiom_mismatch`), runs full IR + TCB + Hybrid verification + W^X `RW -> RX` sealing, and emits `jot.morph.swap/1` JSON.


