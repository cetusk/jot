# Migrating Existing Software to 100% Pure `jot`

This guide documents the end-to-end engineering methodology for replacing legacy C / C++ / Rust / Python / JavaScript systems with **100% pure-`.jots` zero-libc, zero-LLVM, zero-trust verified executables and bare-metal kernels** — eliminating every non-`jot` bottleneck in the stack.

---

## 1. Architecture Shift: Eliminating Non-`jot` Bottlenecks

Conventional software stacks inherit hidden runtime bottlenecks (garbage collectors, libc/malloc locks, virtual dispatch tables, opaque kernel wrappers, browser DOM/JS overhead, unbounded recursion). Pure-`jot` replaces each layer with statically certified primitives:

| Legacy Pattern | Pure-`jot` Replacement | Verified Reference |
|---|---|---|
| `malloc` / GC object graphs | Fixed-extent `region` / `local.buf` + `cap.arena_*` | `lib/dynvec.jots`, `lib/ecs.jots`, `lib/kv.jots` |
| Unbounded event loops (`while (true)`) | **Bounded-Tick Architecture**: 16-slot deterministic ring + FNV-1a state digest + `proof.wcet_cycles` | `lib/tick.jots`, `examples/mod_app_{input,render}.jots` |
| Recursion / function pointers | Acyclic `@fn` call graphs (`abi.call_graph(..., acyclic=true)`) + `call.table` CFI | `stage1/jotc.jots`, `examples/x509_verify_chain.jots` |
| Monolithic builds / slow whole-program checks | `@import`-aware compositional Merkle DAGs (`jot link`, `JOT-COMP-CERT/1`, $O(\Delta)$ cache) | `examples/app_modular_tick.jotg` |
| Blocking POSIX/Win32 I/O or `liburing` | Standalone zero-libc `cap.io_ring_*` (`io_uring` 425/426/427 `IORING_REGISTER_BUFFERS` / Win32 `IOCP`) | `examples/cli_async_io_ring_fixed.jots` |
| External OpenSSL / curl / zlib / PNG | Pure-`.jots` RFC 8446 TLS 1.3 + X.509 v3 PKI + DEFLATE + PNG + HTTP | `lib/{crypto,x509,tls13,deflate,png,http}.jots` |
| Browser DOM / Electron / JS UI | Zero-JS ARGB32 window chrome & strict RFC 3629 UTF-8 text compositor | `lib/utf8.jots`, `lib/text2d.jots` |
| Linux + libc + Wayland + drivers | Single zero-linker `proof.zero_alloc()` ELF64 microkernel (`jot OS v8`) | `examples/jot_os_kernel_v8.jots` |
| LLVM / NVCC / glslang | 100% pure-`.jots` 6-backend toolchain (`x86-64`, `ARM64`, `RV64+RVV`, `PTX`, `SPIR-V 1.3`, `Wasm 1.0`) | `stage1/jotc.jots`, `tools/jotc_*.jots` |

---

## 2. Six-Step AI-Native Migration Workflow

The pure-`.jots` `jot migrate` tool (`tools/jotmigrate.jots`, built directly by zero-C++ `jotc2`) automates scaffolding and bit-exact differential equivalence verification against your existing implementation:

### Step 1 — Capture Reference Oracle Vectors
Run your existing legacy program on representative and adversarial edge-case inputs and capture its exact binary output (`legacy_ref.bin`).

### Step 2 — Generate a Verified 4-Layer Skeleton
```bash
jot migrate --scaffold my_filter -o my_filter.jots --json
```
`jot migrate --scaffold` emits a complete `@module` / `@unit` / `@axiom` / `@topology` / `@wave` / `@silicon` unit with `proof.zero_alloc()`, `proof.wcet_cycles`, `region.disjoint`, `proof.align`, and `proof.hazard_free` that passes `jot verify` immediately out of the box.

### Step 3 — Lift Business Logic into Pure `L0 @axiom` + `L2 @wave`
- Express inputs/outputs as explicit `region` / `region_mut` extents.
- Replace string/text handling with `lib/utf8.jots` and `lib/strconv.jots`.
- Replace unbounded loops with `lib/tick.jots` Bounded-Tick steps and explicit `proof.terminates(max_steps = ...)`.
- Decompose large subsystems into independent `.jots` modules linked via a `.jotg` compositional graph manifest.

### Step 4 — Formally Verify & Compositional Link
```bash
jot verify my_filter.jots
jot link app.jotg --json              # JOT-COMP-CERT/1 O(delta) Merkle proof linking
jot opt my_filter.jots --write my_filter.opt.jots   # JOT-SUPEROPT/1 proof-carrying superoptimization
```
For GPU or cross-ISA targets, verify and emit directly through the pure-`.jots` toolchain:
```bash
jot build my_filter.jots --arch arm64 -o my_filter.arm64.elf
jot build my_filter.jots --arch rv64  -o my_filter.rv64.elf
jot build my_filter.jots --arch spirv -o my_filter.spv
jot build my_filter.jots --arch ptx   -o my_filter.ptx
jot build my_filter.jots --arch wasm  -o my_filter.wasm
```

### Step 5 — Prove Bit-Exact Equivalence Against Legacy Oracle (`JOT-MIGRATE/1`)
Run the compiled pure-`.jots` binary on the same inputs to produce `jot_cand.bin`, then prove byte-for-byte & FIPS 180-4 SHA-256 equivalence:
```bash
jot migrate --diff legacy_ref.bin jot_cand.bin --json
```
- **Exit `0` (`EQUIVALENT`)**: Exact length, 0 differing bytes, and matching SHA-256 digests.
- **Exit `1` (`DIVERGENT`)**: Pinpoints `diff_bytes`, exact `first_diff` byte offset, and both SHA-256 digests so an AI agent or engineer can repair the divergence deterministically.

### Step 6 — Cut Over to Zero-Libc Standalone AOT or Bare-Metal Kernel
```bash
# Standalone zero-libc OS executable (Windows PE or Linux ELF, incl. native io_uring / IOCP async I/O):
jot build my_app.jots --format pe-exe  -o my_app.exe
jot build my_app.jots --format elf-exe -o my_app

# Bare-metal zero-linker x86-64 microkernel (W^X, Ring-3 IPC, VirtIO-blk/net DMA, Bochs VBE LFB):
jot build my_os.jots --format elf-kernel -o my_os.elf
```
Once `jot migrate --diff` passes across the full corpus and `jot verify` / `jot link` certifies every unit, delete the legacy implementation permanently.
