# jot Phase 2.5 Specification — Standalone AOT Native Emitters (`jot build`: PE/COFF `.obj`/`.dll`, ELF64 `.o`/`.so`, C/Rust FFI Headers) & Generic `@wave` SSA → ARM64 NEON Compiler

Phase 2.5 completes the 5-part general-purpose systems language foundation (Phase 2.1 → 2.5), giving `jot`:
1. **Zero-dependency standalone AOT native artifact generation** (`jot build`) — emitting directly loadable Windows PE32+ `.dll`, linkable Windows COFF `.obj`, directly `dlopen`-able Linux ELF64 `.so`, linkable Linux ELF64 `.o` (`EM_X86_64` & `EM_AARCH64`), and verified C23 / Rust FFI bindings with **zero LLVM and zero external assembler/linker**.
2. **Complete generic `@wave` SSA → ARM64 (AArch64 NEON) compiler** (`src/jot_arm64_wave_compiler.hpp`) backed by an upgraded independent ARM64 Minimal TCB + AArch64 emulator (`src/jot_arm64_tcb.hpp`), bringing cross-ISA x86-64 / ARM64 compilation and verification to all pure compute Phase 1, 2.1, 2.2, and 2.3 (`stdlib/*.jots`) units.

---

## 1. Standalone AOT Native Emitter (`src/jot_aot_emit.hpp`)

Every emitted binary artifact is generated **strictly from a TCB-certified (`JOT-CERT/6`) and 3-tier hybrid-verified (`JOT-HYBRID/8`) unit** (or ARM64 TCB-certified unit for `EM_AARCH64`), embedding its cryptographic provenance (`sha256_ir`, `sha256_code`, `cert_digest`, schema tags) in a dedicated read-only metadata section (`.jotcert` on PE/COFF, `.note.jot.cert` on ELF64).

### 1.1 Supported Output Formats
| CLI `--format` | Target OS / Arch | Artifact | Loading / Linking Contract |
| :--- | :--- | :--- | :--- |
| `coff` | Windows x86-64 | Relocatable COFF `.obj` (`IMAGE_FILE_MACHINE_AMD64`) | Links directly with `link.exe` / `cl.exe` / `lld-link`; exports `jot_<unit>` (Win64 C ABI) |
| `dll` | Windows x86-64 | Standalone PE32+ `.dll` (`IMAGE_FILE_MACHINE_AMD64`) | Directly loadable via `LoadLibraryW` + `GetProcAddress("jot_<unit>")` with **zero external linker**; `DYNAMIC_BASE | NX_COMPAT | HIGH_ENTROPY_VA`; exports `jot_<unit>`, `jot_<unit>_cert_digest`, `jot_<unit>_ir_root` |
| `elf-obj` | Linux x86-64 / ARM64 | Relocatable ELF64 `.o` (`ET_REL`, `EM_X86_64` or `EM_AARCH64`) | Links directly with `gcc`/`clang`/`ld`; exports `jot_<unit>` (SysV AMD64 C ABI or AAPCS64 C ABI); `.note.GNU-stack` non-exec |
| `elf-so` | Linux x86-64 | Standalone ELF64 `.so` (`ET_DYN`, `EM_X86_64`) | Directly loadable via `dlopen` + `dlsym("jot_<unit>")` with **zero external linker**; `PT_LOAD` RX + `PT_LOAD` RO + `PT_DYNAMIC` + `PT_GNU_STACK` RW |

### 1.2 Standalone AOT C-ABI Wrapper Thunk (`jot_<unit>`)
Pure `@cap.grant(none)` units compiled by `jot` accept `(p0, p1, p2, r9=&KernelCtx)` (Win64 ABI) where `KernelCtx` holds `rodata = &abi::kRodata` and `arg[0..6]`.
To allow plain C / C++ / Rust callers to invoke `jot_<unit>(p0, p1, ..., pk)` with **zero `jot` runtime dependency**:
- The emitter prepends a tiny, deterministic **AOT C-ABI wrapper thunk** as the public symbol `jot_<unit>` calling the 64B-aligned verified kernel body `__jot_body_<unit>`:
  - **Windows PE/COFF (`coff`, `dll`)**: Accepts standard Win64 C ABI args (`rcx, rdx, r8, r9` / `xmm0..3` + stack slots `[rsp+40+8*k]` for args 4..6), builds an aligned `KernelCtx` on the stack, loads `rodata` via RIP-relative `lea rax, [rip + disp32]` pointing to `.rdata` `kRodata`, populates `ctx.arg[0..6]`, sets `ctx.watchdog_flag` to a read-only zero qword in `.rdata`, forwards the first 3 args into `(rcx, rdx, r8)` (handling `f32`/`f64` scalar args via `vmovd`/`vmovq` to `arg[]` & registers matching `@wave` entry conventions!), sets `r9 = &ctx`, calls `__jot_body_<unit>`, restores frame, and returns in `rax`/`xmm0`!
  - **Linux ELF64 x86-64 (`elf-obj`, `elf-so`)**: Accepts **standard System V AMD64 C ABI args** (`rdi, rsi, rdx, rcx, r8, r9` + `xmm0..xmm7`), saves Win64 non-volatile registers not preserved by SysV (`rsi, rdi, xmm6..xmm15`), builds `KernelCtx` with RIP-relative `.rodata` `kRodata`, dispatches into `__jot_body_<unit>` in Win64 register order, restores all registers cleanly, and returns in `rax`/`xmm0`! Plain Linux C code calls `jot_<unit>(...)` with zero `__attribute__((ms_abi))`!
  - **Linux ELF64 ARM64 (`elf-obj --arch arm64`)**: Accepts **standard AAPCS64 C ABI args** (`x0..x7`, `v0..v7`), sets `x_ctx` if needed, and branches directly into the verified ARM64 NEON code!
- Capability-gated units (`@cap.grant(...) != none`) are cleanly rejected by standalone AOT `jot build` (with a clear diagnostic `"aot.requires_pure_unit"`) unless future capability-host linking is enabled, preserving zero-ambient-authority guarantees!

### 1.3 C23/C++23 & Rust FFI Header Generation
- **`--emit-c-header <path.h>`**:
  - Header guard, `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, embedded provenance comment (`unit`, `sha256_ir`, `sha256_code`, `cert_digest`, `hybrid_schema`).
  - Topologically sorted `@type struct` and `@type enum` definitions with `_Alignas` / `alignas` and `_Static_assert` / `static_assert` checking `sizeof`, `alignof`, and every `offsetof`!
  - `extern "C"` prototype `RetType jot_<unit>(...);` plus `extern const uint8_t jot_<unit>_cert_digest[32];` and `extern const uint8_t jot_<unit>_ir_root[32];`!
- **`--emit-rs <path.rs>`**:
  - Provenance doc comments, topologically sorted `#[repr(C, align(A))]` structs and tagged-union enums with compile-time `const _: () = assert!(core::mem::size_of::<T>() == S);` checks!
  - `unsafe extern "C" { pub fn jot_<unit>(...) -> RetType; }`!

---

## 2. Full Generic `@wave` SSA → ARM64 (AArch64 NEON) Compiler

### 2.1 ARM64 Encoder & Minimal TCB + Emulator Extensions (`src/jot_arm64_encoder.hpp`, `src/jot_arm64_tcb.hpp`)
Extend the independent ARM64 encoder, decoder, Minimal TCB, and AArch64 emulator to cover the full Phase 2.1–2.3 compute ISA while preserving 100% of existing ARM64 TCB security invariants (`no_svc`, `no_indirect_branch`, `no_unverified_stack`, AAPCS64 callee-saved preservation):
- **Scalar 64-bit FP (`f64`) & 2-wide NEON (`v<2,f64>`)**: `fadd`/`fsub`/`fmul`/`fdiv`/`fsqrt`/`fmadd`/`fabs`/`fneg`/`fminnm`/`fmaxnm`/`fcmp`/`fcsel`/`scvtf`/`fcvtzs`/`fcvt`/`fmov` (both `s` 32-bit and `d` 64-bit, plus NEON `2d` vector `fadd.2d`/`fmla.2d`/`faddp.2d`/`ldr q`/`str q`/`dup.2d`).
- **Full Integer / Bitwise / Byte / Halfword / Word**: `ldrb`/`strb`, `ldrh`/`strh`, `ldr`/`str` (32/64-bit, reg-offset & scaled-offset), `sxtb`/`sxth`/`sxtw`/`uxtb`/`uxth`, `and`/`orr`/`eor`/`mvn`/`lslv`/`lsrv`/`asrv`/`ubfm`/`sbfm`/`rbit`/`clz`/`rev`, `mul`/`madd`/`msub`, `udiv`/`sdiv`, `cmp`/`tst`/`cset`/`csel`, `b.cond`/`cbz`/`cbnz`/`b`.
- **AAPCS64 Verified Structured Spill Frame & Direct Calls (`bl`)**:
  - Canonical prologue: `stp x29, x30, [sp, #-F]!` (or `sub sp, sp, #F` + ascending `stp x19, x20, ...` / `stp d8, d9, ...`, 16-byte aligned `F <= 4096`) and matching canonical reverse epilogue before every `ret`!
  - Body `[sp, #imm]` accesses strictly bounded inside the scratch region `[saved_end, F)` (zero `add reg, sp, #imm` stack-address leaks!).
  - Multi-function `@module` support in ARM64 Minimal TCB: direct `bl rel26` targeting registered helper `@fn` offsets (16B/64B aligned), 3-color DFS acyclicity proof (`cfi.arm64_call_cycle`), call-depth & worst-case stack bound `<= 4096 B`!
  - Full AArch64 emulator support for all newly added instructions, spill frames, and `bl`/`ret` call stacks (with AAPCS64 `x19..x28, d8..d15, sp` preservation verified on every run!).

### 2.2 Generic ARM64 `@wave` Compiler (`src/jot_arm64_wave_compiler.hpp`)
Compiles **any pure `@wave` SSA unit or `@module`** directly from `UnitIR` → AArch64 machine code (zero per-kernel templates!):
- Supports all Phase 1, Phase 2.1, Phase 2.2, and Phase 2.3 pure compute features:
  * All scalar types (`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`), `@type struct` / `@type enum`, `v<8,f32>` (2×NEON `4s`), `v<4,f64>` (2×NEON `2d`), `mask<8>`/`mask<4>`, `load.masked`/`store.masked` (scalar-predicated tail!).
  * `wave.for`, `wave.if`/`wave.else`, `wave.switch`/`wave.case`/`wave.default` (direct branches, zero jump tables!), `wave.while` with mandatory hardware `max_steps` counter!
  * `udiv/urem/sdiv/srem.checked` (explicit divisor == 0 & `INT_MIN / -1` fallback guards matching x86-64 bit-for-bit!).
  * Automatic AAPCS64 callee-saved register allocation & `[sp, #off]` scratch spilling!
  * Multi-function `@module` + `@fn` + `call.direct` (`bl rel26`) into a single contiguous code buffer with `Arm64FunctionSpan` metadata!
- **Cross-ISA Target**: All **6 existing ARM64 units** PLUS all **14 Phase 2.1 / 2.2 / 2.3 pure compute units** (`dot_f64`, `norm_l2_f64`, `vec3_scale_aos`, `fnv1a_hash_u8`, `result_sum_enum`, `binary_search_u64`, `eval_bytecode_switch`, `multi_acc_spill_f64`, `modular_hash_pipeline`, `vec_push_filter_u64`, `str_utf8_search`, `hashmap_u64`, `ringbuf_u64`, `sort_shell_u64`) = **20/20 pure compute units TCB-VERIFIED AND EMULATOR-MATCHED AGAINST NATIVE x86-64!!**

---

## 3. CLI (`jot build`), Human-View Projector & Bench Integration

- **`jot build <file.jots> --format <coff|dll|elf-obj|elf-so> [--arch <x86_64|arm64>] -o <out> [--emit-c-header <h>] [--emit-rs <rs>]`**:
  - Parses, verifies IR, compiles, certifies (`JOT-CERT/6` or ARM64 TCB), hybrid-verifies (`JOT-HYBRID/8` for x86-64), emits the native artifact + optional C/Rust FFI headers, and prints artifact size, exported symbols, and embedded certificate digest!
- **Human-View Projector (`src/jot_projector.hpp`)**:
  - Automatically displays live side-by-side **x86-64 AVX2 vs ARM64 NEON** sections (lowering, code size, instruction count, ARM64 TCB certificate, AAPCS64 frame/call-graph, emulator parity!) for all 20 ARM64-supported units (`examples/` + `stdlib/`), reserving "unavailable" only for x86-64-only template/capability units (`filter_gt_f32*`, `gemm_micro_6x16_f32`, `cap_*`, `watchdog_*`)!
- **`jot bench` / `jot bench --json` (`"phase2_5"`)**:
  - Emits a real standalone native library (`.dll` on Windows, `.so` on Linux) for canonical pure units (`dot_f64`, `eval_bytecode_switch`, `modular_hash_pipeline`, `sort_shell_u64`), loads it natively via `LoadLibraryW` / `dlopen` (zero external linker!), executes exported `jot_<unit>` symbols, and checks exact output parity + exported `cert_digest` / `ir_root`!
  - Compiles, ARM64-TCB-verifies, and emulates all **20/20 pure ARM64 units**, verifying cross-ISA parity against native x86-64!
