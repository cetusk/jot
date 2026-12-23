# Phase 4.8.5 Specification: Full Pure-`.jots` Self-Hosted Toolchain (Stage 0 Minimalization)

Phase 4.8.5 eliminates practical runtime and developer dependence on the Stage 0 C++23 compiler across **every target and every toolchain layer** (`x86-64`, `ARM64 NEON`, `NVIDIA GPU PTX`, canonical formatter/bijection, Human-View projector, confined AOT builder + `.jotmap`/FFI emitter, and IR/contract/bounds/SAT-SMT formal verifier) — leaving Stage 0 strictly as the initial bootstrap seed (`jot0`) and third-party cross-check oracle / test harness.

**Core Architectural Invariants**:
1. **Zero-Trust Minimal TCBs Untouched**: Never relax any check in `jot_tcb.hpp`, `jot_arm64_tcb.hpp`, `jot_ptx_tcb.hpp`, `JOT-HYBRID/8`, or `JOT-S1-CERT/1`.
2. **Stage 1 Core Compiler Untouched**: `stage1/jotc.jots` (9-file set, `SHA-256(jotc2) == SHA-256(jotc3)`, `DISPATCH_*` parity, and Suite 50 Linux Peak RSS `<= 620 KiB` / `<= 1,620 KiB`) MUST remain completely unregressed.
3. **Self-Hosted Modular Toolchain (`tools/`)**: Every new tool is written in **100% pure `.jots`**, verifies cleanly under BOTH Stage 0 (`jot verify --no-cache`) and Stage 1 (`jotc2 --verify`), builds to standalone zero-libc `pe-exe` and static PIE `elf-exe` using **`jotc2` itself**, and produces bit-identical binaries and outputs across Windows and Linux.

---

## Execution Slices

| Slice | Deliverables | Primary Target |
|---|---|---|
| **4.8.5A** | `tools/jotfmt.jots` + `tools/jotview.jots` | Pure-`.jots` canonical formatter, `.jots`⇄`.jotb` bijection, `JOTB/1` Merkle root, Human-View projector & `--explain [--json]` |
| **4.8.5B** | `tools/jotbuild.jots` (+ `stage1_policy_config()` runtime blob) | Pure-`.jots` x86-64 builder with full `ExePolicy` (`--sandbox`, `--net-loopback-only`, `--env-allow`, `--max-parallel-threads`), `--emit-map` (`JOT-MAP/1`), `--emit-c-header`, `--emit-rs` |
| **4.8.5C** | `tools/jotverify.jots` (`tools/verify/*.jots`) | Pure-`.jots` static IR verifier: `verify_ir` contracts + bounds (`*_at`, dominating guards, `struct.*_elem`, `parallel.race_write`) + Higham FP depth + 1-UIP CDCL SAT / strashed AIG / QF_BV SMT prover with COI counterexamples |
| **4.8.5D** | `tools/jotc_ptx.jots` (`tools/ptx/*.jots`) | Pure-`.jots` zero-SDK GPU PTX compiler (all 5 `gpu_*.jots` + 4 cross-ISA 1D kernels, `sm_75..89`) + full independent `JOT-PTX-CERT/1` TCB verifier |
| **4.8.5E** | `tools/jotc_arm64.jots` (`tools/arm64/*.jots`) | Pure-`.jots` zero-linker AArch64 NEON compiler + full independent `JOT-ARM64-CERT/2` TCB verifier (incl. `Arm64WcetAnalyzer`) + `EM_AARCH64` `elf-obj` / `elf-so` / `elf-exe` emitter |
| **4.8.5 QA** | Suite 52 + `review_phase_4_8_5` (GPT-6.3 Astra) | Independent Dual-OS adversarial & Stage 0 vs pure-`.jots` parity verification across all 6 tools |

---

## Part A: Pure-`.jots` `tools/jotfmt.jots` & `tools/jotview.jots` (`Phase 4.8.5A`)

### A1. `tools/jotfmt.jots`
- **Capabilities**: `@cap.grant(stdio, fs_read, fs_write, args)` (zero libc, zero external deps).
- **CLI Modes**:
  - `jotfmt <file.jots>` — emits canonical `.jots` bytes to stdout (LF only, byte-for-byte identical to Stage 0 `jot fmt <file.jots>`). Exit 0 on success, 2 on error (stderr `"jot fmt: <why>\n"`).
  - `jotfmt <file.jots> --json` — emits exact `schema: "jot.fmt/1"` JSON (`file`, `canonical`, `text` or `result: "ERROR"`, `error`).
  - `jotfmt <file.jots> --encode-jotb <out.jotb>` — encodes exact little-endian `JOTB` v1 binary (`"JOTB"`, `u16 1`, `u16 0`, `u32 ndir`, directives/statements with `u32`-length-prefixed strings), byte-for-byte identical to Stage 0 `serialize_jotb()`.
  - `jotfmt --decode-jotb <in.jotb>` — strictly decodes `.jotb` (enforcing min-size overflow bounds, max nesting 16, no trailing bytes, `validate_canonical`), emits canonical `.jots` to stdout (exit 2 on malformed `.jotb`).
  - `jotfmt <file.jots> --check-bijection` — parses `.jots` → encodes `.jotb` → decodes `.jotb` → formats `.jots` → asserts byte-identical round-trip + prints `BIJECTION OK merkle_root=<64-hex>` (exact `JOTB/1` Merkle root matching Stage 0 `merkle_root()`!).
  - `jotfmt <file.jots> --merkle-root [--resolve-imports]` — computes exact `JOTB/1` Merkle root (single file or with `@import` resolution matching Stage 0 `load_jots_with_imports`).
- **Formatting & Canonicality Parity**:
  - Printable ASCII `0x20..0x7E`, LF only, CRLF stripped on input, no comments or blank lines.
  - Interior whitespace collapsed outside `utf8("...")`; `utf8("...")` decoded and canonically re-encoded (`\n`, `\r`, `\t`, `\\`, `\"`, `\0`, printable ASCII literal, other bytes lowercase `\xhh`).
  - Exact directive spacing (`' '` before header only when `header[0] != '('`), 2-space indent per nesting level, max nesting depth 16.

### A2. `tools/jotview.jots` (modular under `tools/view/` if helpful)
- **Capabilities**: `@cap.grant(stdio, fs_read, args)`.
- **CLI Modes**:
  - `jotview <file.jots> [--format text|md|json] [--markdown|--md] [--json] [--explain] [--witness <file.json>]`
  - Loads `<file.jots>` with full `@import` resolution (matching Stage 0 / Stage 1 `lib/` lookup rules).
- **Standard Projection (`jot.projection/1`)**:
  - Audit header & badges (`unit`, exact `JOTB/1` `merkle_root`, `cap.grant`, `fp.mode`, Phase 2.3 `arena.reserve_va`/`borrow`/`pow2`/`bounds`, Phase 2.4 capabilities, real-time `zero_alloc`/`wcet_cycles`).
  - `@type` struct/enum layout table (name, kind/variant, field, type, offset, size, align).
  - Decompiled C++23 / mathematical audit pseudocode (`@const` tables, `@type` structs/enums with `static_assert(sizeof/alignof/offsetof)`, `@fn` helpers, entry function with preconditions & lowered `@wave` SSA).
  - Capability & Watchdog audit table (granted vs statically used vs unused grants, per-op call-site counts).
  - Static Call Graph summary (per-`@fn` `proof.stack_bound`, callees, depth, cumulative stack bound, leaf/inliner eligibility).
- **`--explain [--json]` (`schema: "jot.explain/1"`)**:
  - Outputs `schema`, `unit`, `merkle_root`, `wcet_budget_cycles`, inliner decision log (`caller`, `callee`, `call_line`, `inlined`, `skip_reason` matching Stage 0/1 inliner policy: `<= 24` stmts, `<= 8` args, leaf pure, no `cap.*`/`local.buf`/`while`/`switch`/SIMD/parallel worker), static proof-witness summary (and merges external `--witness` output from `tools/jotverify` when provided).

---

## Part B: Pure-`.jots` `tools/jotbuild.jots` — Full x86-64 `jot build` Parity (`Phase 4.8.5B`)

- **Goal**: Bring 100% of Stage 0's x86-64 `jot build` features into a pure-`.jots` compiler compiled & certified by `jotc2`, while leaving `stage1/jotc.jots` (9 files, 616/1,608 KiB RSS, `jotc2 == jotc3`) completely untouched.
- **Features**:
  1. **Confined Standalone Executables (`ExePolicy`)**:
     - `--sandbox <root>`, `--net-loopback-only`, `--env-allow <csv>`, `--max-parallel-threads <N>`, plus `--max-io-ops <N>`, `--max-io-mb <M>`, `--max-alloc-mb <M>`, `--diag`.
     - Emits exact 32-byte `ExePolicyBlock` + `sandbox_root` + NUL-terminated `env_allow` list in `.rodata` (matching `src/jot_aot_exe_runtime.hpp:125-204`).
     - Minimal C++ addition in `src/jot_aot_exe_runtime.hpp`: add `stage1_policy_config()` producing a single runtime-flag-dispatched policy runtime blob (checking `ExePolicyBlock::flags` dynamically for sandbox `openat O_NOFOLLOW` / `NtCreateFile OBJ_DONT_REPARSE`, loopback `127.0.0.0/8`, env allow-list, and max parallel threads), LZ77-compressed into `tools/build/` so `tools/jotbuild.jots` emits confined `pe-exe` and static PIE `elf-exe` with zero C++ at build time!
  2. **PC-to-Line Sidecar (`--emit-map`)**:
     - Records `(pc_offset, file_id, line)` provenance during code emission and writes an exact `JOT-MAP/1` binary sidecar `<out>.jotmap` (10B magic `"JOT-MAP/1\0"`, 32B `sha256_code`, unit name, file table, span table, ULEB128/SLEB128 delta-encoded rows respecting span boundaries, trailing 32B SHA-256) — 100% decodable by Stage 0 `decode_jotmap()`!
  3. **FFI Bindings (`--emit-c-header <h>` & `--emit-rs <rs>`)**:
     - For `dll` and `elf-so` builds, emits clean C23 header and Rust `extern "C"` bindings matching the unit's `@axiom` signature and provenance hashes.
  4. **Self-Certification**: All emitted x86-64 binaries pass `JOT-S1-CERT/1` (and Stage 0 `JOT-CERT/6` inspection where applicable).

---

## Part C: Pure-`.jots` `tools/jotverify.jots` — IR Contract, Bounds & CDCL SAT / BV-SMT Verifier (`Phase 4.8.5C`)

- **Goal**: Close the static-IR verification gap between Stage 1 `jotc --verify` and Stage 0, entirely in pure `.jots` compiled by `jotc2`.
- **Exact Scope** (what a `VERIFIED` verdict of `jotverify` covers, and what it does not):
  - **Covered — a static verifier of the source IR**: the `verify_ir` contracts and `@type` layouts, dominating guards, `cap.*_at` slices, `parallel.race_write` partitions, the Higham FP rounding-depth calculus, and the `tier2` obligations it discharges with its own CDCL SAT / QF_BV SMT prover (`proof.bounds`, `proof.affine_bounds`, `proof.terminates`, `proof.pow2` masks, `cap.*_at` slices).
  - **Not covered**: `jotverify` never sees machine code. The complete Stage 0 `JOT-HYBRID/8` — x86-64 machine-code translation validation, CFG / ranking checks of the emitted loops, and the emulator / reference-host differential runs — remains the role of Stage 0 as third-party oracle (`jot verify`), next to `JOT-S1-CERT/1` for the code `jotc2` emits.
  - **Deferred obligations are reported, never hidden**: an obligation the prover cannot decide (typically a loop-carried value without an invariant) is counted in the verdict line (`N smt queries: P proved, R refuted, D deferred`), in the JSON (`smt_deferred`) and listed as `"result": "deferred"` in the witness of `--json` / `--witness-out`. Stage 0 decides these. A `cap.*_at` slice may not be deferred: it is proved or the unit is rejected (`tier2.p24_cap_bounds`).
  - **`proof.bounds` is an obligation, not an axiom**: every claim is queried in program order. Only a claim proved UNSAT becomes a fact for the obligations it dominates; a refuted one rejects the unit (`tier2.p23_bounds_witness`), a deferred one is reported and assumed nowhere.
  - **Fail closed on capacity**: a unit that overflows a table (at most 2,047 `@fn`, 1,023 `@const`, the fact / definition / work tables of one `@fn`) is rejected as `verify.capacity`; it is never checked in part.
  - **Names are compared byte by byte**: hash tables only locate a name, so two SSA names with one hash can never share a proof.
- **Modular Structure (`tools/verify/`)**:
  1. **`verify_ir.jots` (Complete IR & Type Contract Verifier)**:
     - Canonicality & directive order/presence (`@import`, `@module`, `@unit`, `@cap.grant`, `@type`, `@const`, `@fn`, `@axiom`, `@topology`, `@wave`, `@silicon`).
     - Full `@type` struct/enum verifier (alignment pow2 `[1..64]`, size multiple of align, field alignment/bounds/no-overlap, enum tag uniqueness/alignment/payload bounds, explicit-stack DFS cycle rejection).
     - Complete `@axiom` verifier (`fp.mode`, `axiom.grounding`, `ensures writes(...)`, complete pairwise `region.disjoint` / `region.disjoint_all`, `proof.align`, `proof.size`, `proof.sealed`, `arena.reserve_va`, `proof.borrow` conflict check, `proof.pow2`, `proof.zero_alloc` & `proof.wcet_cycles` cap restrictions including `cap.last_error()`).
     - Complete `@topology`, `@silicon`, `@cap.grant`, `@const`, `@fn` checks (all 6 `hazard_free` tokens, `abi.call_graph`, `abi.spill_frame`, `ir.const_mutable`, `local.buf` size/escape, `byte.*_mask32` `+31` bounds).
  2. **`verify_bounds.jots` (Static Bounds, Guards, `*_at` Slices & `parallel.race_write`)**:
     - `IndexFacts` dominating-guard analysis (block-scoped unsigned `cmp.lt`, `select.scalar`, `bit.and` literal mask, `proof.bounds`, `proof.affine_bounds`; rejects signed `i64` guards, reversed/wrong cmp, `wave.else` leaks).
     - `struct.load_elem` / `struct.store_elem` dynamic index bounds (`K <= 4096`).
     - `cap.*_at` static slice bounds (`off + len <= |Buf|` for constants/loop counters and capacity-parameter check — statically rejecting unbounded `*_at` accesses like the Phase 4.8B `app_aead_chat` case!).
     - `parallel.race_write` cross-thread write-partition verification + transitive `@fn` -> `@wave` disjointness tracing.
  3. **`sat_smt.jots` (Pure-`.jots` 1-UIP CDCL SAT + Strashed AIG + QF_BV SMT Prover)**:
     - Self-provisioned flat arenas (`arena.reserve_va` 16–32 MiB): bump-allocated `u32` clause pool, intrusive linked 2-watched-literal lists, VSIDS binary max-heap, phase saving, Luby restarts, strashed AIG hash table, QF_BV bit-vector ops (`add`/`sub`/`and`/`or`/`xor`/`not`/`shl`/`shr`/`mul`/`ite`/`eq`/`ult`/`ule`/`slt`/`sle`), COI slicing, and concrete counterexample extraction!
     - Discharges `tier2.smt` proof obligations (`proof.bounds`, `proof.affine_bounds`, `proof.terminates`, `proof.pow2` `(x & (P-1)) < P`, `cap.*_at` non-wrap & bounds, `cap` mask `(req & ~granted) == 0`, checked-division guard safety, `wave.for`/`wave.while` step budgets).
  4. **`verify_fp.jots` (Tier 1 Higham FP Rounding-Depth Calculus)**:
     - `strict_ieee` enforcement (forbids `reduce.add`/unrolled SIMD fp reassoc and unlicensed `ffma`).
     - `bounded_reassoc` Higham rounding-depth interpreter `DepthInterp` checking `gamma_f32`/`gamma_f64` budgets (`k * u < 1`, precision match, depth `<=` declared budget).
- **CLI**:
  - `jotverify <file.jots> [--only <fn>] [--json] [--witness-out <path>]`
  - Prints `VERIFIED <unit> ...` (exit 0) or `REJECTED <unit> ...` with exact diagnostic codes & COI counterexamples (exit 1).
  - `--witness-out` refuses a path that names a source file of the unit (exit 2, see the output rule in the gates below).

---

## Part D: Pure-`.jots` `tools/jotc_ptx.jots` — Zero-SDK GPU PTX Compiler + `JOT-PTX-CERT/1` (`Phase 4.8.5D`)

- **Goal**: 100% pure-`.jots` zero-SDK GPU PTX compiler and independent `JOT-PTX-CERT/1` TCB verifier, compiled by `jotc2`.
- **Modular Structure (`tools/ptx/`)**:
  - `ptx_ir.jots`: parses GPU `@unit`/`@axiom`/`@topology`/`@wave`/`@silicon[nvidia.ptx_sm75|80|86|89]`, computes exact `ir_root`, `params_digest`, `disjoint_digest`, `PtxPolicy`.
  - `ptx_codegen.jots`: full GPU-native `@wave` lowering (all thread/grid intrinsics, shared tiles with static interval bounds proof, `bar.sync 0`, `gpu.warp_reduce_add`/`max` butterfly shuffles, `fexp.fast` `bounded_reassoc` vs `strict_ieee` Cody-Waite polynomial, structured control flow) + cross-ISA 1D CPU kernel auto-lowering + linear-scan register allocation + deterministic PTX 7.0+ text emission + 6-line `// JOT-PTX-CERT/1` artifact header.
  - `ptx_tcb.jots`: FULL independent `JOT-PTX-CERT/1` raw-PTX verifier:
    - Header/version/target/param/maxntid/shared/reg-limit checks & no `.local`/`.extern`.
    - Strict opcode whitelist, hazard bans (`trap`/`call`/`brx`), `allow_approx` check, exact register-class & byte-width operand type checking, direct `[S + disp]` shared OOB & alignment check.
    - Dominators, post-dominators, `ipdom`, Ferrante control-dependence, monotonic fixpoint barrier uniformity taint (fail-closed if non-convergent).
    - Per-warp 32-bank conflict abstract interpreter (`bottom`/`exact[32]`/`U+offset[32]`/`top`, divergent-merge widening at `ipdom`, lane-by-lane predicated instruction handling).
    - Irreducible-loop rejection (3-color DFS after back-edge removal) + natural-loop WCET analyzer (pre/post-increment & overflow wrap check).
    - Exact `params_digest`, `disjoint_digest`, and `cert_digest` matching Stage 0!
- **Parity Gate**:
  - Byte-identical PTX text & `// JOT-PTX-CERT/1` artifacts matching Stage 0 on ALL 5 `kernels/gpu_*.jots` AND 4 cross-ISA 1D kernels (`axpy_f32`, `rt_pid_control_f32`, `rt_rigid_step_f32`, `triad_nt_f32`)!
  - Identical `JOT-PTX-CERT/1` verdicts & rejection codes on adversarial PTX inputs (divergent barrier, 2-way bank conflict, irreducible cycle, shared OOB, malformed reg types, approx under `strict_ieee`).

---

## Part E: Pure-`.jots` `tools/jotc_arm64.jots` — Zero-Linker AArch64 NEON Compiler + `JOT-ARM64-CERT/2` (`Phase 4.8.5E`)

- **Goal**: 100% pure-`.jots` zero-linker ARM64 (AArch64 NEON) compiler, independent `JOT-ARM64-CERT/2` TCB verifier, and ELF64 (`EM_AARCH64`) emitter, compiled by `jotc2`.
- **Modular Structure (`tools/arm64/`)**:
  - `arm64_enc.jots`: fixed-width 32-bit AArch64 instruction encoder, bitmask immediate encoder, Imm19/Imm26 branch/call fixups, `@const` literal pool packer.
  - `arm64_codegen.jots`: generic `@wave` SSA → AArch64 NEON compiler (AAPCS64 ABI, 2× 128-bit Q lowering for 256-bit vectors, linear-scan regalloc with volatile/callee-saved/scratch pools, structured 16B-aligned spill frame `<= 4096 B`, all scalar/NEON/math/`idot.i8x16`/`fexp.fast`/`gather<8>`/`byte.*_mask32`/`struct`/`enum`/`@const` pool/`call.direct`/`wave.for`/`while`/`if`/`switch` ops).
  - `arm64_tcb.jots`: FULL independent `JOT-ARM64-CERT/2` machine-code verifier (32-bit decoder, strict whitelist, hazard/privileged/platform-reg/nonvolatile checks, literal pool bounds, span/frame/prologue/epilogue/stack-OOB checks, acyclic call graph with depth & cumulative stack `<= 16384 B`, `zero_alloc` check, `Arm64WcetAnalyzer` with interval domain + 3 counted-latch forms + irreducible-loop rejection, exact `JOT-ARM64-CERT/2` digest).
  - `arm64_elf.jots`: zero-linker `EM_AARCH64` `elf-obj` (`ET_REL`), `elf-so` (`ET_DYN`, 64 KiB `a64_seg_va` W^X segments, `PT_GNU_RELRO`, `DF_BIND_NOW`), and `elf-exe` (`ET_DYN` static PIE, 5 phdrs, zero writable segments, `_start` + single-`svc` `__jot_cap_dispatch`).
- **Parity Gate**:
  - Every compiled unit/kernel passes BOTH `jotc_arm64`'s own `JOT-ARM64-CERT/2` AND Stage 0's `verify_arm64_machine_code()` with **identical `cert_digest`**!
  - Bit-exact `emulate_arm64()` output parity against x86-64 on pure units (`dot_f64`, `norm_l2_f64`, `vec3_scale_aos`, `result_sum_enum`, `fnv1a_hash_u8`, `binary_search_u64`, `eval_bytecode_switch`, `modular_hash_pipeline`, `multi_acc_spill_f64`, `vec_push_filter_u64`, `str_utf8_search`, `hashmap_u64`, `ringbuf_u64`, `sort_shell_u64`) + ALL 14 CPU/HPC/AI/RT kernels (`kernels/gemm_f32`..`rt_audio_biquad_f32`, `ecs_physics_step_f32`), including verified ARM64 WCET bounds on all 4 real-time kernels!
  - Independent `elf-exe` execution verified (on `qemu-aarch64-static` when available and structural/TCB verification on both OSes).

---

## Acceptance & Verification Gates

1. **Dual-OS Zero Warnings**: Windows MSVC (`/W4 /WX`, 0 warnings) & Linux GCC 13 (`-Wall -Wextra -Werror`, 0 warnings).
2. **Tests**: **52/52 suites** + **100% `--review`** PASS on both OSes (including Astra's new Suite 52 + `review_phase_4_8_5`).
3. **100% Stage 1 Self-Compilation**: All 6 tools (`jotfmt`, `jotview`, `jotbuild`, `jotverify`, `jotc_ptx`, `jotc_arm64`) verify cleanly under Stage 0 (`jot verify --no-cache`) AND Stage 1 (`jotc2 --verify`), and compile to bit-identical Windows `pe-exe` and Linux static PIE `elf-exe` via `jotc2` across both OSes.
4. **Zero Stage 1 Core Regression**: `stage1/jotc.jots` 9-file structure, cross-OS fixed point `SHA-256(jotc2) == SHA-256(jotc3)`, and Linux Peak RSS (`fft_radix4_f32 <= 620 KiB`, self-compile `<= 1,620 KiB`) preserved untouched.
5. **Hygiene**: `scripts/check_hygiene.ps1` PASS cleanly on both Windows and WSL.
6. **Outputs never replace inputs**: `jotfmt --encode-jotb`, `jotverify --witness-out`, `jotbuild` (image, `.jotmap`, `--emit-c-header`, `--emit-rs`), `jotc_ptx`, `jotc_arm64` and Stage 0 `jot run --record` exit non-zero, with every source untouched, when an output names the input unit or a file it `@import`s. The self-hosted tools compare the file an output path holds now with the loaded sources, so letter case, `..` components and links are covered. `jotbuild` also refuses two outputs that name one file; the output written first is kept.
