# jot Phase S3 Specification — Pure `.jots` Stage 1 Self-Hosted Compiler (`stage1/jotc.jots`) & 3-Stage Fixed-Point Bootstrap (`SHA-256(jotc2) == SHA-256(jotc3)`)

Phase S3 achieves genuine **self-hosting** for `jot`: a standalone native x86-64 compiler (`stage1/jotc.jots`) written **100% in canonical `.jots`**, compiled by Stage 0 C++ `jot` into a zero-C++ / zero-libc / zero-linker native executable **`jotc1`**, which then compiles its own `.jots` source into **`jotc2`**, which compiles its own `.jots` source into **`jotc3`**, proving bit-exact cryptographic fixed-point convergence:

```
SHA-256(jotc2) == SHA-256(jotc3)
```

on **both Windows (PE32+ `.exe`) and Linux (static ELF64 `ET_EXEC`)**!

---

## 1. `jotc` Command-Line Interface & Capabilities

```
jotc <input.jots> <output_exe> [pe-exe|elf-exe]
```

- **Capabilities**: `@cap.grant(args, fs_read, fs_write, stdio)`.
- **Arguments**:
  - `argc = cap.args_count()`: must be `2` or `3` (otherwise print usage to stdout and exit `1`).
  - `argv[0]`: entry `.jots` file path.
  - `argv[1]`: output executable path.
  - `argv[2]` (optional): target format `"pe-exe"` or `"elf-exe"`. When omitted, defaults to `"pe-exe"` if `argv[1]` ends with `.exe` (ASCII case-insensitive), otherwise `"elf-exe"`. Both formats can be emitted from either Windows or Linux (deterministic cross-compilation!).
- **Output**:
  - Writes the standalone native executable via `cap.fs_write_exec(OutPath, OutPathLen, OutBuf, OutLen)` (ensuring mode `0755` on Linux so `jotc2` is immediately runnable without external `chmod`).
  - Prints a concise status line on stdout (`BUILT <output_exe> (<bytes> B)\n`) and exits `0`.
  - On any error (missing file, import cycle/limit, parse error, semantic/bounds error, codegen/emit overflow, write failure), prints a concise error line (`ERROR <code>\n`) to stdout and exits non-zero (`1..9`) without crashing.

---

## 2. Modular Architecture (`stage1/`)

Written purely in canonical Phase S2 `.jots` (resolving via `@import` and `@const bytes`), passing Stage 0's full verification stack (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`) within `kMaxFunctionSpans = 512`, `kCallGraphMaxDepth = 16`, and `kCallGraphMaxStack = 4096`:

| File | Responsibility |
| :--- | :--- |
| `stage1/jotc.jots` | Entry `@module jotc` / `@unit jotc`, `@cap.grant(args, fs_read, fs_write, stdio)`, self-provisioned `arena.reserve_va` buffers (`Src`, `Work`, `Out`) + `State` region, top-level driver (Pass 1 → Pass 5). |
| `stage1/layout.jots` | Deterministic arena offsets, little-endian memory/table helpers, ASCII/decimal/hex scanning, `@const` keyword/template byte tables. |
| `stage1/imports.jots` | Pass 1: Recursive `@import "<rel>.jots"` resolution via `cap.fs_read` (relative to importing file's directory, cycle detection, depth `<= 32`, files `<= 64`, diamond deduplication in DFS post-order, imported-directive restriction). |
| `stage1/parser.jots` | Pass 2: Canonical `.jots` parser populating flat IR tables in `Work` (`@cap.grant`, `@const bytes` → deterministic 8B-aligned `const_pool`, `@fn` signatures, `@unit`/`@axiom` self-provisioned `region_mut` / `arena.reserve_va` layout, structured `@wave`/`@fn` SSA statement & block tree). |
| `stage1/codegen_x64.jots` | Pass 3: Deterministic x86-64 machine-code generator for the complete Stage-1 `.jots` subset (all constructs used by `stage1/*.jots` and `examples/cli_*.jots`), emitting canonical 16B-aligned Win64-nonvolatile-preserving spill frames, `call.direct` (`rel32` + hidden `r10 = &KernelCtx`), hardware-bounds-checked `const.load<u8|u16|u32|u64>`, `const.len`, `wave.if`/`wave.else`, `wave.switch`, `wave.for`, `wave.while` (with hardware `max_steps` countdown), `#DE`-free `udiv/urem.checked`, canonical 24B `__jot_cap_gate`, and a built-in core safety check (zero `syscall`/`int`/`indirect_branch` in user code). |
| `stage1/emit_exe.jots` | Pass 4: Standalone **Windows PE32+ `.exe`** (CUI subsystem, `DYNAMIC_BASE | HIGH_ENTROPY_VA | NX_COMPAT`, minimal `kernel32.dll` 10-function IAT, `IMAGE_REL_BASED_DIR64` relocation for `__jot_cap_gate` slot, valid PE checksum, `.jotcert` provenance) and **Linux static ELF64 `ET_EXEC`** (zero `PT_INTERP`, zero libc, W^X `PT_LOAD` segments, `PT_GNU_STACK` RW, `PT_NOTE` `.note.jot.cert`), including hand-emitted `_start` (guarded `VirtualAlloc`/`mmap` provisioning + CLI argv parsing) and `__jot_cap_dispatch` supporting all 8 `CapOpId`s (`1..8`). |

---

## 3. Stage-1 Language Subset (Closed Under Self-Compilation)

`stage1/jotc` compiles the complete subset of `.jots` used by **both `stage1/*.jots` itself AND all standalone CLI examples** (`examples/cli_hello_jot.jots`, `examples/cli_file_hash.jots`, `examples/cli_copy_upper.jots`, `examples/cli_multi_greet.jots`):
- Directives: `@import`, `@module`, `@cap.grant`, `@const bytes`, `@fn`, `@unit`, `@axiom` (constant `region_mut<T, K>` + `arena.reserve_va` paired with `Cap:u64`, zero-param `spec() -> <scalar>`), `@topology`, `@wave`, `@silicon`.
- Scalar/memory types: `bool`, `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`, `void`, `region<T, N>`, `region_mut<T, N>`.
- Operations: `const.<T>`, `const.len`, `const.load<u8|u16|u32|u64>`, `load.scalar<T>`, `store.scalar`, `iadd`, `isub`, `imul`, `udiv.checked`, `urem.checked`, `bit.and`, `bit.or`, `bit.xor`, `bit.not`, `bit.shl`, `bit.shr`, `bit.sar`, `bit.ctz`, `bit.clz`, `cast.zext<T>`, `cast.sext<T>`, `cast.trunc<T>`, `cmp.eq`, `cmp.ne`, `cmp.lt`, `cmp.le`, `cmp.gt`, `cmp.ge`, `select.scalar`, `call.direct`, `cap.stdio_write`, `cap.stdio_read`, `cap.fs_read`, `cap.fs_write`, `cap.clock_ns`, `cap.args_copy`, `cap.args_count`, `cap.fs_write_exec`.
- Control flow: `wave.if` / `wave.else` (with 0 or more yield values), `wave.switch` / `wave.case` / `wave.default`, `wave.for` (constant or dynamic bounds, step, `iter(...) -> (...)`), `wave.while` (`proof.terminates(max_steps = M)`, `wave.cond`, `iter(...) -> (...)`), `wave.yield`, `wave.return`.

---

## 4. Verification & Fixed-Point Bootstrap Acceptance Criteria

1. **Stage 0 Verification**:
   - `jot verify --no-cache stage1/jotc.jots` → **`VERIFIED`** (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`) on both Windows & Linux!
   - `jot build stage1/jotc.jots --format pe-exe -o jotc1.exe` (Windows) and `--format elf-exe -o jotc1` (Linux) succeed cleanly.
2. **3-Stage Fixed-Point Bootstrap (`scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh`)**:
   - **Windows**: `jot.exe -> jotc1.exe -> jotc2.exe -> jotc3.exe` with **`SHA-256(jotc2.exe) == SHA-256(jotc3.exe)`**!
   - **Linux (WSL)**: `jot -> jotc1 -> jotc2 -> jotc3` with **`SHA-256(jotc2) == SHA-256(jotc3)`**!
   - **Cross-format determinism**: `jotc2.exe` emitting `elf-exe` matches Linux `jotc2` emitting `elf-exe` bit-for-bit, and Linux `jotc2` emitting `pe-exe` matches Windows `jotc2.exe` bit-for-bit!
3. **Self-Hosted User Program Compilation**:
   - `jotc2` compiles all 4 standalone CLI examples (`cli_hello_jot`, `cli_file_hash`, `cli_copy_upper`, `cli_multi_greet`), and each resulting executable runs natively with identical stdout, files, permissions (`0755` on Linux), and exit codes!
4. **`jot bench --json` (`"phase_s3"`) & Full Regression Gate**:
   - `"phase_s3"` executes the full 3-stage bootstrap + `SHA-256(jotc2) == SHA-256(jotc3)` + self-hosted CLI runs on the host OS.
   - All existing **33/33 suites** and **475/475 Windows + 475/475 Linux review checks** remain 100% PASS with 0 compiler warnings and 0 intermediate files!
