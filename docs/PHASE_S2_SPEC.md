# jot Phase S2 Specification — Self-Hosting Language & TCB Scale Extensions (`@import`, `@const`, `cap.args_count`, `cap.fs_write_exec`, 512 Functions)

Phase S2 delivers the minimal, clean language, runtime, and TCB scale extensions required to author the Stage 1 self-hosted compiler (`stage1/jotc.jots`) cleanly in 100% pure `.jots` without sacrificing bijective `.jotb` serialization, deterministic Merkle hashing, `JOT-CERT/6`, or `JOT-HYBRID/8`.

---

## 1. Deterministic Multi-File `@import`

### 1.1 Syntax & Path Rules
```
@import "rel/path.jots"
```
- Header MUST be `"<rel_path>"` (double-quoted relative POSIX path using `/`).
- Path validation (rejected with `ir.import_bad_path`):
  - Non-empty printable ASCII without whitespace, NUL (`\0`), `\` backslash, `:` colon, leading `/`, or any `..` path component.
  - Must end with `.jots`.

### 1.2 Deterministic Resolution (`load_jots_with_imports`)
- Resolves each `@import "<rel>"` relative to the importing file's parent directory.
- **Strictly acyclic**: DFS cycle detection rejects cycles with `ir.import_cycle`.
- **Bounded**: max import depth `32` (`ir.import_depth`), max imported files `64` (`ir.import_limit`).
- **Diamond deduplication**: each canonicalized imported file is spliced **at most once**, in deterministic DFS post-order (dependencies before dependents).
- **Imported file directive restriction**: an imported file may contain ONLY `@import`, `@const`, `@type`, and `@fn` directives. Any `@unit`, `@module`, `@cap.grant`, `@axiom`, `@topology`, `@wave`, or `@silicon` directive inside an imported file is rejected with `ir.import_bad_directive`.
- **Canonical self-contained output**: all `@import` directives are stripped after splicing, with imported directives placed deterministically before the entry file's directives (after any root `@module` / `@cap.grant` or before `@unit`, preserving canonical order). The merged `UnitIR` is 100% self-contained: `.jotb` round-trip, `merkle_root(ir)`, `ProofCache`, `JOT-CERT/6`, and `JOT-HYBRID/8` cover every imported file automatically!
- **`verify_ir` enforcement**: `verify_ir` rejects any unresolved `@import` directive (`ir.unresolved_import`).
- **CLI integration**: `run_pipeline`, `jot verify`, `jot view`, `jot run`, and `jot build` resolve `@import` automatically; `jot fmt` formats a single `.jots` file without expanding imports.

---

## 2. Static Read-Only Byte Tables (`@const`)

### 2.1 Syntax & Validation
```
@const bytes <Name> = hex(<even-lowercase-hex>)
```
- `<Name>` is a valid unique identifier (`[A-Za-z_][A-Za-z0-9_]*`), cannot collide with another `@const`, `@type`, `@fn`, or `@axiom` parameter (`ir.const_duplicate` / `ir.const_invalid`).
- Hex payload: lowercase `[0-9a-f]`, even length, `1 <= byte_len <= 65536` per table; total `const_pool` bytes across all `@const` tables in a unit `<= 1048576` (1 MiB).
- **Deterministic `const_pool` layout**:
  - Tables laid out in declaration order, each starting at an 8-byte-aligned offset (`align_up(off, 8)`), zero-padded between tables, followed by an 8-byte zero sentinel at the end.
  - Pool content is a pure function of `UnitIR` (covered cryptographically by `merkle_root(ir)`).

### 2.2 `KernelCtx` ABI Slot (Zero ABI Breakage)
In `src/jot_ir.hpp`, `KernelCtx` retains `sizeof(KernelCtx) == 320 && alignof(KernelCtx) == 64` and leaves every offset `0..304` unchanged:
- Offset `304`: `uint32_t region_count`
- Offset `308`: `uint32_t reserved0`
- Offset `312` (`kCtxConstPoolOffset = 312`): `const uint8_t* const_pool = nullptr;`
- Populated automatically by:
  - `jot_runtime_win64.hpp` (`ffi_call_wave_generic` / `ffi_call_wave_supervised`) from the verified unit's immutable `const_pool`.
  - `jot_aot_emit.hpp` (for `coff`, `dll`, `elf-obj`, `elf-so` C-ABI thunks AND `pe-exe`, `elf-exe` `_start`): emits `const_pool` into `.rdata` / `.rodata` (64B/8B aligned) and sets `ctx.const_pool` via RIP-relative `lea rax, [rip + const_pool]`.

### 2.3 `@wave` & `@fn` SSA Operations
1. **`%n:u64 = const.len(<Name>)`**:
   - Compile-time constant equal to the declared byte length of `<Name>`.
2. **`%v:<T> = const.load<T>(<Name>, %idx)`** where `T ∈ {u8, u16, u32, u64}`:
   - `%idx` is an unsigned `u64` element index (requiring `table.size >= sizeof(T)` and `table.size % sizeof(T) == 0`; `elem_count = table.size / sizeof(T)`).
   - **Built-in Hardware Bounds Safety**:
     - If `%idx < elem_count`, loads little-endian `T` from `const_pool[table_off + %idx * sizeof(T)]` (zero-extended into GPR).
     - If `%idx >= elem_count`, yields `0` **without performing the memory load**!
   - Works in both entry `@wave` and `@fn` helpers (when any `@fn` uses `const.load`, the existing hidden `r10 = &KernelCtx` convention propagates `&KernelCtx` across `call.direct`!).
   - Fully supported in `jot_wave_compiler.hpp`, `jot_tcb.hpp` (`JOT-CERT/6`), and `jot_hybrid_verify.hpp` (`JOT-HYBRID/8`, including reference interpreter & differential verification!).

---

## 3. CLI Capability Operations (`cap.args_count` & `cap.fs_write_exec`)

Extend `CapOpId` (`src/jot_ir.hpp`):
- **`kOpArgsCount = 7`** (`cap.args_count() -> u64`, requires `kCapArgs`):
  - Returns the count of user CLI arguments (`P.cli_args.size()` under `jot run` / `jot_cap_io.hpp`; `argc_user` under standalone `pe-exe` and `elf-exe`).
  - Consumes 1 `io_ops` quota unit (0 `io_bytes`).
- **`kOpFsWriteExec = 8`** (`cap.fs_write_exec(PathBuf, %path_len, DataBuf, %data_len) -> u64`, requires `kCapFsWrite`):
  - Identical bounds, path sanity, quota, and write semantics to `cap.fs_write`.
  - On POSIX/Linux, creates the file with mode `0755` and applies `SYS_fchmod(fd, 0755)` (standalone `elf-exe`, `SYS_fchmod = 91`) or `std::filesystem::permissions(..., 0755)` (`jot_cap_io.hpp`) so a self-hosted `jotc` on Linux emits directly executable binaries without an external `chmod`.
  - On Windows, identical to `cap.fs_write` (`CreateFileA(..., CREATE_ALWAYS, ...)`).
- Update `kCapOpMax = kOpFsWriteExec` (8), `required_cap_bit`, `cap_op_name`, `jot_tcb.hpp`, `jot_wave_compiler.hpp`, `jot_cap_io.hpp`, `jot_aot_exe_runtime.hpp` (Windows + Linux), and `jot_hybrid_verify.hpp`.

---

## 4. TCB Scale Extension

- Raise **`kMaxFunctionSpans`** in `src/jot_tcb.hpp` from `64` to **`512`** so modular multi-file compilers (`stage1/jotc.jots`) can contain cleanly factored `@fn` helpers in a single verified code buffer.
- Preserve **`kSpillMaxFrame = 4096`**, **`kCallGraphMaxDepth = 16`**, **`kCallGraphMaxStack = 4096`**, and **`kWhileMaxSteps = 16777216`** (100% preserving one-guard-page stack safety and all existing negative tests).
- Keep schema prefixes `JOT-CERT/6`, `JOT-CACHE/6`, and `JOT-HYBRID/8 ...` compatible with existing tests (updating only the descriptive suffix of `kHybridVerifierSchema` as in Phase S1).

---

## 5. Multi-File Standalone CLI Demo & Bench (`phase_s2`)

Add a verified multi-file standalone CLI example exercising ALL Phase S2 features together:
- `examples/cli_multi_lib.jots`: imported library declaring `@const bytes` tables and `@fn` helpers using `const.len` and `const.load<u8>`.
- `examples/cli_multi_greet.jots`: `@import "cli_multi_lib.jots"`, `@cap.grant(args, fs_write, stdio)`, queries `cap.args_count()`, formats a greeting from `@const` tables + optional `argv[1]`, writes to stdout via `cap.stdio_write()`, and when `argv[2]` is provided writes a tiny runnable script/payload via `cap.fs_write_exec()` (verifying `0755` executable mode on Linux!).
- Wire `"phase_s2"` into `jot bench --json` (building and executing `cli_multi_greet` as standalone `pe-exe` on Windows and `elf-exe` on Linux!).
