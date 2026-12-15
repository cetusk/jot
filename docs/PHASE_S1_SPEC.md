# jot Phase S1 Specification — Standalone Native Executables (`jot build --format pe-exe / elf-exe`) with Zero C++ Runtime, Zero libc, and Zero External Linker

Phase S1 is the first milestone of the **Stage 1 Self-Hosting Track (Phase S1 → S4)**, enabling any verified standalone `.jots` program (including capability-gated `@cap.grant(...)` CLI programs) to compile directly into an independently runnable native executable — **Windows PE32+ `.exe`** and **Linux static ELF64 `ET_EXEC`** — with **zero C++ runtime, zero CRT/libc, zero LLVM, and zero external assembler or linker**.

---

## 1. Security & Architecture Invariants

1. **Verified User Code Stays 100% Pure-Safety (`JOT-CERT/6` + `JOT-HYBRID/8`)**:
   - The verified `@unit` / `@module` machine code body (`__jot_body_<unit>`) is copied **byte-for-byte** from the TCB-certified code buffer.
   - `proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)` remains **100% intact** on all verified user code. User code NEVER executes `syscall`, `int`, or raw Win32 calls directly.
   - All OS interaction passes exclusively through the canonical 24-byte `__jot_cap_gate` stub (`sub rsp, 40; call qword ptr [rip + 6]; add rsp, 40; ret; nop; <8-byte sealed slot>`) whose final 8-byte slot is sealed by the AOT executable emitter to point to the tiny standalone capability dispatcher (`__jot_cap_dispatch`).
2. **Defense-in-Depth Inside Standalone `__jot_cap_dispatch`**:
   - Re-verifies on every capability call:
     1. `ctx == &standalone_ctx` and `region_bounds` intact (`kCapFailure` on tampering).
     2. `op_id` in `[1..6]` and `(required_cap_bit(op_id) & granted_caps) != 0` (capabilities not declared in `@cap.grant(...)` are permanently disabled at emit time).
     3. Operation and byte quotas (`io_ops < max_io_ops`, `io_bytes + len <= max_io_bytes`; default standalone quotas: `max_io_ops = 65536`, `max_io_bytes = 256 MiB`).
     4. Overflow-safe buffer bounds: every `(ptr, len)` must lie strictly inside ONE allocated `region_bounds[i]` (and `writable == true` for buffers written by the OS).
     5. Path sanity on `fs_read` / `fs_write`: `1 <= path_len <= 4096` and zero embedded NUL bytes (`0x00`). Unlike `jot run` (which keeps its strict directory sandbox), a standalone executable invoked directly by the user operates within the OS process's file permissions for CLI-supplied relative or explicit paths.
3. **Preservation of Phase 2.5 Library Contracts**:
   - Library/object formats (`coff`, `dll`, `elf-obj`, `elf-so`) and `--emit-c-header` / `--emit-rs` remain **strictly pure-unit only** (`@cap.grant(none)` → `aot.requires_pure_unit` unchanged).
   - `--emit-c-header` and `--emit-rs` refuse executable formats (`pe-exe`, `elf-exe`) with `aot.exe_no_ffi_headers`.

---

## 2. Standalone-Eligible `@axiom` Entry Contract

A verified x86-64 unit is eligible for `Format::PeExe` / `Format::ElfExe` when:
1. **Verification**: `verify_ir`, `JOT-CERT/6` (`Minimal TCB`), and `JOT-HYBRID/8` all pass, `sha256(code) == sha256_code`, `merkle_root(ir) == ir_root`. If `(granted_caps & kIoCapsMask) != 0`, `code` MUST end with the canonical 24-byte `__jot_cap_gate` stub (16-byte `kCapGateStub` + 8 zero bytes at `cap_slot_offset`).
2. **Return Type**: `void`, `bool`, or any integer scalar (`i8..i64`, `u8..u64`). Floats (`f32`, `f64`) are rejected with `aot.exe_bad_return_type`. The returned integer value becomes the process exit code (`0` for `void`; `rax & 0xFF` on Linux `SYS_exit_group`, `eax` on Windows `ExitProcess`).
3. **Self-Provisioned Parameters**: Every `@axiom` parameter MUST be provisionable by `_start` at process entry (otherwise rejected with `aot.exe_requires_self_provisioned_params`):
   - **Constant-length writable region**: `R:region_mut<T, K>` where `K` is a positive decimal integer constant (`1 <= K * sizeof(T) <= 1 GiB`). `_start` allocates `align_up(K * sizeof(T), 4096)` zeroed RW bytes followed by a 4 KiB `PROT_NONE` / `PAGE_NOACCESS` trailing guard page, sets `KernelCtx.arg[i] = base`, and records `KernelCtx.region_bounds[r] = {base, K * sizeof(T), true}`.
   - **Arena-reserved writable region + capacity scalar**: `R:region_mut<T, Cap>` paired with `req arena.reserve_va(R, max_bytes = B, align = A)` (where `Cap:u64` is an `@axiom` scalar parameter used as `R`'s length expression). `_start` allocates `align_up(B, 4096)` zeroed RW bytes followed by a 4 KiB `PROT_NONE` / `PAGE_NOACCESS` trailing guard page, sets `Cap = B / sizeof(T)`, sets `R = base`, and records `KernelCtx.region_bounds[r] = {base, B, true}`.
   - Zero-parameter units (`spec() -> u64`) are also valid.
   - Read-only `region<T, ...>`, sealed `index<R>` / `csr_ptr<NNZ>`, and unbound scalar parameters are rejected with `aot.exe_requires_self_provisioned_params`.
   - At most `kKernelCtxMaxArgs` (7) parameters and `kKernelCtxMaxRegions` (8) regions.

---

## 3. Binary Formats

### 3.1 Linux x86-64 Static ELF64 Executable (`Format::ElfExe`, `--format elf-exe`)
- **Header**: `ET_EXEC (2)`, `EM_X86_64 (62)`, fixed virtual load base `0x400000`, `e_entry = text_vaddr + start_off`.
- **Zero libc / Zero dynamic linker**: NO `PT_INTERP`, NO `PT_DYNAMIC`.
- **Program Headers (`PT_LOAD` W^X)**:
  1. `PT_LOAD` (`PF_R`): ELF header + PHDRs + `.rodata` (`kRodata`, zero qword, `cert_digest`, `ir_root`, `ExeConfig` constants) + `.note.jot.cert` (`SHT_NOTE`, owner `"JOT"`, `JOT-AOT/1` with `format=elf-exe`, `granted_caps=...`).
  2. `PT_LOAD` (`PF_R | PF_X`): `.text` containing `_start` + standalone `__jot_cap_dispatch_linux` (when `uses_cap_gate`) + 64-byte-aligned verified `__jot_body_<unit>` (with `__jot_cap_gate`'s 8-byte slot sealed directly to `text_vaddr + dispatch_off`).
  3. `PT_LOAD` (`PF_R | PF_W`): `.bss` (`p_filesz = 0`, `p_memsz = bss_size`) holding `KernelCtx` (64B-aligned), `CapRuntimeState` (expected `region_bounds` shadow copy, `io_ops`, `io_bytes`, `argc_user`, `argv_ptrs[64]`, `argv_lens[64]`, `path_buf[4097]`, `timespec[2]`).
  4. `PT_NOTE` (`PF_R`): `.note.jot.cert`.
  5. `PT_GNU_STACK` (`PF_R | PF_W`): non-executable stack.
- **Direct Linux x86-64 `syscall` table (used ONLY by `_start` and `__jot_cap_dispatch_linux`)**:
  - `SYS_read = 0`, `SYS_write = 1`, `SYS_close = 3`, `SYS_mmap = 9`, `SYS_mprotect = 10`, `SYS_clock_gettime = 228` (`CLOCK_MONOTONIC = 1`), `SYS_exit_group = 231`, `SYS_openat = 257` (`AT_FDCWD = -100`, `O_RDONLY = 0`, `O_WRONLY|O_CREAT|O_TRUNC = 0x241`, mode `0644`).
  - `_start` reserves `(size + 4096)` via `SYS_mmap(NULL, size + 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)` and marks the trailing 4096-byte page `PROT_NONE` via `SYS_mprotect(base + size, 4096, PROT_NONE)`.
  - `_start` reads `argc = [rsp]` and `argv[1..]` from `[rsp + 16 + 8*i]`, computes each `strlen`, and stores up to 64 user args.
  - `jot build --format elf-exe -o <path>` sets mode `0755` on POSIX hosts after atomic write.

### 3.2 Windows x86-64 PE32+ Console Executable (`Format::PeExe`, `--format pe-exe`)
- **Header**: PE32+ (`0x20B`), `IMAGE_FILE_MACHINE_AMD64`, Characteristics `EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE` (no `DLL` flag), Subsystem `IMAGE_SUBSYSTEM_WINDOWS_CUI (3)`, DllCharacteristics `HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT`, deterministic `TimeDateStamp = 0`, valid PE checksum.
- **Sections**:
  1. `.text` (`CODE | EXECUTE | READ`): `_start` + standalone `__jot_cap_dispatch_win64` (when `uses_cap_gate`) + 64-byte-aligned verified `__jot_body_<unit>`.
  2. `.rdata` (`INITIALIZED_DATA | READ`): `kRodata`, zero qword, `cert_digest`, `ir_root`, Import Directory (`DataDirectory[1]`), Import Lookup Table (ILT), Hint/Name table, `"kernel32.dll"`, and Base Relocation Directory (`DataDirectory[5]`).
  3. `.data` (`INITIALIZED_DATA | READ | WRITE`): Import Address Table (`IAT`, `DataDirectory[12]`, filled by Windows loader with `kernel32.dll` function addresses) + zero-initialized standalone runtime state (`KernelCtx`, `CapRuntimeState`, `argv` token buffer & pointer/length tables, `path_buf[4097]`, `LARGE_INTEGER` scratch).
  4. `.jotcert` (`INITIALIZED_DATA | READ`): `JOT-AOT/1` provenance record (`format=pe-exe`, `granted_caps=...`).
- **Minimal `kernel32.dll` IAT (zero CRT, zero other DLLs)**:
  `ExitProcess`, `VirtualAlloc`, `GetStdHandle`, `WriteFile`, `ReadFile`, `CreateFileA`, `CloseHandle`, `GetCommandLineA`, `QueryPerformanceCounter`, `QueryPerformanceFrequency`.
- **ASLR-Safe `__jot_cap_gate` Sealing**:
  - When `uses_cap_gate` is true, the 8-byte slot at `text_rva + body_off + cap_slot_offset` is initialized to `kImageBase + text_rva + dispatch_off` and covered by a single `IMAGE_REL_BASED_DIR64 (10)` relocation in `.reloc` (`DataDirectory[5]`), which the Windows PE loader relocates atomically before mapping `.text` read+execute.
- **Win32 Command-Line Parsing (`_start`)**:
  - Calls `GetCommandLineA()`, skips `argv[0]` (handling `"..."` quoted executable paths), and splits remaining user arguments (supporting whitespace separation and `"..."` quoted tokens) into `argv_ptrs[64]` / `argv_lens[64]` (matching `cap.args_copy(idx, ...)` where `idx = 0` is the first user argument).
- **Trailing Guard Page (`_start`)**:
  - Reserves `size + 4096` via `VirtualAlloc(NULL, size + 4096, MEM_RESERVE, PAGE_NOACCESS)` and commits the first `size` bytes via `VirtualAlloc(base, size, MEM_COMMIT, PAGE_READWRITE)`.

---

## 4. Capability Dispatch Semantics (Windows & Linux Parity)

| `CapOpId` | Signature in `.jots` | Standalone Behavior (Win64 & Linux x86-64) |
| :--- | :--- | :--- |
| `1` (`stdio_write`) | `cap.stdio_write(Buf, Len) -> u64` | Bounds-checks `Buf[0..Len]`, loops OS write to stdout until all bytes written (or error → `UINT64_MAX`), returns bytes written. |
| `2` (`stdio_read`) | `cap.stdio_read(Buf, Cap) -> u64` | Bounds-checks writable `Buf[0..Cap]`, reads up to `Cap` bytes from stdin (`0` on EOF, `UINT64_MAX` on error). |
| `3` (`fs_read`) | `cap.fs_read(Path, PathLen, Out, OutCap) -> u64` | Bounds-checks `Path` & writable `Out`, rejects empty/`>4096`/NUL path, opens file read-only, reads up to `OutCap` bytes, closes handle/fd, returns bytes read (`UINT64_MAX` on failure). |
| `4` (`fs_write`) | `cap.fs_write(Path, PathLen, Data, DataLen) -> u64` | Bounds-checks `Path` & `Data`, rejects empty/`>4096`/NUL path, creates/truncates file, loops write until `DataLen` written, closes handle/fd, returns `DataLen` (`UINT64_MAX` on failure). |
| `5` (`clock_ns`) | `cap.clock_ns() -> u64` | Monotonic nanoseconds (`CLOCK_MONOTONIC` on Linux; `QPC * 1e9 / QPF` using 128-bit `mul`/`div` on Windows). |
| `6` (`args_copy`) | `cap.args_copy(Idx, Out, OutCap) -> u64` | Bounds-checks writable `Out[0..OutCap]`; if `Idx >= argc_user` returns `UINT64_MAX`; else copies `min(len, OutCap)` bytes of `argv[1 + Idx]` and returns full `len`. |

---

## 5. Standalone CLI Examples, CLI Integration & Verification

1. **`jot build` CLI (`src/jot_main.cpp`)**:
   - `--format` accepts `coff | dll | elf-obj | elf-so | pe-exe | elf-exe`.
   - `pe-exe` and `elf-exe` are x86-64 only (`--arch arm64` cleanly rejected with `aot.unsupported_format`).
   - Prints/JSON-reports `format`, `bytes`, `text_bytes`, `rodata_bytes`, `cert_bytes`, `granted_caps`, `cert_digest`, `ir_root`.
2. **Verified Standalone CLI Examples (`examples/`)**:
   - `examples/cli_hello_jot.jots` (`@cap.grant(stdio)`): prints `"hello from standalone jot\n"` and exits `0`.
   - `examples/cli_file_hash.jots` (`@cap.grant(args, fs_read, stdio)`): takes input file path in `argv[1]`, reads into a 64 KiB `arena.reserve_va` region, computes FNV-1a 64-bit digest, prints 16-char lowercase hex + `\n`, exits `0` (exits `1` if missing arg, `2` if read fails).
   - `examples/cli_copy_upper.jots` (`@cap.grant(args, fs_read, fs_write, stdio)`): reads `argv[1]`, uppercases ASCII `a..z`, writes to `argv[2]`, prints `"OK\n"`, exits `0` (non-zero on error).
3. **`jot bench --json` (`phase_s1`)**:
   - Emits standalone executables for all 3 CLI examples (`.exe` on Windows, static ELF on Linux), executes them as independent OS child processes with **zero `jot` runtime / zero C++**, and verifies stdout, output files, and exit codes!
4. **Adversarial & Cross-Provider Verification (Suite 32 + `review_phase_s1`)**:
   - Implemented by Claude Opus 5.5 (isolated worktree), independently cross-reviewed & adversarially tested by GPT-6.3 Astra (isolated worktree) on both Windows MSVC `/W4 /WX` and Linux GCC 13 `-Wall -Wextra -Werror`.
