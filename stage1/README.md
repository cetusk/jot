# `stage1/` — `jotc`, the self-hosted `jot` compiler

`jotc` is written entirely in canonical `.jots` and compiles the Stage 1 subset of `.jots` (docs/PHASE_S3_SPEC.md §3) to
standalone native executables, without any C++ / libc / assembler / linker. It compiles itself to a fixed point.

```
jotc <input.jots> <output_exe> [pe-exe|elf-exe]

scripts\bootstrap_stage1.ps1      Windows: jot.exe -> jotc1.exe -> jotc2.exe -> jotc3.exe, jotc2 == jotc3
scripts/bootstrap_stage1.sh       Linux:   jot     -> jotc1     -> jotc2     -> jotc3,     jotc2 == jotc3
```

Without a format, `pe-exe` is chosen if the output name ends in `.exe` (any case), `elf-exe` otherwise. Both formats can be
emitted on both systems, and the bytes do not depend on the system. Exit 0 prints `BUILT <output> (<bytes> B)`.

A name that is just `.exe` ends in `.exe` too. An output that is one of the source files, by whatever path, is refused
before anything is written: the check compares contents, so links and other spellings are covered, and an unrelated output
file that happens to hold the same bytes as a source is refused too.

**Trust.** `jotc` does not verify programs: it checks names, lexical scopes, types, literal ranges, arity, region lengths of
calls, block structure, capabilities and the call graph, and scans the code it emits. Bounds proofs, borrows, contracts,
termination arguments, the other lines of `@axiom` / `@topology` / `@silicon`, the parameter list of the `@wave` (the one of
the `@axiom` counts) and canonical spelling and spacing are Stage 0's job. Run `jot verify <input.jots>` first. `jotc` itself
is verified by Stage 0 (`verify_ir`, `JOT-CERT/6`, `JOT-HYBRID/8`); the executables it emits are tested against Stage 0's,
not certified, and their record says `producer=jotc-stage1/1`.

## Files

Canonical `.jots` has no comments, so this file documents the parts that are not obvious from the code.

| File | Contents |
| :--- | :--- |
| `jotc.jots` | Entry: CLI, the pass driver, error exit |
| `layout.jots` | `Work` / `Src` / `Out` / `Path` access, first-error latch (`need`, `fail`), little-endian output |
| `lexer.jots` | `CHAR_CLASS`, `KEYWORDS`, tokens, symbol table (64-bit FNV-1a, a collision is an error) |
| `imports.jots` | `@import` depth-first search, file loading, pass segments, output format |
| `parser.jots` | Directives: grants, `@const` tables, `@fn` signatures, entry regions and capacities, region extents (`extent_code`) |
| `codegen_x64.jots` | Statement table (`OP_*`), x86-64 templates (`X64_*`), blocks, loops, calls, capability calls |
| `sha256.jots` | SHA-256 for the provenance record |
| `runtime_x64.jots` | Machine code of `_start` and `__jot_cap_dispatch` for both systems, with fixups |
| `emit_exe.jots` | Linking, core safety check, PE32+ / ELF64 images, provenance record, status line |

## Passes

The entry runs at most 512 segments; a segment reads (the rest of) one file line by line. `Work[1]` is the pass:

0. Lex `KEYWORDS`: the keyword with ordinal *k* gets the global value *k*, which indexes every `OP_*` table.
1. Follow `@import` (a segment stops at an import and resumes after it). `ORDER` is the depth-first post-order.
2. Declarations of every file in `ORDER`.
3. Code of every `@fn` and of the `@wave`.
4. Done: patch calls, check the code, emit the image.

Code generation is slot-based: each parameter, result and loop variable owns `[rbp - 24 - 8k]`, operands are loaded into
`rax rcx rdx r8 r9`, the result is normalized to its declared type and stored. `r12 = &KernelCtx`, `r13 = const_pool`. There
is no register allocation, so the output is a direct function of the source.

Operands are checked by table: `OP_TYPES` holds the allowed result types of each keyword in its low 16 bits and the allowed
types of the first operand in the high 16 (bit *t* for type *t*). A value is visible from the line after its definition to
the end of its block: `leave_scope` hides the slots a block defined (bit 8 of the type word) and `mark_slots` hides the
results of an `if`, `switch` or loop until it closes. Region extents are 32-bit codes, so the extents at a call can be
compared without evaluating anything: a literal, `2^31 | symbol` for the entry capacity, or `3 << 30 | parameter` for a
length parameter of the function.

## `Work` (64-bit word indices)

| Words | Contents |
| :--- | :--- |
| 0–72 | State: 0 error, 1 pass, 2 file, 3 files, 4 import depth, 5 source top, 6 output position, 8–13 lexer, 14 token cursor, 15/16 section and depth, 17 scope epoch, 18 slots, 19 block depth, 24–27 operand, 28–31 counts of functions, constants, pool bytes, fixups, 32 capabilities, 33 format, 49 the literal has a minus sign, 50–54 text layout, 58 directives seen, 59 top of the case values, 60 symbol of the last operand |
| 80–95 | Extent codes of the arguments of a call |
| 512 | Tokens: `kind \| offset << 8 \| length << 40`, value |
| 1024 | Open blocks (8 words): kind, first result slot, results, first loop slot, top, exit and end patch positions (word 3 of other blocks: first slot of the scope; of a `switch`: its first case value), auxiliary |
| 1536 | Files (8 words): start, length, resume point, state, path length, directory length, –, importer |
| 2080, 2176 | `ORDER`; `@const` tables (4 words): pool offset, bytes, hex position |
| 3200, 3328 | Parameters (4 words): name, type, extent, `max_bytes`; entry provisioning |
| 3360, 3392, 3456, 3520 | Loop-carried types; header values; read-only block; slot types (bit 8: out of scope) |
| 4096 | Functions (8 words): code position, parameters, parameter types, result type, call depth, extent codes of the parameters (2 words) |
| 8192 | Call fixups; then the instruction boundary bitmap of the core safety check |
| 16384, 24576, 32768, 40960 | Symbols: hash, spelling, global value, `epoch << 32 \| type << 16 \| slot` |
| 49152 | Values of the cases of the open `switch` blocks; after code generation, SHA-256 schedule and state |

`Src` holds the paths (1 KiB per file) followed by the sources; `Out` the image, and file data while it is being read.
Types are 1 `bool`, 2–5 `u8`–`u64`, 6–9 `i8`–`i64`, 10 `void`; regions add 16 (`region`) or 32 (`region_mut`).

## Runtime

`DISPATCH_WIN` / `DISPATCH_LINUX` are the bytes Stage 0 assembles for a unit granted every capability
(`aot::exe::emit_dispatch` in `src/jot_aot_exe_runtime.hpp`); `jot bench` (`phase_s3`) fails if they differ. `START_*` come
from the same assembler and follow `emit_start`, except that they read what to provision from the read-only block, so one
blob serves every program. They copy the command line, map each region with a guard page behind it (`VirtualAlloc`;
`mmap` + `mprotect(PROT_NONE)`), fill `KernelCtx`, call the entry and exit with its result (126: out of memory).

A `*_FIX` row is `position | symbol << 16 | offset << 32`; the symbols are 0 read-only block, 1 data, 2 import address table,
3 entry function. Read-only block: `ExeConst` at 0, region count at 32, scalar count at 40, rows `(KernelCtx offset, bytes or
value)` at 48 and 176, zero words at 304, the constant pool at 320.

The core safety check decodes the emitted user code twice: every instruction must be on the whitelist `X64_DECODE` (which
has no `syscall`, `int`, indirect branch or RIP-relative form), and every branch must land on an instruction boundary or on
`__jot_cap_gate`.

## Errors

`ERROR <code>` on stdout, with the same exit code:

| Code | Meaning |
| :--- | :--- |
| 1 | Usage (prints the usage line), or an unknown format |
| 2 | A source file cannot be read, or an empty / overlong path |
| 3 | Import error: bad path, cycle, more than 32 levels or 64 files, a directive not allowed in an imported file |
| 4 | Lexical or syntax error |
| 5 | Semantic error: names, scopes, types, literal ranges, arity, region lengths, results, capabilities, recursion or call depth over 16 |
| 6 | Construct outside the Stage 1 subset |
| 7 | Capacity: about 440 KiB of source, 512 KiB of image, 511 functions, 480 slots per function, 7168 distinct symbols, 254 tokens per line, 62 nested blocks, 16383 cases in open `switch` blocks, 256 KiB of tables |
| 8 | Core safety check |
| 9 | The output cannot be written, or it is one of the source files |
