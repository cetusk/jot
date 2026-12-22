# `stage1/` — `jotc`, the self-hosted `jot` compiler

`jotc` is written entirely in canonical `.jots` and compiles the Stage 1 subset of `.jots` (docs/PHASE_S3_SPEC.md §3,
docs/PHASE_S4_SPEC.md §1–§2, docs/PHASE_3_SPEC.md slices 3.1 §1, 3.2 §1 and 3.3 §1) to standalone native executables and shared libraries, without any C++ / libc / assembler /
linker. It optimizes scalar, floating-point and AVX2 code, compiles itself to a fixed point, and certifies the machine code it
emits, its own included (`JOT-S1-CERT/1`, docs/PHASE_S5_SPEC.md §1).

```
jotc <input.jots> <output> [pe-exe|elf-exe|dll|elf-so] [--max-io-ops <N>] [--max-io-mb <M>] [--max-alloc-mb <M>] [--diag]
jotc <input.jots> --verify [--diag]
jotc <input.jots> --verify --only <name> [--diag]

scripts\bootstrap_stage1.ps1      Windows: jot.exe -> jotc1.exe -> jotc2.exe -> jotc3.exe, jotc2 == jotc3
scripts/bootstrap_stage1.sh       Linux:   jot     -> jotc1     -> jotc2     -> jotc3,     jotc2 == jotc3
```

Without a format the end of the output name decides, in any case: `.exe` is `pe-exe`, `.dll` is `dll`, `.so` is `elf-so`,
everything else is `elf-exe`. Every format can be emitted on both systems, and the bytes do not depend on the system. Exit 0
prints `BUILT <output> (<bytes> B)`. The usage line of `jotc` itself still lists the two executable formats only, because the
Phase S3 tests pin its text.

**Quotas (Phase 4.7A).** `--max-io-ops <N>` (16,777,216), `--max-io-mb <M>` (256) and `--max-alloc-mb <M>` (512) are the quotas of
`jot build` for a `pe-exe` / `elf-exe`: capability operations, MiB of I/O and MiB of `cap.arena_*`, 0 for no limit. They stand anywhere
behind the output, each at most once, with a decimal value of 1 to 18 digits (MiB: at most 1048576). Anything else is a usage
error, and with a library or `--verify` they are `ERROR 1`. The main program takes them out of the arguments (`quota_id`,
`quota_put`, words `QTA + 1..3`), `plan_rodata` writes them to `ExeConst` (word 39 of the read-only block for the arenas).

`--verify` as the second of exactly two arguments compiles and certifies without writing a file:

```
VERIFIED <unit> (<inst_count> insts, <fn_count> fns, depth <D>, stack <S> B) cert=<64 hex digits> ir_root=<64 hex digits>
```

A unit with `req proof.wcet_cycles(N)` has ` wcet=<C>/<N>` at the end of that line, and behind it, one with
`req proof.zero_alloc()` has ` zero_alloc` ("Real time" below). The line of every other unit is the one above.

With a format behind it, `--verify` is an output name like any other.

**`--verify --only <name>` (Phase 4.5B).** Compiles and certifies the whole unit as `--verify` does (nothing is written), then
reports one span: `<name>` is matched like `jot verify --only` (Stage 0) does it, exactly first (`entry` or the unit name: the
entry span; then an `@fn` name), else as the prefix of exactly one of the unit name and the `@fn` names. The name is resolved in
`link_code` (`only_resolve`), before the certifier reuses the symbol tables; the certifier counts the instructions of every span
(`ONI`). The line is

```
VERIFIED <unit>::<span> (<inst_count> insts, stack <S> B)
```

with `<S>` the frame of the span plus the deepest use below it, as for the unit. A name that matches nothing prints
`REJECTED <unit>::<name>: no such function`, one that is the prefix of several `REJECTED <unit>::<name>: ambiguous`, both with
exit code 2; a unit the certifier refuses gives its `ERROR <code>` as always. `--only` without `--verify` in front of it is a usage
error (`ERROR 2`).

**`--diag` (Phase 4.3).** When the last of two or more arguments is `--diag`, it is taken away before the arguments are read
(Phase 4.4.5B: so `jotc <input.jots> --diag` is a usage error, never an output file named `--diag`),
and an error line says where the first error is: `ERROR <code> (<category>) <file>:<line>`, with the categories `usage`, `io`,
`import`, `parse`, `semantic`, `subset`, `capacity`, `certifier` and `output` for the codes 1 to 9. Without `--diag` every byte
of the output is what it was (`ERROR <code>` and a line feed). The file and line are those of the first `need` / `fail` that
fired: the byte the lexer or `source_line` was at (`diag_at`, called from `source_step`), the last line of a file when the
error comes at its end (an open block), and the `@import` line of the importer when an imported file cannot be read
(`diag_load`). An error of the whole unit (the call graph, the certifier, the output) names the entry file with line 0. A
library that was found above the entry file is shown with the path it was read from (`diag_tail`).
Phase 4.7C: a certifier error says which check of `JOT-S1-CERT/1` failed first and where: `ERROR 8 (certifier:<reason> pc=0x<pc>
fn=<f>) <file>:0`, the pc counted from the first code byte (the gate, else the entry), `<f>` the function index (0 the entry).
Reasons: `code_size`, `cap_gate` (the gate's bytes, or a refused `call __jot_cap_gate`: operation, grant, `EXTW`,
`proof.zero_alloc()` / `proof.wcet_cycles`), `bad_instruction` (the first other instruction `cert_step` refused), `bad_span` (frame, far branch,
`r12`, padding, span count), `bad_branch_target` (a jump into the middle of an instruction), `zero_alloc_caps`, `call_graph`,
`parallel_worker`, `wcet_budget` (`cert_latch`). A scratch register the allocator did not keep free (`r10`, `xmm5`) is `ERROR 7`.

A name that is just `.exe` ends in `.exe` too. An output that is one of the source files, by whatever path, is refused
before anything is written: the check compares contents, so links and other spellings are covered, and an unrelated output
file that happens to hold the same bytes as a source is refused too.

**Trust.** `jotc` does not verify programs: it checks names, lexical scopes, types, literal ranges, arity, region lengths of
calls, block structure, capabilities, the form of `req proof.align(R, n)` and `uop.template(name)`, and the call graph, and
it relies on two lines of the `@axiom`: `req proof.align(R, 32)` and `req region.disjoint(A, B)`; `req proof.size`,
`req proof.wcet_cycles` and `req proof.zero_alloc` are for the certifier. It also
certifies the code it emits (below). Bounds proofs, borrows, contracts, termination arguments, the other lines of `@axiom` / `@topology` /
`@silicon` (`ensures fenced(..)` too), the parameter list of the `@wave` (the one of the `@axiom` counts) and canonical spelling and spacing are Stage 0's
job. Run `jot verify <input.jots>` first. `jotc` itself
is verified by Stage 0 (`verify_ir`, `JOT-CERT/6`, `JOT-HYBRID/8`). `JOT-S1-CERT/1` is about machine code only: which
instructions there are, frames and saved registers, control flow, the call graph, capabilities. It does not say that the code
does what the source says, nor that its region accesses stay in bounds; the former is tested against Stage 0's images, the
latter follows from Stage 0's proofs and that. The records in the images say `producer=jotc-stage1/1` (executables) or
`producer=jotc-stage1/2` (libraries), as before.

## Files

Canonical `.jots` has no comments, so this file documents the parts that are not obvious from the code.

| File | Contents |
| :--- | :--- |
| `jotc.jots` | Entry: CLI, the pass driver, error exit |
| `layout.jots` | `Work` / `Src` / `Out` / `Path` access, first-error latch (`need`, `fail`), little-endian output |
| `lexer.jots` | `CHAR_CLASS`, `KEYWORDS`, tokens, symbol table (64-bit FNV-1a, a collision is an error) |
| `imports.jots` | `@import` depth-first search, loading one file at a time, pass segments, output format |
| `parser.jots` | Directives: grants, `@const` tables, `@type struct` / `enum`, `@fn` signatures, entry regions and capacities, region extents (`extent_code`), the real-time lines (`rt_line`), `fp.mode`, `uop.template` |
| `codegen_x64.jots` | Statement table (`OP_*`), statements to IR (`op_*`, `gen_*`), decimal literals (`big_*`), IR (`ir_*`), loop transformations (`loop_hoist`, `append_*`, `split_*`, `unroll_*`) and loop bounds (`trip_*`, `ub_of`) |
| `sha256.jots` | SHA-256 for the sources, the IR root and the provenance record |
| `runtime_x64.jots` | Machine code of `_start` and `__jot_cap_dispatch` for both systems, with fixups; and the back end: last passes over the IR and register allocation (`cg_*`, `cursor_*`, `thread_*`, `live_*`, `color_*`), x86-64 and VEX encoder (`e_*`, `x_*`, `pm_*`) |
| `emit_exe.jots` | Linking, the certifier (`cert_*`, `tcb_certify`) and its vocabulary `X64_FACTS`, PE32+ / ELF64 executables and shared libraries, IR root, provenance record, status line |

The tests pin these nine files and their order, so the back end shares a file with the runtime instead of having its own.

## Passes

The entry runs at most 4096 segments; a segment reads (the rest of) one file line by line. `Work[1]` is the pass:

0. Lex `KEYWORDS`: the keyword with ordinal *k* gets the global value *k*, which indexes every `OP_*` table.
1. Follow `@import` (a segment stops at an import and resumes after it). `ORDER` is the depth-first post-order.
   A path that starts with `lib/` (Phase 4.3) is read from the importer's directory first, as every other one; if it is not there,
   from the directory of the entry file and up to four directories above it (`lib_path`, `..` stays refused in the path itself).
   Such a file is known by the path as written, so `lib/math.jots` imported from anywhere is one file. Up to 256 files may be
   imported (Phase 4.3, as Stage 0); the entry loop runs at most 4096 segments, a few per file.
2. Declarations of every file in `ORDER`.
3. Code of every `@fn` and of the `@wave`, one function at a time.
4. Libraries and `--verify`: the IR root, from the text of every file.
5. Done: patch calls and certify the code (`link_code`), then emit the image, or with `--verify` the certificate.

`Src` holds the text of one file. `end_segment` names the file of the next segment in `Work[38]`, and the entry loads it unless
it is the one in `Src` already. So the size of a program is bounded per file, not in total. The first time, a file is hashed
(SHA-256) for the record and for the check of the output path; every later time its length and a 64-bit checksum
(`text_mark`) have to be the same, or it is error 2. What outlives a segment is copied out of the text: the spelling of every
new symbol to the space below `Src[3928064]`, and the bytes of the `@const` tables to `Out`, where they stay at the end of the
space for code until the code is complete (`hold_pool`, `emit_pool`).

Operands are checked by table: `OP_TYPES` holds the allowed result types of each keyword in its low 32 bits and the allowed
types of the first operand in the high 32 (bit *t* for type *t*). `fold_types` makes one token of `v<8, f32>`, `mask<8>` and
the `<8>` of a vector operation before a line is read. A value is visible from the line after its definition to
the end of its block: `leave_scope` hides the slots a block defined (bit 8 of the type word) and `mark_slots` hides the
results of an `if`, `switch` or loop until it closes. Region extents are 32-bit codes, so the extents at a call can be
compared without evaluating anything: a literal, `2^31 | symbol` for the entry capacity, or `3 << 30 | parameter` for a
length parameter of the function. The entry of a library may also have regions of `M*N` or `M+N` elements, with a literal
from 1 to 8191 as one more operand (`N+1`, `NB*32`, `M*NB*32`), as in `kernels/gemm_f32.jots` and `kernels/q8_gemm_f32.jots`;
the names have to be `u64` parameters, and one name with a literal from 1 to 8191 (`2*N`) is a product, too. `jotc` does not evaluate the length: that the regions are that long is up to the caller, as
for every other length in a library, and that the accesses stay inside is Stage 0's proof.

**Sealed CSR regions.** The entry of a library may have regions with elements of the domain types `csr_ptr<NNZ>` and `index<X>`, which are `u32`
in memory (`sealed_at`), and regions of `N+k` elements for the row pointers. `plan_domain` has the rules: such a region is read-only
and has its `req proof.sealed(R)`; `X` is another region parameter; `NNZ` is the length of another region and of every `index` region. `NNZ`
and the length of `X` need not be parameters: these two are the only lengths that may be free symbols. The seal is a precondition: row pointers that
ascend up to `NNZ`, and indices below the length of `X`. In the JIT the gate of Stage 0 checks it (`SealedCsrMatrix`); whoever calls the `.dll` or `.so`
has to have checked it, and Stage 0 itself writes no library for such a unit.

## Code generation

The statements of a function become nodes of a linear IR as they are read; its closing brace optimizes and emits it
(`cg_function`). Every table has a fixed size and every choice a fixed order, so the code is a function of the source.

A node is one word in each of four arrays: the operation (bits 0–7), a condition, extension or type (8–11), a 32-bit flag or
scale (12–15; `INT` is bit 12 of a vector operation on integers) and up to four operands of 12 bits; an immediate; the links of the list (a constant is in no list); uses,
virtual register, loop depth, the number of bits the value can need, and its block. Values of type 10 (`f32`), 11 (`f64`), 12
(eight lanes, also of integers) and 13 (four lanes) live in `xmm` / `ymm` registers, everything else in general registers.

1. While reading, `ir_op` folds constants, simplifies, decides comparisons by the widths of the operands and numbers values:
   an equal value in a block that is still open is reused. Loads are numbered with a memory epoch, which every store, call,
   loop and branch that stores renews; a store provides the value of the next load from its address. `mem_fold` moves the
   constant part of an index into the displacement.
2. At the end of a block, `if` arms that only compute a few values become `cmov` (`if_select`), invariant nodes leave loops
   without calls (`loop_hoist`), a loop that appends what it filters loses its unpredictable branch (`append_loop`, below),
   and `unroll(U)` puts a loop of `U` copies of the body in front of the original one, which
   does the rest (`unroll_loop`). A body gets all its copies when they are fewer than 256 nodes (in a function below 1100) or the function stays below
   512 nodes, otherwise `U` is halved until they fit (`for_close`); a body with calls or branches is not copied. `cond(if c { … y } else { false })` becomes two conditions (`split_cond`). A call of a
   straight-line function of up to 21 nodes is expanded in place (`cg_record`, `ir_inline`); other small leaf functions are
   replayed in place (Phase 4.5B, below).
3. At the end of the function, unused nodes are removed (`cg_uses`), unrolled loops are taken back, first to last, while more
   than 480 values want a register (`cg_trim`; `unroll(U)` never makes a function too big, but sums that were split stay
   split; a step of a sum that continues the one before it counts once, `chained`), a loop for the rest that provably never runs is taken out
   (`idle_rest`: from 0 to a multiple of the main loop's step), the counter of a vector loop gives way to pointers (`cg_cursors`, below, while there are fewer than 570 values), comparisons that only branches and
   selects read stay in the flags (`cg_fuse`), and constants that no immediate can hold get a register in front of the
   outermost loop without calls (`keep_const`). If no register is left for one that takes a `movabs`, it gets a place in the
   frame there and is a memory operand in the loop (`in_frame`), like some of the multipliers of `hashmap_u64`.
   A load that one floating-point operation or one 64-bit comparison reads becomes its memory operand, unless something in between can write memory (`load_fuse`, `cg_memory`);
   with a `splat` as the reader that is `vbroadcastss ymm, dword ptr [m]` or `vbroadcastsd ymm, qword ptr [m]`. `c ? b + 1 : b` with
   an unsigned comparison is `adc b, 0` or `sbb b, -1` (`cg_carry`), and `x >> k == c` compares `x - (c << k)` with `1 << k`
   when nothing else reads the shift (`cg_ranges`). Exits of `wave.while` loops skip tests they have made (`cg_threads`, below).
4. One backward walk computes liveness and interference (`cg_live`; a use weighs 1 to 4, by what it costs in memory, times 8
   for each of the five innermost loop levels of the function, `heat`: the loop that matters in `gemm_f32` is at depth 6), copies are coalesced from the inside out (`cg_merge`), and the values are colored in
   order. A value that finds no free register takes one from cheaper values or lives in the frame. `cg_color` tries two orders
   of cheapness, the weight and the weight per conflicting value, and keeps the better result; `r10` holds values too, unless
   a value in the frame needs it as the second scratch register (`hand_free`; `hand` stops the compiler with error 7 should
   the two ever disagree). `ymm5` is the same in the other class: `x_free` looks for an instruction that needs two values from
   the frame in registers, such as `vmaskmovps` with mask and data there. Eight-byte slots hold the scalars of this class and four of them in a row a vector; the
   constant 0.0 and the lanes of `iota` never get a slot: without a register they are made again, or read from the constant pool, at each use (`x_again`). Without one, 15 registers `ymm0`–`ymm3` and `ymm5`–`ymm15`
   hold values, otherwise 14; `x_rd` is the check that stops with error 7. A call clobbers what its callee really uses. Both register classes go
   through the same walk; only values of one class interfere.
5. The encoder runs twice, first to measure the distances of the jumps, then to use the short forms. Multiplications by 3, 5
   or 9 times a power of two are `lea` and `shl`, and a test of a value against 0 is left out when the instruction in front
   has set the zero flag by it (`zero_set`, `zero_kept`). Moves at loop edges,
   arms and calls are parallel (`pm_run`), with `r10` and `r11` as scratch registers. The other class has `ymm4` only: it carries
   frame to frame and breaks cycles of registers, and a cycle in a copy that also moves values in the frame is broken
   with one more vector slot behind the spilled ones.

| | Executables | Libraries |
| :--- | :--- | :--- |
| Entry arguments | `KernelCtx`, pointer in `r9` | Win64 / System V: registers, then the stack |
| `@fn` arguments and result | `rcx rdx r8 r9`, `rax`; argument *k* < 4 of a floating-point, vector or mask type in `xmm`*k* / `ymm`*k*; arguments 4–11 on the stack, 8 bytes each, a vector or mask 32 bytes at a multiple of 32 from the first (Phase 4.4.5B); a floating-point result in `xmm0`, no vector or mask result (as in Stage 0) | the same |
| Saved by the callee | `rbx rsi rdi r12 r13 r14 r15`, `xmm6`–`xmm15` | `rbx rbp r12 r13 r14 r15`, for `dll` also `rsi rdi` and `xmm6`–`xmm15` |
| Context | `r12 = &KernelCtx`, `r13 = const_pool`, if needed | `r12 = const_pool`, if needed |
| Frame | `push rbp; mov rbp, rsp; push r12; push r13; sub rsp, n`; then general registers, `xmm` registers and spilled values from `[rbp - 24]` down | pushes and `sub rsp, n`, `xmm` registers from the top of it down; nothing in a leaf that needs nothing |
| Shifts by a variable | `cl` | `shlx` `shrx` `sarx` (BMI2, as in the code of Stage 0) |

A function has one `ret`, at its end. Its epilogue undoes the prologue step by step in reverse and stays in the same form
in all of them (`e_prologue`, `e_return`). `rsp` is a multiple of 16 at every call. Functions start on 64-byte lines, with `nop`s
of the canonical forms (`e_nops`) in front. `udiv` / `urem` by anything but a constant power of two are always
`test r, r; jz; xor edx, edx; div r` with the divisor in a register (`e_divide`); a divisor of 0 gives the fallback.

### `@fn` inlining (Phase 4.5B)

The rules of `src/jot_inline.hpp` (docs/PHASE_4_5_SPEC.md §2), applied to the text (`inl.py` in the generator; `inl_*` here):

* Phase 4.7B: `const.load` and `struct.load_field` are admitted (`INL_KW`); an index of `struct.load_field` counts like that of a load below.
* Pass 2 looks at every `@fn` (`inl_head` behind `fn_declare`, `inl_line` in front of `skip_line`). It is eligible when it is a
  leaf without `cap.*`, `local.*`, `store.vec_nt`, `fence.*`, `wave.while` / `switch` / `case` / `default` / `cond`, `const.len`,
  every other `struct.*` and `enum.*`, `gpu.*`, `arena.*`, `call.*`, `proof.borrow`, `abi.*` (`INL_KW`); has at
  most 24 statements and 8 parameters, each an integer scalar or a region (no `f32` / `f64`, no `local_mut`, none named `to`, `step`, `unroll`, `iter`,
  `steps`, `max_steps`, `true`, `false`), an integer scalar or `void` result (unlike Stage 0, Stage 1 keeps every `f32` / `f64`
  call: the S5 nested-call regression pins its xmm argument moves); its last top-level statement is its only `wave.return(%v)` /
  `wave.return_void`, `%v` a value of the body; and no load or store indexes a value of a `bit.and` of the body. A parameter named
  in a `proof.*` line or a `wave.for` header is structural. A function a `cap.parallel_for` names, or one the `@axiom` applies
  (a name in front of `(`), is never expanded (`inl_never`). The text of an eligible body, without its last statement, is copied
  below the spellings in `Src` (`inl_close`, while it leaves room for the largest source file).
* Pass 3, at a `call.direct` statement of a function that `cg_record` did not take (`op_call`, `inl_site`): every argument is a
  live `%value` or parameter name of the caller with the callee's type (a region: a parameter, `region_mut` for `region` too) or a
  decimal literal of an integer type; a structural parameter takes a parameter or a literal; a callee with a `wave.for` is not
  expanded inside a loop of the caller; at most 32 expansions per caller and at most 512 statements after each (as Stage 0
  counts them); and the function has fewer than 1100 IR nodes and 400 slots. Then the parameters of the callee are bound, in an
  epoch of their own (`2^31 | expansion`), to the slots of the arguments (a literal gets a slot that holds its IR value), the call
  gives a placeholder result, and right after the line `source_step` replays the recorded text through `statement` with that
  epoch (`inl_replay`; its `proof.stack_bound` is dropped). The names the replay binds are logged (`bind_var` → `inl_log`) and
  restored afterwards, and the result of the call takes the value of the callee's `%v`.
* Every `@fn` body is still compiled, so the spans (entry + one per `@fn`) are those of Stage 0. Like Stage 0, `spatial_cell_id`
  (25 statements) stays a call. Expanded bodies are estimated again, so the code estimate allows 320 bytes per function
  (192 before).

### Loops

**Append loops** (`append_shape`, `append_loop`). In

```
wave.for %i = 0 to %n step 1 iter(%len = ..) {  .. if (keep(i) and %len < %limit) { Out[%len] = v; %len + 1 } else { %len }  }
```

the branch on `keep` is as unpredictable as the data. Two changes remove it. A loop in front walks `%n` down to behind the last
`%i` with `keep(%i)`; the dropped iterations would not change anything. Then the body stores whenever there is room, and `%len`
advances by `keep`:

```
while n != 0 and not keep(n - 1) { n = n - 1 }
for i = 0 to n { if (len < limit) { Out[len] = v; len = len + keep(i) } }
```

`%len < %limit` stays a branch, which is taken until the space is used up, so nothing is stored at or behind `%limit`, not even
for a limit of 0. A rejected element is stored only at the place of the next kept one, and there is a next one, because the last
iteration keeps its element: the memory afterwards is the same as without the change, the free space included (Suites 24 and 35 compare it).

Nested tests are the same loop. `append_merge` first turns `if (a) { if (b) { S } else { Y } } else { Y }`, where `Y` only yields
values and both yield the same ones, into `if (a and b) { S } else { Y }`, whichever of the two is `keep`. What stands between the
two `if`s is then computed in every iteration, so it has to be pure, or a load at `%i` from a region that is as long as the loop.

The conditions: the entry, not an `@fn`; a counter from 0 in steps of 1; nothing in the body with an effect except this one
store; `keep` one comparison that depends on no loop variable but the counter; a `%limit` that does not change in the loop and is at most the length of `Out` (its
extent, or the smaller one of that and another value, `capped`); every load of the body from a region that `req region.disjoint`
separates from `Out`; everything else the arms yield either stays or is selected by `keep`.

**Pointer cursors** (`cursor_loop`). A loop without branches and calls that uses its counter `i` only to address vectors and floating-point
values gets pointers and a count of iterations: `[rX + 0]`, `[rX + 32]`, .., `add rX, 128`, `sub count, 1`,
`jne`. An index is `v + c * i + k` (`affine_row`, `affine_node`) with one value `v` from outside of the loop and constants `c` and `k`; accesses with the
same region, `v`, scale and `c` share a pointer (`cursor_key`), `k` goes into the displacement, and the pointer advances by `c` times the step. So the
two panels of the `6x16` loop of `gemm_f32` have a pointer each, 96 and 256 bytes per round of `unroll(4)`, and no multiplication is left in the loop. There may be up to
eleven pointers when they replace more index computations than there are pointers, or as many and more than four (the six rows of the `4x2` tile of `q8_gemm_f32`, whose loop then
has no access to the frame), otherwise up to four, with four or more accesses each on average. Stores move behind the loads when those read neither what is stored in front of them nor a region that may overlap
(`cursor_sink`), so `axpy_f32` does its four loads and `vfmadd231ps` with a memory operand first, then four `vmovaps`.

**Exits that decide the next branch** (`cg_thread`). Behind a `wave.while` whose condition tests what it loaded there is often an `if`
on the same tests (the probe loops of `hashmap_u64`). Up to four tests make 16 cases. A condition is the set of cases in which it holds,
so the sets at each exit of the loop (`thread_exit`) show which arm follows, if the values in front of the `if` are the ones the loop
computed last: the same operations on the same loop variables, and no store in between (`thread_twin`). Such an exit goes to
its arm directly, behind a second copy of those values that the arm reads (`thread_needs`). The exit without tests, when
`max_steps` is used up, takes the ordinary way.

### Phase 4.3 operations

Each of these is made of nodes the code generator already has (`gen_access` sends recipes 130 and up to them), so the
certifier, the register allocator and the cost model see nothing new, and the results are those of Stage 0 bit for bit:

* `fround` / `ffloor` / `fceil` / `ftrunc` of `f32` / `f64` (`gen_round`), without `vroundss` / `vroundsd`: below 2^p (2^23, 2^52) the
  magnitude rounds to even as `(|x| + 2^p) - 2^p`; floor and ceiling of the magnitude are one away where that went the other way;
  the result gets the sign of `x` (`-0.0` stays, `ceil(-0.3)` is `-0.0`). From 2^p on, and for a NaN, it is `x · 1`, which quiets a
  signaling NaN as `vround` does. Of `v<8, f32>` / `v<4, f64>` they are `vroundps` / `vroundpd` (`gen_access`, an `FSQRT` node whose
  flags 1..4 are the rounding control less 7: `0x08` nearest even, `0x09` floor, `0x0A` ceiling, `0x0B` toward zero, precision
  exception suppressed), as in Stage 0.
* `cast.u64_to_f64` / `cast.u64_to_f32` (`gen_u2f`): the signed conversion below 2^63, else half the value with the lost bit kept
  (sticky) and doubled, so it is rounded once. `cast.f64_to_u64_trunc` (`gen_f2u`) saturates: a NaN and everything below 1 is 0,
  2^64 and above is 2^64 - 1, between 2^63 and 2^64 it converts `x - 2^63` and sets the top bit.
* `imul.hi_u64` (`gen_mulhi`): four 32 × 32 products and their carries. `bit.rol` / `bit.ror` of `u64` / `u32` (`gen_rot`): the count
  modulo the width, `(x << l) | (x >> ((w - l) mod w))`. `bit.bswap` (`gen_bswap`): three rounds of byte, half-word and word swaps of
  the 64-bit pattern, shifted down to the width and normalized (a signed result is sign-extended).
* `sdiv.checked` / `srem.checked` of `i8`..`i64` (`gen_sdiv`): `udiv` / `urem` of the magnitudes and the sign put back (the quotient
  negative if the signs differ, the remainder with the sign of the dividend); a zero divisor and MIN / -1 give the fallback.
* `cast.bitcast_f32_to_u32`, `cast.bitcast_u32_to_f32`, `cast.bitcast_f64_to_u64` and `cast.bitcast_u64_to_f64` are other spellings of
  the `bitcast.*` operations.
* `imul.hi_i64` (recipe 142): the unsigned high product less `b` if `a < 0` and less `a` if `b < 0`. `cast.u32_to_f32` / `cast.u32_to_f64`
  convert the zero-extended value as an `i64` (one rounding). `cast.f32_to_u32_trunc` (144) saturates as `cast.f64_to_u64_trunc` does
  (NaN and below 1 give 0, 2^32 and above 2^32 - 1). `mask.lt_f64` (145) is `vcmppd` with predicate `LT_OQ`; `cast.v8i32_to_v8f32` (146)
  and `cast.v8f32_to_v8i32_trunc` (147) are `vcvtdq2ps` and `vcvttps2dq`. `select.vec` is `select`; `reduce.max` takes `v<4, f64>` as well
  as `v<8, f32>`. `iadd` / `isub` of `v<8, i32>`, `v<8, u32>`, `v<4, i64>` and `v<4, u64>` are `vpaddd` / `vpaddq` / `vpsubd` / `vpsubq`, and
  `load.vec` / `store.vec` move them.

### Phase 4.3 data: structs, enums, local buffers, text constants

* `@type struct` (`type_line`): up to 64 fields; a field is a scalar, another complete `@type`, or `array<T,K>` of a scalar
  (`K` ≤ 4096); fields have to be naturally aligned, inside the size and must not overlap. A field row is
  `name | type << 16 | offset << 32 | K << 48`. A path `a.b[k].c` (at most 8 names, `field_path`) adds up the offsets;
  `struct.load_elem` / `struct.store_elem` take the array path and an index that is a literal below `K` or an SSA value `%k`
  with `K` ≤ 4096 (64 before Phase 4.7B) and a `proof.bounds(%k < L)` or `proof.affine_bounds(%k < L)`, `L` a literal ≤ `K`, in scope (Stage 0's rule;
  Phase 4.4.5B: `k` may also be a parameter of the function written without `%`, which Stage 0 does not take):
  earlier in the same block or in an enclosing one. `op_witness` keeps those witnesses at `WIT` (88704: their number, then
  `slot | L << 16 | block level << 32`, at most 128 with `L` < 65536), `}` drops the ones of the block that ends (`wit_drop`), so
  the witness of a closed `wave.if` arm proves nothing behind it. The address is `R + i·size + off + k·elem`, one scaled index each.
  Phase 4.7B: a guard is a witness, too. `wit_guard` adds one for the value of `%i` behind `wave.cond(%c)` and in the block of
  `wave.if (%c)`, `%c = cmp.lt(%i, L)` with a constant `L` (bits 48 on: the IR node, the slot is 65535). `value_bound` takes the least of
  those, of the type's width, of a constant, of `bit.and(%x, m)` with a literal `m`, and follows up to 8 `select.scalar(cmp.lt(%i, L), %i, %f)`.
  Phase 4.7 (QA): the same rule holds for the dynamic index of `load.scalar` / `store.scalar` on a parameter `region<T, N>` /
  `region_mut<T, N>` with a literal `N` (`guard_index`): an index (or one of up to 8 `iadd(%x, c)` it is made from) that some
  `cmp.*` compares with `N` is refused unless a witness proves it below `N` less its addend, so `cmp.ge`/`gt`/`le`/`ne`, signed
  or swapped compares, `%i + 1` and uses behind the guarded block do not pass. Stage 0's `verify_ir` refuses the same
  accesses (`ir.elem_bounds`, `check_scalar_guards`), also for `load.vec` / `store.vec`.
* `@type enum` (`enum_line`): `tag_type u8|u16|u32`, `variant Name[(f:T, ...)] @tag(n)` with scalar fields laid out one after the
  other with natural alignment, and `layout tag_offset=.. payload_offset=.. size=.. align=..` (Stage 0's rules: tags unique and
  in range, tag aligned and in front of the payload, every payload inside the size, `align` a power of two up to 64 and at least
  every alignment). `ENM + s` holds `1 | tag type << 8 | tag_offset << 16 | payload_offset << 32`; the rows of an enum are a
  header `name | tag << 32` (type 0) for each variant followed by its fields. `enum.tag` loads the tag, `enum.payload(E, i, V, f)`
  one field, `enum.store(E, i, V, v...)` stores the tag and then every field of `V`, in order (`op_enum`).
* `%B:local_mut<T, N> = local.buf<T, N>()` (`op_local`): at most 2048 bytes, at most four per function and 4064 bytes together
  (room for the three pushes of an executable), a scalar or a complete
  `@type` element. The buffers lie at the bottom of the frame above the outgoing arguments; the address is a parameter 12..15
  that the prologue makes with `lea`, the bytes are zeroed with vector stores where the line stands, and the value may be passed
  as a `region_mut` of `N` elements. Its index in `load.scalar` / `store.scalar` (and the row index of `struct.*` / `enum.*` on a
  `local.buf`) is a literal below `N` or a value with a witness `L` ≤ `N` less its addend (`local_index`). A function with a `local.buf` is not inlined. The certifier counts the frames along every
  call chain twice: all of them at most 16 KiB, and without the local buffers at most what the unit declares (see *Control flow*). Phase 4.4.5B: `e_frame` refuses a frame
  of more than 4096 bytes with its pushes, local buffers, spill slots and saves with error 7, the very limit `cert_function` checks,
  so a frame is refused once and with one code: 2 × 1024 bytes and 2048 + 1984 bytes pass, as in Stage 0, 2 × 2048 bytes do not.
* `@const bytes NAME = utf8("...")` (`utf8_text`): printable ASCII with `\n \r \t \\ \" \0 \xHH`; anything else is error 4.
  For the IR root every `\xHH` is written as Stage 0's canonical text does (`put_canon`, `canon_x`): a short escape, the
  printable byte itself, or `\x` with lowercase digits, so `\xFf` and `\xff` give the same root.
* `field name:array<T,K>` is one word: blanks between its six tokens are error 4, as in Stage 0.
* `@fn` has up to 12 parameters and an entry of a `dll` / `elf-so` up to 12; an executable's entry too (Phase 4.5B: beyond seven it gets
  the extended runtime, see error 5 below). Beyond the registers they are
  passed on the stack, at `rsp + 32` and up (Win64) or `rsp + 0` and up (System V) of the caller (`e_xarg`, `e_params`).
* Phase 4.4.5B: an `@fn` takes `v<8,f32>`, `v<4,f64>`, `v<8,u32>`, `v<4,u64>`, `v<8,i32>`, `v<4,i64>`, `mask<8>` and `mask<4>`
  parameters (`fold_types` runs on its header line): `ymm0`–`ymm3` by position, and behind the fourth 32 bytes at a multiple of
  32 from the first stack argument (`fn_begin` places them, `op_call` packs the place of each argument 4..11 into the `XARG` nodes,
  6 bits of 8-byte units each, `e_xarg` stores there; scalars keep their 8 bytes, so code without vector arguments is unchanged).
  The certifier lets a function read 256 bytes of stack arguments. Neither results nor entry parameters are vectors (Stage 0 has
  neither), and Stage 0 has no vector parameters at all.

### Phase 4.4: operations 9–38 and `cap.parallel_for`

* `@cap.grant(...)` also takes `env` (64), `alloc` (128), `net` (256), `parallel` (512) and `ffi` (1024) (`grant_line`). They are
  words compared by hash, not keywords, so they stay free as names.
* The thirty operations of docs/PHASE_4_4_SPEC.md are the keywords `cap.<name>`, recipes 9–38 in Stage 0's order (`CAPX` of the
  generator). An operation needs one of the grants in `CAP_NEED16`:
  * `stderr_write`: `stdio`. `sleep_ns`: `clock`.
  * `env_get`: `env`. `arena_*`: `alloc`. `net_*`: `net`. `ffi_call`: `ffi`. `parallel_for`: `parallel`.
  * `fs_open`, `fs_seek`, `fs_close`: `fs_read` or `fs_write`. `fs_open` also checks the mode at run time against `ExeConst`.
  * `fs_fd_read`, `fs_stat`, `fs_readdir`: `fs_read`. `fs_fd_write`, `fs_mkdir`, `fs_remove`: `fs_write`.
* Phase 4.7C: `cap.last_error()` is recipe 54 (any I/O grant, mask 8159); the certifier refuses it under `proof.zero_alloc()`.
* The fifteen operations of docs/PHASE_4_7_SPEC.md (Phase 4.7A) are recipes 39–53, with the grants `random` (2048) and `tty` (4096):
  * `random_bytes`: `random`. `tty_mode`, `tty_read_key`, `tty_size`: `tty`. `clock_wall_ns`: `clock`. `stdio_write_at`: `stdio`.
  * `fs_sync`, `fs_rename`, `fs_truncate`, `fs_fd_write_at`: `fs_write`. `fs_fd_read_at`: `fs_read`. `net_send_at`, `net_recv_at`,
    `net_poll`, `net_resolve`: `net`.
  * The dispatchers check a slice `(offset, length)`, the 16 bytes per socket and 8 per event of `net_poll` and the 8 per address of
    `net_resolve` to the byte. `local_arg` applies the same rule to constants for a `local.buf`.
  * `START_EXT_*` puts a terminal that `tty_mode` switched back behind the call of the entry (`tty_restore` in the generator).
* Lowering is the same `mov rdx, r12; mov ecx, op; call __jot_cap_gate` as for 1–8, with arguments 0–3 at `KernelCtx + 80..104`.
  Arguments 4 and 5 (`net_udp_send_to`, `net_udp_recv_from`, `ffi_call`, `parallel_for`) go to `KernelCtxExt + 360 / 368`, stored
  right in front of the gate (control node 45, `e_xarg`).
* A unit that uses any operation 9–54 gets the extended runtime. Pass 2 marks those operations in `EXTW`; it scans the `@wave` and
  `@fn` lines itself, because `begin_text` runs before pass 3. The extended runtime is `START_EXT_*` and `DISPATCH_EXT_*`:
  * the 384-byte `KernelCtxExt`, with `CapRuntimeState` and `ExtState` behind it;
  * on Windows, a `.data` of 242,496 bytes, and the 30 imports of `PE_IMPORTS_EXT`
    (`kWinImportsPar` and, Phase 4.5B, the persistent pool's `CreateEventA`, `SetEvent`, `WaitForSingleObject`);
  * on Linux, a `.bss` of 111,424 bytes;
  * Phase 4.5B: the persistent worker pool of Stage 0 (`ExeConfig::persistent_pool`, now set in `stage1_ext_config`): the
    256-byte `PoolState` behind `ExtState` (64-aligned: 242,240 on Windows, 111,168 on Linux), workers that park on kernel32
    events / a futex between `cap.parallel_for` calls instead of being created for each, in `DISPATCH_EXT_*`.

  The image of any other unit stays the same byte for byte.
* `cap.parallel_for(worker, count, threads, In, Out, extra)` is admitted in the `@wave` and, since Phase 4.7B, in an `@fn` (`par_site`):
  * The worker is an `@fn (begin:u64, end:u64, In:region<T1, N1>, Out:region_mut<T2, N2>, extra:u64) -> u64` with literal
    `N1`, `N2` below 2^30.
  * `In` and `Out` are two different entry parameters (any of the 12) with `req region.disjoint`, the same element types and at
    least `N1` / `N2` elements; a region of symbolic length counts with the bytes its `arena.reserve_va` gives it (Phase 4.4.5B:
    the check is never skipped, and no worker touches more than 2^40 bytes).
  * In an `@fn`, `In` and `Out` are two parameters of literal length. `par_site` files the site at `PRQ`, `par_call` what every
    `call.direct` hands on at `CAM`, and before the certifier starts `par_paths` follows the two regions up through every caller: at
    each call of the `@wave` they have to be two entry regions with `req region.disjoint`, and there has to be such a call (error 5).
  * `In` may be an `@const` table; `Out` never.
  * A unit has at most 64 workers and 64 sites in `@fn`s (error 7).
  * The code passes only the worker's row in `kParallelTable` as an integer. That table is in `.rodata`: count, then rows of
    (worker offset from the entry function, `In` bytes, `Out` bytes), FIX symbol 4. Every extended image has one; its count is 0
    without workers, so op 38 fails before it reaches a thread import.

  The dispatcher partitions `[0, count)` into `T = min(threads == 0 ? min(hw, 32) : min(threads, 32), count)` ranges
  `b_k = count·k / T`, runs the worker on Windows threads or `clone` + futex threads, joins them all and returns the wrapping
  sum (`u64` max on failure). Phase 4.6R: when a pool thread cannot be created, the workers the same call did start are stopped
  and released (exit flag, wake-up, wait for the thread, its event and handle or its stack) before the call fails; the pool is what
  it was, and a later call tries again.

### Phase 4.7B: tables as regions, shorter regions, loop bounds

* An `@const` table is an operand wherever a `region<u8, M>` is only read: operand rule 31 (the buffers of `cap.*` operations 1–54 that
  the host reads), 28 (`In` of `cap.parallel_for`) and an `@fn` parameter of type 130 (`region<u8>`). The value is the node `TLOAD | TADDR`, a
  `lea d, [rip + pool + offset]`. The rules 8, 29 and 30 and every `region_mut` parameter refuse it with error 5. Word 37 of the
  read-only block is the size of the pool: the dispatchers accept a buffer in `.rodata` only inside it and only when the
  operation reads (`bounds` in `src/jot_aot_exe_runtime.hpp`).
* `call.direct` accepts a region of literal length for a parameter of any smaller literal length (`op_call`).
* `req region.disjoint_all(A, B, ..)` (`disjoint_all`) sets the `region.disjoint` bits of every pair. The IR root binds the line as written.
* Linux: `START_*` calls `madvise(MADV_NOHUGEPAGE)` for a region of 2 to 4 MiB (`kSmallPagesMin` / `kSmallPagesMax`). The 4 MiB arenas of
  `jotc` are the first that hold a whole aligned 2 MiB; with transparent huge pages set to `always`, one touch there cost 2 MiB of memory.
* `proof.terminates(max_steps = K)`: `K` up to 2^40, loaded with `mov r, imm64` above 32 bits. `parameter * K` saturates as before.

### Floating point and vectors

Every floating-point and vector instruction is VEX encoded (`e_vex`); a function that touches a `ymm` register ends with
`vzeroupper; ret`. Without `fp.mode(bounded_reassoc)` the results are the ones of Stage 0, bit for bit up to the payload of a NaN:

* Comparisons are ordered. `ucomis` sets one usable condition for `>` and `>=` only, so `<` and `<=` swap their operands, and
  `==` is `a >= b and b >= a` (`gen_fcmp`). `fmin(a, b)` and `fmax(a, b)` are the instructions: `b` if one is a NaN.
* `const.f32` / `const.f64` read a decimal literal exactly, with 96 digits of 32 bits, and round once, to even. A literal
  without a digit other than 0 is ±0 whatever its exponent.
* `mask.lt_*` compares lanes as signed numbers, so the count is clamped to 2^31 - 1 first. `iota` is a load from 32 bytes that
  `hold_pool` puts behind the `@const` tables (`JotRodata` in the code of Stage 0).
* `mask.lt_f32(a, b)` is `vcmpps` with the ordered, quiet predicate 17, so a NaN gives a lane that is off. It is the only predicate
  of `vcmpps` that the certifier takes.
* `load.masked` / `store.masked` are `vmaskmov`: lanes that are off are not accessed. `align=32` becomes `vmovaps` / `vmovapd`,
  which fault on other addresses, so it needs the `req proof.align(R, 32)` (or a larger power of two) of that parameter in the
  `@axiom` and is refused in an `@fn`.
* `store.vec_nt<8>(R, i, v)` is `vmovntps`, for `f32` and under the same conditions as `align=32`. `fence.store()` is `sfence`. The one
  in front of `wave.return_void` is emitted directly in front of the epilogue (`e_return`), where the certifier wants it in every function
  with `vmovntps`; without it the unit is error 8. A fence elsewhere stays where it is and does not count. No store moves
  across a fence.
* `gather<8>(R, idx, m)` is `vgatherdps` (`x_gather`): `R[idx[l]]` in the lanes of the mask, +0.0 in the others. `idx` has to be a load from a
  sealed `region<index<R>, ..>` of the entry, and if that was a `load.masked`, the mask has to be the same one (`gen_gather`). The instruction
  clears its mask register, so the mask is made anew in `ymm4` every time: `vpcmpeqd` for `mask.all_true<8>()`, a copy for every other one. Then the
  destination is zeroed. `ymm4` is never allocated and the indices are live in front of the definition of the result (`live_value`), so
  the three registers differ, as the instruction demands. If the result or the indices have no register, `ymm5` stands in, which `x_free` keeps
  free then; if neither has one, the result goes through `ymm0`, whose value waits in the frame. `load.vec` and `load.masked` also load `v<8,u32>`.
* `hint.prefetch_t0(R, i)` is `prefetcht0` of the address of `R[i]`. It is no access: it cannot fault, nothing is ordered by it, and the index
  needs no bound. Every copy of an unrolled body has its own, and cursors address it like a load.
* `idot.i8x16(A, i, B, j)` is eight `i32`, each the sum of two neighbouring products of the 16 signed bytes at `A[i]` and `B[j]`
  (`gen_bytes_dot`): both sides are extended to 16 bits (`vpmovsxbw`, a load), then multiplied and added in pairs (`vpmaddwd`, which is
  `FMUL` with `INT`). The sums are at most 2 · 128² = 32768, so they are exact for every byte, -128 · -128 included; `vpmaddubsw`, which saturates, is not used. The extended loads are
  nodes of their own with a value number, so rows that share an operand extend it once. `iadd` of `v<8,i32>` is `vpaddd`
  (`FADD` with `INT`), and wraps. `splat<8,i32>` takes an `i32`.
* `reduce.add` of `v<8,i32>` and `reduce.max` of `v<8,f32>` (`gen_sum`, `x_reduce`) go the way of `reduce.add` of `v<8,f32>`: the upper half onto the lower one, then pairs, then the last
  two. The integers are shuffled by `vpshufd` and stay in the integer domain. The maximum is `vmaxps` with the operands in
  the order of Stage 0, so a NaN or a zero of either sign comes out the same. In the copies of an unrolled body, `cast.i32_to_f32` of such an
  integer sum is `vcvtdq2ps` in the register the sum is in (`sum_stays`), without the way through a general register (`vmovd`, `vcvtsi2ss`) that it takes elsewhere.
* `fexp.fast(x)` of `v<8,f32>` and of `f32` is e^x without a call or a table (`gen_exp`): `x` is clamped to [-87.33654, 88.72284], `k` is `x · log2 e`
  rounded to even by adding and subtracting 1.5 · 2^23, at most 127, `r = x - k · ln 2` with `ln 2` in two parts (Cody and Waite, two `vfmadd`), `p(r)` a polynomial of degree 5
  by Horner's rule, and the result `p(r) · 2^k`, where 2^k is `vcvttps2dq`, `vpslld 23` and `vpaddd` of the bits of 1.0 (`CVTF` with `INT`). These are the operations of Stage 0 in its order,
  without reassociation in either mode, so the bits are the same for x86-64, ARM64 and both stages; the relative error over [-80, 80] is below 2e-7. A NaN stays a NaN.
  The scalar form runs the same steps on lane 0; only its 2^k uses a `ymm` register.
* The twelve constants of `fexp.fast` (`EXP_LANES`, `exp_const`) follow the lane numbers of `iota` in the constant pool, eight times each. They are always memory operands
  (`x_pool`), never values in registers: in `softmax_f32` and `flash_attn_tile_f32` no register is left for twelve of them. A unit that does not use `fexp.fast` does not get them, and its bytes do not change.

Under `bounded_reassoc`, `unroll(U)` also splits sums (`split_table`): a loop variable that is only added to, by `fadd` or the
addend of `ffma`, gets `U` partial sums, one per copy of the body, which are added in pairs behind the loop. With `unroll(4)` that
is the four `ymm` accumulators of Stage 0. A loop whose copies would need more than twelve partial sums together keeps its sums as they are
and adds in the order of the source (`split_room`), because the sums would not fit into the registers: the twelve accumulators of `gemm_f32` with `unroll(4)`
stay twelve. Stage 0 has the same rule for x86-64 and ARM64, so the results are the same bit for bit. The extra ones start at -0.0, which changes no value, not even -0.0, or at +0.0 when the sum
itself starts there. The remainder loop and the masked tail go on with the combined sum.

`uop.template(dot_f32.fma4x8.masked_tail)` stands for code that is written in C++ in Stage 0. Here it is the text `DOT_BODY`, which
pass 3 reads in place of the entry file. The template replaces one specific `@wave`; a fingerprint over its tokens (`wave_mark`)
refuses every other one with error 6.

## `Work` (64-bit word indices)

| Words | Contents |
| :--- | :--- |
| 0–72 | State: 0 error, 1 pass, 2 file, 3 files, 4 import depth, 5 source top, 6 output position, 8–13 lexer, 14 token cursor, 15/16 section and depth, 17 scope epoch, 18 slots, 19 block depth, 21 function, 24–27 operand, 28–31 counts of functions, constants, pool bytes, fixups, 32 capabilities, 33 format (0 `pe-exe`, 1 `elf-exe`, 2 `dll`, 3 `elf-so`), 43 unit name, 49 the literal has a minus sign, 50–54 text layout, 58 directives seen, 59 top of the case values, 60 symbol of the last operand, 64 length of the text in `Src`, 65 thunk of a library, 73 what a vector operation has between `<` and `>`, 74 its `align`, 75 `bounded_reassoc`, 76/77 the unit uses `iota` (bit 0) or `fexp.fast` (bit 1) / where its lanes are, 78/79 fingerprint of the `@wave` and state of the template |
| 80–95 | Extent codes of the arguments of a call |
| 96, 112 | IR values of the operands; initial value and variable of the loop-carried values |
| 128–133, 181–191 | Code generator, `xmm` class: 128 class of a parallel copy, 129 volatile, 130 lost in calls, 131 classes with spilled values, 132 saved by the function, 133 entry parameters with `proof.align`; 181 spilled, 182 used, 183 allocatable, 184–191 places of the parameters |
| 134, 135 | SHA-256: bytes of the message that are hashed already; IR root: where the next 4 KiB of a line are complete |
| 136 | `--verify` (137: free since Phase 4.4.5B, see 3496) |
| 138–143 | Code generator: 143 loop levels that are too far out to count (`heat`), 138/139 position and register of the zero flag, 140 exits that skip a test (their number), 141/142 the one that is being emitted and the nodes of its copy |
| 144–180 | Code generator: 144 nodes, 145 insertion point, 146/147 memory epoch, 148 loop depth, 149/150 block, 151 calls, 152 estimated size of the code before optimization, 153 result of the statement, 154/155 value numbering, 156 what the function needs, 157 virtual registers, 158–161 used, spilled, allocatable and saved registers, 162–164 encoder pass, labels, jumps, 166 inline records, 168 what the flags hold, 170 volatile registers, 176–179 memory operand, 180 a function is ready |
| 187, 188 | Outside pass 3: place and length of the unit name in the spellings; end of the space for the tree of the IR root |
| 192, 256, 320 | Open blocks (bit set); moves of a parallel copy; values the arms yield |
| 364/365 | `@type`: the current one and their number |
| 384, 400 | Cost of evicting each register; constants that have a register, and while a line is read the digits of a decimal literal (400–495) |
| 496–510 | Real time: 496–503 free (Phase 4.4.5B, see 3496), 504 the cycles of `proof.wcet_cycles`, 505 `proof.zero_alloc`, 506 loops in the table, 507 the first one of this function, 508 cycles of the entry, 509/510 function and loop the certifier is at |
| 512 | Tokens: `kind \| offset << 8 \| length << 40`, value |
| 1024 | Open blocks (8 words): kind, first result slot, results, first loop slot, top, exit and end patch positions (word 3 of other blocks: first slot of the scope; of a `switch`: its first case value), auxiliary |
| 2064–2066 | `--diag`: given; file + 1 and line of the first error |
| 2176 | `@const` tables (4 words): pool offset, bytes, hex position; words 2 and 3 of row *f* also serve file *f*: where the path as written starts + 1 if it starts with `lib/`, the fallback it was found by + 1 |
| 3200, 3328 | Parameters (4 words): name, type, extent, `max_bytes`; entry provisioning |
| 3360, 3392, 3456, 3520 | Loop-carried types; header values (3432–3450 of a library: digest, IR root, record); read-only block (3495: the `cap.arena_*` budget of an extended image, `ExeConfig::ro_alloc`); slots: `IR value << 16 \| type` (bit 8: out of scope) |
| 3496–3519 | Phase 4.4.5B: 3496–3507 largest value + 1 of each of the 12 entry parameters (`proof.size`), 3508–3519 `region.disjoint`: bit *b* of row *a* |
| 4096 | Functions (8 words): code position, parameters, parameter types, result type, `call depth \| first call << 32 \| behind the last call << 48`, extent codes of the parameters (2 words), `clobbered registers \| inline record << 20` |
| 20480 | Calls, two per word: `called function << 20 \| position` |
| 24575 down | Loops of a unit with `proof.wcet_cycles`: `iterations << 21 \| 1 << 20 \| position behind the backward jump` |
| 24576, 32768, 40960 | Symbols: hash, `spelling \| length << 20 \| global value << 32 \| its kind << 48`, `epoch << 32 \| type << 16 \| slot` |
| 20480, 28672, 36864, 45056, 61440 | Certifier, when the code is complete: bitmaps of the places a branch may reach and of the branch targets; function + 1 on each 64-byte line; frame, deepest use below it, color and depth of each function, and in the other four of its 8 words the calls of all functions, one after another (`edge_at`); state of the span, from 61472 `sha256_code`, from 61504 the epilogue that is due, from 61568 the stack of the search |
| 49152 | Values of the cases of the open `switch` blocks, the work stack of the code generator, and (49152–49239, outside pass 3) SHA-256 schedule and state |
| 51200 | Exits that skip a test (4 words, 48 at most): nodes and labels, sets of cases, nodes that the arms read (2) |
| 52000 | Open nodes of the IR root |
| 53248, 55296, 57344, 59392 | IR of the current function: operation, immediate, links, attributes (2048 nodes) |
| 61440 | Interference matrix, 512 × 512 bits; then the pending jumps |
| 65536 | Functions, more (8 words): extent codes of parameters 4–11, types of parameters 7–11 (from bit 48 on `proof.stack_bound` + 1; in row 0 `max_stack_bytes` + 1 and from bit 40 on `max_depth`), bottom of the frame (outgoing arguments and local buffers), bytes of local buffers, and for the certifier the deepest stack use below the function without local buffers |
| 81920–81951 | Places of the parameters of the current function; outgoing argument bytes, local buffer bytes; `local.buf` lengths, offsets and count; the field path being read (offset, type, `K`, end, count) |
| 81952, 82176 | `@type` *s* (64 at most): size at + *s*, number of rows at + 64 + *s*, align at + 128 + *s*; rows (64 each) |
| 86272, 88352, 88896 | Files (8 words, 258): checksum, length, resume point, state, path length, directory length, size on disk, importer; `ORDER`; SHA-256 of every file (8 words) |
| 88640, 88704 | `ENM` of the 64 `@type`s; `WIT`: the `proof.bounds` witnesses and guards in scope (number, then up to 128) |
| 3420–3425 | Phase 4.4 / 4.6B image layout: size of `.data` / `.bss`, size of the import directory, RVA of the base relocations, size of the IAT, RVA of the IAT (`elf-exe`: offset of the dynamic section), size of `.data` in file units |
| 61465 | Certifier: bit 0 the function writes `r12` with something other than its context register, bit 1 it calls |
| 120799, 120800, 120832 | Phase 4.4: `EXTW` the operations 9–54 the unit uses (bit per recipe); `PSC` the region operands of the operation being read (index, then type at + 8); `PARW` the number of workers, then 3 words each: function, `In` bytes, `Out` bytes |
| 121088, 121121 | `GAT`: one bit per function that reaches the gate (itself or through its callees); offset of `kParallelTable` in `.rodata` |
| 121122, 121124, 121125, 121128 | Phase 4.6R, `cap.*` buffers in `local.buf` areas: `LUS` the unit has a `local.buf`, `LXB` a constant length is too long, `LWN` the stack window, `LBB` bytes of the `local.buf`s of the current function (4) |
| 121132 | Phase 4.7A: `QTA`, words 1–3: the quotas of the command line in operations / bytes, 0 not given, `2^64 - 1` unlimited |
| 121168, 121169 | Phase 4.7C: `CSB` the first certifier failure (reason 1–9) and its `pc \| function << 32`, for `--diag` (`prepare` wipes both) |
| 121136, 121140, 131072, 139264 | Phase 4.7B, `cap.parallel_for` in an `@fn`: `PRN` number of sites; `ASL` what the arguments of the `call.direct` at hand are (12); `CAM` one word per call, 4 bits per argument (the caller's parameter, 13 a table, 15 anything else) and the caller from bit 48 on; `PRQ` the sites (`@fn \| In << 16 \| Out << 24`, 64), then the callers `par_paths` still has to look at (64). `CAM` and `PRQ` are written in units with the grant `parallel` only |
| 96000–96063 | Phase 4.5B, the `@fn` inliner (`prepare` wipes 96000–104447): 96000–96002 pending expansion (callee, epoch, result symbol + 1), 96003 expansions, 96004/96005 undo log length / logging on, 96006/96007 expansions and statements of the caller, 96008–96018 the `@fn` pass 2 is reading (function, statements, flags, returns, start + 1, start of the last statement, returned symbol + 1, structural parameters, `proof.stack_bound`s, `bit.and` values), 96020 arguments, 96028–96031 `--only`: length + 1 of the name, spelling, span and result of the match, 96032 `bit.and` values (32) |
| 96064, 96256 | Undo log of the names a replay binds (96 pairs: symbol, old binding); one row of 4 words per function (0: the `@wave`): `text \| length << 20 \| eligible << 32 \| loop << 33 \| void << 34 \| never << 35 \| structural << 40 \| emitted statements << 48`, `returned symbol + 1 \| statements << 16`, the symbols of parameters 0–3 and 4–7 (16 bits each) |
| 104448, 104480 | `--only`: the name (32 words); instructions of each span (2048 words, from the certifier) |

`Work` and `Out` are fresh mappings, and what a small unit does not need of them never becomes resident: tables that have to be empty are only written
where they are not zero (`wipe`), and a symbol is looked for by 16 probes in a row in the first 1024 places, 16 in the next 1024, 16 in
2048 more, then from a place in the last 4096 on through the whole table (`sym_find`, Phase 4.4.5B: before it hashed into levels of
512, 512, 1024, 2048 and 4096 places once each, which spread a kernel's symbols over 14 pages of each of the three tables), so a few
hundred symbols share a few pages. On Linux a kernel takes about 0.6 MiB of resident memory (Phase 4.7.5: peak RSS 612–616 KiB for
`kernels/fft_radix4_f32`, budget 768 KiB; 672 KiB after Phase 4.4.5B, 764 KiB before), a Phase 4.4 application about 0.75 MiB, a module of 2,047 small
functions 1.1 MiB and the compiler compiling itself 1.6 MiB (Phase 4.7.5: 1,608 KiB, budget 1,800 KiB; the LZ77 extended blobs above keep the
resident image small). The image of `jotc` is resident whole, read-only data included. The words of Phase 4.4 that every unit writes therefore lie in pages
other tables use already (61465), and `kParallelTable` and the extended blobs cost nothing more than their bytes.

**2,047 functions.** The rows of the functions take 16,384 words and are the only table that grows with the number of functions
while a unit is read; calls are packed two to a word, and a symbol has one word for what used to be two. The tables of the certifier lie over
those of the compiler, and over the digests of the files, which wait in `Src` meanwhile (`link_code`). Since Phase 4.7B `Src`, `Work` and `Out`
are 4 MiB of address space each (`region_mut<u64, 524288>`, `arena.reserve_va(.., max_bytes = 4194304)`; 1 MiB since Phase 4.2.5); the S3 tests pin these sizes. They
are fresh demand-paged mappings, so the larger arenas cost address space, not memory: a small unit still touches a few pages of each table. The tree of the IR root has 32 bytes per line and function:
it goes between code and tables if there are more than 64 KiB, otherwise to the last 64 KiB of `Out`.

`Src` (bytes): the text of one file at 0, the spellings of the symbols growing down from 3928064, the paths (1 KiB per file,
258 files) from there. Both stay in the last MiB (`SPB`, from 3145728 on), so 20 bits say where a spelling is. `Out` holds the image in its first MiB (the
displacements of the certifier and the 512 KiB of code did not grow). The last 64 KiB of that MiB are the other tables of the code generator during pass 3 (words: 122880
value numbering, 123904 live sets or the partial sums of a loop, 124928 map of a cloned body and label positions, 126976 weights
and register masks, 127488 colors, 128000 costs, 128512 inline records, 130560 open blocks) and the byte string under the IR root afterwards.
Types are 1 `bool`, 2–5 `u8`–`u64`, 6–9 `i8`–`i64`, 10 `void`, 11 `f32`, 12 `f64`, 13 `v<8, f32>`, 14 `v<4, f64>`, 15 `v<8, u32>`,
16 `v<4, u64>`, 17 `mask<8>`, 18 `mask<4>`, 19 `v<8, i32>`, 22 `v<4, i64>`, 24–87 structs and enums; regions add 128 (`region`) or 256
(`region_mut`), a `local.buf` is 256 as well, and bit 9 of a slot word marks a hidden slot. An `@fn` row packs the types of
parameters 0–6 in 9 bits each, those of 7–11 are in word 4 of its `SIGX` row.

## Shared libraries

A pure unit (`@cap.grant(none)`) with up to twelve parameters becomes a library that exports `jot_<unit>` (Win64 C ABI in a
`dll`, System V C ABI in an `elf-so`, `f32` and `f64` included; `region` and `region_mut` are pointers, lengths are not checked), and the 32-byte
objects `jot_<unit>_cert_digest` and `jot_<unit>_ir_root`. It imports nothing.

* `dll`: `.text` (a `DllMain` that returns 1, then the code), `.rdata` (digest, IR root, constant pool, export directory,
  an empty relocation block), `.jotcert` (the record). The image is position independent, `DYNAMIC_BASE`, `NX_COMPAT` and
  `NO_SEH`; a thread on its stack commits 64 KiB.
* `elf-so`: headers, read-only data with `.hash` `.dynsym` `.dynstr` `.note.jot.cert`, `.text`, and `.dynamic`. The read-only data shares the
  first page with the headers; if it is larger than 3.5 KiB, it has pages of its own behind `.text` (`link_lib`; `lib_data` writes it once to measure it). The soname is
  `lib<unit>.so`. No relocations, no writable and executable page. `DF_BIND_NOW` / `DF_1_NOW` and a `PT_GNU_RELRO` over the page of
  `.dynamic` (Phase 4.6B): the loader makes the only writable page read-only.
* A unit with `@const` tables, `iota` or `fexp.fast` enters through a thunk `lea r10, [rip + pool]; jmp body`, the only RIP-relative instruction.

The IR root is the one Stage 0 gives the unit (`ir::merkle_root` in `src/jot_ir.hpp`): a SHA-256 tree over the lines of the
canonical text, with the imported files behind the leading `@module` / `@cap.grant` lines, between which `@import` lines may
stand (`root_step`). A line without a block, such as a `@const` table, is hashed in pieces of 4 KiB (`node_byte`), so its length
does not matter. `jot_<unit>_cert_digest` is the
SHA-256 of the record, neither Stage 0's certificate digest nor the `cert` of `--verify`. `core_check=pass` stands for the
certifier. The record:

```
JOT-AOT/1
producer=jotc-stage1/2
format=dll | elf-so
unit=<unit>
source=<path>            these two lines for every file in ORDER
sha256=<digest>
ir_root=<digest>
sha256_text=<digest of .text>
granted_caps=0
core_check=pass
```

## Runtime

`DISPATCH_WIN` / `DISPATCH_LINUX` are the bytes Stage 0 assembles for a unit granted every capability
(`aot::exe::emit_dispatch` in `src/jot_aot_exe_runtime.hpp`); `jot bench` (`phase_s3`) fails if they differ. The same holds for
`DISPATCH_EXT_WIN` / `DISPATCH_EXT_LINUX` in `emit_exe.jots` (Phase 4.4: `emit_dispatch(.., stage1_ext_config())`, every operation 9–54,
padded with `int3` to a 64-byte line; Phase 4.4.5B: it refuses at run time every operation 9–54 whose bit is not set in
`ExeConst::allowed_ops`, which `plan_rodata` sets for an operation 9–54 (Phase 4.7C: 54 `cap.last_error`) one of whose capabilities is
granted (`allowed_ext_ops`), reads the
`cap.arena_*` budget from word 3495 of the read-only block (`ExeConfig::ro_alloc`), and closes the socket of a `net_tcp_connect`
that fails while it waits). `START_EXT_*` are `START_*` with every displacement into the state 64 bytes further, behind
`KernelCtxExt`; the Linux one also stores `envp` for `cap.env_get`. `START_*` come
from the same assembler and follow `emit_start`, except that they read what to provision from the read-only block, so one
blob serves every program. They copy the command line, map each region with a guard page behind it (`VirtualAlloc`; on Linux
`mmap(PROT_NONE)` with a page more on both sides, then `mprotect` of what is between them), fill `KernelCtx`, call the entry and exit
with its result (126: out of memory).

**Phase 4.7.5A: LZ77 extended blobs.** `START_EXT_*` and `DISPATCH_EXT_*` are not kept raw in `.rodata` but as an LZ77 stream
that `emit_lz` decodes into the image, with the raw basic blob of the same system (`START_*` / `DISPATCH_*`) as its dictionary: a
`u64` with the number of token bytes, then tokens — `t < 64`: `t + 1` literal bytes; `64 <= t < 128`: copy `(t & 63) + 3` bytes
from `d + 1` back in the output, `d` the next byte; `t >= 128`: copy `(t & 127) + 3` bytes, `d` the next two bytes (little-endian),
`d < 32768` back in the output, else from byte `d - 32768` of the dictionary — padded with zeros to whole words. The image is
the same bytes as before; `jot bench` (`phase_s3`, `stage1_lz_unpack` in `src/jot_bench.cpp`) decodes the streams and compares
them with what Stage 0 assembles now, so a runtime change in `src/jot_aot_exe_runtime.hpp` has to be regenerated into
`emit_exe.jots`. This keeps the resident image (and the peak RSS below) small.

**Phase 4.6B.** What the dispatchers of Stage 0 always check is in the blobs of Stage 1 as well: regular files only
(`S_ISREG` / `FILE_TYPE_DISK`), `O_CLOEXEC`, no reserved device names and no wildcards on Windows, non-blocking sockets with one deadline
per operation, handles that carry a generation, arenas between two guard pages. The optional `ExePolicy` (`--sandbox`,
`--net-loopback-only`, `--env-allow`, `--max-parallel-threads`) is a feature of `jot build`; its code is only assembled for an
image that has one, so the blobs do not contain it.

**Phase 4.6R: `cap.*` buffers in `local.buf` areas.** The dispatchers accept a buffer in one region or, for a unit that uses
`local.buf`, between the `rsp` of the function that called the gate and the return address of the entry function, at most the
certified worst-case stack `<S>` below it. `plan_rodata` puts that number in the high half of the scalar count (`LWN`,
`local_window`), `START_*` turns it into `CapRuntimeState::stack_hi` / `stack_min`; 0 leaves the window empty: a unit without
`local.buf`, or one that names a `local.buf` with a constant length above its size (`LXB`). That a buffer ends inside its own
`local.buf` is a bounds proof, so it is Stage 0's job like the others.

An `elf-exe` is a static PIE: `ET_DYN` at base 0 without interpreter and relocations, `.bss` at 2 MiB. The 48 bytes at the end of
`.rodata` (`PT_DYNAMIC`: `DF_BIND_NOW`, `DF_1_NOW | DF_1_PIE`) are for tools only. The one absolute address, the slot of the gate, is
written by `_start`: it fills a copy of the page of the slot, makes it read-execute and moves it over the page (`mremap`), so no
page is ever writable and executable. The dispatcher and the slot are at constant distances from `START_*`, and grant bits
in the read-only block (`& 8159`) say whether there is a gate. A `pe-exe` has its import address table in `.rdata` (data directory 12: the loader
makes it read-only once it is bound), nothing of `.data` in the file, and `NO_SEH`.

A `*_FIX` row is `position | symbol << 16 | offset << 32`; the symbols are 0 read-only block, 1 data, 2 import address table,
3 entry function, 4 `kParallelTable`. Read-only block: `ExeConst` at 0, region count at 32, scalar count at 40 (le32; at 44 the bytes of the stack window), rows `(KernelCtx offset, bytes or
value)` at 48 and 176, zero words at 304, the constant pool at 320.

## The certifier: `JOT-S1-CERT/1`

`link_code` runs `tcb_certify` on the finished code before anything is laid out, for every format and for `--verify`. A
violation is error 8 and no file is written. It decodes every byte from the first function to the end of the code and asks the
rest of the compiler three things only: where the functions and the gate start, which capabilities the unit has, and which calling
convention holds. `_start`, `__jot_cap_dispatch`, `DllMain` and the thunk of a library are constants of the linker and
outside the certified range.

**Vocabulary** (`hazard.filter`; `cert_decode`, `cert_facts`). `X64_FACTS` has a word per opcode of the one-byte and `0F` maps
and the three VEX maps: operands, immediate, allowed prefixes, `W`, `L` and digits, register or memory forms, what the
instruction writes. `adc` and `sbb` are there with an immediate only. An instruction without a matching entry is a violation, so are repeated prefixes, unused `vvvv` bits and byte
registers without REX that would be `ah`–`bh`. Not in it: `syscall`, `sysenter`, `int`, `in` / `out`, `rdtsc(p)`, indirect `jmp` / `call`,
RIP-relative operands, `vzeroall`, the gathers other than `vgatherdps`, the prefetches other than `prefetcht0`, `vldmxcsr`, `ldmxcsr` and the rest of `0F AE`, EVEX, XOP. `idiv` is not in it either, since the subset has no signed
division; there is no guard that would make it pass. `div r` has to be the last of `test r, r; jz; xor edx, edx; div r` (same register and
width, not `rax` / `rdx` / `rsp`), and no branch may enter that sequence behind its first instruction (`cert_divide`).

**Frames** (`abi.frame_check`; `cert_open`, `cert_step`, `cert_memory`). The prologue is read as pushes, `mov rbp, rsp`, `sub rsp, n` and
saves of nonvolatile registers from the top of the frame down; each step leaves the instruction that undoes it on a stack, and the
epilogue has to be exactly that stack. Between them nothing writes `rsp`, the frame pointer, or a nonvolatile register that was
not saved, or overwrites a saved one's slot: `rsp` and the frame pointer may only be the base of operands between `rsp` and the
saves, or of the arguments on the stack in the entry function. Nonvolatile are `rbx rbp rsi rdi r12`–`r15` and
`xmm6`–`xmm15`, in an `elf-so` without `rsi rdi` and the `xmm` registers. There is one `ret`, at the end, so every path runs
through that epilogue; if any instruction of the function has `L = 1`, `vzeroupper` is the one in front of the `ret`. At every call
`rsp` is a multiple of 16. A frame has at most 4096 bytes.

**Non-temporal stores** (`cert_body`, `cert_step`). `vmovntps` is in the table with a memory operand, `L = 1` and `W = 0` only, and of
`0F AE` only the bytes `0F AE F8`. If a function contains a `vmovntps`, wherever it is, the instruction in front of the first one of the epilogue has to be
`sfence`, and no branch may go to the epilogue, not even to its first instruction; the `sfence` itself is a place to land. There is
one `ret`, so every path from a non-temporal store to the caller runs through that `sfence`.

**Gathers and prefetches** (`cert_decode`). `vgatherdps` is the one instruction with a vector index (VSIB): `66`, map `0F38`, `W = 0`, `L = 1`, a memory
operand with a SIB byte and a base, where index 4 is `ymm4` and not "none". Destination, mask and index have to be three different registers,
since the processor raises `#UD` otherwise. It writes two registers, the destination and the mask in `vvvv`, and both count for the nonvolatile `xmm6`–`xmm15`. Its base is
never `rsp` or the frame pointer. `0F 18` is in the table with the digit 1, a memory operand and no prefix; like every other operand, that one is never relative to `rip`.

**Integer vectors** (`X64_FACTS`). `vpmovsxbw` is in the table with a memory operand, `L = 1` and `W = 0` only; `vpaddd` of both widths; `vpmaddwd`, `vcvttps2dq` and `vcvtdq2ps` (`0F 5B` with `F3` and without a prefix:
with `66` the same opcode rounds instead, and that one is not in the table) and `vpslld` by an immediate (`0F 72 /6`) with `L = 1`; `vpshufd` with registers and `L = 0`. `vpslld` is the one
instruction with a digit whose destination is `vvvv`, and it counts there for the nonvolatile `xmm6`–`xmm15`.

**Rounding** (`X64_FACTS`, `cert_decode`). `vroundps` / `vroundpd` (`66 0F3A 08` / `09`, `W = 0`, either `L`, `vvvv` unused) and
`vroundss` / `vroundsd` (`0A` / `0B`, `W = 0`, `L = 0`) are in the table with an immediate, and only the explicit rounding controls
`0x08`–`0x0B` (precision exception suppressed) pass; `0x00`–`0x07` (the MXCSR mode, or exceptions) and `0x0C` and up are violations.

**Control flow** (`cfi.call_graph`; `cert_body`, `cert_call`, `cert_graph`). A branch stays in its function and reaches the first byte of an
instruction that is not part of the prologue, of the epilogue behind its first instruction, or of one of the fixed
sequences here. A call goes to the first byte of a function, on a 64-byte line, or to the gate. Between the functions there are
only `nop`s. A depth-first search with three colors over the calls in the machine code finds cycles and, for every function,
the depth of the calls below it (at most 16) and the deepest stack use from it on (frames, return addresses and 48 bytes for
the gate). The limits of `cert_limit` hold for every function of the unit, also for an `@fn` that nothing calls; `<D>` and
`<S>` are those of the entry. Phase 4.6A: the limits are those the unit declares, as in Stage 0. `proof.stack_bound(B)`, 0 ≤ *B* ≤ 16384,
bounds an `@fn` and everything below it (`bound_line`); `abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true)`, 1 ≤ *D* ≤ 16 and
1 ≤ *S* ≤ 16384, bounds the entry (`graph_line`); without a declaration 4096 bytes and depth 16 hold. `local.buf` areas come on top of a
declared bound, and with them no chain takes more than 16384 bytes; a single frame stays within 4096 (one guard page). The frames are
those of this compiler, not Stage 0's: a bound that was fitted to Stage 0's code to the byte can be too small here, which is error 8.
The bitmaps and the table of functions cover the first 512 KiB of code, and code that ends behind them is refused before it is read
(the code generator stops at 448 KiB, error 7; the certifier does not rely on that).

**Capabilities** (`cap.gate_verify`; `cert_gate`, `cert_call`). A unit without capabilities has no gate and no call of one. Otherwise the
24 bytes of `__jot_cap_gate`, its slot still 0, are the first span behind the runtime, where Suite 34 expects it, and not
the last one as in the code of Stage 0. A call of the gate follows `mov ecx, 1..54` with an operation whose capability
is granted (`CAP_NEED16`) directly, and no branch reaches the call; an operation 9–54 also has to be one the front end recorded in `EXTW`, so the
image has the extended dispatcher. The code puts `r12` into `rdx` in front of it, and the dispatcher refuses any other context. In an executable every direct call follows `mov r10, r12`, and a function that
calls (the gate or another function) writes `r12` only with its context register: `mov r12, r9` in the entry, `mov r12, r10` in an `@fn`.
A leaf may use `r12` for values. `cap.parallel_for` (Phase 4.4): every function in `kParallelTable` is a function of the unit,
and neither it nor anything it calls reaches the gate (`GAT`, merged along the calls in `cert_graph`), so a worker is pure in the
machine code too.

**Real time** (`rt_line`, `trip_*`, `cert_wcet`; docs/PHASE_4_1_SPEC.md §2). `req proof.zero_alloc()` refuses a unit that is granted anything but
`clock` and `watchdog` (Phase 4.4.5B: Stage 0's whitelist; before, `env`, `alloc`, `net`, `parallel` and `ffi` passed), in `rt_line` and again in
`tcb_certify`. With `req proof.wcet_cycles(N)` the certifier counts the cycles of the longest path through the machine code and refuses the unit if there are more than `N`,
and every call of the gate but `cap.clock_ns` (operation 5): the others may block (Stage 0's `wcet.blocking_cap`, `cert_call`).

* *Costs* (`cert_cost`) depend on the decoded instruction alone, by the model of Stage 0 (`WcetAnalyzer` in `src/jot_tcb.hpp`): 1 for a general instruction, 4 for `imul`, 26 for `div`,
  4 for VEX, 16 for a floating-point division or square root and for `sfence`, 20 for `vgatherdps`, 120 for a call of the gate, 2 and the callee for every other call, and 4 more for a memory
  operand. `nop`s count. The numbers of the two stages differ because their code does. This is a bound in the model: it contains no cache misses beyond L1, no page faults and no interrupts.
* *Paths* (`cert_way`): the maximum over forward branches. Functions come in the order of their depth, callees first. A loop is a backward jump and its target; its body counts
  as often as the loop table says, less the one time that the way through it counts already (`cert_loop`). A backward jump that is not in the table, one without a bound, and a jump into a loop from above or out
  of one backwards are unbounded, and all sums saturate at 2^42, so each of them is error 8.
* *Iterations* (`trip_value`, `trip_loop`) come from the code generator: an upper bound of every value of the final IR from constants, widths and the lines `req proof.size(P <= C)` and `(P < C)` with a decimal
  literal `C`; other forms of `proof.size` give no bound. 2^62 and more is the mark for a value without a bound: nothing is computed from it, only its width still counts, so
  `bit.shr(N, 62)` is at most 3 for every `N`. A `wave.for` runs at most ⌈(limit - start) / step⌉ times, a `wave.while` at most `max_steps` times, and the rest behind an unrolled loop less than `U` times.
  **So the cycles of a path are checked against the bytes, the number of rounds is not**: it is trusted like the rest of the code generator. Stage 0 derives its own from the machine code.
* A library does not check its arguments: the bound holds for calls that keep the `proof.size` lines.

**Certificate** (`report_cert`). `cert` is the SHA-256 of

```
"JOT-S1-CERT/1\n"  ir_root (32 bytes)  sha256_code (32 bytes)
le32: granted_caps  used_caps  max_depth  max_stack_bytes  inst_count  fn_count
le64: wcet_cycles  counted_cycles  zero_alloc        (only in a unit with one of the two lines)
```

`sha256_code` covers the certified bytes, from the gate, if there is one, to the end of the code. `used_caps` are those of the
operations the code calls the gate with. `inst_count` counts every decoded instruction, `nop`s included, and five for the gate;
`fn_count` counts the spans: the functions, the entry and the gate. The certificate does not depend on a format:
a unit without capabilities is certified as the code of its `dll`, every other unit as the code of its executables, which is the
same for both systems. `ir_root` is the one of Stage 0, for units with capabilities too.

## Errors

`ERROR <code>` on stdout, with the same exit code:

| Code | Meaning |
| :--- | :--- |
| 1 | Usage (prints the usage line), or an unknown format |
| 2 | A source file cannot be read or changes during the compilation, or an empty / overlong path |
| 3 | Import error: bad path, cycle, more than 32 levels or 256 files, a directive not allowed in an imported file |
| 4 | Lexical or syntax error, also in `proof.zero_alloc()`, `proof.wcet_cycles(N)`, `proof.stack_bound(B)` and `abi.call_graph(..)` |
| 5 | Semantic error: names, scopes, types, literal ranges, arity, region lengths, results, capabilities (any, in a library), more than twelve parameters, eight regions or eight scalars of an executable (Phase 4.5B: an entry of more than seven gets the extended runtime, whose `KernelCtxExt` holds arguments 7–11 at 320 + 8 (*k* − 7); every scalar of such an entry must be the capacity of an `arena.reserve_va` region) or twelve of a library or an `@fn`, an `f32` / `f64` result of an executable, a decimal literal that overflows or is rounded to 0, a `proof.wcet_cycles` outside of 1 to 10^12, a second `proof.wcet_cycles` or `proof.zero_alloc`, a `proof.stack_bound` above 16384, a `max_depth` outside of 1 to 16, a `max_stack_bytes` outside of 1 to 16384, a second one of any of them, a `proof.align` of something else than a region and a power of two, `align=32` or `store.vec_nt` without `proof.align` 32, a region whose extent is a product or a sum of names that are not `u64` parameters, a `csr_ptr` or `index` region that is written, not sealed, or whose domain is not there, a `gather` whose indices are no load from the sealed `index` region of its source, recursion or call depth over 16; `cap.parallel_for` with a worker that is not such an `@fn`, `In` / `Out` that are not two disjoint entry regions of the worker's element types and extents (reserved bytes for a symbolic one) on every way from the `@wave`, or without 6 arguments; an `@const` table where something is written; a vector or mask result, or one in an entry |
| 6 | Construct outside the Stage 1 subset |
| 7 | Capacity: about 3.7 MiB per source file (less the spellings of all symbols, which have at most 760 KiB), 960 KiB of code and tables, 1 MiB of image, 600 000 bytes of code as estimated before optimization and 320 more per function (192 before Phase 4.5B), 2,047 functions, about 8,000 calls, 7168 distinct symbols, 254 tokens per line, 256 KiB of tables, 64 `@type`s (structs and enums together) of 64 fields or rows; per function 480 slots, 2038 IR nodes, 1022 labels, four `local.buf` of 4064 bytes together, 64 `cap.parallel_for` workers (a `switch` case is one or two nodes and a label or two), 512 virtual registers, 62 nested blocks, 3840 bytes of spill slots, 4096 bytes of frame with the pushes; a loop of a `bounded_reassoc` unit whose sums have to be split and whose copies do not fit |
| 8 | The certifier refuses the code: a hazard, a frame, a branch or call, recursion, more calls in a row or more stack in the machine code than `abi.call_graph` or a `proof.stack_bound` allows (16 and 4096 bytes if there is none, `local.buf`s on top, never above 16384), code behind the first 512 KiB, the gate, a `vmovntps` without `sfence` in front of the epilogue, more cycles than `proof.wcet_cycles`, a loop without a bound there, a capability that `proof.zero_alloc` forbids, a gate call other than `cap.clock_ns` under `proof.wcet_cycles`, a `cap.parallel_for` worker that reaches the gate, `r12` clobbered in a function that calls; or the code generator contradicts itself about `r10` or `xmm5` |
| 9 | The output cannot be written, or it is one of the source files |

Narrower than Stage 0: decimal literals have at most 64 characters, and `inf` and `nan` are no literals (`bitcast.u32_f32` /
`bitcast.u64_f64` make them). Of Phase 4.3 (docs/PHASE_4_3_SPEC.md) Stage 1 has the operations, `@import "lib/..."`, `--diag`,
nested and array fields, `struct.load_elem` / `struct.store_elem`, `@type enum`, `local.buf`, `utf8(...)`, twelve parameters and
256 imported files; it differs in this: at most four `local.buf` per function, and the fields of an enum variant are scalars (Stage 0 accepts a nested `@type`
there but cannot load or store it either).
