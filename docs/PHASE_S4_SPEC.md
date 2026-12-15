# jot Phase S4 Specification — Optimizing Self-Hosted `jotc` (Register Allocator, AVX2 SIMD, `.dll`/`.so` Emission) & True Self-Hosted Multi-Compiler Benchmark

Phase S4 upgrades the pure-`.jots` self-hosted compiler (`stage1/jotc.jots`) from a slot-based scalar executable compiler into an **optimizing native x86-64 + AVX2 compiler capable of emitting standalone shared libraries (`--format dll` / `--format elf-so`) in addition to standalone executables (`pe-exe` / `elf-exe`)**, while preserving bit-exact 3-stage self-hosting fixed-point convergence (`SHA-256(jotc2) == SHA-256(jotc3)`) on both Windows and Linux.

Once Phase S4A passes independent cross-provider QA (Suite 35 + `review_phase_s4`), Phase S4B runs the **true zero-C++ self-hosted benchmark showdown** on Google Colab Xeon: **`jotc2` (100% pure `.jots` compiler) vs `GCC 13 (-O3 -march=native)` vs `Clang (-O3 -march=native)` vs `Rustc (-C opt-level=3 -C target-cpu=native)`**.

---

## 1. Slice S4A-1: Optimizing Scalar Backend & Shared Library Emission (`dll` / `elf-so`)

### 1.1 CLI & Output Formats
```
jotc <input.jots> <output> [pe-exe|elf-exe|dll|elf-so]
```
- Default format heuristic when 3rd argument is omitted:
  - Ends with `.exe` (ASCII case-insensitive) → `pe-exe`
  - Ends with `.dll` (ASCII case-insensitive) → `dll`
  - Ends with `.so` (ASCII case-insensitive) → `elf-so`
  - Otherwise → `elf-exe`
- **Library emission (`dll` & `elf-so`)**:
  - Accepts **pure units (`@cap.grant(none)`) only** (capability units rejected with error `5`, matching Stage 0 `aot.requires_pure_unit`).
  - Accepts read-only `region<T, N>`, mutable `region_mut<T, N>`, and arbitrary scalar parameters (up to `kKernelCtxMaxArgs = 7`).
  - Exports `jot_<unit>` (Win64 C ABI on `dll`, plain **System V AMD64 C ABI** on `elf-so` with zero `ms_abi` required!), `jot_<unit>_cert_digest`, and `jot_<unit>_ir_root`, plus `.jotcert` / `.note.jot.cert` provenance (`producer=jotc-stage1/2`).
  - Directly loadable via `LoadLibraryW` + `GetProcAddress` on Windows and `dlopen` + `dlsym` on Linux with **zero external linker, zero CRT/libc, zero `jot` runtime**.
  - Zero timestamps, deterministic byte-for-byte output on both Windows and Linux.

### 1.2 Scalar Optimizing Codegen in `stage1/`
Upgrade `stage1/codegen_x64.jots` so `jotc2` generates tight, register-resident x86-64 machine code competitive with GCC/Clang `-O3`:
1. **Register Allocation**:
   - Assign hot SSA values, `@axiom` / `@fn` parameters, loop induction variables, loop bounds, and `wave.for` / `wave.while` `iter(...)` loop-carried values to hardware GPRs (`rbx, rsi, rdi, r14, r15` callee-saved + `rax, rcx, rdx, r8, r9, r10, r11` volatile), spilling to `[rbp - ...]` / `[rsp + ...]` ONLY when live registers exceed capacity.
   - Leaf pure functions that do not need callee-saved registers or stack slots emit **zero-frame prologues/epilogues** (`ret` directly, zero `push`/`pop`/`sub rsp`).
2. **SIB Indexed Addressing & Loop-Invariant Hoisting (LICM)**:
   - Keep region base pointers and loop-invariant scalar parameters in registers across loops (zero `[KernelCtx + ...]` reloads inside hot loops).
   - Emit native SIB loads/stores (`[base + idx*scale]`) instead of separate shift + add + load sequences.
3. **Compare-Branch Fusion (`cmp + jcc` / `test + jz`)**:
   - Fuse `cmp.eq/ne/lt/le/gt/ge` directly into conditional branches of `wave.if` and `wave.cond` (avoiding `setcc; movzx; test; jz`).
4. **Branchless If-Conversion (`cmovcc`)**:
   - Convert pure scalar loop-inner `wave.if`/`wave.else` blocks (such as `binary_search_u64`'s `lo`/`hi` update) into branchless `cmp + cmovcc`, eliminating random branch mispredictions.
5. **Scalar Loop Unrolling & Peepholes**:
   - Honor `unroll(U)` on `wave.for` (e.g. `unroll(4)` in `fnv1a_hash_u8`), emit `xor r32, r32` for zero, `lea` for `iadd/isub` with immediate, and eliminate redundant moves/normalizations.

### 1.3 Slice S4A-1 Target Units (Compiled by `jotc2` & Live-Executed via `LoadLibraryW` / `dlopen`)
1. `examples/binary_search_u64.jots`
2. `examples/fnv1a_hash_u8.jots`
3. `stdlib/vec_push_filter_u64.jots`
4. `stdlib/ringbuf_u64.jots`
5. `stdlib/hashmap_u64.jots`
6. `stdlib/sort_radix_u64.jots`
7. `stdlib/sort_shell_u64.jots`
Plus all 4 standalone CLI executables (`cli_hello_jot`, `cli_file_hash`, `cli_copy_upper`, `cli_multi_greet`) AND the 3-stage self-hosting fixed point (`SHA-256(jotc2) == SHA-256(jotc3)` on both `pe-exe` and `elf-exe`, cross-OS identical!).

---

## 2. Slice S4A-2: FP32/FP64, AVX2 SIMD & 32B Byte-SIMD in `stage1/`

Extend `stage1/` with floating-point and AVX2 SIMD lowering (emitting clean `vzeroupper` before `ret` and preserving Win64 `xmm6..xmm15` when used):
1. **Types**: `f32`, `f64`, `v<8,f32>`, `v<4,f64>`, `mask<8>`, `mask<4>`.
2. **Scalar FP**: `const.f32`, `const.f64`, `fadd`, `fsub`, `fmul`, `fdiv`, `fsqrt`, `fmin`, `fmax`, `ffma`, `fabs`, `fneg`, `cmp.*` (ordered `vucomiss`/`vucomisd`), `select.scalar`, `bitcast.*`, `cast.*`, `load.scalar<f32|f64>`, `store.scalar`.
3. **AVX2 Vector Lowering**:
   - `splat<8,f32>`, `splat<4,f64>`, `iota<8>()`, `iota<4>()` (from `.rodata` `JotRodata`), `idx.align_down`, `idx.rem`, `mask.lt_u32`, `mask.lt_u64`.
   - `load.vec<8>`, `load.vec<4>`, `store.vec<8>`, `store.vec<4>`, `load.masked<8>`, `load.masked<4>`, `store.masked<8>`, `store.masked<4>`.
   - Vector `fadd`, `fsub`, `fmul`, `ffma` (`vfmadd231ps` / `vfmadd231pd`), `fmin`, `fmax`, `reduce.add`.
   - **`fp.mode(bounded_reassoc)` + `unroll(4)` 4-accumulator tree-splitting**: splits loop-carried `ffma`/`fadd` vector accumulators across 4 independent `ymm` registers (`ymm0..ymm3`) and tree-reduces on loop exit to saturate CPU FMA throughput!
4. **32B Byte-SIMD**:
   - `byte.ascii_mask32` (`vmovdqu` + `vpmovmskb`) and `byte.eq_mask32` (`vpbroadcastb` + `vpcmpeqb` + `vpmovmskb`) for full AVX2 `stdlib/str_utf8_search.jots`.
5. **Slice S4A-2 Target Units (Compiled by `jotc2` & Live-Executed)**:
   - `examples/dot_f64.jots`
   - `examples/norm_l2_f64.jots`
   - `examples/axpy_f32.jots`
   - `examples/dot_f32.jots`
   - `examples/clamp_sum_f32.jots`
   - `stdlib/str_utf8_search.jots`
   - Plus all 7 Slice S4A-1 units (13/13 benchmark/stdlib units total!), all 4 CLI executables, AND bit-exact fixed point `SHA-256(jotc2) == SHA-256(jotc3)` on both Windows & Linux!

---

## 3. Quality, Safety & Performance Gates

1. **Stage 0 Verification of `stage1/jotc.jots`**:
   - `jot verify --no-cache stage1/jotc.jots` → **`VERIFIED`** (`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`) on both Windows & Linux!
2. **Self-Hosting Fixed Point**:
   - `scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh` pass with **`SHA-256(jotc2) == SHA-256(jotc3)`** and cross-OS byte equality for `pe-exe` and `elf-exe`.
3. **Output Code Safety & Parity**:
   - Every `jotc2`-emitted `.dll` / `.so` loads cleanly via `LoadLibraryW` / `dlopen`, passes bit-exact (or IEEE `bounded_reassoc` bound) parity against Stage 0 across edge cases, preserves Win64 / SysV non-volatile registers & MXCSR, and has zero `syscall`/`int`/indirect branches in user code.
4. **Performance Gate**:
   - `jotc2`-compiled kernels achieve performance comparable to Stage 0 `jot` (within ~5–15% on scalar loops and matching FMA peak on AVX2 `dot_f64` / `norm_l2_f64` / `axpy_f32` / `str_utf8_search`!), and `jotc2` self-compilation speed measurably improves over Phase S3!
5. **Independent Cross-Review**:
   - GPT-6.3 Astra reviews the complete Phase S4A implementation (Suite 35 + `review_phase_s4`), all findings resolved cleanly before Phase S4B Colab benchmark!
