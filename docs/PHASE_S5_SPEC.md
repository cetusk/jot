# jot Phase S5 Specification — Self-Hosted Minimal TCB Certifier (`JOT-S1-CERT/1`) & Optimizing Codegen Foundation Polish

Phase S5 strengthens the core self-hosted foundation of `stage1/jotc.jots` along the two pillars that make `jot` unique:
1. **Slice S5A — Self-Hosted Minimal TCB Certifier (`JOT-S1-CERT/1` + `jotc <file.jots> --verify`)**: brings `jot`'s signature independent machine-code certifier directly into the 100% pure-`.jots` compiler, so `jotc` certifies every executable, every shared library, AND **itself** (`jotc2 stage1/jotc.jots --verify`) with zero C++ involvement!
2. **Slice S5B — Targeted Codegen Polish (from Colab Xeon S4B profiling)**: eliminates the three concrete performance gaps measured against Clang 18 / GCC 13 / Rust 1.75 on Google Colab Xeon (`vec_push_filter_u64` branchless conditional append, `axpy_f32` 4× pointer-cursor vector unrolling, and `hashmap_u64` / `str_utf8_search` inner-loop strength reduction, LICM, and hot-path branch layout).

---

## 1. Slice S5A: Self-Hosted Minimal TCB Certifier (`JOT-S1-CERT/1`)

### 1.1 Independent Machine-Code Certification (`emit_exe.jots` / `stage1/`)
Upgrade `stage1`'s post-emission safety pass from a decode-only whitelist into a full **Independent Minimal TCB Certifier** that inspects the raw emitted machine-code bytes of every function span WITHOUT trusting the code generator:

1. **Instruction Decode & Hazard Filter (`hazard.filter`)**:
   - Decodes every byte of every function span into instruction boundaries; rejects any malformed/truncated encoding or unwhitelisted opcode.
   - Permanently rejects `syscall`, `sysenter`, `int`, `in`/`out`, `rdtsc`/`rdtscp`, `vzeroall`, EVEX (`0x62`), XOP (`0x8F`), and arbitrary indirect `jmp`/`call` (the ONLY allowed indirect call is `call qword ptr [rip + 6]` inside the canonical 24-byte `__jot_cap_gate`).
   - **Guarded Division Proof**: every `div`/`idiv` instruction must be immediately preceded by the canonical zero-divisor (and `INT_MIN / -1` for `idiv`) guard idiom.
2. **Canonical Frame, Alignment & ABI Preservation Proof (`abi.frame_check`)**:
   - Verifies balanced callee-saved `push`/`pop` prologue & epilogue on every path to `ret`, 16-byte stack alignment at every `call` site, and per-function stack frame `<= 4096 B` (one 4 KiB guard page — `__chkstk` never needed).
   - Verifies directly from decoded machine code that no function clobbers any unsaved non-volatile register (`rbx, rbp, r12..r15`, plus `rsi, rdi, xmm6..xmm15` for Win64/PE ABI).
   - **AVX-SSE Transition Safety**: if a function contains ANY 256-bit VEX (`L=1`) instruction touching `ymm0..ymm15`, every `ret` path MUST be immediately preceded by `vzeroupper` (`C5 F8 77`).
3. **Control-Flow Integrity & Acyclic Call-Graph Proof (`cfi.call_graph`)**:
   - Every intra-function branch (`jcc`/`jmp`) lands strictly on a decoded instruction boundary within the same function span.
   - Every `call rel32` lands strictly on a 64-byte-aligned registered `@fn` entry offset OR the canonical `__jot_cap_gate` span.
   - Runs an independent 3-color DFS over the **decoded machine-code call graph** proving acyclicity, worst-case call depth `<= 16`, and worst-case cumulative stack usage `<= 4096 B` (including the 48 B frame cost of calling `__jot_cap_gate` when present).
4. **Capability Gate Isolation Proof (`cap.gate_verify`)**:
   - Pure units (`@cap.grant(none)`): zero `__jot_cap_gate` span and zero capability calls.
   - Capability units (`(granted_caps & kIoCapsMask) != 0`): the dedicated runtime-prefix `__jot_cap_gate` span (aligned directly after `_start` + `__jot_cap_dispatch`, preserving Stage 1 S3 layout compatibility) MUST be the exact canonical 24B `__jot_cap_gate` stub (16B `kCapGateStub` + 8 zero bytes pre-seal); every `call __jot_cap_gate` MUST be immediately preceded by `mov ecx, <op_id>` (`B9 imm32`) with `op_id in [1..8]` and `(required_cap_bit(op_id) & granted_caps) != 0`, and NO branch may target `call __jot_cap_gate` directly bypassing `mov ecx, <op_id>`.
5. **Cryptographic Certificate Digest (`JOT-S1-CERT/1`) & Existing Provenance Compatibility**:
   - Computes deterministic `cert_digest` via `stage1/sha256.jots`:
     ```
     cert_digest = SHA-256(
       "JOT-S1-CERT/1\n" || ir_root (32B) || sha256_code (32B) ||
       le32(granted_caps) || le32(used_caps) ||
       le32(max_depth) || le32(max_stack_bytes) ||
       le32(inst_count) || le32(fn_count)
     )
     ```
   - Preserves the exact `.jotcert` / `.note.jot.cert` `JOT-AOT/1` record format (`producer=jotc-stage1/1` for executables, `producer=jotc-stage1/2` and `jot_<unit>_cert_digest = sha256(record)` for libraries) pinned by Suites 34 & 35 — now gated unconditionally by the full Minimal TCB Certifier (`core_check=pass` is emitted ONLY after every TCB check passes; any failure aborts with `ERROR 8` and writes nothing!).
   - Exposes the full `JOT-S1-CERT/1` certificate metrics and `cert=<64-hex>` digest via `jotc <input.jots> --verify`!

### 1.2 Standalone Verification CLI Mode (`jotc <input.jots> --verify`)
- Accepts 2 arguments where `argv[1]` is literally `"--verify"` (preserving existing usage text and all S3/S4 CLI tests!).
- Runs full import resolution, parsing, code generation, and the independent Minimal TCB Certifier (`JOT-S1-CERT/1`) without writing any output file.
- On pass: prints
  ```
  VERIFIED <unit> (<inst_count> insts, <fn_count> fns, depth <D>, stack <S> B) cert=<64-hex> ir_root=<64-hex>
  ```
  to stdout and exits `0`.
- On failure: prints `ERROR <code>` (`8` for TCB failure, `2..7` for I/O/parse/semantic/capacity errors) and exits with `<code>`.
- **Self-Certification Gate**: `jotc2 stage1/jotc.jots --verify` MUST exit `0` and print `VERIFIED jotc ...` on BOTH Windows and Linux, and produce identical `cert` and `ir_root` digests across both OSes!
- All 13 benchmark/stdlib units AND all 4 CLI examples MUST pass `jotc2 <unit.jots> --verify`!

---

## 2. Slice S5B: Targeted Codegen Polish in `stage1/`

Targeted optimizations driven directly by our Phase S4B Colab Xeon measurements against Clang 18 / GCC 13 / Rust 1.75:

1. **Branchless Conditional Store-Append (`vec_push_filter_u64`)**:
   - Inside a loop, when a `wave.if (%cond) { store.scalar(Out, %len, %val); %len1 = iadd(%len, 1); wave.yield(%len1) } wave.else { wave.yield(%len) }` sits inside a capacity guard proving `%len < Cap` (or when `Out` has guaranteed writable capacity at `%len` before the store!), lower the inner predicate to a **branchless store + `cmovcc` index increment** (`mov [Out + len*8], val; lea tmp, [len+1]; cmp ...; cmovcc len, tmp`)!
   - **Strict Memory Safety**: NEVER write to `Out[Cap]` when `%len >= Cap` (canary / guard-page safe even when `Cap == 0` or buffer is completely full!).
   - Target: eliminate 50% random branch misprediction on `vec_push_filter_u64` (closing the 15.3 µs → ~3 µs gap vs Clang 18!).
2. **`axpy_f32` 4× Vector Unrolling & Pointer Cursors**:
   - Ensure `wave.for ... step 8 unroll(4)` on vector `load.vec<8>` + `ffma` + `store.vec<8>` loops emits 4× unrolled pointer-cursor loads/FMAs/stores (`[rX + 0/32/64/96]`, `[rY + 0/32/64/96]`, `add ptr, 128; dec cnt; jnz`) with zero redundant index multiplication.
   - Target: close the 1.35 µs → ~1.15 µs gap on `axpy_f32` vs Clang 18 / Rust 1.75.
3. **Inner-Loop Strength Reduction & Hot-Path Layout (`hashmap_u64`, `str_utf8_search`)**:
   - Replace `imul idx, 24` (and other small non-power-of-two struct strides like 12, 24, 48) in `struct.load_field` / `struct.store_field` with **`lea r, [idx + idx*2]; shl r, 3`** (2 cycles, zero multiplier contention!).
   - Hoist loop-invariant large integer constants (`mix_key` multipliers `g, m1, m2`, `Cap - 1` mask) and region base pointers across nested loops (`wave.for` + inner `wave.while`).
   - Tighten inner-loop branch polarity and copy coalescing so hot fall-through paths avoid unnecessary unconditional jumps (`hashmap_u64` probe loop and `str_utf8_search` multi-byte UTF-8 decoder).

---

## 3. Quality, Fixed-Point & Compatibility Gates

1. **Zero Regressions**:
   - `tests/jot_adversarial_tests.cpp`, `src/`, `examples/`, `stdlib/` remain untouched during implementation (Astra adds Suite 36 + `review_phase_s5` independently!).
   - All existing **35/35 suites** and **635/635 review checks** PASS on BOTH Windows MSVC (`/W4 /WX`, 0 warnings) and Linux GCC 13 (`-Wall -Wextra -Werror`, 0 warnings).
   - `jot verify --no-cache stage1/jotc.jots` → **`VERIFIED`** (`JOT-CERT/6` + `JOT-HYBRID/8`), staying strictly within `kMaxFunctionSpans = 512`, `max_depth <= 16`, `max_stack_bytes <= 4096`.
2. **Self-Hosting Fixed Point & Self-Certification**:
   - `scripts/bootstrap_stage1.ps1` & `scripts/bootstrap_stage1.sh` pass with **`SHA-256(jotc2) == SHA-256(jotc3)`**, cross-OS byte equality for executables + all 26 libraries, AND **`jotc2 stage1/jotc.jots --verify`** passing with identical `cert` & `ir_root` on both OSes!
3. **Output Correctness & Speed**:
   - All 13 `.dll` + `.so` units match Stage 0 bit-for-bit (including `vec_push_filter_u64` full-buffer / zero-capacity canary tests!) and demonstrate clear measured speedups on `vec_push_filter_u64`, `axpy_f32`, `hashmap_u64`, and `str_utf8_search` (mixed UTF-8).
