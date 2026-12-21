# jot Phase 2.2 Specification — Structured Control Flow (`wave.if`, `wave.switch`, `wave.while`), Automatic `abi.spill_frame` Spilling, Guarded Integer Division, and Multi-Function `@module` + Verified `call.direct`

Phase 2.2 builds directly on Phase 2.1's complete type system (`src/jot_types.hpp`, `ffi_call_wave_generic`, `JOT-HYBRID/5`) to deliver general-purpose control flow, unbounded register pressure via verified stack spilling, `#DE`-free runtime integer division, and multi-function modular composition — while keeping 100% Ring-3 Minimal TCB verification, zero indirect branches, zero stack-overflow UB, and zero regressions across all 16 existing units and 221 review checks.

---

## 1. Structured Control Flow in `@wave` SSA (`src/jot_wave_compiler.hpp`)

All control flow in `@wave` is strictly structured SSA (zero raw `goto`, zero irreducible CFGs, zero indirect jump tables).

### 1.1 Conditional Branching (`wave.if` / `wave.else`)
Two canonical forms:
1. **Value-producing form** (mandatory `wave.else`, matching `wave.yield` arity and exact types in both branches):
```text
  wave.if (%cond) -> (%r0:T0, %r1:T1) {
    ...
    wave.yield(%t0, %t1)
  } wave.else {
    ...
    wave.yield(%e0, %e1)
  }
```
2. **Effectful form** (`wave.else` optional, no `-> (...)`, no `wave.yield`):
```text
  wave.if (%cond) {
    store.scalar<u64>(Out, %i, %v)
  }
```
Wait: canonical `.jots` line grammar (`src/jot_ir.hpp`) represents blocks as statements `HEAD { ... }` at consistent indentation, so `wave.else { ... }` is an immediately following sibling statement at the same indentation level:
```text
  wave.if (%cond) -> (%r0:T0) {
    ...
    wave.yield(%t0)
  }
  wave.else {
    ...
    wave.yield(%e0)
  }
```
This requires **zero changes** to the canonical `.jots` / `.jotb` bijection parser!
- `%cond` MUST have type `bool` (already canonical `0`/`1` in a GPR).
- Both branches may nest arbitrarily inside `wave.for`, `wave.while`, `wave.if`, `wave.switch`, or top level.
- Emitted x86-64: `test r_cond, r_cond; jz else_lbl; <then>; jmp join_lbl; else_lbl: <else>; join_lbl:`.

### 1.2 Multi-Way Dispatch (`wave.switch`)
```text
  wave.switch (%tag) -> (%out:i64) {
    wave.case 0 {
      ...
      wave.yield(%v0)
    }
    wave.case 1 {
      ...
      wave.yield(%v1)
    }
    wave.default {
      ...
      wave.yield(%vd)
    }
  }
```
- `%tag` MUST be an integer scalar (`u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`).
- All `wave.case <lit>` literals MUST be distinct and fit within `%tag`'s integer range.
- `wave.default` is **mandatory** for value-producing switches (`-> (...)`), guaranteeing exhaustiveness.
- Emitted x86-64: direct compare-and-branch chain / balanced decision tree (`cmp r, imm; je case_k`, ending in fallthrough/jmp to `default`) — **zero indirect jump tables**, preserving `no_indirect_branch` (Spectre v2 / CFI immunity).

### 1.3 Bounded General Loops (`wave.while`)
```text
  wave.while iter(%lo = %z, %hi = N, %found = %not_found) -> (%lo1, %hi1, %found1) {
    proof.terminates(max_steps = 64)
    %cont:bool = cmp.lt(%lo, %hi)
    wave.cond(%cont)
    ...
    wave.yield(%lo_next, %hi_next, %found_next)
  }
```
- **Mandatory `proof.terminates(max_steps = <expr>)`** as the first statement inside `wave.while`:
  - `<expr>` is a positive integer constant (`1..1099511627776`), a `u64` parameter name (e.g. `N`), or `param + const` / `param * const` (verified non-overflowing via `proof.size`).
  - Zero infinite-loop UB: the compiler allocates a dedicated **hardware step-budget counter** initialized to `max_steps` before loop entry. On each iteration, the loop exits immediately if `rem_steps == 0` OR `!%cont`, and decrements `rem_steps` on every backedge before parallel-copying `wave.yield(...)` into the `iter(...)` state variables!
  - `wave.cond(%b)` splits the loop header (condition evaluation using current `iter` values) from the loop body; if `%b` is `false`, control exits with the current `iter` values cleanly (zero-trip safe!).
  - Parallel copy at the latch handles simultaneous variable swaps (`wave.yield(%b, %a)`) without clobbering.

---

## 2. `#DE`-Free Checked Integer Division (`udiv.checked`, `urem.checked`, `sdiv.checked`, `srem.checked`)

Raw unguarded `div` / `idiv` remains **hard-rejected** by the Minimal TCB (`hazard.div_trap`) to preserve `#DE` trap immunity and all existing Phase 2.1 negative tests.

### 2.1 `@wave` SSA Ops
- `%q:u64 = udiv.checked(%a, %b, %fallback)` (also `u32`): returns `%a / %b` if `%b != 0`, else `%fallback`.
- `%r:u64 = urem.checked(%a, %b, %fallback)` (also `u32`): returns `%a % %b` if `%b != 0`, else `%fallback`.
- `%q:i64 = sdiv.checked(%a, %b, %fallback)` (also `i32`): returns `%a / %b` if `%b != 0 && !(%a == INT_MIN && %b == -1)`, else `%fallback`.
- `%r:i64 = srem.checked(%a, %b, %fallback)` (also `i32`): returns `%a % %b` if `%b != 0 && !(%a == INT_MIN && %b == -1)`, else `%fallback` (or `0` when specified).

### 2.2 Minimal TCB Guarded-Division Idiom (`src/jot_tcb.hpp`)
`verify_x64()` accepts a `div r_div` (`F7 /6`, 32-bit or 64-bit, reg-only, `r_div != rax && r_div != rdx`) ONLY when the immediately preceding straight-line instructions (with no incoming branch targets inside the idiom!) match the canonical guard:
- **Unsigned `div r_div`**:
  1. `test r_div, r_div` (same width 32/64 as `div`)
  2. `jz <skip_target>` (skips past `div`)
  3. `xor edx, edx` (zeroes `rdx`, making `#DE` quotient overflow mathematically impossible!)
  4. `div r_div`
- **Signed `idiv r_div`** (`F7 /7`, 32-bit or 64-bit, reg-only, `r_div != rax && r_div != rdx`, with `r_tmp` scratch distinct from `rax, rdx, r_div`):
  1. `test r_div, r_div` ; `jz <skip_target>` (blocks divide-by-zero)
  2. `cmp r_div, -1` ; `jne <do_div>` ; `mov r_tmp, INT_MIN` (`0x80000000` / `0x8000000000000000`) ; `cmp rax/eax, r_tmp` ; `je <skip_target>` (blocks `INT_MIN / -1` overflow)
  3. `<do_div>:` `cqo` (64-bit) or `cdq` (32-bit)
  4. `idiv r_div`
- Any `div`/`idiv` that deviates from these exact guard sequences — or has a branch jumping into the interior of the guard — is rejected with **`hazard.div_trap`**!

---

## 3. Automatic `abi.spill_frame` & Scratch Spilling in Generic `@wave` Compiler

### 3.1 IR Declaration (`src/jot_tcb.hpp`)
Two canonical `@silicon` forms (existing explicit form stays 100% untouched):
1. **Explicit**: `abi.spill_frame(save_gpr=[rbx, rsi, ...], save_xmm=[xmm6..xmm15], scratch=N)` (Phase 1.2)
2. **Compiler-synthesized**: `abi.spill_frame(auto, max_scratch=K)` (Phase 2.2, `0 <= K <= 4096`, `K % 8 == 0`)
   - `verify_ir()` sets `contract.has_spill_frame = true`, `contract.spill_auto = true`, `contract.spill_max_scratch = K`.
   - `verify_x64()` still runs the **full `verify_spill_frame()`** checks:
     - Canonical ascending Win64 callee-saved GPR pushes (`rbx, rbp, rsi, rdi, r12..r15`).
     - `sub rsp, F` with `(8 + 8*P + F) % 16 == 0` and `F <= 4096`.
     - Canonical ascending `vmovaps [rsp + 16*t], xmmK` (`xmm6..xmm15`).
     - Actual scratch bytes `F - 16*X - pad <= K`.
     - Every body `[rsp + disp]` strictly within `[16*X, F)`, zero `lea [rsp+...]`, zero indexed `[rsp+idx]`, zero unsaved non-volatile register writes.
     - Canonical reverse epilogue before **every** `ret` (and `vzeroupper` before `vmovaps` restore when YMMs are used).
     - Actual `(saved_gprs, saved_xmms, frame_bytes)` are recorded in `VerificationCertificate` and bound into `cert_digest`.

### 3.2 Spill-Capable Register Allocator (`src/jot_wave_compiler.hpp`)
- Units **without** `abi.spill_frame`: stay in volatile-only leaf mode (7 GPRs + 6 YMMs, 0 stack ops, byte-identical on all 16 existing units!).
- Units **with** `abi.spill_frame`:
  - Expand register pools with Win64 callee-saved GPRs (`rbx, rbp, rsi, rdi, r12..r15` — up to 15 allocatable GPRs total, keeping `rsp` reserved) and callee-saved XMM/YMMs (`xmm6..xmm15` — up to 16 FP/SIMD registers; note when using 256-bit YMM on `ymm6..15`, upper 128 bits are volatile per Win64 ABI and cleared by `vzeroupper` before `ret` while low 128 bits are saved/restored by `vmovaps [rsp+16t], xmmK`!).
  - When live values exceed physical registers (or must survive across `call.direct`), the allocator assigns typed scratch slots inside `[16*X, F)`:
    - 8-byte slots for GPRs (`mov [rsp+off], r64` / `mov r64, [rsp+off]`) and scalar `f32`/`f64` (`vmovss`/`vmovsd`).
    - 32-byte slots for `v<8,f32>`/`v<4,f64>`/`v<8,i32>`/`mask<*>` using unaligned `vmovups`/`vmovupd`/`vmovdqu` (safe on 16-byte aligned `rsp`!).
  - Automatically emits the minimal prologue/epilogue for only the callee-saved registers actually used + exact needed scratch bytes!

---

## 4. Multi-Function Modules (`@module`, `@fn`) & Verified Direct Calls (`call.direct`)

### 4.1 Canonical `.jots` Module Syntax (Zero `.jotb` Format Break!)
A multi-function module uses flat top-level directives already parsed natively by `src/jot_ir.hpp`:
```text
@module <ModuleName>
@cap.grant(none)
@type struct ... { ... }
@fn <helper_name>(p0:T0, p1:T1, ...) -> RetType {
  proof.stack_bound(<B>)
  ... (@wave SSA statements, including wave.if / wave.switch / wave.while / call.direct) ...
  wave.return(%res)
}
@unit <entry_name>
@axiom spec(...) -> RetType { ... }
@topology topo(...) { ... }
@wave pipe<W=1>(...) verifies_algebraic(spec) {
  ...
  %r:RetType = call.direct(<helper_name>, %a0, %a1, ...)
  ...
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph ...
  abi.spill_frame(auto, max_scratch=256)
  abi.call_graph(max_depth=2, max_stack_bytes=512, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
```
- Single-`@unit` files remain 100% valid and unchanged.
- In a `@module`, all `@fn` definitions appear before `@unit` (or anywhere at top level); every `@fn` name is unique and matches `[a-z][a-z0-9_]*`.
- `@fn` parameters may be scalars (`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`) or typed regions (`region<T,N>` / `region_mut<T,N>` passed as pointer GPR); max 4 GPR args (`rcx, rdx, r8, r9`) + max 4 FP args (`xmm0..xmm3`), return in `rax` (int/bool) or `xmm0` (`f32`/`f64`) or `void`.
- Entry `@unit` is emitted at offset **`0x0000`** of the single contiguous W^X RX code buffer; each `@fn` is emitted 64-byte aligned right after it inside the same buffer. Thus `ffi_call_wave_generic` enters at `code + 0` with zero runtime ABI change!

### 4.2 Minimal TCB Multi-Function & Call-Graph Verification (`src/jot_tcb.hpp`, `JOT-CERT/5`)
```cpp
struct FunctionSpan {
    std::string name;       // entry unit name or @fn name
    uint32_t offset = 0;    // byte offset in code buffer (entry == 0)
    uint32_t size = 0;      // byte length
    bool has_spill_frame = false;
    bool spill_auto = false;
    uint32_t max_scratch = 0;
};
```
When `abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true)` is declared (`D >= 1`, `S <= 4096`):
1. `spans` must partition `[0, code.size())` cleanly (allowing `0x90`/`0xCC`? NO — only canonical multi-byte `nop` padding between 64B-aligned functions, zero unverified gap bytes!) with `spans[0].offset == 0`.
2. Each function span `[offset, offset+size)` is decoded and verified independently:
   - Every intra-function `jmp`/`jcc` target MUST lie inside `[offset, offset+size)` and on an instruction boundary (no cross-function jumps!).
   - Every non-leaf function (any function containing `call rel32`, or using callee-saved registers/scratch) MUST have a verified canonical `abi.spill_frame` so `rsp` is guaranteed 16-byte aligned at every `call rel32` site! (If a caller has `frame_bytes == 0` and even `P`, `rsp` would be misaligned at `call` — TCB requires `(8 + 8*P + frame_bytes) % 16 == 0` at every `call` site!).
3. **`E8 rel32` (`call`) Verification**:
   - Without `abi.call_graph`: `E8` remains **hard-rejected (`abi.call`)**.
   - With `abi.call_graph`: `E8` is allowed ONLY if `target = pc + 5 + rel32` equals `spans[j].offset` for some helper `j >= 1` (`j != 0`, never mid-function, never outside buffer!).
   - Calling a function from a `vzeroupper`-dirty YMM state is allowed when both caller and callee use VEX-only instructions (already enforced globally by TCB: zero legacy SSE instructions exist in the subset!).
4. **Static Call-Graph Acyclicity & Stack Bound Proof**:
   - TCB constructs directed edges `i -> j` from all decoded `E8` targets.
   - Runs 3-color DFS from `0`: any cycle is rejected with **`cfi.call_cycle`**.
   - Computes exact worst-case call depth `depth[0]` and worst-case stack frame bytes:
     $$\text{stack}[i] = \text{frame\_bytes}[i] + 8 \cdot P_i + \max_{i \to j} (8 + \text{stack}[j])$$
     (plus `8` for the initial entry return address when checking total page budget, or `stack[0] <= max_stack_bytes <= 4096`).
   - Rejects with **`abi.call_depth_exceeded`** if `depth[0] > D`, or **`abi.stack_bound_exceeded`** if `stack[0] > S` or `stack[0] > 4096` (strictly within 1 Windows guard page — stack overflow is statically impossible!).
5. **Certificate & Cache (`JOT-CERT/5`, `JOT-CACHE/5`)**:
   - `VerificationCertificate` records `fn_count`, `call_graph_depth`, `call_graph_max_stack`, and `fn_spans`, all hashed into `cert_digest` under schema `"JOT-CERT/5"`.

---

## 5. Showcase Phase 2.2 Units (All Template-Free `@wave` SSA)

1. **`examples/binary_search_u64.jots`**: Sorted `region<u64, N>` binary search using `wave.while` (`proof.terminates(max_steps = 64)`) + `wave.if`/`wave.else`. Returns matching index or `u64_max`.
2. **`examples/eval_bytecode_switch.jots`**: `@type struct ByteOp` state-machine evaluator using `wave.for` + `wave.switch` (`case 0..3`, `default`) including `#DE`-free `sdiv.checked` / `srem.checked` (zero jump tables!).
3. **`examples/multi_acc_spill_f64.jots`**: High-register-pressure 10-accumulator / multi-coefficient `f64` kernel exercising **automatic `abi.spill_frame(auto, max_scratch=256)`** (callee-saved GPRs + `xmm6..xmm15` + verified `[rsp+off]` stack scratch spilling).
4. **`examples/modular_hash_pipeline.jots`**: Multi-function **`@module`** with 2 helper `@fn`s (`mix_u64`, `score_packet`) called via **`call.direct`** over `@type struct Packet` with `abi.call_graph(max_depth=2, max_stack_bytes=512, acyclic=true)`.

---

## 6. Hybrid Verifier (`JOT-HYBRID/6`), Projector & Benchmarks

- **Tier 1 / Tier 2 / Tier 3 (`src/jot_hybrid_verify.hpp`)**:
  - Upgrades schema to **`JOT-HYBRID/6`** (updating `src/jot_cache.hpp` to `JOT-CACHE/5`).
  - Verifies control-flow reconvergence, `wave.while` hardware step-budget ranking (`max_steps`), `#DE`-free division guard UNSAT proof in Tier 2 SAT/AIG, spill-slot non-interference with saved XMMs, and `@module` call-graph acyclicity + callee verification.
- **Human-View Projector (`src/jot_projector.hpp`)**:
  - Projects `wave.if`/`wave.else`, `wave.switch`/`case`/`default`, `wave.while` (annotated with `max_steps`), `abi.spill_frame` report, and `@module` helper functions + call-graph stack bound table into clean C++23 audit code.
- **CLI & Bench (`src/jot_main.cpp`)**:
  - `jot verify` & `jot view` handle both `@unit` and `@module` files seamlessly.
  - `jot bench` / `jot bench --json` adds `"phase2_2"` benchmarking all 4 new units vs MSVC `/O2 /arch:AVX2` and verifying all **20/20 x86-64 units**!
