# jot Phase 2.1 Specification — Complete Scalar & Composite Type System (`@type struct` / `enum`), Full Arithmetic/Bitwise/`f64`/`sqrt`/`fdiv` Ops, and Generic Verified FFI Gate

Phase 2.1 is the first of five foundation milestones (Phase 2.1 → 2.5) elevating `jot` from a numerical kernel engine into a general-purpose systems programming language while preserving zero-ambiguity AI-native syntax, zero external dependencies, zero UB, and 100% Minimal TCB verification.

---

## 1. Shared Type System & Layout Verifier (`src/jot_types.hpp`)

### 1.1 Built-In Scalar & Vector Types
| Class | Types | Memory Size (B) | Align (B) | Machine Register Class |
| :--- | :--- | ---: | ---: | :--- |
| Boolean | `bool` | 1 (`0` or `1`) | 1 | 64-bit GPR (zero-extended) |
| Signed Int | `i8`, `i16`, `i32`, `i64` | 1, 2, 4, 8 | 1, 2, 4, 8 | 64-bit GPR (sign/width tracked) |
| Unsigned Int | `u8`, `u16`, `u32`, `u64` | 1, 2, 4, 8 | 1, 2, 4, 8 | 64-bit GPR (zero-extended) |
| Floating-Point | `f32`, `f64` | 4, 8 | 4, 8 | XMM (`xmm0..5`) |
| SIMD Float | `v<8,f32>`, `v<4,f64>` | 32, 32 | 32, 32 | YMM (`ymm0..5`) |
| SIMD Int | `v<8,i32>`, `v<8,u32>`, `v<4,i64>`, `v<4,u64>` | 32 | 32 | YMM (`ymm0..5`) |
| SIMD Mask | `mask<8>`, `mask<4>` | 32 | 32 | YMM (`ymm0..5`, MSB per lane) |

### 1.2 Composite Value Types (`@type` Directive in Canonical `.jots`)
Zero hidden padding ambiguity: every layout is explicit and verified by `parse_and_verify_types(const UnitIR&)`.

**Struct (`@type struct <Name>`)**:
```text
@type struct Vec3 {
  field x:f32 @offset(0)
  field y:f32 @offset(4)
  field z:f32 @offset(8)
  layout size=12 align=4
}
```
TCB verification rules:
- Name matches `[A-Z][A-Za-z0-9_]*`, unique within the unit (and not colliding with built-in type names).
- Non-empty list of unique `field <name>:<type> @offset(<off>)` statements, followed by `layout size=<S> align=<A>`.
- `align` is a power of two in `[1, 64]`, `align >= max(alignof(field_i))`, `size > 0`, `size % align == 0`.
- Every field offset satisfies `off % alignof(field_i) == 0`, `off + sizeof(field_i) <= size`, and fields are strictly non-overlapping.
- Nested `@type` structs/enums are allowed; cyclic type definitions are rejected (`ir.type_cycle`).

**Tagged Sum Type (`@type enum <Name>`)**:
```text
@type enum EvalItem {
  tag_type u8
  variant Ok(val:f64) @tag(0)
  variant Skip @tag(1)
  layout tag_offset=0 payload_offset=8 size=16 align=8
}
```
TCB verification rules:
- `tag_type` in `{u8, u16, u32}`.
- One or more `variant <VName>` (unit) or `variant <VName>(f0:T0, ...)` (payload, fields laid out sequentially starting at `payload_offset` with natural alignment inside the variant) with unique `@tag(<k>)` fitting in `tag_type`.
- `layout tag_offset=<to> payload_offset=<po> size=<S> align=<A>`:
  - `to % alignof(tag_type) == 0`, `to + sizeof(tag_type) <= po` (tag never overlaps payload!).
  - `align` is a power of two in `[1, 64]`, `align >= max(alignof(tag_type), max_variant_align)`, `po % max_variant_align == 0`, `size % align == 0`, and every variant's payload fits inside `[po, size)`.

### 1.3 Arbitrary Typed Regions & Generalized Alignment Contract
- `region<T, Len>` and `region_mut<T, Len>` accept ANY scalar type, `index<R>`, `csr_ptr<NNZ>`, or declared `@type` struct/enum!
- `verify_ir()` alignment rule:
  - For any region `R` of element type `T`, `proof.align(R, k)` requires `k` to be a power of two in `[alignof(T), 2^30]`.
  - Existing dense `f32` units that declare `proof.align(R, 32)` continue to require `>= 32` when aligned 256-bit `vmovaps`/`vmovapd`/`vmovdqa` vector ops are emitted on `R` (enforced by compiler & verifier; scalar/byte/struct units with `align(R, 1..16)` emit exact-width scalar or unaligned loads/stores!).

---

## 2. Minimal TCB & x86-64 Encoder Extensions (`src/jot_tcb.hpp`, `src/jot_x64_encoder.hpp`)

### 2.1 Newly Whitelisted Safe x86-64 / AVX2 Instructions
All remain 100% pure Ring-3, zero-syscall, volatile-only leaf safe (and compatible with `abi.spill_frame`):
- **Double-precision `f64` scalar & 256-bit AVX2 `v<4,f64>`**:
  - `vmovapd` (`VEX.66.0F 28/29`), `vmovupd` (`VEX.66.0F 10/11`), `vmovsd` (`VEX.F2.0F 10/11`, reg & mem)
  - `vaddpd`/`vaddsd`, `vsubpd`/`vsubsd`, `vmulpd`/`vmulsd`, `vdivpd`/`vdivsd`, `vsqrtpd`/`vsqrtsd`
  - `vminpd`/`vminsd`, `vmaxpd`/`vmaxsd`, `vxorpd`, `vandpd`, `vblendvpd`
  - `vfmadd231pd` (`VEX.256.66.0F38.W1 B8`), `vfmadd231sd` (`VEX.128.66.0F38.W1 B9`)
  - `vbroadcastsd` (`VEX.256.66.0F38.W0 19`), `vmaskmovpd` (`VEX.256.66.0F38.W0 2D/2F`)
  - `vucomisd` (`VEX.66.0F 2E`), `vucomiss` (`VEX.0F 2E`), `vcmppd` (`VEX.66.0F C2`), `vshufpd` (`VEX.66.0F C6`), `vhaddpd` (`VEX.66.0F 7C`)
- **Single-precision `f32` additions**:
  - `vdivps`/`vdivss`, `vsqrtps`/`vsqrtss`, `vsubss`, `vmulss`, `vminss`, `vmaxss`, `vfmadd231ss`, `vmovss` (reg & mem)
- **Explicit FP ↔ Int & Width Conversions**:
  - `vcvtsi2ss`, `vcvtsi2sd`, `vcvtss2sd`, `vcvtsd2ss`, `vcvttss2si`, `vcvttsd2si`
- **SIMD Integer `v<8,i32/u32>` & Mask `mask<4>`**:
  - `vpaddd`, `vpsubd`, `vpmulld`, `vpand`, `vpor`, `vpxor`, `vpmovsxbd`, `vpmovsxdq`, `vpcmpgtq` (`VEX.256.66.0F38 37`), `vpbroadcastq` (`VEX.256.66.0F38 59`)
- **Legacy Integer / Byte / Word Loads & Stores**:
  - `mov r8/m8`, `mov r16/m16` (already partially present via `0x88/0x8A`, `o66` 16-bit, `movzx`, `movsx`, `movsxd`, `imul`, `setcc`, `cmovcc`, `shr`/`sar`/`shl`/`rol`/`ror`, `tzcnt`, `lzcnt`, `popcnt`, `bswap`, `neg`, `not`)
- **Division Safety (`#DE` Immunity Preserved!)**:
  - Raw unguarded `div`/`idiv` remains **hard-rejected** by the Minimal TCB (`hazard.div_trap`)!
  - Constant unsigned integer division/remainder lowers to exact shift/multiply sequences (zero `div` instructions).
  - General runtime integer division will be introduced via a TCB-verified guarded pattern in Phase 2.2 alongside `wave.if`.
- **Rodata Pool (`abi::JotRodata`)**:
  - Keep `JotRodata` binary layout 100% backward compatible (2112 bytes)! For `mask<4>` (`v<4,i64>` lane iota `[0, 1, 2, 3]`), derive directly via `vpmovsxdq` from existing `lane_iota[0..3]` (`int32_t{0,1,2,3}` at offset 0 of `kRodata`) — zero rodata ABI break!

---

## 3. Generic `@wave` SSA Language Extensions (`src/jot_wave_compiler.hpp`)

All new operations compile directly through the generic `@wave` SSA compiler (`uop.lower(wave_ssa)`) with zero per-kernel templates:
1. **Types**: `bool`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64`, `v<8,f32>`, `v<4,f64>`, `v<8,i32>`, `v<8,u32>`, `mask<8>`, `mask<4>`.
2. **Constants & Broadcasts**:
   - `const.bool(true|false)`, `const.i8/i16/i32/i64(<lit>)`, `const.u8/u16/u32/u64(<lit>)`, `const.f32(<lit>)`, `const.f64(<lit>)`
   - `splat<8,f32>`, `splat<4,f64>`, `splat<8,i32>`, `splat<8,u32>`
   - `iota<8>()`, `iota<4>()` (produces `v<4,i64>`/`v<4,u64>` or `mask.lt_u64` for `v<4,f64>` masked tails!)
3. **Integer & Bitwise Ops**:
   - `iadd`, `isub`, `imul`, `ineg`
   - `bit.and`, `bit.or`, `bit.xor`, `bit.not`, `bit.shl`, `bit.shr`, `bit.sar`, `bit.popcnt`, `bit.ctz`, `bit.clz`, `bit.bswap`
   - `cmp.eq`, `cmp.ne`, `cmp.lt`, `cmp.le`, `cmp.gt`, `cmp.ge` (returns `bool` for scalars)
   - `select.scalar(%cond, %a, %b)` (branchless `cmov` for integers/bools, `vblendvps`/`vblendvpd` for `f32`/`f64`)
4. **Floating-Point (`f32`, `f64`, `v<8,f32>`, `v<4,f64>`)**:
   - `fadd`, `fsub`, `fmul`, `ffma`, `fdiv`, `fsqrt`, `fabs`, `fneg`, `fmin`, `fmax`, `select`, `reduce.add`
   - `load.vec<4>`, `store.vec<4>`, `load.masked<4>`, `store.masked<4>`, `mask.lt_u64` (for `v<4,f64>`!)
5. **Explicit Casts (Zero Implicit Coercion)**:
   - `cast.zext<T>`, `cast.sext<T>`, `cast.trunc<T>`
   - `cast.i32_to_f32`, `cast.i64_to_f64`, `cast.i32_to_f64`, `cast.f32_to_f64`, `cast.f64_to_f32`, `cast.f32_to_i32_trunc`, `cast.f64_to_i64_trunc`
   - `bitcast.f32_u32`, `bitcast.u32_f32`, `bitcast.f64_u64`, `bitcast.u64_f64`
6. **Composite `struct` & `enum` Ops**:
   - `struct.load_field(R, %idx, FieldName)` — typed load at `R + %idx * sizeof(S) + offsetof(FieldName)`
   - `struct.store_field(R, %idx, FieldName, %val)` — typed store at `R + %idx * sizeof(S) + offsetof(FieldName)`
   - `enum.tag(R, %idx)` — loads tag (`tag_type`) at `R + %idx * sizeof(E) + tag_offset`
   - `enum.payload(R, %idx, VariantName, FieldName)` — loads variant field at `R + %idx * sizeof(E) + payload_offset + field_offset`
   - `enum.store(R, %idx, VariantName[, %v0, ...])` — stores tag and payload fields into `R[%idx]`
7. **Return Types**: `void`, `bool`, `i8..i64`, `u8..u64`, `f32`, `f64` (Win64 ABI: integers/bool in `rax`, `f32`/`f64` in `xmm0`).

---

## 4. Generic Verified FFI Ingress Gate (`src/jot_runtime_win64.hpp`)

Enables calling **ANY** template-free `@wave` unit (`KernelAbi::WaveGeneric` or specialized ABI) safely from C++ without writing a bespoke FFI wrapper per kernel:

```cpp
struct GenericArg {
    enum class Kind : uint8_t { ScalarU64, ScalarI64, ScalarF32, ScalarF64, ScalarBool, RegionRO, RegionMut };
    Kind kind = Kind::ScalarU64;
    uint64_t raw = 0;        // scalar bits or pointer address
    size_t elem_size = 0;    // region element byte size
    size_t count = 0;        // region element count
    uint32_t align = 1;      // caller-guaranteed alignment (checked against actual ptr)
};

struct GenericResult {
    uint64_t gpr_bits = 0;   // rax (bool / i* / u*)
    uint64_t xmm0_bits = 0;  // low 32b = f32, 64b = f64
};

std::expected<GenericResult, std::string> ffi_call_wave_generic(
    const ExecutableUnit& unit,
    const IrContract& contract,
    std::span<const GenericArg> args);
```

Gate checks enforced before `_mm_lfence()` + call:
1. `unit.loaded()`, `args.size() == contract.param_count` (`<= 7`), every arg kind matches the IR parameter type (read-only vs mutable region, scalar width/class, element byte size!).
2. Non-NULL pointer for every non-empty region, actual address alignment satisfies `contract.param_aligns[i]` (from `req proof.align(...)`), zero 64-bit address-space overflow/wrap (`elem_size * count`).
3. Pairwise `disjoint_bytes` across every pair of region arguments declared `req region.disjoint(...)`.
4. `(_mm_getcsr() & 0x8040u) == 0` whenever `contract.ftz_daz == "off"`.
5. Populates `alignas(64) abi::KernelCtx ctx` (`rodata = &abi::kRodata`, `ctx.arg[i] = raw`), passes the first 3 parameters in `(rcx, rdx, r8)` matching `abi.reg_graph` + `r9 = &ctx`, executes `_mm_lfence()`, calls the unit, and captures `(rax, xmm0)` cleanly!

---

## 5. Showcase General-Purpose & Scientific `.jots` Units (All Template-Free `@wave` SSA)

1. **`examples/dot_f64.jots`**: Double-precision `v<4,f64>` dot product (`4×` unrolled `vfmadd231pd` + `vmaskmovpd` masked tail + `gamma_f64` Higham bound).
2. **`examples/norm_l2_f64.jots`**: Double-precision Euclidean L2 norm `sqrt(sum(A[i]^2))` using `v<4,f64>` + `vsqrtsd`.
3. **`examples/vec3_scale_aos.jots`**: `@type struct Vec3` AoS transformation (`struct.load_field` / `struct.store_field` scaling `{x, y, z}` by `s` and returning sum of dot products with `{ax, ay, az}`).
4. **`examples/fnv1a_hash_u8.jots`**: Pure byte-slice `region<u8, N>` 64-bit FNV-1a hash (`u8` load + `bit.xor` + 64-bit `imul` — zero floats, genuine systems algorithm!).
5. **`examples/result_sum_enum.jots`**: `@type enum EvalItem { Ok(val:f64) | Skip }` summing all `Ok` payloads in a Rust-style tagged-enum slice using `enum.tag` + `cmp.eq` + `enum.payload` + branchless `select.scalar`!

---

## 6. Hybrid Verifier, Human-View Projector & Acceptance Criteria

- **`src/jot_hybrid_verify.hpp`**:
  - Supports `gamma_f64` ($u = 2^{-53}$) in Tier 1 alongside `gamma_f32`.
  - Verifies `@type struct`/`enum` field accesses (offset + width inside declared element size and region extent) and `v<4,f64>` masked tails in Tier 2/3.
- **`src/jot_projector.hpp`**:
  - Projects `@type struct` into C++23 `struct alignas(A)` + `static_assert(sizeof(...) == S && offsetof(...) == ...)` and `@type enum` into C++23 tagged struct with explicit `enum class Tag : ...`!
  - Projects all new Phase 2.1 ops (`f64`, `fsqrt`, `fdiv`, bitwise, casts, `struct.*`, `enum.*`) cleanly in Text / Markdown / JSON.
- **Acceptance Criteria**:
  1. `scripts\build.ps1` compiles cleanly under `/W4 /WX`, 0 warnings, 0 repo bloat.
  2. All 16 existing suites + 170 existing `--review` checks continue to pass with ZERO regressions.
  3. All 5 new Phase 2.1 `.jots` units parse, round-trip `.jots <-> .jotb`, pass `certify_unit` + `verify_hybrid`, execute via `ffi_call_wave_generic` matching C++ reference outputs (including `PAGE_NOACCESS` guard pages, Win64 ABI preservation, and `dot_f64` beating MSVC `/O2 /arch:AVX2`!), and render cleanly via `jot view`.
  4. Independent GPT-6.3 Astra QA & cross-provider review passes with 0 open findings.
