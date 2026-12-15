# jot Phase 2.3 Specification — Dynamic Memory Safety (`arena.reserve_va`, Scoped Lifetimes & Borrow Proofs) and Verified Standard Containers (`stdlib/*.jots`: `Vec<T>`, `Str`, `HashMap<K,V>`, `RingBuf<T>`, `Sort`)

Phase 2.3 adds dynamic virtual-address memory safety and `jot`-native verified standard data structures while preserving 100% Minimal TCB verification, zero garbage collection, zero use-after-free, zero aliasing UB, and full cross-OS compatibility (Windows MSVC + Linux/Colab GCC 13).

---

## 1. Virtual-Address Scoped Arena & Borrow Safety (`src/jot_arena.hpp`)

Raw `malloc`/`free` remains permanently forbidden inside `@cap.grant(none)` units. Dynamic storage is managed by **`ScopedVaArena`**, an OS-enforced virtual-address arena (Win32 `VirtualAlloc(MEM_RESERVE/MEM_COMMIT)` + Linux `mmap(PROT_NONE)` / `mprotect(PROT_READ|PROT_WRITE)`):

### 1.1 Hardware-Guarded Virtual Address Reservation (`arena.reserve_va`)
- `ScopedVaArena::reserve(size_t reserve_bytes)`:
  - Reserves a contiguous virtual address range `[base, base + reserve_bytes)` bracketed by **two hardware `PROT_NONE` / `PAGE_NOACCESS` guard pages** (before `base` and after `base + reserve_bytes`).
  - Pages start uncommitted (`MEM_RESERVE` / `PROT_NONE`) and are committed monotonically on demand (`commit_to(offset)`), rounded to OS page granularity.
  - Supports **in-place growth (`grow_slice`)** for the tail allocation inside its reserved VA cap — zero pointer invalidation, zero copy storms, hardware fault on out-of-bounds access!
- **Scoped Lifetimes (`ArenaScope`) & Generation Tracking**:
  - `auto scope = arena.enter_scope();` saves `(watermark, scope_depth)` and increments the active generation counter.
  - Every allocated `ArenaSlice<T>` carries `(arena_id, generation, scope_depth, ptr, elem_size, count, capacity, align, writable)`.
  - On `ArenaScope` destruction (RAII), `arena` rewinds its bump cursor to `watermark`, poisons/decommits or zeroes released bytes up to the highest byte that was ever live (configurable, zeroing committed reclaimed range to prevent cross-scope data leaks), and invalidates the scope's generation so **any subsequent attempt to pass an escaped `ArenaSlice<T>` to `ffi_call_wave_generic` is deterministically rejected (`borrow.expired_scope`)**!
- **Borrow & Disjointness Verification**:
  - `ArenaSlice<T>::as_shared_arg()` (`Kind::RegionRO`) and `ArenaSlice<T>::as_exclusive_arg()` (`Kind::RegionMut`) populate `GenericArg` with `(arena_id, scope_gen, va_max_bytes)` metadata.
  - `ScopedVaArena::verify_live(arena_id, scope_gen)` validates in O(1) that the slice belongs to a live, non-expired scope before `_mm_lfence()` + RX execution.
  - Cross-checking inside `ffi_call_wave_generic` enforces:
    1. Every slice carrying a non-zero `arena_id` MUST pass `ScopedVaArena::verify_live(arena_id, scope_gen)`.
    2. For every declared `req proof.borrow(R, exclusive)`, `R` MUST be `RegionMut` and MUST NOT overlap ANY other region argument (shared or exclusive), even if `req region.disjoint` was omitted!
    3. For every declared `req arena.reserve_va(R, max_bytes = B, align = A)`, `R` MUST be `RegionMut`, aligned to `>= A`, with byte span `<= B` (and if arena-backed, `va_max_bytes >= B`!).
    4. For every declared `req proof.pow2(Param)`, `Param > 0 && (Param & (Param - 1)) == 0`!

---

## 2. IR & Minimal TCB Extensions (`src/jot_tcb.hpp`, `src/jot_runtime_win64.hpp`)

### 2.1 New `@axiom` Preconditions (Canonical `.jots`, Zero `.jotb` Format Break)
1. **`req arena.reserve_va(<Region>, max_bytes = <B>, align = <A>)`**:
   - `<Region>` must be a declared `region_mut<T, Len>` parameter.
   - `<B>` in `[64, 1<<30]`, multiple of `sizeof(T)`; `<A>` power of two in `[alignof(T), 4096]`.
2. **`req proof.borrow(<Region>, shared|exclusive)`**:
   - `exclusive` requires `region_mut`; `shared` permits `region` or `region_mut`.
   - Duplicate contradictory borrow declarations on the same region are rejected (`ir.borrow_conflict`).
3. **`req proof.pow2(<Param>)`**:
   - `<Param>` must be a `u64` parameter.
   - Enforced at ingress by `ffi_call_wave_generic` (`val > 0 && (val & (val - 1)) == 0`) AND consumed by Tier 2 SAT/AIG to prove `(x & (Param - 1)) < Param`!
4. **`proof.bounds(<idx> < <LenExpr>)`** inside `@wave` / `@fn` bodies:
   - Generalized runtime-index bounds witness alongside `proof.affine_bounds(...)` (for computed indices such as bitmask-wrapped hash slots `%slot = bit.and(%h, %mask)`, ring-buffer positions, vector push cursor `%len`, and nested sort indices).
5. All new contract fields (`arena_reqs`, `borrow_reqs`, `pow2_params`) MUST be bound into `IrContract` (`compute_contract_mac()` & `same_contract()`) and checked in `ffi_call_wave_generic`'s compiled plan!

---

## 3. Generic `@wave` Compiler Enhancements (`src/jot_wave_compiler.hpp`)

Preserve 100% byte-identical codegen on all 20 existing units while enabling full container algorithms in `.jots`:
1. **Computed-Index Memory Access**:
   - `load.scalar<T>(R, %idx)`, `store.scalar<T>(R, %idx, %val)`, `struct.load_field(R, %idx, Field)`, `struct.store_field(R, %idx, Field, %val)`, `enum.tag/payload/store` MUST work with **any** live SSA `u64` index `%idx` (including computed values from `bit.and`, `iadd`, `isub`, `imul`, or `wave.while` `iter` variables!) inside `wave.for`, `wave.while`, `wave.if`/`wave.else`, `wave.switch`, and `@fn` helpers.
   - Properly handle non-power-of-2 struct element strides (e.g. `24`-byte `HashSlot`: `imul` or `lea [r + r*2]; shl 3`) without clobbering live registers!
2. **Nested `wave.while` Loops & Early-Exit Flags**:
   - Support nested `wave.while` inside `wave.while` and inside `wave.for` (with independent hardware step-budget counters per loop, using `abi.spill_frame(auto, max_scratch=K)` cleanly when register pressure exceeds volatile GPRs!).
3. **Byte & Multi-Width Comparisons / Loads / Stores**:
   - Full `u8` / `u32` / `u64` / `i64` loads, stores, comparisons, and shifts inside `wave.while` / `wave.if` / `@fn` helpers.

---

## 4. Five Verified Standard-Library Containers (`stdlib/*.jots` + `src/jot_stdlib.hpp`)

Every container algorithm is written directly in canonical `.jots` (100% template-free `uop.lower(wave_ssa)`), Minimal-TCB certified (`JOT-CERT/5`), 3-Tier Hybrid verified (`JOT-HYBRID/7`), and wrapped by ergonomic, zero-overhead C++23 handles in `src/jot_stdlib.hpp` backed by `ScopedVaArena`:

1. **`stdlib/vec_push_filter_u64.jots`** (`Vec<u64>`):
   - `@type struct VecHdr { len:u64 @offset(0), cap:u64 @offset(8), layout size=16 align=8 }`
   - `req arena.reserve_va(Data, max_bytes = 262144, align = 64)`, `req proof.borrow(Data, exclusive)`, `req proof.borrow(Hdr, exclusive)`, `req proof.borrow(In, shared)`.
   - Appends every element `In[i] >= min_val` into `Data[len++]` while `len < cap`, updating `Hdr[0].len` and returning the number of newly appended elements.
2. **`stdlib/str_utf8_search.jots`** (`Str` — UTF-8 validator + byte-slice needle search):
   - `@module std_str` with `@fn is_valid_utf8(S:region<u8,N>, N:u64) -> u64` (validates 1..4-byte UTF-8 sequences, rejecting overlong encodings, UTF-16 surrogates `0xD800..0xDFFF`, and `> 0x10FFFF`) + entry `@unit str_utf8_search` returning `(first_match_offset)` if valid UTF-8 and needle found, `u64_max` if valid & not found, or `u64_max - 1` if invalid UTF-8!
   - 32-byte SIMD masks: `%m:u32 = byte.ascii_mask32(S, %i)` (bit `k` = `S[%i + k] >= 0x80`) and `%m:u32 = byte.eq_mask32(S, %i, %b:u8)` (bit `k` = `S[%i + k] == %b`) over any `region<u8>` / `region_mut<u8>`, each requiring a dominating `proof.bounds(%i + 31 < Len)`. x86-64: `vmovdqu` / `vpcmpeqb ymm, [m256]` + `vpmovmskb`; ARM64: `cmlt` / `cmeq` `.16b` + `addp`.
3. **`stdlib/hashmap_u64.jots`** (`HashMap<u64, u64>` — open-addressing linear probing):
   - `@type struct HashSlot { state:u64 @offset(0), key:u64 @offset(8), val:u64 @offset(16), layout size=24 align=8 }` (`state`: `0=Empty`, `1=Occupied`, `2=Tombstone`).
   - `@unit hashmap_u64_batch` (key mix inlined, one specialised loop per `op`; `req proof.pow2(Cap)`, `req arena.reserve_va(Table, max_bytes = 1572864, align = 64)`, `req proof.borrow(Table, exclusive)`) supporting batch insert/update (`mode=0`) and batch lookup (`mode=1`, writing found values / sentinel into `Out`), using zero-bounds-check bitmask probing `%slot = bit.and(%pos, %mask)` proved `< Cap` via `proof.pow2(Cap)`!
4. **`stdlib/ringbuf_u64.jots`** (`RingBuf<u64>` — power-of-2 circular queue):
   - `@type struct RingHdr { head:u64 @offset(0), tail:u64 @offset(8), layout size=16 align=8 }`.
   - `req proof.pow2(Cap)`, `req arena.reserve_va(Buf, max_bytes = 262144, align = 64)`, `req proof.borrow(Buf, exclusive)`.
   - Batch enqueue (`mode=0`) up to free space `Cap - (tail - head)` and batch dequeue (`mode=1`) up to occupied `tail - head` using bitmask wrap `bit.and(%idx, %mask)`, updating `RingHdr` and returning transferred count!
5. **`stdlib/sort_shell_u64.jots`** (`Sort` — deterministic in-place Shell sort):
   - `req arena.reserve_va(A, max_bytes = 262144, align = 64)`, `req proof.borrow(A, exclusive)`.
   - Nested `wave.while` (`gap = N >> 1; gap > 0; gap >>= 1`, inner gapped insertion pass with explicit `proof.terminates(max_steps = ...)`!) sorting `A[0..N)` in ascending order strictly in-place with zero recursion and zero auxiliary heap allocation, returning comparison/swap checksum or `N`!
6. **`stdlib/sort_radix_u64.jots`** (`RadixSort<u64>` — 8-bit LSD radix sort, `N <= 65536`):
   - `spec(N:u64, A:region_mut<u64,N>, Tmp:region_mut<u64,N>, Hist:region_mut<u64,256>) -> u64`, all three regions borrowed exclusively, with `req arena.reserve_va` of 524288 / 524288 / 2048 bytes. Returns the number of passes executed: one per byte lane in which at least two keys differ (constant lanes are skipped).
   - Each pass zeroes `Hist`, counts, takes the exclusive prefix sum and scatters stably; `A` and `Tmp` swap roles after each pass, and an odd pass count copies `Tmp` back into `A`. `%b = bit.and(%x, 255)` bounds `Hist[%b]`; the scatter store is guarded by `%pos < N`, which proves its bound without a counting argument.
   - `JOT-HYBRID/8`: Tier 1 pins the whole `@wave` body to a reference program up to SSA names (so for every `N`) and runs a `std::sort` oracle; Tier 2 proves `(x & 255) < 256`; Tier 3 accepts a constant loop limit reloaded by `mov r, imm` before the compare.
   - `JotRadixSortU64::sort_in_place(arena, data)` keeps `Hist` / `Tmp` in an `ArenaScope` that ends with the call. `data` must reserve the unit's full window: `arena.alloc<uint64_t>(n, 64, kRadixMaxN)`.
   - Reported separately from the five containers above, as `phase2_3.radix_sort` in `jot bench --json`.

---

## 5. `JOT-HYBRID/7`, Human-View Projector & Benchmarks

- **`src/jot_hybrid_verify.hpp` (`JOT-HYBRID/7`)**:
  - Upgrades schema to `"JOT-HYBRID/7 ..."` and verifies all **25/25 x86-64 units** (20 existing `examples/*.jots` + 5 new `stdlib/*.jots`).
  - Tier 1: verifies arena/borrow/pow2 contracts, struct stride & field bindings, and container operation semantics.
  - Tier 2 (AIG/CDCL SAT): proves `pow2(Cap) => (x & (Cap - 1)) < Cap` UNSAT, `len < Cap` guard UNSAT, UTF-8 / needle bounds UNSAT, and in-place sort index bounds UNSAT!
  - Tier 3: proves nested `wave.while` hardware step-budget termination, diamond reconvergence, and `@module` call-graph acyclicity + stack bounds!
- **`src/jot_projector.hpp`**:
  - Projects `req arena.reserve_va(...)`, `req proof.borrow(...)`, `req proof.pow2(...)` into C++23 assertions/annotations and projects all 5 `stdlib/*.jots` containers cleanly (text / Markdown / JSON).
- **`src/jot_main.cpp`**:
  - Adds `"phase2_3"` section to `jot bench` & `jot bench --json`: certifies (`JOT-CERT/5`), hybrid-verifies (`JOT-HYBRID/7`), loads W^X RX, runs `ScopedVaArena` lifetime & borrow safety checks, and benchmarks all 5 `jot` stdlib containers against C++ STL (`std::vector`, `std::string_view::find`, `std::unordered_map`, `std::deque`, `std::sort`)!
