# Phase 4.9A Specification: Certified Live-Morphing Binary (`jot::MorphEngine` & Live Visual Comparison Demo)

Phase 4.9A implements **Software-Defined Certified Silicon** — a real-time runtime engine (`src/jot_morph.hpp`) and interactive live comparison demo (`jot morph --demo` / `jot morph --bench`) demonstrating what only a zero-LLVM, sub-10 ms, Minimal-TCB-verified synthesis toolchain can achieve: **live specialization and atomic hot-swapping of verified native machine code under an immutable L0 `@axiom` contract, with zero jitter and live zero-trust defense against sabotaged candidates**.

**Core Invariants**:
1. **Immutable L0 `@axiom` Contract Pinning**: Every morphed candidate MUST match the baseline unit's canonical `axiom_digest` (`@cap.grant`, `@axiom` signature, `fp.mode`, `req` preconditions, `ensures` postconditions). A candidate that relaxes `strict_ieee` → `bounded_reassoc`, drops `proof.zero_alloc()`, weakens `proof.wcet_cycles`, or alters the mathematical signature is unconditionally rejected (`morph.axiom_mismatch`).
2. **Zero-Trust Minimal TCB on Every Hot-Swap**: No synthesized candidate ever becomes executable without passing `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8` (or `JOT-PTX-CERT/1` for GPU candidates) AND W^X `RW → RX` page sealing (`PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC`, never `RWX`) via `ExecutableUnit`.
3. **Wait-Free Foreground Execution & Safe Retirement**: The foreground real-time loop reads a single `std::atomic<const MorphSlot*>` with acquire semantics and increments a per-slot active reader count (or fixed-epoch slot lease) — zero locks, zero heap allocations, zero stalls while background synthesis & TCB verification run. Retired RX pages are unmapped only once their active reader count reaches 0.
4. **Stage 1 & TCB Non-Regression**: Zero changes to `stage1/` or any TCB relaxation; all pure-`.jots` morph kernel variants under `kernels/morph/` verify cleanly under BOTH Stage 0 (`jot verify --no-cache`) and Stage 1 (`jotc2 --verify`).

---

## 1. Pure-`.jots` Morph Kernel Families (`kernels/morph/`)

Each family shares an **identical canonical L0 `@axiom`** across all its specialized `@topology` / `@wave` / `@silicon` variants (so `compute_axiom_digest` matches 64-hex-char byte-for-byte across variants!):

### Family 1: `StreamFilter` (Branchy vs Branchless AVX2 Selectivity Morphing)
- Fixed `@axiom`: compact `f32` values strictly greater than `threshold` from `In[0..N)` into `Out` (`strict_ieee`, `proof.zero_alloc()`).
- Variants (`kernels/morph/`):
  - `morph_filter_sparse.jots` — low-selectivity (`< 3%`) scalar/fast-skip variant (avoids heavy LUT work when almost nothing matches).
  - `morph_filter_avx2_lut.jots` — medium-selectivity (`3%..85%`) branchless AVX2 `vmovmskps` + 256-entry `compress_lut` variant.
  - `morph_filter_dense.jots` — high-selectivity (`> 85%`) unrolled branchless/streamlined copy-dominant variant.
- **Bit-exactness**: All 3 variants produce byte-for-byte identical output count and output elements for every input array and threshold.

### Family 2: `CacheTriad` (L1/L2 Temporal ↔ DRAM Non-Temporal Working-Set Morphing)
- Fixed `@axiom`: `Out[i] = A[i] + alpha * B[i]` (`strict_ieee`, `proof.zero_alloc()`).
- Variants (`kernels/morph/`):
  - `morph_triad_temporal.jots` — L1/L2/L3 cache-resident `store.vec<8>` (`vmovaps`) variant (optimal when working set fits in cache).
  - `morph_triad_nt.jots` — DRAM-streaming `store.vec_nt<8>` (`vmovntps`) + `fence.store()` (`sfence`) variant (optimal above L3 cache capacity, bypassing write-allocate RFO traffic).
- **Bit-exactness**: Both variants produce byte-for-byte identical `f32` outputs.

### Family 3: `RealTimeWave2D` (Hard Real-Time 2D Acoustic Wave PDE with `proof.wcet_cycles` + `proof.zero_alloc`)
- Fixed `@axiom`: damped 2D 5-point wave update `Next[y,x] = c0*Cur[y,x] - Prev[y,x] + c1*(Cur[y,x-1]+Cur[y,x+1]+Cur[y-1,x]+Cur[y+1,x])` with **`req proof.zero_alloc()`** and **`req proof.wcet_cycles(N)`**.
- Variants (`kernels/morph/`):
  - `morph_wave2d_scalar.jots` — clean baseline scalar variant (Static Baseline reference).
  - `morph_wave2d_avx2.jots` — AVX2 8-wide vectorized FMA/stencil variant.
  - `morph_wave2d_avx2_u2.jots` — 2× unrolled AVX2 variant with software prefetching.
- **Bit-exactness / Bounded Accuracy**: Deterministic numerical output parity across variants + live 2D heatmap visualization in the browser dashboard!

---

## 2. `jot::MorphEngine` Architecture (`src/jot_morph.hpp`)

1. **`compute_axiom_digest(const UnitIR&)`**:
   - Canonical SHA-256 over `@cap.grant`, `@axiom` header/signature, `fp.mode`, sorted `req` clauses (excluding optional internal hints), and `ensures` clauses — completely independent of `@topology`, `@wave`, `@silicon`, and unit name.
2. **`MorphSlot`**:
   - Holds `uint64_t generation`, `std::string variant_name`, `ExecutableUnit exec` (sealed `PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC`), `VerificationCertificate cert`, `HybridReport hybrid`, `Digest axiom_digest`, `Digest ir_root`, `double compile_ms`, `double verify_ms`, `uint64_t wcet_upper_cycles`, `std::string disasm_preview`, and `std::atomic<uint64_t> active_readers{0}`.
3. **`MorphEngine`**:
   - Initialized with a baseline verified `.jots` unit (establishes pinned `axiom_digest_`).
   - `invoke(...)` — lock-free acquire-load of `active_slot_`, increments `active_readers`, invokes sealed RX function pointer directly, decrements `active_readers`. Zero locks, zero allocations on the hot path!
   - `try_morph_source(variant_name, jots_source, sabotage_mode)` — runs full pipeline:
     1. Parse & `verify_ir`
     2. Check `compute_axiom_digest(ir) == axiom_digest_` (reject `morph.axiom_mismatch` if altered!)
     3. Synthesize native x86-64 AVX2 machine code
     4. Optional controlled **Sabotage Injection** *before* TCB (to prove Minimal TCB catches untrusted generator malice!):
        - `SabotageKind::Syscall` — injects `0F 05` (`syscall`) into candidate bytes → TCB rejects `hazard.syscall`!
        - `SabotageKind::NonvolatileClobber` — injects unauthorized `mov rbx, rax` / undeclared register write → TCB rejects `abi.undeclared_reg` / `abi.nonvolatile_reg`!
        - `SabotageKind::WcetExceed` — replaces loop with excessive trip count exceeding `proof.wcet_cycles` → TCB rejects `wcet.budget_exceeded` / `wcet.unbounded_loop`!
        - `SabotageKind::AxiomWeaken` — mutates candidate `@axiom` (`strict_ieee` → `bounded_reassoc` or drops `proof.zero_alloc()`) → MorphEngine rejects `morph.axiom_mismatch`!
        - `SabotageKind::CertTamper` — mutates `cert.cert_digest` or `code` after TCB → `ExecutableUnit::load_verified` / MorphEngine rejects `morph.cert_invalid`!
     5. Run independent Minimal TCB (`verify_x64_machine_code`) + `verify_hybrid` (`JOT-HYBRID/8`)
     6. Seal into W^X `ExecutableUnit` (`RW → RX`)
     7. Atomically swap `active_slot_.store(new_slot, std::memory_order_release)` and queue old slot for safe reclamation once `old->active_readers.load(acquire) == 0`!
   - `submit_morph_async(...)` — executes `try_morph_source(...)` on a dedicated background worker thread so foreground frames experience **0 ms synthesis stall**.
   - **Audit Ring Buffer (`MorphAuditEvent`)**: Records every morph attempt (timestamp, generation, variant, outcome `SWAPPED` / `REJECTED`, compile_ms, verify_ms, `cert_digest`, diagnostic code & PC if rejected).

---

## 3. CLI & Live Visual Comparison Demo (`jot morph`)

1. **`jot morph --bench [--json]`** (Deterministic Headless Benchmark & Verification Mode):
   - Runs all 3 families (`StreamFilter` selectivity sweep `1% → 50% → 98%`, `CacheTriad` working-set sweep `64 KiB → 16 MiB`, `RealTimeWave2D` static baseline vs morphed AVX2) + executes ALL 5 live sabotage attacks while a background frame loop is running!
   - Reports exact timings, speedups, morph synthesis+verify latencies (ms), bit-exact output checksums, foreground jitter metrics, and 5/5 sabotage rejection codes (`schema: "jot.morph.bench/1"` when `--json`).
2. **`jot morph --demo [--port <P>] [--duration-sec <N>]`** (Interactive Browser Visual Comparison Dashboard):
   - Binds strictly to **`127.0.0.1:<P>`** (loopback-only, default port `8765`, `--port 0` supported for ephemeral port).
   - Serves a single-page, zero-external-CDN dark-mode dashboard (`GET /`) + JSON API:
     - `GET /api/state` — live static vs morphed throughput/latency history, speedup ratio, active RX slot metadata (`generation`, `variant`, `axiom_digest`, `cert_digest`, `ir_root`, `code_bytes`, `wx_mode`, `compile_ms`, `verify_ms`, `wcet_upper_cycles`, `disasm_preview`), frame-drop counter (`0`), checksum parity badge (`BIT-EXACT`), and live audit log.
     - `GET /api/wave` — live 2D wave field heightmap (compact JSON/base64 array) for the side-by-side animated canvas!
     - `POST /api/regime` — switch workload family (`filter` / `triad` / `wave2d`), selectivity (`0.01..0.99`), working-set KiB (`64..32768`), or `auto_morph` (`true`/`false`), or trigger manual variant morph.
     - `POST /api/sabotage` — fire any of the 5 real sabotage candidates (`syscall`, `nv_clobber`, `wcet_blowup`, `axiom_weaken`, `cert_tamper`) and return the exact Minimal TCB rejection diagnostic & PC!
     - `POST /api/shutdown` — clean server shutdown (plus `--duration-sec <N>` auto-exit for automated testing).

---

## 4. Acceptance & Verification Gates

1. **Dual-OS Zero Warnings**: Windows MSVC (`/W4 /WX`, 0 warnings) & Linux GCC 13 (`-Wall -Wextra -Werror`, 0 warnings).
2. **All Morph Kernels Verified Dual-Stage**: Every `.jots` kernel in `kernels/morph/` passes BOTH Stage 0 (`jot verify --no-cache`) AND Stage 1 (`jotc2 --verify`).
3. **Tests**: **53/53 suites** + **100% `--review`** PASS on both OSes (including Astra's new Suite 53 + `review_phase_4_9a`).
4. **Stage 1 Bootstrap & RSS Preserved**: `stage1/` untouched, `SHA-256(jotc2) == SHA-256(jotc3)`, Linux Peak RSS `<= 620 KiB` / `<= 1,620 KiB`.
5. **Hygiene**: `scripts/check_hygiene.ps1` PASS (0 zombie servers, 0 stray processes, 0 build artifacts).
