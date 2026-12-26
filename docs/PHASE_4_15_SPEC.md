# Phase 4.15A Specification: Unified Intelligent `jot OS` (Multitasking Capability Desktop + Signed Persistent Vault + Live App System 1/2 Self-Optimization)

## 1. Objective

Phase 4.12–4.14 established three powerful pillars:
- **Creative AST Brain** (`os/jot_os_browser.jots`): MAP-Elites + UCB1 autonomous `.jots` synthesis.
- **Hierarchical Self-Optimizer** (`os/jot_os_opt.jots`): System 1 Macro Governor × 3 Micro Rewriters under fixed L0 `@axiom`.
- **Zero-API-Key Subscription AI & ABI v2** (`tools/jotbridge.jots`, `lib/{gfx2d,audio,ui}.jots`, 3 playable `256×256` + Keyboard + 44.1 kHz Audio apps).

Phase 4.15A unifies them into a **living, persistent, multitasking intelligent OS**:

1. **Pure-`.jots` Multitasking Capability Desktop Kernel (`os/jot_os_desk.jots` → `jot_os_desk.wasm`)**
   - `@cap.grant(none)`, `req proof.zero_alloc()`, verified by all 4 independent verifiers (`jotverify`, `jotc_wasm --verify-wasm --caps 0 --zero-alloc`, Stage 1 `JOT-S1-CERT/1`, Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8`).
   - Reuses **`kernels/os_sched_ipc.jots`** (the exact bare-metal microkernel scheduler, revocable capability table, 64-frame PMM, and IPC endpoints `0..1`) AND **`lib/crypto.jots`** (constant-time FIPS 180-4 SHA-256 + `crypto_ct_eq`).
   - Manages **4 concurrent app slots (Tasks `0..3`)** running simultaneously at 60 FPS:
     - Priority-based scheduling via `os_sched_pick`, per-slot Pause/Resume (`os_sched_set`), focus routing, and per-slot EWMA latency (`exec_us`) / WCET budget / frame count tracking.
     - **Live Capability-Gated Inter-App IPC**: grants revocable capability tokens (`SEND` / `RECV`) on kernel IPC endpoints `0..1` (`os_cap_mint`, `os_cap_grant`, `os_cap_revoke`). When Slot A sends an output word (`ret` from `jot_entry`) to Slot B, the kernel allocates a PMM frame (`os_pmm_alloc`), stores the payload into `Frames`, checks capabilities via `os_ipc_send` / `os_ipc_recv`, frees the frame (`os_pmm_free`), and delivers the payload into Slot B's `ParamA` (or `ParamB`). Forged tokens and revoked tokens are **formally refused by `os_cap_check`** (`ipc_refused++`) and recorded in the pure-`.jots` audit log.
     - **Live App-Driven System 1 & System 2 Telemetry**: computes a real 16-word OS workload telemetry vector (`ready_pct`, `starve_cnt`, `ipc_same_pct`, `ipc_rej_pct`, `compute_hit_pct`, classified pressure regime `0..5`, and per-slot latency totals) directly from the running multitasking windows to drive `jot_os_opt.wasm` (`Macro Governor`). When any running app slot breaches its frame budget for `>= 4` consecutive ticks, `jot_os_desk.wasm` raises a **Live App Bottleneck Escalation** (`Desk[30] = 1`, `Desk[31] = slow_slot`) for System 2 optimization.
     - **Pure-`.jots` Cryptographic Vault Sealing & Verification**: `CMD_SEAL(n_bytes)` computes real SHA-256 over the serialized persistent OS vault in `Mem[0..n_bytes)` and stores the 32-byte digest in `Mem[131072..131072+32)`. `CMD_VERIFY_SEAL(n_bytes)` recomputes SHA-256 and verifies constant-time equality (`crypto_ct_eq`): returns `1` iff exact match, `0` on **any single-bit tampering**.

2. **Zero-Trust Signed Persistent Memory Vault (`web/desk.js`, IndexedDB + `localStorage` fallback + JSON Export/Import)**
   - Persists and restores across browser reloads:
     1. Learned Cognitive Brain state (`jot_os_browser.wasm` MAP-Elites 8×8 archive, UCB1 stats, live genome).
     2. Learned Self-Optimizer state (`jot_os_opt.wasm` 3×8 Regime Structural Archive, Macro UCB1 stats, active strategies).
     3. Verified App Library (all AI-synthesized, MCP-pushed, and user-edited `.jots` apps with unit name, ABI ver, and `cert_digest`).
     4. Multitasking Desktop layout (active slots, priorities, Capability IPC routes).
   - **Zero-Trust Restore Rule**: stored bytes are NEVER trusted blindly. On boot/restore, `jot_os_desk.wasm` verifies the SHA-256 vault seal (`CMD_VERIFY_SEAL`), and every restored `.jots` app is **independently re-verified** by `jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` before instantiation.
   - Includes a live **Tamper Vault Audit** button that flips 1 bit in the stored vault payload and proves immediate rejection by `jot_os_desk.wasm`.

3. **Unified Intelligent Desktop Shell (`web/desk.js`, `web/index.html`, `web/style.css`, `web/host.js`, `web/opt.js`, `web/worker.js`)**
   - Adds **`OS Desktop (4.15)`** workspace tab alongside existing `Creative Brain` and `OS Self-Optimizer` tabs (100% backward-compatible with Suites 59–62):
     - **2×2 Live Multitasking Window Grid**: runs up to 4 verified Wasm apps (ABI v1 `128×128` or ABI v2 `256×256` + Keyboard + 44.1 kHz WebAudio) concurrently at 60 FPS with focus highlight, per-window controls (App selector from presets + saved AI/MCP apps, Pause/Resume, Priority `0..3`, live `exec us` / `WCET` / `IPC` pills, and **`Optimize with AI (System 2)`**).
     - **Live Capability IPC Patchbay**: grant/revoke capability routes between slots (`ep0` / `ep1`), live payload monitor, and **`Test Forged IPC`** self-audit button.
     - **Live System 1 ↔ System 2 Integration**: feeds live multitasking desktop workload into `jot_os_opt.wasm` (`Macro Governor`), displays live pressure regime & slow-slot alerts, and runs a 5-round counterexample-driven System 2 optimization loop via `jotbridge` (zero API key) that hot-swaps an optimized, zero-trust verified version of a running app directly into its slot while preserving its `State` and keeping all other windows running at 60 FPS.
   - Adds convenient one-command launchers `scripts/run_os_demo.ps1` and `scripts/run_os_demo.sh` that start `jotbridge` (127.0.0.1) + `jotos --demo` together while keeping `jotos` strictly `--net-loopback-only` with zero `proc` capability.

---

## 2. Pure-`.jots` Kernel ABI (`os/jot_os_desk.jots`)

```
@axiom spec(
  Cmd:u64, A0:u64, A1:u64, A2:u64,
  Sched:region_mut<u64,16>,
  Caps:region_mut<u64,32>,
  Ipc:region_mut<u64,16>,
  Pmm:region_mut<u64,4>,
  Frames:region_mut<u64,32768>,
  Desk:region_mut<u64,1024>,
  Mem:region_mut<u8,262144>
) -> u64
```

### Commands (`Cmd`)
- `0` (`NOOP`): returns `0` (zero-trip oracle guard).
- `1` (`BOOT`): initializes `Sched` (`prios = 0x3210`), `Caps`, `Ipc`, `Pmm`, `Desk`, runs deterministic kernel self-check & computes boot digest `Desk[0]` (non-zero FNV-1a mix of kernel invariants + zero-alloc check). Returns `Desk[0]`.
- `2` (`SLOT_SET(slot, flags, budget_us)`): configures task slot `0..3`:
  - `flags`: bits `0..1` = state (`0=empty, 1=ready, 2=paused`), bits `2..3` = priority (`0..3`), bits `4..5` = abi_ver (`1` or `2`), bit `6` = focus.
  - Updates `Sched` priority/state via `os_sched_set` and updates slot record `Desk[64 + slot*16 ..]`.
- `3` (`TICK(slot_exec_packed, frame_budget_us, ipc_hint)`):
  - Runs `os_sched_pick(Sched)` across active tasks, records per-slot `exec_us` (`16` bits per slot in `slot_exec_packed`), tracks total frame latency & `over_budget_streak`, updates live workload telemetry vector at `Desk[256..271]` (ready%, starve, ipc_same%, ipc_rej%, compute_hit%, regime `0..5`), and sets Live App Bottleneck Escalation (`Desk[30]=1`, `Desk[31]=slow_slot`) when a slot exceeds `frame_budget_us` for `>= 4` consecutive ticks.
  - Returns scheduled task index (`0..3`, or `4` if idle).
- `4` (`IPC_GRANT(ep, src_slot, dst_slot)`):
  - Mints/revokes capability tokens on endpoint `ep` (`0..1`): master token + `SEND` cap (`rights=1`) for `src_slot` and `RECV` cap (`rights=2`) for `dst_slot`, storing the active route in `Desk[160 + ep*8 ..]`. Returns minted send token (`0` on invalid args).
- `5` (`IPC_SEND(ep, src_slot, payload)`):
  - Uses the kernel-stored send token for `(ep, src_slot)` (or if `A2` bit 63 is set in `IPC_FORGE`, tests a forged token), allocates a PMM frame (`os_pmm_alloc`), writes `payload` into `Frames[frame*512]`, executes `os_ipc_send(Caps, Ipc, Pmm, src_slot, token, frame, 8)`, and if `dst_slot` has a valid `RECV` cap, delivers via `os_ipc_recv(Caps, Ipc, dst_slot, recv_tok)` into `Desk[160 + ep*8 + 5]` (`last_payload`) and frees the PMM frame (`os_pmm_free`).
  - Returns `1` on authorized delivery, `0` on refusal (incrementing `Desk[12]` `ipc_refused`).
- `6` (`IPC_REVOKE(ep, src_slot, 0)`):
  - Revokes all non-master capabilities on `ep` via `os_cap_revoke`, clears active route, logs `[ipc] revoked ep`, returns count revoked.
- `7` (`IPC_FORGE(ep, attacker_slot, fake_token)`):
  - Explicitly attempts `os_ipc_send` with an unauthorized / forged / stale `fake_token` from `attacker_slot`. Proves `os_cap_check` refusal (allocates & frees scratch frame cleanly, never leaks PMM frames, increments `Desk[12]` `ipc_refused`, logs `[audit] forged IPC refused`). Returns `0` when refused (safe), `1` only if forgery succeeded (never happens).
- `8` (`VAULT_SEAL(n_bytes, 0, 0)`):
  - Computes FIPS 180-4 SHA-256 (`lib/crypto.jots`) over `Mem[0..min(n_bytes, 131072))` and writes the 32-byte digest to `Mem[131072..131072+32)` and first 64 bits to `Desk[40]`, incrementing `Desk[41]` (`vault_seals`). Returns `Desk[40]`.
- `9` (`VAULT_VERIFY(n_bytes, 0, 0)`):
  - Recomputes SHA-256 over `Mem[0..min(n_bytes, 131072))` and compares constant-time (`crypto_ct_eq`) against the expected 32-byte digest at `Mem[131072..131072+32)`. Returns `1` iff exact match (increments `Desk[42]` `vault_ok`), `0` on mismatch (increments `Desk[43]` `vault_bad`, logs `[vault] TAMPER REJECTED`).
- `10` (`ESC_CLEAR(slot, 0, 0)`):
  - Clears `over_budget_streak` and active escalation after System 2 hot-swaps an optimized app into `slot`, incrementing `Desk[33]` (`sys2_swaps`).

### Memory Layout
- `Mem[0..131072)`: Vault serialization buffer (up to 128 KiB canonical UTF-8 JSON payload).
- `Mem[65536..81920)`? Wait — avoid overlap! Let's place:
  - `Mem[0..131072)`: Vault serialization buffer (128 KiB).
  - `Mem[131072..131072+32)`: 32-byte SHA-256 vault digest (written by `VAULT_SEAL`, read by `VAULT_VERIFY`).
  - `Mem[196608..212992)`: Pure-`.jots` audit log ring buffer (`128` lines × `128` bytes = `16,384` bytes, completely disjoint from Vault payload and digest!).
- `Desk[0..1023]`:
  - `0`: boot digest, `1`: booted, `2`: ticks, `3`: switches, `4`: active_slots, `5`: focused_slot, `6`: total_exec_us, `7`: frame_budget_us
  - `10`: ipc_delivered, `11`: ipc_revocations, `12`: ipc_refused, `13`: pmm_in_use
  - `20`: log_lines, `21`: log_pos, `22`: log_lim
  - `30`: esc_active, `31`: esc_slot, `32`: esc_count, `33`: sys2_swaps
  - `40`: vault_hash64, `41`: vault_seals, `42`: vault_ok, `43`: vault_bad
  - `64 + s*16` (`s = 0..3`): `[0]=state, [1]=prio, [2]=abi, [3]=budget_us, [4]=exec_us, [5]=ewma_us, [6]=frames, [7]=over_streak, [8]=ipc_in, [9]=ipc_out, [10]=ipc_val, [11]=ipc_seq`
  - `160 + ep*8` (`ep = 0..1`): `[0]=active, [1]=src, [2]=dst, [3]=master_tok, [4]=send_tok, [5]=recv_tok, [6]=last_payload, [7]=msg_count`
  - `256..271`: live 16-word OS workload telemetry vector for `jot_os_opt.wasm` (`[0..5]`: `ready_pct`, `starve_cnt`, `ipc_same_pct`, `ipc_rej_pct`, `compute_hit_pct`, `pressure_regime`, `[6]`: `total_exec_us`, `[7]`: `active_slots`).

---

## 3. Non-Negotiable Engineering Invariants

1. **`src/` and `stage1/` untouched**: `git diff -- src/ stage1/` = 0 bytes.
2. **Zero relaxation of any TCB**: `os/jot_os_desk.jots` passes all 4 independent verifiers (`jotverify`, `jotc_wasm --verify-wasm --caps 0 --zero-alloc`, Stage 1 `JOT-S1-CERT/1`, Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8`).
3. **`jotos` remains `--net-loopback-only` with zero `proc`**.
4. **Existing digests & tests 100% preserved**: `jot_os_browser.wasm` (`2166bcecb1a390e9`), `jot_os_opt.wasm` (`4438b2c11bdd7755`), and Suites 1–62 remain green.
5. **Cross-OS determinism & Dual-OS 0 warnings**: all 5 `.wasm` modules and `lib/manifest.json` are byte-for-byte identical on Windows (MSVC `/W4 /WX`) and Linux (GCC 13 `-Wall -Wextra -Werror`).

---

## 4. Verification Gate (Suite 63 & `review_phase_4_15`)

1. **Pure-`.jots` Kernel Certification & Cross-OS Determinism**: `os/jot_os_desk.jots` verified by all 4 verifiers; `build_os_web` outputs 5 `.wasm` modules with Win == Linux SHA-256 identity.
2. **Multitasking Scheduler & Capability IPC Security**: 4 concurrent app slots scheduled by `os_sched_pick`; authorized Capability IPC delivers real `Breakout → Synth` payload; `IPC_FORGE` refused with 0 PMM frame leaks; `IPC_REVOKE` immediately blocks subsequent sends.
3. **Cryptographic Persistent Memory Vault**: `VAULT_SEAL` produces exact FIPS 180-4 SHA-256 matching Node `crypto.createHash('sha256')`; `VAULT_VERIFY == 1` on intact payload and `== 0` on 1-bit tamper; round-trip restore recovers Brain MAP-Elites + Opt 3×8 Archive + Saved Verified Apps into fresh Wasm instances.
4. **Live App-Driven System 1 ↔ System 2 Optimization**: Live multitasking load feeds `jot_os_opt.wasm`; slow slot triggers `Desk[30]==1`; System 2 repair loop via `jotos` → `jotbridge` → mock CLI rejects faulty R1 and certifies + hot-swaps R2 into the target slot.
5. **Real Browser Verification (Headless Edge)**: `#desk` runs 3 concurrent ABI v2 apps (`Breakout` + `Synth` + `Calc`) simultaneously at 60 FPS (`0 dropped frames`, `0 console errors`), demonstrates live Capability IPC & Forged IPC audit, persists Vault across actual `page.reload()`, and verifies restored slots + SHA-256 Vault status.
