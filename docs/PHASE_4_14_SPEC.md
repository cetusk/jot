# Phase 4.14 Specification: Subscription AI (Zero-API-Key CLI & MCP) + Practical App ABI v2 & Verified VFS

## 1. Objective

Phase 4.13 established the **System 1** autonomous core: a pure-`.jots` hierarchical self-optimizing OS (`Macro Governor` × `3 Micro Autonomous Rewriters`) that continuously adapts under fixed L0 `@axiom` contracts and emits a structured **System 2 Escalation** signal when local structural evolution plateaus past a deadline.

Phase 4.14 delivers **System 2** and removes the two remaining ceilings of browser `jot OS`:

1. **API-Key-Free Subscription AI Integration (`tools/jotbridge.jots`)**
   - A 100% pure-`.jots`, zero-C++, zero-Node, cross-OS (`pe-exe`/`elf-exe`) opt-in local bridge & MCP server built by `jotbuild` and verified by `jotverify` + `jothybrid` + Stage 0 `jot verify`.
   - **Mode 1 — Loopback Subscription CLI Bridge (`--serve`)**:
     - Listens strictly on `127.0.0.1:<port>` with `Host` (`127.0.0.1` / `localhost`) and loopback `Origin` guards.
     - Exposes the exact Ollama-compatible loopback API (`GET /api/tags`, `POST /api/chat`, `POST /api/shutdown`) so `jotos --demo --ollama-port <bridge-port>` relays to it **without weakening `jotos`'s `--net-loopback-only` / zero-`proc` sandbox**.
     - Spawns **only** explicitly allowlisted local subscription CLIs (`claude`, `codex`, `gemini`; plus opt-in `--mock-exe <path>` for deterministic verification) via `cap.proc_spawn` (direct `CreateProcessA` / `fork+execve`, **zero shell**, **zero `.cmd`/`.bat`**) with read-only / tool-disabled flags:
       - `claude`: `claude -p --tools "" --no-session-persistence --output-format text`
       - `codex`: `codex exec -s read-only --ephemeral --skip-git-repo-check -`
       - `gemini`: `gemini -p "" -o text --approval-mode plan` (on Windows, direct `node.exe` + `%APPDATA%\npm\node_modules\@google\gemini-cli\bundle\gemini.js`)
     - Feeds prompt via stdin (`cap.proc_io`), enforces a strict per-call wall-clock deadline (`--timeout-ms`, default 120,000 ms), kills hung children, caps response bytes, and JSON-escapes output.
   - **Mode 2 — Zero-Trust MCP Server (`--mcp`)**:
     - Speaks standard **Model Context Protocol (JSON-RPC 2.0 over stdio)** (`initialize`, `notifications/initialized`, `tools/list`, `tools/call`) so authenticated subscription AI workspaces (Claude Code, Codex, Gemini CLI, Antigravity, T3 Code) can directly synthesize, verify, compile, and live-push verified `.jots` apps into `jot OS` with zero API keys:
       - `jot_app_abi`: returns complete ABI v1/v2 specifications and verified `lib/*.jots` VFS APIs.
       - `jot_verify`: runs pure-`.jots` `jotverify` on submitted `.jots` source and returns structured JSON diagnostics + SMT counterexamples.
       - `jot_compile_wasm`: runs `jotverify` + `jotc_wasm` + `JOT-WASM-CERT/1 --caps 0 --zero-alloc` and returns certificate metadata.
       - `jot_push_app`: runs the full verification/compilation pipeline and atomically writes `mcp_app.jots` + `mcp_app.json` strictly inside `--web-dir` (fixed basenames, no path traversal) so the live browser shell reloads and independently re-verifies the app in-browser before execution.

2. **Practical App ABI v2 + High-Level Verified Browser VFS (`lib/gfx2d.jots`, `lib/audio.jots`, `lib/ui.jots`)**
   - Expands the SHA-256-verified browser standard library VFS (`lib/manifest.json`, `jot.stdlib.vfs/1`) from 6 to **9 modules** (`audio`, `bytes`, `crypto`, `ecs`, `gfx2d`, `math`, `prng`, `sort`, `ui`), all `@cap.grant(none)` and `req proof.zero_alloc()`.
   - Adds auto-detected **Practical App ABI v2** in `web/worker.js` and `web/host.js` while keeping **100% backward compatibility with ABI v1 (`128×128`)**:
     - ABI v2 signature:
       ```
       @axiom spec(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64
       ```
     - `Fb`: `256×256` RGBA framebuffer (`65,536` `u32` ABGR pixels).
     - `State`: `8,192` `u64` (64 KiB) persistent cross-frame memory.
     - `Audio`: `1,024` `i32` Q15 mono PCM samples (`[-32767..32767]`, 735 samples/frame @ 44.1 kHz / 60 FPS), played smoothly via WebAudio when audio is enabled by the user.
     - `Ptr`: `(pressed << 32) | (y << 16) | x` in `[0..255]`.
     - `Keys`: 64-bit live keyboard bitmask (`0:Left/A, 1:Right/D, 2:Up/W, 3:Down/S, 4:Space, 5:Enter, 6:Z, 7:X, 8..17:Digits 0..9, 18:Backspace, 19:Escape`).
   - Ships **3 playable, zero-trust verified ABI v2 showcase apps** (`examples/app_os_breakout.jots`, `examples/app_os_synth.jots`, `examples/app_os_calc.jots`) bundled into the browser desktop as Practical App presets and few-shot references.

3. **System 2 Escalation Loop Wiring (`web/opt.js` ↔ `web/host.js` ↔ Subscription AI Bridge)**
   - Connects the Phase 4.13 `System 2 Escalation` banner directly to the Subscription AI counterexample repair loop: clicking **Escalate to Subscription AI** bundles the bottleneck subsystem's fixed L0 `@axiom` contract, current latency vs deadline, and local archive summary, synthesizes a new `.jots` micro-kernel via the zero-API-key bridge (or BYOK), verifies it through the identical **5-stage Zero-Trust Gate** (`jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` → Bit-Exact Oracle → Benchmark) with up to 5 repair rounds, and hot-swaps the proven kernel live into the running OS.

---

## 2. Non-Negotiable Engineering Invariants

1. **`src/` and `stage1/` untouched**: `git diff -- src/ stage1/` MUST remain empty (0 bytes modified). Stage 1 fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`) and Linux Peak RSS budgets (`<= 768 KiB / <= 1,800 KiB`) remain untouched.
2. **Zero relaxation of any TCB**: Every ABI v2 app and every System 2 AI-authored micro-kernel MUST pass `jotverify.wasm` (full SMT + bounds + termination + `zero_alloc`), `jotc_wasm.wasm`, and `JOT-WASM-CERT/1 --caps 0 --zero-alloc`.
3. **`jotos` remains `--net-loopback-only` with zero `proc`**: Process spawning is isolated exclusively in opt-in `tools/jotbridge.jots`.
4. **Cross-OS determinism**: `jotbridge` (`pe-exe`/`elf-exe`), all 4 `.wasm` modules, and `lib/manifest.json` (9 modules) are byte-for-byte identical between Windows and Linux.
5. **Dual-OS 0 warnings**: MSVC `/W4 /WX` and GCC 13 `-Wall -Wextra -Werror`.

---

## 3. Verified Library Modules (Browser VFS Expansion)

### 3.1 `lib/gfx2d.jots`
- `gfx_rgb(r, g, b) -> u32`: packs `0xFF000000 | (b<<16) | (g<<8) | r`.
- `gfx_clear(Fb, N, col) -> void`
- `gfx_pset(Fb, N, w, h, x, y, col) -> void`
- `gfx_rect(Fb, N, w, h, x0, y0, rw, rh, col) -> void`
- `gfx_rect_outline(Fb, N, w, h, x0, y0, rw, rh, col) -> void`
- `gfx_line(Fb, N, w, h, x0, y0, x1, y1, col) -> void`
- `gfx_circle(Fb, N, w, h, cx, cy, r, col) -> void`
- `gfx_glyph(Fb, N, w, h, x0, y0, ch, col, scale) -> void` (5×7 bitmap ROM covering `0-9`, `A-Z`, `:+-.!?/% `, ASCII-safe)
- `gfx_u64(Fb, N, w, h, x0, y0, val, col, scale) -> u64` (returns pixel width drawn)

### 3.2 `lib/audio.jots`
- `aud_osc_tri(phase:u64) -> i64` (`phase` in `0..65535`, output in `[-32767..32767]`)
- `aud_osc_saw(phase:u64) -> i64`
- `aud_osc_sqr(phase:u64, duty:u64) -> i64`
- `aud_osc_sine(phase:u64) -> i64` (integer parabolic sine, zero FP lib needed)
- `aud_env_adsr(t:u64, a:u64, d:u64, s:u64, r_start:u64, r_len:u64) -> u64` (`[0..65536]`)
- `aud_mix_sat(a:i64, b:i64) -> i64` (saturating Q15 sum)
- `aud_note_inc(midi:u64) -> u64` (phase increment per sample at 44,100 Hz for `phase` modulo 65,536, covering MIDI 36..96)
- `aud_write_sample(Audio:region_mut<i32,1024>, idx:u64, s:i64) -> void`

### 3.3 `lib/ui.jots`
- `ui_in_rect(px:u64, py:u64, x0:u64, y0:u64, rw:u64, rh:u64) -> u64`
- `ui_key_down(keys:u64, bit:u64) -> u64`
- `ui_key_edge(keys:u64, prev:u64, bit:u64) -> u64`
- `ui_button(Fb:region_mut<u32,N>, N:u64, w:u64, h:u64, x0:u64, y0:u64, rw:u64, rh:u64, px:u64, py:u64, down:u64, bg:u32, hi:u32, border:u32) -> u64`

---

## 4. Verification Gate (Suite 62 & `review_phase_4_14`)

1. **VFS 9-module integrity & ABI v2 showcase apps**:
   - `build_os_web` produces 4 `.wasm` + `lib/manifest.json` with 9 SHA-256-verified modules (cross-OS byte-identical).
   - `examples/app_os_breakout.jots`, `examples/app_os_synth.jots`, `examples/app_os_calc.jots` each pass `jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1 --caps 0 --zero-alloc` AND execute in-worker with live keyboard/mouse inputs producing non-zero `256×256` pixels + non-zero `Audio` PCM samples.
2. **Pure `.jots` Subscription AI Bridge (`tools/jotbridge.jots`)**:
   - Compiles via `jotbuild` (`pe-exe` & `elf-exe`, cross-OS byte-identical) and passes `jotverify` + `jothybrid` + Stage 0 `jot verify`.
   - `--serve` binds `127.0.0.1` only, enforces `Host`/`Origin` `403`, serves `GET /api/tags` with `cli:mock`, executes `POST /api/chat` via deterministic mock CLI (no API key, no shell) through `jotos --demo --ollama-port <bridge-port>`, and shuts down cleanly via `POST /api/shutdown`.
3. **Zero-Trust MCP Server (`jotbridge --mcp`)**:
   - Handles `initialize`, `tools/list`, `tools/call` (`jot_app_abi`, `jot_verify` pass + SMT counterexample rejection, `jot_compile_wasm` with `JOT-WASM-CERT/1`, and `jot_push_app` writing verified `mcp_app.json` + `mcp_app.jots` into `--web-dir`).
4. **System 2 Escalation End-to-End Repair**:
   - Real `web/host.js` + `web/opt.js` System 2 escalation loop against the live loopback `jotos` → `jotbridge` → mock CLI chain: round 1 intentionally submits a faulty micro-kernel → rejected by Gate 1/4 → round 2 repairs using counterexample → passes all 5 gates and hot-swaps into `jot_os_opt.wasm`.
5. **Real Browser Verification (Headless Edge)**:
   - ABI v2 Showcase Apps (`Breakout`, `Synth`, `Calc`) render live `256×256` frames, respond to keyboard events, 0 dropped frames, 0 console errors.
