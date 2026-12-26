# Phase 4.16A Specification: Natural AI Assistant, Linux-Style AI App Package Manager, and Micro-Animated `jot OS`

## Positioning & Architectural Goal
- `jot OS` is an applied showcase of the `jot` language (`L0 @axiom` -> `L3 @silicon` -> zero-LLVM WebAssembly + `JOT-WASM-CERT/1` + CDCL SAT/SMT `jotverify.wasm`).
- **GitHub Pages–ready self-contained Wasm OS**: Everything needed to boot and operate `jot OS` remains a zero-CDN, zero-npm static bundle (`~1 MB`), while seamlessly attaching to local Subscription AI CLIs (`jotbridge`) when run locally, or Browser Built-in AI / BYOK session keys when hosted on static Pages.
- **Language Feedback Loop**: Every friction point encountered while building practical OS capabilities (e.g., HD framebuffer memory ceilings, multi-voice stereo audio, syntax ergonomics for AI generation) is logged as structured feedback for core `jot` language evolution.

## Scope of Phase 4.16A

### 1. Fix Claude CLI Tool-XML Bleed in `tools/jotbridge.jots`
- Root cause: `claude -p --tools ""` still retains Claude Code's built-in coding-agent system prompt, causing Claude to print raw `<invoke name="Grep">...` XML blocks during normal chat.
- Fix: Append `--system-prompt` with a clean plain-assistant prompt for `cli:claude` in `tools/bridge/jb_util.jots` / `tools/jotbridge.jots` (and also `--disable-slash-commands`), while preserving full `jotverify`, `jotbuild`, `jothybrid`, and Windows/Linux cross-OS SHA-256 identity.
- Invariants: `src/` and `stage1/` remain **0 bytes modified**.

### 2. Natural Multi-Turn AI Assistant Chat UI (`web/desk.js`, `web/style.css`, `web/host.js`)
- Replace the raw `<pre>` output box in AI Hub with a real **multi-turn conversational UI**:
  - User & Assistant chat bubbles with safe DOM Markdown rendering (headings, bold, inline code, fenced code blocks, bullet lists — zero unsafe `innerHTML`).
  - Live animated typing dots + elapsed timer while waiting for AI; `Enter` to send (`Shift+Enter` for newline); `New Chat` reset.
  - **Automatic Live OS Context**: Each chat turn includes a compact summary of the current `jot OS` state (installed apps, active apps, control hints extracted from installed app sources, `/home` files, and hardware summary) so users can naturally ask *"今あるテトリスのゲームの操作方法を教えて"* and receive an accurate, human-friendly answer.
  - **Busy-state protection**: While an AI request is in flight, detected local AI cards display `● BUSY` instead of falsely flipping to `○ Offline`.
  - **Static GitHub Pages BYOK support**: Allow entering optional `sessionStorage`-only API keys (Gemini / OpenAI / Anthropic) directly inside AI Hub's `AI Engines` tab so static Pages visitors can also converse and build apps without a local bridge.

### 3. Linux-Style Minimal Base + AI Package & App Manager
- Keep the default desktop minimal (core OS tools on the left rail: `Files`, `Notes`, `Terminal`, `AI`, `Apps`, `Monitor`, `Devices`).
- Add an **Apps & Packages** view (inside AI Hub tab `📦 Packages` and accessible from the left rail) where users can:
  - Install / Launch / Uninstall verified catalog apps (`Music Player`, `Breakout`, `Wave Synth`, `Calculator`) on demand, just like a Linux package manager.
  - Manage AI-synthesized apps (`Launch`, `⚡ Upgrade with AI`, `Uninstall`), persisted in the FIPS 180-4 SHA-256 Vault.
  - Build & install any new app directly from the AI Chat (with live inline round-by-round SMT verification cards inside the conversation stream!).

### 4. GPU-Composited UI Micro-Animations (`web/style.css`)
- Add subtle, crisp `transform`/`opacity` animations (`120–180 ms`, 0 dropped frames, `@media (prefers-reduced-motion: reduce)` compliant):
  - Window open pop-in, smooth close fade, focus glow transition.
  - Left command rail hover lift, active indicator, click feedback, and new-app install highlight pulse.
  - Context menu, Start menu, and Volume popover scale-fade entrance.
  - Chat bubble slide-in & typing dots animation.

## Verification Gates
1. `jotverify` + `jotbuild` + `jothybrid` on upgraded `tools/jotbridge.jots`, plus Windows & Linux cross-OS SHA-256 exact match and Suites 59, 60, 62, 63 PASS.
2. Real Headless Edge E2E:
   - Natural Japanese Q&A via `cli:claude` (`sonnet` + `low`) about an installed app's controls returns a clean human answer with **0 `<invoke>` XML tags** and **0 console errors**.
   - Package Manager installs/launches/uninstalls an app cleanly and persists state across SHA-256 Vault.
   - `0 dropped frames`, `src/` and `stage1/` untouched, `scripts/check_hygiene.ps1` PASS.
