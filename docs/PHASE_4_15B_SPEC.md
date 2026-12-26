# Phase 4.15B Specification: Everyday `jot OS` Desktop Environment

## 1. Objective

Phase 4.15A established the pure-`.jots` multitasking capability kernel (`os/jot_os_desk.jots`), revocable Capability IPC, FIPS 180-4 SHA-256 Persistent Vault, and live System 1/2 integration. However, its UI still presented an engineering dashboard rather than a familiar everyday operating system.

Phase 4.15B transforms `jot OS` (`/#desk`) into a **genuine, immediately recognizable, everyday-usable Desktop OS** where any user—even without knowing anything about `jot`—can work, write & run code, play games, listen to music, manage files, and use AI naturally:

1. **Familiar Fullscreen Desktop Environment (`web/os_desktop.js`, `web/index.html`, `web/style.css`)**
   - **Top OS Menu Bar**: `◈ jot OS` launcher menu, active window title, `Ctrl+K` Quick Launch, live System 1 Intelligence badge, SHA-256 Vault status badge, Audio Mute/Unmute toggle, Subscription AI status pill, and real-time clock.
   - **Desktop Canvas & Icons**: Full-viewport desktop surface with clickable app icons (`Files`, `Notes`, `Code Studio`, `Terminal`, `Music Player`, `Breakout`, `Wave Synth`, `Calculator`, `AI App Creator`, `System Monitor`, plus any user/AI-installed apps).
   - **True Window Manager**: Free-floating, draggable, resizable, Z-ordered overlapping windows with Minimize-to-Dock, Maximize/Restore, Close, focus routing (keyboard & pointer), and a plain-language **`🔒 Verified`** proof badge in every Wasm app titlebar.
   - **Floating Bottom Dock**: Pinned OS apps, live running dots, minimized window restore, and newly installed AI/user apps.

2. **Everyday Built-in OS Applications + Persistent Signed VFS (`/home/...`)**
   - **Files**: Browse, create, rename, delete, and open files/folders in `/home/Documents`, `/home/Projects`, `/home/Apps` (persisted inside the SHA-256-sealed `jot.os.vault/1` snapshot and verified by `jot_os_desk.wasm` on reload).
   - **Notes**: Clean text & Markdown editor with live preview and `Ctrl+S` Vault persistence.
   - **Code Studio**: In-OS `.jots` IDE — edit `/home/Projects/*.jots`, verify with `jotverify.wasm`, compile with `jotc_wasm.wasm` + `JOT-WASM-CERT/1`, run immediately as a floating verified OS window, or **Install to Desktop & Dock**.
   - **Terminal**: Real interactive shell (`help`, `ls`, `cd`, `pwd`, `cat`, `touch`, `mkdir`, `rm`, `ps`, `ipc`, `verify`, `run`, `vault`, `neofetch`, `clear`) wired directly to the VFS, `jotverify.wasm`, `jotc_wasm.wasm`, and `jot_os_desk.wasm`.
   - **Music Player (`examples/app_os_music.jots`)**: Pure-`.jots` ABI v2 verified Wasm music player & live visualizer (`256×256` + 44.1 kHz WebAudio PCM using `lib/audio.jots`, `lib/gfx2d.jots`, `lib/ui.jots`) with 3 built-in polyphonic/arpeggiated tracks ("Starlight", "Neon Pulse", "Ambient Drift"), waveform & tempo controls, and **true background audio playback** while working in other windows!
   - **Games & Utilities**: `Breakout`, `Wave Synth`, `Calculator` running as free-floating certified Wasm windows scheduled by `jot_os_desk.wasm`.
   - **AI App Creator**: Plain-language app builder powered by zero-API-key Subscription CLI (`jotbridge`) or BYOK with 5-round counterexample repair and 1-click Desktop Icon installation.
   - **System Monitor**: Task Manager / Activity Monitor cleanly housing the microkernel process table, Capability IPC patchbay, live Forged IPC & 1-bit Vault Tamper security demos, System 1/2 controls, and pure-`.jots` kernel audit log.

3. **Non-Negotiable Invariants**
   - `src/` and `stage1/`: **0 bytes changed**.
   - `examples/app_os_music.jots` passes **all 4 independent verifiers** (`jotverify`, `jotc_wasm --verify-wasm --caps 0 --zero-alloc`, Stage 1 `jotc --verify`, Stage 0 `jot verify --no-cache`).
   - All 63 existing suites (`Suites 1..63`) remain 100% green (`/` keeps Creative Brain tab compatible with Suites 59–62; `/#desk` opens the full Desktop OS, and `run_os_demo.{ps1,sh}` points directly to `/#desk`).
   - Dual-OS 0 warnings (MSVC `/W4 /WX` & GCC 13 `-Wall -Wextra -Werror`) and cross-OS SHA-256 byte identity across all 5 `.wasm` modules and `lib/manifest.json`.
