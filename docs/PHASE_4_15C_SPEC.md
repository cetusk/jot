# Phase 4.15C Specification: Original `jot OS` Identity, Rich OS Interactions, AI Auto-Discovery & Interface Detection

## 1. Objective

Phase 4.15C elevates the everyday browser OS (`/#desk`) from an initial desktop prototype into a **distinctive, original, deeply interactive OS** aligned with `jot`'s core philosophy:

1. **Original `jot OS` Design Language (Not a macOS Clone)**
   - Replaces macOS-style top menu bar + traffic lights + bottom dock with an original **Command-Rail + Status-Strip** architecture:
     - **Left Vertical Command Rail (`54px`)**: tactile geometric app launcher, active workspace badges, and quick system shortcuts.
     - **Bottom Status & Control Strip (`36px`)**: Start/Launcher trigger (`◈ JOT`), active window chips, `Ctrl+K` Quick Command, live **Master Volume slider & mute popover**, **AI Hub status**, **Devices & I/O indicator**, **SHA-256 Vault lock**, and clock.
     - **Geometric Window Chrome**: chamfered dark-obsidian surfaces with warm amber / bioluminescent teal accents, crisp right-aligned window controls (`−` minimize, `◧` snap, `▢` maximize, `×` close), and selectable OS visual themes (`Obsidian`, `Slate`, `Ember`, `Deep Sea`).
   - **Intent-First, Zero-Jargon UX**: `.jots` is an AI-native protocol, not a human-facing programming language—so `.jots` code editing is removed from the primary desktop surface (kept strictly as an optional "Inspect Blueprint" view inside System Monitor). Everyday users interact through plain-language apps, AI intent, and familiar OS controls.

2. **Rich Everyday OS Interactions**
   - **Right-Click Context Menus**:
     - Desktop context menu (`New Note`, `New Folder`, `Open Terminal`, `AI Hub`, `Arrange Grid`, `Cascade Windows`, `Theme Switcher`, `Save Workspace`, `Resource Monitor`, `Devices & Interfaces`).
     - File row context menu (`Open`, `Rename`, `Duplicate`, `Download to Local PC`, `Delete`).
     - Window titlebar context menu (`Snap Left`, `Snap Right`, `Maximize`, `Minimize`, `Optimize with AI`, `Close`).
   - **Master Volume Mixer (`GainNode`)**: live `0%..100%` volume slider, mute toggle, live audio peak meter bar, and background Music Player audio mixing.
   - **Graphical Resource Monitor**: real-time scrolling Canvas charts for frame time / CPU load, per-task execution time (µs), 64-frame PMM block map, live Capability IPC stats, and 1-click Forged IPC & 1-Bit Vault Tamper security audits.
   - **Rich Interactive Terminal**: Up/Down history, Tab autocomplete, `>` output redirection, `|` pipe filtering (`grep`), and 30+ commands (`ls`, `cd`, `pwd`, `cat`, `head`, `tail`, `grep`, `wc`, `cp`, `mv`, `mkdir`, `touch`, `rm`, `tree`, `find`, `echo`, `ps`, `top`, `kill`, `open`, `close`, `vol`, `theme`, `arrange`, `ai status/scan/ask`, `devices`, `local`, `ipc`, `vault`, `neofetch`, `uname`, `date`, `uptime`, `history`, `clear`, `help`).
   - **Browser ↔ Local PC Integration**: Drag-and-drop local files onto the OS Desktop or Files window, Import Local File picker, Download any `/home/...` file or signed Vault JSON to the local PC, Clipboard copy/paste sync, and loopback host bridge status.
   - **AI Auto-Discovery Hub (`🤖 AI Hub`)**: actively probes and lists available local Subscription CLIs (`claude`, `codex`, `gemini` via `jotbridge`, zero API key), local Ollama, browser-native AI APIs, and optional cloud BYOK providers, with live ping test, 1-click active AI switching, inline AI Chat, and plain-language App Creator.
   - **Hardware & Interface Recognition (`🔌 Devices & I/O`)**: live detection of CPU cores, memory, WebGL2 GPU renderer/vendor, display resolution & measured refresh rate, WebAudio state & sample rate, keyboard/pointer/Gamepad API, local loopback bridge latency, Storage quota, Clipboard API, and File System Access API.

## 2. Engineering Invariants

- `src/` and `stage1/`: **0 bytes changed**.
- All 5 `.wasm` modules and `lib/manifest.json`: unchanged, cross-OS SHA-256 identical.
- Dual-OS 0 warnings (MSVC `/W4 /WX` & GCC 13 `-Wall -Wextra -Werror`) and all Suites 59–63 PASS.
- Zero CDN, zero npm, strict CSP preserved.
