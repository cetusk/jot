# Phase 4.16C Specification — Wasm-Contained Fast & Safe `jot Browser` (Option 1 · GitHub Pages Ready)

## 1. Goal & Motivation
Provide a genuinely usable, fast, and mathematically safe browser directly inside `jot OS` (`/#desk`) while staying **100% static / Wasm-contained** for GitHub Pages deployment (zero backend proxy required, zero CDN, strict CSP `style-src 'self'`, `src/` and `stage1/` untouched).

## 2. Unique `jot OS` Architecture: Pure-`.jots` Zero-Trust Web Shield (`os/jot_browser_shield.jots`)
Every navigation and every fetched reader page passes through a standalone, formally verified Wasm module compiled from pure `.jots`:
- **Unit**: `os/jot_browser_shield.jots` → `jot_browser_shield.wasm` (`@cap.grant(none)`, `req proof.zero_alloc()`, verified by all 4 independent verifiers: `jotverify` SMT, `jotc_wasm` `JOT-WASM-CERT/1`, Stage 1 `JOT-S1-CERT/1`, Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8`).
- **Entrypoint**:
  ```jots
  @wave fn jot_browser_shield(
      Cmd:u64, Len:u64,
      In:region<u8,65536>,
      Out:region_mut<u8,65536>,
      Stats:region_mut<u64,16>
  ) -> u64
  ```
- **Commands**:
  - `Cmd = 0` (`CHECK_URL`): O(N) URL protocol & credential-phishing policy gate. Blocks `javascript:`, `data:`, `vbscript:`, `file:`, control characters, and `user:pass@host` authority phishing; classifies `jot://`, `/home/` VFS, and `http(s)://`.
  - `Cmd = 1` (`SANITIZE_HTML`): O(N) bounded, zero-alloc state-machine HTML sanitizer & structured reader extractor. Strips `<script>`, `<style>`, `<iframe>`, `<object>`, `<embed>`, `<noscript>`, `<svg>`, event handlers (`on*=`), `javascript:` links, and common ad/tracker patterns; emits clean structured Markdown-safe text (`##` headings, `- ` lists, decoded entities) with exact telemetry counters (`bytes_in`, `bytes_out`, `scripts_stripped`, `embeds_stripped`, `handlers_stripped`, `tags_seen`).
  - `Cmd = 2` (`EXTRACT_TITLE`): Extracts clean `<title>...</title>` text into `Out`.

## 3. Browser UI & Modes (`web/desk.js` + `web/style.css`)
- **Multi-Tab Interface**: Tab strip (`+` new tab, close tab, switch tab), Back `←`, Forward `→`, Reload `↻`, Home `⌂`, Bookmark `★` (persisted in SHA-256 Vault), Address/Search bar, and live **Shield Proof Pill** (`🛡 Verified · 0 scripts · <N> µs`).
- **3 Seamless Viewing Modes (100% GitHub Pages Compatible)**:
  1. **🛡 Shield Reader (Wasm Verified)**: Fetches CORS-friendly public web/knowledge endpoints (Wikipedia REST/Summary/Search API, Hacker News Firebase API, GitHub API/README, raw text/HTML/Markdown, local `/home` VFS `.html`/`.md`/`.txt`) and sanitizes HTML bytes through `jot_browser_shield.wasm`, rendering fast, ad-free, JS-free pages via CSP-safe DOM nodes.
  2. **🌐 Sandboxed Live Web**: Embedded `<iframe>` with strict `sandbox="allow-scripts allow-same-origin allow-forms allow-popups"` and `referrerpolicy="no-referrer"` for interactive web pages that permit framing (e.g. OpenStreetMap, Wikipedia, Archive.org, MDN, local `/home` HTML apps), with a 1-click fallback to **Shield Reader** or **Open External ↗** when a target sends `X-Frame-Options` / `frame-ancestors`.
  3. **⚡ Internal `jot://` Pages**:
     - `jot://home`: Instant start page with Speed Dial, Bookmarks, Quick Web Search, and `/home` local web files.
     - `jot://shield`: Interactive **Live Wasm Web Shield Lab** — paste any untrusted/XSS HTML (e.g. `<script>alert(1)</script><img onerror=pwn>`) and watch `jot_browser_shield.wasm` neutralize it in microseconds with live proof counters.
     - `jot://vfs/<path>`: Direct preview of local `/home` `.html`, `.md`, and `.txt` files (sanitized via Wasm Shield or live sandboxed HTML).

## 4. Verification Requirements
- All 4 independent verifiers PASS on `os/jot_browser_shield.jots` (Win & Linux) with cross-OS identical SHA-256.
- `scripts/build_os_web.{ps1,sh}` builds & verifies all **6** `.wasm` modules with bit-identical cross-OS SHA-256.
- Real Headless Edge E2E verifies: AI Stop/Abort + Edit/Resend + composer resize; `jot Browser` multi-tab navigation, `jot://home`, `jot://shield` XSS neutralization via real `jot_browser_shield.wasm`, `javascript:alert(1)` URL block, `jot://vfs` preview, live sandboxed iframe switch, 0 console/CSP errors.
- Dual-OS Suites 62 & 63 PASS, `src/` and `stage1/` 0 bytes modified, `scripts/check_hygiene.ps1` PASS.
