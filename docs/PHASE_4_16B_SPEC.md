# Phase 4.16B Specification: HD 640×360 3D Game ABI v3, Gamepad HID & Audio Output Switching

## Objective
Demonstrate that a ~1 MB GitHub Pages–ready Wasm OS built in `jot` can run crisp **16:9 HD (`640×360`) 60 FPS 3D-projected games** with full real-world peripheral integration (**Gamepad controllers** and **Audio Output / Headphone device selection**), all under zero-trust formal verification (`jotverify` SMT + `JOT-WASM-CERT/1` + `JOT-S1-CERT/1` + `JOT-CERT/6` + `JOT-HYBRID/8`).

## Scope

### 1. HD Widescreen App ABI v3 (`640×360`, 16:9, 60 FPS)
- Export signature (zero-alloc, zero-cap):
  `@axiom spec(Fb:region_mut<u32,230400>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64`
- `web/worker.js` auto-detects `region.Fb.bytes == 640 * 360 * 4` (`921,600 B`) as ABI v3 and downsamples 640×360 -> 128×128 for the 6-frame sensory probe.
- `Ptr` packs `(pressed << 32) | ((y & 1023) << 16) | (x & 1023)`.
- `Keys` unifies Keyboard (`bits 0..19`) and Hardware Gamepad HID (`D-pad / Left Stick / A / B / X / Y / L1 / R1 / Start` OR'd into `bits 0..7` + `bit 20` Gamepad-connected indicator). `ParamA` / `ParamB` deliver analog stick X/Y (`0..255`, `128 = center`) when a Gamepad is active.

### 2. Real Hardware I/O (`web/os_sys.js`, `web/index.html`, `web/desk.js`)
- **Gamepad HID**: 60 Hz `navigator.getGamepads()` polling + `gamepadconnected` / `gamepaddisconnected` hot-plug notifications + live controller readout in `Devices & I/O` and bottom status strip.
- **Audio Output / Earphone Switching**: `navigator.mediaDevices.enumerateDevices()` (`audiooutput`) + `AudioContext.setSinkId()` selector right inside the Volume Mixer popover and `Devices & I/O`.

### 3. Pure-`.jots` HD 3D Arcade Showcase (`examples/app_os_starfighter.jots`)
- Native `640×360` 16:9 3D perspective starfighter shooter:
  - Deep-space gradient sky, perspective synthwave horizon grid, 3D parallax starfield, banking shaded starfighter with twin afterburners, 3D approaching enemy drones, twin laser fire, explosion particles, shield bar, wave/score HUD, and 44.1 kHz synth sound effects.
  - Passes all 4 independent verifiers (`jotverify`, `jotc_wasm --verify-wasm`, Stage 1 `jotc --verify`, Stage 0 `jot verify --no-cache`) with `@cap.grant(none)` and `req proof.zero_alloc()`.
- Bundled in `scripts/build_os_web.{ps1,sh}` (`apps/app_os_starfighter.jots`) and offered in `jot OS` `📦 Apps & Packages` catalog.

## Core `jot` Language Feedback Log (from Building HD ABI v3)
1. **Parameterized / SIMD `lib/gfx2d.jots` row fills**: Current `gfx_clear` caps `max_steps = 65536` (256×256) and `gfx_rect` clamps width/height at `512`. Extending `lib/gfx2d.jots` (or adding an `@intrinsic` / Wasm `memory.fill` lowering for constant-color row fills) would accelerate HD 640×360+ games by 4–8× and shrink app source size.
2. **Higher-level signed fixed-point / `f32` vector math helpers in `lib/gfx3d.jots`**: Authoring 3D perspective projection, triangle rasterization, and alpha blending in strict 3-address SSA benefits strongly from a dedicated verified `lib/gfx3d.jots` module (next language-level stdlib candidate).
3. **Stereo / Multi-channel Audio ABI**: Current `Audio:region_mut<i32,1024>` fits 735 mono samples/frame (44.1 kHz); widening to `region_mut<i32,2048>` (interleaved L/R 1470 samples) will enable true spatial stereo audio for headphones in future ABI revisions.
