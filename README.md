<p align="center">
  <img src="docs/assets/jot-banner.svg" alt="jot" width="100%">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="CHANGELOG.md">Changelog</a> · <a href="https://cetusk.github.io/jot/">Live jot OS (GitHub Pages)</a>
</p>

# jot

**jot** is a **4-layer synthesis language and self-hosted native toolchain designed for AI (LLMs and program-synthesis agents)** to generate, optimize, and repair low-level code safely. It separates hardware-agnostic contracts (`L0 @axiom`) from replaceable lowering layers (`L1 @topology` → `L2 @wave` → `L3 @silicon`), and audits emitted machine code with independent Minimal Trusted Computing Bases (TCBs).

Without relying on LLVM or external linkers, `jot` emits directly to **x86-64 AVX2 / AVX-512F**, **ARM64 NEON**, **RISC-V 64 (`RV64GC` + `RVV 1.0`)**, **NVIDIA PTX**, **Vulkan SPIR-V 1.3**, and **WebAssembly 1.0**. Rather than replacing mature general-purpose ecosystems such as C, C++, Rust, Fortran, GCC, or Clang, `jot` explores a different point in the design space: intentionally narrowing language syntax and IR to combine **AI-friendly canonical representation**, **independent raw machine-code verification**, and a **lightweight self-hosted toolchain**.

---

## Design Philosophy

<p align="center">
  <img src="docs/assets/readme-architecture.svg" alt="jot 4-layer synthesis pipeline and independent Minimal TCB architecture" width="100%">
</p>

1. **Structured for AI Generation and Counterexample-Guided Repair**
   - `jot` uses a canonical 3-address SSA syntax (`.jots`, bijective with its binary graph IR `.jotb`) with no syntactic sugar, implicit conversions, or operator precedence ambiguity. Types, memory bounds (`proof.bounds`), and loop termination (`proof.terminates`) are stated locally, reducing implicit context and syntactic drift when LLMs synthesize or edit code.
   - Single-unit verification and compilation finish in tens of milliseconds and emit structured JSON diagnostics (line numbers, violated contracts, and SMT counterexamples), enabling tight generate → verify → repair loops.
   - Human auditing uses a read-only one-way projector (`jot view` / `jot view --explain`) that never alters source semantics.
2. **Pure Contracts vs. Disposable Lowering (`L0 @axiom` vs. `L1..L3`)**
   - `L0 @axiom` specifies hardware-independent mathematical contracts, floating-point mode (`strict_ieee` or `bounded_reassoc`), region disjointness, zero-allocation (`proof.zero_alloc`), static WCET bounds (`proof.wcet_cycles`), and capability grants (`@cap.grant`).
   - Memory layout (`L1 @topology`), SSA execution graphs (`L2 @wave`), and ISA lowering (`L3 @silicon`) are isolated as replaceable layers that can be stripped and re-synthesized as hardware evolves.
3. **Untrusted Generators Behind Independent Minimal TCBs**
   - Both the compiler and any AI synthesizer are treated as untrusted candidate generators. Output is rejected unless it independently passes IR/bounds/CDCL SAT-SMT verification (`jotverify`), 3-tier hybrid machine-code verification (`jothybrid` / `JOT-HYBRID/8`), and per-target raw binary verifiers (`JOT-CERT/6`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`, `JOT-WASM-CERT/1`).
4. **Explicit Capabilities and Static Resource Bounds**
   - OS and I/O authority is granted explicitly via `@cap.grant(...)` through sealed gates. Pure units (`@cap.grant(none)`) cannot execute syscalls or arbitrary indirect branches.
   - Hard real-time kernels statically prove `proof.zero_alloc()` and `proof.wcet_cycles(N)` directly on emitted machine code.
5. **Lightweight Self-Hosting and Cross-OS Determinism**
   - Starting from a minimal C++ genesis seed (`src/jot_genesis_main.cpp`), the pure-`.jots` self-hosted compiler (`stage1/jotc.jots`) reaches a 3-stage fixed point (`SHA-256(jotc2) == SHA-256(jotc3)`) that is bit-identical between Windows and Linux.

---

## Measured Results

> **Measurement Environments (Important Context)**
> Benchmarks in this repository were measured across **two distinct environments**:
> 1. **Local PC (Bare-Metal)**: **Intel Core i7-12700K** (8 physical Golden Cove P-cores / 20 threads, AVX2+FMA3), **NVIDIA GeForce RTX 4070 Ti SUPER** (`sm_89`, 66 SMs, 16 GB GDDR6X, CUDA 13.3, Vulkan 1.4.341), and earlier **NVIDIA GeForce RTX 3070 Ti** (`sm_86`, 608 GB/s GDDR6X) on Windows 11 & WSL2 Linux.
> 2. **Google Colab (Shared Cloud VMs)**: **AMD EPYC 7B12** (8 vCPU, Ubuntu 24.04), **Intel Xeon @ 2.20 GHz**, and **NVIDIA Tesla T4** (`sm_75`, 70 W, 320 GB/s).
>
> Because **Google Colab runs on shared, virtualized cloud vCPUs and a 70 W T4**, its absolute throughput and latency are substantially lower than dedicated bare-metal hardware. Cross-compiler and reference-library comparisons (GCC 13, Clang 18, Rust 1.75, OpenBLAS, FFTW3, PyTorch) are always executed on the **exact same Colab instance** for reproducible relative comparison, while bare-metal ceilings are reported separately under Local PC below.

<p align="center">
  <img src="docs/assets/readme-metrics.svg" alt="jot measured engineering snapshot" width="100%">
</p>

### 1. Local PC Benchmarks (Bare-Metal: Core i7-12700K + RTX 4070 Ti SUPER / RTX 3070 Ti)

| Workload / App | Conditions | `jot` Measured | Notes |
| :--- | :--- | ---: | :--- |
| **SGEMM `512³` / `1024³` / `2048³`** | i7-12700K (8 physical P-cores) | **950.4 / 937.4 / 847.4 GF/s** | 1 P-core: `133–134 GF/s` · 6,144 B verified DLL (`7.50–7.68×` scaling) |
| **GPU Tensor Core BF16 GEMM `2048³` / `1024³` (PTX)** | RTX 4070 Ti SUPER (`sm_89`) | **35.54 / 29.96 TFLOP/s** (`483.3 / 71.7 µs`) | Zero-LLVM `mma.sync.aligned.m16n8k16` · register-forwarded · `max\|gpu-ref\|=0` (`JOT-PTX-CERT/1`) |
| **GPU FP32 GEMM `1024³` / FlashAttn `1024²×64`** | RTX 4070 Ti SUPER (`sm_89`) | **8,456 GF/s** / **1,440 GF/s** | RTX 3070 Ti (`sm_86`): `4,145 GF/s` / `620 GF/s` · 1-way bank-conflict-free |
| **GPU Reduce `16M` / Broad-Phase Physics (PTX)** | RTX 4070 Ti SUPER (`sm_89`) | **601 GB/s** / **330.0 Gpair/s** | RTX 3070 Ti (`sm_86`): `556 GB/s` / `182.6 Gpair/s` · `GpuRtBridge` bit-exact |
| **Vulkan 1.3 SPIR-V Compute (`vulkan-1.dll`)** | RTX 4070 Ti SUPER (Vulkan `1.4.341`) | **0.295 ms** (pathtracer) / **0.116 ms** (shared reduce) | Zero Vulkan SDK · `JOT-SPIRV-CERT/1` gated · `0` diff vs CUDA `sm_89` & CPU emu |
| **3D Real-Time Physics (`app_realtime_physics_sim`)** | i7-12700K · 4,096 bodies (35 KB) | **298.9 µs/frame** (**3,345 FPS**) | Zero-libc · bit-identical across thread counts & Win/Linux |
| **HTTP/1.1 + JSON Server (`cli_http_json_server`)** | Local Linux / Win (48 KB `elf-exe`) | **21,660 req/s** (Linux) / **4,270** (Win) | Zero-libc · same binary measures `6,901 req/s` on Colab 8-vCPU |
| **DEFLATE Inflate (`cli_zpack`)** | Local Win / Linux · 1 MiB | **360 MB/s** (Win) / **353 MB/s** (Linux) | Comparable to C `zlib` · zero-libc (Stage 0 & Stage 1 verified) |
| **3D Rasterizer (`app_3d_viewer`)** | Local · Z-Buffer + Blinn-Phong (63 KB) | **493 FPS** (`scene`) / **1,006 FPS** (`torus`) | Built-in HTTP interactive viewer: `142 FPS` |
| **Multi-Core Monte Carlo (`cli_parallel_mc`)** | i7-12700K 20T · 20M samples (38 KB) | **14.38×** (Win) / **13.74×** (Linux) | Bit-identical digest across all thread counts |
| **Live Binary Morphing (`jot morph`)** | Local · `StreamFilter` 1% selectivity | **21.8 GB/s** (`1.84×` vs static) | Background re-synthesis + TCB + atomic hot-swap (`5.9–11.3 ms`) |

### 2. Google Colab Benchmarks (Shared Cloud: EPYC 7B12 / Xeon 2.20 GHz / Tesla T4)

All `jot` numbers below come from pure-`.jots` outputs verified by independent Minimal TCBs, compared against reference toolchains/libraries on the **same Colab instance**. Floating-point kernels using `bounded_reassoc` carry Higham error-bound proofs; full methodology and both strict IEEE-754 and `-ffast-math` reference runs are documented in [docs/SELF_HOSTING_BENCHMARK_REPORT.md](docs/SELF_HOSTING_BENCHMARK_REPORT.md).

| Workload / Kernel | Colab Instance | `jot` Measured | Reference (Same Colab Host) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **SGEMM `256³` / `512³` (1T)** | Colab AMD EPYC 7B12 | **88.4 / 87.0 GF/s** | OpenBLAS 1T: `86.3 / 87.7 GF/s` | 99.2% of hand-tuned OpenBLAS ASM at `512³` |
| **FFT Radix-4 `N=65536` (1T)** | Colab AMD EPYC 7B12 | **229.0 µs** | FFTW3f: `200.5 µs` / Clang `-Ofast`: `664 µs` | 87.6% of specialized codelet-based FFTW3f |
| **FlashAttention `64×512×64` (1T)** | Colab AMD EPYC 7B12 | **237.2 µs** | Clang `-Ofast`: `571.7 µs` / PyTorch SDPA: `134.1 µs` | 0 B extra heap · 4-query K/V reuse |
| **Q8_0 GEMV `2048²` (1T)** | Colab AMD EPYC 7B12 | **222.1 µs** | Clang: `244.5 µs` / Rust: `280.8 µs` | Quantized inference kernel in pure `.jots` |
| **Hard Real-Time 4 kHz (`250 µs`)** | Colab Intel Xeon 2.20 GHz | **0 / 1,000 misses** (`p50 8.73 µs`) | — | PID + Rigid Body + Audio Biquad with static WCET |
| **GPU Reduce `16M` (PTX)** | Colab NVIDIA Tesla T4 (70 W) | **288 GB/s** (`233.3 µs`) | **90.0%** of 320 GB/s peak bandwidth | Zero CUDA SDK / `nvcc` · `JOT-PTX-CERT/1` |
| **GPU GEMM `2048³` FP32 (PTX)** | Colab NVIDIA Tesla T4 (70 W) | **2,095 GF/s** (`8.20 ms`) | cuBLAS Tensor Core paths are faster | `64×64×16` register tile · 1-way bank-conflict-free |
| **12 Kernels `.so` Build** | Colab AMD EPYC 7B12 | **21 ms** (incl. TCB proof) | Clang 18: `144 ms` / GCC 13: `206 ms` / Rust: `697 ms` | Self-host (`stage1/jotc`, 9 mods): `~80–160 ms` |
| **Compiler Peak RSS (Linux)** | Colab Ubuntu 24.04 | **384–616 KiB** (1 kernel) / **1,608 KiB** (self-host) | GCC: `40.1 MiB` / Clang: `100.6 MiB` / Rust: `133.3 MiB` | `/usr/bin/time -f '%M'` (incl. `JOT-S1-CERT/1`) |

> **On Toolchain Comparisons**
> GCC, Clang, and Rust are full-featured general-purpose compilers supporting complete ISO language ecosystems, rich diagnostics, debug info, and full linking. `jot` intentionally restricts its language and IR scope to keep compilation latency, memory footprint, and TCB audit surface small.

### 3. Real-World Case Study: Full Native AI DAW ([Glaux](https://github.com/cetusk/Glaux)) in Pure `jot`

To stress-test `jot` beyond single compute kernels, **Glaux v0.3.3** (~194k LOC Rust + ~47k LOC Svelte/TypeScript/Tauri) was rewritten end-to-end in pure `.jots` (**~394k LOC / 462 files / 29 verified units**, zero Rust/Node/WebView runtime dependencies)—covering 10 synths, 38 effects, audio codecs (WAV/FLAC/OGG/MP3/AAC/SF2/SFZ/MIDI), 3 neural networks (Basic Pitch, SwiftF0, Beat This!), a 124-tool MCP server, and a 4K 60 fps native GUI with a pure-`jot` Japanese TrueType renderer.

<p align="center">
  <img src="docs/assets/jot-case-study-glaux.svg" alt="Glaux AI DAW ported to pure jot vs original Rust + Svelte/Tauri" width="100%">
</p>

- **Build speed & footprint (same 16-thread Windows host)**: **27.0 MiB** peak build disk vs. **2.56 GiB** + 67 MB `node_modules` (**~97× smaller**); **18.4 MiB** shipped (incl. 9.3 MiB ML weights, no WebView) vs. **80.7 MiB** (`139.7 MiB` with `glaux-mcp.exe`); **3.06 s** clean build + `jotverify` (**19.25 s** including whole-unit `jothybrid` machine-code proofs on all 29 units) vs. **594.9 s**.
- **Verification & resilience**: **29 / 29** units `jotverify` (0 deferred) + `jothybrid` `VERIFIED` and SHA-256 bit-identical on rebuild; **0 crashes** across 2,300 fuzzed audio files and 24,090 malformed JSON-RPC requests; **178 / 178** forced audio/view process kills auto-recovered.
- **Honest trade-offs**: Scalar DSP runs **2.1–3.6× slower** than LLVM-optimized Rust (still 7.6–19.2× real-time; manual SIMD Reverb is 4.1× faster, and single-thread pure-`jot` ML matches or beats all-core `tract`). Excludes CLAP/VST3 plugin hosting; OS window/audio/IME use Win32 FFI (explicitly outside the TCB).

### 4. Self-Hosting, Quality Gate, and Verified System Components

| Item | Status | Notes |
| :--- | :--- | :--- |
| **3-Stage Self-Hosting Fixed Point** | `SHA-256(jotc2) == SHA-256(jotc3)` | Bit-identical across Windows (`pe-exe`) and Linux (`elf-exe` static PIE) |
| **Pure-`.jots` Toolchain** | **22 programs** (`stage1/jotc` + 21 `tools/`) | Zero libc / external linker; all 6 backends (`x86-64`, `ARM64`, `RV64+RVV`, `PTX`, `SPIR-V 1.3`, `Wasm 1.0`) + `jotlink`/`jotopt`/`jotmigrate`/`jotdesugar`/`jotprobe` built after discarding C++ |
| **Standard Library (`lib/`)** | **32 modules** (`@import` pure `.jots`, `@import "std/..."`) | Math (`1 ULP`), **128-bit Eisel-Lemire `strconv` (`0 ULP`)**, **Linear Algebra (`linalg`)**, **FFT (`fft`)**, **Bounded String Builder (`strbuf`)**, Crypto (SHA-256/ChaCha20-Poly1305), **TLS 1.3 + X.509 v3 PKI + HTTPS Client + Bare-Metal Net (`net_baremetal`)**, **Thompson NFA Regex (`regex`)**, **CSV/TOML (`csv_toml`)**, **UTF-8 (`RFC 3629`)**, **B-Tree**, **Vector Font (`vfont`)**, **Bounded-Tick**, **Zero-JS Text2D**, DEFLATE, PNG, JSON, HTTP, ECS, 2D/Audio/UI |
| **Verification Suites** | **119 / 119 suites** · **0 warnings** | MSVC (`/W4 /WX`) & GCC 13/14 (`-Wall -Wextra -Werror`); **14-suite zero-C++ `jottest`** (76 checks); `--review` 3,607 Win / 3,604 Linux checks |

- **Sandboxing, Explainability, and Deterministic Replay**: `jot run --sandbox <dir>`, `jot run --record / --replay` (`JOT-TRACE/1`), `jot view --explain [--json]`, and `.jotmap` (PC → `file:line` fault attribution).
- **Host-Native Default Builds, Automatic AVX-512F Widening & Local Specialization (`jot build` / `jot probe` / `jot specialize`)**: Six canonical `@silicon[...]` targets (`avx2_generic`, `avx2_golden_cove`, `avx2_zen4`, `avx512_generic`, `avx512_spr`, `avx512_zen5`) drive `unroll(auto)`, `code.dsb_align(auto)`, and phased 512-bit AVX-512F EVEX FP lowering (`v<16,f32>`, `v<8,f64>`, `JOT-EVEX512F/1`; EVEX remains hard-rejected on all `avx2_*` targets). Local native `jot build` auto-probes the host CPU by default, pins `JOT-AXIOM/1`, automatically widens eligible 256-bit SIMD loops to 512-bit AVX-512F (elementwise under both `strict_ieee` and `bounded_reassoc`; reductions under `bounded_reassoc` only), and independently re-verifies every widened binary (`--portable` or `JOT_PORTABLE=1` builds redistributable portable AVX2; `--emit-source <out.jots>` saves the specialized IR).
- **Verified Live Binary Reconfiguration (`jot morph`)**: Re-synthesizes specialized AVX2 kernels in the background under a fixed `L0 @axiom`, runs full independent verification, seals `RW→RX`, and performs lock-free atomic hot-swaps (`jot morph --bench` rejects 5/5 injected sabotage cases live; `jot morph --swap base.jots cand.jots` works on arbitrary user units).
- **Bare-Metal ELF64 Microkernels (`examples/jot_os_kernel.jots` .. `v10.jots`)**: Zero-linker, zero-GRUB verified ELF64 microkernels booting live on QEMU x86-64 — strict 4 KiB W^X paging, PIT interrupts, multi-process Ring-3 `iretq`/`syscall`/`sysret` IPC, PS/2 i8042 hardware input (`cap.hal_input_poll`), VirtIO-blk DMA + multi-file B-Tree Merkle-FS (`JOTV10FS`) & shell/editor persistence, VirtIO-net DMA + live RFC 1035 UDP DNS + RFC 8446 TLS 1.3 HTTPS (`lib/net_baremetal.jots`), and zero-JS anti-aliased vector-font 2D desktop blitted to Bochs VBE LFB VRAM (`jot OS v10`, `81 KB`, `proof.zero_alloc()`).
- **Standalone Zero-Libc Native Desktop GUI & Audio AOT (`examples/app_standalone_desktop.jots`)**: Pure-`.jots` `@cap.grant(win)` apps compile directly into self-contained zero-libc `pe-exe` (Win32 GDI + WaveOut) and `elf-exe` (Linux Framebuffer/Audio) binaries without `jot run`, libc, or browsers.
- **Generic Pure-`.jots` GPU Lowering (`tools/jotc_spirv.jots` + `tools/jotc_ptx.jots`)**: Compiles arbitrary unseen 1D `@wave` `.jots` kernels into `JOT-SPIRV-CERT/1`-verified Vulkan SPIR-V 1.3 and `JOT-PTX-CERT/1`-verified PTX with 3-way 0-ULP CPU/SPIR-V/PTX parity.
- **Zero-Linker ARM64 & RISC-V 64 AOT (`tools/jotc_arm64.jots`, `tools/jotc_rv64.jots`)**: Emits `EM_AARCH64` (NEON, `JOT-ARM64-CERT/2`) and `EM_RISCV` (`RV64GC + RVV 1.0`, `JOT-RV64-CERT/1`) `elf-obj`/`elf-so`/`elf-exe` from the same IR, verified bit-identical live on `qemu-aarch64` and `qemu-riscv64` (`VLEN=128/256/512`).

---

## Browser `jot OS` (WebAssembly 1.0)

- **Live Demo (GitHub Pages)**: **[https://cetusk.github.io/jot/](https://cetusk.github.io/jot/)**

Built with the pure-`.jots` WebAssembly backend (`tools/jotc_wasm.jots`) and `JOT-WASM-CERT/1`, `jot OS` is a zero-CDN, strict-CSP browser desktop environment. On startup, the client verifies all **6 `.wasm` modules** (`jotc_wasm`, `jotverify`, `jot_os_browser`, `jot_os_opt`, `jot_os_desk`, `jot_browser_shield`) and 9 stdlib `.jots` modules (via SHA-256 manifest) before execution.

- **Desktop & Utilities**: Interactive **jot Studio** (4-layer `L0 @axiom → L1 @topology → L2 @wave → Wasm` & SMT proof visualizer with live sabotage tests and 1-click desktop deployment), modular zero-CDN window manager (`web/os_{data,vault,touch,browser,studio}.js`), 3-pane Files Explorer, multi-tab Editor, Terminal, Resource Monitor, Devices & I/O, System Settings (EN / JA, timezone, themes, audio), 16 MiB Merkle-chunked FIPS 180-4 SHA-256 persistent Vault (`jot.os.merkle/2`), and responsive mobile/tablet layout with multi-touch game controls.
- **Sandboxed Wasm Apps & Games**: **DataSheet** (verified 4×4 spreadsheet & live bar chart), **Pixel Filter** (real-time Sobel edge / thermal / CRT shader lab with drag wipe), **Starfighter HD** (WebGL2 3D / zero-copy CPU toggle), **Breakout**, **Music Player**, **Wave Synth**, and **Calculator** — all `JOT-WASM-CERT/1` `zero_alloc` with in-window control bars and Keyboard / Mouse / Gamepad support.
- **Wasm-Shielded Browser**: Multi-tab browser backed by `jot_browser_shield.wasm` for pure-Wasm HTML sanitization and URL policy checks.
- **Optional Local AI Bridge**: Connects via loopback-only `tools/jotbridge.jots` to existing subscription CLIs (`claude` / `codex` / `gemini`) or local Ollama without API keys; all AI-generated `.jots` code passes the same 4-stage zero-trust verification pipeline.

```powershell
# Windows: build the pure-.jots toolchain and launch jot OS locally
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 -OutDir bin\pure
powershell -ExecutionPolicy Bypass -File scripts\build_os_web.ps1 -ToolsDir bin\pure -OutDir bin\web
.\bin\pure\jot.exe os --demo --port 8780 --web-dir bin\web
```

```bash
# Linux
CXX=g++-13 bash scripts/bootstrap_pure.sh --out-dir bin/pure
bash scripts/build_os_web.sh --tools-dir bin/pure --out-dir bin/web
./bin/pure/jot os --demo --port 8780 --web-dir bin/web
```

One-command launchers (`scripts/run_os_demo.ps1` / `scripts/run_os_demo.sh`) and a static GitHub Pages workflow (`.github/workflows/pages.yml`) are also included.

---

## Quick Start

### Windows (x86-64 / MSVC)

```powershell
# 1. Stage 0 reference build (/W4 /WX, 0 warnings)
powershell -ExecutionPolicy Bypass -File scripts\build.ps1

# 2. Adversarial test suite (118 suites; use --suite <N> for a single suite)
.\bin\jot_tests.exe

# 3. Zero-C++ bootstrap from minimal genesis seed (22 pure-.jots programs + 14 self-tests)
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 -OutDir bin\pure

# 4. Verify, explain, silicon probe, specialize, sandboxed record/replay, zero-linker AOT & live-morphing examples
.\bin\jot.exe verify stage1\jotc.jots
.\bin\jot.exe view kernels\rt_pid_control_f32.jots --explain
.\bin\jot.exe probe --json
.\bin\jot.exe specialize examples\dot_f32.jots --probe --verify --format dll -o dot_local.dll --json
.\bin\jot.exe run examples\cap_stdio_clock_report.jots --allow stdio,clock --sandbox .\work --record run.jotlog
.\bin\jot.exe run --replay run.jotlog
.\bin\jot.exe build examples\cli_file_hash.jots --format pe-exe -o jothash.exe --emit-map
.\bin\jot.exe build examples\cli_file_hash.jots --format pe-exe --cpu native -o jothash_native.exe
.\bin\jot.exe build examples\jot_os_kernel.jots --format elf-kernel -o jot_os.elf --emit-map
.\bin\jot.exe morph --bench
```

### Linux (x86-64 / GCC 13+)

```bash
CXX=g++-13 bash scripts/build_linux.sh
./bin/jot_tests
CXX=g++-13 bash scripts/bootstrap_pure.sh --out-dir bin/pure
```

---

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| `src/` | Minimal C++ genesis seed (`jot_genesis_main.cpp`) and Stage 0 C++23 reference compiler, TCBs, and runtimes |
| `stage1/` | Pure-`.jots` self-hosted optimizing compiler `jotc` (9 modules) and independent verifier `JOT-S1-CERT/1` |
| `tools/` | 21 pure-`.jots` tools (`jotfmt`, `jotview`, `jotdesugar`, `jotbuild`, `jotverify`, `jothybrid`, `jotc_arm64`, `jotc_rv64`, `jotc_ptx`, `jotc_spirv`, `jotc_wasm`, `jotlink`, `jotopt`, `jotmigrate`, `jotprobe`, `jotrun`, `jotmorph`, `jotos`, `jotbridge`, `jottest`, `jot`) |
| `lib/` | 32 pure-`.jots` `@import` standard library modules (incl. `linalg`, `fft`, `strbuf`, `strconv`, `tls13`, `x509`, `net_baremetal`, `utf8`, `btree`, `vfont`, `tick`, `text2d`, `regex`, `csv_toml`, `https_client`; bundled in release archives and resolvable via `@import "std/..."`, `-I <dir>`, `JOT_LIB_PATH`) |
| `kernels/` | 33 verified HPC, AI, hard real-time, GPU PTX/SPIR-V (incl. `gpu_custom_relu_fma_f32`), live-morphing, and microkernel kernels (`os_ring3_virtio.jots`) |
| `os/` & `web/` | Pure-`.jots` browser `jot OS` kernels, self-optimizer, Web Shield, and modular zero-CDN desktop frontend |
| `examples/` | Standalone zero-libc CLI & native GUI/audio/mmap apps (`app_standalone_desktop`, `app_standalone_bf16_mmap`, `cli_async_io_ring_fixed`), TLS 1.3 PKI HTTPS client, B-Tree/Vector-Font & Bounded-Tick apps, and bare-metal QEMU microkernels (`jot_os_kernel`..`v10`) |
| `stdlib/` | Verified containers & algorithms for C++ hosts (`Vec`, `RingBuf`, `HashMap`, Sort, UTF-8) |
| `tests/` | Modular 3-TU parallel adversarial verification suite (`jot_adversarial_tests.cpp` + `jot_tests_phase5.cpp` + `jot_tests_phase7.cpp` + `jot_test_helpers.hpp`, 118 suites + `--review`) |
| `scripts/` | Dual-OS builds, 3-stage bootstrap, pure zero-C++ bootstrap, Wasm OS build, and hygiene checks |
| `docs/` | Architecture notes, benchmark report, phase specifications, and visual assets |

---

## Scope & Current Limitations

`jot` is a specialized, research-oriented system with clear boundaries and open areas:

- **General-purpose application development**: Established general-purpose languages (C, C++, Rust, etc.) remain better suited for broad human-written ecosystems, libraries, and IDE tooling. `jot` focuses on verifiable compute kernels, sandboxed execution, and explicit contract boundaries for AI-assisted synthesis.
- **GPU mixed precision & Tensor Cores**: `JOT-PTX-CERT/1` and the warp emulator certify IEEE-754 FP16/BF16, Ampere+ `cp.async`, and Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}` (verified bit-identical on real NVIDIA RTX 4070 Ti SUPER Tensor Core hardware); automatic high-level `.jots` Tensor Core lowering is still an open research area.
- **Networking & async I/O**: Zero-libc TCP/UDP, non-blocking `cap.net_poll` (`poll`/`WSAPoll`), HTTP/1.1, pure-`.jots` RFC 7748 X25519 + full RFC 8446 TLS 1.3 client handshake (`TLS_CHACHA20_POLY1305_SHA256`), full pure-`.jots` **RFC 5280 X.509 v3 PKI root-CA certificate chain validation** (`examples/cli_tls13_pki_client.jots`), **bare-metal `jot OS v7` (`examples/jot_os_kernel_v7.jots`, `57,504 B`, `proof.zero_alloc()`) live QEMU VirtIO-net DMA → ARP → RFC 793 TCP → RFC 8446 TLS 1.3 → HTTPS 200 OK against OpenSSL 3**, and zero-libc **kernel async I/O rings (`cap.io_ring_*`)** with **registered fixed-buffer zero-copy I/O** backed directly by Linux **`io_uring`** (raw syscalls `425`/`426`/`427` `IORING_REGISTER_BUFFERS` + `IORING_OP_{READ,WRITE}_FIXED`, zero `liburing`) and Windows **`IOCP`** (`CreateIoCompletionPort` + `ReOpenFile(..., FILE_FLAG_OVERLAPPED)` + pre-pinned slots, verified in `examples/cli_async_io_ring_fixed.jots` & `jot bench --io-ring`) are all implemented; kernel SQPOLL polling threads remain a future optimization.
- **Target coverage**: Native zero-LLVM emission now covers **6 architectures**—**x86-64 AVX2 / AVX-512F**, **ARM64 NEON**, **RISC-V 64 (`RV64GC + RVV 1.0`, `JOT-RV64-CERT/1` + `EM_RISCV` ELF64)**, **NVIDIA PTX**, **Vulkan SPIR-V 1.3**, and **WebAssembly 1.0**.

### Stage 0 / Stage 1 OS Capability Matrix

| Capability Token | Operations | Stage 0 Win / Linux | Pure-`.jots` `jotbuild` Win (`pe-exe`) | Pure-`.jots` `jotbuild` Linux (`elf-exe`) | Bare-Metal (`elf-kernel`) |
|---|---|---|---|---|---|
| `none` | Pure compute (no syscalls / no gate) | Yes / Yes | Yes | Yes | Yes |
| `stdio`, `fs_read`, `fs_write`, `clock`, `args`, `env`, `alloc`, `net`, `random`, `tty` | Core & extended hosted I/O + `cap.io_ring_*` (`IOCP` / `io_uring`) | Yes / Yes | Yes | Yes | — |
| `parallel` | `cap.parallel_for`, `cap.atomic_add`, `cap.atomic_cas` | Yes / Yes | Yes | Yes | — |
| `win` | `cap.win_{open,present,poll_event,close,audio_write}` (Win32 GDI / Linux FB & Audio / headless) | Yes / Yes | Yes | Yes | — |
| `mmap` | `cap.mmap_{open_ro,size,read,close}` (zero-copy read-only mappings) | Yes / Yes | Yes | Yes | — |
| `proc`, `exec` | Child processes, sealed code loading | Yes / Yes | Yes | Yes | — |
| `ffi` | `cap.ffi_{open,sym,call_u64,close}` + host FFI slots (marks `UNTRUSTED FFI BOUNDARY`) | Yes / Yes (`LoadLibraryA` / `dlopen`) | Yes (`LoadLibraryA`) | Fail-closed (static zero-libc) | — |
| `watchdog` | Cooperative deadline polling (`cap.watchdog_poll`) | Yes / Yes | Yes | Yes | Yes |
| `serial`, `irq`, `mmio` | Freestanding HAL (`cap.hal_*`, VirtIO DMA, PS/2, VBE LFB) | — | — | — | Yes |
| `gpu` | Host GPU PTX / Vulkan compute dispatch (`--arch ptx` / `--arch spirv`) | Yes / Yes | PTX/SPIR-V compile (`jotc_ptx` / `jotc_spirv`) | PTX/SPIR-V compile (`jotc_ptx` / `jotc_spirv`) | — |

---

## Documentation

- **[docs/SELF_HOSTING_BENCHMARK_REPORT.md](docs/SELF_HOSTING_BENCHMARK_REPORT.md)** — Self-hosting fixed point, full benchmark tables, and methodology (Japanese)
- **[docs/JOTHYBRID_MOCK_SPEC.md](docs/JOTHYBRID_MOCK_SPEC.md)** — `jothybrid` deterministic OS mock specification (`CapHost`), execution budgets, and trust boundary
- **[skills/jot/SKILL.md](skills/jot/SKILL.md)** — `.jots` authoring reference, `@import` modules, and real-time / GPU kernel guide
- **[AGENTS.md](AGENTS.md)** — Repository guide, build commands, and engineering invariants
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** / **[docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md)** / **[docs/ROADMAP.md](docs/ROADMAP.md)** — Architecture, protocol specification, and roadmap (incl. `v0.5.x` microarchitecture & `@silicon` specialization)

<details>
<summary>Phase Implementation Specifications (Milestone 0.1 – Phase 4.15C)</summary>

- Foundations, Types, Control Flow & Containers: [MILESTONE_0_1](docs/MILESTONE_0_1_SPEC.md) / [PHASE_1](docs/PHASE_1_SPEC.md) / [PHASE_1_2](docs/PHASE_1_2_SPEC.md) / [PHASE_2](docs/PHASE_2_SPEC.md) / [PHASE_2_1](docs/PHASE_2_1_SPEC.md) / [PHASE_2_2](docs/PHASE_2_2_SPEC.md) / [PHASE_2_3](docs/PHASE_2_3_SPEC.md) / [PHASE_2_4](docs/PHASE_2_4_SPEC.md) / [PHASE_2_5](docs/PHASE_2_5_SPEC.md)
- Stage 1 Self-Hosting: [PHASE_S1](docs/PHASE_S1_SPEC.md) / [PHASE_S2](docs/PHASE_S2_SPEC.md) / [PHASE_S3](docs/PHASE_S3_SPEC.md) / [PHASE_S4](docs/PHASE_S4_SPEC.md) / [PHASE_S5](docs/PHASE_S5_SPEC.md)
- HPC / AI Kernels, Memory Footprint, Hard RT, GPU PTX & ARM64: [PHASE_3](docs/PHASE_3_SPEC.md) / [PHASE_3_5](docs/PHASE_3_5_SPEC.md) / [PHASE_4_1](docs/PHASE_4_1_SPEC.md) / [PHASE_4_2](docs/PHASE_4_2_SPEC.md) / [PHASE_4_2_5](docs/PHASE_4_2_5_SPEC.md) / [PHASE_4_3](docs/PHASE_4_3_SPEC.md) / [PHASE_4_4](docs/PHASE_4_4_SPEC.md) / [PHASE_4_4_5](docs/PHASE_4_4_5_SPEC.md) / [PHASE_4_5](docs/PHASE_4_5_SPEC.md)
- Security, Stdlib, Zero-C++ Bootstrap, Live Morphing & Microkernel: [PHASE_4_6](docs/PHASE_4_6_SPEC.md) / [PHASE_4_7](docs/PHASE_4_7_SPEC.md) / [PHASE_4_7_5](docs/PHASE_4_7_5_SPEC.md) / [PHASE_4_8](docs/PHASE_4_8_SPEC.md) / [PHASE_4_8_5](docs/PHASE_4_8_5_SPEC.md) / [PHASE_4_9A](docs/PHASE_4_9A_SPEC.md) / [PHASE_4_9B](docs/PHASE_4_9B_SPEC.md) / [PHASE_4_10A](docs/PHASE_4_10A_SPEC.md) / [PHASE_4_10B](docs/PHASE_4_10B_SPEC.md) / [PHASE_4_10C](docs/PHASE_4_10C_SPEC.md) / [PHASE_4_10D](docs/PHASE_4_10D_SPEC.md)
- WebAssembly 1.0, Browser `jot OS`, Self-Optimizer & AI Bridge: [PHASE_4_11](docs/PHASE_4_11_SPEC.md) / [PHASE_4_12](docs/PHASE_4_12_SPEC.md) / [PHASE_4_13](docs/PHASE_4_13_SPEC.md) / [PHASE_4_14](docs/PHASE_4_14_SPEC.md) / [PHASE_4_15](docs/PHASE_4_15_SPEC.md) / [PHASE_4_15B](docs/PHASE_4_15B_SPEC.md) / [PHASE_4_15C](docs/PHASE_4_15C_SPEC.md)

</details>

---

## License

[MIT License](LICENSE)
