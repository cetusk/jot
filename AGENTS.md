# Working with jot

`jot` is an AI-native ultra-low-level verified language and zero-LLVM / zero-linker compiler toolchain (`x86-64` AVX2, `ARM64` NEON, `NVIDIA PTX`) with independent Minimal TCBs (`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`) and a self-hosted Stage 1 compiler (`stage1/jotc.jots`).

## Agent Skills

Read [skills/jot/SKILL.md](skills/jot/SKILL.md) before writing, optimizing, or debugging `.jots` files, contracts, or compiler changes.

## Repository Layout

| Path | Contents |
|---|---|
| `src/` | Stage 0 C++23 compiler, independent Minimal TCBs (`jot_tcb.hpp`, `jot_arm64_tcb.hpp`, `jot_ptx_tcb.hpp`), 3-tier hybrid verifier (`jot_hybrid_verify.hpp`), AOT PE/ELF/PTX emitters, runtime |
| `stage1/` | Self-hosted pure-`.jots` optimizing compiler `jotc` + independent `JOT-S1-CERT/1` verifier |
| `lib/` | Pure-`.jots` `@import` standard library (`math`, `prng`, `strconv`, `bytes`, `sort`, `dynvec`, `json`, `ecs`, `spatial`) |
| `kernels/` | Certified HPC, AI, Hard Real-Time (`proof.wcet_cycles` / `proof.zero_alloc`), and GPU PTX kernels |
| `examples/` | Standalone zero-libc CLI applications and language demos |
| `tests/` | Adversarial test suite (`tests/jot_adversarial_tests.cpp`) |
| `scripts/` | Build (`build.ps1`, `build_linux.sh`), 3-stage bootstrap (`bootstrap_stage1.{ps1,sh}`), hygiene (`check_hygiene.ps1`, `safe_wsl.ps1`) |
| `docs/` | Architecture, protocol spec, roadmap, phase specs, and benchmark report |

## Fast Verification Loop

```powershell
# Windows MSVC (/W4 /WX, 0 warnings)
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
.\bin\jot.exe verify path\to\file.jots                 # full verify (IR + TCB + Hybrid)
.\bin\jot.exe verify path\to\file.jots --only helper   # fast focused single-@fn verify (Phase 4.5+)
.\bin\jot_tests.exe                                    # full adversarial suites
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_stage1.ps1
```

```bash
# Linux GCC 13 (-Wall -Wextra -Werror, 0 warnings)
CXX=g++-13 bash scripts/build_linux.sh
./bin/jot verify path/to/file.jots
./bin/jot_tests
bash scripts/bootstrap_stage1.sh
```

## Non-Negotiable Rules

1. **Zero trust in the compiler**: Never weaken a TCB check (`jot_tcb.hpp`, `jot_arm64_tcb.hpp`, `jot_ptx_tcb.hpp`, `JOT-S1-CERT/1`) or hybrid verifier rule to make a test pass. Fix the code generator or the IR contract instead.
2. **Stage 0 / Stage 1 parity**: Any language, runtime, or `DISPATCH_EXT_*` change must stay synchronized between `src/` and `stage1/`, maintaining `SHA-256(jotc2) == SHA-256(jotc3)` across Windows and Linux.
3. **Zero-bloat repo**: Never commit `bin/`, `.jot-cache/`, `.obj`, `.o`, `.lib`, `.a`, or temporary generators. Run `scripts/check_hygiene.ps1` before finishing.
4. **Dual-OS zero warnings**: Both Windows MSVC (`/W4 /WX`) and Linux GCC 13 (`-Wall -Wextra -Werror`) must compile with 0 warnings.
