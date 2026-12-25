# Phase 4.10D 仕様書：純 `.jots` テストランナー自走化（`jottest` / `jot test`）＆ Stage 0 C++ 極小ジェネシス種分離（`jot_genesis` / `bootstrap_pure`）

> **目的**：Phase 4.10A〜4.10C で構築した 100% 純 `.jots` ツールチェーン（`stage1/jotc` + `tools/` 10 ツール）の最終仕上げとして、(1) C++ ゼロで全ツールチェーン・標準ライブラリ・実アプリ・ライブ換装・マイクロカーネルを検証する **純 `.jots` 自己テストランナー `tools/jottest.jots`（`jot test`）** を新設し、(2) Stage 0 C++（37 ファイル・102,626 行）から `stage1/jotc.jots` を起動するためだけに最小限必要な **極小ジェネシス種 `src/jot_genesis_main.cpp`（10 ファイル・約 23,076 行、-77.5% 削減）** を隔離し、(3) `jot_genesis → jotc1 → jotc2 == jotc3` の直後に **全 C++ バイナリを破棄した状態で** 全 11 純 `.jots` ツール構築と `jot test` 自走を完遂する **`scripts/bootstrap_pure.{ps1,sh}`** を確立する。

---

## 1. 不変条件（Non-Negotiable Invariants）

1. **`stage1/`（9 ファイル）完全無変更**：クロス OS 3 段不動点 `SHA-256(jotc2) == SHA-256(jotc3)`（PE `701a6200…0949` / ELF `71589d1c…3fea`）および Linux Peak RSS（`612–624 / 1,608 KiB`）を 1 バイトも劣化させない。
2. **Zero-Trust Minimal TCB の誠実性**：
   - `jot_genesis` は `jot_hybrid_verify.hpp`（24,511 行）を除外する代わりに、**必ずフルの `sha256_self_test()` + `verify_ir()` + `certify_unit()`（`JOT-CERT/6` Minimal TCB）を実行**したうえで `jotc1` を出力し、証明書レコードには **`hybrid_schema=JOT-GENESIS/0`** と誠実に記録する（`"JOT-HYBRID/8"` を偽装しない）。
   - `jotc1 → jotc2` 確立後、独立純 `.jots` 検証器 `jothybrid` が `stage1/jotc.jots` に対する `jotc2` バイナリをフル 3 段階ハイブリッド検証する。
3. **既存フル Stage 0 / 57 スイートとの完全共存**：
   - `scripts/build.{ps1,sh}`、`scripts/bootstrap_stage1.{ps1,sh}`、および `tests/jot_adversarial_tests.cpp`（57 スイート + 新規 Suite 58）は一切破壊せず、クロス検証資産として無劣化維持する。
4. **Dual-OS 警告ゼロ・クロス OS バイト完全一致**：
   - `src/jot_genesis_main.cpp` は MSVC (`/W4 /WX`) および GCC 13 (`-Wall -Wextra -Werror`) で単一 TU・警告 0・最小依存（Win `bcrypt.lib` のみ・Linux 追加ライブラリ 0）。
   - `jotbuild` 生成の `jottest` と更新後 `jot` の `pe-exe` / `elf-exe` は Win/Linux 間で SHA-256 完全一致し、`jotverify`・`jothybrid`・Stage 0 `jot verify --no-cache` を全通過する。

---

## 2. 極小 C++ ジェネシス種（`src/jot_genesis_main.cpp` ＆ `#ifndef JOT_GENESIS_ONLY` 分離）

### 2.1 依存スライス（102,626 行 → 約 23,076 行、-77.5% 削減）
- **完全除外する 28 ファイル（69,164 行）**：`jot_hybrid_verify.hpp`, `jot_bench.cpp`, `jot_ptx_tcb.hpp`, `jot_arm64_tcb.hpp`, `jot_projector.hpp`, `jot_runtime_win64.hpp`, `jot_arm64_wave_compiler.hpp`, `jot_cap_io.hpp`, `jot_main.cpp`, `jot_morph.hpp`, `jot_arm64_encoder.hpp`, `jot_ptx_compiler.hpp`, `jot_cli.hpp`, `jot_cache.hpp`, `jot_kernel_emit.hpp`, `jot_sat.hpp`, `jot_cuda_runtime.hpp`, `jot_multicore.hpp`, `jot_cap_proc.hpp`, `jot_arena.hpp`, `jot_superopt.hpp`, `jot_stdlib.hpp`, `jot_silicon_probe.hpp`, `jot_realtime.hpp`, `jot_cap_fs.hpp`, `jot_morph_ui.hpp`, `jot_cap_sys.hpp`, `jot_watchdog.hpp`。
- **ジェネシス閉包（9 ヘッダ＋1 エントリ TU）**：
  - 無改修再利用：`jot_ir.hpp`, `jot_crypto.hpp`, `jot_types.hpp`, `jot_tcb.hpp`, `jot_inline.hpp`, `jot_wave_compiler.hpp`
  - `#ifndef JOT_GENESIS_ONLY` でジェネシス非使用部を除外（通常ビルドは 100% 無変化）：
    - `src/jot_aot_exe_runtime.hpp`：基本 ops `1..8`＋`_start` のみ有効化（ops `9..53`, `64..71`, sandbox, ARM64 `a64` の計 ~7,510 行を除外）
    - `src/jot_aot_emit.hpp`：`PeExe`/`ElfExe` のみ有効化（`jot_ptx_compiler.hpp` / `jot_kernel_emit.hpp` include、ライブラリ/FFI/JotMap/PTX/Kernel の計 ~1,690 行を除外；`JOT_GENESIS_ONLY` 下でのみ `hybrid_schema == "JOT-GENESIS/0"` を `check_schemas` で許可）
    - `src/jot_x64_encoder.hpp`：`ProvenanceEntry`/`CodeBuffer`/`Asm`/`CompiledKernel` のみ有効化（`templates::*`/`compile_unit` ~1,336 行を除外）
  - 新設エントリポイント：**`src/jot_genesis_main.cpp`**（~150 行）：
    - `#define JOT_GENESIS_ONLY 1`
    - CLI：`jot_genesis <input.jots> <output> <pe-exe|elf-exe>`（`--info` でジェネシス情報表示）
    - 動作：`sha256_self_test()` → `load_jots_with_imports(input)` → `verify_ir(ir)` → `compile_wave_unit(ir)` → `certify_unit(ir, code, spans)`（`JOT-CERT/6` 必須、失敗時 exit 2）→ `ext_ops == 0 && ext_ops_hi == 0` 基本モード確認 → `aot::emit_binary(in, fmt)`（`hybrid_schema = "JOT-GENESIS/0"`）→ 出力（POSIX 実行ビット付与）→ `GENESIS BUILT <out> (<N> B) cert=<hex> ir_root=<hex>`。

---

## 3. 純 `.jots` 自己テストランナー（`tools/jottest.jots` ＋ `tools/test/*.jots`）＆ `jot test`

### 3.1 統合ドライバ拡張（`tools/run/proclib.jots` + `tools/jot.jots`）
- `tools/run/proclib.jots`：`PL_TEXT` ツール一覧へ `jottest`（`k = 10`）を追加。
- `tools/jot.jots`：サブコマンド `test`（index `7`）を追加し、`jot test [opts]` を `--tools-dir <dir>` 付きで兄弟バイナリ `jottest` へ透過転送（68 `@fn` 維持、値付きフラグ `--suite`/`--jotc`/`--qemu` 対応）。

### 3.2 `tools/jottest.jots` 構成と予算
- **付与権限**：`@cap.grant(stdio, fs_read, fs_write, env, clock, args, proc, net)`（`jotbuild` ビルド時は `--net-loopback-only --max-io-ops 0 --max-io-mb 0` を推奨）
- **モジュール分割**（合計 `<= 250 @fn` で `jothybrid` の 255 関数上限内に収め、`jottest` 自身も `jothybrid` で認証）：
  - `tools/run/{lib,text,proclib}.jots` 再利用（45 `@fn`）
  - `tools/test/harness.jots`：スイート管理・タイマー・JSON (`jot.test/1`) レポータ・タイムアウト付き子プロセス実行・SHA-256・変異ヘルパ・ループバック TCP HTTP/1.1 クライアント・一時ディレクトリ再帰掃除
  - `tools/test/s_core.jots`：`bootstrap`, `fmt_view`, `verify`, `hybrid`
  - `tools/test/s_backends.jots`：`build`, `arm64`, `ptx`
  - `tools/test/s_runtime.jots`：`run`, `morph`, `apps`, `driver`
  - `tools/jottest.jots`：CLI パーサ・エントリ
- **CLI**：
  ```text
  jottest [--suite <name|csv|all>] [--json] [--tools-dir <dir>]
          [--jotc <path>] [--qemu <path>] [--keep-tmp] [--list] [--help]
  ```
  終了コード：`0` 全通過、`1` 失敗あり、`2` 引数・環境不正。

### 3.3 全 11 純 `.jots` 自走テストスイート（ゼロ C++・目標実行時間 30〜60 s）

| # | スイート名 | 対象純 `.jots` ツール | 主な検証内容 |
|---:|---|---|---|
| 1 | `bootstrap` | `jotc` | `jotc1 -> jotc2 -> jotc3` の 3 段不動点（PE・ELF 両形式の SHA-256 完全一致）、`jotc2 --verify kernels/fft_radix4_f32.jots`（`JOT-S1-CERT/1` PASS） |
| 2 | `fmt_view` | `jotfmt`, `jotview` | `--check-bijection`・`.jotb` 双射往復・`--merkle-root --resolve-imports`・`--json`・自己上書拒否；`jotview --format json`/`--md`/`--explain [--json]`・`--witness` 統合 |
| 3 | `verify` | `jotverify` | 正常ユニット 6 種＋`--only`＋`--witness-out`；**負例 5 種**（境界超過・型不一致・未付与権限・`zero_alloc` 違反・`wcet_cycles` 超過）の静的拒否確認 |
| 4 | `hybrid` | `jothybrid`, `jotbuild` | `--self-test`、`dll`/`pe-exe`/`elf-exe`/`elf-kernel` 検証、HMAC キャッシュ miss→hit→`.jcert` 1 B 改ざん回復→`.text` 1 B 改ざん拒否→LRU 回収、`tools/jot.jots` 自己検証 |
| 5 | `build` | `jotbuild`, `jothybrid` | 全 5 形式（`dll`/`elf-so`/`pe-exe`/`elf-exe`/`elf-kernel`［`jot_os_pure.elf` 確定ハッシュ `66851ff9…0a7a`］）、`--emit-map` `JOT-MAP/1`、`ExePolicy`（`--sandbox` 内許可＆`../escape` 拒否、`--net-loopback-only`/`--env-allow`/`--max-parallel-threads`） |
| 6 | `arm64` | `jotc_arm64` | `--verify --json`（`dot_f64`・`rt_pid_control_f32`・`rt_audio_biquad_f32`）、`elf-obj`/`elf-so`/`elf-exe`（`EM_AARCH64`）、`--verify-bin` による `svc #0` 拒否 |
| 7 | `ptx` | `jotc_ptx` | `--verify --arch sm_75 --json`（`gpu_gemm_f32`・`gpu_reduce_sum_f32`・`gpu_rigid_step_f32`）、`.ptx` 出力、`--verify-ptx` による `trap;` 拒否 |
| 8 | `run` | `jotrun` | 封印ネイティブ `cap.exec_*`（`dot_f64 --set N=64`）、サンドボックス CLI（`cli_file_hash`）、権限拒否（exit `5`）、freestanding 拒否（exit `2`）、Watchdog 期限超過（exit `7`）、`JOT-TRACE/1` 記録→入力削除→ゼロ副作用再生（exit `0`）→1 B 改ざん検出（exit `8`） |
| 9 | `morph` | `jotmorph` | `--bench --json`（3 ファミリ・ビット一致・0 ドロップ・5/5 妨害拒否）、`--demo --port 0` 実ループバック HTTP E2E（`GET /`, `/api/state`, `/api/wave`, 非ループバック `Host` `403`, `POST /api/regime`, 5/5 `POST /api/sabotage`, `POST /api/shutdown` → exit `0`） |
| 10 | `apps` | `jotverify`, `jotbuild`, `jothybrid`, (任意 QEMU) | `cli_zpack`（圧縮/展開/PNG/破損 PNG）、`app_kvdb`（CRUD/compact/crash-test）、`app_realtime_physics_sim`（`T=1` vs `T=4` ダイジェスト一致）、`jot_os_kernel.jots`（QEMU 検出時は実機ブート `digest=2166bcecb1a390e9`＋W^X `#PF` exit `199`、未検出時は `SKIP`） |
| 11 | `driver` | `jot` | `jot help`/`version`/未知 exit `1`/`fmt`/`view`/`verify`/`hybrid`/`build` (`arm64`/`ptx`/`elf-kernel`)/`run`/`morph`/`test --list` 一気通貫 |

---

## 4. 純 `.jots` 完全ブートストラップスクリプト（`scripts/bootstrap_pure.{ps1,sh}`）＆ CI 統合

1. **既存バイナリ 0 から起動**：`bin/jot` を使わず、`src/jot_genesis_main.cpp` のみ単一 TU コンパイル → `jot_genesis` 生成。
2. **Stage 1 不動点**：`jot_genesis` → `jotc1` → `jotc2` → `jotc3`、`SHA-256(jotc2) == SHA-256(jotc3)`（PE/ELF 両形式）および既知不動点ハッシュ一致を検証。
3. **C++ バイナリの即時破棄**：`jot_genesis` と `jotc1` を削除し、ディスク上に C++ バイナリが 0 個であることを確認。
4. **全 11 純 `.jots` ツール構築 ＆ 自己ハイブリッド検証**：
   - `jotc2` で 7 ツール（`jotfmt`, `jotview`, `jotverify`, `jotbuild`, `jothybrid`, `jotc_ptx`, `jotc_arm64`）をビルド。
   - 純 `.jots` `jotbuild` で 4 ツール（`jotrun`, `jotmorph`, `jot`, `jottest`）をビルド。
   - `jothybrid` で `stage1/jotc.jots`（対 `jotc2`）および `tools/jottest.jots`（対 `jottest`）を独立検証。
5. **純 `.jots` 全自走テスト実行**：`jot test --tools-dir <pure_dir> --jotc <pure_dir>/jotc2` を実行し、全 11 スイート PASS を確認。
6. **クリーンアップ ＆ CI**：一時フォルダを自動削除（`-OutDir` / `--out-dir` 指定時は成果物 12 バイナリを出力）。`.github/workflows/ci.yml` の `linux-gcc13` / `windows-msvc` 両ジョブへ組み込む。

---

## 5. 独立敵対的 QA（Suite 58 + `review_phase_4_10d`）

GPT-6.3 Astra（`reasoningEffort: "high"`）が `tests/jot_adversarial_tests.cpp` に Suite 58 と `review_phase_4_10d` を追加し、Dual-OS で以下を検証する：
1. `src/jot_genesis_main.cpp` の単一 TU ビルド（0 warnings）・有効行数削減（`<= 30%`）・不正 IR 拒否・`JOT-GENESIS/0` 誠実記録・`jotc2 == jotc3` 既知不動点ハッシュ一致。
2. `jottest` および更新後 `jot` の `pe-exe`/`elf-exe` クロス OS SHA-256 一致・`jotverify` / `jothybrid` / Stage 0 `jot verify --no-cache` 通過。
3. `jot test --json` 全 11 スイート PASS（ゼロ C++）・個別 `--suite` フィルタ・意図的不正入力検出。
4. `scripts/bootstrap_pure.{ps1,sh}` の E2E 完走とゼロ残骸確認。
