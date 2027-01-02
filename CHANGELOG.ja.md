# 変更履歴 (Changelog)

[English](CHANGELOG.md) · [日本語](CHANGELOG.ja.md)

**jot** の各リリースにおける主な変更内容・設計意図・検証結果をまとめています。

---

## [v0.5.5] - 2027-01-02 — ホスト標準最適化ビルド ＆ ゼロトラスト AVX-512F 自動ループワイドニング

`v0.5.5` では、`jot build` の既定動作をローカルホスト CPU 向けの自動計測・特化ビルドへ引き上げるとともに、256-bit SIMD ループを 512-bit AVX-512F へ自動昇格する健全・ゼロトラストなワイドニングパスを Stage 0（`src/`）および純 `.jots` ツール群（`tools/`）の双方に実装しました。Minimal TCB（`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`）の緩和は一切なく、Dual-OS 警告 0・Stage 1 クロス OS 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を維持しています。

### 主な変更点

- **`jot build` ホスト既定特化 ＆ ポータブル明示オプション（`src/jot_main.cpp`, `tools/jot.jots`, `tools/build/jb.jots`）**:
  - ローカル x86-64 ユーザーモード向けビルド（Windows: `dll`/`pe-exe`/`coff`、Linux: `elf-so`/`elf-exe`/`elf-obj`）は、既定でホスト CPU を自動計測し、`L0 @axiom` ダイジェスト不変をピン留めしたまま `@silicon[...]` 特化＋適合 SIMD ループ自動ワイドニング＋`JOT-AOT/1` への `silicon_profile=` 束縛を実行。
  - 他機種配布・再現ビルド向けに `--portable`（`--cpu portable` の別名）および環境変数 `JOT_PORTABLE=1`、変換後 IR を保存・監査できる `--emit-source <out.jots>` を追加（`--portable` と `--cpu` / `--silicon-profile` の併用はフェイルクローズ拒否）。
  - クロス OS 出力・ベアメタル `elf-kernel`・クロス ISA（`arm64`, `rv64`, `ptx`, `spirv`, `wasm`）および低水準 `tools/jotbuild.jots` は自動的にポータブル＆決定論的を維持するため、`bootstrap_pure.{ps1,sh}` とリリースアーカイブの Win/Linux ビット一致は完全保持。
  - 非ワイドニング（`widened_loops == 0`）のネイティブビルドでは原典 `source_sha256` を維持したまま `silicon_profile=` を束縛するため、既存の `jothybrid orig.jots --binary out` ワークフローとの後方互換性を完全保持。
- **健全・ゼロトラスト 256-bit → 512-bit AVX-512F 自動ループワイドニング（`src/jot_specialize.hpp`, `tools/common/specialize.jots`, `src/jot_hybrid_verify.hpp`）**:
  - Stage 0 および純 `.jots` の双方で同一のソース対ソース自動ワイドニングパスを実装し、`jot build`（ネイティブ／プロファイル指定時）および `jot specialize` から自動起動（JSON に `"widened_loops":<N>` を出力）：
    - **Shape 1（要素別・`iter` 変数 0 個）**：`v<8,f32>` (`step 8`) → `v<16,f32>` (`step 16`, `unroll(auto)`)、`v<4,f64>` (`step 4`) → `v<8,f64>` (`step 8`, `unroll(auto)`)＋0/1 回 `wave.if` 余り処理。`strict_ieee`・`bounded_reassoc` の**双方で健全**（全 `N >= 0` で 0-ULP ビット完全一致）。
    - **Shape 2（単一累算リダクション・`iter` 変数 1 個）**：`reduce.add` へ合流する `fadd`/`ffma` 累算ループを **`bounded_reassoc` 時のみ**昇格（`strict_ieee` では絶対に変換しない）。`reduce.add`＋0/1 回 `wave.if`/`wave.else` 余り＋スカラ `fadd` を生成し、`idx.align_down(N, W)` を 512-bit ループ後へ沈降、未指定時は `abi.spill_frame(auto, max_scratch=256)` を自動補完。
    - `no_evex` → `evex_avx512f` の切替は **`widened_loops > 0` の場合のみ**実行。カスタム制約（厳しい `proof.wcet_cycles` 等）で昇格候補が弾かれた場合は `@silicon` のみ／ベースラインへ自動フォールバック（リグレッション 0）。
  - Stage 0 `JOT-HYBRID/8`（`src/jot_hybrid_verify.hpp`）に 512-bit `reduce.add` の正確な Higham 丸め深さ、`DepthInterp` の `wave.if (...) -> (...)` / `wave.else` 対応、Tier 3 `zero_trip` の `hi256_zero`（`vextractf64x4`）追跡を追加。
- **敵対的 Suite 119 ＆ Dual-OS 最終検証（全 `119 / 119` スイート）**:
  - 既定ネイティブ vs `--portable` / `--cpu portable` / `JOT_PORTABLE=1` / クロス OS / 排他制御、合成 Zen 5 プロファイルでの `axpy_f32` / `dot_f64` / `norm_l2_f64` 自動ワイドニング（`L0 @axiom` 不変・`jotverify`＋`jothybrid` 通過・原典 `no_evex` に対する敵対的 EVEX 拒否）、`strict_ieee` リダクション非変換健全性、および実機 AVX-512 ホスト上での 18 境界長 `N ∈ {0..100}` ライブ DLL 実行（`axpy_f32` 0-ULP ビット完全一致・`dot_f64` `<= 1e-11` ＆ `N=0` `+0.0`）を網羅する **Suite 119**（`tests/jot_tests_phase7.cpp`）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）で全 `119 / 119` スイート PASS、`bootstrap_stage1` 不動点＆Linux Peak RSS 予算（`512 / 1,536 KiB`）無劣化、`bootstrap_pure` PASS（22 純 `.jots` プログラム・14 スイート `jottest`）。

---

## [v0.5.4] - 2027-01-02 — `@silicon[...]` 実パラメータ化＋AVX-512F EVEX 段階対応（`M-3`）＆ 現地数秒再合成 `jot specialize`（`M-4`）

`v0.5.4` では、`v0.5.x` マイクロアーキテクチャ特化・`@silicon` 活用ロードマップの最終マイルストーン（**`M-3`**・**`M-4`**）を Stage 0（`src/`）および自己ホスト純 `.jots` ツール群（`tools/`）の双方で完遂するとともに、Windows CI（英語 CP1252 環境）での非 ASCII UTF-8 テストパス失敗を修正しました。ゼロトラスト Minimal TCB（`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-S1-CERT/1`）・Dual-OS 警告 0・Stage 1 クロス OS 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を一切緩和せず維持しています。

### 主な変更点

- **`M-3` — `@silicon[...]` 実マイクロアーキテクチャパラメータ化 ＆ AVX-512F（EVEX / 512-bit ZMM）段階対応（`src/` + `tools/{verify,build,hybrid,jotprobe}/`）**:
  - Stage 0（`src/jot_ir.hpp`, `src/jot_tcb.hpp`, `src/jot_wave_compiler.hpp`, `src/jot_x64_encoder.hpp`, `src/jot_hybrid_verify.hpp`）および純 `.jots` ツール群（`tools/jotprobe.jots`, `tools/verify/`, `tools/build/`, `tools/hybrid/`）へ 6 種の正規 `@silicon[...]` ターゲット（`x86_64.avx2_generic`, `x86_64.avx2_golden_cove`, `x86_64.avx2_zen4`, `x86_64.avx512_generic`, `x86_64.avx512_spr`, `x86_64.avx512_zen5`）を統合。
  - ターゲット特性に応じて自動選択される `unroll(auto)`（FMA 並列幅に応じた 2/4/8 展開）および `code.dsb_align(auto)`（32B/64B ループ整列）を追加し、同一 L0/L2 IR からターゲット別ループ形状へ自動ローワリング可能に。
  - 浮動小数点ホットループ向け **AVX-512F（EVEX / ZMM0..ZMM15・非マスク `k0`）** を段階導入（`v<16,f32>`, `v<8,f64>`, `load.vec<16>`, `store.vec<16>`, `f64` 向け `load.vec<8>`/`store.vec<8>`, `splat<16,f32>`, `splat<8,f64>`, `fadd`..`fsqrt`/`ffma`, `vextractf64x4` による `reduce.add`/`reduce.max`, 64B ZMM スピルスロット）。
  - Stage 0 `JOT-CERT/6`（`JOT-EVEX512F/1`）・`JOT-HYBRID/8`（512-bit Tier 1 ZMM エミュレーション＋Tier 2 64B SMT 境界）・純 `jotverify`（`evex_avx512f XOR no_evex`, `ir.avx512_forbidden`）・純 `jotbuild`（`emit_exe.jots` 厳格 `evex_head` TCB）・純 `jothybrid`（`xd_evex`＋512-bit ZMM バンク）のすべてで厳格 EVEX ゲートを維持し、`avx2_*` ターゲットおよび `no_evex` 宣言下では `0x62` EVEX 命令を従来通りフェイルクローズ拒否（`hazard.evex`）。
- **`M-4` — 公式現地再合成＆機械語証明コマンド `jot specialize`（`src/jot_main.cpp`, `tools/jot.jots`）**:
  - Stage 0 および純 `.jots` 統合ドライバ `jot` の双方に `jot specialize <unit.jots> [--probe | --silicon-profile <host.json>] [--verify] [--format <dll|elf-so|pe-exe|elf-exe>] [-o <out>] [--emit-source <out.jots>] [--json] [--tools-dir <dir>]` を追加。
  - ホスト実測（`jot probe`）または指定プロファイル（`jot.silicon_probe/1` JSON）を検証し、元ユニットの正規 `JOT-AXIOM/1` ダイジェストをピン留め → 使い捨て可能な `@silicon[...]` を書換え（必要に応じて `no_evex` ↔ `evex_avx512f` 切替）→ コンパイル前に `JOT-AXIOM/1` 不変を機械検査 → 検証＋プロファイル出自付き AOT ビルド（`--silicon-profile`）を実行し、`jot.specialize/1` JSON レシートを出力。
- **Windows CI UTF-8 パス修正 ＆ 敵対的 Suite 118（全 `118 / 118` スイート）**:
  - 英語 CP1252 の GitHub Actions Windows ランナーで発生した Suite 115 の日本語テストパス例外を修正（`tests/jot_tests_phase7.cpp` で `p.string()` ではなく `path_to_utf8(p)` を使用）。
  - `M-3`（6 ターゲット・`unroll(auto)`・`code.dsb_align(auto)`・512-bit EVEX 検証＆`avx2_*` 妨害拒否・`probe_silicon().avx512_os_enabled` ガード付き実機 AVX-512F 内積）および `M-4`（Stage 0 / 純 `jot` 双方での `jot specialize`）を網羅する **Suite 118**（`tests/jot_tests_phase7.cpp`）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）で全 `118 / 118` スイート PASS、`bootstrap_stage1` 不動点＆Linux Peak RSS 予算（`512 / 1,536 KiB`）無劣化、`bootstrap_pure` PASS（22 純 `.jots` プログラム・14 スイート `jottest`）。

---

## [v0.5.3] - 2027-01-02 — 純ゼロトラスト GPU 実行基盤（`G-1`）・PTX TensorCore/WarpShuffle（`G-2`）・汎用 `jot morph --swap`（`M-5` / `D-2b`）

`v0.5.3` では、純 `.jots` LLM 学習フィードバックから残っていた最優先 GPU 基盤と汎用ライブ換装 API（`G-1`, `G-2`, `D-2b` / `M-5`）を Stage 0 および自己ホスト純 `.jots` ツール群へ完全統合しました。ゼロトラスト Minimal TCB（`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-PTX-CERT/1`）・Dual-OS 警告 0・Stage 1 クロス OS 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を一切緩和せず維持しています。

### 主な変更点

- **`G-2` — 純 `jotc_ptx` TensorCore MMA・`cp.async`・Warp Shuffle（`src/` + `tools/ptx/`）**:
  - 純 `tools/ptx/`（`ptx_ir.jots`, `ptx_codegen.jots`, `ptx_tcb.jots`）および Stage 0（`src/jot_tcb.hpp`, `src/jot_ptx_compiler.hpp`）に BF16/FP16 TensorCore MMA（`gpu.mma_m16n8k16_bf16`, `gpu.mma_m16n8k16_f16`）・非同期コピー同期（`gpu.cp_async_commit`, `gpu.cp_async_wait_all`）・Warp Shuffle（`gpu.shfl_xor`, `gpu.shfl_down`）を統合。
  - 純 `jotc_ptx` で `kernels/gpu_tensorcore_gemm_bf16.jots` および `kernels/gpu_tensorcore_gemm_bf16_tiled.jots` が `sm_89` で `VERIFIED JOT-PTX-CERT/1` を通過、`sm_75` をフェイルクローズ拒否し、CPU CTA/ワープエミュレーションで Stage 0 と `cert_digest`・実行結果ともにビット完全一致。
- **`G-1` — 純ツールチェイン＆単体実行ファイル `@cap.grant(gpu)` ＆ 事前検証 PTX ランタイム（`src/` + `tools/{verify,build,hybrid}/`）**:
  - 既存の `cap.gpu_info`..`cap.gpu_dispatch_ptx`（`84..89`）に加え、事前検証ロード・低オーバーヘッド起動用の 5 GPU Capability 命令（`CapOpId 113..117`: `cap.gpu_load_ptx`, `cap.gpu_launch`, `cap.gpu_sync`, `cap.gpu_memset32`, `cap.gpu_unload`）を Stage 0・純 `jotverify`・純 `jotbuild`（`pe-exe`/`elf-exe` ゼロ libc `DISPATCH_EXT2`）・純 `jothybrid`（Tier 1/2/3）へ完全統合。
  - 最大 **16 引数**・`f64` スカラ引数（kind `5`）・VRAM バイトオフセット渡し `(byte_off << 8) | kind` と重複エイリアス拒否（`cap.gpu_alias`）・世代付きモジュール／バッファハンドル・`JOT-PTX-CERT/1` / 単体 PTX ゲート拒否（`cap.gpu_cert_denied`）・動的 CUDA（`nvcuda.dll` / `libcuda.so.1`）＆決定的 CPU フォールバック（`CUDA_VISIBLE_DEVICES=-1`）を実装。
  - Linux PIE `elf-exe` 起動時のゲート再配置マスク（`0x001FFFDF`）を `tools/build/jb.jots`・`tools/hybrid/bin_extract.jots` で修正し、`@cap.grant(gpu)` 単独バイナリの PIE ASLR 実行を完全安定化。
- **`M-5`（`D-2b`）— 汎用 `jot morph --swap` API（`src/jot_morph.hpp`, `src/jot_main.cpp`, `tools/jotmorph.jots`, `tools/morph/engine.jots`）**:
  - 任意のユーザー `@unit` 同士をライブ換装検証できる `jot morph --swap <baseline.jots> <candidate.jots> [--json]` を Stage 0・純 `jotmorph`・統合 `jot` ドライバに追加。
  - ベースラインの正規 `JOT-AXIOM/1` ダイジェストをピン留めして第 1 世代を W^X 封印し、候補に対して `JOT-AXIOM/1` 一致検証（不一致時はコンパイル前に `morph.axiom_mismatch` でフェイルクローズ拒否）→ IR/TCB/Hybrid 全検証 → W^X `RW -> RX` 封印ロード → 原子的世代切替を実行（`jot.morph.swap/1` JSON 出力）。
- **敵対的 Suite 117 ＆ Dual-OS 最終検証（全 `117 / 117` スイート）**:
  - `G-2`・`G-1`・`M-5` を Stage 0・純ツール双方で網羅する **Suite 117**（`tests/jot_tests_phase7.cpp`、GPU 非使用の決定的 CPU 検証）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）で全 `117 / 117` スイート PASS、`bootstrap_stage1` 不動点＆Linux Peak RSS 予算（`512 / 1,536 KiB`）無劣化、`bootstrap_pure` PASS（22 純 `.jots` プログラム・14 スイート `jottest`）。

---

## [v0.5.2] - 2027-01-02 — LLM・GPU パイプライン実用強化・健全性・PTX 演算パリティ（`S-1`..`S-3`, `G-3`, `V-1`, `D-1`, `D-2a`, `D-3`, `D-4`）

`v0.5.2` では、純 `.jots` LLM 学習・GPU パイプライン実証から得られたフィードバックのうち 9 項目（`S-1`..`S-3`, `G-3`, `V-1`, `D-1`, `D-2a`, `D-3`, `D-4`）を Stage 0 および自己ホスト純 `.jots` ツール群へ完全統合しました。ゼロトラスト Minimal TCB（`JOT-CERT/6`, `JOT-HYBRID/8`, `JOT-PTX-CERT/1`）・Dual-OS 警告 0・Stage 1 クロス OS 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を一切緩和せず維持しています。

### 主な変更点

- **健全性＆モジュラー検証（`S-1`, `S-2`, `S-3`, `V-1`）**:
  - **`S-1`**: Stage 0（`src/jot_desugar.hpp`）および純 `tools/common/desugar.jots` の `proof.stack_bound(auto)` を Win64/SysV 保守フレーム／スピル上界へ強化し、`tools/jotdesugar.jots` に `-I <dir>` および `$JOT_LIB_PATH` 検索パスを追加。
  - **`S-2`**: 同一 `@fn` 内の分岐跨ぎ SSA 重複定義（`ir.dup_ssa`）の関数全体検査と `(first defined at line <L1>)` 診断を Stage 0（`src/jot_tcb.hpp`）および純 `tools/verify/verify_ir.jots` で完全パリティ化。
  - **`S-3`**: `tools/jot.jots` の `jot verify <file> --only <fn>` および透過デシュガー経路で `@import "lib/..."` が確実に解決されるよう修正。
  - **`V-1`**: 純 `tools/jothybrid.jots` および `tools/jot.jots` に `--only <fn>`（`--fn` エイリアス）・`--step-limit <N>`・`--allow-deferred` 転送および CLI ヘルプを追加。
- **PTX 演算パリティ＆UTF-8 BOM 透過処理（`G-3`, `D-1`）**:
  - **`G-3`**: Stage 0（`src/jot_ptx_compiler.hpp`＋`src/jot_ptx_tcb.hpp`）および純 `tools/ptx/`（`ptx_ir.jots` / `ptx_codegen.jots` / `ptx_tcb.jots`）の双方で `flog.fast`（`strict_ieee` での CPU `LogFast` 比 0-ULP 実装＋`bounded_reassoc` での `lg2.approx.f32 * ln2`、`JOT-PTX-CERT/1` の `allow_approx` で厳格ゲート）・各種キャスト（`cast.u32_to_f32`, `cast.u64_to_f32`, `cast.u64_to_f64`, `cast.i64_to_f32`, `cast.u32_to_f64`, `cast.f32_to_u32_trunc`, `cast.f32_to_u64_trunc`, `cast.f64_to_u64_trunc`, `cast.bitcast_{f32_to_u32,u32_to_f32,f64_to_u64,u64_to_f64}`）・`true`/`false`/`const.bool` リテラルを完全対応。
  - **`D-1`**: Stage 0・純パーサ・デシュガー・`jotc_ptx` 字句解析／TCB 全般で UTF-8 BOM（`EF BB BF`）を透過スキップ。
- **記述性＆配布パッケージング（`D-2a`, `D-3`, `D-4`）**:
  - **`D-2a`**: `.github/workflows/release.yml` の Linux/Windows リリースアーカイブへ `kernels/morph/*.jots` を同梱し、`tools/morph/engine.jots` の Windows バックスラッシュ経路探索を修正。
  - **`D-3`**: Stage 0・純 `jotdesugar` に副作用結果の明示破棄構文（`_:T = <rhs>` および `wave.drop(...)`）を追加。
  - **`D-4`**: Stage 0・純 `jotdesugar` に行番号を保持した複数行 `@axiom` / `@fn` シグネチャ結合を追加。
- **敵対的 Suite 116 ＆ Dual-OS 最終検証（全 `116 / 116` スイート）**:
  - 全 9 項目（CPU / Stage 0 PTX / 純 `jotc_ptx` エミュレーションでの `flog.fast` 32 レーン 0-ULP 完全一致を含む）を検証する **Suite 116**（`tests/jot_tests_phase7.cpp`）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）で全 `116 / 116` スイート PASS、`bootstrap_stage1` 不動点＆Linux Peak RSS 予算（`512 / 1,536 KiB`）無劣化、`bootstrap_pure` PASS（22 純 `.jots` プログラム・14 スイート `jottest`）。

---

## [v0.5.1] - 2027-01-02 — 実用フィードバック完遂（`F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`）＆ `M-2` 純 `.jots` `jot probe`／プロファイル駆動ビルド

`v0.5.1` では、`v0.5.0` 実戦投入後に報告された 11 件のフィードバック項目（`F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`）をすべて解決するとともに、ロードマップ **`M-2`** として純 `.jots` 製 Ring-3 シリコン実測ツール（`tools/jotprobe.jots`, `jot probe [--json]`）およびオプトインのプロファイル駆動ビルド（`jot build --cpu native` / `--silicon-profile <host.json>`）を実装しました。ゼロトラスト Minimal TCB・`JOT-HYBRID/8`・Stage 1 クロス OS 自己ホスト不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を一切緩和せず維持しています。

### 主な変更点

- **Stage A — P0 セキュリティ・健全性・ABI 修正（`F-1`..`F-5`）**:
  - **`F-1`**: Windows `cap.proc_spawn` の `.cmd`/`.bat` 起動におけるシェルメタ文字インジェクション（`&`, `|`, `^`, `<`, `>`, `%`, `!`, 改行）を完全遮断。
  - **`F-2`**: `cap.fs_read` / `cap.fs_write` / `cap.mmap_open_ro` / `cap.self_exe_path` の非 ASCII UTF-8 パス完全対応（Windows UTF-8 ↔ UTF-16LE 変換・Linux ネイティブ UTF-8）。
  - **`F-3`**: `tools/jotopt.jots` の容量上限を `65,536` 行 / `4 MiB` へ引き上げ、超過時は無音切断せず `capacity_exceeded` でフェイルクローズ終了。
  - **`F-4`**: `@cap.grant(...)` 付き権限ユニットでも未証明の `ensures` 句を Stage 0・純 `jotverify` 双方でフェイルクローズ拒否。
  - **`F-5`**: 6 引数 C ABI コールバック（`cap.ffi_callback_addr(<fn>)`）の Win64（`[rsp+40]`/`[rsp+48]`）および SysV AMD64（`r8`/`r9`）受け渡しを修正し、ユーザーコールバック上限を 64 へ拡張・`ffi_open` ハンドル重複排除を追加。
- **Stage B — 純ツールパリティ・スケール拡張・標準ライブラリ精度（`R-1`..`R-4`, `C-1`..`C-2`）**:
  - **`R-1`**: `flog.fast`・`vec.shuffle`・`cast.v8f32_{lo,hi}_to_v4f64`・`cast.v4f64_to_v8f32`・ベクトル `bit.shl`/`shr`/`sar`・`cast.f32_to_f16`・`cast.f16_to_f32`・`cast.i32_to_f64` を純 `.jots` ツール群（`jotverify` / `jotbuild` / `jothybrid`）へ完全統合。
  - **`R-2`**: `jothybrid` の 112 リージョン超追跡、`jotbuild` の未使用 `@const` テーブル DCE、`call.table` のコード生成／検証完全パリティを追加。
  - **`R-3`**: `jotdesugar --tree` の一時ファイル `*.ds.tmp.jots` 残留を解消し、128 個超 `@enum` 対応と相対 `@import` パス重複排除（`./leaf.jots` == `leaf.jots`）を実装。
  - **`R-4`**: `lib/strconv.jots` `strconv_parse_f64` の `< 1e-323` 非正規化数および偶数丸めを `std::strtod` 比 0-ULP 完全一致へ修正。
  - **`C-1` / `C-2`**: 補助 `@fn` 付き `@cap.grant(none)` `pe-exe`/`elf-exe` および `region.slice -> cap.*` の `jothybrid` 検証に対応。`jotverify` の型・証明・戻り値・閉スコープ SSA 検査を厳格化しつつベアメタル HAL（`examples/jot_os_kernel_v7.jots`）を維持、`jotbuild`（`ffi_callbacks 65 > 64` 等）・`jothybrid` の容量診断強化および `skills/jot/SKILL.md` 更新を実施。
- **Stage D — `M-2`: 純 `.jots` `jot probe` ＆ オプトインのプロファイル駆動ビルド**:
  - OS システムコール／外部インポート一切なしの Ring-3 CPU 実測命令 `cap.cpu_probe`（`CapOpId 112`, `clock` 権限配下：`CPUID` / `XGETBV(0)` / キャッシュ階層リーフを 128 B レコードへ格納）を Stage 0・`jotverify`・`jotbuild`・`jothybrid` 全層に追加。
  - 純 `.jots` 製 **`tools/jotprobe.jots`**（22 本目の純ブートストラッププログラム、`jotverify` 0 deferred、`jothybrid VERIFIED`）を新設。CPUID トポロジ・AVX2/FMA3/AVX-512/BMI2・L1D/L2/L3 容量に加え、検証済み AVX2 4 並列 `ffma` と L1D 帯域のライブ実測を行い、`gemm_blocking` と `recommended_silicon` を含む `jot.silicon_probe/1` JSON（`jot probe --json`）を出力。
  - Stage 0（`src/jot_main.cpp`）と純ツール群（`tools/jot.jots`＋`tools/jotbuild.jots`）の双方にオプトインの `jot build --cpu portable|native` および `--silicon-profile <host.json>` を統合。既定の `jot build` はこれまで通り **決定的・ビット完全一致のポータブル AVX2**（`default == --cpu portable`）を維持し、`--cpu native` / `--silicon-profile` 指定時はプロファイルをフェイルクローズ検証して `JOT-AOT/1`（`record_sha256=` 保護対象）に `silicon_profile=...` を記録、同一の `jothybrid` で機械語検証を通過。
- **敵対的 Suite 115 ＆ Dual-OS 最終検証（全 `115 / 115` スイート）**:
  - `F-1`..`F-5`, `R-1`..`R-4`, `C-1`..`C-2`, `M-2` を Stage 0・純ツール双方で網羅する **Suite 115**（`tests/jot_tests_phase7.cpp`）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）で全 `115 / 115` スイート PASS、`bootstrap_stage1` 不動点＆RSS 予算無劣化、`bootstrap_pure` PASS（22 純 `.jots` プログラム・14 スイート `jottest`）。

---

## [v0.5.0] - 2027-01-01 — 大規模アプリ健全性・スケール拡張・ネイティブ OS/FFI・SIMD/最適化 ＆ Glaux 39.4 万行実践事例

`v0.5.0` では、約 39.4 万行規模の純 `.jots` ネイティブ AI DAW（**Glaux**）移植検証で得られた 13 件の総合フィードバック（`S-1`..`S-6`, `P-1`..`P-4`, `D-1`..`D-3`）およびマイクロアーキテクチャ最適化の土台 **`M-1`** を全項目完遂しました。ゼロトラスト Minimal TCB・`JOT-HYBRID/8`・Stage 1 クロス OS 自己ホスト不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）・Linux Peak RSS 予算（`<= 768 KiB` / `<= 1,800 KiB`）を一切緩和せず維持しています。

### 主な変更点

- **Stage 1 — P0 検証・デシュガー健全性（`S-1`..`S-5`, Suite 111）**:
  - **`S-1`**: 動的 `region.slice_mut` のオフセット／長さ SMT 境界検証および `const.load` 動的境界検証の Stage 0 / 純 `jotverify` パリティ。
  - **`S-2`**: 純粋ユニットでの `ensures` 句フェイルクローズ化（未検証の `ensures` を黙って通過させず確実に拒否）。
  - **`S-3`**: `cap.win_present` フレームバッファサイズ境界検査（`width * height * 4 <= len`）を Stage 0 および純 `jotverify`/`jothybrid` に統合。
  - **`S-4`**: `tools/hybrid/tier1_emu.jots` への厳密 BigInt IEEE-754 浮動小数点・`ffma` エミュレーション実装（ハードウェア FMA3 との 1-ULP 境界丸め差異を解消）。
  - **`S-5`**: `jotdesugar` の 4,096 定数上限対応、`eval()` の単項 `-` 対応、および `@import` ツリー全体を再帰展開する `--tree` モードを追加。
- **Stage 2 — 受入パリティ・到達不能 `@fn` DCE・スケール上限拡張（`S-6`, `P-1`, Suite 112）**:
  - **`S-6`**: `fexp.fast`・多値 `wave.case`・`wave.for`・数値キャスト（`cast.u32_to_f64` / `cast.i64_to_f32` / `cast.bf16_to_f32` / `cast.f32_to_bf16`）の Stage 0 / 純ツール完全パリティ。
  - **`P-1`**: `jotbuild` への到達可能性ベース DCE（未使用 `@fn` 除去）および大規模アプリ向け上限拡張（256 `@import`・呼び出し深さ 64 / 累計スタック 64 KiB・28K シンボル・`jothybrid` 32 MiB スクラッチバンク）。
- **Stage 3 — ネイティブ OS/GUI 能力 ＆ 実用 FFI（`P-2`, `P-3`, Suite 113）**:
  - **`P-2`**: 公式スタンドアロンサンプル（`app_standalone_desktop`, `app_standalone_bf16_mmap`）全通過、`cap.win_audio_write` ステレオ PCM リング対応、UTF-8 パス・排他ファイルロック・非拘束読取専用 `mmap`、新設 `cap.self_exe_path`（`CapOpId 111`）、最大 20 並列子プロセス＆`.cmd` 起動対応（`cap.proc_spawn`）。
  - **`P-3`**: 任意ユーザー `@fn` を直接 C ABI コールバック化できる `cap.ffi_callback_addr(<fn_name>)`（Stage 0 / `jotverify` / `jotbuild` / `jothybrid` 全対応）、Windows FFI 512 シンボルスロット＋重複排除、および `cap.last_error()` での `GetLastError()` 保持。
- **Stage 4 — 最適化・SIMD/コード生成・診断・標準ライブラリ（`P-4`, `M-1`, `D-1`..`D-3`, Suite 114）**:
  - **`P-4` / `M-1`**: `tools/jotopt.jots` の `const.load` 誤 LICM および 1,024 文字超の長行切断バグを修正、`eval()` の冗長 `+ 0.0` / `+ 0` を除去（`-0.0` 符号ビットは `fmul(%x, 1.0)` で厳密保存）、`vec.shuffle`・`splat<8,u32>`・ベクトル `bit.shl`/`shr`/`sar`・`cast.v8f32_{lo,hi}_to_v4f64`・`cast.v4f64_to_v8f32`・`flog.fast`（`f32` & `v<8,f32>`）・10 命令ブランチレス 0-ULP `u64_to_fp`・`cmp.*(lit, lit)`・`cast.bitcast_u64_to_f64(lit)`・定数 `wave.if` デッドアーム除去（`if_const`）を統合。
  - **`D-1`**: `jothybrid` で `@cap.grant(none)` スタンドアロン `pe-exe`/`elf-exe` 検証（`em_direct` の `r9 = &KernelCtx` 自動初期化）、`test reg, reg`＋`jb` 0-trip `wave.for` 認識、既定ステップ上限引上げ（IR `3M -> 10M` / 機械語 `12M -> 40M`）、`tcb.inst_limit`（>262,144 命令）明示化、全差分実行の上限枯渇時に誠実な `tier1.step_limit` / `cap.call_budget` を出力。[docs/JOTHYBRID_MOCK_SPEC.md](docs/JOTHYBRID_MOCK_SPEC.md) に決定論 OS モック仕様を文書化。
  - **`D-2`**: 実用診断の大幅改善（`ir.unknown_callee` で欠落関数名表示、`jotbuild` `ERROR 5` で `dll/elf-so requires @cap.grant(none)` 明示、`ERROR 8` で超過 `fn=<name>` 明示）、`@import` 越境推移的 `proof.stack_bound(auto)`、定数専用 `@import` ファイル対応、`utf8("...")` 内生 UTF-8 の自動 `\xNN` エスケープ、`proof.bounds(...)` の引数／定数左辺許可、到達不能 `@fn` への `ir.cap_ungranted` 誤報解消、純ツールの `@const` 256 KiB / `local.buf` 8 KiB（フレーム 16 KiB）拡張。
  - **`D-3`**: `lib/strconv.jots` の `strconv_parse_f64` を 128-bit Eisel-Lemire（`imul.hi_u64` 192-bit 乗算・偶数丸め・非正規化数対応・`std::strtod` 比 0-ULP 完全一致・`jotverify` 0 deferred）へ刷新、`tools/verify/sat_smt.jots` の `region.slice[_mut]` 長さモデリングにより `region.slice_mut`＋`cap.arena_{read,write}` の 0-deferred 証明を達成。
- **ドキュメント・実践ユースケース**:
  - `README.md` / `README.ja.md` に **Glaux AI DAW**（約 39.4 万行・462 ファイル・29 検証済みユニット）の純 `jot` 実装事例と比較図版（`docs/assets/jot-case-study-glaux.svg`）を掲載。
  - `docs/ROADMAP.md` に `v0.5.x` マイクロアーキテクチャ特化・`@silicon` 活用ロードマップ（`M-2`..`M-5`：純 `jot probe --json`、`--cpu native`/`--silicon-profile`、`@silicon[...]` 実パラメータ化＋AVX-512 段階対応、`jot specialize`、`jot morph` 汎用 API）を明記。
- **Dual-OS 最終検証（全 `114 / 114` スイート）**:
  - Windows MSVC（`/W4 /WX` 警告 0）：全 `114 / 114` スイート PASS、`bootstrap_pure.ps1` PASS（21 純 `.jots` プログラム・14 スイート `jottest`）。
  - Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0）：全 `114 / 114` スイート PASS、`bootstrap_stage1.sh` クロス OS 不動点＆RSS 予算 PASS、`bootstrap_pure.sh` PASS。

---

## [v0.4.13] - 2026-12-29 — Stage F: 開発体験・診断・`@fn` 全体最適化（`D-1`, `D-2`, `D-3`）

`v0.4.13` では `JOT_FEEDBACK_V049.md` ロードマップ最終段の Stage F（**`D-1`** `jothybrid` 8192 cap 上限・専用 `cap.call_budget` 診断・`--fn <name>` 実差分実行、**`D-2`** MSB=1 大 `u64` 定数・推移的 `proof.stack_bound(auto)`・`@import` 越境 `@const`/`@enum`/`@layout` 共有・純 `jot verify`/`jot build` の透過自動デシュガー・`cast.f32_to_u64_trunc`＋`region.slice[_mut]` パリティ・`jotbuild` 空白/`call_depth > 64` 診断改善、**`D-3`** `jotopt` の `@fn` 全体 DCE/LICM およびデシュガー後 `axiom_digest` 整合）を完遂し、全 12 課題（`V-1`..`V-5`, `A-1`..`A-4`, `D-1`..`D-3`）を完了しました。Stage 1 クロス OS 不動点および Minimal TCB / `JOT-HYBRID/8` の厳格基準を一切緩和していません。

### 主な変更点

- **`D-1` `jothybrid` 8192 cap 上限＆`--fn <name>` 実差分実行**:
  - `tools/hybrid/tier1_emu.jots` の Tier 1 権限呼び出し上限を `4096 -> 8192` へ引き上げ、超過時に `cfg.zero_trip` と誤認させない専用診断 `cap.call_budget`（`"capability call budget exceeded (8192)"`、`tools/hybrid/bin_extract.jots`）を追加。
  - `--fn <name>` 指定時のモジュラー検証で対象関数に対する Tier 1 実差分実行（`min(budget, 8)` 回、`diff_runs > 0`）を稼働。
- **`D-2` インライン自動デシュガー・推移的自動スタック・`@import` 越境シュガー・`cast.f32_to_u64_trunc`＋`region.slice[_mut]`・診断改善**:
  - **`D-2a` 大 `u64` 定数**: `src/jot_desugar.hpp` と `tools/common/desugar.jots` を修正し、`0xFFFFFFFFFFFFFFFF` や `0x8000000000000001` 等の MSB=1 `u64` 定数を負値ではなく符号なし 10 進リテラルへ展開。
  - **`D-2b` 推移的 `proof.stack_bound(auto)`**: 固定値 `1024 B` を廃し、`local.buf` フレームサイズ・多段呼び出し先のスタック上限・安全マージンを合算する 3 パス呼び出しグラフ解析（`ds_pass4_stack`、`src/jot_desugar.hpp`）を実装。
  - **`D-2c` `@import` 越境 `@const`/`@enum`/`@layout` 共有**: Stage 0（`src/jot_desugar.hpp`, `src/jot_ir.hpp`）および純 `tools/jotdesugar.jots` に再帰的 `@import` シュガー宣言収集を追加し、インポート元モジュールの定数・列挙・レイアウトをインポート先で透過展開。
  - **`D-2d` 純 `jot` 透過自動デシュガー**: `tools/jot.jots` の `jo_cverify` / `jo_build` に `jo_ds_maybe` / `jo_ds_cleanup` を統合し、手動 `jotdesugar` なしでシュガー入り `.jots` を直接 `verify`/`build` 可能化（一時 `.ds.tmp.jots` を自動清掃）。
  - **`D-2e` `cast.f32_to_u64_trunc`＆`region.slice`/`region.slice_mut` パリティ**: Stage 0（`src/{jot_wave_compiler,jot_hybrid_verify,jot_arm64_wave_compiler}.hpp`）と純ツール群（`tools/build/{lexer,codegen_x64}.jots`, `tools/verify/{vlib,sat_smt,verify_bounds,verify_scalar_bounds}.jots`, `tools/hybrid/{bin_extract,tier1_emu}.jots`）のすべてで飽和 `cast.f32_to_u64_trunc` とゼロオーバーヘッド `region.slice[_mut]` コード生成・可変性／SMT 境界証明・実行時スライスリダイレクトを統一実装。
  - **`D-2f` `jotbuild` 診断改善**: `tools/build/emit_exe.jots` の `stack=... B > limit=... B` / `wcet=... > budget=...` 末尾スペース欠落を修正し、専用スロット `Work[121174]` により `(call_depth=<N> > 64) ` を明示出力。
- **`D-3` `@fn` 全体最適化 `jotopt`＆デシュガー後 `axiom_digest` 修正**:
  - 純 `.jots` `tools/jotopt.jots` のバッファ上限を `262144` バイト / `2048` 行へ拡張し、行頭 `@axiom `・ブレース深度追跡・全サイズ SHA-256 による `jo_hash_axiom` を修正するとともに、`@wave` だけでなく全 `@fn` ブロックに対して不要純計算除去（DCE）およびインデント非依存 LICM（`jo_dce_block`, `jo_licm_hoist`）を実行。
- **敵対的 Suite 110（全 110 スイート）**:
  - **Suite 110**（16 項目：`D-1a/b/c`, `D-2a/b/c/d/e/f`, `D-3` を Stage 0・純ツール・実ネイティブ実行・敵対的拒否のすべてで検証）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0・Suites 110/109/108/107/106/105/85/57 PASS）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0・Suites 110/109/108/107/106/105/85/57 PASS・`bootstrap_pure.sh` **76/76 PASS**・クロス OS Stage 1 不動点一致）を確認。

---

## [v0.4.12] - 2026-12-29 — Stage E2: ネイティブ GUI/音声拡充・`jothybrid` `win`/`mmap`/`atomic` 対応・実用外部 FFI（`A-2`, `A-3`）

`v0.4.12` では `JOT_FEEDBACK_V049.md` ロードマップの Stage E2（**`A-2`** 9 種ネイティブ入力イベント・リアルタイム OS PCM 音声再生＆ペーシング・純 `.jots` `jothybrid` の `win`/`mmap`/`atomic` 検証・公式サンプル全対応、**`A-3`** 12 引数混合型 FFI・境界検査付きリージョンポインタ・C ABI コールバック・関数ポインタ呼び出し）を完遂しました。Stage 1 クロス OS 不動点および Minimal TCB / `JOT-HYBRID/8` の厳格基準を一切緩和していません。

### 主な変更点

- **`A-2` リッチ GUI/音声・`jothybrid` の `win`/`mmap`/`atomic` 検証・公式サンプル全対応**:
  - `cap.win_*` を Stage 0（`src/jot_cap_native.hpp`）およびスタンドアロン零 libc AOT（`src/jot_aot_exe_runtime.hpp`、`tools/build/emit_exe.jots` の `DISPATCH_EXT2_{WIN,LINUX}` 再生成）の双方で拡張：9 種入力イベント（`KeyDown`/`KeyUp`/`MouseMove`/`MouseDown`(L/R/M)/`MouseUp`/`Quit`/`Char`(`WM_CHAR`+`TranslateMessage`)/`MouseWheel`/`Resize`＋Shift/Ctrl/Alt 修飾キー）および 48 kHz 16-bit モノラル実 OS 音声再生（Windows 遅延ロード `winmm.dll` `waveOut*`、Linux 遅延ロード `libasound.so.2` ALSA `snd_pcm_*`）＋決定論リアルタイムペーシング（`flags & 2`、Win32 `Sleep` / Linux `SYS_nanosleep`、`flags == 1` ヘッドレス高速維持）。
  - 純 `.jots` `jothybrid`（`tools/hybrid/{bin_extract,x64_dec,tier1_emu,tier2_smt}.jots`）に `win`（`1<<18`, ops `72..76`）・`mmap`（`1<<19`, ops `77..80`）・`gpu`（`1<<20`）・`atomic`（`kCapParallel`, ops `81..82`）・FFI 拡張 ops `107..110` を全 3 層（Tier 1 差分・Tier 2 QF_BV 権限証明・Tier 3 CFG/停止性）へ統合し、未付与・改ざん `@cap.grant` を確実に拒否。
  - `tools/build/codegen_x64.jots` に `cast.bf16_to_f32` / `cast.f32_to_bf16`（`gen_bf16`）を実装し、`examples/app_standalone_bf16_mmap.jots` を純 `jotbuild` でエンドツーエンド生成・実行可能化。公式 5 サンプル（`app_standalone_desktop`, `app_standalone_bf16_mmap`, `app_stdlib_pack`, `app_native_desktop`, `app_native_llm`）すべてを検証。
- **`A-3` 実用外部 C ABI FFI（`CapOpId 107..110`・明示的アンタラスト境界）**:
  - Stage 0（`src/{jot_ir,jot_aot_emit,jot_cap_io,jot_hybrid_verify,jot_aot_exe_runtime}.hpp`）および純 `.jots` ツール群（`tools/verify/{vlib,verify_ir,sat_smt}.jots`, `tools/hybrid/`, `tools/build/{lexer,emit_exe,jb}.jots`）へ 4 命令を追加：
    - `cap.ffi_call_ex(sym, Args, argc, fp_mask)` / `cap.ffi_call_ptr(fn_ptr, Args, argc, fp_mask)`：最大 12 引数の整数/`f64` XMM/ポインタ混在呼び出し（Win64 + SysV AMD64）および `f64` XMM 戻り値（`fp_mask >> 63`）＋スタンドアロン零 libc Win64 AOT ディスパッチ。
    - `cap.ffi_region_ptr(Reg, byte_off, byte_len)`：書込み可能リージョン境界検査付き生ポインタ抽出（空スライス時の領域帰属検証＋Stage 0・純 `jotverify` 双方でのビット精密 SMT スライス境界証明）。
    - `cap.ffi_callback_addr(mode)`：OS の `qsort` 等へ直接渡せる認定 C ABI トランポリン 4 種（`0: cmp_i64_asc`, `1: cmp_i64_desc`, `2: cb_add2`, `3: cb_store_ctx`）。
  - Suite 109 で捕捉した `tools/verify/sat_smt.jots` の実健全性ギャップ（`VL_TEXT` 上限 `22294 -> 23385` 残存および `'r'`/`'w'` スライス署名に対する無条件 SMT 境界クエリ発行）を根本修正。
- **敵対的 Suite 109（全 109 スイート）**:
  - **Suite 109**（Windows 31 項目・Linux 28 項目：9 種ウィンドウイベント、Stage 0 / スタンドアロン AOT リアルタイム音声ペーシング、純 `jothybrid` の `win`/`mmap`/`atomic` 検証＆権限改ざん拒否、公式 5 サンプル、実 OS `pow`/`snprintf`/`qsort`/コールバック/`ffi_call_ptr`/静的 OOB 拒否＋純 `.jots` スタンドアロン FFI `pe-exe` 実行）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0・Suites 109/108/105/99/57 PASS・`bootstrap_pure.sh` **76/76 PASS**・クロス OS Stage 1 不動点一致）を確認。

---

## [v0.4.11] - 2026-12-29 — Stage E1: スケール上限拡張・マルチユニット `.jotg` 単一バイナリ結合・全 32 標準ライブラリ検証合格（`A-1`, `A-4`）

`v0.4.11` では `JOT_FEEDBACK_V049.md` ロードマップの Stage E1（**`A-1`** スケール上限＆マルチユニット `.jotg` 単一実行ファイルビルド、**`A-4`** ホスト向け `lib/*.jots` 全 31 モジュール 0-deferred 合格＋`net_baremetal` 修正＋`<exe_dir>/lib/` 自動解決＋`vfont`/`gfx2d` 修正）を完遂しました。`stage1/` は無変更のまま維持し、クロス OS 不動点および Linux Peak RSS 予算を完全保持しています。

### 主な変更点

- **`A-1` スケール上限拡張＆マルチユニット `.jotg` 単一バイナリ結合ビルド**:
  - `tools/build/`（`jotbuild`）のメモリマップを `.jotmap` 領域と完全分離しつつ大幅に拡張：`slots` `480 -> 2,048`、`ir_alloc` `2,040 -> 3,500`、`new_vreg` `512 -> 1,024`（16 語干渉行列）、`local.buf` `4 -> 16`、`@const` テーブル `255 -> 1,024`、定数プール `256 KiB -> 1.5 MiB`、`abi.call_graph` `max_depth` `16 -> 64`（Stage 0 `src/jot_tcb.hpp` `kCallGraphMaxDepth = 64` と同期）、`e_jump` を `Out[470016]` へ分離。
  - `tools/hybrid/`（`jothybrid`）の上限を関数 `256 -> 2,048`・呼び出し深度 `16 -> 64` へ拡張。静的 `@axiom` 領域が Tier 1 ページバンク（7.27 MiB）を超過する場合は正確な `tier1.unsupported`（依然 `REJECTED`）へ分類し、`tools/hybrid/x64_dec.jots` の合流点における `rbp` `fp_valid` 追跡を健全な標準データフロー meet（`sp_depth` 不一致は従来通り厳格拒否）へ改善して Linux `elf-so` `std/x509` の誤検出を解消。
  - `tools/jot.jots` に `jo_graph_link_exe` / `jo_g_merge_pass` を実装し、`jot build app.jotg --format pe-exe|elf-exe -o app` で DAG 検証（`jotlink`）→ 依存ユニットの `@import`/`@const`/`@type`/`@fn` 統合 → `jotverify` 厳格検証 → 単一ネイティブ実行ファイル生成まで一貫実行可能に。
- **`A-4` 全 32 `lib/*.jots` 検証合格（0 refuted / 0 deferred）・`<exe_dir>/lib/` 自動解決・`vfont`/`gfx2d` 修正**:
  - 全 32 モジュールを監査・修正（`bytes`, `cli`, `deflate`, `regex`, `sort`, `spatial`, `tls13`, `x509`, `fft`, `https_client`, `vfont`, `gfx2d`、およびベアメタル `lib/net_baremetal.jots` の実 `u64` ラップ境界バグ 6 件）。ホスト向け **31/31 全モジュール**が 0-deferred 厳格 `jotverify` に合格（主要モジュールは Windows `dll` / Linux `elf-so` 双方で `jotbuild`＋`jothybrid` VERIFIED）。`jotos`・`cli_zpack`・`app_kvdb` の旧 `--allow-deferred` を撤廃。
  - `lib/vfont.jots` の `'3'` グリフ数 1 ズレ（`'4'..'M'` シフト・`'G'`/`'L'`/`'K'` 破損）および `'0'` 閉鎖を修正し `vfont_draw_text_long`（`max_steps = 1024`）を追加。`lib/gfx2d.jots` の `gfx_rect`（`512 -> 4096`）・`gfx_clear`（`65536 -> 16777216`）・`gfx_line`（`1024 -> 4096`）拡張と `gfx_text` を追加。
  - `tools/jot.jots` に `<exe_dir>/lib/`・`<parent>/lib/` 自動探索（`jo_pack_auto_incs`）、`tools/jotlink.jots` に `-I` / `JOT_LIB_PATH` / `std/` 正規化を追加し、`-I` や環境変数なしで `@import "std/..."` が即座に動作。
- **敵対的 Suite 108（全 108 スイート）**:
  - **Suite 108**（48 項目：616 関数・深度 32・900 命令/関数・400 生存 SSA・500 `@const`＋540 KiB プール・全 31 標準ライブラリ厳格検証・`vfont`/`gfx2d` 実描画・隔離 `<exe_dir>/lib/`＋`.jotg` 単一 exe 結合実行）を追加。
  - Windows MSVC（`/W4 /WX` 警告 0・**108/108 全スイート PASS**）および Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0・Suites 108/107/99/95/58/56 PASS・`bootstrap_pure.sh` **76/76 PASS**・クロス OS バイナリ SHA-256 完全一致）を確認。

---

## [v0.4.10] - 2026-12-29 — Stage D: P0 検証・コード生成サウンドネス修正（`V-1`..`V-5`）

`v0.4.10` では外部実戦検証レポート（`JOT_FEEDBACK_V049.md`）で報告された P0 サウンドネス＆ツール間パリティ課題 **5 件すべて（`V-1`..`V-5`）** を、Minimal TCB・`JOT-HYBRID/8` の検証基準を一切緩和することなく Stage 0（`src/`）および純 `.jots` 自己ホストツール群（`stage1/`, `tools/`）の双方で根本修正しました。

### 主な変更点

- **`V-1` 構造体リージョン境界検証（`ir.elem_bounds`）**:
  - Stage 0（`src/jot_tcb.hpp`）および純 `.jots`（`tools/verify/{verify_bounds,verify_scalar_bounds,vlib}.jots`）のスカラ境界検査に `struct.load_field` / `struct.store_field` / `struct.load_elem` / `struct.store_elem` を統合し、`region<StructTy, N>` の行添字（定数・動的とも）に対する静的境界検査を厳格化。
  - 新設検査により `kernels/ode_rk4_nbody_f64.jots` 内の `Bd:region<Body, M>` に対する `proof.bounds(%i < M)` / `proof.bounds(%j < M)` 欠落（実バグ）を自動検出し補完。
- **`V-2` `local_arg` 残留スロット誤参照によるスタック窓誤判定の修正（`stage1/`, `tools/build/`）**:
  - `stage1/codegen_x64.jots` および `tools/build/codegen_x64.jots` の `local_arg` に `OP_OPERANDS[kw]` ルールを渡すよう修正し、`id == 74`（`cap.win_poll_event`）を固定長ローカルに追加するとともに、長さオペランドを持たない命令が `Work[96..100]` の前命令残留定数を誤読しないよう `%has_len` でゲート。
  - クロス OS ビット完全一致の新 Stage 1 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を確認：`pe-exe: 18be8249...` / `elf-exe: 85fcf75f...`。
- **`V-3` `eval(...)` デシュガラ厳格化（`/`・`%`・指数表記・構文エラーのフェイルクローズ）**:
  - Stage 0（`src/jot_desugar.hpp`）および純 `.jots`（`tools/common/desugar.jots`, `tools/jotdesugar.jots`）双方で整数 `/`（`udiv.checked`/`sdiv.checked`）と `%`（`urem.checked`/`srem.checked`、浮動小数点では拒否）および `1e-3 -> 1.0e-3` 指数表記正規化を実装。
  - 純 `jotdesugar` で未対応演算子（`&&`, `||`, `==`, `!=`, `<`, `>`）・浮動小数点 `%`・括弧不一致等をサイレント変換せず終了コード `2` で明確に拒否するよう厳格化。
- **`V-4` `ensures` 事後条件の厳格検証＆希少入力トリガ反証**:
  - Stage 0（`src/jot_tcb.hpp`）および純 `.jots`（`tools/verify/{verify_scalar_bounds,vlib}.jots`）の `ensures` 検証を強化し、純粋ユニットの含意（`=>`）および `<ident> <relop>` における未定義識別子を拒否（`ir.ensures_unknown_ident`）、`ensures result <relop> <num>` の虚偽契約を反証（`ir.ensures_false`）、さらに `@wave` 内リテラル定数（例：`12345.5`）をシミュレータ初期入力へ自動シードして希少分岐バグを検出。
- **`V-5` 未知呼び出し先拒否・単体 `jothybrid` 0-deferred 既定化・`.jotmap` 判定不変性**:
  - Stage 0（`src/jot_tcb.hpp`）および純 `tools/verify/verify_ir.jots` で未宣言 `@fn` を指す `call.direct` を到達不能関数内も含め `ir.unknown_callee` で拒否。
  - 単体 `tools/jothybrid.jots` でも `jotverify` と同様に `deferred > 0` を既定拒否（明示的 `--allow-deferred` 指定時のみ許可）とし、`verify_scalar_bounds.jots` に `vb_scan_caps` / `vb_scan_consts` を追加して `@cap.grant`・`@const` 解決を `jotverify` と完全一致化。さらに `.jotmap` 自動読込（`hm_auto`）を `hy_tiers` 完了後へ移設し、`.jotmap` 有無で `tier1_emu` が参照する `O` バッファ（`.rodata`）が破壊され判定が反転するバグを根絶。
- **敵対的 Suite 107（全 107 スイート）**:
  - `V-1`..`V-5` を Stage 0・純 `.jots` 双方で網羅検証する **Suite 107**（44 項目）を追加。Windows MSVC（`/W4 /WX` 警告 0・**107/107 全スイート PASS**）・Linux WSL2 GCC 14.3（`-Wall -Wextra -Werror` 警告 0・Suites 107/106/103/56 PASS・`bootstrap_pure.sh` **76/76 PASS**・クロス OS 不動点ビット完全一致）を確認。

---

## [v0.4.9] - 2026-12-29 — Stage C: 保守性シュガー（`L-1`）・記述性＆仕様明確化（`L-2`）・LICM ＆実用標準ライブラリ（`linalg`/`strbuf`/`fft`）＆実行トレース（`L-3`）

`v0.4.9` では外部実装フィードバックに基づくロードマップの最終段階 Stage C（**`L-1`・`L-2`・`L-3`**）を、Minimal TCB・`JOT-HYBRID/8` の検証基準を一切緩和することなく Stage 0（`src/`）および純 `.jots` 自己ホストツール群（`tools/`, `lib/`）の双方で完遂しました。

### 主な変更点

- **決定論的サーフェス・デシュガラ（`L-1`・`L-2`）— TCB 外の非信頼前処理パス**:
  - Stage 0 `src/jot_desugar.hpp`（正規 `.jots` 向けゼロオーバーヘッド高速バイパス付き・最小 Genesis 種からは除外）および純 `.jots` `tools/common/desugar.jots`＋第 21 の純 `.jots` 独立ツール `tools/jotdesugar.jots`（統一ドライバー `jot desugar` へ統合）を実装。
  - **`L-1` 保守性シュガー**：文字列外の `//` 行コメント、`@const u64|i64|u32|i32 NAME = <int>`、`@layout Name { field: offset, ... }`（`Name.SIZE` 自動生成）、`@enum Name { A = 0, B, ... }`、`@slice Name = Base[off, len]`（`BASE`/`LEN`/`END`）、`@const f32|f64 TBL = [...]`（IEEE-754 LE hex テーブル化）、および要素添字 `const.load<f64|f32>(TBL, idx)` → `const.load<u64|u32>`＋`cast.bitcast_*` 展開。
  - **`L-2` 記述性＆仕様明確化**：`%r:T = eval(<infix>)`（決定論的優先順位付き中置式展開・`f32`/`f64` は厳密左結合 IEEE-754）、`%u:u32 = cast.f64_to_u32_trunc(x)`（全 6 バックエンドでビット完全一致する 5 命令飽和展開）、直接引数 `wave.switch (param)`、複数値 `wave.case v1, v2 { ... }`（複製アーム内ローカル SSA の `__c<k>` 自動リネーム付き）、`proof.stack_bound(auto)` 推移的コールグラフ推論、および `skills/jot/SKILL.md` への `const.load<T>(TBL, idx)` 要素添字仕様明文化。
- **証明付き LICM・新実用標準ライブラリ 3 モジュール・ソース行トレース（`L-3`）**:
  - **`L-3a` 証明付き LICM**：Stage 0 `src/jot_wave_superopt.hpp`（`apply_licm_pass` / `egraph_licm` 候補）および純 `.jots` `tools/jotopt.jots`（`jo_licm_hoist`：`JOT-SUPEROPT/1` `axiom_digest` を固定したまま純粋ループ不変式を `wave.for`/`wave.while` 外へ巻上げ）を実装。
  - **`L-3b` 実用標準ライブラリ拡充（`lib/`、29 → 32 モジュール）**：`lib/linalg.jots`（`dot`/`norm2`/`axpy`/`matvec`/`matmul`/`solve2x2`/`solve3x3`）、`lib/strbuf.jots`（ブランチレス定数時間バウンド文字列ビルダ＋10進／16進整形）、`lib/fft.jots`（in-place 基数 2 Cooley-Tukey FFT/IFFT）を追加。いずれも純 `jotverify` **0 deferred**・`JOT-HYBRID/8` 全 3 層 VERIFIED＋実機精度テスト合格。
  - **`L-3c` 実行行トレース（`--trace-lines`）**：`jot run --trace-lines`（`src/jot_main.cpp`）を追加し、テキスト（`[trace-lines]`）および JSON（`"trace_lines":[...]`）で関数／PC／ソース行スパンを出力。
- **敵対的 Suite 106（全 106 スイート）**:
  - Stage 0・純 `.jots` 双方で `L-1`〜`L-3` を網羅検証する **Suite 106**（14 項目）を追加。Windows MSVC（`/W4 /WX` 警告 0・**106/106 全スイート PASS**・`bootstrap_pure.ps1` PASS）・Linux GCC 14.3（`-Wall -Wextra -Werror` 警告 0・**21 純 `.jots` プログラム**・`bootstrap_pure.sh` **76/76 PASS**・クロス OS Stage 1 不動点 `pe-exe: f0993d0b...` / `elf-exe: b4d20445...` ビット完全一致）を確認。

---

## [v0.4.8] - 2026-12-29 — Stage B2: モジュラー `jothybrid`（`--fn`/`--step-limit`/`.jotmap` PC 帰属）＆ 動的ネイティブライブラリ FFI（`@cap.grant(ffi)`）

`v0.4.8` では Stage B2 の大規模検証スケーラビリティ・ネイティブ相互運用マイルストーン（**`T-1`・`P-2`**）を Stage 0（`src/`）および純 `.jots` 自己ホストツール群（`tools/`）の双方で実装・検証しました。

### 主な変更点

- **モジュラー検証・ステップ上限指定・`.jotmap` PC 帰属（`T-1`）**:
  - Stage 0（`src/jot_cli.hpp`, `src/jot_main.cpp`, `src/jot_hybrid_verify.hpp`）、純 `.jots` `tools/jothybrid.jots`、`tools/hybrid/{tier1_emu,tier3_cfg}.jots`、および統一ドライバー `tools/jot.jots` に、`--fn <name>`（TCB・Tier 2 SMT・Tier 3 CFG 検証を維持したまま関数単位でモジュラー検証し、未知関数は `modular.unknown_fn` で拒否）、`--step-limit <N>`（Tier 1 ステップ予算の上書き）、`--map <file.jotmap>`（および `<binary>.jotmap` 自動検出）を追加。
  - 純 `.jots` `jothybrid` が `JOT-MAP/1` バイナリマップを復号し、機械語 PC 診断へ `(<file>:<line> in <fn>)`（テキスト）および `"fn"`/`"file"`/`"line"`（JSON）のソース帰属を自動付与。
  - 統一 `jot verify` が中間バイナリと同時に `.jotmap` を生成し、PC 診断のソース行帰属を既定で有効化。
- **動的ネイティブライブラリ FFI（`@cap.grant(ffi)`）＆ 信頼境界の明示（`P-2`）**:
  - `cap.ffi_open`, `cap.ffi_sym`, `cap.ffi_call_u64`, `cap.ffi_close`（`CapOpId 103..106`, `kCapFfi`）を Stage 0（`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_aot_exe_runtime.hpp`）および純 `.jots` ツール群（`tools/build/`, `tools/verify/`, `tools/hybrid/`）へ一貫実装。世代番号付きハンドル管理・`ffi_close` 時の派生シンボル自動無効化（クローズ後呼び出しを `cap.bad_handle` で拒否）・サンドボックス相対パス検査・再入ガードを完備。
  - Stage 0 `jot run` で Windows（`LoadLibraryA`/`GetProcAddress`/`FreeLibrary`）および Linux（`dlopen`/`dlsym`/`dlclose`）の実機実行に対応。さらにスタンドアロンゼロ libc `pe-exe`（`DISPATCH_EXT2_WIN` / `emit_dispatch_v048`）でもライブ DLL 呼び出しを実装（静的ゼロ libc `elf-exe` はフェイルクローズ `kErrFfiDenied`）。
  - 全検証器（`jot verify`, `jotverify`, `jothybrid`）で `@cap.grant(ffi)` 付与ユニットに対し `[trust] UNTRUSTED FFI BOUNDARY`（テキスト）および `"trust_boundary":"untrusted_ffi"`（JSON）を明示出力。
- **敵対的 Suite 105（全 105 スイート）**:
  - Stage 0・純 `.jots` 双方で `T-1`・`P-2`（ライブ `.dll`/`.so` ロード＆クローズ後拒否含む）を検証する **Suite 105**（Windows 20 項目 / Linux 17 項目）を追加。Windows MSVC（`/W4 /WX` 警告 0）・Linux GCC 14.3（`-Wall -Wextra -Werror` 警告 0）・Stage 1 不動点（`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`）・14 スイート `bootstrap_pure.{ps1,sh}` 全 PASS を確認。

---

## [v0.4.7] - 2026-12-29 — Stage B1: 純 `.jots` `mmap`/`atomic` AOT・標準ライブラリ同梱（`-I`/`std/`）・引数個数/数値診断統一・シンボル `urem` 補題＆ループ無し/未使用関数対応

`v0.4.7` では Stage B1 の開発体験・自己完結性マイルストーン（**`P-1(mmap)`・`P-3`・`T-2`・`T-3`・`T-4`**）を Stage 0 および純 `.jots` 自己ホストツール群の双方で実装・検証しました。

### 主な変更点

- **純 `.jots` スタンドアロン `cap.mmap_*`・`cap.atomic_*` AOT ＆ 対応表整備（`P-1`）**:
  - `tools/build/{lexer,parser,codegen_x64,emit_exe,jb}.jots` に `mmap` 権限、`cap.mmap_{open_ro,size,read,close}`（`77..80`）、`cap.atomic_{add,cas}`（`81..82`）、および統合 `DISPATCH_EXT2_{WIN,LINUX}`（`v038`＋`v033`＋`v016`、`ExeConstV016`・64 バイト NOP 末尾整列）を実装。
  - `tools/verify/vlib.jots` の `atomic_add`/`atomic_cas` 権限ビット誤り（`kCapParallel`）を修正し、`README.md` / `README.ja.md` に Stage 0 / Stage 1・OS 別ケイパビリティ対応表を追加。
- **リリース配布物の自己完結化とライブラリ探索パス（`P-3`）**:
  - `.github/workflows/release.yml` を更新し、Linux / Windows リリースアーカイブへ `lib/*.jots` と `skills/jot/SKILL.md` を同梱。
  - `-I <dir>` / `-I<dir>`、`JOT_LIB_PATH`（Windows `;` / Linux `:`）、実行ファイル相対 `lib/` 探索、および `@import "std/<mod>[.jots]"` 正規化を Stage 0（`src/jot_ir.hpp`, `src/jot_main.cpp`）と純 `.jots` ツール群（`jotverify`, `jothybrid`, `jotbuild`, `jot`）へ一貫実装。
- **組み込み演算の引数個数検査統一と数値付き診断（`T-2`）**:
  - Stage 0（`src/jot_tcb.hpp`）および純 `.jots` `tools/verify/{vlib,verify_ir}.jots` に組み込みスカラー演算の引数個数検査（`ir.op_arity`）を追加。
  - `tools/build/emit_exe.jots` の certifier 失敗診断を強化し、`stack=<実測> B > limit=<上限> B`（原因関数番号付き）および `wcet=<実測> > budget=<予算>` を出力。`tools/jotbuild.jots` で詳細診断を既定有効化し、`tools/jot.jots`（`jo_artifact`）で `ERROR 8` が後続フォーマットの `ERROR 6` に上書きされないよう修正。
- **一般シンボル `urem.checked` SMT 補題（`T-3`）**:
  - 定数・シンボル除数双方に対する健全契約（`d != 0 => res < d; d == 0 => res == fb`）を Stage 0（`src/jot_hybrid_verify.hpp` `SymWalk`, `src/jot_tcb.hpp` `IndexFacts`）と純 `.jots` `tools/verify/sat_smt.jots`（`se_div`）へ実装し、シンボル除数 `urem.checked(%i, D, 0) < D` を `0 deferred` で自動証明。
- **ループ無し純粋 `@wave` ユニット＆未使用 `@fn` ケイパビリティ対応（`T-4`）**:
  - Stage 0・純 `.jots` `verify_ir` の双方で、ループを含まない直線的 `@wave` ユニットを正常受理（ループが存在する場合のみループ証人を必須化）。
  - 純 `.jots` `tools/hybrid/tier1_emu.jots`（`t1_bind`）が全 IR 関数本体の `cap.*` を走査するよう修正し、`@import` ライブラリの未使用 `@fn` による `bind.used_caps` 誤拒否を解消。
- **敵対的 Suite 104（全 104 スイート）**:
  - Stage 0・純 `.jots` 双方で全 5 項目を検証する **Suite 104**（20 項目）を追加。Windows MSVC（`/W4 /WX` 警告 0）・Linux GCC 14.3（`-Wall -Wextra -Werror` 警告 0）・Stage 1 不動点（`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`）・14 スイート `bootstrap_pure.{ps1,sh}` 全 PASS を確認。

---

## [v0.4.6] - 2026-12-29 — Stage A: P0 検証器健全性確立（`S-1`〜`S-5`）・未証明 0 件既定拒否＆統合検証ゲート

`v0.4.6` ではフィードバック最優先事項（P0 検証器健全性 **`S-1`〜`S-5`**）を Stage 0（`src/jot_tcb.hpp`）および純 `.jots` 自己ホストツール群（`tools/jotverify.jots`, `tools/jothybrid.jots`, `tools/jot.jots`）の双方で完全解消し、「`VERIFIED`（終了コード 0）ならば宣言リージョン範囲外アクセス・未検証/偽 `ensures`・未証明 `deferred`・検証すり抜けビルドのいずれも発生しない」体制を確立しました。

### 主な変更点

- **全メモリアクセスの健全自動境界検査（`S-1`・`S-2`）**:
  - Stage 0（`src/jot_tcb.hpp`）および純 `.jots`（`tools/verify/verify_scalar_bounds.jots`）で、定数・動的を問わず全 `load` / `store` に対して宣言リージョン長との照合義務を自動生成・検査。
  - witness なしの動的範囲外アクセス、宣言長を超える過大 witness（例：長さ 8 に `proof.bounds(%idx < 200000000)`）、および定数範囲外添字（例：`store.scalar(A, 100, v)`）を静的に `ir.elem_bounds` で拒否。
  - `idx.align_down` / `bit.shl` / `bit.shr` / `iadd` / `select.scalar` / `urem.checked` / `udiv.checked` / `cast.zext<u64>` および `local_mut<T, N>` スタックバッファに対する健全な上限伝播を実装し、自己ホストコンパイラ・ブラウザ OS・主要ツール群の `0 deferred` を達成。
- **`ensures` 事後条件の名前解決と具体実行反証（`S-3`）**:
  - `@axiom` `ensures` 内の未定義識別子（例：`ensures banana(cheese) == 42`）を `ir.ensures_unknown_ident` で拒否。
  - 偽の事後条件（例：2 倍カーネルへの `ensures forall(i in 0..N: Out'[i] == 3.0 * In[i])`）を具体 `@wave` シミュレータ（Stage 0 `EnsuresWaveSim`・純 `.jots` `vb_ens_scale`）で反証し `ir.ensures_refuted` を発行。
- **`deferred > 0` の既定不合格化（`S-4`）**:
  - `jotverify` は未証明 SMT 義務が 1 件でも残る場合、既定で `REJECTED`（`tier2.deferred`・終了コード 1）を返すフェイルクローズ動作へ変更。緩和は明示的 `--allow-deferred` 指定時のみ許可。
  - `tools/verify/verify_ir.jots` / `vlib.jots` へ `win` / `mmap` / `gpu` / `io_ring` / `atomic` ケイパビリティ定義を同期。
- **`jothybrid`・`jot build` の一貫ゲート統合（`S-5`）**:
  - 純 `.jots` `tools/jothybrid.jots` に `vb_run_scalar` + `so_run` を組み込み、単体実行時でも IR/SMT 拒否対象ユニットを `tier2 ir.verify_failed` で拒否。
  - 純 `.jots` 統一 CLI `tools/jot.jots` の x86-64 `jot build` に `jotverify` 先行ゲートを統合（スキップは `--unsafe-skip-verify` 明示時のみ）。
- **Stage 1 容量拡張 ＆ 敵対的 Suite 103（全 103 スイート）**:
  - `stage1/{codegen_x64,runtime_x64,emit_exe}.jots` の `call.direct` fixup テーブルを 8,192 → 16,384 エントリへ倍増し、クロス OS 3 段不動点（`pe-exe: f0993d0b...`, `elf-exe: b4d20445...`）を維持。
  - 全 10 種の `S-1`〜`S-5` 再現プローブを Stage 0・純 `.jots` 双方で検証する **Suite 103**（27 項目）を追加。Windows MSVC（`/W4 /WX` 警告 0・全 103/103 スイート PASS）および Linux GCC 14.3（`-Wall -Wextra -Werror` 警告 0・14 スイート `bootstrap_pure.sh` PASS）の両環境で完走確認済み。

---

## [v0.4.5] - 2026-12-29 — ベアメタル `jot OS v10`（RFC 1035 UDP DNS・マルチファイル B-Tree FS・シェル／エディタ）＆ 14 スイート完全ゼロ C++ `tools/jottest.jots`

`v0.4.5` では `v0.4.2`〜`v0.4.5` 縦断マイルストーンの総仕上げとして、**ベアメタル `jot OS v10`**（`examples/jot_os_kernel_v10.jots`, `81,768 B`, `proof.zero_alloc()`）を実装し、実機 QEMU 10.1.2 上で純 `.jots` RFC 1035 UDP DNS 解決 → 解決済み IP への TLS 1.3 HTTPS 通信 → マルチファイル B-Tree FS（`JOTV10FS`）＆シェル／エディタの 2 セクタ永続化を全段ライブ実証しました。あわせてゼロ C++ 自己ホストテストランナー `tools/jottest.jots` を **11 → 14 スイート（76 項目）** へ拡張し、次世代ツール群と最新スタンドアロン AOT まで完全ゼロ C++ で自己回帰検証する体制を確立しました。

### 主な変更点

- **ベアメタル `jot OS v10`（`examples/jot_os_kernel_v10.jots`, `81,768 B` ELF64, `proof.zero_alloc()`）**:
  - **純 `.jots` RFC 1035 UDP DNS リゾルバ**（`v10_dns_build_query`, `v10_dns_parse_reply`, `v10_dns_resolve`）：VirtIO-net DMA 上で Ethernet＋IPv4＋UDP（疑似ヘッダチェックサム込み）＋RFC 1035 DNS A レコード問い合わせ（`jot.local`）を送出し、圧縮ポインタ付き DNS 応答を解析して `10.0.2.100` を動的解決した上で、ライブ TCP＋RFC 8446 TLS 1.3 HTTPS（`TLS_CHACHA20_POLY1305_SHA256`）へ接続。
  - **マルチファイル B-Tree ディレクトリ（`JOTV10FS`）＆ 純 `.jots` シェル／エディタ**（`v10_run_fs_shell`, `v10_glob_match`, `v10_decode_cmd`）：セクタ 0 の UTF-8 シェル編集コマンド（多バイト日本語含む）を厳格検証し、`ls *.jots` ワイルドカード glob（`boot.jots`/`note.jots`/`net.cfg` → 2 件一致）と 12 キー多段分割 B-Tree ディレクトリを構築。セクタ 1（`JOTV10FS`＋SHA-256）とセクタ 2（`JOTEDIT!`＋編集本文＋SHA-256）を VirtIO-blk DMA で永続化・完全リードバック検証し、ベクタフォント付きシェル画面を Bochs VBE VRAM へ描画。
- **14 スイート完全ゼロ C++ 自己テストランナー（`tools/jottest.jots`, `tools/test/s_nextgen.jots`, `tools/test/harness.jots`）**:
  - 新規 3 スイート（`nextgen`, `rv64_spirv`, `standalone_ext2`、計 +6 項目 → QEMU あり **76 項目**／なし **74 PASS + 2 SKIP**）を追加し、`jot link`・`jot opt`・`jot migrate --scaffold-spec`・`jot build/verify --arch rv64`・`jot build --arch spirv`（構造化 GPU ループ＋共有メモリ）・純 `jotbuild` による `app_standalone_desktop.jots`（`JOT_HEADLESS=1`）＆ `cli_async_io_ring_fixed.jots`（`--sandbox`）実機実行をすべてゼロ C++ で回帰検証。
  - クロス OS ビット一致 `jottest`（`pe-exe: 1423a4bf...`, `elf-exe: 2d621fba...`）は純 `.jots` `jothybrid` 全 3 層通過、Stage 1 不動点（`pe-exe: a72036de...`, `elf-exe: 20c3272a...`）および `jot_os_pure.elf`（`66851ff99d...`）も 1 バイトも変わらず完全維持。
- **敵対的 Suite 102（全 102 スイート）＆ Dual-OS 検証**:
  - **Suite 102**（`tests/jot_tests_phase7.cpp`）を追加し、`jot_os_kernel_v10.jots` の `zero_alloc` + `JOT-CERT/6` 検証、実機 QEMU 10.1.2 での UDP DNS＋OpenSSL 3 TLS 1.3 HTTPS＋`disk.img` セクタ 1/2 暗号照合ライブ実証、および 14 スイート `jot test` を確認。Suite 58（Win 157/157・Linux 158/158）および `scripts/bootstrap_pure.{ps1,sh}` も 14 スイート体制へ完全同期（両 OS 警告 0）。

---

## [v0.4.4] - 2026-12-29 — 純 `.jots` GPU コンパイラの汎用制御フロー・共有メモリ・ループ降下（`jotc_spirv` + `jotc_ptx`）

`v0.4.4` では純 `.jots` Vulkan SPIR-V 1.3 コンパイラ（`tools/jotc_spirv.jots`）を構造化 GPU カーネルの汎用降下へ拡張し、未知の `@wave` カーネル（`gpu.block`・共有メモリ `gpu.shared` + `shared.load/store`・均一バリア `gpu.barrier()`・ネスト `wave.if`/`wave.else`・有界 `wave.for ... iter(...)`）を純 `.jots` `jotc_spirv` / `jotc_ptx` 双方でコンパイルして **3 系統 0-ULP 完全一致（CPU == SPIR-V 1.3 == PTX、GPU 非実行）** を実証しました。

### 主な変更点

- **純 `.jots` `tools/jotc_spirv.jots` 構造化 GPU 汎用降下**:
  - `@topology` の `gpu.block(BX, 1, 1)` と `gpu.shared(Name, f32, K)` を解析し、`OpExecutionMode LocalSize BX 1 1`・`OpTypeArray`/`OpTypePointer Workgroup`/`OpVariable Workgroup`（`OpEntryPoint` 紐付け）・PushConstant スカラー引数を自動出力。
  - 構造化制御フロー・整数／浮動小数点降下（`spv_parse_struct_line`, `spv_parse_struct_assign`, `spv_parse_struct_for`, `spv_emit_struct_hdr`, `spv_emit_struct_op`）を実装し、`gpu.tid_x/bid_x/bdim_x`・整数/ビット演算・型別 `cmp.*`・`shared.load/store`・`gpu.barrier()`（`OpControlBarrier`）・ネスト値返し `wave.if`/`wave.else`（`OpSelectionMerge`）・有界 `wave.for iter(...)`（`OpLoopMerge`）を汎用処理（既存の要素単位高速経路も完全維持）。
  - `tools/jotc_spirv.jots` 自身も Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8`（SMT 境界証明 6,326/6,326）および純 `.jots` `jotc2` 自己コンパイルを完全通過。
- **新規未知カーネル ＆ 敵対的 Suite 101（全 101 スイート）**:
  - **`kernels/gpu_custom_loop_shared_f32.jots`**（3 SSBO・`gpu.shared(Tile, f32, 32)`・ネスト `wave.if/else`・`gpu.barrier()`・`wave.for 0..32`）を追加。
  - **Suite 101**（`tests/jot_tests_phase7.cpp`）を追加し、`gpu_custom_loop_shared_f32.jots` と実行時動的合成カーネル `dyn_shared_weighted_f32.jots`（`block=16`・`shared=64 B`・`loop=16`・`cmp.lt`・`fsub`/`fmax`）の両方で、GPU 非実行のまま CPU == 純 `.jots` SPIR-V 1.3 == 純 `.jots` PTX の **3 系統 0-ULP ビット完全一致** と両 TCB 検証通過を実証（Windows MSVC / Linux GCC 14.3 警告 0）。

---

## [v0.4.3] - 2026-12-29 — 実用純 `.jots` 標準ライブラリ拡張（`regex`, `csv_toml`, `https_client`）・仕様駆動 `jot migrate`・複数ノード `jot build <graph.jotg>`

`v0.4.3` では純 `.jots` `@import` 標準ライブラリを **29 モジュール** へ拡張し、JSON 仕様から検証済み 4 層 `.jots` ユニットを自動生成する `jot migrate --scaffold-spec` と、合成グラフ `.jotg` を一括リンク＆ビルドする統一純 `.jots` `jot build <graph.jotg>` を実装しました。

### 主な変更点

- **実用ゼロアロケーション標準ライブラリ 3 モジュール追加（`lib/` → 全 29 モジュール）**:
  - **`lib/regex.jots`**: バックトラック一切なし（ReDoS 耐性・線形時間）の Thompson NFA ビットセット正規表現エンジン（`regex_compile`, `regex_match_at`, `regex_search`, `regex_glob_match`、`^`/`$`/`.`/`[a-z]`/`[^x]`/`\d`/`\w`/`\s`/`*`/`+`/`?` 対応）。
  - **`lib/csv_toml.jots`**: ゼロアロケーション RFC 4180 CSV フィールド解析／アンエスケープ（`csv_next_field`, `csv_unescape`）および TOML セクション／キー解析（`toml_find_key`：コメント・`[section]`・引用文字列・整数・真偽値）。
  - **`lib/https_client.jots`**: `lib/http.jots` と `lib/tls13.jots`（ChaCha20-Poly1305 AEAD 復号）を組み合わせた純 `.jots` HTTPS リクエスト生成・応答検証ライブラリ（`https_build_get_request`, `https_parse_response`, `https_tls13_open_response`）。
  - **`examples/app_stdlib_pack.jots`**: 全 3 モジュールを `proof.zero_alloc()` 下で一括検証・実行する統合サンプル（`JOT-CERT/6` + `JOT-HYBRID/8` PASS、実機 W^X 実行 200 µs）。
- **JSON 仕様駆動の検証済み雛形生成（`tools/jotmigrate.jots --scaffold-spec <spec.json>`）**:
  - `unit` / `wcet` / `scale` / `bias` を JSON 仕様から読み取り、`proof.zero_alloc()` + `proof.wcet_cycles(<wcet>)` 付き 4 層 `.jots` ユニットを自動生成（`JOT-MIGRATE/1` `SCAFFOLD_SPEC` JSON 出力）。
- **統一ドライバー複数ノードグラフビルド（`tools/jot.jots`: `jot build <graph.jotg>`）**:
  - `.jotg` マニフェストを自動判別し、まず純 `.jots` `jotlink`（`JOT-COMP-CERT/1`）を fail-closed で検証した後、全 `@node <name> <relpath>` を純 `.jots` `jotbuild` で一括ビルド（`JOT-GRAPH-BUILD/1 BUILT nodes=<k>`）。
- **敵対的 Suite 100（全 100 スイート）＆ Dual-OS 検証**:
  - **Suite 100**（`tests/jot_tests_phase7.cpp`）を追加し、`app_stdlib_pack.jots`・`jot migrate --scaffold-spec` 生成ユニットの検証＋W^X 実実行・`jot build examples/app_modular_tick.jotg`・不正 `.jotg` の fail-closed 拒否をすべて実証。
  - Windows MSVC（`/W4 /WX` 警告 0）・Linux GCC 14.3.0（`-Wall -Wextra -Werror` 警告 0）双方で Suite 100 / Suite 58 / `bootstrap_pure` 不動点（`pe-exe: a72036de...`, `elf-exe: 20c3272a...`）完全通過。

---

## [v0.4.2] - 2026-12-29 — 純 `.jots` ツールチェーン完全同期：`tools/jotbuild.jots` への `cap.win_*` ＆ `cap.io_ring_*` スタンドアロン AOT 統合

`v0.4.2` では Stage 0 C++ と純 `.jots` 自己ホスト版ツールチェーン（`tools/jotbuild.jots`）の間に残っていたスタンドアロン AOT 機能差を解消しました。ゼロ C++ `jotc2` でビルドした純 `.jots` `jotbuild` / 統一 `jot build` 単体で、ネイティブ GUI/音声（`cap.win_*`, `CapOpId 72..76`, `@cap.grant(win)`）およびゼロ libc カーネル非同期 I/O リング（`cap.io_ring_*`, `CapOpId 94..101`, Win32 IOCP / Linux `io_uring 425/426/427`）の PE32+ / ELF64 実行ファイルを `JOT-S1-CERT/1` 認定付きで直接出力できます。`stage1/jotc.jots` の不動点 SHA-256 および `jot_os_pure.elf`（`66851ff99d...`）は 1 バイトも変わらず完全維持されます。

### 主な変更点

- **純 `.jots` `tools/build/` 完全機能同期 ＆ 自己認証器拡張（`lexer.jots`, `parser.jots`, `layout.jots`, `codegen_x64.jots`, `emit_exe.jots`, `jb.jots`）**:
  - `KEYWORDS`（2 行分割・266 語）・`OP_*`・`INL_KW`・`CAP_NEED32`（102 項目）へ全 5 種の `cap.win_*`（`72..76`, `kCapWin = 1<<18`）と全 8 種の `cap.io_ring_*`（`94..101`, `fs_read`/`fs_write`）を追加し、`@cap.grant(win)` 解析と自己ホスト `JOT-S1-CERT/1` 検証器（`cert_call`/`cert_gate`）を同期。
  - 最適 DP 辞書圧縮済みの `DISPATCH_EXT2_WIN`（`2,968 B`: Win32 GDI/WaveOut + IOCP）と `DISPATCH_EXT2_LINUX`（`2,704 B`: Linux FB/Audio + `io_uring 425/426/427`）を実装し、`DISPATCH_HI`（`proc`/`exec`）・`ExePolicy`（`--sandbox`）・`DISPATCH_EXT` と非重複 `.data`/`.bss`・専用 `sym=6` 読み取り専用権限マスク・動的 Linux PIE ゲート再配置（`gate - 4305`）で完全合成。
  - `blob_len` の未到達分岐削除と `mark_ext_cap` 共通化により、`stage1/jotc.jots` を無変更のまま `jotc2` の静的 IR 予算内で自己ビルドを達成。
- **敵対的 Suite 99（全 99 スイート）＆ Dual-OS 実機検証**:
  - **Suite 99**（`tests/jot_tests_phase7.cpp`）を追加し、ゼロ C++ 統一 `jot build` による `examples/app_standalone_desktop.jots`（`JOT_HEADLESS=1` → `frames=4 audio=256 lit=6720 PASS`）・`examples/cli_async_io_ring_fixed.jots`（`reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1`）・`examples/cli_async_io_ring.jots` のスタンドアロン AOT ビルド＆実機実行、権限不足 2 種（`win` 欠落 / `fs_write` 欠落）の fail-closed 拒否、および `jot_os_pure.elf` バイト完全一致を実証。
  - Windows MSVC（`/W4 /WX` 警告 0・Win32 IOCP/GDI 実機）および Linux GCC 14.3.0（`-Wall -Wextra -Werror` 警告 0・実機カーネル `io_uring`/FB 実機）の両方で PASS、純 `.jots` `jot` / `jottest` の両 OS バイナリ SHA-256 完全一致を確認。

---

## [v0.4.1] - 2026-12-29 — リポジトリ全体最適化：`lib/net_baremetal.jots` 抽出・5-TU 並列ビルド・`PureToolsCache`

`v0.4.1` では、これまでの大幅な機能追加に伴うリポジトリ全体の重複とビルド／検証コストを棚卸し・最適化しました。独立 Minimal TCB や検証条件を一切緩めず、Stage 1 / ベアメタル不動点 SHA-256 を完全維持したまま、重複コード約 2,020 行を削減し、ビルド並列化・テスト高速化・ドキュメント完全同期を実施しました。

### 主な変更点

- **ベアメタル通信標準ライブラリの共通化（`lib/net_baremetal.jots`・26 番目の `@import` モジュール）**:
  `examples/jot_os_kernel_v7.jots`（**1,766 行 → 255 行、-85.6%**）と `examples/jot_os_kernel_v9.jots`（**2,087 行 → 577 行、-72.4%**）に重複していたゼロアロケーション Ethernet + ARP + RFC 793 TCP + RFC 8446 TLS 1.3（`X25519` + `HKDF-SHA256` + `ChaCha20-Poly1305`）HTTPS クライアントを `lib/net_baremetal.jots`（1,510 行）へ抽出し、**約 1,510 行の重複 `.jots` コードを削減**。生成 ELF64 バイナリサイズ（`57,504 B` / `78,048 B`）と実機 QEMU 10.1.2 OpenSSL 3 TLS 1.3 HTTPS 検証（Suites 88 / 97）を完全維持。
- **テスト 3-TU 分割 ＆ プロセス横断 `PureToolsCache`（`tests/jot_test_helpers.hpp`, `tests/jot_tests_phase5.cpp`, `tests/jot_tests_phase7.cpp`）**:
  7,100 行に達していた `tests/jot_tests_phase5.cpp` を `phase5`（Suites 64–79, 2,874 行）と `phase7`（Suites 80–98, 3,605 行）へ分割し、共通ヘルパと `PureToolsCache` を `tests/jot_test_helpers.hpp` へ集約。重複ボイラープレート **約 510 行を削減**するとともに、9 スイートで重複実行されていた `stage1/jotc.jots` のハイブリッド検証＋ブートストラップをプロセス単位 1 回（遅延キャッシュ）へ統合（個別 `--suite <N>` 単独実行の独立性は完全維持）。
- **Windows MSVC 5-TU 一括並列ビルド（`scripts/build.ps1`）＆ ドキュメント完全同期**:
  `scripts/build.ps1` を 5 つの翻訳単位（`jot_main.cpp`, `jot_bench.cpp`, `jot_adversarial_tests.cpp`, `jot_tests_phase5.cpp`, `jot_tests_phase7.cpp`）の一括 `/MP5` 並列コンパイル＋分離リンクへ最適化（Windows MSVC `/W4 /WX` `160.2 s`・警告 0）。`README.md`・`README.ja.md`・`AGENTS.md` を 26 標準ライブラリ・33 カーネル・98 スイート体制へ同期。
- **Dual-OS ＆ 脱 C++ フル検証**:
  Windows MSVC（`/W4 /WX` 警告 0・対象 15 スイート＋Suite 32 PASS）および Linux GCC 14.3.0（`-Wall -Wextra -Werror` 警告 0・対象 15 スイート全 PASS、実機 QEMU 10.1.2 での `lib/net_baremetal.jots` 統合版 `jot OS v7/v9` ライブ TLS 1.3 HTTPS・`jot OS v4/v5/v6/v8`・実機 `qemu-riscv64` 7 回実行 PASS、および脱 C++ `scripts/bootstrap_pure.sh` 不動点 SHA-256 不変＋11 スイート `jot test` PASS）を実証。

---

## [v0.4.0] - 2026-12-29 — 汎用純 `.jots` GPU `@wave` ロワリング（`jotc_spirv` + `jotc_ptx`）＆ 未知カーネル 3 系統 0-ULP 完全一致

`v0.4.0` では純 `.jots` GPU ツールチェーンに残っていたハードコード境界を完全に解消し、`tools/jotc_spirv.jots` へ **汎用純 `.jots` `@wave` 算術ロワリングパス** を実装しました。任意の未知 1D 要素別 `.jots` GPU カーネルから `JOT-SPIRV-CERT/1` 認定 Vulkan SPIR-V 1.3 バイナリを直接生成し、純 `.jots` `jotc_ptx` および IEEE-754 CPU 参照と **3 系統 0-ULP ビット完全一致** を実証しました。

### 主な変更点

- **汎用純 `.jots` SPIR-V 1.3 `@wave` ロワリング（`tools/jotc_spirv.jots`）**:
  `@axiom` のストレージバッファ引数（最大 4 SSBO バインディング）を動的解析し、任意の `@wave` SSA 算術命令列（`load.scalar<f32>`・IEEE-754 変換付き `const.f32`・`fadd`・`fsub`・`fmul`・`fdiv`・`ffma`・`fmax`・`fmin`・`store.scalar`）から SPIR-V 1.3 バイナリ（`GLSL.std.450`・動的 `OpConstant`・`gid < N` 境界ガード・厳密 SSA ID 上限）を直接出力し、独立純 `.jots` TCB `spv_tcb_verify` で即時自己検証。既存カーネル出力を完全維持したまま全 3 層 `JOT-HYBRID/8` 検証に合格（`10,080` 命令・最悪スタック `1,624 B`）。
- **未知カーネル（`kernels/gpu_custom_relu_fma_f32.jots`）＆ 動的合成カーネルによる反ハードコード実証（Suite 98）**:
  **Suite 98**（全 98 スイート）を追加し、ゼロ C++ `jotc2` 自己ビルドした `jotc_spirv`・`jotc_ptx`・統一 `jot` により、`gpu_custom_relu_fma_f32.jots` および実行時に動的合成した完全未知カーネル（`dyn_clamp_mul_f32.jots`）の双方を SPIR-V 1.3 / PTX へコンパイル・Stage 0 TCB 交差検証・**3 系統（CPU IEEE-754 == 純 `.jots` SPIR-V 1.3 == 純 `.jots` PTX）0-ULP ビット完全一致** を実証。
- **Dual-OS ＆ 脱 C++ フルブートストラップ完走**:
  Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）および Linux `scripts/bootstrap_pure.sh`（全 **20 純 `.jots` プログラム**＋`jotc2 == jotc3` 不動点＋11 スイート脱 C++ `jot test`）で全合格。

---

## [v0.3.9] - 2026-12-29 — 完全統合ベアメタル `jot OS v9`：PS/2 i8042 入力・B-Tree Merkle-FS・実 VirtIO-net TLS 1.3 HTTPS・ベクタフォント 2D デスクトップ

`v0.3.9` では、ハードウェア W^X・Ring-3 IPC・PS/2 i8042 ハードウェア入力・VirtIO-blk DMA＋B-Tree Merkle-FS・VirtIO-net DMA＋実 RFC 8446 TLS 1.3 HTTPS・ゼロ JS ベクタフォント 2D デスクトップのすべてを、**単一・ゼロリンカ・`proof.zero_alloc()` の純 `.jots` ELF64 マイクロカーネル（`examples/jot_os_kernel_v9.jots`）** に完全統合し、実機 QEMU 10.1.2 で実証しました。

### 主な変更点

- **ベアメタル ハードウェア入力ポーリング（`cap.hal_input_poll()`, `CapOpId = 102`）**:
  `src/jot_ir.hpp`・`src/jot_aot_emit.hpp`・`src/jot_kernel_emit.hpp`・`src/jot_hybrid_verify.hpp` に `kOpHalInputPoll`（`kCapOpLast = 102`, `irq` 権限）を追加。Ring-0 で PS/2 i8042（`0x64`/`0x60`）および COM1 RX（`0x3FD`/`0x3F8`）を非ブロッキングポーリング（既存カーネルへのバイト影響 0）。
- **完全統合ベアメタル OS（`examples/jot_os_kernel_v9.jots`）**:
  W^X＋PIT IRQ0＋マルチプロセス Ring-3 IPC（`[P1][P2]`）、`cap.hal_input_poll()`、厳格 UTF-8 復号（`lib/utf8.jots`）＋Bounded-Tick（`lib/tick.jots`）、B-Tree インデックス（`lib/btree.jots`）＋SHA-256 Merkle スーパーブロック（`JOTV9OS!`）実 VirtIO-blk DMA 永続化、実 VirtIO-net DMA 上の純 `.jots` Ethernet/ARP/TCP/TLS 1.3（`X25519`+`ChaCha20-Poly1305`）実 HTTPS GET、およびゼロ JS 2D ウィンドウ＋AA ベクタフォント（`lib/text2d.jots`+`lib/vfont.jots`）→ 実 Bochs VBE VRAM 転送（`cap.hal_fb_blit`）を単一カーネルで完結。
- **実機 QEMU 10.1.2 フルスタック実証 ＆ 敵対的 Suite 97**:
  **Suite 97**（全 97 スイート）を追加し、`JOT-CERT/6`（`zero_alloc=PASS`）、`irq` 権限なし `cap.hal_input_poll()` のフェイルクローズ拒否、および実機 QEMU 10.1.2（VirtIO-blk＋VirtIO-net SLIRP＋ホスト OpenSSL 3 TLS 1.3 HTTPS サーバ＋Bochs VBE）での完全起動・通信・ディスク永続化を実証。Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）で合格。

---

## [v0.3.8] - 2026-12-29 — スタンドアロン ゼロ libc ネイティブデスクトップ GUI ＆ PCM 音声 AOT（`pe-exe` Win32 GDI + `elf-exe` Linux FB/Audio）

`v0.3.8` では、グラフィカルデスクトップ＋PCM 音声アプリにおける `jot run` ホスト境界を解消し、`@cap.grant(win)` を使う純 `.jots` アプリを **ブラウザなし・JS なし・C/C++ ホストなし・外部 libc ゼロの単独 `pe-exe` / `elf-exe` 実行ファイル** へ直接 AOT コンパイルできるようになりました。

### 主な変更点

- **スタンドアロン ゼロ libc `cap.win_*` AOT ディスパッチャ（`src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`）**:
  `CapOpId 72..76`（`cap.win_open` / `cap.win_present` / `cap.win_poll_event` / `cap.win_close` / `cap.win_audio_write`）用に `V038Win` / `V038State` / `ExeConstV038` / `emit_dispatch_v038` を追加（`cfg.ext_ops_v038 != 0` のみ有効化し、非 GUI バイナリへの影響 0 バイト）：
  - **Windows `pe-exe`**：`LoadLibraryA` / `GetProcAddress` で `kernel32.dll`（`GetEnvironmentVariableA`）・`user32.dll`・`gdi32.dll`（`StretchDIBits`）を動的解決し、対話環境では実 Win32 GDI ウィンドウへ直接ブリット。`flags & 1` または `JOT_HEADLESS=1` 設定時はポップアップなしの決定論的ヘッドレスモードへ自動切替。
  - **Linux `elf-exe`**：権限・境界・世代付きハンドル・FNV-1a フレームハッシュ検証を備えたゼロ libc 単独フレームバッファ＆PCM 音声ランタイム。
- **スタンドアロン実証デスクトップアプリ（`examples/app_standalone_desktop.jots`）**:
  `lib/vfont.jots`（AA ベクタフォント）・`lib/text2d.jots`（ゼロ JS 2D ウィンドウ）・`lib/strconv.jots`・`cap.win_*` を統合し、全 3 層 `JOT-HYBRID/8` 検証に合格。
- **敵対的 Suite 96 ＆ Dual-OS 検証**:
  **Suite 96**（全 96 スイート）を追加し、全 3 層検証・`pe-exe`/`elf-exe` 生成・`JOT_HEADLESS=1` 下での単独バイナリ直接実行（`JOT-STANDALONE-DESKTOP frames=4 audio=256 lit=... PASS`）・`@cap.grant(win)` 欠落時のフェイルクローズ拒否・`stage1/jotc` 非影響性を Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）で実証。

---

## [v0.3.7] - 2026-12-29 — `@import` 対応純 `.jots` リンカ（`jotlink`）・ゼロ確保 B-Tree（`lib/btree.jots`）・アンチエイリアス対応ベクタフォント（`lib/vfont.jots`）

`v0.3.7` では、自己ホスト型 Merkle DAG リンカ `tools/jotlink.jots` を `@import` 依存関係まで暗号学的に束縛するよう拡張し、さらに動的確保ゼロ・全 3 層検証済みの汎用純 `.jots` 標準ライブラリ 2 本（`lib/btree.jots`, `lib/vfont.jots`、計 **25 モジュール**）を追加しました。

### 主な変更点

- **`@import` 対応・自己ホスト型 Merkle DAG リンカ（`tools/jotlink.jots`）**:
  各ノード内の `@import "..."` 宣言（リポジトリ基準 `"lib/..."`・相対パス `"./..."` 両対応）を自動解決して SHA-256 ダイジェストを `MerkleIn` へ織り込み、JSON/テキスト出力へ `imports_resolved` を追加。依存ファイル欠損時は `JOT-COMP-CERT/1 REJECTED error=import_missing` でフェイルクローズ拒否。リージョン数増加ゼロのまま全 3 層 `JOT-HYBRID/8` 検証に合格。
- **ゼロ確保順序付き B-Tree（`lib/btree.jots`）＆ スケーラブル AA ベクタ輪郭フォント（`lib/vfont.jots`）**:
  - `lib/btree.jots`：反復型 CLRS 4 次 B-Tree（`btree_init` / `btree_split_child` / `btree_insert` / `btree_get` / `btree_range_count` / `btree_min_key` / `btree_max_key` / `btree_verify_order`）。動的確保ゼロ・全ループ上限証明付き。
  - `lib/vfont.jots`：`'0'..'9'`・`'A'..'Z'`・空白を任意ピクセルサイズでアンチエイリアス描画する純 `.jots` ベクタ輪郭フォントラスタライザ。
  - `examples/app_btree_vfont.jots`：両ライブラリを統合したハードリアルタイム実証アプリ（`proof.zero_alloc()` + `wcet_upper=7,023,256 / 8,000,000`・最悪スタック `808 B`）。
- **敵対的 Suite 95 ＆ Dual-OS 検証**:
  **Suite 95**（全 95 スイート）を追加し、`examples/app_btree_vfont.jots` 全 3 層検証＆実機実行（20 件挿入・4 回以上ノード分割・順序検証・2 スケール AA ベクタ描画）、`tools/jotlink.jots` 全 3 層検証＆ゼロ C++ `jotc2` ビルド、`jot link examples/app_modular_tick.jotg --json`（`imports_resolved=4`）、インポート 1 バイト改ざんに対する Merkle ルート感度、および欠損インポートのフェイルクローズ拒否を Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）で確認。

---

## [v0.3.6] - 2026-12-29 — 純 `.jots` 移行・差分等価性検証ハーネス（`jotmigrate` / 統一 `jot migrate` CLI）

`v0.3.6` では完全純 `jot` スタック構想（`v0.3.2`〜`v0.3.6`）の仕上げとして、既存ソフトウェアを 100% 純 `.jots` へ安全に置換するための自己ホスト型移行・差分等価性検証ツール（`tools/jotmigrate.jots`、純 `.jots` プログラム全 **20 本**体制）と統一 `jot migrate` CLI・移行ガイド（`docs/MIGRATION_TO_PURE_JOT.md`）を実装しました。

### 主な変更点

- **純 `.jots` 移行・ビット一致等価性検証器（`tools/jotmigrate.jots`, `JOT-MIGRATE/1`）**:
  ゼロ C++ `jotc2` で直接 `pe-exe` / `elf-exe` へビルドされ、全 3 層 `JOT-HYBRID/8` 検証に合格：
  - `jot migrate --scaffold <unit> -o <out.jots> [--json]`：`proof.zero_alloc()`・`proof.wcet_cycles` 付き 4 層 `.jots` 雛形を自動生成（生成直後にそのまま全 3 層 `jot verify` を通過）。
  - `jot migrate --diff <legacy_ref.bin> <jot_cand.bin> [--json]`：既存参照出力と純 `.jots` 出力の厳密バイト一致・FIPS 180-4 SHA-256 照合（一致時 `EQUIVALENT` exit 0、不一致時 `DIVERGENT` exit 1 と正確な `diff_bytes` / `first_diff` オフセットを報告）。
- **統一純 `.jots` CLI ＆ 脱 C++ ブートストラップ（全 20 プログラム）**:
  `tools/run/proclib.jots`・`tools/jot.jots` へ `jot migrate` を統合し、`scripts/bootstrap_pure.{ps1,sh}` および Suite 58 を全 **20 本の純 `.jots` プログラム**（`stage1/jotc` + `tools/` 19 本）へ拡張。移行手順書 `docs/MIGRATION_TO_PURE_JOT.md` を追加。
- **敵対的 Suite 94 ＆ Dual-OS 完全検証**:
  **Suite 94**（全 94 スイート）を追加し、`jotmigrate`/`jot` 全 3 層検証・ゼロ C++ `jotc2` ビルド・`--scaffold` 生成ファイルの即時全 3 層検証・完全一致 `EQUIVALENT`・1 バイト反転 `DIVERGENT`（`first_diff=1337`）・長さ不一致 `DIVERGENT`（`first_diff=4090`）を実証。Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）および Linux `scripts/bootstrap_pure.sh`（20 純 `.jots` プログラム＋11 スイート脱 C++ `jot test`）で全合格。

---

## [v0.3.5] - 2026-12-29 — 完全垂直ベアメタル `jot OS v8`：ゼロ JS 2D ウィンドウコンポジタ・UTF-8・Bounded-Tick 実機 QEMU 実証

`v0.3.5` では、C/C++ ランタイム・JavaScript・ブラウザ・動的メモリ確保（`proof.zero_alloc()`）を一切介さず、ハードウェアから 2D グラフィカルウィンドウ描画までを **単一 45.6 KB・ゼロリンカ ELF64 カーネル（`examples/jot_os_kernel_v8.jots`）** に垂直統合し、実機 QEMU 10.1.2 上で実証しました。

### 主な変更点

- **完全垂直ベアメタルデスクトップカーネル（`examples/jot_os_kernel_v8.jots`）**:
  ハードウェア W^X ページング＋PIT IRQ0＋マルチプロセス Ring-3 `iretq`/`syscall`/`sysret` IPC（`[P1][P2]`）、実 VirtIO-blk レガシー PCI Split-Virtqueue DMA（`cap.hal_blk_rw`）、厳格 RFC 3629 マルチバイト UTF-8 ブートコマンド復号（`lib/utf8.jots`）、Bounded-Tick イベントキュー＋FNV-1a 状態ダイジェスト（`lib/tick.jots`）、SHA-256 Merkle スーパーブロック永続化（`JOTV8OS!`, `lib/crypto.jots`）、およびゼロ JS 2D グラフィカルウィンドウコンポジタ（`lib/text2d.jots` + `lib/gfx2d.jots`）→ 実 Bochs VBE LFB VRAM 転送＆ハードウェアリードバックチェックサム照合（`cap.hal_fb_blit`）を単一カーネルで完結。全 3 層検証（`verify_ir` + `JOT-CERT/6` 6,624 命令／最悪スタック 1,672 B／`zero_alloc=PASS` + `JOT-HYBRID/8`）に合格。
- **実機 QEMU 10.1.2 検証 ＆ 敵対的 Suite 93**:
  **Suite 93**（全 93 スイート）を追加し、実機 QEMU 10.1.2 上で有効なマルチバイト UTF-8 コマンド（`"JOT V8 日"` 10 B / 8 コードポイント → `utf8_ok=1 tick_ev=8 blk_rt=1 ui_ok=1 fb_ok=1 PASS`＋ホスト `disk.img` セクタ 1 の SHA-256・`tick_state_digest` 永続化照合）および敵対的不正 UTF-8 サロゲート（`0xED 0xA0 0x80` → ベアメタル側フェイルクローズ `utf8_ok=0 FAIL`）の双方を実証。Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）で確認済み。

---

## [v0.3.4] - 2026-12-29 — 大規模純 `.jots` アプリ基盤：`@import` 対応構成的リンカ・RFC 3629 UTF-8・Bounded-Tick ＆ ゼロ JS テキスト UI

`v0.3.4` では、中〜大規模な常駐アプリを 100% 純粋 `.jots` で構築するためのスケーラビリティ基盤を整備しました。`jot link`（`JOT-COMP-CERT/1`）で `@import` を含む `.jotg` モジュールグラフの自動解決と $O(\Delta)$ 増分キャッシュ検証に対応し、3 つのゼロアロケーション標準ライブラリ（`lib/utf8.jots`・`lib/tick.jots`・`lib/text2d.jots`）を追加しました。

### 主な変更点

- **`@import` 対応 構成的 Merkle 証明リンク（`src/jot_compositional.hpp`）**:
  `.jotg` グラフの各ノード検証時に `resolve_imports` を自動実行するよう拡張し、`lib/*` を共有する大規模分割アプリでも変更モジュールのみ $O(\Delta)$ 再検証できるようになりました。
- **常駐アプリ向けゼロアロケーション標準ライブラリ（`lib/utf8.jots`, `lib/tick.jots`, `lib/text2d.jots`）**:
  - `lib/utf8.jots`：過長エンコード・UTF-16 サロゲート・`U+10FFFF` 超過・末尾欠損を厳格拒否する RFC 3629 1〜4 バイト UTF-8 デコーダ／エンコーダ／検証器。
  - `lib/tick.jots`：`proof.zero_alloc()` ＆ `proof.wcet_cycles` と両立する **Bounded-Tick Architecture**（16 スロット決定論イベントリング＋FNV-1a 状態ダイジェスト）。
  - `lib/text2d.jots`：ハードリアルタイム対応のゼロ JS ARGB32 ウィンドウ枠＆UTF-8 テキストレンダラ（`text_rect_fast`・`text_outline_fast`・`text_glyph1`・`text_draw_utf8`・`text_draw_window`）。
- **分割構成アプリ ＆ 敵対的 Suite 92（`examples/mod_app_{input,render}.jots`, `examples/app_modular_tick.jotg`）**:
  両モジュールが全 3 層検証（`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`）・`proof.zero_alloc()`・厳格 WCET（`586,535` / `878,682` サイクル）に合格。**Suite 92**（全 92 スイート）で構成的リンク・2/2 キャッシュヒット・1/2 $O(\Delta)$ 増分再検証・1〜4 バイト UTF-8 デコード＋4/4 不正 UTF-8 拒否・実フレームバッファ描画を Windows MSVC `/W4 /WX` および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（警告 0）双方で実証しました。

---

## [v0.3.3] - 2026-12-29 — ゼロ libc 単独 AOT 実行ファイルへのカーネル非同期 I/O リング内蔵（`pe-exe` Win32 IOCP / `elf-exe` Linux `io_uring`）

`v0.3.3` では、高速非同期 I/O における C++ ホストランタイム依存を解消しました。`cap.io_ring_*`（`CapOpId 94..101`、固定バッファゼロコピー登録 `IORING_REGISTER_BUFFERS` を含む）を使う `.jots` ユニットを `jot build --format pe-exe|elf-exe` で **libc ゼロ・`liburing` ゼロ・C++ ゼロの単独ネイティブ実行ファイル** へ直接コンパイルし、OS カーネル非同期リングを直接駆動できるようになりました。

### 主な変更点

- **ゼロ libc 単独非同期 I/O リングディスパッチャ（`src/jot_aot_exe_runtime.hpp` `emit_dispatch_v033`, `src/jot_aot_emit.hpp`）**:
  - **Linux（`elf-exe`）**：手組み x86-64 ランタイムが直接 **`SYS_io_uring_setup (425)`**・**`SYS_io_uring_enter (426)`**・**`SYS_io_uring_register (427)`**（`IORING_REGISTER_BUFFERS` / `IORING_UNREGISTER_BUFFERS`）・`SYS_mmap (9)` を呼び出し、**`IORING_OP_READ_FIXED (4)` / `IORING_OP_WRITE_FIXED (5)` / `IORING_OP_READ (22)` / `IORING_OP_WRITE (23)`** SQE を直接投入します（seccomp 制限環境のみ自動で生 `SYS_pread64`/`SYS_pwrite64` へフォールバック）。
  - **Windows（`pe-exe`）**：`kernel32.dll` から **`CreateIoCompletionPort`・`PostQueuedCompletionStatus`・`GetQueuedCompletionStatus`** を動的解決し、`OVERLAPPED` オフセット指定 `ReadFile`/`WriteFile` と組み合わせて CRT/C++ ゼロで実機 IOCP を駆動します。
  - `cfg.ext_ops_v033 != 0` のユニットのみにオンデマンド出力されるため、既存バイナリおよび `SHA-256(jotc2) == SHA-256(jotc3)` クロス OS 不動点への影響は **0 バイト** です。
- **単独実行ファイル実機検証（敵対的 Suite 91）**:
  **Suite 91**（全 91 スイート）を追加し、`examples/cli_async_io_ring_fixed.jots` および `examples/cli_async_io_ring.jots` を全 3 層検証（`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`）後に `pe-exe` / `elf-exe` 双方へコンパイル、C++ ホストを一切介さず OS 単体プロセスとして実機起動して出力およびディスク永続化バイト列の完全一致を確認しました。Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror`（Suite 91/89/86、警告 0）双方で合格しました。

---

## [v0.3.2] - 2026-12-29 — 純粋 `.jots` Vulkan SPIR-V 1.3 コンパイラ（`jotc_spirv`）・独立 `JOT-SPIRV-CERT/1` TCB ＆ 統一 `jot --arch spirv`

`v0.3.2` により、`jot` の **全 6 ターゲットバックエンド（x86-64 AVX2・ARM64 NEON・RISC-V 64 RVV 1.0・NVIDIA PTX・WebAssembly 1.0・Vulkan SPIR-V 1.3）の 100% 純粋 `.jots` 自己ホスト化** が完結しました。バイナリ SPIR-V 1.3 エミッタと独立ゼロトラスト `JOT-SPIRV-CERT/1` Minimal TCB を備えた `tools/jotc_spirv.jots` を追加し、統一純粋 `.jots` `jot` CLI ドライバーへ `--arch spirv` を統合しました。

### 主な変更点

- **純粋 `.jots` Vulkan SPIR-V 1.3 コンパイラ ＆ 独立 `JOT-SPIRV-CERT/1` TCB（`tools/jotc_spirv.jots`）**:
  - Khronos SPIR-V 1.3 計算シェーダバイナリ（`0x07230203`・`0x00010300`・`OpCapability Shader`・`GLSL.std.450`・`OpMemoryModel Logical GLSL450`・`OpEntryPoint GLCompute`・`OpExecutionMode LocalSize`・`StorageBuffer` バインディング・`PushConstant`・`Workgroup` 共有メモリ・`OpControlBarrier`・構造化 `OpSelectionMerge`/`OpLoopMerge`）を直接生成します。
  - 独立した純粋 `.jots` 製 `JOT-SPIRV-CERT/1` Minimal TCB（`spv_tcb_verify`、`--verify-spv` で単体起動可）を内蔵し、マジック／バージョン／bound・命令境界・許可オペコードホワイトリスト・SSA ID 一意性・許可ストレージクラス・Workgroup 共有メモリ上限（`<= 49,152 B`）・`LocalSize` 上限（`1..1024`）・単一閉関数構造を検証します。
  - Stage 0 の全 3 層検証（`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`）に合格し、ゼロ C++ `jotc2` から直接ビルドされる **19 純粋 `.jots` プログラム体制**（`scripts/bootstrap_pure.{ps1,sh}`）へ統合しました。
- **統一純粋 `.jots` ドライバー（`tools/jot.jots`, `tools/run/proclib.jots`）＆ 敵対的 Suite 90**:
  - ゼロ C++ 統一 `jot` CLI から `jot verify --arch spirv` および `jot build --arch spirv -o <out.spv>` を直接実行可能にしました。
  - **Suite 90**（全 90 スイート）を追加し、`jotc2` から自己ビルドした純粋 `.jots` `jotc_spirv` + `jot` で `gpu_shared_reduce_f32.spv` と `axpy_f32.spv` を生成、Stage 0 `JOT-SPIRV-CERT/1` 交差検証＋ロックステップマルチスレッドエミュレータ実実行（128 スレッド／4 バリア完全ビット一致）＋ `jotc_spirv --verify-spv` による **5/5 敵対的バイナリ改ざん拒否** を、Windows MSVC `/W4 /WX`（警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（`bootstrap_pure.sh` 19 純粋 `.jots` プログラム 70/70 PASS、警告 0）双方で実証しました。

---

## [v0.3.1] - 2026-12-28 — 固定バッファ ゼロコピー非同期 I/O（`IORING_REGISTER_BUFFERS` / IOCP）＆ `jot bench --io-ring`

`v0.3.1` では、`v0.2.8` のゼロ libc カーネル非同期 I/O リングへ **固定バッファ事前登録によるゼロコピー I/O（`cap.io_ring_register_buf` / `cap.io_ring_submit_fixed_read` / `cap.io_ring_submit_fixed_write`）** とマルチスレッド計測コマンド **`jot bench --io-ring [--json]`** を追加し、Linux `io_uring`（生システムコール `SYS_io_uring_register 427`）および Windows `IOCP` での毎操作ページピン留めコストを削減しました。

### 主な変更点

- **ゼロ libc 固定バッファ登録 ＆ ゼロコピー投入（`src/jot_io_ring.hpp`）**:
  - **Linux**：生システムコール `SYS_io_uring_register (427)` により `IORING_REGISTER_BUFFERS (0)` / `IORING_UNREGISTER_BUFFERS (1)`（リングあたり最大 8 `iovec` スロット、`close()` 時に自動登録解除）を実行し、`sqe.buf_index` を指す真の **`IORING_OP_READ_FIXED (4)` / `IORING_OP_WRITE_FIXED (5)`** SQE を投入します。
  - **Windows**：登録バッファを事前検証・ピン留め（`VirtualLock` / `close()` 時 `VirtualUnlock`）し、登録済み IOCP スロットから直接 overlapped `ReadFile` / `WriteFile` をディスパッチします。
- **静的ケイパビリティ強制 ＆ `JOT-HYBRID/8` 検証対応（`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`）**:
  3 つの新操作（`CapOpId 99..101`、`kCapOpLast = 101`、Suite 57 同期済み）：`cap.io_ring_register_buf(ring, Buf, len) -> buf_idx`、`cap.io_ring_submit_fixed_read(...)`（`@cap.grant(fs_read)`）、`cap.io_ring_submit_fixed_write(...)`（`@cap.grant(fs_write)`）を追加し、`CapHost` モデルへ組み込むことで全 3 層 `JOT-HYBRID/8` 検証に対応しました。
- **認証済みデモ（`examples/cli_async_io_ring_fixed.jots`）・マルチスレッドベンチマーク（`jot bench --io-ring`）・敵対的 Suite 89**:
  - `examples/cli_async_io_ring_fixed.jots` は全 3 層（`verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8`）を通過し、4 本のバッファを事前登録して固定バッファ非同期書込／読込＋純粋 `.jots` SHA-256 照合を完走します。
  - `jot bench --io-ring [--json]` を追加し、1T（2 MiB / 512 × 4 KiB）と 4T（8 MiB / 2,048 × 4 KiB）で同期・標準非同期リング・固定バッファゼロコピーの 3 方式を実測します（Windows 4T IOCP 固定ゼロコピー **`1,674.9 MiB/s` / `428.8 kIOPS`** 同期比 **+45.6%**、Linux 1T `io_uring` 固定ゼロコピーは標準 `io_uring` 比 **+30.1%**）。
  - 3 層検証・権限不足拒否・実機固定バッファ登録（Windows IOCP / Linux `SYS_io_uring_register 427` 双方で `fixed_reg=1`）・4 スレッド並列ゼロコピーストレステストを含む **Suite 89**（全 89 スイート）を追加し、Windows MSVC `/W4 /WX`（Suite 89/86/57、警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（Suite 89/86/57、警告 0）双方で合格しました。

---

## [v0.3.0] - 2026-12-28 — ベアメタル `jot OS v7` 実機 QEMU 上での純粋 `.jots` TCP + RFC 8446 TLS 1.3 HTTPS 通信

`v0.3.0` では、ベアメタル検証済みネットワークの決定的なマイルストーンを達成しました。単一 **57,504 バイト・ゼロリンカ・ゼロ libc・`proof.zero_alloc()` の x86-64 ELF64 マイクロカーネル（`examples/jot_os_kernel_v7.jots`）** が実機 QEMU 10.1.2 上で直接起動し、ハードウェア W^X ページング・PIT タイマ IRQ0・マルチプロセス Ring-3 `iretq`/`syscall`/`sysret` IPC（`[P1][P2]`）・実 VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA を駆動した上で、**純粋 `.jots` 実装の Ethernet + ARP + IPv4 + RFC 793 TCP + RFC 8446 TLS 1.3（`X25519` + `HKDF-SHA256` + `ChaCha20-Poly1305`）** によりホスト側の実 OpenSSL 3 TLS 1.3 HTTPS サーバから暗号化 HTTP/1.1 200 OK を取得・復号検証します。

### 主な変更点

- **純粋 `.jots` ベアメタル RFC 793 TCP + RFC 8446 TLS 1.3 マイクロカーネル（`examples/jot_os_kernel_v7.jots`）**:
  - `cap.hal_net_tx` / `cap.hal_net_rx` 上に、ゼロアロケーションの Ethernet/ARP（ARP 要求への応答含む）、RFC 1071 IPv4/TCP 疑似ヘッダチェックサム、RFC 793 TCP 3 ウェイハンドシェイク（`SYN` → `SYN-ACK` → `ACK`）、分割 `PSH+ACK` 送信、8 KiB `RxQ` 順序保証ストリーム再構成、および `FIN+ACK` クローズを純粋 `.jots` で実装しました。
  - `lib/tls13.jots`（`lib/crypto.jots`）を `proof.zero_alloc()` のまま Ring-0 カーネルへ直接組み込み、RFC 7748 X25519 鍵交換・SHA-256 トランスクリプト・HKDF-SHA256 鍵導出・`TLS_CHACHA20_POLY1305_SHA256` AEAD 暗号化／復号・定時間 Server `Finished` MAC 検証・暗号化 `GET / HTTP/1.1`・`HTTP/1.1 200 OK` ＆ `"JOT-OS-V7-BAREMETAL-HTTPS-OK"` 本文検証まで完結させます。
  - `JOT-CERT/6` 認定（x86-64 `9,266` 命令・診断 `0`・`proof.zero_alloc() = PASS`・コールグラフ深度 `13`・最悪スタック `3,248 B`・`ElfKernel = 57,504 B`）。
- **実機 QEMU 10.1.2 ＆ 実 OpenSSL 3 TLS 1.3 HTTPS 相互運用検証（敵対的 Suite 88）**:
  **Suite 88**（全 88 スイート）を追加し、ホスト側で Node.js OpenSSL 3 `TLSv1.3`（`TLS_CHACHA20_POLY1305_SHA256`）HTTPS サーバを起動して QEMU SLIRP `guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:<port>` 経由で `jot_os_kernel_v7.elf` を実機起動しました。カーネルシリアル出力（`[P1][P2]`＋`[JOT-OS-V7] BOOT ... wx=1 arp_ok=1 tcp_ok=1 tls13_ok=1 https_ok=1 p1_exit=1042 p2_ipc=966 PASS`、`isa-debug-exit rc=1`）とホスト OpenSSL 3 サーバログ（`SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256 method=GET url=/`）双方の一致を、Windows MSVC `/W4 /WX`（警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（Suite 88 + Suite 84 実機 QEMU PASS、警告 0）で実証しました。

---

## [v0.2.9] - 2026-12-28 — 純粋 `.jots` 統一 `jot` CLI ドライバー拡張（`link`・`opt`・`--arch rv64`）

`v0.2.9` では、`v0.2.7` で純粋 `.jots` 化した次世代ツール 3 本（`jotlink`・`jotopt`・`jotc_rv64`）をゼロ C++ 統一 CLI ドライバー（`tools/jot.jots` + `tools/run/proclib.jots`）へ直接統合し、公式リリース配布の純粋 `.jots` `jot` / `jot.exe` 単体から `jot link`・`jot opt`・`jot verify --arch rv64`・`jot build --arch rv64` を実行可能にしました。

### 主な変更点

- **ゼロオフセット影響のプロセス解決テーブル拡張（`tools/run/proclib.jots`）**:
  `PL_TEXT` の既存オフセットを 1 バイトも動かさずに `@const bytes PL_EXT_TOOLS = utf8("jotlink|jotopt|jotc_rv64")`（ツール ID `13, 14, 15`）を追加し、`jotrun` / `jotmorph` / `jottest` / `jot` 全体の無回帰と `jothybrid` 検証を維持しました。
- **統一ドライバーコマンドルーティング（`tools/jot.jots`）**:
  `@const bytes JO_EXT = utf8("link|opt|rv64")` と `jo_ext_eq` を追加し、`jot link` → `jotlink`、`jot opt` → `jotopt`、`jot verify|build --arch rv64` → `jotc_rv64` へ透過ディスパッチします（`jot pe-exe = 67,584 B`, `elf-exe = 68,080 B`、`jothybrid` 検証通過）。
- **検証**: 敵対的テスト **Suite 87**（全 87 スイート）を追加し、Windows MSVC `/W4 /WX`（Suite 87 + Suite 58 + `bootstrap_pure.ps1`、警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（Suite 87 + `bootstrap_pure.sh`、警告 0）双方で合格しました。

---

## [v0.2.8] - 2026-12-28 — ゼロ libc カーネル非同期 I/O リング（`cap.io_ring_*`：Linux `io_uring` / Windows `IOCP`）

`v0.2.8` では、ホステッド実行基盤に残っていた非同期 I/O の制約を解消し、外部ライブラリ一切不要のケイパビリティゲート付き **カーネル非同期 I/O リング（`cap.io_ring_*`）** を実装しました。Linux では生システムコール `SYS_io_uring_setup (425)` / `SYS_io_uring_enter (426)` + `mmap` による実機 **`io_uring`**（`liburing` 非依存）、Windows ではネイティブ **`IOCP`**（`CreateIoCompletionPort` + `ReOpenFile(..., FILE_FLAG_OVERLAPPED)` + `GetQueuedCompletionStatusEx`）を直接駆動し、`JOT-CERT/6` + `JOT-HYBRID/8` 全 3 層で形式検証します。

### 主な変更点

- **ゼロ依存カーネル非同期 I/O リングバックエンド（`src/jot_io_ring.hpp`）**:
  - **Linux**：`liburing` ヘッダに一切依存せず 64 バイト `IoUringSqe` / 16 バイト `IoUringCqe` UAPI 構造体を直接定義し、SQ/CQ/SQE リングを `mmap`（`IORING_FEAT_SINGLE_MMAP` 対応）、`std::atomic_ref` による release/acquire メモリバリアでバッチ化された `IORING_OP_READ (22)` / `IORING_OP_WRITE (23)` を投入して `SYS_io_uring_enter` で回収します（seccomp で `io_uring_setup` が拒否された環境のみ `pread`/`pwrite` 完了キューへ透過フォールバック）。
  - **Windows**：ネイティブ `CreateIoCompletionPort (IOCP)` を生成し、サンドボックス隔離済みのファイルハンドルを `ReOpenFile(..., FILE_FLAG_OVERLAPPED)` で同一カーネルオブジェクトのまま非同期再オープン（TOCTOU シンボリックリンク競合ゼロ）、真の overlapped `ReadFile` / `WriteFile` と `GetQueuedCompletionStatusEx` によるバッチ完了回収を行います。
- **ケイパビリティ語彙と `JOT-HYBRID/8` 検証（`src/jot_ir.hpp`, `src/jot_cap_io.hpp`, `src/jot_hybrid_verify.hpp`）**:
  5 つの非同期リング操作（`CapOpId 94..98`）：`cap.io_ring_open(entries)`、`cap.io_ring_submit_read(ring, fd, Buf, len, offset, tag)`（`@cap.grant(fs_read)`）、`cap.io_ring_submit_write(ring, fd, Buf, len, offset, tag)`（`@cap.grant(fs_write)`）、`cap.io_ring_wait(ring, OutEvents, max_events, min_complete, timeout_ms)`（Tier 2 SMT が 16 バイトイベント配列境界を自動証明）、`cap.io_ring_close(ring)` を追加しました。既存 `kCapFsRead | kCapFsWrite` を再利用することで `kHostedCapsMask == 0x1f1fff` / `kKnownCapsMask == 0x1fffff` を完全維持しています。
- **認証済み非同期 I/O リングデモ（`examples/cli_async_io_ring.jots`）＆ 敵対的 Suite 86**:
  `cli_async_io_ring.jots` は `JOT-CERT/6` + `JOT-HYBRID/8` 全 3 層を通過し（`2,521` 命令、診断 0）、バッチ非同期書込／読込＋純粋 `.jots` RFC 6234 SHA-256（`crypto_ct_eq`）照合＋ホストディスク永続性確認まで完走します。権限不足拒否および 16 並列スキャッタ／ギャザー非同期 I/O ストレステストを含む **Suite 86**（全 86 スイート、Suite 57 `kCapOpLast == 98` 同期済み）を追加し、Windows MSVC `/W4 /WX`（**実機 `Windows IOCP`** + Suite 57 `208/208 PASS`、警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（**実機 `Linux io_uring (syscalls 425/426)`** + Suite 57、警告 0）双方で合格しました。

---

## [v0.2.7] - 2026-12-28 — 純粋 `.jots` 自己ホスト次世代ツール群（`jotlink`・`jotopt`・`jotc_rv64`）＆ ゼロ C++ 実機 `qemu-riscv64` ビット一致実証

`v0.2.7` では、次世代主力ツール 3 本を純粋 `.jots` のみで新規実装し、ゼロ C++ の Stage 1 コンパイラ `jotc2` から自己ビルド・自己認証（計 **18 純粋 `.jots` プログラム**、C++・LLVM・リンカ一切不使用）する体制へ拡張しました。さらに、純粋 `.jots` 版 `jotc_rv64` が生成した RISC-V 64 + RVV 1.0（`LMUL=m2, tu, mu`）機械語が、独立 TCB 交差検証のうえ公式 `qemu-riscv64 10.1.2`（`VLEN=128/256/512`）上でビット完全一致で動作することを実証しました。

### 主な変更点

- **純粋 `.jots` 構成的 Merkle DAG 証明リンカ（`tools/jotlink.jots`）**:
  `JOT-COMP-CERT/1` を純粋 `.jots`（`lib/crypto.jots`・`lib/strconv.jots`）で実装しました。`@graph`/`@node`/`@edge` マニフェストを解析し、Windows/Linux 両対応の相対（`../`）・絶対パス解決、`@unit`/`@axiom`/`@wave`/`@silicon` 契約検査、Kahn トポロジカル閉路検出（`cycle_detected` / `unknown_edge_node` をフェイルクローズ拒否）、SHA-256 ノードダイジェスト＋構成的 Merkle ルート計算（`--json` 対応）を備えます。Stage 0 `JOT-CERT/6` + `JOT-HYBRID/8` および純粋 `.jots` CDCL SAT-SMT `jotverify`（`68 proved, 0 refuted`）双方で `VERIFIED` です。
- **純粋 `.jots` 証明付き `@wave` 超最適化器（`tools/jotopt.jots`）**:
  `JOT-SUPEROPT/1` を純粋 `.jots` で実装しました。変換前後の `L0 @axiom` を定数時間 `crypto_ct_eq` で不変検証しつつ、副作用命令（`cap.*`/`call.*`/`store.*`）を厳格保持した反復不動点死滅 SSA 除去（`--write <out.jots>`・`--json` 対応）を実行します。`examples/opt_redundant_dsp.jots` を `35 -> 30` 行（`eliminated=5`）に削減し、出力ファイルが Stage 0 `JOT-HYBRID/8` 全 3 層で独立 `VERIFIED` となることを確認済みです（純粋 `.jots` `jotverify`：`54 proved, 0 refuted`）。
- **純粋 `.jots` ゼロ LLVM RISC-V 64（`RV64GC` + `RVV 1.0`）コンパイラ＆TCB（`tools/jotc_rv64.jots`）**:
  VLA `RVV 1.0`（`LMUL=m2, tu, mu`）およびスカラ `RV64IM` 機械語（`axpy_f32`、順序付き `vfredosum.vs` による `dot_f64`、`fnv1a_hash_u8`）を生成し、独立した純粋 `.jots` `JOT-RV64-CERT/1` Minimal TCB デコーダ（`ecall`/`ebreak`・間接 `jalr`・不正 `vset*vli` を拒否）で全語を検査した上で、`.text`/`.note.jot.cert`/`.symtab`/`.strtab`/`.shstrtab` を備えたゼロリンカ `EM_RISCV`（`e_machine=243`, `EF_RISCV_FLOAT_ABI_DOUBLE=4`）ELF64 `ET_REL`（`.o`）を出力します（純粋 `.jots` `jotverify`：`60 proved, 0 refuted`）。
- **ゼロ C++ 純粋ブートストラップ拡張（`scripts/bootstrap_pure.{ps1,sh}` ＆ Suite 58 / 85）**:
  ゼロ C++ ブートストラップおよび公式リリース配布物を 15 → **18 純粋 `.jots` プログラム**へ拡張しつつ、`jotc2 == jotc3` クロス OS 不動点（`pe-exe: a72036de...`, `elf-exe: 20c3272a...`）を完全維持しました。敵対的テスト **Suite 85**（全 85 スイート）を追加し、Windows MSVC `/W4 /WX`（Suite 85＋Suite 58 `148/148 PASS`、警告 0）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（**Suite 85 `9/9 PASS`：純粋 `.jots` 生成 RV64+RVV コードの実機 `qemu-riscv64 10.1.2` `VLEN=128/256/512` 7 回実行ビット一致**＋`bootstrap_pure.sh`、警告 0）を確認しました。

---

## [v0.2.6] - 2026-12-28 — 実機 QEMU SLIRP ベアメタル `jot OS v6`：実 VirtIO-net レガシー PCI Split-Virtqueue RX/TX DMA（ライブ ARP ＆ ICMP Ping）

`v0.2.6` により、ゼロリンカ・ベアメタルマイクロカーネル（`--format elf-kernel`）の 3 大ハードウェア I/O — **ストレージ**（`v0.2.4` VirtIO-blk DMA）・**グラフィックス**（`v0.2.4` Bochs VBE LFB）・**実ネットワーク**（`v0.2.6` VirtIO-net RX/TX DMA）— がすべて実機 QEMU 上で揃いました。C・libc・リンカ・LLVM を一切使わず、`JOT-CERT/6` + `JOT-HYBRID/8` 全 3 層認証済みの純粋 `.jots` ネットワークスタックが QEMU 10.1.2 の SLIRP ルータ（`10.0.2.15 ↔ 10.0.2.2`）とライブで ARP 解決・IPv4/ICMP Ping 往復を完走します。

### 主な変更点

- **実 VirtIO-net レガシー PCI Split-Virtqueue RX/TX DMA（`cap.hal_net_tx` / `cap.hal_net_rx`）**（`src/jot_ir.hpp`, `src/jot_aot_emit.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_kernel_emit.hpp`）:
  フリースタンディング HAL ケイパビリティ `cap.hal_net_tx(Frame, len)`（`CapOpId 92`, `@cap.grant(mmio)`）および `cap.hal_net_rx(Buf, cap, poll_iters)`（`CapOpId 93`, `@cap.grant(mmio)`）を追加しました。`ExeConfig::hal_ops_v024` bit 2 で厳格にゲートし（`jot_os_kernel`〜`v5` への影響 0 バイト）、ガード付き `.bss` RX/TX Split-Virtqueue（各 32 KiB）＋16 KiB DMA パケットバッファ（RX 4 枚×2048 B＋TX 2048 B）を配置し、レガシー VirtIO-net PCI（`0x1AF4:0x1000`）の Bus Master DMA（`0x0005`）・`GUEST_FEATURES = 0`（10 バイト legacy `virtio_net_hdr`）・RX キュー 0 事前投入／再投入・TX キュー 1 送信完了ポーリングを実装しています。
- **`CapHost`（`JOT-HYBRID/8`）決定論 ARP/ICMP 参照モデル**（`src/jot_hybrid_verify.hpp`）:
  検証器の参照ホストにも ARP Reply / ICMP Echo Reply 応答モデルを組み込み、`examples/jot_os_kernel_v6.jots` が `JOT-CERT/6`（`zero_alloc=PASS`, `2,394` 命令）＋ `JOT-HYBRID/8` 全 3 層でクロス OS ビット一致（`cert_digest: 09a0cf52...`）通過することを確認しました。
- **ベアメタル `jot OS v6` ライブ ARP ＆ ICMP Ping 実証**（`examples/jot_os_kernel_v6.jots`）:
  ゼロリンカ `ElfKernel = 26,576 B`。実機 `qemu-system-x86_64 10.1.2`（`-netdev user,id=n0 -device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56`）上で起動し、Ring-3 IPC（`[P1][P2]`）に加え、42 バイト ARP Request → ライブ ARP Reply（`arp_ok=1`）、純粋 `.jots` RFC 1071 チェックサム計算（`v6_inet_csum`）による 64 バイト IPv4+ICMP Echo Request → ライブ ICMP Echo Reply＋22 バイトペイロード完全一致（`"JOT-OS-V6-VIRTIO-PING!"`, `icmp_ok=1`）を実証しました。
- **検証**: 敵対的テスト **Suite 84**（全 84 スイート、Suite 57 `kCapOpLast == 93` 同期済み）を追加し、Windows MSVC `/W4 /WX`（Suite 84/82/57）および Linux GCC 14.3.0 `-Wall -Wextra -Werror`（Suite 84 実機 QEMU SLIRP ARP+ICMP PASS・Suite 82 `v5` 無回帰 PASS、警告 0）を確認しました。

---

## [v0.2.5] - 2026-12-28 — 公式 `qemu-aarch64` / `qemu-riscv64` 実実行による 3-ISA ビット一致実証（`RVV 1.0` VLA `VLEN=128/256/512`）

`v0.2.5` では、自作エミュレータとゼロ LLVM コンパイラの間に潜む「共犯バグ」を ARM64・RISC-V 64 でも根絶するため、既存の認証済み計算・スカラ・ハードリアルタイム全 7 カーネルを公式 **`qemu-aarch64 10.1.2`** および **`qemu-riscv64 10.1.2`**（3 種のハードウェアベクトル長 **`VLEN=128 / 256 / 512`**）上で実実行し、**3 アーキテクチャ完全ビット一致（0 ULP：x86-64 AVX2 ⇔ ARM64 NEON ⇔ RISC-V 64 RVV 1.0）** を実証しました。初回実行で実ハードウェア RVV 1.0 のバグ 2 件を捕捉・修正しています。

### 主な変更点

- **ゼロリンカ Cross-ISA QEMU 実行ハーネス**（`src/jot_cross_isa_harness.hpp`）:
  `JOT-ARM64-CERT/2`・`JOT-RV64-CERT/1` 認証済み機械語を無改変で包む 64 KiB ページ対応 W^X 静的 ELF64 ハーネスエミッタ（`emit_arm64_qemu_harness` / `emit_rv64_qemu_harness`）を新設しました。未認証証明書のフェイルクローズ拒否、AAPCS64 / LP64D 引数配置、callee-saved レジスタカナリア監視（`x20` / `s1` 破壊時は終了コード `77`）、raw Linux `write`/`exit_group` による戻り値＋全出力バッファのダンプを備えます。
- **実機 `qemu-riscv64` で捕捉・修正した実ハードウェア RVV 1.0 バグ 2 件**（`src/jot_rv64_emit.hpp`, `src/jot_rv64_tcb.hpp`）:
  `qemu-riscv64 -cpu rv64,v=true,vlen=128` での実実行により、固定 `VLEN=256` 自作エミュレータでは検出不能だった実シリコン向け仕様バグ 2 件を即座に発見・修正しました：
  1. **128-bit RVV シリコンでの `LMUL=m1` レーンクランプ**：`LMUL=m2`＋偶数ベクトルレジスタ群（`v2..v26`, スクラッチ `v28/v30`）へ昇格し、単一バイナリで `VLEN=128/256/512+` すべての RVV 1.0 ハードウェア上で `vec<f32,8>` / `vec<f64,4>` を完全 VLA 実行可能にしました（`JOT-RV64-CERT/1` も `m1`/`m2` 対応へ更新）。
  2. **Tail-Agnostic（`vta=1`）によるマスク外テール破壊**：`vset*vli` を **`tu, mu`（Tail/Mask Undisturbed）** へ変更し、`load.masked` / `mask.lt_u32` の非活性テール要素ゼロ初期化をハードウェア保証しました。
  あわせて死滅オペランドの即時再利用（in-place `vfmacc.vv`、`select` でのマスクレジスタ即時回収）と枯渇時フェイルクローズ化を導入し、`rt_rigid_step_f32` をスタックスピルゼロで 13 本の `m2` グループ内に収めました。
- **検証**: 敵対的テスト **Suite 83**（全 83 スイート）を追加し、全 7 カーネル（`axpy_f32`, `clamp_sum_f32`, `dot_f64`, `fnv1a_hash_u8`, `binary_search_u64`, `rt_pid_control_f32`, `rt_rigid_step_f32`）の **x86-64 AVX2 ネイティブ == `qemu-aarch64 10.1.2`（7/7） == `qemu-riscv64 10.1.2`（7/7・15 回 `VLEN=128/256/512` 実行）** ビット完全一致および Suite 79 の無回帰を Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror` 双方（警告 0）で確認しました。

---

## [v0.2.4] - 2026-12-28 — 実機 QEMU ベアメタル `jot OS v5`：実 VirtIO-blk レガシー PCI Split-Virtqueue DMA ＆ Bochs VBE リニアフレームバッファ

`v0.2.4` では、ゼロリンカ・ベアメタルマイクロカーネル（`--format elf-kernel`）を PCI デバイス検出段階から **実機 `qemu-system-x86_64` 上での実ハードウェア DMA ストレージ読み書きおよび実リニアフレームバッファ描画** へ引き上げました。既存の `jot_os_kernel`〜`v4` への回帰をゼロに保ちつつ、すべての Ring-0 特権命令をカーネルエミッタのケイパビリティディスパッチャ内に厳格に閉じ込めています。

### 主な変更点

- **実 VirtIO-blk レガシー PCI Split-Virtqueue 512B セクタ DMA（`cap.hal_blk_rw`）**（`src/jot_ir.hpp`, `src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_kernel_emit.hpp`）:
  フリースタンディング HAL ケイパビリティ `cap.hal_blk_rw(Buf, len, sector, is_write)`（CapOpId `90`、`@cap.grant(mmio)` 必須）を追加しました。`hal_blk_rw` を使うユニットに限って（`ExeConfig::hal_ops_v024`）ハードウェアガード付き 1:1 `.bss` DMA ページ（`dma_vring` 32 KiB・`dma_data` 4 KiB バウンスページ）を配置し、レガシー VirtIO-blk PCI（`0x1AF4:0x1001`）の PCI I/O + Bus Master DMA（`0x0005`）を有効化、BAR0 I/O ポート経由で Split-Virtqueue を初期化し、3 記述子チェーン（`virtio_blk_outhdr → 512B データ → ステータス`）による実セクタ DMA 読み書きと `VIRTIO_BLK_S_OK == 0` 検証を行います。
- **実 Bochs VBE 32bpp リニアフレームバッファ描画＆実 VRAM リードバック検証（`cap.hal_fb_blit`）**（`src/jot_kernel_emit.hpp`, `src/jot_hybrid_verify.hpp`）:
  フリースタンディング HAL ケイパビリティ `cap.hal_fb_blit(Pixels, bytes, width, height)`（CapOpId `91`、`@cap.grant(mmio)` 必須）を追加しました。Bochs VGA（`0x1234:0x1111`）の PCI Memory Space を有効化して BAR0 LFB を `pd_high` に W^X `NX | Uncached | RW` 2 MiB ページ×2 枚として動的マップ＋`cr3` TLB フラッシュし、Bochs VBE DISPI（`0x01CE`/`0x01CF`）を `width × height × 32bpp LFB` へ設定したうえで検証済みピクセル列を実 VRAM へ書き込み、`mfence` 後に実 VRAM から全ピクセルを読み戻して `CapHost`（`JOT-HYBRID/8`）とビット一致する順序依存チェックサムを返します。
- **検証済みベアメタル `jot OS v5` ＆ 実機 QEMU ホストディスク永続化実証**（`examples/jot_os_kernel_v5.jots`）:
  `JOT-CERT/6`（`zero_alloc=PASS`, `4,317` 命令）＋ `JOT-HYBRID/8` 全 3 層 `VERIFIED` のゼロリンカ `ElfKernel`（`35,048 B`）を生成しました。実機 `qemu-system-x86_64 10.1.2`（`-vga std -drive ... -device virtio-blk-pci,disable-modern=on`）上で起動し、マルチプロセス Ring-3 IPC（`[P1][P2]`）、ホスト側初期シード済みセクタ `0` の実 DMA 読込、純粋 `.jots` RFC 6234 SHA-256 ダイジェスト計算、認証ブロック `"JOTBLK5!" || SHA-256(sector0) || (sector0[40..511] ^ 0x5A)` の実ディスクセクタ `1` への DMA 書込＆読戻一致（`crypto_ct_eq`）、`64×64` ARGB32 パターンの実 Bochs VBE LFB 描画＆VRAM リードバック一致（`fb_ok=1`）を完走し、QEMU 終了後にホスト側 `disk.img` セクタ `1` の SHA-256・全バイト永続化を検証しました。
- **検証**: 敵対的テスト **Suite 82**（全 82 スイート）を追加し、3 層検証・`@cap.grant(mmio)` 未付与時のフェイルクローズ拒否、`jot_os_kernel_v4`（`37,416 B`）・`v3`（`25,744 B`）の無回帰、および Linux 実機 QEMU 10.1.2 ブート＋ホストディスク永続化検証を Windows MSVC `/W4 /WX`・Linux GCC 14.3.0 `-Wall -Wextra -Werror` 双方（警告 0）で PASS 確認しました。

---

## [v0.2.3] - 2026-12-28 — Stage 1 自己ホスト同期（16 スロット `local.buf`・ゼロ C++ CDCL SMT 検証・Stage 1 生成ゼロ libc TLS 1.3 PKI 単独バイナリ）

`v0.2.3` では、純粋 `.jots` 自己ホストコンパイラ（`stage1/jotc.jots`）およびゼロ C++ CDCL SAT-SMT 検証器（`tools/jotverify.jots`）を `v0.2.2` の X.509 v3 PKI・認証付き TLS 1.3 スタックと完全同期しました。Linux Peak RSS 増分 **0 KiB** のままクロス OS ビット一致 3 段不動点を達成し、Stage 1 単体（C++・LLVM・リンカ・OpenSSL すべて不使用）で自己認証およびゼロ libc 単独実行ファイル（Windows `pe-exe` `74,752 B` / Linux 静的 PIE `elf-exe` `76,456 B`）を出力して実機 OpenSSL 3 とのライブ 3 層 PKI TLS 1.3 通信・MITM 遮断を実証しています。

### 主な変更点

- **Stage 1 `local.buf` 上限拡張（`4 → 16` スロット・RSS 増分 0 KiB）**（`stage1/codegen_x64.jots`, `stage1/runtime_x64.jots`）:
  関数単位のパラメータ／ローカルバッファ記述子テーブル（`reg[32]`, `local_n[16]`, `local_off[16]`, `local_size[16]`）を既存使用済み 4 KiB ページ内の `Work[139392..139471]` へ再配置し、Linux 追加ページ確保ゼロのまま関数あたり `local.buf` 上限を 4 から 16 へ拡張しました。クロス OS ビット一致の 3 段不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）`pe-exe = a72036de6d0851401ac09dbd7237d41abd1820d2569a8c8a7f4d9e9cb6955838`（`310,272 B`）・`elf-exe = 20c3272a7c2093e17196f9eaf0d224e8042ea2eea714451425f787aa8565e4ac`（`314,408 B`）を確認し、`scripts/bootstrap_pure.{ps1,sh}`・`tests/jot_adversarial_tests.cpp` の記録値を同期しています。
- **ゼロ C++ CDCL SAT-SMT による `lib/x509.jots` 境界硬化**（`lib/x509.jots`）:
  `jotc2` が C++ ゼロでビルドした純粋 `.jots` 製 CDCL SAT-SMT 検証器 `tools/jotverify.jots` で `examples/x509_verify_chain.jots`・`examples/cli_tls13_pki_client.jots` を検証したところ、4 箇所の `u64` 加算ラップアラウンド／空リージョン（`CN == 0`）境界反例を自動検出しました。すべて修正した結果、3 ユニット全件で **`VERIFIED`（0 refuted）**（`v022_x509_chain`: 80 proved、`cli_tls13_pki_client`: 200 proved、`v011_x509_verify`: 80 proved）を達成しています。
- **Stage 1 単体生成のゼロ libc 認証付き TLS 1.3 PKI 実行ファイル**（`examples/cli_tls13_pki_client.jots`, `examples/x509_verify_chain.jots`）:
  純粋 `.jots` `jotc2` が `v011_x509_verify`（`zero_alloc`）・`v022_x509_chain`（`zero_alloc`）・`cli_tls13_pki_client`（`11,815 insts, 105 fns`）を `JOT-S1-CERT/1` で自己認証し、Windows `pe-exe`（`74,752 B`）および Linux 静的 PIE `elf-exe`（`76,456 B`）を決定論的に出力します。生成された単独バイナリが実機 OpenSSL 3 3 層 PKI サーバに対してワイルドカード SAN 認証・暗号化 HTTPS 通信を成功させ、偽 Root CA・不一致ホスト名 MITM を `TLS13_PKI FAIL_CHAIN` で即時拒否することを実証しました。
- **検証**: 敵対的テスト **Suite 81**（全 81 スイート）を追加し、`scripts/bootstrap_stage1.ps1`・`scripts/bootstrap_pure.{ps1,sh}`（15 純粋 `.jots` ツール＋11 スイート `jot test`）・Linux Peak RSS 予算検査を含め Windows MSVC `/W4 /WX`・Linux GCC `-Wall -Wextra -Werror` 双方（警告 0）で PASS を確認しました。

---

## [v0.2.2] - 2026-12-28 — 純粋 `.jots` RFC 5280 X.509 v3 PKI ルート CA 証明書チェーン完全検証 ＆ 認証付き RFC 8446 TLS 1.3 クライアント

`v0.2.2` では、`jot` のゼロ libc ネットワークスタックに残っていた X.509 PKI 認証の制約を解消しました。OpenSSL・BoringSSL・libc を一切リンクせず、純粋 `.jots` の検証済みコードのみで **RFC 5280 準拠 X.509 v3 ルート CA 証明書チェーン検証**（Leaf → 中間 CA → 固定トラストアンカー Root CA の ECDSA P-256 署名連鎖・Issuer/Subject DN 連鎖・`BasicConstraints` `cA=TRUE`・`pathLenConstraint`・`UTCTime`/`GeneralizedTime` 有効期限・RFC 6125 `SubjectAltName` 完全一致／ワイルドカード／SAN 優先規約／CN フォールバック）および **RFC 8446 §4.4.2–4.4.3 TLS 1.3 `Certificate` / `CertificateVerify`（`ecdsa_secp256r1_sha256` / `0x0403`）認証**を実装し、実機 OpenSSL 3 HTTPS サーバとの 3 層 PKI 相互接続・MITM 遮断を実証しました。

### 主な変更点

- **純粋 `.jots` RFC 5280 X.509 v3 チェーン検証 ＆ RFC 8446 `CertificateVerify` 検証器**（`lib/x509.jots`）:
  既存の `x509_verify_cert_p256` との後方互換を維持しつつ、`x509_parse_time_unix`（厳格 DER `UTCTime` / `GeneralizedTime` → グレゴリオ暦 Unix 秒変換）、`x509_parse_extensions`（`BasicConstraints` OID `2.5.29.19` の `cA` / `pathLenConstraint` および `SubjectAltName` OID `2.5.29.17` 抽出）、`x509_parse_der_p256_at` / `x509_parse_der_p256_full`（外殻・TBS 双方の `ecdsa-with-SHA256` OID `1.2.840.10045.4.3.2` 検査付き）、`x509_match_dns_label` / `x509_match_hostname`（大文字小文字非区別・左端単一ラベルワイルドカード `*.domain.tld`・SAN 存在時の CN フォールバック禁止・SAN 非存在時の CN フォールバック）、`x509_verify_chain_p256`（最大 4 枚のトップダウン検証・Root CA 自己署名検査・SHA-256 ルート重複スキップ・DN 連鎖・時刻有効性・`cA=TRUE`・RFC 5280 §6.1.4 `pathLenConstraint`）、および `x509_verify_tls13_cert_verify_p256`（RFC 8446 §4.4.3 の 130 バイト署名対象 `64×0x20 || "TLS 1.3, server CertificateVerify" || 0x00 || TranscriptHash` の ECDSA P-256 検証）を追加しました。
- **RFC 8446 TLS 1.3 ハンドシェイクパーサ ＆ 認証付き PKI HTTPS クライアント**（`lib/tls13.jots`, `examples/x509_verify_chain.jots`, `examples/cli_tls13_pki_client.jots`）:
  `lib/tls13.jots` に `tls13_parse_cert_chain`（タイプ `11`）と `tls13_find_cert_verify`（タイプ `15`）を追加しました。純粋ゼロアロケーション検証ユニット `examples/x509_verify_chain.jots`（`@cap.grant(none)`, `proof.zero_alloc()`）と、固定 Root CA DER をディスクから読み込み `cap.clock_wall_ns()` による実時刻有効期限・3 層 PKI チェーン・`CertificateVerify`・`Finished` HMAC をすべて検証してから暗号化 HTTP/1.1 通信を行う `examples/cli_tls13_pki_client.jots` を新設しました。
- **検証**: 敵対的テスト **Suite 80**（全 80 スイート）を追加し、`JOT-CERT/6`（`proof.zero_alloc()`）、ワイルドカード SAN・SAN 優先規約・CN フォールバック、**8/8** のオフライン敵対的拒否（偽 Root CA・期限切れ／未発効・非 CA 中間証明書 `cA=FALSE`・`pathLenConstraint=0` 違反・中間／リーフ／`CertificateVerify` 1 ビット改ざん）、および **4/4** の実機 OpenSSL 3 TLS 1.3 3 層 PKI ライブ接続＆MITM 拒否（正常通信 PASS、偽 Root CA・不一致ホスト名・期限切れリーフのライブ `TLS13_PKI FAIL_CHAIN` 拒否）を Windows MSVC `/W4 /WX`・Linux GCC 13 `-Wall -Wextra -Werror` 双方（警告 0）で実証しました。

---

## [v0.2.1] - 2026-12-28 — ゼロ LLVM RISC-V 64（`RV64GC` + `RVV 1.0`）バックエンド・`JOT-RV64-CERT/1` Minimal TCB・ゼロリンカ `EM_RISCV` ELF64

`v0.2.1` では、外部アセンブラ・リンカ・LLVM を一切使わない **RISC-V 64（`RV64GC` + `RVV 1.0` ベクトル拡張）ネイティブバックエンド**を新設し、`jot` を **6 ターゲット・ゼロ LLVM コンパイラ**（**x86-64 AVX2** / **ARM64 NEON** / **RISC-V 64 RVV** / **NVIDIA PTX** / **Vulkan SPIR-V 1.3** / **WebAssembly 1.0**）へ拡張しました。既存の純粋 `L0 @axiom / L2 @wave` ユニット（SIMD ベクトル計算・スカラ制御フロー・ハードリアルタイム `proof.wcet_cycles` / `proof.zero_alloc()` カーネル）をそのまま RV64IMFD + RVV 1.0（`VLEN=256`）機械語へ直接コンパイルし、独立 Minimal TCB `JOT-RV64-CERT/1` でゼロトラスト認証したうえで、決定論エミュレータによるビット一致検証および W^X `EM_RISCV` ELF64 バイナリ出力を実現しています。

### 主な変更点

- **独立 RISC-V 64 Minimal TCB ＆ 決定論 RV64GC+RVV エミュレータ**（`src/jot_rv64_tcb.hpp`）:
  エンコーダと完全分離された独立検証器 `verify_rv64_machine_code()`（`JOT-RV64-CERT/1`）を実装しました。固定長 32-bit リトルエンディアン RV64IMFD + RVV 1.0 命令を厳格ホワイトリストで復号し、`ecall`（`hazard.syscall`）・`ebreak`/CSR（`hazard.trap`/`hazard.privileged`）・間接 `jalr`（`hazard.indirect_branch`）・プラットフォームレジスタ（`gp`/`tp`）書換・未退避の LP64D callee-saved（`s0..s11`/`fs0..fs11`）書換（`abi.nonvolatile_reg`）・未検証スタック操作（`abi.stack_oob`/`abi.stack_escape`）・範囲外分岐（`cfi.branch_out_of_bounds`）・末尾 `ret` 欠落・静的 `proof.wcet_cycles`/`proof.zero_alloc()` 違反をフェイルクローズで遮断して SHA-256 証明書 `Rv64Certificate` を発行します。あわせて境界検証・LP64D カナリア監視・厳密 IEEE-754 FMA・`VLEN=256` RVV 1.0 状態を持つ決定論エミュレータ `emulate_rv64()` を実装しました。
- **汎用 `@wave` → RV64GC + RVV 1.0 コンパイラ ＆ ゼロリンカ `EM_RISCV` ELF64 エミッタ**（`src/jot_rv64_emit.hpp`）:
  汎用 `@wave` SSA を LP64D RV64IMFD + RVV 1.0（`vsetivli`・ハードウェア長指定 `vsetvli` による分岐なしマスクテール・`vle32.v`/`vse32.v`/`vle64.v`/`vse64.v`・`vfmacc.vv`・`vfmin`/`vfmax`・`vfredosum.vs`/`vfredmax.vs`・`vmflt.vv`・`vmerge.vvm`）へ直接下げ、スコープ連動の生存区間解放と正規プロローグ／エピローグ付きスタックフレームを合成します。ゼロリンカで決定論的な `EM_RISCV`（`243`, `EF_RISCV_FLOAT_ABI_DOUBLE`）ELF64（`elf-obj` `.o`・W^X `elf-so` `.so`・W^X 静的 PIE `elf-exe`、`.note.jot.cert` 出自ノート付き）を直接生成します。
- **CLI 統合**（`src/jot_main.cpp`）:
  `jot verify <file.jots> --arch rv64 [--json]`（`schema: jot.verify.rv64/1`）および `jot build <file.jots> --arch rv64 --format elf-obj|elf-so|elf-exe -o <out> [--json]` を追加しました。
- **検証**: 敵対的テスト **Suite 79**（`7/7 PASS`・全 79 スイート）を追加し、既存 7 カーネル（`axpy_f32`, `clamp_sum_f32`, `dot_f64`, `fnv1a_hash_u8`, `binary_search_u64`, `rt_pid_control_f32`, `rt_rigid_step_f32`）のビット完全一致、**6/6** 改ざん拒否、`EM_RISCV` ELF64 決定論出力を Windows MSVC `/W4 /WX`・Linux GCC 13 `-Wall -Wextra -Werror` 双方（警告 0・クロス OS `cert_digest` ビット完全一致）で実証しました。

---

## [v0.2.0] - 2026-12-28 — 実機ゼロトラスト GPU 実行（Ada Tensor Core BF16 GEMM 35.5 TFLOP/s・ゼロ SDK Vulkan 1.3 コンピュートランタイム）

`v0.2.0` では、`jot` のゼロ LLVM GPU スタックを CPU エミュレーション中心の検証から、**実機 NVIDIA CUDA（`sm_89` Ada Lovelace Tensor Core）および実機 Khronos Vulkan 1.3 Compute（`vulkan-1.dll` / `libvulkan.so.1`）の双方でのライブ実行**へ引き上げました。同時に、GPU 非搭載の CI ランナーや `CUDA_VISIBLE_DEVICES=-1` 指定時には 100% 決定論的な CPU エミュレータへ自動フォールバックする設計を維持しています。なお、以下の実機 GPU 計測値はすべてローカル PC の **NVIDIA GeForce RTX 4070 Ti SUPER**（`sm_89`, 66 SMs, 16 GB GDDR6X, ドライバ 610.88 / CUDA 13.3, Vulkan 1.4.341）での実測であり、共有クラウド環境である Google Colab（Tesla T4）での計測値とは明確に区別して記載しています。

### 主な変更点

- **ゼロ SDK Vulkan 1.3 コンピュート・ドライバランタイム**（`src/jot_vulkan_runtime.hpp`）:
  Vulkan SDK のヘッダやリンクライブラリを一切使わず、`vulkan-1.dll`（Windows）または `libvulkan.so.1`（Linux）を動的解決するスタンドアロン Vulkan コンピュートランタイム（`jot::vk::VulkanCompute`）を実装しました。`dispatch_verified_spirv()` は `vkCreateShaderModule` を呼ぶ**前**に必ず独立 Minimal TCB `JOT-SPIRV-CERT/1`（`spirv::verify_spirv_kernel`）で生 SPIR-V バイナリを検証し、未認証・改ざんバイナリを GPU ドライバへ渡すことなくフェイルクローズで拒否します（`JOT_VULKAN_DISABLE=1` / `CUDA_VISIBLE_DEVICES=-1` に対応）。
- **`@cap.grant(gpu)` デュアル ISA ブリッジの実機ハードウェア高速化**（`src/jot_cap_gpu.hpp`）:
  `cap.gpu_dispatch_ptx` が認証済みバイナリ SPIR-V 1.3 を実機 Vulkan 1.3 GPU へ直接ディスパッチし、GPU 非搭載時や無効化時はロックステップ CPU SPIR-V エミュレータへ透過的にフォールバックするよう拡張しました。世代タグ付き `GpuBuffer` 管理・書き込みエイリアス禁止・改ざん時 `cap.gpu_cert_denied` 拒否はそのまま維持されます。
- **レジスタ転送最適化 Ada Tensor Core BF16 GEMM（実測 `35.54 TFLOP/s`・誤差 `0`）**（`src/jot_ptx_compiler.hpp`, `kernels/gpu_tensorcore_gemm_bf16.jots`, `kernels/gpu_tensorcore_gemm_bf16_tiled.jots`）:
  PTX コンパイラに安全な破棄可能 L3 最適化パス（`detect_mma_reg_tiles` / `try_mma_reg_forward`）を追加し、`gpu.mma_m16n8k16_{bf16,f16}` のプライベート累積出力を共有メモリ経由せずワープのレジスタへ直接転送するようにしました。`L0 @axiom`・`L2 @wave`・`JOT-PTX-CERT/1` を一切変更・緩和せずに K ステップあたり 32 命令の `st.shared.f32`/`ld.shared.f32` と 4-way バンク衝突を除去しています。あわせて、4 ワープ `64×32` CTA タイル＋2×2 レジスタフラグメント再利用を行う `kernels/gpu_tensorcore_gemm_bf16_tiled.jots` を追加しました。
- **実機 RTX 4070 Ti SUPER（`sm_89` / Vulkan `1.4.341`）計測結果**（`src/jot_bench.cpp` `jot bench --gpu`）:
  - `gpu_tensorcore_gemm_bf16_tiled`（ゼロ LLVM PTX `sm_89`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`）: `1024³` で **`29.96 TFLOP/s`**（`71.7 µs`）、`2048³` で **`35.54 TFLOP/s`**（`483.3 µs`）、`4096³` で **`33.05 TFLOP/s`**（`4.16 ms`）、いずれも **`max|gpu-ref| = 0`（ビット完全一致）**（レジスタ転送前の `16.4–18.2 TFLOP/s` から約 `1.8×` 高速化、FP32 `gpu_gemm_f32` の `8.46 TFLOP/s` 比で `4.2×` 高速）。
  - `gpu_pathtracer_4k`: 実機 Vulkan 1.3 で **`0.295 ms`**（CPU エミュレータ比・実機 CUDA `sm_89` 比ともにチャネル差分 `0`）。
  - `gpu_shared_reduce_f32`（`Workgroup` 共有メモリ＋`OpControlBarrier`＋`PushConstant`＋`wave.if`/`wave.for`）: 実機 Vulkan 1.3 で **`0.116 ms`**（参照値比誤差 `0`・実機 CUDA `sm_89` と完全一致）。
  - `jot bench --gpu` 全 55 ケース CUDA 実機パリティ PASS（`gpu_gemm_f32` `8,456 GFLOP/s`、`gpu_flash_attn_f32` `1,440 GFLOP/s`、`gpu_rigid_step_f32` `1,725 GB/s`、`gpu_physics_broadphase_f32` `295–330 Gpair/s`、`GpuRtBridge` 300/300 & 60/60 フレーム ビット完全一致）。
- **検証**: 敵対的テスト **Suite 78**（全 78 スイート）を追加し、Windows MSVC `/W4 /WX`（RTX 4070 Ti SUPER 実機 CUDA＋Vulkan モードおよび `CUDA_VISIBLE_DEVICES=-1` CPU フォールバックモードの双方）および Linux GCC `-Wall -Wextra -Werror`（警告 0・CPU フォールバックモード）で PASS を確認しました。

---

## [v0.1.9] - 2026-12-28 — 実機 QEMU ゼロトラスト・ベアメタル `jot OS v4`（マルチプロセス Ring-3 IPC・Merkle ブロックストア・VirtIO-blk/gpu/net）

`v0.1.9` は純粋 `jot` 次世代ロードマップ 5 段階の総仕上げとして、リンカ不要のベアメタル x86-64 カーネル（`--format elf-kernel`）を単一 Ring-3 テストからマルチプロセス・ケイパビリティ隔離マイクロカーネルへ進化させました。実機 `qemu-system-x86_64` 上でプリエンプティブ PIT IRQ0 タイマ割り込み・ハードウェアガード隔離された 2 本の Ring-3 タスク間 `syscall`/`sysretq` IPC・ゼロアロケーション RFC 6234 SHA-256 Merkle ブロックストア（改ざん検知付き）・VirtIO-blk / VirtIO-gpu / VirtIO-net 3 デバイス列挙を完全実証しています。

### 主な変更点

- **マルチプロセス隔離 Ring-3 (`CPL=3`) スタック & ハードウェア IPC ゲート**（`src/jot_kernel_emit.hpp`, `src/jot_hybrid_verify.hpp`）:
  ベアメタル ELF64 ページテーブルを拡張し、未マップ・ガードページで隔てられた 2 本の Ring-3 ユーザースタック（`guard | user_stack | guard | user_stack1 | guard`、いずれも `P|RW|U|NX`・起動時 W^X 自己監査対象）と 96B の 3 スロット W^X RX ユーザーコードページ（`v3` 互換・Producer タスク・Consumer タスク）を配置しました。`HalState::ipc_msg` と `IA32_LSTAR` ハードウェア `syscall`（`SYS_IPC_SEND` `[P1]` / `SYS_IPC_RECV` `[P2]`）を追加し、`JOT-HYBRID/8` フリースタンディング参照ホストモデルも厳密同期させています。
- **ゼロアロケーション SHA-256 Merkle コンテンツアドレス・ブロックストア & VirtIO-net フレームカーネル**（`kernels/os_merkle_blkfs.jots`）:
  `lib/crypto.jots`（`crypto_sha256`・`crypto_ct_eq`）を用いた純粋 `.jots` `proof.zero_alloc()` カーネルを追加しました。64 バイトブロックから SHA-256 Merkle ルートを構築・検証し、1 ビット改ざんを定数時間比較で確実に拒否（`mfs_tamper=1`）するほか、RFC 1071 IPv4/UDP ヘッダチェックサムの構築・検証（`net_csum=1`）を行います。
- **実機 QEMU ベアメタル `jot OS v4` マイクロカーネル**（`examples/jot_os_kernel_v4.jots`）:
  `jot_os_kernel_v4.jots` を `verify_ir`・`JOT-CERT/6`（`proof.zero_alloc()`）・`JOT-HYBRID/8` で完全検証し、単独 **37,416 B** のゼロリンカ ELF64 イメージを生成して `-device virtio-blk-pci`・`-device virtio-gpu-pci`・`-device virtio-net-pci` 構成の `qemu-system-x86_64` で実機ブートしました。プリエンプティブ PIT IRQ0 タイマ（`ticks>=2`）、W^X ページング（`wx=1`）、3 種 VirtIO デバイス検出（`vblk=1 vgpu=1 vnet=1`）、隔離 Ring-3 タスク間 IPC（`[P1][P2]`、`p1_exit=1017 p2_ipc=439`）、Merkle ブロック検証・改ざん拒否（`mfs_ok=1 mfs_tamper=1`）、IPv4 チェックサム（`net_csum=1 PASS`）を実証しています。
- **検証**: 敵対的テスト **Suite 77**（Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0、Linux 上での `jot_os_kernel_v4`・`v3` 両カーネルの QEMU 実機ブート PASS）を追加しました。

---

## [v0.1.8] - 2026-12-28 — フル機能 SPIR-V 1.3 コンピュート・デュアル ISA GPU ブリッジ・テンソル／グラフ自動微分

`v0.1.8` では、`jot` のゼロ LLVM GPU・微分可能 AI スタックを単一要素シェーダから、構造化制御フロー・共有メモリ・マルチカーネル逆伝播グラフへ拡張しました。純粋 `.jots` GPU カーネルが条件分岐・ループ・`Workgroup` 共有メモリ・バリア同期・`PushConstant` スカラーを Vulkan SPIR-V 1.3 と NVIDIA PTX `sm_89` の両方で共通記述でき、`@cap.grant(gpu)` ブリッジから両 ISA をゼロトラスト実行できるほか、行列積・結合リダクションの逆伝播グラフを `JOT-COMP-CERT/1` で構成リンクしてネイティブ検証できます。すべて物理 GPU 不要で CPU 上で決定論的に検証可能です。

### 主な変更点

- **フル機能ゼロ LLVM SPIR-V 1.3 コンピュート & ロックステップ・ワークグループ実行器**（`src/jot_spirv_emit.hpp`, `kernels/gpu_shared_reduce_f32.jots`）:
  `SpirvEmitter`・独立 Minimal TCB `JOT-SPIRV-CERT/1`（`verify_spirv_kernel`）・CPU エミュレータ（`emulate_spirv_compute`）を全面拡張し、構造化制御フロー（`wave.if`/`wave.else` → `OpSelectionMerge`/`OpBranchConditional`、`wave.for [iter]` → `OpLoopMerge`/`OpBranchConditional`）、`Workgroup` 共有メモリ（`gpu.shared`・`shared.load`/`shared.store`、上限超過を `spv.shared_overflow` で拒否）、`PushConstant` スカラー引数に対応しました。エミュレータをロックステップ・マルチスレッド同期実行へ刷新し、`OpControlBarrier` での全スレッド同期とバリア発散（barrier divergence）の即座の検出を実現しています。共有メモリ並列リダクション `kernels/gpu_shared_reduce_f32.jots` で SPIR-V 1.3 と PTX `sm_89` の完全一致を実証しました。
- **デュアル ISA ゼロトラスト `@cap.grant(gpu)` ブリッジ**（`src/jot_cap_gpu.hpp`）:
  `cap.gpu_dispatch_ptx` が NVIDIA PTX テキスト（`JOT-PTX-CERT/1`）に加えてバイナリ SPIR-V 1.3（マジック `0x07230203`、`JOT-SPIRV-CERT/1` 認証＋`emulate_spirv_compute`＋`PushConstant` 転送＋世代タグ付き `GpuBuffer` 書き戻し）を自動判別・実行できるようになりました。改ざんされたバイナリはいずれの ISA でも `cap.gpu_cert_denied` でフェイルクローズし、`CUDA_VISIBLE_DEVICES=-1` を厳守します。
- **テンソル行列積 & 結合リダクション・マルチカーネル逆伝播自動微分**（`src/jot_autodiff.hpp`）:
  行列積 $C = A B$ の逆伝播ユニット `gemm_bwd_da`（$dA = dC\,B^\top$）・`gemm_bwd_db`（$dB = A^\top\,dC$）および両者を `JOT-COMP-CERT/1` で結合する `.jotg` マニフェストを合成する `synthesize_gemm_backward_jots(M, N, K)` と、要素間結合を持つ行リダクション逆伝播（$dX_i = dY_i - \frac{1}{N}\sum_j dY_j$）を合成する `synthesize_row_center_backward_jots(N)` を追加しました。全合成ユニットを `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8` で独立検証し、W^X AVX2 ネイティブ実行結果が数値中心差分と誤差 `< 2e-3` で一致することを確認しました。
- **検証**: 敵対的テスト **Suite 76**（`6/6 PASS`、Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0）を追加し、Suite 72（`v0.1.4`）・Suite 75（`v0.1.7`）の完全互換を確認しています。

---

## [v0.1.7] - 2026-12-28 — AI 駆動・証明付き `@wave` 超最適化器 (`JOT-SUPEROPT/1` / `jot opt`)

`v0.1.7` では、`jot` の設計原則である「**最適化を TCB から完全分離し、いつでも破棄・再合成できる構造（Removable Optimization by Construction）**」を任意の `.jots` ユニットに対して実用化しました。E-graph 代数簡約・FMA 縮約・ループ展開／キャッシュ階層探索を行う超最適化器そのものを完全に「信頼しない生成器（Untrusted Generator）」として扱い、`L0 @axiom` の暗号ダイジェスト保持・`verify_ir`・`JOT-CERT/6`・`JOT-HYBRID/8`・実機 W^X 差分等価検証をすべて突破し、かつ実シリコン計測で優位な候補のみを昇格させます。

### 主な変更点

- **非信頼 E-graph & スケジュール再合成エンジン (`JOT-SUPEROPT/1`)**（`src/jot_wave_superopt.hpp`）:
  `jot::waveopt::superoptimize_unit` を実装しました。スコープ跨ぎ定数畳み込み（`u64`/`f32`/`f64`）、代数恒等式（`+0`・`*1`・`*0`・`x-x`）、2 べき強度低減（`imul`/`udiv.checked`/`urem.checked` → `bit.shl`/`bit.shr`/`bit.and`）、局所 SSA CSE・コピー伝播・死コード除去、`fp.mode(bounded_reassoc)` 許可下の `fmul`+`fadd` → `ffma` 縮約、ループ展開探索（`unroll(2)` / `unroll(4)`）、`tier.residency` スケジュール変異を反復飽和させます。
- **4 段階ゼロトラスト証明ゲート＋実機 W^X 差分等価オラクル**:
  合成された全候補を正規化 `.jots` テキストから再パースした上で、(1) `compute_axiom_digest` による `L0` 契約のビット一致固定（`opt.axiom_drift`）、(2) `verify_ir` 静的契約検証、(3) `JOT-CERT/6` 機械語 TCB 認証、(4) `JOT-HYBRID/8` 3 層ハイブリッド検証、(5) W^X RX 実機ロード後の差分等価検証（`strict_ieee`/整数はビット完全一致 `0.0`、`bounded_reassoc` は厳格な相対誤差上限、不一致は `opt.diff_mismatch`）およびインターリーブ計測を独立に実行します。
- **`jot opt` CLI & 実証 DSP カーネル**（`src/jot_main.cpp`, `examples/opt_redundant_dsp.jots`）:
  `jot opt <file.jots> [--write <out.jots>] [--iters N] [--bench-n N] [--no-unroll] [--no-fma] [--no-bench] [--json]` を追加しました。`examples/opt_redundant_dsp.jots` に対して 100 ms 未満で文数を `32 -> 11`（非展開 x86-64 機械語を `41 -> 23` 命令・`196 -> 106 B`）へ圧縮しつつ、独立検証済みの 4 倍展開 FMA スケジュールにより Windows / Linux 実機で **約 1.38〜1.39 倍の実測高速化** を達成しています。
- **検証**: 敵対的テスト **Suite 75**（`6/6 PASS`、Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0）を追加し、`bounded_reassoc` および `strict_ieee`（誤差 `0.0` 完全一致）の両方での最適化実証と、**4 種のサボタージュ攻撃の 4/4 完全拒否**（`@axiom` 改変 → `opt.axiom_drift`、`strict_ieee` への不正 FMA 縮約 → `opt.hybrid_rejected`、境界証明の削除 → `opt.ir_rejected`/`opt.hybrid_rejected`、メモリ安全だが演算が誤った定数改変 → `opt.diff_mismatch`）を実証しました。

---

## [v0.1.6] - 2026-12-28 — スタンドアロン・ゼロ libc AOT 機能拡張（`mmap`・ロックフリー原子命令・並列 BF16）

`v0.1.6` では、読み取り専用メモリマップ I/O（`cap.mmap_*`）およびハードウェア・ロックフリー原子演算（`cap.atomic_*`）を、`jot` のリンカ不要・ゼロ libc スタンドアロン実行ファイル（Windows `pe-exe` / Linux 静的 PIE `elf-exe`）へネイティブ統合しました。これにより、形式検証済みの純粋 `.jots` AI・システムアプリが C++ ホストも `libc` も一切使わない約 12〜13 KiB の単一バイナリとして動作し、大容量重みファイルの `mmap` 読み込み・OS ワーカースレッド並列 BF16 展開（`cap.parallel_for`）・`lock xadd`/`lock cmpxchg` 同期を完結できます。既存の Stage 1 不動点バイナリには 1 バイトの影響も与えません。

### 主な変更点

- **ゼロ libc スタンドアロン `cap.mmap_*` ランタイム（ops `77..80`）**（`src/jot_aot_exe_runtime.hpp`, `src/jot_aot_emit.hpp`）:
  `mmap` 権限または `cap.atomic_*` を使うユニットにのみ有効化される独立 x86-64 機械語ディスパッチャ `emit_dispatch_v016` を追加し、既存の `DISPATCH_HI` / Stage 1 イメージとの完全なバイト一致を維持しました。Windows（`CreateFileA`・`GetFileSizeEx`・`CreateFileMappingA`・`MapViewOfFile`・`UnmapViewOfFile`・`CloseHandle`）および Linux（生システムコール `openat(AT_FDCWD, O_RDONLY|O_NOFOLLOW)`・`fstat`・`mmap(PROT_READ)`・`munmap`・`close`）の両方で `cap.mmap_open_ro` / `mmap_size` / `mmap_read` / `mmap_close` を実装し、相対パス検証（`..`・絶対パス・ドライブ文字・NUL バイトの拒否）と世代タグ付きハンドル管理を強制します。
- **ゼロ libc ハードウェア・ロックフリー原子演算（`cap.atomic_add` / `cap.atomic_cas`, ops `81..82`）**（`src/jot_aot_exe_runtime.hpp`）:
  `Asm::lock_cmpxchg` を追加し、システムコールを介さない `lock xadd` / `lock cmpxchg` ディスパッチを実装しました。8 バイト境界アラインメントとリージョン境界を毎回厳格に検証し、非アラインまたは範囲外アクセスは `UINT64_MAX` でフェイルクローズします。
- **スタンドアロン並列 BF16 + `mmap` + 原子演算実証アプリ**（`examples/app_standalone_bf16_mmap.jots`）:
  `@cap.grant(mmap, parallel, stdio)` を持つ純粋 `.jots` アプリを追加しました。バイナリ BF16 重みファイルのマップ読み込み、`../escape.bin` 脱出試行の拒否、4 スレッド `cap.parallel_for` での `cast.bf16_to_f32` 並列展開、`cap.atomic_add` / `cap.atomic_cas` および非アライン拒否を検証し、`PASS mmap=64 atomic=42 cas=99 bf16_ok=1 sb_denied=1` を出力します。
- **検証**: 敵対的テスト **Suite 74**（Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0 で PASS）を追加し、`app_standalone_bf16_mmap.jots` の `JOT-CERT/6` + `JOT-HYBRID/8` 完全検証、`pe-exe`（13,312 B）および静的 PIE `elf-exe`（12,232 B）の出力と各ホスト OS での実機単独実行、ならびにクロス OS Stage 1 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）と Linux Peak RSS 予算（`fft_radix4_f32 = 512 KiB`, `jotc = 1,408 KiB`）の維持を確認しました。

---

## [v0.1.5] - 2026-12-28 — 構成的 Merkle 証明リンク (`JOT-COMP-CERT/1`) & $O(\Delta)$ 差分検証

`v0.1.5` では、いかなる Minimal TCB も緩めることなく、モノリシックな単一ユニット検証および 2,048 関数スパン上限というスケールの壁を突破しました。プログラム全体を毎回再検証する代わりに、各ユニットの純粋な `L0 @axiom` 契約要約と使い捨て可能な `L1..L3` 実装を分離し、HMAC 認証済み Merkle 証明キャッシュの上で複数ユニットを並列検証・マイクロ秒オーダーで構成リンクします。

### 主な変更点

- **構成的 Merkle 証明リンカ (`JOT-COMP-CERT/1`)**（`src/jot_compositional.hpp`）:
  `L1 @topology`・`L2 @wave`・`L3 @silicon` の書き換えに対して不変な `L0` 契約ダイジェスト `compute_axiom_digest(ir)`、マルチコア並列ノード検証 `verify_and_link_graph`、および独立した構成グラフ TCB `link_verified_graph` を実装しました。全ノードの `JOT-CERT/6` + `JOT-HYBRID/8` 暗号バインディング、エッジ契約固定照合（`comp.axiom_mismatch`）、DAG 非巡回性（`comp.cycle_detected`）、推移的ケイパビリティ減衰（`comp.cap_escalation`）、`proof.zero_alloc()` 推移伝播（`comp.zero_alloc_violation`）、構成的 WCET 合計上限（`comp.wcet_exceeded`）、最大スタック深さ上限（`comp.stack_exceeded`）を厳格に証明します。
- **$O(\Delta)$ インクリメンタル証明スケーリング**:
  AI エージェントがマルチユニット構成の 1 ユニットの `L1..L3` 最適化だけを書き換えた場合、`L0 @axiom` 契約が保たれていれば変更ユニット 1 件のみが再コンパイル・再検証され（`reverified_nodes == 1`）、残り $N - 1$ ユニットは HMAC 認証済み Merkle 証明キャッシュにヒット（SMT 再実行 0 ms）し、グラフ全体の `graph_merkle_root` を即座に再認証します。
- **ゼロトラスト・マルチユニットネイティブ実行基盤 (`CompositionalRuntime`)**:
  `JOT-COMP-CERT/1` 証明書の完全性と全ノードの SHA-256 コードバインディングを再検証した上で全ユニットを W^X RX メモリへロードし、独立検証済み x86-64 AVX2 ユニット群を連結実行します。
- **`jot link` CLI & ハードリアルタイム構成マニフェスト**（`src/jot_main.cpp`, `examples/comp_rt_pipeline.jotg`）:
  `jot link <manifest.jotg> [--json] [--cache-dir <dir>] [--no-cache]` を追加し、`rt_pid_control_f32`・`rt_rigid_step_f32`・`rt_audio_biquad_f32` の 3 カーネルを厳格な WCET / スタック / zero-alloc 予算の下で構成リンクする実例を整備しました。
- **検証**: 敵対的テスト **Suite 73**（`9/9 PASS`、Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0）を追加し、12 ユニット並列検証・1/12 の $O(\Delta)$ 差分再検証・12 段ネイティブ W^X パイプライン実行・6 種の敵対的攻撃（契約ドリフト、循環依存、権限昇格、zero-alloc 違反、WCET 超過、1 バイト機械語改ざん）の完全拒否を実証しました。

---

## [v0.1.4] - 2026-12-28 — ゼロトラスト GPU レンダリング & 高性能 AI（CPU 完全検証版）

`v0.1.4` では、純粋 `.jots` からの Tensor Core 命令直接ローワリング、LLVM 非依存の Vulkan SPIR-V 1.3 コンピュートバックエンドと独立 Minimal TCB、ケイパビリティ制御下のホスト–GPU ブリッジ、そしてコンパイル時リバースモード自動微分を統合しました。すべての GPU・AI 機能は物理 GPU に依存せず、CI 上でも CPU 上の Minimal TCB と決定論的エミュレータによって再現可能に検証されます。

### 主な変更点

- **純粋 `.jots` → PTX `sm_89` Tensor Core & 非同期コピー直接ローワリング**（`src/jot_ptx_compiler.hpp`, `kernels/gpu_tensorcore_gemm_bf16.jots`）:
  `.jots` の GPU カーネルから NVIDIA Ampere / Ada 世代のワープ単位 Tensor Core 命令（`gpu.mma_m16n8k16_bf16` / `gpu.mma_m16n8k16_f16` → `mma.sync.aligned.m16n8k16.row.col.f32.{bf16.bf16,f16.f16}.f32`）や `cp.async` 同期（`gpu.cp_async_commit`, `gpu.cp_async_wait_all`）、および `u32`/`u64`/`f32` 型変換・ビットキャストを直接出力できるようになりました。16×8×16 BF16 行列積カーネルを PTX へコンパイルし、`JOT-PTX-CERT/1` の独立認証と決定論的 CTA/ワープエミュレータ上で参照実装と誤差 `< 1e-4` で一致することを確認しています。
- **ゼロ LLVM Vulkan SPIR-V 1.3 コンピュートバックエンド + 独立 Minimal TCB (`JOT-SPIRV-CERT/1`)**（`src/jot_spirv_emit.hpp`, `kernels/gpu_pathtracer_4k.jots`）:
  `glslang`・`spirv-tools`・Vulkan SDK ヘッダを一切使わず、`@wave` カーネルからバイナリ SPIR-V 1.3（`0x07230203`）を直接生成します。生の `uint32_t` ワード列を監査する独立 Minimal TCB（`verify_spirv_kernel`）と決定論的 CPU ワークグループ実行器（`emulate_spirv_compute`）を実装しました。同一の PBR パストレーサー（`gpu_pathtracer_4k.jots`）を PTX `sm_89` と SPIR-V 1.3 の両バックエンドで生成・認証し、全 1,024 ピクセル（32×32）の一致（各チャンネル差 `<= 1` LSB）と不正マジック・不正命令の拒否を実証しています。
- **ゼロトラスト Host-to-GPU ケイパビリティブリッジ (`@cap.grant(gpu)`, ops `84..89`)**（`src/jot_cap_gpu.hpp`, `examples/app_gpu_ai_bridge.jots`）:
  ホスト側 `.jots` アプリからデバイスバッファ確保・転送・PTX ディスパッチを行う `cap.gpu_info` / `gpu_alloc` / `gpu_upload` / `gpu_download` / `gpu_free` / `gpu_dispatch_ptx` を追加しました。全ディスパッチは実行前に `JOT-PTX-CERT/1` で独立検証され、未認証・改ざん PTX（`trap;` 混入など）は `cap.gpu_cert_denied` で即座に拒否されます。世代タグ付きハンドルにより解放後再利用を防ぎ、書き込みバッファのエイリアシングも禁止します。
- **ゼロトラスト・コンパイル時リバースモード自動微分**（`src/jot_autodiff.hpp`）:
  `jot::autodiff::synthesize_reverse_grad_jots` により、微分可能な純粋 `f32` `@wave` ループから逆伝播アジョイント `.jots` ユニット（`_grad`）を自動合成します。合成器自体は信頼しない設計（Untrusted Generator）であり、生成された勾配ユニットを `verify_ir` + `JOT-CERT/6` + `JOT-HYBRID/8` で 3 段階独立検証した上でネイティブ x86-64 AVX2 実行し、解析勾配と誤差 `< 1e-4` で一致することを確認しました。
- **検証**: 敵対的テスト **Suite 72**（`9/9 PASS`、Windows MSVC `/W4 /WX` & Linux GCC `-Wall -Wextra -Werror` 警告 0）を追加し、クロス OS Stage 1 不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を維持しています。

---

## [v0.1.3] - 2026-12-27 — 実機 QEMU 上で起動するベアメタル `jot OS`

`v0.1.3` では、リンカ不要の x86-64 ベアメタルカーネル出力（`--format elf-kernel`）を Ring-0 単体実行から実ハードウェア特権分離へと引き上げ、形式検証済みの純粋 `.jots` マイクロカーネルを `qemu-system-x86_64` 上で実機起動し、Ring-3 ユーザー空間実行と PCIe VirtIO デバイス列挙を実証しました。

### 主な変更点

- **実ハードウェア Ring-3 (`CPL=3`) `iretq` + `syscall`/`sysretq` ゲート & W^X ページング**（`src/jot_kernel_emit.hpp`）:
  64 ビット TSS（`IST1`/`RSP0`）、GDT の Ring-3 コード/データセグメント、`IA32_STAR`/`IA32_LSTAR`/`IA32_FMASK` MSR、および 4 段階ページテーブルをベアメタル ELF イメージ内で初期化し、W^X 分離（ユーザーコード `P|U` RX・ユーザースタック `P|RW|U|NX`・カーネル `U=0`）をハードウェア強制します。
- **フリースタンディング HAL 拡張（`kOpHalRing3Exec = 83` & PCIe/VBE ポート許可リスト）**（`src/jot_ir.hpp`）:
  `@cap.grant(irq)` 下で Ring-3 へ遷移して `syscall` を処理する `cap.hal_ring3_exec` を追加し、静的 HAL I/O ポート許可リストに PCIe コンフィグ空間（`0xCF8..0xCFF`）と QEMU/Bochs VBE（`0x1CE..0x1CF`）を追加しました。
- **実機 QEMU マイクロカーネル起動検証**（`examples/jot_os_kernel_v3.jots`, Suite 71）:
  `jot_os_kernel_v3.jots` を `JOT-CERT/6`（`proof.zero_alloc()`）および `JOT-HYBRID/8` で完全検証し、`-device virtio-blk-pci`・`-device virtio-gpu-pci` 構成の `qemu-system-x86_64` 上で実機ブート（`[R3][JOT-OS-V3] BOOT ... wx=1 ... vblk=1 vgpu=1 r3_sys=2 r3_exit=4207 PASS`）を確認しました。
- **仕様パリティ維持**: Stage 0 / Stage 1 / スタンドアロン間の仕様整合のため `kMaxUnitFunctionSpans = 2048`・`kCapHandleSlots = 64` を維持しました。

---

## [v0.1.2] - 2026-12-27 — ネイティブ描画・音声、サンドボックス `mmap`、アトミクス & 3 大ネイティブアプリ

`v0.1.2` では、`jot` の実行領域を CLI やブラウザ Wasm からネイティブデスクトップ描画・PCM 音声出力・大容量モデルのゼロコピー読み取り・ロックフリー並行処理へと拡張しました。すべての操作は明示的な `@cap.grant` と静的・動的境界チェックで保護されます。

### 主な変更点

- **ネイティブウィンドウ・入力・PCM 音声ケイパビリティ (`@cap.grant(win)`, ops `72..76`)**（`src/jot_cap_native.hpp`, `src/jot_cap_io.hpp`）:
  `cap.win_open` / `win_present` / `win_poll_event` / `win_close` / `win_audio_write` を追加。追加リンクフラグ不要で Windows Win32 GDI（`user32`/`gdi32` 動的ロード）、Linux X11（`dlopen("libX11.so.6")`）、および CI 向けヘッドレスオフスクリーン描画に対応しました。
- **サンドボックス隔離ゼロコピー読み取り専用 `mmap` (`@cap.grant(mmap)`, ops `77..80`)**:
  `cap.mmap_open_ro` / `mmap_size` / `mmap_read` / `mmap_close` を実装。`SandboxFs` により `..` 経路逸脱・シンボリックリンク・予約デバイス名を厳格に遮断したまま、大容量モデルやアセットを読み取り専用マップできます。
- **ロックフリーアトミクス (`@cap.grant(parallel)`, ops `81..82`)**:
  8 バイト整列・境界検証済みの `cap.atomic_add`・`cap.atomic_cas`（`seq_cst`）を追加しました。
- **検証済み純粋 `.jots` フラッグシップネイティブアプリ 3 本**（Suite 70, `22/22 PASS`）:
  - `examples/app_native_pathtracer.jots`: マルチコア並列 PBR 球体レイトレーサー
  - `examples/app_native_llm.jots`: ゼロコピー `mmap` + BF16 並列推論エンジン
  - `examples/app_native_desktop.jots`: ブラウザ不要のネイティブデスクトップ・イベント・音声・アトミックデモ

---

## [v0.1.1] - 2026-12-27 — 言語コア v2

`v0.1.1` では、AI 推論・ゼロコピー操作・安全な間接呼び出し・純粋 `.jots` 暗号検証に向けて、`jot` コア言語機能と検証性能を強化しました。

### 主な変更点

- **マルチコア並列モジュラー検証**: `SymWalk` と `tier2_machine` を関数スパン単位で並列化し、大規模モジュールのハイブリッド検証を高速化しました。
- **分岐レス IEEE-754 `f16` / `bf16` 型変換**: `cast.f32_to_f16` / `cast.f16_to_f32` / `cast.f32_to_bf16` / `cast.bf16_to_f32` を追加し、NaN・Inf・非正規化数を厳密に扱う低精度 AI 演算に対応しました。
- **境界証明付きゼロコピー・スライス (`region.slice` / `region.slice_mut`)**: コピーを発生させずに部分領域を安全に切り出し、包含関係を静的検証で証明可能にしました。
- **静的許可リスト CFI 間接呼び出し (`call.table`)**: コンパイル時に許可された検証済み `@fn` のみへ遷移可能な CFI 保護付きディスパッチを導入しました。
- **純粋 `.jots` ASN.1 DER X.509 v3 & NIST P-256 ECDSA**（`lib/x509.jots`, `examples/x509_verify_p256.jots`, Suite 69）: 外部暗号ライブラリ不要で X.509 証明書解析と P-256 ECDSA 署名検証を `.jots` 単体で実装しました。

---

## [v0.1.0] - 2026-12-27 — 初回リリース

AI 向け 4 層合成言語（`L0 @axiom` → `L1 @topology` → `L2 @wave` → `L3 @silicon`）、ゼロ LLVM / ゼロリンカ自己ホストツールチェーン、独立 Minimal TCB 群、およびブラウザ上で動作する `jot OS` の初回公開リリースです。

### 主な変更点

- **自己ホスト純粋 `.jots` ツールチェーン**: 極小 C++ ジェネシス種から 15 本の純粋 `.jots` ツール群（`jotc`, `jotfmt`, `jotview`, `jotbuild`, `jotverify`, `jothybrid`, `jotc_ptx`, `jotc_arm64`, `jotc_wasm`, `jotrun`, `jotmorph`, `jotos`, `jotbridge`, `jottest`, `jot`）をブートストラップし、Windows / Linux 間でビット完全一致する 3 段階不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を達成。
- **マルチターゲット直接コード生成 & 独立 Minimal TCB**: **x86-64 AVX2**（`JOT-CERT/6` + `JOT-HYBRID/8`）、**ARM64 NEON**（`JOT-ARM64-CERT/2`）、**NVIDIA PTX**（`JOT-PTX-CERT/1`：FP16/BF16・`cp.async`・`mma.sync` 検証含む）、**WebAssembly 1.0**（`JOT-WASM-CERT/1`）を独立検証。
- **対話型 `jot OS` & 4 層 `jot Studio`**（`web/`, `os/`）: GitHub Pages 上で動作するゼロ CDN Wasm デスクトップ、Merkle 分割 SHA-256 Vault、4 層 `.jots` エディタ・検証スタジオ、検証済み Wasm アプリ群、マルチ AI エンジン連携（ブラウザ内蔵 AI・ローカル Ollama・API キー不要のサブスクリプション CLI ブリッジ・任意セッション BYOK）。
- **純粋 `.jots` 標準ライブラリ & ネットワーク**（`lib/`, `examples/`）: OpenSSL と相互運用検証済みの RFC 7748 X25519 / RFC 8446 TLS 1.3 AEAD を含む 20 モジュール、ハードリアルタイム WCET/ゼロアロケーションカーネル、認証済みライブコードモーフィング（`jot morph`）、およびベアメタル QEMU マイクロカーネル基盤（Suite 1〜68）。
