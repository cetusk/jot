# Phase 4.4.5 実装仕様書：総合ハードニング ＆ 品質担保基盤強化

**ステータス**：仕様確定（v1.0）
**前提**：Phase 4.4 完了（`e1e0204`、45/45 スイート・1,263/1,263 レビュー検査・Windows MSVC & WSL GCC 13.3 警告 0）。
**目的**：Phase 4.5（リアルタイム物理／ゲームエンジン基盤）へ進む前に、3 系統コードベース総合監査で発見された **CRITICAL 6 件・HIGH 8 件・MEDIUM 実バグ・品質担保の盲点・Stage 1 Peak RSS 余力低下・スクリプト/CI 不備** を根こそぎ解消し、形式検証の健全性と実用信頼性を盤石にする。

---

## 0. 不変条件

1. 既存 Suites 1〜45 および 1,263 レビュー検査をすべて通過維持（Windows MSVC `/W4 /WX`・WSL GCC 13.3 `-Wall -Wextra -Werror` 警告 0）。
2. Stage 1 3 段不動点 `SHA-256(jotc2) == SHA-256(jotc3)`（Windows / Linux クロス OS バイト完全一致）を維持し、Linux Peak RSS に十分な安全マージン（`fft_radix4_f32` 含め単体カーネル `<= 768 KiB`、目標 `<= 720 KiB`；自己コンパイル `<= 1,800 KiB`）を確保する。
3. 既存 AOT / Stage 1 の後方互換性を維持し、不要な中間生成物・ゾンビプロセスを一切残さない（`scripts/check_hygiene.ps1` PASS）。

---

## 1. Stage 0 本体・TCB・ランタイム修正（Phase 4.4.5A）

### 1.1 [CRITICAL] `cap.parallel_for` 64-bit 乗算オーバーフロー修正 ＆ スレッド間書き込み安全性強化
- **乗算オーバーフロー**（`src/jot_tcb.hpp:2800-2804`）：`region_bytes` で `*n * p.elem_size` を計算する前に `*n > (uint64_t(1) << 40) / p.elem_size`（または 128-bit 乗算検査）を行い、64-bit ラップによる OOB を静的拒否する。
- **スレッド間非競合検証**（`src/jot_tcb.hpp:2751-2881`, `src/jot_hybrid_verify.hpp:12100`）：
  - `worker_fn` の `MutOut` への全ストア（`store.scalar` / `store.vec` / `struct.store_*` / `enum.store`）が、ワーカー引数 `begin <= idx < end` によって支配された範囲内（ループ帰納変数 `%i = begin..end` または `proof.bounds(begin <= idx && idx < end)` / `cmp.ge(idx, begin) && cmp.lt(idx, end)`）に収まることを `verify_ir` で静的検証する（`Out[0]` のような定数/範囲外ストアや全スレッド競合ストアを `parallel.race_write` で拒否！既存の `cli_parallel_mc.jots` と Suite 45 の正当ワーカーが確実に通るルールにすること）。
  - `jot_hybrid_verify.hpp` の `kOpParallelFor` モデルで実際にワーカー本体を決定論的パーティション `[b_k, e_k)` で評価する（単純なハッシュ混成ではなく、小規模テストケースで実ワーカーの動作・境界・返り値和を検証！）。

### 1.2 [CRITICAL] スタンドアロン `pe-exe`/`elf-exe` `_start` の 8〜12 引数（`KernelCtxExt`）整合
- `src/jot_aot_exe_runtime.hpp:202-214,3034-3062` / `src/jot_aot_emit.hpp:544`：
  - `emit_start` の引数ロード／ストア先を `abi::ctx_arg_offset(arg)`（0..6 は `ctx+8..56`、7..11 は `ctx+320..352`）へ統一し、`exe_layout` は `cfg.ext_ops != 0 || max_arg >= 7` のとき `state_at = sizeof(KernelCtxExt)` とする（7 引数以下・`ext_ops == 0` の既存バイナリは従来どおり 320 B レイアウトでバイト完全一致維持！）。

### 1.3 [CRITICAL] WCET ＆ `req proof.zero_alloc()` でのブロッキング／非有界 Capability 遮断
- `src/jot_tcb.hpp:294,2699,4501,5199,5693`：
  - `req proof.zero_alloc()` + `req proof.wcet_cycles(N)` 下で **`cap.sleep_ns`（およびすべてのブロッキング I/O・`net_*`・`fs_*`・`arena_*`・`parallel_for`・`ffi_call`）** が `120 cycles` で通過する穴を塞ぐ。
  - 具体的には、`proof.wcet_cycles(N)` を要求するユニットではゲート呼び出しごとに `op_id` を検査し、**非ブロッキング O(1) 演算（`kOpClockNs` のみ；`cap.watchdog_poll` はゲート外）以外の `__jot_cap_gate` 呼び出し（特に `kOpSleepNs`！）を `wcet.blocking_cap` で静的拒否**する。

### 1.4 [HIGH] スタンドアロン `net_tcp_connect` ソケットリーク修正 ＆ 共有 `DISPATCH_EXT_*` 実行時権限検査
- `src/jot_aot_exe_runtime.hpp:1121-1152,2102,2131`：`kOpNetTcpConnect` の `wait_sock` 失敗（`select`/`poll < 0`、`fde != 0`、`POLLERR|POLLHUP`、タイムアウト）すべてで必ず `close_sock(rbp)` を実行してから `fail` へ戻し、OS ソケット記述子リークを 0 にする。
- `src/jot_aot_exe_runtime.hpp:259-266,604-617,1799,1883`：
  - `ExeConst` に拡張許可ビットマスク（または `granted_caps` ベースの op 9..38 権限チェック）と `max_alloc_bytes` フィールドを正しく接続し、`DISPATCH_EXT_*` でも全操作 9..38 に対して実行時 `granted_caps` チェックと `ExeConst::max_alloc_bytes` 参照を行う。

### 1.5 [HIGH] `ProofCache` スキーマ更新 ＆ ハイブリッド検証器 2 欠損の修正
- `src/jot_cache.hpp:99-110,915-929` / `src/jot_hybrid_verify.hpp:230-255`：
  - `kProofCacheSchema` を `"JOT-CACHE/7"`（または `verifier_build_digest()` に Phase 4.3/4.4 識別子 `p43_p44` を追加）へ更新し、`ProofCache::load_and_check` に `fresh.local_bytes != c.local_bytes` および `parallel_workers` 一致チェックを明示追加する。
- `src/jot_hybrid_verify.hpp:12392`：`store_vec` の引数数判定を `a.size() != (masked ? 4u : 3u)` へ修正（`store.vec<8>`/`store.vec<4>` の 3 引数受理）。
- `src/jot_hybrid_verify.hpp:3341,5272,5769,13096,16893`：`bit.sar` を IR 解釈器・Tier 1 AST・Tier 2 BV すべてへ追加。

### 1.6 [MEDIUM] ランタイム・GPU・IR・CLI の実不具合修正
- `src/jot_cuda_runtime.hpp:557,620,650,752-768`：`GpuRtBridge::published_` を `std::atomic<uint64_t>` 化、`CudaKernel::launch` の要素サイズ計算を 1/2/4/8 バイト＋構造体サイズへ正確化、3 引数 `load_verified_ptx` がパラメータ検証をスキップしないよう明示契約または検証強化。
- `src/jot_cap_io.hpp:399,767,1088,1133-1152,1192,1210,1221`：
  - `cap.ffi_call` で `len == 0` のバッファ引数は生ポインタを転送せず正規化（`nullptr`）または境界内必須とする。
  - `kOpEnvGet` の長さ上限（`<= 4096`）チェックを `std::string` 確保の **前** に実行。
  - `kOpNetSend` / `kOpNetTcpAccept` をノンブロッキング＋`wait_sock` ウォッチドッグ監視付きにし、Linux `EINTR` リトライと `cap.watchdog_tripped` エラー伝播を実装。
  - `cap.fs_readdir(".", ...)` が `jot run` サンドボックスルートを安全に一覧できるよう `"."` を許可。
- `src/jot_ir.hpp:437-442`：`.jotb` `validate_canonical` で `@const bytes ... = utf8(...)` に対し必ず `is_canonical_literal_header` を検証し、`utf8("\x41")` のような非正規リテラルによる双射性破綻を防止。
- `src/jot_hybrid_verify.hpp:12382,13338,14505`：`ffma` / `vfmadd231*` に x86 ハードウェア準拠の NaN 優先順序（`dst -> vvvv -> rm`）を明示適用。
- `src/jot_main.cpp:2825-3067`：`--stdin-file` の `is_regular_file`・サイズ上限（64 MiB）・`sf.bad()` チェック、および `--set` の bool/整数幅検証を厳格化。

---

## 2. 純粋 `.jots` 標準ライブラリ ＆ 実アプリ修正（Phase 4.4.5A）

- **`lib/math.jots:532-548`**：`math_atan2_f64(0.0, NaN)` / `math_atan2_f32(0.0, NaN)` が IEEE-754 通り `NaN` を返すよう修正（`x` が NaN のとき `y == 0` 分岐で上書きしない）。
- **`lib/strconv.jots:341,738-758`**：
  - `strconv_fmt_f64_general` で極小非ゼロ値（`0 < |x| < 1e-4`）にも科学的表記法フォールバックを適用し、`"0.000000"` 桁落ちを防止。
  - `strconv_parse_u64` で先頭 `'+'` を拒否（符号なし 10 進数厳密化、HTTP `Content-Length` 準拠）。
- **`lib/json.jots:632,679-700`**：
  - `json_parse_f64_array` の `strconv_parse_f64` 呼び出し上限を `N` でなく実行時スライス終端 `%tc` に修正。
  - オブジェクト内の配列（例：`{"values":[1,2,3]}`）をパースできるよう、既存 `json_parse_f64_array`（文書全体の末尾空白厳密検査）を維持しつつ、先頭配列のみを読み終端オフセットを返す **`json_parse_f64_array_value`** を追加。
- **`lib/sort.jots`**：実行時件数 `count <= N` を受け取る **`sort_f64_asc_n`** / **`sort_u64_asc_n`** を追加し、アプリ側での `NaN` パディング全要素ソートを不要化。
- **`examples/cli_http_json_server.jots:148-177,200,347-349`**：
  - `Content-Length` の加算 `%need = he + 4 + cl` に u64 オーバーフロー検査を追加（`cl > 65536` を先頭で即 413 拒否、`hs_content_length` パース失敗や後続ゴミ・重複 `Content-Length`・`Transfer-Encoding: chunked` は 400 拒否）。
  - `hs_send` をループ送信にして部分送信（short write）を完全に処理。
  - `hs_stats` で `sort_f64_asc_n` を使用し、不要な `alloc` 権限を削除。
- **`examples/cli_csv_stats.jots:130-261`**：1 行 CSV で `stddev=0.000000`（`nan` 回避）、`strconv_fmt_f64_general` 採用、`sort_f64_asc_n` 採用、`"inf"`/`"nan"` 文字列の数値誤認防止。
- **`examples/cli_stream_log_analyzer.jots` & `examples/cli_parallel_mc.jots`**：無効な CLI 引数（`--help`, `abc`, `-5`）をエラー終了（stderr へ usage 出力）にし、実スレッド数（クランプ後）を表示。

---

## 3. Stage 1 (`stage1/*.jots`) ハードニング ＆ Peak RSS 余力回復（Phase 4.4.5B）

1. **[CRITICAL] `@fn` ベクトル／マスク引数 ABI 修正**（`stage1/codegen_x64.jots:9175-9198,7739`, `stage1/runtime_x64.jots:8351-8432,9353-9388`）：
   - `fn_begin` の XMM/YMM クラス判定を `f32`/`f64` だけでなく全 SIMD ベクトル＆マスク型（type 11..19, 22）へ修正し、`ymm0..ymm3` で正しく受け渡す。
   - スタック渡し引数（4..11）のオフセットを型幅（スカラ 8B / ベクトル 32B 整合）に合わせて安全確保し、隣接スタック破壊を完全に根絶する。
2. **[CRITICAL] `JOT-S1-CERT/1` の `req proof.zero_alloc()` ホワイトリスト化 ＆ WCET ブロッキング op 拒否**（`stage1/parser.jots:1016-1020`, `stage1/emit_exe.jots:2026,3897-3954`）：
   - `bit.and(caps, 23) == 0` を Stage 0 と同一のホワイトリスト `bit.and(caps, ~40) == 0`（`clock=8 | watchdog=32 = 40` のみ許可）へ変更し、`alloc`/`parallel`/`net`/`ffi`/`env` を確実に拒否。
   - `proof.wcet_cycles` 下では `kOpClockNs` (op 5) 以外のゲート呼び出し（`kOpSleepNs` 等）を静的拒否。
3. **[CRITICAL] `local.buf` フレーム上限整合**（`stage1/runtime_x64.jots:9188`, `stage1/emit_exe.jots:1513`）：
   - Stage 0 と同一ルール（1 フレーム合計 `<= 4,096 B` を厳守するなら `op_local` の合計も `<= 4,096 B - frame_overhead` と整合させ、かつ 2×1024 B 等が明確な仕様どおりに通り、4 KiB 超えは一貫して拒否される）に完全統一する。
4. **[HIGH] Stage 1 エッジケース 4 件修正**：
   - `par_site`（`codegen_x64.jots:7844`）：シンボル長リージョンのサイズ検査スキップを塞ぎ、Stage 0 と同一の検証を実行。
   - `lib_path`（`emit_exe.jots:4123`）＆ `fk` パッキング（`jotc.jots:94-95`, `emit_exe.jots:4063`）：7-bit マスク `& 127` を 9-bit 以上へ広げ、`file` と `try` のビット衝突を解消（256 ファイルまで安全解決）。
   - `op_witness`（`codegen_x64.jots:7309`）：`%` 始まりだけでなく `@fn` 引数名（例：`proof.bounds(idx < 16)`）も受理。
   - `--diag` CLI（`jotc.jots:48-55`）：`jotc input.jots --diag` が `--diag` という名前のファイルを書き出すバグを修正（`USAGE` エラーにする）。
   - `region.disjoint` / `proof.size`（`parser.jots:974,1089`）：引数 8..11 も落とさず検証。
5. **[MEDIUM] Stage 1 Peak RSS 余力回復**：
   - 不要な冷 `Work`/`Out` ページの先頭ゼロ書き潰し（デマンドゼロに任せられるページ）と重複データを整理し、`fft_radix4_f32.jots` の Linux Peak RSS を `760 KiB` から余裕のある **`<= 728 KiB`**（目標 `<= 720 KiB`、上限 768 KiB）へ回復する。

---

## 4. 品質担保・スクリプト・CI 整備（Phase 4.4.5A + Suite 46）

1. **ビルド／ブートストラップ／衛生スクリプト強化**：
   - `scripts/bootstrap_stage1.sh`：Phase 4.3（`fft_self_contained_f32`, `ode_rk4_nbody_f64`, `cli_csv_stats`）および Phase 4.4（`cli_stream_log_analyzer`, `cli_http_json_server`, `cli_parallel_mc`）の検証を追加し `bootstrap_stage1.ps1` と同期（`bootstrap_stage1.ps1` にも Phase 4.3 デモを追加）。
   - `scripts/safe_wsl.ps1`：上限を `900s -> 3600s` へ引き上げ、長時間の WSL `--review` も安全ラッパー経由で実行可能にする。
   - `scripts/check_hygiene.ps1`：正規表現の `obj$` を `\.obj$` へ修正し、`\.o$`・`\.a$`・`\.lib$`・`\.jot-cache/` も検出対象に追加、`/home/keiichi/.local/bin/colab` に `$env:JOT_COLAB_BIN` フォールバック対応。
   - `scripts/build.ps1`：`vswhere.exe` による自動検出を先頭に置き、既存の固定パスはフォールバックとする。
   - **`.github/workflows/ci.yml` 新設**：Ubuntu（GCC 13）＋ Windows（MSVC）の Dual-OS ビルド（警告 0）・通常テスト・Stage 1 不動点検証を実行する GitHub Actions ワークフローを追加。
2. **新規 Suite 46（`test_phase_4_4_5` + `review_phase_4_4_5`、GPT-6.3 Astra 担当）**：
   - 上記 CRITICAL 6 件・HIGH 8 件・MEDIUM の全修正に対する回帰テスト＋これまで盲点だった領域（Phase 4.3/4.4 の `ProofCache`、Win64 `XMM6..15` 保存 across `cap.parallel_for`、`jot run --ffi`、64 アリーナ／64 ソケット枯渇、`--max-io-mb` バイト超過、`net_tcp_connect` 失敗時の FD 非リーク、`cap.sleep_ns` under `wcet_cycles`、`fft_radix4_f32` Peak RSS ゲート、`stage1` ベクトル引数 `@fn`）を完全網羅！
