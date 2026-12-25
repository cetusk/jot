# Phase 4.11 仕様書：ブラウザ上で動く自己合成 `jot OS`（純 `.jots` Wasm バックエンド `JOT-WASM-CERT/1` ・ 自律 `.jots` 合成 OS ・ ローカル静的配信・Step 1〜3）

> **目的**：マルチアーキ（Phase 5）へ横展開する前に、`jot` 独自の可能性を徹底的に切り開くキラー実証として、**ブラウザ上で（かつ将来そのまま静的ホスティング／GitHub Pages でも）動作し、人間でも外部 AI でもなく「OS 自身」が `.jots` コードを自律執筆 → OS 内蔵の純 `.jots` 形式検証器＆コンパイラ（`.wasm` 化）で証明・コンパイル → 証明済みアプリを 60 FPS ウィンドウ起動＆無停止進化させる `jot OS`** を 100% 脱 C++・ゼロ LLVM・ローカル完結で構築する。
>
> *本仕様書はユーザー合意に基づく **Step 1〜3**（Wasm バックエンド＆TCB → 純 `.jots` `jot OS` ＆ デスクトップ → OS 自身の自律 `.jots` 合成・自己修復・ローカルデモ確認）を対象とし、Step 4（任意 BYOK AI 連携・公開向け仕上げ）はユーザー確認後に着手する。*

---

## 1. 設計原則・不変条件（Non-Negotiable Invariants）

1. **「JavaScript モック禁止」— 本物の純 `.jots` コンパイラ・検証器・OS カーネルがブラウザ内で動く**：
   - ブラウザ内で動く Wasm コンパイラ（`jotc_wasm.wasm`）、IR＋CDCL SAT/SMT 形式検証器（`jotverify.wasm`）、マイクロカーネル（`jot_os_browser.wasm`：`kernels/os_sched_ipc.jots` をベアメタル QEMU 版と無改修共有）、および自律 `.jots` 合成器は **すべて純粋 `.jots` ソースから自前コンパイラ `jotc_wasm` で生成した本物の WebAssembly バイナリ** である。
   - `web/host.js` は最小のゼロ CDN ハードウェア抽象シェル（`<canvas>` フレームバッファ表示・60 Hz PIT タイマ・入力イベント・封印 `env.__jot_cap_gate`・Zero-Trust `WebAssembly.instantiate` ゲート）のみを担う。
2. **Zero-Trust Minimal TCB（`JOT-WASM-CERT/1` 無緩和）**：
   - `web/host.js` は、`jotc_wasm.wasm --verify-wasm`（独立 `JOT-WASM-CERT/1` TCB）が `VERIFIED` を返した `.wasm` バイト列以外を絶対に `WebAssembly.instantiate()` しない。
   - `JOT-WASM-CERT/1` は、`call_indirect`（`0x11`）・`table`/`elem`・未許可インポート・未付与 `cap.*` オペコード・`proof.zero_alloc()` 下での `memory.grow`（`0x40`）・非有界メモリ・巡回コールグラフ・WCET 予算超過・`jot.cert` ダイジェスト不一致をすべて静的拒否する。
3. **Stage 1 核・Stage 0 C++ の完全無変更維持**：
   - `stage1/`（9 ファイル）および `src/`（C++）は **1 バイトも変更しない**。`stage1/jotc` のクロス OS 不動点（`701a6200…0949` PE / `71589d1c…3fea` ELF）および Linux Peak RSS（`612–628 / 1,608 KiB`）を完全維持する。
4. **ゼロ肥大化リポジトリ衛生 ＆ ローカル静的完結**：
   - 生成された `.wasm` バイナリは git 管理せず、`bin/web/` へオンデマンドビルド（`scripts/build_os_web.{ps1,sh}`）する。
   - `bin/web/` は完全静的ファイル群のみで構成され、純 `.jots` ローカル静的サーバ `tools/jotos.jots`（`jot os --demo --port 8780`）でも任意の静的 HTTP サーバ（将来の GitHub Pages 等）でもそのまま動作する。
5. **Dual-OS クロス OS バイト完全一致**：
   - `jotc2` ビルドの `jotc_wasm`・`jotbuild` ビルドの `jotos`・更新後 `jot` の `pe-exe`/`elf-exe`、および `jotc_wasm` が生成する `.wasm` バイナリ（ネイティブ版と `jotc_wasm.wasm` 自己ホスト版を含む）は、Windows / Linux 間で SHA-256 バイト完全一致する。

---

## 2. Step 1：純 `.jots` WebAssembly 1.0 バックエンド（`tools/jotc_wasm.jots`）＆ 独立 Minimal TCB（`JOT-WASM-CERT/1`）

### 2.1 ツール構成・権限・CLI
- **ファイル**：`tools/jotc_wasm.jots` ＋ `tools/wasm/{wasm_rt,wasm_ir,wasm_enc,wasm_codegen,wasm_tcb}.jots`
- **ビルド元**：既存 `stage1/jotc`（`jotc2`、`@fn <= 2,047`・見積コード長 `< 448 KiB`）
- **権限**：`@cap.grant(stdio, fs_read, fs_write, args)`（`jotc_ptx` / `jotc_arm64` と同一）
- **CLI**：
  - `jotc_wasm <input.jots> -o <out.wasm> [--format wasm] [--json]`（または `<input.jots> <out.wasm>`）
  - `jotc_wasm <input.jots> --verify [--json]`（コンパイル → 独立 `JOT-WASM-CERT/1` 検証のみ）
  - `jotc_wasm --verify-wasm <raw.wasm> [--wcet <N>] [--zero-alloc] [--caps <mask>] [--json]`（生 `.wasm` バイト列に対する独立 TCB 検証；ブラウザ内 Zero-Trust ロードゲートでも使用）
  - 終了コード：`0` VERIFIED/BUILT、`1` REJECTED、`2` 引数／I/O／構文エラー。
- **統合 `jot` CLI 配線**（`tools/run/proclib.jots` + `tools/jot.jots`）：
  - `PL_TEXT` へ `jotc_wasm`（`k=11`）と `jotos`（`k=12`）を追加。
  - `jot build <u.jots> --arch wasm -o <out.wasm>` / `--format wasm`、`jot verify <u.jots> --arch wasm`、`jot os [opts]` を透過ディスパッチ。

### 2.2 WebAssembly 1.0 符号化・メモリモデル・Lowering 仕様
- **対象規格**：純 MVP WebAssembly 1.0（`\0asm\x01\x00\x00\x00`、SIMD128 や非標準拡張への依存ゼロ）。
- **型 ＆ 演算**：
  - 全スカラ型（`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`）を Wasm ネイティブ `i32`/`i64`/`f32`/`f64` へ下げ（`.jots` の `u64`/`i64` はすべて正確 64-bit `i64`、アドレス計算時のみ境界クランプ後 `i32.wrap_i64`）。
  - 全整数・ビット・浮動小数演算（`imul.hi_u64` は 32×32→64 ヘルパ、`udiv.checked`/`urem.checked`/`sdiv.checked`/`srem.checked` は 0 除算・`INT64_MIN/-1` ガード付き、`ffloor`/`fceil`/`ftrunc`/`fround`/`fsqrt`/`ffma`、`bit.{rol,ror,ctz,clz,popcnt,bswap}`）。
  - 8 レーン SIMD（`v<8,f32|i32|u32>`, `mask<8>`, `load.vec`, `store.vec`, `store.vec_nt`, `load.masked`, `store.masked`, `splat`, `iota`, `select.vec`, `reduce.*`）を MVP Wasm 1.0 へスカラ展開下げ（`kernels/morph/*.jots` や既存ベクトルカーネルもそのまま `.wasm` 化可能）。
  - `@type struct`/`enum`、`@const bytes`（アクティブデータセグメントとして固定オフセット配置）、`local.buf<T,N>`（線形メモリ `0x10000..0x1FFFF` の 64 KiB シャドウスタック `$sp: (mut i32)`）。
  - 構造化制御フロー（`wave.if`/`else`/`switch`/`for`/`while` + ハードウェアステップ予算 `max_steps`、`call.direct`）を Wasm 構造化命令（`block`/`loop`/`if`/`else`/`br`/`br_if`/`br_table`/`call`）へ 1 対 1 変換。
- **線形メモリ配置（非重複・ページ 0 ヌルガード）**：
  - `0x00000..0x0FFFF`（64 KiB）：予約ガード領域（0 番地誤アクセス検出）
  - `0x10000..0x1FFFF`（64 KiB）：`local.buf` シャドウスタック（`$sp` 初期値 `0x20000`、下方向伸長）
  - `0x20000..`：`@const` 読取専用データセグメント（64 B 整列）
  - 以降：各 `@axiom` 領域引数の静的ベース（CLI/ツール型ユニットはメモリ領域を事前割当してエクスポート関数 `_start() -> i64` から即実行可能；純粋計算カーネルは `(arg0, ..., argK) -> ret` として直接エクスポート＋`memory` エクスポート）。
  - `tools/jotverify.jots`（総領域 76.07 MiB）は 80 MiB（1,280 ページ）線形メモリで無改修コンパイル＆実行可能。
- **封印 Capability ゲート（`env.__jot_cap_gate`）**：
  - `@cap.grant(none)` の純粋ユニット：**インポート 0 個**。
  - `@cap.grant(...) != none` のユニット：**単一の関数インポート** `env.__jot_cap_gate: (i32, i64, i64, i64, i64, i64, i64) -> i64` のみ（`op_id, a0..a5`）。ポインタ引数は線形メモリ内 `i32` オフセットを `i64.extend_i32_u` して渡す。

### 2.3 独立 Minimal TCB（`JOT-WASM-CERT/1`）
生成した `.wasm` の末尾カスタムセクション `"jot.cert"` に `JOT-WASM-CERT/1\n` 証明書レコードを格納し、独立検証器（`wasm_tcb.jots`）が `.wasm` 生バイト列のみから以下を全検証する：
1. 有効な Wasm 1.0 セクション構造（重複・順序違反・末尾ゴミ・LEB128 超過を拒否）。
2. **`table`（id 4）・`elem`（id 9）セクション禁止** ＆ 全関数ボディ内に **`call_indirect`（`0x11`）が 0 個**（構造的 CFI）。
3. 関数インポートは `0` 個（純粋）または `env.__jot_cap_gate` のみ `1` 個。`call 0` 直前のオペコード定数 `i32.const <op_id>` が `@cap.grant` 許可マスク内であることを全呼出箇所で静的証明。
4. メモリセクションは `limits` に上限 `max` 必須、`initial <= max <= 2048` ページ（128 MiB）。`proof.zero_alloc()` 指定時は `memory.grow`（`0x40`）を 0 個に強制。
5. コールグラフ非巡回（`max_depth`・シャドウスタック消費量検証）、全ループの静的ステップ／WCET コスト見積（`proof.wcet_cycles(N)` 超過を拒否）。
6. 全関数コードセクションバイト列の FIPS 180-4 SHA-256（`sha256_code`）および `cert_digest` が `"jot.cert"` と定数時間一致。

### 2.4 Step 1 完了マイルストーン（Wasm 自己ホスト不動点実証）
1. `jotc_wasm` が `examples/dot_f64.jots`, `kernels/rt_pid_control_f32.jots`, `kernels/os_sched_ipc.jots`, `kernels/morph/morph_wave2d_scalar.jots`, `kernels/morph/morph_wave2d_avx2.jots` を `.wasm` 化 → `JOT-WASM-CERT/1` PASS ＆ Node/V8 実実行でネイティブ結果とビット一致。
2. **`jotc_wasm` 自身の Wasm 化**：`jotc_wasm tools/jotc_wasm.jots -o jotc_wasm.wasm` → Node/V8 上で動かした `jotc_wasm.wasm` が `examples/dot_f64.jots` と `kernels/os_sched_ipc.jots` をコンパイルした結果が、ネイティブ `jotc_wasm` の出力と **SHA-256 バイト完全一致**！
3. **`tools/jotverify.jots` の無改修 Wasm 化**：`jotc_wasm tools/jotverify.jots -o jotverify.wasm` → Node/V8 上で動かした `jotverify.wasm` が正常ユニットを `VERIFIED`・境界違反ユニットを `REJECTED` と正確に判定！

---

## 3. Step 2〜3：純 `.jots` 自己合成 `jot OS`（`os/jot_os_browser.jots`）＆ ローカルブラウザシェル（`web/`）

### 3.1 純 `.jots` `jot OS` カーネル ＆ 自律 `.jots` 合成器（`os/`）
- **ファイル**：`os/jot_os_browser.jots` ＋ `os/synth/{synth_core,synth_apps,synth_faults}.jots`
- **ベアメタル QEMU 版とのカーネル共有**：
  - `@import "../kernels/os_sched_ipc.jots"`（または `kernels/os_sched_ipc.jots`）をそのまま取り込み、起動時に **PMM (`127`)・Scheduler (`51515907`)・Capability IPC (`16383`) の全自己診断を実行し、ベアメタル QEMU 版と同一の確定ダイジェスト `2166bcecb1a390e9`** を算出・表示する。
- **OS の自律 `.jots` 合成器（Autonomic Synthesizer — 人間も外部 AI も不要）**：
  - OS 自身が以下の **6 種類のリアルタイム視覚／計算アプリ** の完全な正規化 `.jots` ソース（`@unit` + `@axiom` [`proof.zero_alloc()`, `proof.wcet_cycles(...)`] + `@topology` + `@wave` + `@silicon`）を線形メモリ内仮想 FS へ生成する：
    1. `wave2d`：2D 音響波動 PDE シミュレータ（128×128 RGBA・クリックで波源追加・減衰/波速パラメータ・アルゴリズム進化バリアント切替）
    2. `particles`：重力 N 体粒子フィールド（128×128 RGBA・マウス引力点・残像・重力/速度パラメータ）
    3. `life`：セルオートマトン（128×128 RGBA・クリックでセル播種・ルール／速度パラメータ）
    4. `mandelbrot`：リアルタイム Mandelbrot / Julia フラクタル（128×128 RGBA・ズーム/反復数/カラーマップパラメータ）
    5. `plasma`：波動干渉＆リサージュ波形オシロスコープ（128×128 RGBA・周波数比/位相パラメータ）
    6. `entropy`：検証済みハッシュ雪崩＆擬似乱数エントロピー可視化（128×128 RGBA・シード/ラウンドパラメータ）
  - **全アプリ共通の封印アプリ ABI**（`jot OS` が生成するすべてのアプリ `.jots` が遵守する `@axiom`）：
    - `@axiom spec(Tick:u64, MouseX:u64, MouseY:u64, Buttons:u64, ParamA:u64, ParamB:u64, State:region_mut<u32,16384>, Fb:region_mut<u32,16384>) -> u64`
    - 128×128 ABGR ピクセルフレームバッファ `Fb` と永続状態 `State`（64 KiB）のみへ書き込み、`@cap.grant(none)`・`req proof.zero_alloc()`・`req proof.wcet_cycles(...)` を必須化。
  - **5 種のライブ自己監査・不良候補注入（OS 自身が生成した不良候補を TCB が弾いて自己修復！）**：
    1. `oob_bounds`：フレームバッファ範囲外書込 → `jotverify.wasm` が反例付きで拒否
    2. `zero_alloc_breach`：`zero_alloc` 下での禁止メモリ確保／インポート → `jotverify.wasm` / `JOT-WASM-CERT/1` が拒否
    3. `wcet_blowup`：WCET サイクル予算超過ループ → `JOT-WASM-CERT/1` が拒否
    4. `cap_escape`：未許可 Capability / 不正インポート注入 → `JOT-WASM-CERT/1` が拒否
    5. `wasm_tamper`：コンパイル後に `.wasm` バイト列を 1 バイト改ざん → `JOT-WASM-CERT/1` が `sha256_code` 不一致でロード前拒否
    - 拒否後、OS の自律合成ループが拒否理由をログ記録し、**次サイクルで正常な `.jots` 候補を自律再合成 → 検証通過 → 実行中ウィンドウへ無停止ホットスワップ（0 ドロップフレーム）** を行う！

### 3.2 ゼロ CDN ブラウザシェル（`web/`）＆ 純 `.jots` ローカル静的サーバ（`tools/jotos.jots`）
- **`web/index.html`, `web/style.css`, `web/host.js`**（完全静的・ゼロ CDN・ゼロ npm）：
  - **OS デスクトップ構成**：
    - トップバー：`jot OS` ステータス、カーネルブートダイジェスト（`2166bcecb1a390e9`）、スケジューラ／IPC／PMM ライブメータ、60 FPS・ドロップフレーム `0` インジケータ、シャットダウンボタン。
    - 左ペイン：**ライブ実行アプリウィンドウ**（128×128 → 鮮明スケーリング `<canvas>`、マウス・クリックインタラクション対応）＋ **Intent / 自律合成パネル**（6 アプリ切替・`ParamA`/`ParamB` スライダ・**Auto-Evolve トグル**・**5 種の赤い自己監査ボタン**）。
    - 右ペイン上：**OS 自身が書いた `.jots` ライブソース＆エディタ**（OS が合成するたび自動更新；ユーザーが直接書き換えて「OS 内で検証＆コンパイル」ボタンで実行・エラー検出を試せる！）。
    - 右ペイン下：**Zero-Trust 検証パイプライン ＆ Wasm インスペクタ**（`jotverify.wasm` 結果・`jotc_wasm.wasm` ビルド時間・`JOT-WASM-CERT/1` `cert_digest`/`sha256_code`/`wcet`・生成 `.wasm` バイトサイズ＆16 進ダンプ・自己修復履歴ログ）。
- **`tools/jotos.jots`**（`@cap.grant(stdio, fs_read, args, net, clock)`、`jotbuild` でビルド・`jothybrid` 認証）：
  - `jot os --demo [--port <P>] [--web-dir <dir>]`：ローカル `127.0.0.1:<P>` で静的ファイル（`.html`/`.js`/`.css`/`.wasm`/`.jots`/`.json`）を配信し、`POST /api/shutdown` でクリーン終了。
- **`scripts/build_os_web.{ps1,sh}`**：
  - 純 `.jots` ツール群（`bin/pure`）の `jotc_wasm` だけで `jotc_wasm.wasm`・`jotverify.wasm`・`jot_os_browser.wasm` を `bin/web/` へ生成し、`web/*` を配置（C++ ゼロ）。

---

## 4. 検証ゲート（Suite 59 + `review_phase_4_11`）

GPT-6.3 Astra（`reasoningEffort: "high"`）が `tests/jot_adversarial_tests.cpp` に Suite 59 と `review_phase_4_11` を追加し、Dual-OS で以下を検証する：
1. `jotc_wasm`（PE/ELF）・`jotos`（PE/ELF）・更新後 `jot`（PE/ELF）のクロス OS SHA-256 完全一致と認証通過。
2. `jotc_wasm` の正例・負例（`call_indirect`/`memory.grow`/`cap` 未許可/WCET 超過/`.wasm` 改ざん/`jot.cert` 改ざん）全検証。
3. **Wasm 自己ホスト不動点**（Node/V8 で `jotc_wasm.wasm` が生成した `.wasm` == ネイティブ `jotc_wasm` の `.wasm`）および `jotverify.wasm` の実動作（正例 VERIFIED / 負例 REJECTED）。
4. `jot_os_browser.wasm` のライブ実行（ブートダイジェスト `2166bcecb1a390e9`、全 6 アプリの OS 自律 `.jots` 合成 → `jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` → `WebAssembly.instantiate`＆フレーム描画非ゼロ、全 5 不良候補の拒否＆自律修復）。
5. `jotos --demo --port 0` の実ローカル HTTP 配信（`GET /`, `GET /jot_os_browser.wasm` `application/wasm`, `../` 脱出 `403/404`, `POST /api/shutdown` exit `0`）。
6. Dual-OS 59/59 スイート + `--review` + `bootstrap_stage1` + `bootstrap_pure` + `check_hygiene.ps1` PASS。
