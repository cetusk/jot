# Phase 4.12 仕様書：真の自律知能を持つ `jot OS`（土台補強 → 純 `.jots` AST/DAG 進化的合成脳 MAP-Elites ＋ 任意 AI 連携＆自動修復ループ）

> **目的**：テンプレート展開にとどまらず、**OS 自身（純 `.jots` コンパイル済み `jot_os_browser.wasm`）が未知の `.jots` プログラムを型付き SSA-DAG（AST）からゼロ生成・最適化・証明・実行観察・進化的学習する本物の自律知能**を持ち、さらに **任意接続のローカル Ollama / BYOK クラウド AI とも反例駆動の自動修復ループで協調できる `jot OS`** を、土台（ブラウザ標準ライブラリ VFS・閉ループ感覚観察・ループバック限定 Ollama 中継・詳細診断 JSON）から徹底的に補強して構築する。

---

## 1. 不変条件（Non-Negotiable Invariants）

1. **Stage 0 C++ (`src/`) ＆ Stage 1 核 (`stage1/`) 完全無変更**：
   - `src/` および `stage1/` は 1 バイトも変更しない。`stage1/jotc` のクロス OS 不動点（`jotc2 == jotc3`）と Linux Peak RSS（`<= 768 / <= 1,800 KiB`）を完全維持する。
2. **Zero-Trust Minimal TCB 無緩和**：
   - `JOT-WASM-CERT/1`（`tools/wasm/wasm_tcb.jots`）および `jotverify.wasm` の検査を一切緩めない。OS 自身が生成した AST プログラムも、外部 AI が書いた `.jots` も、人間が編集したコードも、すべて同一の 4 段階 Zero-Trust 関門（`jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` → 封印 ABI 試走＆観察）を通過したもののみ `WebAssembly.instantiate()` される。
3. **純 `.jots` の脳（JavaScript モック禁止）**：
   - DAG ゲノム表現・突然変異・交叉・DCE／代数簡単化・`.jots` SSA ソース出力・MAP-Elites アーカイブ・適応度評価・UCB1 演算子学習・オフライン自然言語 Intent 解釈・自己修復判断は **すべて `os/brain/*.jots` ＋ `os/jot_os_browser.jots`（純 `.jots`・`req proof.zero_alloc()`）** 内に実装する。
   - `web/host.js` と `web/worker.js` はハードウェアシェル（画面・入力・60 Hz タイマ・決定的感覚統計抽出・Wasm ツールチェーン実行・任意 AI HTTP 通信）のみを担う。
4. **ループバック厳格隔離 ＆ ゼロ CDN**：
   - `tools/jotos.jots` の Ollama 中継は `127.0.0.1:11434` のみに厳格限定し、`Host`/`Origin` 同一オリジン検証・ボディ上限（`48 KiB`）を強制する（`--net-loopback-only` 適合）。
   - BYOK API キーはブラウザメモリ／`sessionStorage` のみに保持し、リポジトリや `jotos` へ一切送信・保存しない。
5. **Dual-OS 再現性 ＆ ゼロ肥大化**：
   - すべての純 `.jots` ビルド成果物（`jotos` PE/ELF、`jot_os_browser.wasm` 等）は Windows / Linux 間で SHA-256 バイト完全一致し、ビルド生成物は `bin/`（gitignore 対象）のみへ出力する。

---

## 2. Phase 4.12A：土台補強（VFS・構造化診断・閉ループ感覚プローブ・Ollama 中継）

### 2.1 ブラウザ内検証済み標準ライブラリ VFS（`scripts/build_os_web.{ps1,sh}`, `web/worker.js`）
- `scripts/build_os_web.{ps1,sh}` が `lib/{math,prng,bytes,sort,ecs,crypto}.jots` を `bin/web/lib/` へコピーし、各ファイルの SHA-256 を記録した `bin/web/lib/manifest.json` を決定論的に生成する。
- `web/worker.js` は起動時に `lib/manifest.json` と各 `.jots` を取得して WebCrypto SHA-256 検証を行い、仮想ファイルシステム（`stdlibFiles: Map<string, Uint8Array>`）として `jotverify.wasm` と `jotc_wasm.wasm` にマウントする。
- これにより、OS 自身の AST 合成器も外部 AI もブラウザ内で `@import "lib/math.jots"`（`math_sin_f32`/`math_cos_f32`/`math_atan2_f32`/`math_exp_f32`/`math_tanh_f32` 等）や `@import "lib/prng.jots"` をそのまま利用可能になる。

### 2.2 全診断リスト ＆ 決定的感覚プローブ（`web/worker.js`）
- `build(source)` は `jotverify.wasm` の全 `diagnostics[]`（`code`, `line`, `message`, `counterexample`）および SMT 統計（`smt_queries`, `smt_proved`, `cdcl_conflicts`）と、`jotc_wasm.wasm` のメトリクス（`insts`, `functions`, `wcet_cycles`, `wcet_budget_cycles`, `code_bytes`）を欠落なく返す。
- `admitApp(bytes, wcet)` は `JOT-WASM-CERT/1` 合格＋ABI チェック通過後、新規 Wasm インスタンス上で **決定的 6 フレーム感覚プローブ（`probeApp`）** を実行する（フレーム 0..2 は中立入力、フレーム 3..5 は合成ポインタ押下・移動刺激を与え、その出力 `Fb[16384]` と `State[16384]` を解析）：
  - `m0: coverage` (`0..1000`)：非黒・非定数ピクセル割合
  - `m1: spatial_entropy` (`0..1000`)：量子化 RGB 空間エントロピー（色彩・明度の多様性）
  - `m2: edge_structure` (`0..1000`)：空間勾配エネルギー（完全平坦および純ホワイトノイズ双方を減点し、構造ある模様を高評価）
  - `m3: temporal_motion` (`0..1000`)：フレーム間差分（静止および全面フリッカーを減点し、生きた変化を高評価）
  - `m4: symmetry` (`0..1000`)：左右・上下・回転対称性スコア
  - `m5: responsiveness` (`0..1000`)：合成マウス刺激前後のフレーム差分（対話性の測定）
  - `m6: wcet_efficiency` (`0..1000`)：認証済み `wcet_cycles` の予算余裕度
  - `m7: exec_us` (`u64`)：1 フレーム実測時間（マイクロ秒）

### 2.3 純 `.jots` ローカル Ollama 中継（`tools/jotos.jots`）
- `tools/jotos.jots` に既存の静的配信・`/api/shutdown` に加えて、厳格な同一オリジン `jo_guard` 保護下のループバック限定エンドポイントを追加：
  - `GET /api/ollama/tags` → `127.0.0.1:11434` へ `GET /api/tags` を中継（接続不可時は HTTP 502 JSON）。
  - `POST /api/ollama/chat` → リクエストボディ（最大 `48 KiB`）を `127.0.0.1:11434` の `POST /api/chat` へ中継し、レスポンスをそのまま返却（接続不可／タイムアウト時は HTTP 502 JSON）。
- 静的配信は既存の `jo_path`（`/lib/*.jots`, `/lib/manifest.json` 対応）と合わせて完全に透過動作し、パストラバーサル（`..`）・不正 `Origin`・許可外パス・過大ボディはすべて 403/404/413 で拒否する。

---

## 3. Phase 4.12B：純 `.jots` OS 自律知能脳（`os/brain/*.jots` ＋ `os/jot_os_browser.jots`）

### 3.1 認知メモリ拡張 ＆ カーネル実結合（`os/jot_os_browser.jots`）
- エントリーシグネチャに `Brain: region_mut<u64, 32768>`（256 KiB、`req region.disjoint_all(...)`, `req proof.zero_alloc()`）を追加。
  - **既存の共有マイクロカーネルブート検証（`kernels/os_sched_ipc.jots`、`digest == 2166bcecb1a390e9`）は完全維持**。
  - `os_sched_ipc.jots` の 4 タスクを実サブシステム（`PID 0 brain.synth`, `PID 1 app.fg`, `PID 2 judge.tcb`, `PID 3 bridge.ai`）に対応付け、合成・検証・観察・ホットスワップの各フェーズで実 IPC メッセージをやり取りする。
- コマンド体系（既存 `0..9` を完全後方互換維持＋新規 `10..14`）：
  - `0 BOOT`, `1 TICK`, `2 INTENT`, `3 FAULT`, `4 AUTHOR`, `5 VERDICT`, `6 TAMPER`, `7 AUTO`, `8 SYNTH`, `9 USER`
  - `10 OBSERVE(wcet_cycles, code_bytes, diag_flag)`：`Mem[131072..]` の 8 個の `u64` 感覚統計ベクトル（`m0..m7`）を読み取り、`Brain` 内の純 `.jots` 適応度計算・MAP-Elites 登録・UCB1 報酬更新・昇格判定を実行する（戻り値：`1` = ライブ画面へ昇格、`0` = バックグラウンドアーカイブのみまたは棄却）。
  - `11 BRAIN_MODE(mode, auto_think, speed_pref)`：`mode=0` 自律 AST 進化（デフォルト）、`mode=1` クラシック 6 プリセット；`auto_think=1` で常時バックグラウンド探索。
  - `12 RATE(action, arg0, arg1)`：`action=1` 現行ゲノムへ報酬 (`+1`)、`action=2` 減点 (`-1`)、`action=3` 現行ゲノムから即時突然変異、`action=4` 2 つのエリートから即時交叉、`action=5` 完全新規 AST 探索。
  - `13 SELECT_NICHE(cell_0_to_63)`：8×8 MAP-Elites マップの指定セルに格納されたエリートゲノムをアクティブ親としてロードし再合成を予約する。
  - `14 PROMPT(len)`：`Mem[131072..131072+len)` の UTF-8 自由記述テキストを OS 内蔵の純 `.jots` Intent パーサで解析し、パラダイム・対称性・色調・適応度重み（構造／動き／速度）の事前分布を更新して新規 AST 合成を予約する。

### 3.2 非テンプレート型付き SSA-DAG ゲノム ＆ 自律合成器（`os/brain/`）
テンプレート文字列ではなく、**純 `.jots` で書かれた 4 モジュールの AST コンパイラ／進化エンジン**で構成する：
1. **`os/brain/genome.jots`**：
   - 1 ゲノム = 固定 `64` 個の `u64` ワード：
     - ヘッダ（16 ワード）：`paradigm` (`0=field_ast`, `1=ca_ast`, `2=particle_ast`), `n_nodes` (`6..20`), `out_state`, `out_r`, `out_g`, `out_b`, `sym_fold` (`0=none, 1=mirrorX, 2=quad4, 3=radial`), `feedback_mix`, `color_mode`, `use_math_lib`, `step_count`, `parent_a`, `parent_b`, `mut_op`, `genome_hash`, `flags`。
     - DAG ノード配列（最大 `20` ノード × 2 ワード = 40 ワード）：各ノードは `(op, in0, in1, in2, imm0, imm1)`。入力番号 `0..15` は基底変数（`x, y, cx, cy, r2, t, mx, my, btn, pa, pb, s_self, s_lap, s_gradx, s_grady, hash_xy`）、`16..16+idx-1` は先行ノード出力（**構成的に非巡回・型安全 SSA を保証**）。
     - 8 種の構造的遺伝演算子（`fresh_novel`, `mutate_op`, `rewire_edge`, `insert_node`, `prune_node`, `tweak_params`, `crossover_elites`, `paradigm_leap`）と決定的 64-bit ハッシュ。
2. **`os/brain/dag_opt.jots`**：
   - 出力ルート（`out_state, out_r, out_g, out_b`）からの**後ろ向き生存解析（DCE）**による未使用ノード除去、および定数畳み込み／恒等簡単化（`x^x→0`, `x-x→0`, `add/sub 0`, `and self` 等）。
3. **`os/brain/dag_emit.jots`**：
   - 最適化後の生存 SSA-DAG をトポロジカル順に走査し、`Mem[0..65536)` へ**完全な正規化 `.jots` ソースコード**をノード単位で直接出力する：
     - 3 パラダイムすべてを本物の `@wave` ループ（`proof.terminates`, `proof.affine_bounds`, `proof.bounds`）＋ `req proof.zero_alloc()` ＋ `req proof.wcet_cycles(...)` として出力：
       - `field_ast`：128×128 空間-時間場 PDE／シェーダ（4 近傍ラプラシアン＋状態フィードバック＋任意 SSA-DAG＋`use_math_lib=1` 時は `@import "lib/math.jots"` の `math_sin_f32`/`math_cos_f32` を使用！）
       - `ca_ast`：128×128 汎用セルオートマトン／反応拡散ルール（近傍和・勾配・マウス播種＋任意 SSA-DAG 遷移規則）
       - `particle_ast`：減衰トレイル付き N 粒子力学系（任意 SSA-DAG による 2D 力場 `(ax, ay)` ＆ 発光色規則）
   - 生成された全 `.jots` は人間が読んで理解できる標準 `.jots` SSA であり、ライブエディタ上で突然変異・交叉・簡約によるコード変化を直接観察できる。
4. **`os/brain/evo_map.jots`**：
   - **64 セル（`8×8`）MAP-Elites アーカイブ**（X 軸 = 空間複雑度、Y 軸 = 時間ダイナミクス）を `Brain` 内に保持。
   - **UCB1 適応演算子学習器**：8 種の変異／交叉演算子それぞれの試行回数と累積報酬を管理し、より良い発見を生む演算子の選択確率を自律的に高める。
   - **診断駆動の自律修復**：`jotverify.wasm` / `JOT-WASM-CERT/1` 拒否時に、WCET 超過ならノード剪定／ステップ削減、違反注入時は安全化を行って再検証する。
   - **オフライン自然言語 Intent パーサ**：英語・日本語キーワード（`wave`/`波`, `particle`/`粒子`, `life`/`セル`, `spiral`/`渦`, `sym`/`対称`, `chaos`/`カオス`, `calm`/`静か`, `fast`/`高速`, `fire`/`炎`, `ocean`/`海`, `neon`/`ネオン`, `math`/`三角`）を純 `.jots` で解析して探索事前分布と適応度重みを設定。

---

## 4. Phase 4.12C：任意 AI 協調合成・反例駆動自動修復 UI ＆ 検証ゲート（Suite 60）

### 4.1 ブラウザ `jot OS` コグニティブデスクトップ（`web/{index.html,style.css,host.js,worker.js}`）
- **ゼロ CDN・ゼロ npm・完全静的維持**（CSP `connect-src` に `'self'`、ループバック Ollama、および BYOK API オリジンのみ許可）。
- 主要 UI 要素：
  1. **ライブ 128×128 アプリキャンバス**（60 FPS・ドロップフレーム 0・マウス操作対応）＋ **OS Brain 思考インジケータ**（バックグラウンドで新 AST プログラムを合成→証明→プローブ→進化している様子をリアルタイム表示）。
  2. **8×8 MAP-Elites 発見マップ**：OS が自力で発見した最大 64 種のニッチをヒートマップ表示（クリックで即ロード＆進化の親に指定、ホバーでパラダイム・適応度・WCET・世代を表示）。
  3. **脳テレメトリ ＆ 協調ステアリング**：感覚メータ（エントロピー・構造・動き・対称性・反応性・WCET）、UCB1 学習済み戦略バー、**Reward (+)** / **Penalize (-)** / **Mutate** / **Crossover** / **Auto-Think** トグル。
  4. **統合 Intent 入力バー ＋ 任意 AI Co-Synthesizer ドロワー**：
     - オフライン時：入力テキストを即座に `jot_os_browser.wasm` の `PROMPT` コマンドへ送り、OS 自身の AST 進化を方向付け。
     - AI 接続時（ローカル Ollama 自動検出 [via `/api/ollama/tags`] または BYOK Gemini / OpenAI / Anthropic / OpenAI 互換）：
       - 厳格な `.jots` ABI＋`lib/math.jots` 仕様プロンプトで LLM に `.jots` 生成を依頼。
       - 独立パイプライン（`jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` → `probeApp`）で検証し、**不合格なら診断 JSON（`code`/`line`/`message`/`counterexample`）を自動添付して最大 5 ラウンドの反例駆動自動修復ループ**を実行・可視化！
  5. **クラシック 6 プリセット ＆ 5 種 Self-Audit 攻撃ボタン** ＆ **ライブ `.jots` エディタ ＆ `JOT-WASM-CERT/1` インスペクタ**（Phase 4.11 の全機能を維持・強化）。

### 4.2 検証ゲート（Suite 60 ＋ `review_phase_4_12`）
`tests/jot_adversarial_tests.cpp` に Suite 60 と `review_phase_4_12` を追加し、Dual-OS（Windows MSVC `/W4 /WX` ＋ Linux GCC 13 `-Wall -Wextra -Werror`）で以下を全検証：
1. **標準ライブラリ VFS 実証**：Node/V8 上の `jotverify.wasm` + `jotc_wasm.wasm` が仮想 FS 内の `@import "lib/math.jots"` / `"lib/prng.jots"` を解決し、`JOT-WASM-CERT/1` 合格＆実行一致。
2. **純 `.jots` AST 脳実証**：`jot_os_browser.wasm` が `field_ast`, `ca_ast`, `particle_ast` の 3 パラダイムおよび `@import "lib/math.jots"` 使用 DAG を含む**複数の異なる非テンプレート `.jots` ソース**を自律生成し、全件 `jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` 合格＋非ゼロ描画＋`OBSERVE` で MAP-Elites 複数セル登録・UCB1 更新・エリート交叉・オフライン `PROMPT` 応答・不良注入自己修復を確認（ブートダイジェスト `2166bcecb1a390e9` 不変）。
3. **ループバック Ollama 中継セキュリティ**：`jotos --demo --port 0` で `/lib/math.jots`・`/lib/manifest.json` 配信確認、モックループバック Ollama に対する `/api/ollama/tags`・`/api/ollama/chat` 中継成功、Ollama 未起動時の 502、不正 `Origin` 拒否（403）、過大ボディ拒否（413）を検証。
4. **反例駆動 AI 自動修復プロトコル実証**：1 ラウンド目に意図的に `proof.bounds` 違反／範囲外 `.jots` を返し、`jotverify.wasm` の実反例診断を受け取った 2 ラウンド目で修復済み `.jots` を返す決定的モック LLM で自動修復ループ（REJECTED → REPAIR → VERIFIED → INSTANTIATE）を完全実証。
5. **実ブラウザ（Headless Edge）検証**：`0 dropped frames`、コンソールエラー `0`、MAP-Elites セル増殖＆ライブ描画を確認。
6. **全回帰ゲート**：Dual-OS 60/60 スイート＋`--review`＋`bootstrap_stage1`＋`bootstrap_pure`＋`build_os_web`＋`check_hygiene.ps1` 全 PASS、クロス OS SHA-256 完全一致。
