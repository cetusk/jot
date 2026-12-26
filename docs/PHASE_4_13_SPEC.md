# Phase 4.13 仕様書：階層的自己最適化 OS コア（Macro Governor × Micro Autonomous Rewriters）

> **目的**：アプリを新規発明するのではなく、**OS 自身の複数サブシステム（Micro-Scheduler / Micro-IPC Router / Micro-Compute Stream）を、固定 L0 `@axiom`（数学的安全性・出力等価性）のもとで自律的にコード書き換え・形式証明・無停止ホットスワップして実測高速化する「階層的自己最適化知能（System 1）」** を 100% 純 `.jots` で構築する。
> さらに、ミクロ探索で頭打ちかつデッドライン制約を破る状況を検出した際に上位推論へ構造転換を委譲する **System 2 エスカレーション契約** を内蔵し、次フェーズ（Phase 4.14：サブスク AI CLI/MCP 連携＋実用アプリ ABI/VFS）へ直結させる。

---

## 1. 不変条件（Non-Negotiable Invariants）

1. **Stage 0 C++ (`src/`) ＆ Stage 1 核 (`stage1/`) 完全無変更**：
   - `src/` および `stage1/` は 1 バイトも変更しない。`stage1/jotc` のクロス OS 不動点（`jotc2 == jotc3`）と Linux Peak RSS（`<= 768 / <= 1,800 KiB`）を完全維持する。
   - Phase 4.11 / 4.12 の `os/jot_os_browser.jots`（ブートダイジェスト `2166bcecb1a390e9`）は一切壊さず後方互換を維持する。
2. **Zero-Trust Minimal TCB ＆ 厳密出力等価性（Equivalence Oracle）無緩和**：
   - 各ミクロ書き換え器が生成した `.jots` ソースは、必ず 5 段階の独立 Zero-Trust 関門を通過したもののみホットスワップされる：
     1. `jotverify.wasm`（IR・境界・CDCL SAT/SMT・`zero_alloc`・WCET 契約）
     2. `jotc_wasm.wasm`（Wasm 合成）
     3. `JOT-WASM-CERT/1`（生 Wasm バイト列の独立 TCB 検証＋**マクロ統括器が動的割当した WCET 上限 `--wcet <budget>`**＋`--caps 0 --zero-alloc`）
     4. **封印 ABI ＆ ビット一致 Equivalence Oracle**（リファレンス実行結果と 100% ビット完全一致・飢餓ゼロ検証）
     5. **実測マイクロベンチマークプローブ**（実壁時計 µs 測定 → マクロ統括器へ還流）
3. **純 `.jots` の階層知能（JavaScript モック禁止）**：
   - マクロ統括（ボトルネック検出・全体 WCET 予算配分・UCB1 マクロ戦略自己適応・レジーム分類・3×8 レジーム構造記憶アーカイブ・System 2 エスカレーション判定）および 3 つのミクロ自律書き換え器（`.jots` SSA ソース合成）は **すべて `os/opt/*.jots` ＋ `os/jot_os_opt.jots`（純 `.jots`・`@cap.grant(none)`・`req proof.zero_alloc()`）** 内に実装する。
   - `web/worker.js` と `web/opt.js` はハードウェアシェル（ワークロード生成・実測時間計測・Equivalence Oracle 検査・Wasm ツールチェーン実行・可視化）のみを担う。
4. **Dual-OS 再現性 ＆ ゼロ肥大化**：
   - `jot_os_opt.wasm` は Windows / Linux 間で SHA-256 バイト完全一致し、`jotc` ネイティブ（`JOT-S1-CERT/1`）および `jotverify` でも完全検証される。ビルド成果物は `bin/`（gitignore 対象）のみへ出力する。

---

## 2. 階層アーキテクチャ（Macro Governor × 3 Micro Rewriters）

### 2.1 マクロ層：`os/opt/macro_gov.jots`（システム全体の抽象統括・メタ最適化）
- **責務**：個々の命令やループ展開幅ではなく、**システム全体の資源配分・注意配分・抽象ポリシー**を司る。
- **入力（毎ティックの実測テレメトリ `Mem[131072..]`）**：
  - 3 サブシステムの実測時間 `(us_sched, us_ipc, us_compute)`、認証済み WCET `(wcet_sched, wcet_ipc, wcet_compute)`、コードサイズ、ワークロード統計（`sched_ready_pct`, `sched_starve_cnt`, `ipc_same_ch_pct`, `ipc_reject_pct`, `compute_hit_pct`）、目標ティックデッドライン `tick_deadline_us`、システム全体 WCET 上限 `global_wcet_cap`。
- **レジーム識別（Regime Classifier）**：
  - ワークロード統計から 6 種の実行レジーム `regime_id ∈ {0..5}` を決定論的に分類：
    - `0: balanced`（均等混合負荷）
    - `1: ipc_burst`（同一チャネル大量 IPC バースト・90%+ 正常・トークン反復）
    - `2: reject_storm`（偽造／失効 IPC 攻撃フラッド・90%+ 拒否）
    - `3: sparse_stream`（疎テレメトリストリーム・2–4% ヒット）
    - `4: dense_burst`（密データストリーム・95–100% ヒット）
    - `5: sched_storm`（高競合スケジューラ＋飢餓圧力・85%+ 実行可能）
- **4 種の抽象マクロ戦略（UCB1 自己適応メタポリシー）**：
  - `M0: bottleneck_first` — 実測時間シェア最大のサブシステムへ WCET 予算と再合成スロットを集中投資。
  - `M1: deadline_guard` — 合計実測時間がデッドラインに近づくと全サブシステムを最速経路へ強制切替し、非ボトルネックの WCET を締めて総予算を厳守。
  - `M2: pareto_wcet` — レイテンシと静的 WCET 余裕度の調和平均を最大化する省コスト最適化。
  - `M3: regime_recall` — レジーム変化時に 3×8 構造アーカイブから既知最速エリートを優先的に即座リコールし、探索遅延を最小化。
  - 各マクロ戦略のシステム報酬（ベースライン比高速化＋デッドライン遵守＋予算遵守）を UCB1 で学習し、**マクロ層自身が統括戦略を切り替える**。
- **動的全体 WCET 予算配分**：
  - 常に `budget[0] + budget[1] + budget[2] <= global_wcet_cap` を満たすよう、ボトルネック側へ予算を厚く・余裕のある側へは緊縮予算（`goal = MIN_WCET`）を割り当てて `JOT-WASM-CERT/1 --wcet` の関門値へ反映する。
- **3×8 レジーム構造アーカイブ（System 1 長期記憶）**：
  - 各 `(subsystem 0..2, regime 0..7)` に対し、過去に証明・実測された最速のミクロゲノム `(alg, param0, param1, best_us, best_wcet, speedup_permille)` を保持。既知レジームへ戻った瞬間に即座にリコールしてホットスワップできる。
- **System 2 エスカレーション判定**：
  - 同一レジームで一定回数以上ミクロ再合成しても改善が停滞（plateau）し、なおデッドライン超過または目標高速化未達の場合、`escalation_active = 1` とボトルネック情報・対象サブシステム ID・現行ゲノムを記録し、上位推論（Phase 4.14 のサブスク AI CLI/MCP）へ構造転換を要請する。

---

### 2.2 ミクロ層：3 つの実 OS サブシステム自律コード書き換え器

すべてのミクロ候補は固定 L0 `@axiom`・`@cap.grant(none)`・`req proof.zero_alloc()`・`req proof.wcet_cycles(<macro_budget>)` を持ち、**ベースライン（`alg=0`）と 100% ビット同一の出力**を返す。

1. **Subsystem 0：Micro-Scheduler（`os/opt/micro_sched.jots`）**
   - **固定 ABI**：`sched_step(N:u64, StarveCap:u64, AgingShift:u64, Mode:u64, Tasks:region<u64,4096>, Out:region_mut<u64,16>) -> u64`
     - `Tasks` は 1,024 タスク × 4 ワード `[state, prio, wait_ticks, work_cost]`。
     - 実行可能（`state == 1`）なタスクのうち `score = (prio << (AgingShift & 7)) + wait_ticks + (wait_ticks >= StarveCap ? 65536 : 0)` が最大（同点は最小 ID 優先）のタスクを選出し、`Out[0..3] = [best_id, best_score, ready_cnt, starve_cnt]`（戻り値 = `best_id`）を返す。
   - **自律書き換え構造（5 種）**：
     - `0: baseline_call_branch`（タスク毎 `@fn` 呼出＋分岐）
     - `1: inline_branchless`（完全インライン `select.scalar` 走査）
     - `2: unroll4_tournament`（4 並列 SSA トーナメント木による依存鎖切断）
     - `3: unroll8_tournament`（8 並列 SSA トーナメント木・最大 ILP）
     - `4: sparse_skip4`（4 タスク一括 idle 検出スキップ・疎負荷特化）

2. **Subsystem 1：Micro-IPC Capability Router（`os/opt/micro_ipc.jots`）**
   - **固定 ABI**：`ipc_route(Count:u64, Flags:u64, Caps:region<u64,256>, Inbox:region<u64,8192>, Outbox:region_mut<u64,8192>, Meta:region_mut<u64,16>) -> u64`
     - `Caps` は 64 スロット × 4 領域（`0..63`: epoch, `64..127`: rights, `128..191`: object, `192..255`: owner — `kernels/os_sched_ipc.jots` 同一規則）。
     - `Inbox` は最大 2,048 フレーム × 4 ワード `[src, dst, token, payload]`。認証通過フレームのみ `Outbox` へ詰めて格納し、`Meta[0..2] = [delivered, rejected, checksum]`（戻り値 = `delivered`）を返す。
   - **自律書き換え構造（6 種）**：
     - `0: baseline_call_branch`（フレーム毎 `@fn` 権限検査＋分岐）
     - `1: inline_branchless`（完全インライン権限検査）
     - `2: unroll2_fused`（2 フレーム展開融合ループ）
     - `3: unroll4_fused`（4 フレーム展開融合ループ）
     - `4: epoch_cache_fastpath`（直前 `(token, src)` の SSA レジスタキャッシュにより同一チャネル連発時の `Caps` 4 ロードを省略）
     - `5: reject_skip_fastpath`（4 フレーム先行権限集約チェックにより高拒否率攻撃時の書込・チェックサム経路を一括バイパス）

3. **Subsystem 2：Micro-Compute Data-Plane Filter（`os/opt/micro_compute.jots`）**
   - **固定 ABI**：`compute_filter(N:u64, Thr:u64, Scale:u64, Bias:u64, In:region<u32,16384>, Out:region_mut<u32,16384>, Meta:region_mut<u64,16>) -> u64`
     - `In[0..N)` のうち `v >= Thr` を満たす要素を `y = ((v * Scale + Bias) ^ (v >> 3)) & 0xFFFFFFFF` に変換して `Out[0..cnt)` へコンパクト格納し、`Meta[0..2] = [cnt, sum_lo, xor_hash]`（戻り値 = `cnt`）を返す。
   - **自律書き換え構造（6 種）**：
     - `0: baseline_scalar_branch`（1 要素毎分岐）
     - `1: branchless_compact`（分岐なし条件追記）
     - `2: sparse_skip4`（4 要素一括未達スキップ・疎ストリーム特化）
     - `3: dense_fast4`（4 要素全通過一括連続書込・密バースト特化）
     - `4: unroll4_branchless`（4 並列展開ブランチレス）
     - `5: unroll8_branchless`（8 並列展開ブランチレス）

---

## 3. コマンド ABI（`os/jot_os_opt.jots`）

- 領域：`Opt: region_mut<u64, 16384>`（128 KiB 階層知能状態＋3×8 レジームアーカイブ＋マクロ戦略統計）、`Mem: region_mut<u8, 262144>`（`[0..65536)` 合成 `.jots` ソース、`[65536..81920)` 監査リングログ 128×128 B、`[131072..262144)` テレメトリ／診断／改ざんバッファ）。
- コマンド：
  - `0 NOOP`：ゼロトリップ無変更（`Opt`/`Mem` 不変、戻り値 `0`）。
  - `1 BOOT(seed, deadline_us, global_wcet_cap)`：全状態初期化、ベースライン 3 サブシステム予約、決定論ブートダイジェスト（`8b21f2c7eb98af11`）返却。
  - `2 OBSERVE_TICK(regime_hint, forced_sub, auto_opt)`：`Mem[131072..]` の 16 個の `u64` テレメトリを読み、ボトルネック特定・全体 WCET 予算配分・マクロ戦略評価・System 2 エスカレーション判定・次回再合成対象の決定を行う（戻り値：`1` = 候補合成を要求、`0` = 安定維持）。
  - `3 AUTHOR(sub_override, alg_override, fault_kind)`：対象ミクロ書き換え器を起動して `Mem[0..65536)` へ正規 `.jots` ソースを出力（`fault_kind = 1..5` で自己監査用不良注入も可能）。戻り値 = ソースバイト長。
  - `4 VERDICT(gate, measured_us, wcet_cycles)`：5 段階 Zero-Trust 関門の結果を受理。`gate == 0` かつ実測改善／レジーム更新ならアクティブ昇格＋3×8 アーカイブ登録＋UCB1 更新、拒否時はロールバック維持＋構造自己修復予約。戻り値：`1` = ホットスワップ承認、`0` = 却下／待機。
  - `5 SET_POLICY(macro_strat_override, global_wcet_cap, deadline_us)`：マクロ戦略（`0..3` または `4=UCB1 自動`）および全体制約をリアルタイム更新。
  - `6 TAMPER(wasm_bytes_len)`：`Mem[131072..]` の Wasm コードセクション 1 ビットを意図的に反転し、`JOT-WASM-CERT/1` の即時遮断を実証。
  - `7 RECALL(sub, regime)`：3×8 レジームアーカイブから指定エリートを即座に再合成予約。

---

## 4. 検証ゲート（Suite 61 ＋ `review_phase_4_13`）

`tests/jot_adversarial_tests.cpp` に Suite 61 および `review_phase_4_13` を追加し、Dual-OS（Windows MSVC `/W4 /WX` ＋ Linux GCC 13 `-Wall -Wextra -Werror`）で以下を全検証：
1. **純 `.jots` 多段検証 ＆ クロス OS SHA-256**：`os/jot_os_opt.jots` が `jotverify`・`jotc`（`JOT-S1-CERT/1`）・`jotc_wasm`（`JOT-WASM-CERT/1 --caps 0 --zero-alloc`）すべてを通過し、Win/Linux で `jot_os_opt.wasm` がバイト完全一致。
2. **全 17 種ミクロ構造の全段認証 ＆ 100% ビット完全一致**：`sched` 5 種・`ipc` 6 種・`compute` 6 種の全 17 種合成 `.jots` が `jotverify.wasm` → `jotc_wasm.wasm` → `JOT-WASM-CERT/1` を全件通過し、複数ワークロード（通常・疎・密・高拒否・飢餓圧力）でリファレンスと 100% ビット一致。
3. **マクロ統括 × ミクロ自律書き換え閉ループ実測**：ワークロードレジーム遷移（`ipc_burst` → `reject_storm` → `sparse_stream` → `dense_burst` → `sched_storm` → `ipc_burst` 再訪）において、マクロ統括がボトルネックへ予算と注意を動的に移し、全体 WCET 予算制約 `sum <= global_wcet_cap` を常に守り、**ベースライン比で実測レイテンシ短縮を達成**し、再訪レジームでアーカイブ即リコールが動作することを確認。
4. **5 種不良注入のゼロトラスト即時拒否**：`1=semantic_drift`（Equivalence Oracle 拒否）、`2=wcet_over_budget`（`JOT-WASM-CERT/1 --wcet` 拒否）、`3=oob_bounds`（`jotverify.wasm` 拒否）、`4=cap_escape`（`JOT-WASM-CERT/1 --caps 0` 拒否）、`5=wasm_tamper`（`JOT-WASM-CERT/1` ハッシュ不一致拒否）の 5/5 を無停止拒否＆現行カーネル維持。
5. **System 2 エスカレーション発火実証**：意図的に不可能なデッドラインを与えた際に停滞検出し `escalation_active == 1` が発火することを確認。
6. **実ブラウザ（Headless Edge）検証**：Self-Optimizing OS Core タブ起動・0 console errors・0 dropped frames・実ライブ書き換え＆ホットスワップ動作。
7. **全回帰ゲート**：Dual-OS 61/61 スイート＋`--review`＋`bootstrap_stage1`＋`bootstrap_pure`＋`build_os_web`＋`check_hygiene.ps1` 全 PASS、`src/`・`stage1/` 無変更。
