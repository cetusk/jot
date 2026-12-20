# Phase 4.5 実装仕様：リアルタイム・ゲーム／物理エンジン基盤 ＋ AI 開発体験・最適化強化

## 目的
Phase 4.1（ハードリアルタイム WCET／ゼロアロケ）・4.2/4.2.5（GPU PTX 合成）・4.3/4.4（数学・構造体・並列・I/O）・4.4.5（総合ハードニング）を統合し、**ゼロ libc・ゼロヒープ・決定論的マルチコア＆CPU/GPU 協調のリアルタイム 3D 物理／SoA ECS エンジン基盤**を純粋 `.jots` で完成させる。あわせて、競合（Anthropic `rattle`）との比較から抽出した高 ROI 改善 3 点（**`AGENTS.md`＋`skills/jot/SKILL.md`**、**`@fn` 関数跨ぎインライニング**、**`jot verify --only <fn>`**）を同時に統合する。

---

## 1. AI ネイティブ開発体験 ＆ 局所検証（Rattle 比較からの直接改善）

### 1.1 リポジトリ同梱 Agent Skill（完了・本コミットで導入）
- ルートに `AGENTS.md`、エージェントスキルとして `skills/jot/SKILL.md` を配置。
- 構文ルール・契約テンプレート・よくある TCB/ハイブリッド拒否と修復手順・Dual-OS ゲート手順を簡潔に集約し、AI エージェントが初回から検証通過コードを書けるようにする。

### 1.2 `jot verify <file.jots> --only <fn>`（Stage 0 ＋ Stage 1）
- **Stage 0 CLI (`src/jot_main.cpp`)**：
  - `jot verify <file.jots> --only <name> [--json] [--no-cache]` を追加。
  - `<name>` は `@fn` 名またはエントリ `@unit` 名（`entry` / ユニット名）に一致させる（完全一致優先、見つからなければ prefix 一致候補が 1 件なら選択、0 件または曖昧なら終了コード `2` で明確なエラーを出力）。
  - **挙動**：
    1. `@import` 解決 → `parse_jots` → `verify_ir` → コンパイル → `certify_unit`（Minimal TCB `JOT-CERT/6`）を実行。
    2. 対象関数スパン（`FunctionSpan`）の命令数・フレームバイト数・ローカル領域・最悪スタック深さ/バイト数・対象関数に関連する診断（`diagnostics`）および IR 契約義務（`proof.stack_bound`, `proof.terminates`, `proof.affine_bounds`, `proof.wcet_cycles`, `proof.zero_alloc`）のみを構造化出力する。
    3. 全モジュールに対する重たいクロス関数ハイブリッド検証（Tier 1/2/3 の非対象関数）をスキップし、高速な単一関数フィードバックループを実現する（対象関数に不備があれば終了コード `2`、通過すれば `0`）。
    4. `--json` 時は `"schema": "jot.verify.only/1"` で `file`, `unit`, `target`, `matched_span`, `verdict`, `inst_count`, `frame_bytes`, `local_bytes`, `stack_bound`, `worst_stack_bytes`, `wcet_cycles`, `diagnostics` を出力。
- **Stage 1 CLI (`stage1/jotc.jots`)**：
  - `jotc <file.jots> --verify --only <name>`（任意で末尾に `--diag` 併用可）をサポート。
  - 対象関数スパンのみを `JOT-S1-CERT/1` 検証して結果行（`VERIFIED <unit>::<name> (<insts> insts, stack <S> B)` またはエラー）を出力し、存在しない関数名は非ゼロ終了。

---

## 2. `@fn` 関数跨ぎインライニング（Stage 0 ＆ Stage 1 共通・TCB 非肥大化）

### 2.1 設計方針（Zero-Trust 維持）
- 独立 TCB（`JOT-CERT/6`, `JOT-S1-CERT/1`）や `JOT-HYBRID/8` には一切の新しい信頼前提を足さない。
- IR / SSA 低下前の **純粋な構文木／IR 変換パス**（Stage 0 `src/jot_wave_compiler.hpp`・Stage 1 `stage1/parser.jots` / `codegen_x64.jots`）として、安全条件を満たす小型葉関数（leaf `@fn`）の `call.direct` を呼び出し側へインライン展開する。
- インライン展開後の機械語はそのまま既存の Minimal TCB・ハイブリッド検証器に通るため、**万が一変換ミスがあれば TCB が即拒否する（Rattle の translation validation と同等のゼロトラスト安全性）**。

### 2.2 インライン適格条件（厳格・決定論的）
以下のすべてを満たす `@fn` のみをインライン候補とする：
1. **葉関数（Leaf）**：本体に `call.direct` を含まない。
2. **並列ワーカー非対象**：ユニット内のどの `cap.parallel_for(worker, ...)` にもワーカーとして指定されていない（ワーカーテーブルの `FunctionSpan` エントリを維持するため）。
3. **純粋計算のみ**：`cap.*` 命令、`local.buf`、`store.vec_nt`、`fence.store`、`wave.while`、`wave.switch` を含まない。
4. **小型サイズ制限**：本体文数 `<= 24` ステートメント（ネストブロック含む）かつ引数 `<= 8`（`region` / スカラ型のみ；ベクトル引数は展開コスト・レジスタ圧迫回避のため除外可）。
5. **単一出口**：本体末尾に `wave.return(...)` または `wave.return_void` を 1 つだけ持ち、早期リターンを含まない（`wave.if/else` の値合流 `-> (%v:T)` は可）。
6. **呼び出し側膨張ガード**：
   - ループを持つ `@fn` は、すでにループ内にある `call.direct` へは展開しない。
   - 1 呼び出し側あたりの総展開回数上限（例：最大 32 回）および呼び出し側総文数上限（例：展開後 `<= 512` 文）を超えたら以降の展開を打ち切る。
   - すべての展開済み `@fn` であっても、既存テストの `FunctionSpan` 整合性を壊さないため、`@module` に定義された `@fn` 本体コード自体は消去せず（または未参照時のみ維持方針を統一 — **重要**：`derive_module_spans` と `certify_unit` は `1 + ct.fns.size()` 個の `FunctionSpan` を期待するため、**`@fn` 定義はそのまま出力してスパン数を不変に保ち、`call.direct` 呼び出し点だけをインライン展開する**！これにより既存の全 46 スイート・`JOT-CERT/6`・`JOT-S1-CERT/1`・`jotc` 自身の不動点契約が 100% 破壊されない）。
   - **重要**：インライン展開によって呼び出し側のループ構造・`proof.affine_bounds`・`proof.terminates`・`proof.wcet_cycles`・レジスタ圧迫（YMM 0 スピル保証のカーネル等）が壊れないこと。`--no-inline` は不要だが、Stage 1 の Peak RSS が **`fft_radix4_f32 <= 768 KiB`**・**自己コンパイル `<= 1,800 KiB`** に収まるよう固定バッファ内で展開する。

### 2.3 効果検証要件
- `lib/ecs.jots` / `lib/spatial.jots` / `lib/math.jots` の小型葉ヘルパー（例：`ecs_make_handle`, `ecs_handle_index`, `spatial_cell_id`, `clamp_f32` 等）を呼び出す `@unit` において、エントリ関数内の `call rel32`（`0xE8`）が実際に消去（0 回または期待回数減少）され、かつ計算結果が非展開時とビット完全一致することを Suite 47 で検証する。

---

## 3. 常駐マルチコア並列ワーカープール（`cap.parallel_for` 低遅延化）

### 3.1 課題
Phase 4.4 の `cap.parallel_for` は呼び出しごとに OS スレッドを新規生成・破棄しているため（100–300 µs/回）、60–1,000 Hz のリアルタイム物理フレームループで毎フレーム並列ディスパッチするとスレッド生成コストが支配的になる。

### 3.2 設計（Host `jot run` ＋ スタンドアロン零 libc `pe-exe` / `elf-exe` 両対応）
- **API 互換性**：言語構文 `cap.parallel_for(worker, count, threads, In, Out, extra)`・境界検証・`parallel.race_write` 静的検査・パーティション分割 `[begin, end)`・戻り値（各ワーカー戻り値の wrapping 64-bit 和）は **100% 後方互換・ビット完全一致**。
- **Host 側（`src/jot_cap_io.hpp`）**：
  - `CapContext` 内に遅延初期化される常駐スレッドプール（`ParallelPool`）を保持（最大 `kMaxParallelThreads - 1` = 63 ワーカー、要求された `threads - 1` まで遅延起動）。
  - 世代カウンタ `gen_`（`std::atomic<uint64_t>`）＋ 完了カウンタ `done_` ＋ 短時間スピン（例：2,000 回 `_mm_pause()`）後の条件変数/futex 待機で、連続フレーム実行時に **スレッド生成 0 回** で即座に起床。
  - `CapContext` デストラクタで全ワーカースレッドを確実に `join()`（スレッドリーク 0）。
- **スタンドアロン zero-libc 実行ファイル（`src/jot_aot_exe_runtime.hpp` ＋ Stage 1 `stage1/runtime_x64.jots` / `stage1/emit_exe.jots`）**：
  - ランタイム状態領域に常駐プール記述子（`pool_spawned`, `pool_gen`, `pool_done`, `pool_shutdown`, 共有ジョブ記述子 `worker_fn/count/threads/in/out/extra`、および各ワーカーの専用 64 KiB スタックとハンドル/futex 語）を配置。
  - 初回 `cap.parallel_for` で未起動分（`pool_spawned .. T-1`）のみスレッドを生成し、以降は世代番号 `pool_gen` のインクリメントで全ワーカーを起床・`pool_done` 完了待ち（スピン＋待機）する：
    - **Linux ELF64**：生 `clone` で一度だけ起動し、待機・起床は `futex(FUTEX_WAIT_PRIVATE=128 / FUTEX_WAKE_PRIVATE=129)`（syscall 202）を使用。`_start` 終了前（`exit_group` syscall 231 で全スレッド一括終了、または shutdown フラグで明示終了）。
    - **Windows PE32+**：**`kernel32.dll` 最小 IAT のみ維持**（`WaitOnAddress` の別 DLL は使わない！）。`CreateEventA`（manual-reset または auto-reset）＋ `SetEvent` / `ResetEvent` / `WaitForSingleObject`、または短スピン＋`SwitchToThread` / イベント待機で低遅延起床・`ExitProcess` 終了。
    - **Stage 0 / Stage 1 原子同期**：Phase 4.4.5B で確立した `DISPATCH_EXT_*` バイトパリティを維持する（`jot bench` `phase_s3` パリティ通過）。
- **性能目標**：
  - 連続 200 フレームの `cap.parallel_for(..., count=4096, threads=4)` で、2 回目以降の平均ディスパッチオーバーヘッドを **< 25 µs**（Phase 4.4 の都度生成比 **5× 以上高速化**）、かつ Windows / Linux 双方でプロセス終了時にハング・リーク 0。

---

## 4. 純粋 `.jots` リアルタイム SoA ECS ＆ 空間ハッシュ標準ライブラリ

### 4.1 `lib/ecs.jots`（ゼロヒープ・世代付きハンドル SoA ECS）
- 動的メモリ確保ゼロ（呼び出し側リージョンまたは固定アリーナ上で完結）。
- **ハンドル形式（`u64` パック）**：下位 32 bit = `entity_id`（sparse スロット）、上位 32 bit = `generation`（1 開始、0 は無効ハンドル `0`）。
- **提供 `@fn` API**（小型関数は §2 インライナで 0 オーバーヘッド展開）：
  - `ecs_make_handle(id:u64, gen:u64) -> u64`
  - `ecs_handle_id(h:u64) -> u64`
  - `ecs_handle_gen(h:u64) -> u64`
  - `ecs_init(Meta:region_mut<u64, 4>, SparseToDense:region_mut<u64, Cap>, DenseToSparse:region_mut<u64, Cap>, Gen:region_mut<u64, Cap>, FreeList:region_mut<u64, Cap>, cap:u64) -> u64`
    - `Meta[0] = count`（生存数）, `Meta[1] = free_top`, `Meta[2] = cap`, `Meta[3] = next_id`
  - `ecs_count(Meta:region<u64, 4>) -> u64`
  - `ecs_alive(Meta:region<u64, 4>, SparseToDense:region<u64, Cap>, Gen:region<u64, Cap>, h:u64) -> u64`（`1` or `0`）
  - `ecs_dense_slot(Meta:region<u64, 4>, SparseToDense:region<u64, Cap>, Gen:region<u64, Cap>, h:u64) -> u64`（無効時は `UINT64_MAX`）
  - `ecs_spawn(Meta, SparseToDense, DenseToSparse, Gen, FreeList, cap) -> u64`（O(1)、満杯時は `0`）
  - `ecs_despawn(Meta, SparseToDense, DenseToSparse, Gen, FreeList, cap, h) -> u64`（O(1) swap-remove、入れ替わった旧末尾 dense スロット番号を返却して呼び出し側が SoA コンポーネント配列を O(1) swap できるようにする；無効ハンドル時は `UINT64_MAX`）

### 4.2 `lib/spatial.jots`（決定論的 O(N) 3D Uniform Grid 広域衝突検出）
- 3D 空間 `[0, GridDim)` ³（例：`16×16×16 = 4096` セル、または任意 `G` セル：`cell_id = (cz * G + cy) * G + cx`）の決定的 Counting-Sort CSR 空間グリッドを構築：
  - `spatial_clamp_coord(v:f32, inv_cell:f32, g:u64) -> u64`
  - `spatial_cell_id(px:f32, py:f32, pz:f32, inv_cell:f32, g:u64) -> u64`
  - `spatial_build_grid(N:u64, PosX:region<f32, N>, PosY:region<f32, N>, PosZ:region<f32, N>, CellCounts:region_mut<u64, Cells>, CellOffsets:region_mut<u64, CellsPlus1>, CellBodies:region_mut<u64, N>, BodyCell:region_mut<u64, N>, inv_cell:f32, g:u64) -> u64`
    - 1 パス目：各ボディの `cell_id` を計算し `CellCounts` をカウント。
    - 2 パス目：排他プレフィックス和で `CellOffsets[0..Cells]` を構築。
    - 3 パス目：`0..N` の昇順で `CellBodies` へ格納（常に決定論的昇順）。
    - 全ループに `proof.terminates` / `proof.affine_bounds` 付き、0 B ヒープ。

---

## 5. 決定論的 3D 物理カーネル ＆ CPU＋GPU 協調パイプライン

### 5.1 CPU ハードリアルタイム 3D 物理カーネル：`kernels/ecs_physics_step_f32.jots`
- **契約**：
  - `@cap.grant(none)`、`req proof.zero_alloc()`、`req proof.wcet_cycles(...)`、`req proof.size(N <= 16384)`。
  - Stage 0（`JOT-CERT/6` + `JOT-HYBRID/8`）、Stage 1（`JOT-S1-CERT/1` + WCET）、ARM64（`JOT-ARM64-CERT/2` + WCET）の **全 3 系統で認証通過**！
- **計算内容（2 フェーズ、完全決定論的）**：
  1. **AVX2 8-wide SoA Symplectic Euler 積分＋バウンディングボックス反発**（`PosX/Y/Z`, `VelX/Y/Z` の 8 並列 AVX2、YMM スピル 0）：重力・減衰・`dt` 積分・床/壁クランプ＆反発係数 `e`。
  2. **決定的 Uniform Grid 3×3×3 近傍 球体-球体 弾性衝突解決**（入力スナップショット `PosX/Y/Z` 読み取り→出力速度/位置補正または決定的ジャコビ型反発）：
     - 入力 `Pos`/`Vel` から各ボディ `i` の近傍セル（最大 27 セル）に属するボディ `j != i` を走査し、距離 $d < 2R$ かつ接近中のペアに弾性インパルスを適用（ジャコビ二重バッファまたは不変入力参照により **並列実行でも完全に順序非依存・ビット一致**）。
     - 静的 WCET 有界化のため、1 セル当たり最大探索上限（例：セル当たり上位 16 ボディまで）を明示的にループ上限化し、`proof.terminates` と `proof.wcet_cycles` を厳密証明可能にする。

### 5.2 GPU PTX 認証済み 3D 物理・衝突カーネル：`kernels/gpu_physics_broadphase_f32.jots`
- **契約**：
  - `@silicon[nvidia.ptx_sm75]`、`gpu.block(128, 1, 1)`、`gpu.grid(ceil_div(N, 128), 1, 1)`、`req proof.zero_alloc()`、`req proof.wcet_cycles(...)`、`req proof.size(N <= 65536)`。
  - `JOT-PTX-CERT/1` 認証（バリア一様性・32 バンク衝突フリー `bank_way == 1`・シェアードメモリ境界・レジスタ予算）。
- **計算内容**：
  - シェアードメモリタイル（`gpu.shared(TileX, f32, 128)`, `TileY`, `TileZ`）を使い、全 128 スレッドで協調ロード→`gpu.barrier()`→球体間近接反発・衝突インパルス積算→`gpu.barrier()`→Symplectic Euler 積分＋境界反射を 1 カーネルで実行（ジャコビ型二重バッファ `PosIn → PosOut`, `VelIn → VelOut` により完全決定論的）。
  - CTA/ワープエミュレータと実機 CUDA（RTX 3070 Ti / Tesla T4）でビット完全一致（または `1e-5` 以内 FMA 許容確認）および **`GpuRtBridge` (`RtTripleBuffer`)** 経由の CPU↔GPU 協調リアルタイム・フレームループ（`src/jot_cuda_runtime.hpp`）で動作実証。

### 5.3 ゼロ libc リアルタイム物理シミュレータアプリ：`examples/app_realtime_physics_sim.jots`
- **機能**：
  - `@cap.grant(args, stdio, clock, parallel)`、`@import "lib/ecs.jots"`, `"lib/spatial.jots"`, `"lib/prng.jots"`, `"lib/strconv.jots"`。
  - 引数：`app_realtime_physics_sim [bodies=1024] [frames=60] [threads=4]`（不正引数は usage を出力して終了コード `1`）。
  - **ECS ライフサイクル実証**：初期 `N` 体を `ecs_spawn` で生成し、フレーム途中で一部を `ecs_despawn`（O(1) swap-remove）＆新規 `ecs_spawn`（世代インクリメント検証）。
  - **並列 3D 物理ステップ**：毎フレームで `spatial_build_grid` → 常駐プール `cap.parallel_for` によるマルチコア 3D 衝突応答＆積分を実行。
  - **出力**：最終状態の全座標・速度バイト列の FNV-1a 64-bit ハッシュ（`digest=0x...`）、総フレーム数、平均フレーム時間（`us/frame`）、アクティブエンティティ数。
  - **厳密不変条件**：`threads = 1, 2, 4, 8` すべてで **`digest` が 64-bit 完全一致**、かつ Stage 0 ビルドと Stage 1 `jotc3` ビルドでバイナリ動作・`digest` が完全一致！

---

## 6. 完了ゲート（Phase 4.5 承認基準）
1. **Windows MSVC（`/W4 /WX`）＆ WSL Linux GCC 13.3（`-Wall -Wextra -Werror`）**：ともに **警告 0**。
2. **敵対的テスト（Suite 47 `test_phase_4_5` + `review_phase_4_5` 追加）**：
   - 全 **47/47 スイート PASS**、全 `--review` チェック **0 failed**（Dual-OS）。
   - `jot verify --only <fn>`（正常・prefix・エラー・JSON・Stage 1 `--verify --only`）検証。
   - `@fn` インライニングで `call` 命令削減＋ビット一致＋並列ワーカー非展開の検証。
   - 常駐 `cap.parallel_for` プール：200 連続フレームでのディスパッチ遅延確認・決定論的結果一致・スレッド/ハンドルリーク 0。
   - `lib/ecs.jots`（spawn/despawn/generation/swap-remove/満杯）・`lib/spatial.jots`（grid 構築・境界・決定論）・`kernels/ecs_physics_step_f32.jots`（Stage 0 / Stage 1 / ARM64 / WCET）・`kernels/gpu_physics_broadphase_f32.jots`（`JOT-PTX-CERT/1`・エミュレータ・RTX 3070 Ti 実機・`GpuRtBridge`）・`examples/app_realtime_physics_sim.jots`（Stage 0/1・`T=1,2,4` ビット一致）。
3. **Stage 1 不動点 ＆ Peak RSS ゲート**：
   - `SHA-256(jotc2) == SHA-256(jotc3)` クロス OS 完全一致、`scripts/bootstrap_stage1.sh`/`.ps1` に Phase 4.5 カーネル＆アプリ追加。
   - Linux Peak RSS：`fft_radix4_f32 <= 768 KiB`、自己コンパイル `<= 1,800 KiB`。
4. **ハイジーン**：`bin/`・`.jot-cache` 未混入、`scripts/check_hygiene.ps1` PASS、残留プロセス 0。
