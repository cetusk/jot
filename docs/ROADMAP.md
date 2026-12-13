# jot 開発ロードマップ（v0.4）

いきなり巨大な基盤を横並びに作る「水平展開の罠」を避け、**まずは1つの極小縦貫スライス（Milestone 0.1）を実機上で動かし、C / C++ / Fortran に対する実測サイクル比較を最短で立ち上げたうえで**、段階的に検証器・超最適化・マルチコア・異種ISA・そして**汎用システムプログラミング言語としての基礎（Phase 2.1〜2.5）**を入念に固めてから応用領域へ進みます。

- **Stage 0 実装言語**：中間生成物の肥大化を防ぎつつ低レベル制御・監査性を最大化する **ミニマル C++23**（外部依存最小、LLVM/GCCコード生成は一切不使用の完全自前バックエンド）。
- **開発体制**：[AI_WORKFLOW.md](AI_WORKFLOW.md) に基づく **Gemini 4 Neon（窓口統括）× Gemini 4 Carbon（調査）× Claude Opus 5.5（実装）× GPT-6.3 Astra（テスト・最適化・クロスレビュー）** の異種クロス検証体制。

---

## Milestone 0.1：極小縦貫スライス（完了）
- 最小サブセット `.jots` パーサ＆双射 `.jotb` グラフ、Minimal TCB、自前 x86-64 AVX2 エンコーダ、Windows Ring-3 安全ランナー（`VirtualLock`・P-core 固定・`RDTSCP`）、`dot_f32` / `filter_gt_f32` ベンチマーク確立

---

## Phase 1 & 1.2：ハイブリッド検証核・汎用 `@wave` コンパイラ・`6×16` GEMM・シリコン自動プローブ（完了）
- ゼロ依存 3 段階ハイブリッド形式証明スタック（Higham 代数誤差＋自前 CDCL SAT/AIG ビット精密 SMT＋帰納的ループ検証）＋ 64 MiB LRU Merkle 証明キャッシュ
- テンプレート非依存 `@wave` SSA コンパイラ（DSATUR レジスタ割当・0 スピル）、封印済み疎行列 `SealedCsrMatrix`（`index<R>` ゼロ境界チェック `vgatherdps` SpMV）
- 検証済み構造化フレーム `abi.spill_frame`、`6×16` レジスタタイリング `gemm_f32`（単一 P-core で理論 FMA ピーク 95%+）、Ring-3 ライブシリコン自動プローバ、ポート制約超最適化器

---

## Phase 2.0：マルチコア空間トポロジ・AOT NT・ARM64 NEON・Human-View Projector（完了）
- 物理 P-core 専用ワーカープール、ロックフリーキャッシュライン所有権チャネル、`proof.no_race` 非競合証明、$dI/dt$ ソフトランプ波形（8 P-core で GEMM 748 GFLOP/s・SpMV 11.5×）
- `vmovntps`＋`sfence` TCB 検証と AOT マルチバージョニング
- 完全自前 ARM64 (AArch64 NEON) バックエンド＋独立 ARM64 Minimal TCB＋エミュレータ（6 ユニット同一 L0/L1/L2 IR クロス ISA 再合成）
- 片方向 Human-View Projector（`jot view`：C++23 監査擬似コード・レジスタ生存区間・実行ポート負荷率・出自マップ・クロス ISA 比較）

---

## Phase 2.1〜2.5：汎用システムプログラミング言語基盤（入念な土台造り）
C / C++ / Rust と同等の表現力・実用性を、UB・スタック破壊・中間生成物肥大化なしで成立させるための 5 段階基礎工事です。

- **Phase 2.1：完全な型システム・全基本演算・複合型（`@type struct` / `enum`）・汎用 FFI ゲート**
  - スカラ全型（`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`）＋ SIMD（`v<4,f64>`, `v<8,i32/u32>`）＋ 明示キャスト・ビット演算・乗除算・`sqrt`・`fdiv`
  - 明示レイアウト `@type struct`・タグ付き直和型 `@type enum`（`Option`/`Result` 相当）・任意型スライス `region<T, N>`（UTF-8/バイト列 `region<u8, N>` 含む）
  - 任意の `@wave` ユニットを型安全に実行できる汎用 FFI ゲート `ffi_call_wave_generic`
- **Phase 2.2：汎用制御フロー・汎用 `@wave` 自動スピル・複数関数モジュール（`@module`）**
  - `@wave` SSA への `wave.if/else`、`wave.switch`、`wave.while` / `wave.state_graph` 導入
  - 汎用 `@wave` レジスタ割当器からの `abi.spill_frame`＋ローカルスクラッチ自動合成（テンプレート依存からの脱却）
  - 静的コールグラフ検証付き直接関数呼び出し（`@module` + `call.direct`：スタック上限の静的証明付き）
- **Phase 2.3：動的メモリ安全（`arena.reserve_va`）と標準データ構造ライブラリ**
  - スコープ所有アリーナ・スラブ領域と借用/非重複証明
  - `jot` 自身で実装・検証された標準コンテナ群（`Vec<T>`, `Str`, `HashMap<K,V>`, `RingBuf<T>`, ソート・グラフ）
- **Phase 2.4：Capability 制御付き I/O（`@cap.grant(...)`）と独立ウォッチドッグ**
  - 計算ユニットの `@cap.grant(none)` 純粋性を保ちつつ、エントリユニットへ最小権限の `stdio` / `fs` / `clock` / CLI 引数窓口を提供（生 `syscall` 永久禁止）
  - 収束反復・長時間実行を監視・安全停止する独立 Supervisory Watchdog
- **Phase 2.5：スタンドアロン AOT 出力（`jot build`）と ARM64 汎用コンパイラ統合**
  - 外部リンカ／LLVM 不要の完全自前 PE/COFF（`.exe` / `.dll` / `.obj`）＋ ELF エミッタおよび C/Rust FFI ヘッダ自動生成
  - ARM64 バックエンドを完全汎用 `@wave` SSA コンパイラへ拡張し、任意の `jot` プログラムを x86-64 / ARM64 両対応に

---

## Phase 3：数値計算・科学技術計算・AIカーネル先鋭化 ＆ Stage 1 セルフホスティング評価
- 密・疎テンソル代数、線形代数（BLAS/LAPACK超え）、FFT、物理微分方程式ソルバ、出力専用 NT ストリーム（Triad）の AI 自動合成ライブラリ構築
- AI 推論・学習カーネル（INT8/FP16 量子化 GEMM・融合 FlashAttention 等）の極限合成
- Stage 1（`jot` による `jot` コンパイラ自身のセルフホスティング）の評価・着手

---

## Phase 4：リアルタイム／ゲームエンジン基盤と GPU・RISC-V への拡張
- **ハードリアルタイム＆ゲームエンジン基盤**：ジッターゼロ決定論的フレームパイプライン、大規模 ECS／物理シミュレーション空間トポロジ合成
- **次世代シリコンターゲット拡張**：GPU（ワープ/シェアードメモリ直接スケジュール合成）、RISC-V（RVV 標準ベクトル拡張・カスタム命令）
