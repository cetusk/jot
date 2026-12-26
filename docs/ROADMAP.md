# jot 開発ロードマップ（v0.6）

いきなり巨大な基盤を横並びに作る「水平展開の罠」を避け、**まずは1つの極小縦貫スライス（Milestone 0.1）を実機上で動かし、C / C++ / Fortran に対する実測サイクル比較を最短で立ち上げたうえで**、段階的に検証器・超最適化・マルチコア・異種ISA・そして**汎用システムプログラミング言語としての基礎（Phase 2.1〜2.5）**を入念に固めてから応用領域へ進みます。

- **Stage 0 実装言語**：中間生成物の肥大化を防ぎつつ低レベル制御・監査性を最大化する **ミニマル C++23**（外部依存最小、LLVM/GCCコード生成は一切不使用の完全自前バックエンド）。
- **開発体制**：[AI_WORKFLOW.md](AI_WORKFLOW.md) に基づく **Gemini 4 Neon（窓口統括）× Gemini 4 Carbon（調査）× Claude Opus 5.6（実装）× GPT-6.3 Astra（テスト・最適化・クロスレビュー）** の異種クロス検証体制。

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

## Phase 2.1〜2.5：汎用システムプログラミング言語基盤（完了）
C / C++ / Rust と同等の表現力・実用性を、UB・スタック破壊・中間生成物肥大化なしで成立させるための 5 段階基礎工事です。全 28 ユニットが Minimal TCB（`JOT-CERT/6`）＋ 3 段階ハイブリッド検証（`JOT-HYBRID/8`）を通過し、`jot_tests --review` 28/28 スイート・323/323 レビュー検査を Windows MSVC / Linux GCC 13 の両方で満たしています。

- **Phase 2.1：型システム・複合型・汎用 FFI ゲート（完了）** — [PHASE_2_1_SPEC.md](PHASE_2_1_SPEC.md)
  - スカラ全型（`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`）＋ SIMD（`v<4,f64>`, `v<8,i32/u32>`）、明示レイアウト `@type struct`・タグ付き直和型 `@type enum`、`region<T, N>`（`region<u8, N>` 含む）
  - IrContract 由来の汎用 FFI ゲート `ffi_call_wave_generic`（`dot_f64` / `norm_l2_f64` / `vec3_scale_aos` / `fnv1a_hash_u8` / `result_sum_enum`）
- **Phase 2.2：汎用制御フロー・自動スピル・`@module`（完了）** — [PHASE_2_2_SPEC.md](PHASE_2_2_SPEC.md)
  - `wave.if/else`・`wave.switch`・`wave.while`（ハードウェア `max_steps`）・`*div/*rem.checked`、汎用レジスタ割当器からの `abi.spill_frame(auto)` 合成
  - `@module` + `@fn` + `call.direct`（非巡回・深さ・スタック上限を TCB が静的証明）
- **Phase 2.3：アリーナメモリ安全と標準コンテナ（完了）** — [PHASE_2_3_SPEC.md](PHASE_2_3_SPEC.md)
  - `ScopedVaArena` / `ArenaScope`（VA 予約・ガードページ・スコープ巻き戻し）、`arena.reserve_va` / `proof.borrow` / `proof.pow2` / `proof.bounds`
  - `jot` 自身で実装・検証された `stdlib/`：`Vec<u64>`・`Str`（UTF-8 検証＋検索）・`HashMap<u64,u64>`・`RingBuf<u64>`・Shell ソート（`jot_stdlib.hpp` ハンドル）
- **Phase 2.4：Capability 制御付き I/O と独立ウォッチドッグ（完了）** — [PHASE_2_4_SPEC.md](PHASE_2_4_SPEC.md)
  - `@cap.grant(stdio, fs_read, fs_write, clock, args, watchdog)`、封印済み `__jot_cap_gate` 経由のみの I/O（生 `syscall` 永久禁止）、ホスト側 `CapPolicy` サンドボックス＋クォータ
  - `SupervisoryWatchdog`（期限・`ManualCancel`・クォータ）と `jot run`
- **Phase 2.5：スタンドアロン AOT 出力（`jot build`）と ARM64 汎用コンパイラ統合（完了）** — [PHASE_2_5_SPEC.md](PHASE_2_5_SPEC.md)
  - 外部アセンブラ／リンカ／LLVM 不要の自前エミッタ `jot::aot`：PE/COFF（`.dll` / `.obj`）＋ ELF64（`.o` x86-64 / AArch64、`.so`）、`.jotcert` / `.note.jot.cert` 出自レコード、C23 / Rust FFI バインディング生成
  - 汎用 `@wave` SSA → AArch64 NEON コンパイラ＋ AAPCS64 フレーム／コールグラフ対応 ARM64 Minimal TCB（`JOT-ARM64-CERT/2`）：純粋計算 20/20 ユニットが x86-64 ネイティブ実行とエミュレータ上で一致（`jot view --arch both`・`jot bench` の `phase2_5`）

---

## Phase S1〜S5：脱 C++・スタンドアロン実行バイナリ ＆ Stage 1 セルフホスティング（完了）
C++23 製 Stage 0 処理系から脱却し、**`jot` 自身で書かれた独立ネイティブコンパイラ `jotc` による不動点ブートストラップ（`SHA-256(jotc2) == SHA-256(jotc3)`）と自己認証（`JOT-S1-CERT/1`）** を確立しました。全体の詳細結果・実測グラフは **[SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md)** にまとめています。
- **Phase S1（完了）**：スタンドアロン実行バイナリ出力（`jot build --format pe-exe / elf-exe`）— [PHASE_S1_SPEC.md](PHASE_S1_SPEC.md)
  - 外部リンカ・CRT/libc・LLVM ゼロで Windows PE32+ `.exe`（`kernel32.dll` 最小 IAT のみ）および Linux 静的 ELF64 `ET_EXEC`（直 `syscall`・libc ゼロ）を直接生成
  - 検証済み本体コードは `no_syscall` / `no_indirect_branch` を維持し、封印 `__jot_cap_gate` + 極小 `_start`（`arena.reserve_va` 自動確保＋ガードページ）経由で `stdio` / `fs_read` / `fs_write` / `clock` / `args` を安全提供（32/32 スイート・398/398 Windows・397/397 Linux レビューチェック全通過）
- **Phase S2（完了）**：セルフホスト向け言語＆TCB スケール拡張 — [PHASE_S2_SPEC.md](PHASE_S2_SPEC.md)
  - マルチファイル `@import`（決定論的合成・単一 Merkle ルート）、`.rodata` 静的バイトテーブル `@const`（`const.len` / 境界安全 `const.load<T>`）、CLI 向け `cap.args_count`・実行権限付き出力 `cap.fs_write_exec`、`jot fmt`、`kMaxFunctionSpans` 上限引き上げ（64 → 512）（33/33 スイート・475/475 Windows・475/475 Linux レビューチェック全通過）
- **Phase S3（完了）**：純粋 `.jots` 製 Stage 1 コンパイラ `jotc` ＆ 3 段不動点ブートストラップ — [PHASE_S3_SPEC.md](PHASE_S3_SPEC.md)
  - `stage1/`（全 9 モジュール・125 `@fn` の純粋 `.jots` コンパイラ）が Stage 0 検証（`JOT-CERT/6` + `JOT-HYBRID/8`）を通過し、`jot0 → jotc1 → jotc2 → jotc3` で **`SHA-256(jotc2) == SHA-256(jotc3)`** および Windows / Linux 間のクロス OS ビット完全一致を達成（34/34 スイート・563/563 Windows・563/563 Linux レビューチェック全通過）
- **Phase S4（完了）**：`jotc` への最適化・AVX2 移植 ＆ **真のセルフホスト対決ベンチマーク（Colab Xeon 上で `jotc2` vs GCC 13 / Clang 18 / Rust 1.75）** — [PHASE_S4_SPEC.md](PHASE_S4_SPEC.md)
  - **S4A（完了）**：`stage1/jotc`（386 `@fn`・純粋 `.jots`）に GPR/YMM グラフ彩色・LICM・`cmov`・`unroll(U)`・AVX2 4 並列 FMA・32B バイト SIMD・`dll`/`elf-so` 出力を統合（35/35 スイート・635/635 チェック全通過、`SHA-256(jotc2) == SHA-256(jotc3)` クロス OS 一致）
  - **S4B（完了）**：Colab Xeon 上で純粋 `.jots` 製 `jotc2 → jotc3` のライブ不動点実証後、`jotc3` 出力 12 `.so` を GCC 13.3 / Clang 18.1 / Rust 1.75 と実測比較（ビルド 28 ms＝Clang 7.8× / GCC 10.3× / Rust 33.5×；`norm_l2_f64`・`binary_search_u64`・`str_utf8_search` ASCII 最速、`dot_f64`/`dot_f32` で Clang `-ffast-math` と互角）
- **Phase S5（完了）**：自己ホスト Minimal TCB 検証器（`JOT-S1-CERT/1`）＆ コード生成基盤の底上げ — [PHASE_S5_SPEC.md](PHASE_S5_SPEC.md)
  - **S5A（完了）**：独立マシン語検証器（ハザード遮断・検査付き除算・フレーム＆非揮発レジスタ・`vzeroupper`・CFI＆全関数非巡回コールグラフ深さ/スタック上限・Capability ゲート隔離・SHA-256 証明書 `JOT-S1-CERT/1`）と `jotc <file> --verify` を純粋 `.jots`（459 `@fn`）に完全統合し、`jotc2` による完全脱 C++ の自己認証（44,047 命令・深さ 14・スタック 1,256 B）を達成
  - **S5B（完了）**：`vec_push_filter_u64` ブランチレス条件追記（ガードページ安全・最大 9.0× 高速化）・`axpy_f32` 4× ポインタカーソル展開・`hashmap_u64` / 混在 UTF-8 の `lea+shl` 強度低減＆乗数ホイスティングを統合（36/36 スイート・699/699 Windows・699/699 Linux レビューチェック全通過、クロス OS 不動点＆18 証明書・26 ライブラリ完全一致）

---

## Phase 3：数値計算・科学技術計算・AIカーネル先鋭化（完了）
- **Phase 3.1（完了）**：密線形代数＆非時間的ストリーミング — [PHASE_3_SPEC.md](PHASE_3_SPEC.md)
  - Stage 0 / Stage 1 共通で `store.vec_nt<8>`（`vmovntps`）＋ `fence.store()`（`sfence`）および `JOT-S1-CERT/1` 独立 NT フェンス検証、`vbroadcastss/d [mem]` 融合、15 YMM ゼロスピル割当、`kMaxFunctionSpans = 1024` を統合
  - 100% 純粋 `.jots` 製カーネル 3 種を新規構築：`kernels/gemm_f32.jots`（BLIS ブロック化・パネルパック＋`6×16` レジスタタイリング SGEMM、K ループ 0 スピル・単一コア 144 GF/s・**i7-12700K 8 P-core で 829.5 GFLOP/s 新記録！**）、`kernels/gemv_f32.jots`（4 行共有 AVX2 FMA GEMV）、`kernels/triad_nt_f32.jots`（検証済み NT STREAM Triad、EPYC 192 MiB DRAM で 31.9 GB/s #1）
  - Windows MSVC / Linux GCC 13.3 両環境で **37/37 スイート・767/767 レビュー検査全通過（警告 0）**、クロス OS 不動点＆全 3 カーネル＋ARM64 検証完了
- **Phase 3.2（完了）**：疎行列 `vgatherdps` SpMV・Radix-4/2 FFT・2D 熱拡散 PDE ステンシル — [PHASE_3_SPEC.md](PHASE_3_SPEC.md)
  - Stage 1 `jotc` ＋ 独立 TCB `JOT-S1-CERT/1` に `gather<8>`（`vgatherdps` ＋ 厳密 VSIB デコーダ・`dst`/`index`/`mask` `#UD` 衝突遮断）および `hint.prefetch_t0`（Stage 0/1 共通）を統合
  - 100% 純粋 `.jots` 製カーネル 3 種を新規構築：`kernels/spmv_csr_f32.jots`（封印 CSR `vgatherdps` SpMV）、`kernels/fft_radix4_f32.jots`（Split-Complex AVX2 Radix-4/2 1D FFT、$N=4096$ で 39.7 GF/s）、`kernels/stencil_heat2d_f32.jots`（帯状キャッシュブロック 2D 5 点 PDE ステンシル）
  - Windows MSVC / Linux GCC 13.3 両環境で **38/38 スイート・843/843 レビュー検査全通過（警告 0・指摘ゼロ）**、全 6 カーネルのクロス OS 不動点＆ARM64 クロス ISA 一致完了
- **Phase 3.3（完了）**：AI 推論・量子化カーネル — [PHASE_3_SPEC.md](PHASE_3_SPEC.md)
  - Stage 0 / Stage 1 / `JOT-S1-CERT/1` / ARM64 全統一で厳密 INT8 ドット積 `idot.i8x16`（`vpmovsxbw`+`vpmaddwd`+`vpaddd`、全 `i8 ∈ [-128,127]` 飽和ゼロ）、`reduce.max`、検証済み高速指数関数 `fexp.fast`（全 $2^{32}$ `f32` 入力で Stage 0 == Stage 1 ビット一致・相対誤差 `1.78e-7`）を統合
  - 100% 純粋 `.jots` 製 AI カーネル 5 種（全種 YMM スピル 0）：`kernels/q8_gemv_f32.jots`・`kernels/q8_gemm_f32.jots`（69.6 GMAC/s）・`kernels/rmsnorm_f32.jots`・`kernels/softmax_f32.jots`・`kernels/flash_attn_tile_f32.jots`（$O(1)$ 補助メモリオンライン FlashAttention）
  - Windows MSVC / Linux GCC 13.3 両環境で **39/39 スイート・926/926 レビュー検査全通過（警告 0）**、全 11 カーネルのクロス OS 不動点＆ARM64 クロス ISA 一致完了
- **Phase 3.4（完了）**：全 11 HPC・AI カーネルの実測対決 — [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §7〜§8
  - Google Colab AMD EPYC 7B12 上で `jotc2 -> jotc3` ライブ不動点（83 ms）＆全 11 カーネル認証・8 カーネル 21 ms ビルド（Clang 9.2× / GCC 13.2× / Rust 29.0×）を達成。W8A8 Q8 GEMM（Clang 3.2× / GCC 7.4×）・Softmax（PyTorch 2.06× / Rust 7.8×）・RMSNorm（PyTorch 11.5×）・FFT（PyTorch 2.6× / C 2.1×）・SGEMM（64³/256³ で OpenBLAS 超え、i7-12700K 8P で **829.5 GFLOP/s**）を実証
- **Phase 3.5（完了）**：x86-64 極限高速化 ＆ 超省メモリ（Peak RSS）最適化 — [PHASE_3_5_SPEC.md](PHASE_3_5_SPEC.md) / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §9
  - 4 クエリ K/V 再利用 `flash_attn_tile_f32`（EPYC **1.82×**・0 B 追加ヒープ・Clang 2.4〜3.3×）、`unroll(4)`＋`prefetcht0` `gemm_f32`（**i7-12700K 8 P-core で 950.4 GFLOP/s / 1024³ で 937.4 GFLOP/s [+20.5%]**・EPYC `512³` で OpenBLAS の 99.2%）、8 点インレジスタ基底＋タイル反転 `fft_radix4_f32`（EPYC 64K **1.93×**・**FFTW3 の 87.6%**）、適応的 `stencil_heat2d_f32`（**1.40×**）、2× 展開＋プリフェッチ `q8_gemv_f32`（**1.33×・#1 逆転勝利**）、0 スピル `q8_gemm_f32`（#1）、320B `@const` DFA `str_utf8_search`（混在 UTF-8 **~2.1×**・Xeon で Clang/GCC/Rust 全撃破 #1）、ARM64 認証リテラルプールを統合
  - Stage 1 コンパイラ Peak RSS を単体カーネル **384–512 KiB**（GCC/Clang/Rust 比 **107×–356× 省メモリ**）、491 `@fn` 自己コンパイル **1,152 KiB (1.13 MiB)** まで削減。Windows MSVC / Linux GCC 13.3 両環境で **40/40 スイート・992/992 レビュー検査全通過（警告 0）**、クロス OS 不動点完全一致

---

## Phase 4：ハードリアルタイム核 → GPU バックエンド → 実用言語完成（単体アーキ） → リアルタイム物理／ゲーム基盤
マルチアーキ横展開の前に、まずは単体アーキ（x86-64 ＋ GPU）上で **「複雑な科学技術計算と実用アプリケーションを純粋 `.jots` で普通に開発できる」** 言語・標準ライブラリ・OS インターフェースを完成させます。仕様を完全に固めてから Phase 5 でマルチアーキへ展開することで、全バックエンド一斉修正の手戻りをゼロにします。

- **Phase 4.0（完了）**：Stage 1 スケール基盤拡張 — [PHASE_4_1_SPEC.md](PHASE_4_1_SPEC.md) §1
  - Stage 0 `kMaxUnitFunctionSpans` および Stage 1 `stage1/jotc` の関数テーブル・証明書検証器上限を **511 → 2,047 関数**へ拡張（Colab 実測：2,047 関数合成・検証 **61 ms・Peak RSS 1,024 KiB [1.00 MiB]**、単体カーネル **384 KiB**、自己コンパイル **1,152 KiB**）
- **Phase 4.1（完了）**：ハードリアルタイム核（決定論的時間予算・静的 WCET 証明・ゼロジッター実行基盤）— [PHASE_4_1_SPEC.md](PHASE_4_1_SPEC.md) §2〜§5 / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §10
  - 静的サイクル上限契約 `proof.wcet_cycles(N)`・`proof.zero_alloc()`・Stage 0 / Stage 1 独立マシン語 WCET 解析器（超過・非有界ループ・禁止 I/O を両ステージで静的拒否、15,000+ ランダムユニット比較で健全性確認）
  - ゼロアロケーション・サブマイクロ秒決定論フレームペーサ（`src/jot_realtime.hpp`: `RtClock` / `RtFramePacer` / `RtTripleBuffer` / `RtFixedStep`）
  - 純粋 `.jots` ハードリアルタイムカーネル 3 種（全種 8,952 B `.so`・0 YMM スピル・0 B ヒープ・ARM64 一致）：`rt_pid_control_f32`（Colab 2.46 µs **#1**）、`rt_rigid_step_f32`（58.2 µs・Rust 比 1.54×・p99.9 Clang 比 1.71×）、`rt_audio_biquad_f32`（18.8 µs・GCC/Rust 比 1.3×）、4 kHz 1,000 フレーム実測で **デッドライン逸脱 0/1,000・起動ジッター中央値 101 ns**
  - Windows MSVC / Linux GCC 13.3 両環境で **41/41 スイート・1,034/1,034 レビュー検査全通過（警告 0）**、クロス OS 不動点完全一致
- **Phase 4.2（完了）**：GPU バックエンド合成（PTX 直接生成＋独立 GPU Minimal TCB `JOT-PTX-CERT/1`＋ゼロ依存 CUDA Driver API ランタイム）— [PHASE_4_2_SPEC.md](PHASE_4_2_SPEC.md) / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §11
  - ゼロ LLVM・ゼロ CUDA SDK・ゼロ `nvcc` で `.jots` `@wave` から PTX 7.0+ を直接合成（`src/jot_ptx_compiler.hpp`）、独立 TCB（`src/jot_ptx_tcb.hpp`）が **バリア一様性・32 バンク衝突フリー・シェアードメモリ境界・レジスタ型幅・非可約ループ遮断・WCET・起動契約ハッシュ束縛** を静的証明し、決定的 CTA/ワープエミュレータ＋動的 `libcuda.so.1`/`nvcuda.dll` ランタイム＆`GpuRtBridge`（`src/jot_cuda_runtime.hpp`）を提供
  - 純粋 `.jots` GPU カーネル 4 種（`gpu_gemm_f32` / `gpu_flash_attn_f32` / `gpu_rigid_step_f32` / `gpu_reduce_sum_f32`）＋既存 CPU 4 カーネルの自動 `--arch ptx` 下げを実装。Google Colab **NVIDIA Tesla T4（`sm_75`）** 実測で 5 カーネル PTX ビルド **19 ms（`nvcc 13.0` 743 ms 比 39.1× 高速・Peak RSS 13.1× 省メモリ）**、100 万剛体 **139.4 µs（PyTorch 比 4.56×・7,170 FPS）**、自動変換 Triad **257.3 GB/s（`nvcc`・PyTorch 撃破 #1）**、41/41 エミュレータ＆実機ビット完全一致を達成
  - Windows MSVC / Linux GCC 13.3 両環境で **42/42 スイート・1,100/1,100 レビュー検査全通過（警告 0）**、クロス OS PTX バイト完全一致
- **Phase 4.2.5（完了）**：マルチアーキ前段整備（ブロッカー解除・ARM64 完結・GPU レジスタタイリング最適化）— [PHASE_4_2_5_SPEC.md](PHASE_4_2_5_SPEC.md) / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §12
  - Stage 1 `Src`/`Work`/`Out` VA 上限の **1 MiB 拡張**＋旧 511 関数／9 ファイル固定テストピン解除（Colab 実測：不動点 `81be8026…26e3`・単体 Peak RSS **384 KiB [8 ms]**・自己コンパイル **1,024 KiB [140 ms]**）
  - ARM64 スタンドアロン `elf-so` / `elf-exe`（ゼロリンカ・ゼロ libc・W^X・0 リロケーション）＋ `JOT-ARM64-CERT/2` 静的 WCET（全 3 RT カーネル認証：`rt_pid` 54,968/60K・`rt_rigid` 1.33M/1.5M・`rt_audio_biquad` 225K/600K）＋ Colab `qemu-aarch64-static` 8.2.2 独立実行検証（5,136 B `arm64_exit42` 正常終了コード `42`）
  - GPU 最適化パス（1-way バンク衝突フリー・ゼロ CUDA SDK）：`64×64×16` レジスタタイル `gpu_gemm_f32`（Colab **Tesla T4 `2048³`: 2,094.9 GF/s [4.43×]**・`1024³`: 1,781.5 GF/s [3.21×] / **RTX 3070 Ti `1024³`: 4,145 GF/s [3.91×]**）、4× コアレス `gpu_reduce_sum_f32`（T4 **287.9 GB/s [90.0% 理論帯域]**・RTX 3070 Ti **556 GB/s [91.4%]**）、クランプ付 SFU `ex2.approx` `gpu_flash_attn_f32`（T4 378.2 GF/s・RTX 3070 Ti 620 GF/s）
  - Windows MSVC / Linux GCC 13.3 両環境で **43/43 スイート・1,139/1,139 レビュー検査全通過（警告 0）**
- **Phase 4.3（完了）**：数値・初等数学 ＆ 言語表現力・`@import` 標準ライブラリ基盤 — [PHASE_4_3_SPEC.md](PHASE_4_3_SPEC.md) / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §13
  - 浮動小数点丸め（`ffloor`/`fceil`/`ftrunc`/`fround` スカラ＋SIMD）・上位乗算（`imul.hi_u64`/`i64`）・ビット回転（`bit.rol`/`ror`）・unsigned↔float / 飽和 / bitcast / SIMD キャスト・`f64` SIMD 拡充（`mask.lt_f64`/`select.vec`/`reduce.max`/`v<4,i64|u64>` 加減算）を Stage 0 / Stage 1 / 独立 TCB 全統一で実装
  - ネスト構造体フィールド＆固定長配列フィールド（`array<T,K>`＋リテラル＆証明付き動的 `%k` アクセス）・`@const bytes ... = utf8("...")` 文字列リテラル・ローカル検証済み作業領域（`local.buf<T,N>`、フレーム `<= 4 KiB` / コールグラフ `<= 16 KiB`）・12 引数 `@axiom`/`@fn`・Stage 1 完全パリティ（`enum`/`sdiv.checked`/`srem.checked`/`bit.bswap`・64 `@type`・256 `@import`・`--diag` ソース位置診断）＆ Stage 0 `file:line:col`＋抜粋キャレット診断
  - 純粋 `.jots` `@import "lib/..."` 標準ライブラリ 5 種（`lib/math.jots` [1 ULP `<= 2.22e-16` `sin`/`cos`/`exp`/`log`/`atan2`/`tan`/`pow`/`tanh`]、`lib/prng.jots`、`lib/strconv.jots`、`lib/bytes.jots`、`lib/sort.jots`）
  - Colab AMD EPYC 7B12 実測（すべて Stage 1 `jotc3` 生成）：自前回転因子 FFT 4096 **372.8 µs（GCC 13 `-O3` の 98%・`1.09e-7`）**・8 体 RK4 N-body **133.3 µs（`dE/E = 1.15e-16` = 0.5 ULP）**・8,000 行 CSV 統計 CLI **3.15 ms（Python 比 13.3×・30 KB zero-libc・全桁一致）**・ビルド **11–15 ms / Peak RSS 640 KiB（GCC 比 72.8× 省メモリ）**
  - Windows MSVC / Linux GCC 13.3 両環境で **44/44 スイート・1,249/1,249 レビュー検査全通過（警告 0）**、Stage 1 不動点 `155619df…0f24` クロス OS バイト完全一致
- **Phase 4.4（完了）**：実用 OS I/O・動的アリーナ・並行実行 ＆ 封印 Outbound FFI（普通のアプリを純粋 `.jots` で完結）— [PHASE_4_4_SPEC.md](PHASE_4_4_SPEC.md) / [SELF_HOSTING_BENCHMARK_REPORT.md](SELF_HOSTING_BENCHMARK_REPORT.md) §14
  - ストリーミング FD I/O（64 ハンドル：`fs_open`/`fd_read`/`fd_write`/`seek`/`close`/`stat`/`mkdir`/`readdir`/`remove`）・`stderr_write`・`env_get`・`sleep_ns`・`--max-io-mb`/`--max-io-ops`/`--stdin-file`/`--env`/`--arg`
  - ハンドルベース動的アリーナ `DynArena`（`@cap.grant(alloc)`：最大 4 GiB・UAF/二重解放ゼロ・`lib/dynvec.jots`）、RFC-8259 JSON ライブラリ `lib/json.jots`（200,027 ケースファズ済）、TCP/UDP ネットワーク（`@cap.grant(net)`）、許可リスト制封印 Outbound C-FFI（`@cap.grant(ffi)`）
  - 言語内決定論的マルチコア並列ディスパッチ `cap.parallel_for`（`@cap.grant(parallel)`：Windows `CreateThread`・Linux 生 `clone`+`futex`・`jot run` `std::thread`）＋ Stage 1 (`stage1/jotc`) フルパリティ＆クロス OS 不動点（`c46c29f3…5cf5`・既存 208 成果物バイト完全一致）
  - ゼロ libc 実アプリ 3 本（すべて Stage 1 `jotc3` 生成＆Stage 0 完全一致）：`cli_http_json_server`（48 KB・Linux **21,660 req/s** / Colab **6,901 req/s** / Win **4,270 req/s [Python 比 10.6×]**）、`cli_stream_log_analyzer`（40 KB・Colab **11.44 ms [Python 比 4.7×]**）、`cli_parallel_mc`（38 KB・**Win 14.38× / Linux 13.74× / Colab 8-vCPU 6.81×・全スレッド数ビット完全一致**）
  - Windows MSVC / Linux GCC 13.3 両環境で **45/45 スイート・1,263/1,263 レビュー検査全通過（警告 0）**
- **Phase 4.4.5（完了）**：総合ハードニング ＆ 品質担保基盤強化 — [PHASE_4_4_5_SPEC.md](PHASE_4_4_5_SPEC.md)
  - 3 系統コードベース総合監査で摘出された全 CRITICAL 6 件・HIGH 8 件・MEDIUM 実バグ＋独立 QA 指摘 5 件を完全修正（`parallel_for` 64-bit オーバーフロー＆スレッド間書き込み区間検証、スタンドアロン 8–12 引数 `KernelCtxExt`、WCET/`zero_alloc` の `cap.sleep_ns`・新 cap 遮断、Stage 1 ベクトル引数 ABI & `local.buf` & `lib_path`/`par_site`/`op_witness`/`DISPATCH_EXT_*` 原子同期、`ProofCache` スキーマ＋単一スパン `local.buf` 再検証、ハイブリッド `reduce.max` スピルリロード追跡、`store.vec`/`bit.sar`/`ffma`、`net_tcp_connect` ソケットリーク、`GpuRtBridge` atomic、`cli_http_json_server` オーバーフロー、`lib/math`/`strconv`/`json`/`sort`/`cli_csv_stats`/CLI `--ffi fnv1a64` 修正）
  - Stage 1 Peak RSS 余力回復（`sym_find` ページ局所化により `fft_radix4_f32` **668–672 KiB** [上限 768 KiB・-96 KiB 削減]、自己コンパイル **1,528 KiB** [上限 1,800 KiB]）、`bootstrap_stage1.sh`/`.ps1`・`check_hygiene.ps1`・`safe_wsl.ps1`・`build.ps1` 強化、GitHub Actions Dual-OS CI（`.github/workflows/ci.yml`）新設、盲点解消の Suite 46 追加
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・46/46 スイート・1,310/1,310 レビュー検査全通過**、Stage 1 不動点（PE `b7d75064…51b3` / ELF `0f0c20e5…953e`）クロス OS バイト完全一致
- **Phase 4.5（完了）**：リアルタイム・ゲーム／物理エンジン基盤 ＋ AI 開発体験・最適化強化 — [PHASE_4_5_SPEC.md](PHASE_4_5_SPEC.md)
  - AI エージェント向け `AGENTS.md`＋`skills/jot/SKILL.md` 同梱、単一関数局所検証 `jot verify --only <fn>`（Stage 0 `jot.verify.only/1` 0.7 s vs 全検証 4.1 s / Stage 1 `--verify --only`）、`@fn` 関数跨ぎインライニング（Stage 0/1 共通・Zero-Trust TCB 非肥大化・512 文リテラル込み上限・SIMD/非葉/並列ワーカー除外）
  - 常駐マルチコア並列プール（`cap.parallel_for`：独立 `pe-exe` 82.6→**0.75 µs/回 [~110×]**、`jot run` 97.5→**3.0–12.9 µs/回**、`kernel32.dll` 最小 IAT＋Linux raw `futex`、Stage 0/1 `DISPATCH_EXT_*` バイト一致）
  - 純粋 `.jots` リアルタイム基盤：`lib/ecs.jots`（世代付きハンドル SoA ECS）・`lib/spatial.jots`（決定的 O(N) 3D Uniform Grid CSR）・`kernels/ecs_physics_step_f32.jots`（x86-64 0 YMM スピル／Stage 1 616 命令 WCET 1.27B/1.6B／ARM64 1,290 命令 WCET 1.07B・全 3 系統 `zero_alloc` 認証）・`kernels/gpu_physics_broadphase_f32.jots`（`JOT-PTX-CERT/1` 1-way バンク衝突フリー・RTX 3070 Ti **182.6 Gpair/s**・`GpuRtBridge` 60/60 フレーム p50 251.9 µs ビット一致）・`examples/app_realtime_physics_sim.jots`（35 KB ゼロ libc・4,096 体 200 フレーム **Win 1,486→298.9 µs/frame [5.0×・3,345 FPS]** / **Linux Stage 1 1,471→428 µs/frame [400 KiB 実行時 RSS]**・`T=1,2,4,8`＆両 OS＆両ステージでダイジェスト完全一致）
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・47/47 スイート・1,316/1,316 レビュー検査全通過**、Stage 1 不動点（PE `c40aa58e…04ab` / ELF `1adc5e10…eafc`）クロス OS 完全一致、Linux Peak RSS `fft_radix4_f32` **692 KiB**（上限 768 KiB）／自己コンパイル **1,600 KiB**（上限 1,800 KiB）
  - 実用検証アプリ 3 本（コンパイラ無改修・純粋 `.jots` ゼロ libc）：`examples/app_sci_navier_stokes_2d.jots`（2D 非圧縮 Navier-Stokes 並列流体ソルバ・39 KB）、`examples/app_3d_viewer.jots`（512×384 ソフトウェア 3D ラスタライザ＋HTTP 対話ビューア・493–1,006 FPS・63 KB）、`examples/app_tetris.jots`（SRS/7-Bag/AI ボット/HTTP ブラウザ対戦テトリス・55 KB）
- **Phase 4.6（完了）**：セキュリティ徹底強化 ＋ 検証器 20×〜3,000× 高速化 ＋ 実アプリ偽拒否 9 件全解消 — [PHASE_4_6_SPEC.md](PHASE_4_6_SPEC.md)
  - 3 系統深層監査で摘出した Critical 2 件（`.jcert` 鍵付き HMAC-SHA256 認証＆OS CSPRNG・単体 `pe-exe`/`elf-exe` `.rodata` サンドボックスポリシー `--sandbox`/`--net-loopback-only`/`--env-allow`/`--max-parallel-threads`＋ワイルドカード/デバイス/非通常ファイル常時拒否）・High 6 件（ホスト FS コンポーネント走査 no-follow・非ブロッキングソケット＋合計デッドライン・**Linux `elf-exe` 全系統 静的 PIE `ET_DYN` 化**・`cap.ffi_call` 重複/アライメント/課金/再入防止・並列ワーカー Watchdog＆起動途中失敗時即時回収・Stage 0/1 TCB 健全性 2 件＋`wave.while` `max_steps` 脱出健全性）・Medium 防御（PE `.rdata` IAT/`NO_SEH 0x560`・ELF `.so` `GNU_RELRO`/`BIND_NOW`・両側ガードページ・世代付き FD/Arena ハンドル・原子キャッシュ書込）を完全解消
  - `BvSolver` スパース化＋COI 仮定スライス・`SymWalk` モジュラー検証・`Allocator::relieve` 高速化・`--only` 標的閉包化により **`app_tetris` 426 s → 1.55–1.64 s（~265×）、`app_3d_viewer` 121 s → 4.34–4.41 s（~28×）、`app_sci_navier_stokes_2d` 55 s → 2.70–2.91 s（~20×）、`--only ns_step` 32–61 s → 0.05 s Win / 0.02 s Linux（最大 3,000×）** を達成し、実アプリ偽拒否 9 件（`local.buf` cap 実行時ウィンドウ含む）と Stage 0/1 スタック上限パリティ（全体 16 KiB／単一フレーム 4 KiB 厳守）を同期解消
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・48/48 スイート・1,368/1,368 レビュー検査全通過**、Stage 1 不動点（PE `59cd7944…4072` / ELF 静的 PIE `02f41945…88c0`）クロス OS 完全一致、Linux Peak RSS `fft_radix4_f32` **700 KiB**（上限 768 KiB）／自己コンパイル **1,620 KiB**（上限 1,800 KiB）
- **Phase 4.7（完了）**：実用ランタイム I/O・多重化・Raw TTY・CSPRNG ＋ 言語エルゴノミクス ＋ 完全因果説明可能性 — [PHASE_4_7_SPEC.md](PHASE_4_7_SPEC.md)
  - **4.7A（完了）**：新 Capability（`@cap.grant(random)`, `@cap.grant(tty)`）・OS CSPRNG `cap.random_bytes`・壁時計 `cap.clock_wall_ns`・耐障害 FS（`cap.fs_sync`/`fs_rename`/`fs_truncate`）・ゼロコピーオフセット I/O（`*_at` 5 種）・ソケット多重化 `cap.net_poll`・DNS `cap.net_resolve`・Raw 端末 `cap.tty_mode`/`tty_read_key`/`tty_size`・スタンドアロン既定クォータ拡張（`16,777,216`／`--max-io-ops 0`）＆Stage 1 `--max-io-ops`/`--max-io-mb`/`--max-alloc-mb` パリティ
  - **4.7B（完了）**：`@const` → 読取専用 `region<u8, K>` 直接渡し、支配ガードからの `proof.bounds` 自動推論、`call.direct` 長緩和 (`caller >= callee`)、`req region.disjoint_all(...)`、`kWhileMaxSteps = 2^40`、`O(1)` 動的 `struct.load_elem`/`store_elem`（上限 4,096）、`const.load`/`struct.load_field` インライン対応、`@fn` 内 `cap.parallel_for`、Stage 1 4 MiB VA 予約（`MADV_NOHUGEPAGE` RSS 維持・Stage 0/1 同期）
  - **4.7C（完了）**：完全因果説明可能性・決定論リプレイ基盤（構造化 `cap.last_error()` op 54 [`max_io_ops` 枯渇時も読取保証]・COI 反例＋分岐パス抽出・正確な `ProvenanceEntry` `file:line`＋`--json` 構造化診断 [PTX/ARM64/WCET 含む]・Stage 1 `JOT-S1-CERT/1` サブコード＆違反 PC・`jot view --explain` 証明根拠/WCET 内訳/インライン履歴・`jot run --record / --replay` 決定論再現・`.jotmap` 障害時 PC 逆引き）
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・49/49 スイート・1,570/1,570 レビュー検査全通過（新規 202/202）**、Stage 1 不動点（PE `0491bd27…49f7` / ELF 静的 PIE `e8af5e44…c9ae`）クロス OS 完全一致、Linux Peak RSS `fft_radix4_f32` **724 KiB**（上限 768 KiB）／自己コンパイル **1,708 KiB**（上限 1,800 KiB）
- **Phase 4.7.5（完了）**：全コードベース 4 系統総点検・健全性/セキュリティ強化・検証高速化 ＆ Stage 1 RSS 大幅回復 — [PHASE_4_7_5_SPEC.md](PHASE_4_7_5_SPEC.md)
  - Critical 5 件（`SymWalk` `-> void` 呼出＆`enum.*` 境界検証、`JOT-TRACE/1` リプレイの `local.buf` 並列/不一致検出/失敗時バッファ保護/FFI スカラ検証、Linux 単体 `fail` `-errno` 保持）・High 10 件（`check_scalar_guards` ベクトルストア＆ブロックスコープ、**ソケットハンドル世代タグ [ABA 防止]**、Windows 単体 UDP `SO_EXCLUSIVEADDRUSE`、`cap.last_error()` パリティ＆`NTSTATUS`、`run_fault::Guard` 安全性、Windows キャッシュ鍵 TOCTOU & `FlushFileBuffers`、Stage 1 TCB `used_caps` マスク＆4,088 B 呼出フレーム制限、CUDA `disjoint_digest`＋`disjoint_mac` 改ざん不能束縛、縮小コーパスのクォータ網羅、SAT フォールバック診断の COI フィルタ）を全解消
  - Stage 1 拡張ランタイムの LZ77 圧縮（`emit_lz`・出力 24 種ビット一致）＋空行非書込（独立 TCB の無信頼原則厳守）により **Linux Peak RSS を大幅回収**：`fft_radix4_f32` `724` → **612–616 KiB**（-110 KiB・上限 768）、自己コンパイル `1,712` → **1,608 KiB**（-104 KiB・上限 1,800）。`app_realtime_physics_sim` 未キャッシュ検証も `4–5 分` → **2.85 s Win / 2.05 s Linux**（`app_tetris` 1.22 s）へ超高速化
  - `lib/` 5 モジュール修正・ARM64 累計スタック上限 `16384`・PTX `disjoint_all`・DNS/jotmap/CLI 修正・`jot_main.cpp` から `jot_bench.cpp`＋`jot_cli.hpp` 分離・`README`/`SKILL`/`AGENTS`/`stage1/README`/CI 週次 `--review`/`bootstrap_stage1` 3 大アプリ検証同期
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・50/50 スイート（`--suite <N>` 追加）・1,575 Win / 1,577 Linux `--review` 検査全通過（0 failed）**、Stage 1 不動点（PE `701a6200…0949` / ELF 静的 PIE `71589d1c…3fea`）クロス OS 完全一致
- **Phase 4.8（完了）**：実用標準ライブラリ ＆ 実戦アプリ群（外部ツール対決ベンチ付） — [PHASE_4_8_SPEC.md](PHASE_4_8_SPEC.md)
  - コンパイラ／TCB 無改造・無緩和で純粋 `.jots` 標準ライブラリ 6 モジュール（計 4,456 行）を完結：`lib/crypto.jots`（定数時間 SHA-256 / HMAC / HKDF / ChaCha20-Poly1305 AEAD・RFC 6234/4231/5869/8439 全一致・認証失敗時ゼロ化）・`lib/deflate.jots`（RFC 1950/1951 LZ77 ハッシュチェイン圧縮＆Stored/Fixed/Dynamic 全 3 ブロック展開・CRC-32/Adler-32・Python `zlib` Lv 0..9 双方向一致）・`lib/png.jots`（RFC 2083 RGB24 PNG 適応 5 フィルタエンコード＆全 5 フィルタ/複数 IDAT/全 CRC 検証デコード）・`lib/http.jots`（HTTP/1.1 パーサ＋厳格 RFC 4648 Base64）・`lib/kv.jots`（`JKV1` CRC-32 WAL＋オープンアドレス索引＋トーンテイル/中間破損識別リプレイ）・`lib/cli.jots`
  - ゼロ libc 実戦アプリ 4 本（計 4,718 行・単体 40〜68 KB・全種 Stage 0＋Stage 1 両認証・クロス OS ビット一致）：`cli_zpack`（1 MiB 展開 **360 MB/s Win / 353 MB/s Linux [C `zlib` 比 1.1〜1.2×]**・Stage 1 **318–319 MB/s**・圧縮 64–67 MB/s [`zlib -6` 比 ~2×]）・`app_aead_chat`（`net_poll`＋CSPRNG＋HKDF＋ChaCha20-Poly1305 多重化暗号リレー）・`app_kvdb`（`fs_sync`/`fs_rename`/`fs_truncate` クラッシュ耐性 ACID KV DB）・`app_tty_tetris`（Raw TTY 対話＆決定論 `--script` テトリス）
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・51/51 スイート・1,909 Win / 1,911 Linux `--review` 検査全通過（新規 334/334・指摘 0 件）**、Stage 1 不動点（PE `701a6200…0949` / ELF 静的 PIE `71589d1c…3fea`）＆ Linux Peak RSS（`fft_radix4_f32` **616 KiB** / 自己コンパイル **1,608 KiB**）無劣化維持
- **Phase 4.8.5（完了）**：完全純 `.jots` 自己ホストツールチェーン完結（Stage 0 極小化）— [PHASE_4_8_5_SPEC.md](PHASE_4_8_5_SPEC.md)
  - Stage 1 核 `stage1/jotc.jots`（9 ファイル・616 / 1,608 KiB RSS・`jotc2 == jotc3` 不動点）を無劣化維持したまま、全ツール＆全ターゲットバックエンド＋独立 TCB を `jotc2` 自身でビルド可能な 100% 純 `.jots` ツール群（`tools/`・全 12 種 Win/Linux バイト完全一致）として完結
  - **4.8.5A**：`tools/jotfmt.jots`（全 125 `.jots` ファイルで Stage 0 `jot fmt`/JSON/`.jotb` 双射/`JOTB/1` Merkle ルート完全一致・93 KB）＋ `tools/jotview.jots`（Human-View Projector＋`--explain [--json]`・179 KB）
  - **4.8.5B**：`tools/jotbuild.jots`（`--sandbox`/`--net-loopback-only`/`--env-allow`/`--max-parallel-threads` 動的 `ExePolicy`＋`--emit-map` `JOT-MAP/1`＋`--emit-c-header`/`--emit-rs`・352 KB）
  - **4.8.5C**：`tools/jotverify.jots`（完全 `verify_ir`＋`@type`＋`*_at`/支配ガード/`parallel.race_write`＋Higham FP＋純 `.jots` 1-UIP CDCL SAT / Strashed AIG / QF_BV SMT 検証器・全 74 ユニット＋自己検証 PASS・267 KB）
  - **4.8.5D**：`tools/jotc_ptx.jots`（ゼロ SDK GPU PTX 合成＋独立 `JOT-PTX-CERT/1` TCB・全 9 カーネル × `sm_75..89` 36/36 PTX バイト完全一致・RTX 3070 Ti 実機動作・30,200 変異ファズ差異 0・304 KB）
  - **4.8.5E**：`tools/jotc_arm64.jots`（ゼロリンカ AArch64 NEON 合成＋独立 `JOT-ARM64-CERT/2` TCB＋`elf-obj`/`elf-so`/`elf-exe`・全 35 ユニット・カーネル `cert_digest`/WCET/エミュレータ完全一致・86 ELF バイト一致・407 KB）
  - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・52/52 スイート・2,303 Win / 2,307 Linux `--review` 検査全通過（新規 394 Win / 396 Linux 全 PASS・0 failed）**、Stage 1 不動点＆Linux Peak RSS（`616 / 1,608 KiB`）無劣化維持
  - **監査修正（Claude Opus 5.6 全コードベース監査・V1〜V5 / K1〜K3 / T1 / C1 / D1）**：`jotverify` は `proof.bounds` を公理ではなく証明義務として扱い（プログラム順に UNSAT のみ仮定）、名前をバイト比較し、表容量超過を `verify.capacity` で拒否／`lib/kv.jots` は WAL 途中破損を後続の有効フレーム走査で検出して切り詰めず、索引満杯を追記前に判定／全ツール＋`jot run --record` が入力・他出力への上書きを拒否／AEAD チャットの受信フレーム全量配送／DEFLATE の不完全符号木拒否。回帰検査を追加し **52/52 スイート・2,439 Win / 2,436 Linux `--review` 検査全通過**、`stage1/` 無変更
- **Phase 4.9（完了）**：革新応用実証（動的再構成バイナリ ＆ 検証済みマイクロカーネル）
  - **4.9A（完了）：検証済み動的再構成バイナリ（Software-Defined Certified Silicon / `jot::MorphEngine`）** — [PHASE_4_9A_SPEC.md](PHASE_4_9A_SPEC.md)
    - 固定 L0 `@axiom`（`axiom_digest` 固定）のもとで、`kernels/morph/` 純粋 `.jots` 8 カーネル（全種 Stage 0＋Stage 1 両認証・`StreamFilter` 全 3 カーネルでハードウェア `vmovmskps` 抽出）を実行時レジームに応じてバックグラウンド再合成 → `verify_ir`＋`JOT-CERT/6`＋`JOT-HYBRID/8` → `RW→RX` 封印 → ロックフリー原子ホットスワップ＆リース安全回収する `jot::MorphEngine`（`src/jot_morph.hpp`）とゼロ CDN ループバック HTTP ダッシュボード（`src/jot_morph_ui.hpp`, `jot morph --demo --port 0`）を実装
    - 実測（`jot morph --bench`・全レジーム＆換装中ビット完全一致）：`StreamFilter` 1% **1.84×（21.8 GB/s Win）/ 1.70×（20.0 GB/s Linux）**・98% **1.18× Win / 1.20× Linux**、`CacheTriad` 4–16 MiB **1.58–1.76× Win / 1.52–1.55× Linux**（ライブ換装 **5.9 ms Linux / 11.3 ms Win**）、`RealTimeWave2D` **3.51× Win / 2.78× Linux**・**0 ドロップフレーム**（Linux 起床ジッター p99 `0 µs` / max `2 µs`）・5/5 不正候補（`syscall`/`nv_clobber`/`wcet_blowup`/`axiom_weaken`/`cert_tamper`）ライブ即時拒否
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・53/53 スイート・2,495 Win / 2,492 Linux `--review` 検査全通過（Phase 4.9A 新規 56/56 全 PASS・0 failed）**、Stage 1 不動点（PE `701a6200…0949` / ELF 静的 PIE `71589d1c…3fea`）＆ Linux Peak RSS（`fft_radix4_f32` **616 KiB** / 自己コンパイル **1,608 KiB**）無劣化維持
  - **4.9B（完了）：フリースタンディング `L3 @silicon` ＆ 検証済みマイクロカーネル実証（`jot-os` on QEMU x86-64）** — [PHASE_4_9B_SPEC.md](PHASE_4_9B_SPEC.md)
    - フリースタンディング専用 Capability 3 種（`serial`, `irq`, `mmio`）＋ 9 HAL オペコード（`55..63`・64-bit マスク収容・ホスト `pe-exe`/`elf-exe`/`stage1/` 完全分離）と、外部リンカ／GRUB／libc ゼロのベアメタル ELF64 エミッタ `jot build --format elf-kernel`（`src/jot_kernel_emit.hpp`：PVH `XEN_ELFNOTE_PHYS32_ENTRY`＋Multiboot2＋`.note.jot.cert`＋4 KiB 厳格 W^X ページング＋前後ガードページ＋256-Entry 64-bit IDT＋100 Hz PIT 割込＋COM1＋Ring-0 AVX2＋許可リスト制封印 Ring-0 HAL `__jot_hal_dispatch`）を実装（`.jots` 本体機械語は特権命令ゼロのまま `JOT-CERT/6`＋`JOT-HYBRID/8` 無緩和通過）
    - 純粋 `.jots` WCET 保証マイクロカーネル核 `kernels/os_sched_ipc.jots`（Stage 0 `28,476/40,000`・Stage 1 `jotc2` `27,305/40,000` `zero_alloc` 両認証）＋ 完全マイクロカーネル `examples/jot_os_kernel.jots`（31,248 B・Win/Linux バイト完全一致 SHA-256 `e27297c0…1fe1a`）が実 QEMU 11.2 x86-64 上で約 0.45 s 起動・全 7 項目（W^X ページング・PIT 実割込 5 ticks・Ring-0 AVX2 FMA・VGA MMIO＋非許可 HAL 5 件拒否・64 フレーム PMM 枯渇/二重解放拒否・4 タスクスケジューラ＆Capability IPC 偽造/失効 4 件拒否・決定論ダイジェスト `2166bcecb1a390e9`）＆ W^X `.text` 書込 `#PF` (`vec=14, rip==cr2`, exit `199`) 実機捕捉を完全実証
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・54/54 スイート・2,552 Win / 2,549 Linux `--review` 検査全通過（Phase 4.9B 新規 57/57 全 PASS・0 failed）**、Stage 1 不動点（PE `701a6200…0949` / ELF 静的 PIE `71589d1c…3fea`）＆ Linux Peak RSS（`fft_radix4_f32` **612 KiB** / 自己コンパイル **1,608 KiB**）無劣化維持
- **Phase 4.10（完了）**：完全脱 C++（100% 純 `.jots` ツールチェーン・検証器・ランタイム・テスト自走化 ＆ 極小 C++ ジェネシス化）
  - **4.10A（完了）：全ターゲットビルドの 100% 脱 C++ 化（`elf-kernel` ＆ `jot-os` の `tools/` 完全統合）** — [PHASE_4_10A_SPEC.md](PHASE_4_10A_SPEC.md)
    - `tools/common/jotir.jots`, `tools/jotfmt`, `tools/jotview`, `tools/jotverify`, `tools/jotbuild`（＋`tools/build/emit_kernel.jots`）へ `serial`/`irq`/`mmio`（ops `55..63`）・`@import "kernels/..."`・ゼロリンカ ELF64 ベアメタル出力（PVH/Multiboot2/W^X 4 KiB ページング＋ガードページ/IDT/100 Hz PIT/COM1/Ring-0 AVX2/封印 `__jot_hal_dispatch`/`.note.jot.cert` `0x4A4F5401`/`.jotmap`）を完全移植
    - `jotc2` ビルドの全 4 ツール（`jotfmt`, `jotview`, `jotverify`, `jotbuild`）および純 `.jots` 生成の `jot_os_pure.elf`（SHA-256 `66851ff9…0a7a`）が Win/Linux 間でバイト完全一致し、実 QEMU 11.2 x86-64 上で 2 回連続起動（全 7 項目通過・Stage 0 と同一ダイジェスト `2166bcecb1a390e9`, `EXIT=1`）＋ W^X `.text` 書込 `#PF` 捕捉（`vec=14, rip==cr2`, `EXIT=199`）を完全実証
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・55/55 スイート・2,674 Win / 2,671 Linux `--review` 検査全通過（Phase 4.10A 新規 122/122 全 PASS・0 failed）**、`stage1/` 無変更・不動点維持・Linux Peak RSS（`612 / 1,608 KiB`）無劣化維持
  - **4.10B（完了）：形式検証スタックの 100% 脱 C++ 化（純 `.jots` 3 段階ハイブリッド機械語検証器 ＆ HMAC-SHA256 証明キャッシュ）** — [PHASE_4_10B_SPEC.md](PHASE_4_10B_SPEC.md)
    - 独立純 `.jots` ツール `tools/jothybrid.jots`（＋`tools/hybrid/{bin_extract,x64_dec,tier1_emu,tier2_smt,tier3_cfg,proof_cache}.jots`・計 7 ファイル・`tools/common/jotir.jots`/`tools/verify/sat_smt.jots`/`lib/crypto.jots` を無改修再利用）を実装：`PE32+`/`ELF64`/生コード抽出（Stage 0/Stage 1 全形式＋`JOT-AOT/1` 証明書束縛＋`jot_os.elf`/`jot_os_pure.elf`）、独立 x86-64 デコーダ＆TCB、Tier 1（IR 参照インタプリタ＋具体 x86-64 エミュレータ＋`CapHost` 1..63 差分コーパス＆機械語束縛）、Tier 2（`sat_smt.jots` 駆動の機械語レベル QF_BV SMT）、Tier 3（機械語 CFG・支配木・厳格可約性・ループランク・`N=0` ゼロトリップ・エピローグ・コールグラフ）、HMAC-SHA256 認証付き Merkle LRU 証明キャッシュ（OS CSPRNG 鍵＋`fs_sync`/`fs_rename` 原子書込・改ざん検出・容量上限回収・`XDG_STATE_HOME` 優先）をゼロ C++ で完結
    - Stage 1 `jotc2` ビルドの `jothybrid` バイナリ（`pe-exe` 444,928 B SHA-256 `7635fe37…fe96` / `elf-exe` 449,464 B SHA-256 `7c54dba4…e545`）が Win/Linux 間でバイト完全一致・`jotc2 --verify` 自己認証＆Stage 0 `jot verify --no-cache` 両通過し、Stage 0 / Stage 1 両成果物 13 対象（`jot_os.elf`/`jot_os_pure.elf` 含む）＋全敵対的変異テストをゼロ C++ で検証実証
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・56/56 スイート・3,073 Win / 3,077 Linux `--review` 検査全通過（Phase 4.10B 新規 399 Win / 406 Linux 全 PASS・0 failed）**、`stage1/` 無変更・不動点維持（PE `701a6200…0949` / ELF 静的 PIE `71589d1c…3fea`）・Linux Peak RSS（`612–624 / 1,608–1,612 KiB`）無劣化維持
  - **4.10C（完了）：実行・動的再構成・統合 CLI の 100% 脱 C++ 化（`proc`＋封印 W^X `exec` ・ `jotrun` ・ `jotmorph` ・ 統合 `jot` CLI）** — [PHASE_4_10C_SPEC.md](PHASE_4_10C_SPEC.md)
    - `stage1/`（9 ファイル・`jotc2 == jotc3` 不動点・Linux Peak RSS `612–624 / 1,608 KiB`）を 1 バイトも変更せずに完全維持したまま、最小 2 権限 `proc`（bit 16, ops `64..68`：シェル非経由直接起動＋匿名パイプ＋ポーリング＋期限強制終了・親終了時回収）および封印 W^X `exec`（bit 17, ops `69..71`：PE32+/ELF64＋`JOT-AOT/1`＋`__jot_cap_gate` 拒否＋FIPS 180-4 SHA-256＋`Expect64` 定数時間検証＋前後ガードページ付き `RW→RX` 封印＋記号的 `CallFrame` 境界／書込／非重複検証）を Stage 0（`src/jot_cap_proc.hpp` 等）および純 `.jots` `tools/`（`jotbuild`/`jotverify`/`jothybrid`/`jotview`）へ統合（Windows `PE_IMPORTS_EXT` 無変更・Linux 生 syscall のみ）
    - 純 `.jots` `jotbuild` でビルド・自己認証可能な 3 本の新ツール（計 13 ファイル・全 6 PE/ELF バイナリ Win/Linux バイト完全一致・`jotverify`/`jothybrid`/Stage 0 `jot verify --no-cache` 全通過）を完結：`tools/jotrun.jots`（252 KB・ネイティブ純粋実行＋`ExePolicy` 焼込 CLI 実行＋Watchdog exit `7`＋Stage 0 完全互換の双方向 `JOT-TRACE/1` 記録／再生＆改ざん exit `8`）、`tools/jotmorph.jots`（194 KB・3 ファミリ 8 カーネル `"JOT-AXIOM/1"` 検証＋プロセス隔離換装＋実測ネイティブ AVX2 高速化＋5/5 ライブ妨害拒否＋ゼロ CDN ループバック HTTP `--demo --port 0`・0 ドロップフレーム）、統合 `tools/jot.jots`（66 KB・全サブコマンドをゼロ C++ で一気通貫ディスパッチ）
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・57/57 スイート・3,281 Win / 3,285 Linux `--review` 検査全通過（Phase 4.10C 新規 208/208 全 PASS・0 failed）**、全 10 ツール（20 PE/ELF バイナリ）の Win/Linux クロス OS バイト完全一致を達成
  - **4.10D（完了）：テスト自走化 ＆ Stage 0 C++ の極小ジェネシス化（`jot_genesis` ・ `jottest` / `jot test` ・ `bootstrap_pure`）** — [PHASE_4_10D_SPEC.md](PHASE_4_10D_SPEC.md)
    - Stage 0 C++（37 ファイル・約 102.8K 行）から `stage1/jotc.jots` 起動に最小限必要な **極小ジェネシス種 `src/jot_genesis_main.cpp`**（153 行、`-DJOT_GENESIS_ONLY` 有効閉包 **10 ファイル・約 22,586–23,257 / 99,841 非空行［22.6–23.3%・-77% 削減］**、Linux 追加リンク依存 0、フル `verify_ir`＋`JOT-CERT/6` 必須＆`hybrid_schema=JOT-GENESIS/0` 誠実記録）を分離し、既存 3 段不動点（PE `701a6200…0949` / ELF `71589d1c…3fea`）を `stage1/` 無変更のまま完全再現
    - 純 `.jots` 自走テストランナー `tools/jottest.jots`（＋`tools/test/{harness,s_core,s_backends,s_runtime}.jots`・130 `@fn`・108 KB・`jot.test/1` JSON 出力・11 スイート 70 項目）および統合 `jot test` サブコマンド（`tools/jot.jots` 68 `@fn`）を実装。`jottest`（PE `1a59aae2…b9a1d` / ELF `c2894db1…69f62`）と `jot`（PE `2bfcba4d…2593e` / ELF `cf3945c9…cebe8`）は Win/Linux バイト完全一致かつ `jotverify`/`jothybrid`/Stage 0 全認証
    - ゼロ C++ バイナリ実証スクリプト `scripts/bootstrap_pure.{ps1,sh}`（`jot_genesis` → `jotc1 → jotc2 == jotc3` 直後に `jot_genesis`/`jotc1` を即時破棄 → 全 12 純 `.jots` プログラム構築 → `jot test` 11 スイート完走［Win 70/70 25.5 s・Linux 68 PASS + 2 QEMU SKIP 14.3 s / QEMU 付き 70/70］）を `.github/workflows/ci.yml` 両 OS ジョブへ統合
    - Windows MSVC（`/W4 /WX`）/ Linux GCC 13.3（`-Wall -Wextra -Werror`）両環境で **警告 0・58/58 スイート・3,407 Win / 3,412 Linux `--review` 検査全通過（Phase 4.10D 新規 126 Win / 127 Linux 全 PASS・0 failed）**、`stage1/` 無変更・クロス OS 不動点＆Linux Peak RSS（`628 / 1,608 KiB`）無劣化維持
- **Phase 4.11（完了）**：ブラウザ上で動く自己合成 `jot OS`（純 `.jots` WebAssembly バックエンド＋自律合成 OS・ローカル完結）— [PHASE_4_11_SPEC.md](PHASE_4_11_SPEC.md)
  - **Step 1〜3（完了）**：`stage1/`・`src/` 無変更のまま、ゼロ LLVM 純 `.jots` WebAssembly 1.0 コンパイラ＆独立 `JOT-WASM-CERT/1` Minimal TCB（`tools/jotc_wasm.jots`：224 KB・71 ユニットクロス OS バイト一致・42 カーネル/例ネイティブビット一致・**自己 `.wasm` 化不動点 `jotc_wasm.wasm` [174 KB]＋無改修 `jotverify.wasm` [188 KB]** 実証・46/46 TCB 負例＋25,000 件ファズ通過）、ベアメタル `kernels/os_sched_ipc.jots` 共有の純 `.jots` 自己合成 `jot OS`（`os/jot_os_browser.jots` → `jot_os_browser.wasm`・ベアメタル同一ダイジェスト `2166bcecb1a390e9`・6 アプリ自律 `.jots` 合成 384 組合せ全認証＋5 種不良候補拒否＆自律修復）、ゼロ CDN ブラウザシェル（`web/`・Web Worker 非同期検証で 0 ドロップフレーム）＋純 `.jots` ローカル静的サーバ（`tools/jotos.jots`・`jot os --demo`）＋ `scripts/build_os_web.{ps1,sh}`・`bootstrap_pure` 14 バイナリ化を完結
- **Phase 4.12（完了）**：真の自律知能を持つ `jot OS`（土台補強 → 純 `.jots` SSA-DAG 進化的合成脳 MAP-Elites＋UCB1 → コグニティブ UI＆任意 AI 反例駆動自動修復ループ）— [PHASE_4_12_SPEC.md](PHASE_4_12_SPEC.md)
  - **4.12A（完了）**：SHA-256 検証済みブラウザ標準ライブラリ VFS（`lib/{bytes,crypto,ecs,math,prng,sort}.jots`＋`lib/manifest.json` `jot.stdlib.vfs/1`）、構造化全診断リスト＋決定的 6 フレーム 8 指標感覚プローブ（`web/worker.js`）、`tools/jotos.jots` への厳格同一オリジン＆48 KiB 上限ループバック限定 Ollama 中継（`GET /api/ollama/tags`, `POST /api/ollama/chat`）を追加
  - **4.12B（完了）**：純 `.jots` 非テンプレート SSA-DAG 進化的合成脳（`os/brain/{genome,dag_opt,dag_emit,evo_map}.jots`＋`os/jot_os_browser.jots`・`jot_os_browser.wasm` 134,370 B `JOT-WASM-CERT/1` VERIFIED・ブートダイジェスト `2166bcecb1a390e9` 不変）：3 パラダイム（`field_ast`/`ca_ast`/`particle_ast`）＋`@import "lib/math.jots"` ノード単位 SSA 出力、DCE／代数簡単化、8×8 MAP-Elites アーカイブ、UCB1 演算子学習、オフライン日英 `PROMPT` 解析、実マイクロカーネル 4 タスク認知 IPC 結合、5 種不良自己修復を完結
  - **4.12C（完了）**：ゼロ CDN コグニティブデスクトップ UI（`web/{index.html,style.css,host.js}`：8×8 MAP-Elites ヒートマップ・感覚メータ・UCB1 戦略バー・協調ステアリング・統合 Intent バー・ローカル Ollama 自動検出＆BYOK [Gemini/OpenAI/Anthropic/OpenAI 互換・`sessionStorage` のみ保持] 最大 5 ラウンド反例駆動自動修復ループ）および Suite 60 / `review_phase_4_12` を完結。Headless Edge 実ブラウザで **60 FPS・0 dropped frames・0 console errors・MAP-Elites 増殖**を実証、Windows MSVC（`/W4 /WX`）/ Linux GCC 13.4（`-Wall -Wextra -Werror`）両環境で **警告 0・60/60 スイート・3,533 Win / 3,530 Linux `--review` 全通過（Phase 4.12 新規 34/34 PASS）・クロス OS SHA-256 完全一致・`src/`/`stage1/` 完全無変更・Linux Peak RSS `512 / 1,536 KiB` 維持**を達成
- **Phase 4.13（完了）**：階層的自己最適化 OS コア（純 `.jots` Macro Governor × 3 Micro 自律書換器・動的グローバル WCET 予算分割・3×8 レジーム構造アーカイブ・System 2 エスカレーションフック）— [PHASE_4_13_SPEC.md](PHASE_4_13_SPEC.md)
  - **純 `.jots` 階層コア完結**：`os/jot_os_opt.jots`＋`os/opt/{opt_buf,micro_sched,micro_ipc,micro_compute,macro_gov}.jots`（`@cap.grant(none)`・`req proof.zero_alloc()`・ブートダイジェスト `4438b2c11bdd7755`・4 独立検証器全通過：`jotverify` 122/122 SMT proved、`jotc_wasm` 60,812 B `JOT-WASM-CERT/1` VERIFIED SHA-256 `ef170f11…082e`、Stage 1 `JOT-S1-CERT/1` VERIFIED、Stage 0 `JOT-CERT/6`＋`JOT-HYBRID/8` VERIFIED）。Macro Governor が 6 レジーム分類・ボトルネック特定・グローバル WCET 動的分割（`min=[12k, 36k, 98k]`・`sum <= global_wcet_cap`）・4 戦略 UCB1・3×8 レジーム構造アーカイブ想起・System 2 エスカレーション（`over_deadline && plateau >= 4`）を司り、3 ミクロ書換器（`Micro-Scheduler` 5 種・`Micro-IPC Router` 6 種・`Micro-Compute Stream` 6 種＝計 17 構造）が不変 L0 `@axiom` 下で SSA ループ展開／スキップ／ブランチレス化 `.jots` ソースを自律合成
  - **実測・ブラウザコックピット・Dual-OS 検証**：`web/opt.js`＋`web/{index.html,style.css,host.js,worker.js}`＋`scripts/build_os_web.{ps1,sh}`（4 `.wasm` モジュール化）および Suite 61 / `review_phase_4_13` を追加。17/17 構造が 5 段ゼロトラスト関門（`jotverify`→`jotc_wasm`→`JOT-WASM-CERT/1`→ビット完全一致 Oracle→実測ゲート）を通過し、単体最大 **4.71×**（`sched_sparse5%`）・閉ループ **1.17×〜1.44×**・Headless Edge 実ブラウザ（`/#opt`）で **1.58×・0 dropped frames・0 console errors**・アーカイブ再訪想起・5/5 妨害候補の正確な各段拒否・System 2 エスカレーション発火を実証。Windows MSVC（`/W4 /WX`）/ Linux GCC 13.4（`-Wall -Wextra -Werror`）両環境で **警告 0・61/61 スイート・3,549 Win / 3,546 Linux `--review` 全通過（Phase 4.13 新規 16/16 PASS）・全 4 `.wasm` クロス OS SHA-256 完全一致・`src/`/`stage1/` 完全無変更・Linux Peak RSS `512 / 1,536 KiB` 維持**を達成
- **Phase 4.14（完了）**：API キー不要サブスク AI 連携（純 `.jots` CLI ブリッジ＆ゼロトラスト MCP サーバ）＋ 実用アプリ ABI v2 / 検証済み VFS 拡張 ＋ System 2 自動修復接続 — [PHASE_4_14_SPEC.md](PHASE_4_14_SPEC.md)
  - **API キー不要サブスク AI ブリッジ ＆ MCP サーバ（`tools/jotbridge.jots`＋`tools/bridge/jb_util.jots`）**：`jotos` の `--net-loopback-only` / ゼロ `proc` サンドボックスを 1 ビットも緩めず、オプトイン分離ツール `tools/jotbridge.jots`（80,384 B PE `b3ac5b7a…3a61` / 84,760 B ELF `55df5556…984b`・Win/Linux クロス OS バイト完全一致・`jotverify`/`jothybrid` 自己認証・`bootstrap_pure` 15 バイナリ化）を実装。`--serve` でローカル認証済み `claude`/`codex`/`gemini`（＋検証用 `--mock-exe`）を自動検出し、シェル非経由直接 `cap.proc_spawn`（read-only / ツール無効）＋厳格 `Host`/`Origin` 403 検証付きループバック HTTP（`GET /api/tags`, `POST /api/chat`, `POST /api/shutdown`）を提供。`--mcp` で標準 MCP JSON-RPC 2.0（`initialize`/`tools/list`/`tools/call`: `jot_app_abi`, `jot_verify`, `jot_compile_wasm`, `jot_push_app`）を提供し、外部エージェントから直接 `.jots` を形式検証→`JOT-WASM-CERT/1` 認証→ライブ投入可能に
  - **実用アプリ ABI v2 ＆ 9 モジュール検証済み VFS ＆ System 2 接続**：`lib/{gfx2d,audio,ui}.jots` を追加しブラウザ VFS（`lib/manifest.json` SHA-256 `c4448ff8…2419`）を 9 モジュールへ拡張。`web/{worker,host,opt}.js` で自動判別 ABI v2（`256×256` 画面＋キーボードビットマスク＋44.1 kHz WebAudio PCM）と実用ショーケース 3 本（`examples/app_os_{breakout,synth,calc}.jots`・全種 4 独立検証器通過）、および Phase 4.13 `System 2 Escalation` → `jotbridge` 5 ラウンド反例駆動自動修復ループを接続。Headless Edge 実ブラウザで `Sub CLI (0 API key)` 自動検出・Breakout/Synth 256×256 キーボード動作・System 2 2 ラウンド自動修復（R1 Oracle 拒否→R2 検証＆換装）を実証。Windows MSVC（`/W4 /WX`）/ Linux GCC 13.4（`-Wall -Wextra -Werror`）両環境で **警告 0・62/62 スイート・3,583 Win / 3,580 Linux `--review` 全通過（Phase 4.14 新規 26/26 PASS）・全成果物クロス OS SHA-256 完全一致・`src/`/`stage1/` 完全無変更・Linux Peak RSS `512 / 1,536 KiB` 維持**を達成
- **Phase 4.15A（完了）**：統合インテリジェント `jot OS`（純 `.jots` 4 タスクマルチタスク・失効可能 Capability IPC・FIPS 180-4 SHA-256 永続 Vault・実負荷連動 System 1/2 ライブアプリ最適化）— [PHASE_4_15_SPEC.md](PHASE_4_15_SPEC.md)
  - **純 `.jots` マルチタスク＆暗号 Vault カーネル（`os/jot_os_desk.jots`）**：ベアメタル `kernels/os_sched_ipc.jots` と `lib/crypto.jots` を共有し、4 タスク優先度スケジューリング・失効可能 Capability IPC（`ep0`/`ep1`・偽造即時拒否・PMM リーク 0）・FIPS 180-4 SHA-256 永続 Vault 署名＆定数時間検証（1 bit 改ざん拒否）・実マルチタスク負荷からの System 1 ワークロード分類＆低速スロット System 2 エスカレーションを `@cap.grant(irq)`・`req proof.zero_alloc()` で完結（`jotverify` 100/101 SMT proved / 0 refuted、`jotc_wasm` `12,213 B` `JOT-WASM-CERT/1` VERIFIED SHA-256 `f2cf1a8f…6379`、Stage 0 `JOT-CERT/6`＋`JOT-HYBRID/8` VERIFIED、`build_os_web.{ps1,sh}` 5 `.wasm` モジュール化）
  - **統合デスクトップ UI ＆ ワンコマンド起動（`web/desk.js`, `scripts/run_os_demo.{ps1,sh}`）＆ Suite 63 Dual-OS 実証**：`/#desk` で 3 つの ABI v2 アプリ（`Breakout`/`Wave Synth`/`Calculator`）を 60 FPS 同時並列実行（実 Headless Edge で全 3 窓 `65,536` 画素ライブ描画・**0 dropped frames**・**0 console errors**）、Capability IPC ライブ配送＆偽造拒否、1 bit 改ざん Vault 拒否、System 2 ライブアプリ 2 ラウンド自動修復＆ホットスワップ、さらに実 `Page.reload()` 越しの SHA-256 Vault 完全復元（最適化済み `app_os_calc_opt`＋学習エリート復元）を実証。Windows MSVC（`/W4 /WX`）/ Linux GCC 13.4（`-Wall -Wextra -Werror`）両環境で **警告 0・63/63 スイート・3,607 Win / 3,604 Linux `--review` 全通過（Phase 4.15A 新規 24/24 PASS）・全 5 `.wasm` クロス OS SHA-256 完全一致・`src/`/`stage1/` 完全無変更・Linux Peak RSS `512 / 1,536 KiB` 維持**を達成

---

## Phase 5：マルチアーキテクチャ完全展開（予定）
単体アーキ上で言語仕様・セキュリティ・検証速度・標準ライブラリ・OS インターフェースを実用レベルへ完全に仕上げたあと、全バックエンド一斉修正の手戻りゼロでマルチアーキへ展開します。
- **Phase 5.1（予定）**：Stage 1 `stage1/jotc` バックエンド分離 ＆ ARM64 NEON 直接出力＋独立証明書（脱 C++ クロスコンパイル）
- **Phase 5.2（予定）**：RISC-V 64（RV64GC + RVV 1.0）ネイティブコード生成・独立 Minimal TCB（＋WCET）・スタンドアロン ELF（`elf-obj`/`elf-so`/`elf-exe`）・独立 `qemu-riscv64-static` 実機実証
