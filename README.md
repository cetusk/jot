<p align="center">
  <img src="docs/assets/jot-banner.svg" alt="jot" width="100%">
</p>

# jot

**jot** は、人間の記述都合による曖昧さを完全に排除し、AIと形式検証・超最適化ソルバがシリコンの物理限界（マイクロオペレーション・実行ポート・キャッシュ階層・コア間コヒーレンシ）を直接支配するために設計された **AIネイティブ超低レベル合成プロトコルおよびプログラミング言語システム** です。

C / C++ / Fortran、および既存のコンパイラ基盤（LLVM / GCC）が抱える構造的限界を突破し、**実行速度・数学的信頼性・ハードウェア安全性のすべてで既存言語を凌駕すること**を目標とします。

---

## 核心思想（Core Philosophy）

1. **Post-Intent Total AI Autonomy（意図獲得後の完全AI自律合成）**
   - 人間が関与するのは最上位の「意図・目的（Intent）」の伝達と合意確認（Intent Grounding）のみです。
   - クラス、コールスタック、`malloc/free`、スレッド＋Mutexといった人間向けの既存言語パラダイムを持ち込まず、AIが数理仕様化からメモリ空間配置、時間パイプライン、機械語生成までを一気通貫で担います。
2. **Zero-Ambiguity Protocol & Detached Human View（曖昧さゼロの正規化プロトコルと人間用ビューの完全分離）**
   - ソース・オブ・トゥルースとなる言語本体は、糖衣構文・暗黙変換・演算子優先順位を一切持たない正規化プロトコル（および1対1対応するバイナリグラフIR）です。
   - 人間が内容を確認・監査したい場合は、本体に一切影響を与えない別口の片方向ツール（**Read-Only Human-View Projector**）を通じて可視化します。
3. **3-Tier Hybrid Verification & Superoptimization（計算量破綻しない3段階ハイブリッド検証と超最適化）**
   - 「記号的代数書き換え＋誤差解析」「局所マイクロカーネルのビット精密SMT」「帰納的ループ変換検証」の3層ハイブリッドにより現実的な計算量で厳密証明を実現し、契約分割＋容量制限付きMerkleキャッシュのもとで同時超最適化を実行します。
4. **100% Custom Silicon Backend & Zero-Bloat Artifacts（完全自前バックエンドとゼロ肥大化ビルド）**
   - LLVM等の既存バックエンドに一切依存せず、CPU世代別物理モデルから直接ネイティブ機械語を合成します。Stage 0 は軽量なミニマル C++23 で独自コンパイラをブートストラップし、100% 純粋 `.jots` の Stage 1 自己ホストコンパイラ（`stage1/jotc.jots`）が自分自身を再生成する 3 段不動点を達成済みで、`jot` 自身もインメモリ直結合成により中間生成物の肥大化を構造的に防ぎます。
5. **Silicon Safety & Zero-Trust Minimal TCB（シリコン物理保護と極小信頼基点によるゼロトラスト検証）**
   - 大規模・長時間高負荷計算における $dI/dt$ 電圧スパイク抑制・無権限Ring-3周波数監視フォールバック付きサーマルガード・メモリクォータ保護を標準搭載します。
   - AIおよび探索器自体は「非信頼の候補生成器（Untrusted Generator）」として扱い、独立・極小の検証カーネルとバイナリ安全フィルタ（Minimal TCB）を通過した証明携帯機械語のみを実行許可します。

---

## ドキュメント構成

- **[docs/SELF_HOSTING_BENCHMARK_REPORT.md](docs/SELF_HOSTING_BENCHMARK_REPORT.md)** ★ **成果・ベンチマーク総括（図解付き）**
  - Stage 1 純粋 `.jots` 自己ホスト（3 段不動点・`JOT-S1-CERT/1` 自己認証）、x86-64 / ARM64 対応状況、Google Colab（AMD EPYC 7B12 & Intel Xeon）での GCC 13 / Clang 18 / Rust 1.75 / C++ STL 実測比較グラフと全データ
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
  - 4層AI合成パイプライン（L0〜L3）、3段階ハイブリッド検証、汎用データ構造・スパース対応、権限分離型シリコン保護＆ゼロトラスト悪用防止、ゼロ肥大化＆ブートストラップ方針の全体設計（v0.3・**初期設計の歴史的スナップショット**。現行仕様は下記フェーズ別仕様と [skills/jot/SKILL.md](skills/jot/SKILL.md)）
- **[docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md)**
  - 二面エンコーディング仕様、6カテゴリ独自プリミティブ体系（`index<R>`・`wave.state_graph`・`fp.mode` 等を含む）、L0→L1→L2→L3 の段階的プロトコル例と人間用ビュー投影（v0.3・**歴史的スナップショット**）
- **[docs/ROADMAP.md](docs/ROADMAP.md)**
  - 極小縦貫スライス（Milestone 0.1）による最速実測実証から、x86-64 / ARM64 / GPU / RISC-V 展開までの段階的ロードマップ（v0.3）
- **[docs/AI_WORKFLOW.md](docs/AI_WORKFLOW.md)**
  - Gemini 4 Neon 窓口統括 × Gemini 4 Carbon 調査 × Claude Opus 5.6 実装 × GPT-6.3 Astra テスト/最適化・異種クロスレビューの開発体制プロトコル
- **フェーズ別実装仕様**
  - [docs/MILESTONE_0_1_SPEC.md](docs/MILESTONE_0_1_SPEC.md) / [docs/PHASE_1_SPEC.md](docs/PHASE_1_SPEC.md) / [docs/PHASE_1_2_SPEC.md](docs/PHASE_1_2_SPEC.md) / [docs/PHASE_2_SPEC.md](docs/PHASE_2_SPEC.md)
  - [docs/PHASE_2_1_SPEC.md](docs/PHASE_2_1_SPEC.md) / [docs/PHASE_2_2_SPEC.md](docs/PHASE_2_2_SPEC.md) / [docs/PHASE_2_3_SPEC.md](docs/PHASE_2_3_SPEC.md) / [docs/PHASE_2_4_SPEC.md](docs/PHASE_2_4_SPEC.md) / [docs/PHASE_2_5_SPEC.md](docs/PHASE_2_5_SPEC.md)
  - [docs/PHASE_S1_SPEC.md](docs/PHASE_S1_SPEC.md) / [docs/PHASE_S2_SPEC.md](docs/PHASE_S2_SPEC.md) / [docs/PHASE_S3_SPEC.md](docs/PHASE_S3_SPEC.md) / [docs/PHASE_S4_SPEC.md](docs/PHASE_S4_SPEC.md) / [docs/PHASE_S5_SPEC.md](docs/PHASE_S5_SPEC.md) / [docs/PHASE_3_SPEC.md](docs/PHASE_3_SPEC.md) / [docs/PHASE_3_5_SPEC.md](docs/PHASE_3_5_SPEC.md) / [docs/PHASE_4_1_SPEC.md](docs/PHASE_4_1_SPEC.md) / [docs/PHASE_4_2_SPEC.md](docs/PHASE_4_2_SPEC.md) / [docs/PHASE_4_2_5_SPEC.md](docs/PHASE_4_2_5_SPEC.md) / [docs/PHASE_4_3_SPEC.md](docs/PHASE_4_3_SPEC.md) / [docs/PHASE_4_4_SPEC.md](docs/PHASE_4_4_SPEC.md) / [docs/PHASE_4_4_5_SPEC.md](docs/PHASE_4_4_5_SPEC.md) / [docs/PHASE_4_5_SPEC.md](docs/PHASE_4_5_SPEC.md)
  - [docs/PHASE_4_6_SPEC.md](docs/PHASE_4_6_SPEC.md)（セキュリティ＆サンドボックス強化・静的 PIE）/ [docs/PHASE_4_7_SPEC.md](docs/PHASE_4_7_SPEC.md)（`random`/`tty` 権限・`cap.last_error`・`--explain`・`--record`/`--replay`・`.jotmap`）/ [docs/PHASE_4_7_5_SPEC.md](docs/PHASE_4_7_5_SPEC.md)（全コードベース総点検・RSS 回復）/ [docs/PHASE_4_8_SPEC.md](docs/PHASE_4_8_SPEC.md)（実用標準ライブラリ 6 種＋ゼロ libc 実戦アプリ 4 本）/ [docs/PHASE_4_8_5_SPEC.md](docs/PHASE_4_8_5_SPEC.md)（完全純 `.jots` 自己ホストツールチェーン完結）/ [docs/PHASE_4_9A_SPEC.md](docs/PHASE_4_9A_SPEC.md)（検証済み動的再構成バイナリ `jot::MorphEngine`＋ライブ対比デモ）/ [docs/PHASE_4_9B_SPEC.md](docs/PHASE_4_9B_SPEC.md)（フリースタンディング `elf-kernel` ＆ 検証済みマイクロカーネル `jot-os` on QEMU x86-64）/ [docs/PHASE_4_10A_SPEC.md](docs/PHASE_4_10A_SPEC.md)（全ターゲットビルドの 100% 脱 C++ 化・純 `.jots` `elf-kernel` 統合）/ [docs/PHASE_4_10B_SPEC.md](docs/PHASE_4_10B_SPEC.md)（純 `.jots` 3 段階ハイブリッド機械語検証器 `jothybrid` ＆ HMAC-SHA256 Merkle 証明キャッシュ）/ [docs/PHASE_4_10C_SPEC.md](docs/PHASE_4_10C_SPEC.md)（`proc`＋封印 W^X `exec`・純 `.jots` `jotrun` / `jotmorph` / 統合 `jot` CLI）/ [docs/PHASE_4_10D_SPEC.md](docs/PHASE_4_10D_SPEC.md)（極小 C++ ジェネシス種 `jot_genesis`・純 `.jots` テストランナー `jottest` / `jot test`・ゼロ C++ `bootstrap_pure`）/ [docs/PHASE_4_11_SPEC.md](docs/PHASE_4_11_SPEC.md)（純 `.jots` WebAssembly バックエンド `jotc_wasm` / `JOT-WASM-CERT/1` ＆ ブラウザ上で動く自己合成 `jot OS`）/ [docs/PHASE_4_12_SPEC.md](docs/PHASE_4_12_SPEC.md)（真の自律知能を持つ `jot OS`：純 `.jots` SSA-DAG 進化的合成脳 MAP-Elites＋UCB1・標準ライブラリ VFS・ループバック限定 Ollama 中継＆任意 AI 反例駆動自動修復ループ）/ [docs/PHASE_4_13_SPEC.md](docs/PHASE_4_13_SPEC.md)（階層的自己最適化 OS コア：純 `.jots` Macro Governor × 3 Micro 自律書換器・動的グローバル WCET 予算分割・3×8 レジーム構造アーカイブ・5 段ゼロトラスト検証ゲート・System 2 エスカレーションフック）/ [docs/PHASE_4_14_SPEC.md](docs/PHASE_4_14_SPEC.md)（API キー不要サブスク AI 連携 `tools/jotbridge.jots`［ループバック CLI ブリッジ `claude`/`codex`/`gemini` ＋ ゼロトラスト MCP JSON-RPC 2.0 サーバ］・検証済み 3 ライブラリ `lib/{gfx2d,audio,ui}.jots`・実用アプリ ABI v2［256×256＋キーボード＋44.1 kHz WebAudio］・System 2 自動修復接続）/ [docs/PHASE_4_15_SPEC.md](docs/PHASE_4_15_SPEC.md) / [docs/PHASE_4_15B_SPEC.md](docs/PHASE_4_15B_SPEC.md) / [docs/PHASE_4_15C_SPEC.md](docs/PHASE_4_15C_SPEC.md)（統合インテリジェント `jot OS` デスクトップ：純 `.jots` 4 タスクマルチタスク・Capability IPC・FIPS 180-4 SHA-256 永続 Vault カーネル `os/jot_os_desk.jots`＋独自デザインのフルスクリーンデスクトップ［左コマンドレール＋下部ステータス帯＋4 テーマ切替］・右クリックメニュー・マスター音量ミキサ・グラフ付き Resource Monitor・30+ コマンド＆パイプ対応 Terminal・ブラウザ↔ローカル PC ドラッグ＆ドロップ／クリップボード連携・既存 AI 自動検出 **AI Hub**・ハードウェア／I/O 認識 **Devices & I/O**・3 曲バックグラウンド音楽プレイヤー `examples/app_os_music.jots`・Files / Notes / Breakout / Wave Synth / Calculator）

## 現在の到達点（Phase 2.1〜2.5 ＋ Stage 1 セルフホスト ＋ Phase 3 / 3.5 ＋ Phase 4.0〜4.10D 脱 C++ 完結 ＋ Phase 4.11〜4.15C 完了）

- **セキュリティ・サンドボックス・因果的説明性（Phase 4.6〜4.7.5）**：Linux `elf-exe` は Stage 0 / Stage 1 とも **静的 PIE（`ET_DYN`・インタプリタ／再配置なし・フル ASLR）**、`pe-exe` は `.rdata` IAT／`NO_SEH`／ガードページ付き。`jot run --sandbox <dir>`（パス脱出・シンボリックリンク・予約デバイス名を拒否する封印 FS）と `jot build --sandbox` / `--net-loopback-only` / `--env-allow` / `--max-parallel-threads`（実行ファイルに焼き込み）、新権限 `random`（OS CSPRNG）/ `tty`（raw モード）と `cap.last_error()`。`jot view --explain [--json]` が各検証層の証明出自・WCET クリティカルパス・インライナ判断を説明し、`jot run --record <trace.jotlog>` / `--replay` が `JOT-TRACE/1` 能力トレースで決定論的再実行、`jot build --emit-map` が `.jotmap`（PC → `file:line`）で実行時フォールトを行に帰属、Stage 1 は `--diag` で `JOT-S1-CERT/1` の失敗理由と PC を表示。Phase 4.7.5 で lib / ランタイム / 検証器を総点検（`jot verify examples/app_realtime_physics_sim.jots --no-cache` 数分 → 数秒）
- **型・制御フロー・言語表現力（Phase 2.1〜4.3）**：全スカラ型＋ SIMD、`@type struct`（ネストパス＆固定長配列 `array<T,K>`＋動的 `%k` 境界証明）/ `enum`（最大 64 `@type`）、`utf8("...")` 文字列リテラル、`local.buf<T,N>` 検証済みローカル領域、12 引数 `@axiom`/`@fn`、`wave.if` / `switch` / `while`、検査付き除算、自動スピルフレーム、`@module` + `call.direct`、ソース位置付き診断（Stage 0 `file:line:col` / Stage 1 `--diag`）
- **純粋 `.jots` `@import` 標準ライブラリ `lib/` 18 モジュール（Phase 4.3〜4.14）**：外部 `libm`/libc なしの `lib/math.jots`（`sin`/`cos`/`exp`/`log`/`atan2` の `f64` が実測 **1 ULP `<= 2.22e-16`**、`pow` は約 `1.2e-15`、契約は全関数 `f64` 相対誤差 `<= 1e-12`／`f32` `<= 1e-6`）・`lib/prng.jots`・`lib/strconv.jots`・`lib/bytes.jots`・`lib/sort.jots`・`lib/dynvec.jots`・`lib/json.jots`（RFC-8259 検証・抽出パーサ＋文字列エスケープ・200,027 ケースファズ済）・`lib/ecs.jots`（世代付きハンドル SoA ECS）・`lib/spatial.jots`（決定的 O(N) 3D Uniform Grid CSR）に加え、Phase 4.8 で **実用暗号・圧縮・画像・HTTP・WAL・CLI の 6 モジュール**（`lib/crypto.jots` [定数時間 SHA-256/HMAC/HKDF/ChaCha20-Poly1305 AEAD・RFC 6234/4231/5869/8439 準拠]、`lib/deflate.jots` [RFC 1950/1951 圧縮＆Stored/Fixed/Dynamic 全 3 ブロック展開・CRC-32/Adler-32]、`lib/png.jots` [RFC 2083 RGB24 PNG 適応フィルタエンコード＆全 5 フィルタ/複数 IDAT デコード]、`lib/http.jots` [HTTP/1.1 パーサ＋Base64]、`lib/kv.jots` [CRC-32 WAL＋オープンアドレス索引＋トーンテイル回復]、`lib/cli.jots`）、さらに Phase 4.14 で **ブラウザ実用アプリ向け 3 モジュール**（`lib/gfx2d.jots` [2D プリミティブ＋5×7 ビットマップフォント]、`lib/audio.jots` [12-TET 波形シンセ＋ADSR＋飽和ミキサ]、`lib/ui.jots` [キーボード・ポインタ・ボタン UI]；計 9 モジュールを SHA-256 検証済みブラウザ VFS に搭載）をコンパイラ無改修で追加（全 18 モジュール Stage 0＋Stage 1 両認証）
- **リアルタイム・ゲーム／物理エンジン基盤 ＆ AI 開発体験強化（Phase 4.5）**：[AGENTS.md](AGENTS.md)＋[skills/jot/SKILL.md](skills/jot/SKILL.md) 同梱、単一関数局所検証 `jot verify --only <fn>`（0.7 s・`jot.verify.only/1` / Stage 1 `--verify --only`）、Stage 0/1 `@fn` 関数跨ぎインライニング、常駐マルチコア並列プール（独立 `pe-exe` **0.75 µs/回 [~110× 高速化]**）、ハードリアルタイム 3D 物理カーネル `ecs_physics_step_f32`（x86-64 / Stage 1 / ARM64 全 WCET＋`zero_alloc` 認証）、GPU 広域衝突 `gpu_physics_broadphase_f32`（RTX 3070 Ti **182.6 Gpair/s**・`GpuRtBridge` 60/60 フレーム p50 251.9 µs）、ゼロ libc 物理アプリ `app_realtime_physics_sim`（35 KB・4,096 体 **298.9 µs/frame [3,345 FPS]**・全スレッド数＆両 OS ビット一致）
- **実用 OS I/O・動的アリーナ・ネットワーク・封印 FFI・マルチコア並列 ＆ ゼロ libc 実アプリ（Phase 4.4）**：封印ゲート経由のストリーミング FD I/O（64 ハンドル・`stat`/`mkdir`/`readdir`/`remove`）・`stderr`/`env`/`sleep`・ハンドルベース `DynArena`（最大 4 GiB・UAF ゼロ）・TCP/UDP ソケット・許可リスト制封印 Outbound C-FFI・決定論的マルチコア並列 `cap.parallel_for`（Win `CreateThread` / Linux 生 `clone`+`futex`）。Stage 1 (`jotc3`) 単独ビルドの実アプリ 3 本：**HTTP/1.1＋JSON サーバ**（48 KB・**Linux 21,660 req/s**・Colab 6,901 req/s・Win Python 比 10.6×）、**NDJSON ストリーミング解析**（40 KB・Python 比 4.7×）、**マルチコア並列モンテカルロ**（38 KB・**Win 14.38× / Linux 13.74× / Colab 8-vCPU 6.81×・全スレッド数ビット完全一致**）
- **実用ショーケースアプリ（コンパイラ無改造・純粋 `.jots`・ゼロ libc・Stage 0＋Stage 1 両認証）**：
  - [examples/app_sci_navier_stokes_2d.jots](examples/app_sci_navier_stokes_2d.jots)（39 KB）：2D 非圧縮性 Navier-Stokes 流体ソルバ（Taylor-Green 2 次収束 `L2=5.27e-5`・二重渦合体 384×384 カラー PPM・並列 T=1..24 完全一致）
  - [examples/app_3d_viewer.jots](examples/app_3d_viewer.jots)（63 KB）：Z-Buffer＋Blinn-Phong＋投影影 3D ラスタライザ＆内蔵 HTTP インタラクティブ 3D ビューア（`scene` 4,098 tris **493 FPS**・`torus` **1,006 FPS**・HTTP 配信 **142 FPS**）
  - [examples/app_tetris.jots](examples/app_tetris.jots)（55 KB）：7-Bag＋SRS＋ゴースト＋ホールド＋AI ボット（120 手 45 行・10 テトリス・5 ms）＆内蔵 HTTP ブラウザ対戦サーバ
  - **Phase 4.8 実戦ゼロ libc アプリ 4 本（全種 40〜68 KB・Stage 0＋Stage 1 両認証・クロス OS 出力バイト一致）**：[examples/cli_zpack.jots](examples/cli_zpack.jots)（RFC 1950 DEFLATE/zlib＋PNG ツール・1 MiB 展開 **360 MB/s Win / 353 MB/s Linux [C `zlib` 比 1.1〜1.2×]**、Stage 1 でも **318–319 MB/s**・圧縮 64–67 MB/s [`zlib -6` 比 ~2×]）、[examples/app_aead_chat.jots](examples/app_aead_chat.jots)（`net_poll` 多重化＋CSPRNG＋HKDF＋ChaCha20-Poly1305 暗号チャットリレー）、[examples/app_kvdb.jots](examples/app_kvdb.jots)（`fs_sync`/`fs_rename`/`fs_truncate` クラッシュ耐性 ACID WAL KV DB）、[examples/app_tty_tetris.jots](examples/app_tty_tetris.jots)（Raw TTY 対話＆決定論 `--script` テトリス）
- **メモリ安全とホスト連携コンテナ**：`ScopedVaArena` と借用／非重複／2冪証明、検証済み `stdlib/`（`Vec` / `Str` [320B `@const` UTF-8 DFA] / `HashMap` / `RingBuf` / Shell & 8-bit LSD Radix ソート）
- **Capability I/O**：`@cap.grant(stdio, fs_read, fs_write, clock, args, watchdog, env, alloc, net, parallel, ffi, random, tty)` と封印ゲート、`SupervisoryWatchdog` 監視下の `jot run`
- **スタンドアロン AOT**：`jot build` が外部リンカなしで `.dll` / `.obj` / `.o` / `.so` / `elf-exe`（x86-64・AArch64）/ `.ptx` と C23 / Rust FFI を出力（検証済み純粋ユニットのみ）
- **スタンドアロン実行バイナリ（Phase S1〜4.4）**：`jot build --format pe-exe / elf-exe` が CRT / libc・外部リンカなしの Windows `.exe`（`kernel32.dll` のみ＋`net` 付与時のみ動的 `ws2_32`）と Linux 静的 ELF（x86-64・AArch64）を出力（`@import` 最大 256 ファイル・最大 2,047 関数対応）
- **Stage 1 自己ホスト最適化コンパイラ＋独立 Minimal TCB 検証器（Phase S3〜4.5）**：100% 純粋 `.jots` 記述のネイティブ最適化コンパイラ [stage1/jotc.jots](stage1/jotc.jots)（`4 MiB` VA アリーナ・最大 2,047 関数対応・Phase 4.5 フルパリティ・`@fn` インライナ・独立 Minimal TCB 検証器 `JOT-S1-CERT/1`＋静的 WCET 証明・`--verify`/`--only`/`--diag`・`pe-exe`/`elf-exe`/`dll`/`elf-so` 出力）が `jot0 → jotc1 → jotc2 → jotc3` で Windows / Linux 共通の **`SHA-256(jotc2) == SHA-256(jotc3)`** ＆ Linux **Peak RSS 612–616 KiB（`fft_radix4_f32`・予算 768）／1,608 KiB（自己コンパイル・予算 1,800）** を達成（拡張ランタイム blob の LZ77 圧縮・Phase 4.7.5）
- **完全純 `.jots` 自己ホストツールチェーン完結（`stage1/jotc` ＋ `tools/` 14 ツール・Phase 4.8.5〜4.14）**：Stage 1 核 [stage1/jotc.jots](stage1/jotc.jots)（9 ファイル・612–628 / 1,608 KiB RSS・`jotc2 == jotc3` 不動点）を無劣化維持したまま、全ツール・全ターゲットバックエンド（x86-64 / ARM64 / GPU PTX / WebAssembly 1.0）・独立 TCB・3 段階ハイブリッド検証器・実行・ライブ換装・ブラウザ OS サーバ・API キー不要サブスク AI ブリッジ＆MCP サーバ・統合 CLI・自己テストランナーまで **全 15 純 `.jots` ゼロ libc プログラム（30 PE/ELF バイナリ Win/Linux クロス OS バイト完全一致）** を完結。極小 C++ ジェネシス種 [src/jot_genesis_main.cpp](src/jot_genesis_main.cpp)（10 ファイル・`src/` 全体の約 **22.6–23.3% [-77% 削減]**、Linux 追加リンク依存 0）から起動し、`jotc1 → jotc2 == jotc3` 確立直後に全 C++ バイナリを破棄した状態で全 15 純 `.jots` バイナリ構築＆11 スイート自走テスト（`jot test`）を完遂する **`scripts/bootstrap_pure.{ps1,sh}`** を確立：
  - [tools/jotfmt.jots](tools/jotfmt.jots)（96 KB）：全 125 `.jots` ファイルで Stage 0 `jot fmt` / `jot.fmt/1` JSON / `.jotb` 双射 / `JOTB/1` Merkle ルート完全一致
  - [tools/jotview.jots](tools/jotview.jots)（183 KB）：Human-View Projector（`text`/`md`/`json`）＋ `--explain [--json]`（C++23 監査ビュー・インライナ決定・外部 witness 統合）
  - [tools/jotbuild.jots](tools/jotbuild.jots)（389 KB）：x86-64 フルパリティ AOT ビルダー（`--sandbox`/`--net-loopback-only`/`--env-allow`/`--max-parallel-threads` `ExePolicy` 動的封印＋`--emit-map` `JOT-MAP/1`＋`--emit-c-header`/`--emit-rs`＋**Phase 4.10A ゼロリンカ・ベアメタル `--format elf-kernel`［`jot_os_pure.elf` クロス OS バイト一致＆実 QEMU 11.2 ブート＋W^X `#PF` 捕捉実証］**＋**Phase 4.10C `proc` [ops `64..68`] / 封印 W^X `exec` [ops `69..71`] ランタイム**）
  - [tools/jotverify.jots](tools/jotverify.jots)（275 KB）：ソース IR の静的検証器。`verify_ir` 契約＋`@type`＋`*_at`/支配ガード/`parallel.race_write`＋Higham FP＋**純 `.jots` 1-UIP CDCL SAT / Strashed AIG / QF_BV SMT 検証器**（全 74 リポジトリユニット＋自己検証 PASS、反例付き静的遮断；`jotc_wasm` で無改修 `jotverify.wasm` 化済）
  - [tools/jothybrid.jots](tools/jothybrid.jots)（445 KB・**Phase 4.10B**）：**純 `.jots` 3 段階ハイブリッド機械語検証器（`JOT-HYBRID/8` 相当）＆ HMAC-SHA256 Merkle 証明キャッシュ**
  - [tools/jotrun.jots](tools/jotrun.jots)（252 KB・**Phase 4.10C**）：**純 `.jots` サンドボックス実行・Watchdog・双方向 `JOT-TRACE/1` 記録／再生ランナー**
  - [tools/jotmorph.jots](tools/jotmorph.jots)（194 KB・**Phase 4.10C**）：**純 `.jots` 検証済み動的再構成エンジン（`--bench` / `--demo`）**
  - [tools/jot.jots](tools/jot.jots)（66 KB・**Phase 4.10C〜4.11**）：**統合純 `.jots` `jot` CLI ドライバ**（`fmt` / `view` / `verify` / `hybrid` / `build` [`pe-exe`/`elf-exe`/`elf-kernel`/`arm64`/`ptx`/`wasm`] / `run` / `morph` / `os` / `test` / `help` / `version`）
  - [tools/jottest.jots](tools/jottest.jots)（108 KB・**Phase 4.10D**）：**純 `.jots` 自走テストランナー（`jot test`・11 スイート・70 項目）**
  - [tools/jotc_wasm.jots](tools/jotc_wasm.jots)（224 KB・**Phase 4.11**）：**ゼロ LLVM 純 `.jots` WebAssembly 1.0 コンパイラ＆独立 `JOT-WASM-CERT/1` Minimal TCB**（71 ユニット `.wasm` クロス OS バイト一致・42 カーネル/例ネイティブビット一致・**自己 `.wasm` 化不動点 `jotc_wasm.wasm` [174 KB]＋無改修 `jotverify.wasm` [188 KB]** 実証）
  - [tools/jotos.jots](tools/jotos.jots)（66 KB・**Phase 4.11〜4.12**）＆ [os/jot_os_browser.jots](os/jot_os_browser.jots)＋[os/brain/](os/brain/)（`jot_os_browser.wasm` 134 KB）＆ [os/jot_os_opt.jots](os/jot_os_opt.jots)＋[os/opt/](os/opt/)（`jot_os_opt.wasm` 60.8 KB・**Phase 4.13**）＋ [web/](web/)：**自律知能 ＆ 階層的自己最適化 `jot OS`**（ベアメタル `kernels/os_sched_ipc.jots` 共有・同一ダイジェスト `2166bcecb1a390e9`・純 `.jots` 非テンプレート SSA-DAG 合成脳による 8×8 MAP-Elites＋UCB1 探索と、純 `.jots` Macro Governor［6 レジーム分類・動的グローバル WCET 分割・4 戦略 UCB1・3×8 レジーム構造アーカイブ・System 2 エスカレーション］× 3 Micro 自律書換器［`Micro-Scheduler` 5 種・`Micro-IPC Router` 6 種・`Micro-Compute Stream` 6 種＝計 17 構造］による不変 L0 `@axiom` 下でのライブ自己書換・5 段ゼロトラスト検証・実測 **1.17×〜4.71×** 高速化［実ブラウザ 1.58× / 0 ドロップフレーム］・5/5 妨害拒否をゼロ CDN ブラウザデスクトップで完結）
  - [tools/jotbridge.jots](tools/jotbridge.jots)（80 KB・**Phase 4.14**）：**API キー不要・純 `.jots` サブスク AI CLI ブリッジ（`--serve`）＆ ゼロトラスト MCP JSON-RPC 2.0 サーバ（`--mcp`）**（`claude`/`codex`/`gemini` をシェル非経由直接 `cap.proc_spawn`＋ツール無効/read-only 起動、`jotos --ollama-port` 経由で自動検出し、Phase 4.13 System 2 エスカレーション自動修復および実用アプリ ABI v2［256×256＋キーボード＋44.1 kHz WebAudio：`examples/app_os_{breakout,synth,calc}.jots`］へ接続；MCP ツール `jot_app_abi`/`jot_verify`/`jot_compile_wasm`/`jot_push_app` で外部エージェントから直接検証・ライブ投入）
  - [os/jot_os_desk.jots](os/jot_os_desk.jots)（`jot_os_desk.wasm` 12.2 KB・**Phase 4.15A–4.16C**）＋ [os/jot_browser_shield.jots](os/jot_browser_shield.jots)（`jot_browser_shield.wasm` 5.33 KB・4 検証器全通過の純 `.jots` ゼロトラスト HTML サニタイザ＆URL 検問）＋ [examples/app_os_starfighter.jots](examples/app_os_starfighter.jots)（HD `640×360` 3D アーケード・12.9 KB Wasm・200 µs/frame・4 検証器全通過）＋ [examples/app_os_music.jots](examples/app_os_music.jots)（3 曲入り純 `.jots` 音楽プレイヤー・4 検証器全通過）＋ [web/os_sys.js](web/os_sys.js) / [web/desk.js](web/desk.js) ＋ `.github/workflows/pages.yml` ＋ `scripts/run_os_demo.{ps1,sh}`：**GitHub Pages 静的公開対応・日常使いできる統合インテリジェント `jot OS` デスクトップ環境**（ベアメタル `kernels/os_sched_ipc.jots`＋`lib/crypto.jots` 共有の 4 タスクマルチタスク・失効可能 Capability IPC・FIPS 180-4 SHA-256 永続 Vault カーネルの上で、ルート URL `/` から即起動する独自デザイン［左コマンドレール＋下部ステータス帯＋4 テーマ切替＋全辺リサイズ対応ウィンドウ＋GPU 合成マイクロアニメーション］を提供。内部言語 `.jots` を前面に出さず、Wasm 完結マルチタブ **jot Browser**［純 `.jots` Web Shield・Okapi BM25F＋Wikidata 公式 URL フェデレーテッド検索・YouTube Hub（動画検索＆16:9 サムネ＆即再生）・ネイティブ GitHub ビューア・XSS Lab］・HD ワイド ABI v3［`640×360` 60 FPS］・実ハードウェアゲームパッド HID・スピーカー／イヤホン出力切替・右クリックメニュー・マスター音量＆VU メータ・**Resource Monitor**・30+ コマンド **Terminal**・ローカル PC 同期・自然なマルチターン会話＋Stop/編集＋会話内ビルド／パッケージ管理を備える **AI Assistant**・**Devices & I/O**・**Music Player**・**Starfighter HD**・**Files**・**Notes** が 60 FPS・0 dropped frames で同時稼働し、`/home`・ブックマーク・動画履歴・導入パッケージを SHA-256 Vault 経由でリロード後も安全復元）
  - [tools/jotc_ptx.jots](tools/jotc_ptx.jots)（305 KB）：ゼロ SDK NVIDIA GPU PTX コンパイラ＆独立 `JOT-PTX-CERT/1` TCB（全 9 カーネル × `sm_75..89` 36/36 PTX バイト完全一致・RTX 3070 Ti 実機実行済・変異ファズ 30,200 件差異 0）
  - [tools/jotc_arm64.jots](tools/jotc_arm64.jots)（408 KB）：ゼロリンカ AArch64 NEON コンパイラ＆独立 `JOT-ARM64-CERT/2` TCB（`Arm64WcetAnalyzer` 含む）＋ `EM_AARCH64` `elf-obj`/`elf-so`/`elf-exe`（全 35 ユニット・カーネル `cert_digest`/WCET/エミュレータ完全一致・86 ELF バイト一致）
- **検証済み動的再構成バイナリ（Software-Defined Certified Silicon / `jot::MorphEngine`・Phase 4.9A）**：固定 L0 `@axiom`（`axiom_digest` 固定）のもとで実行時ワークロード（選択率・ワーキングセット・リアルタイム負荷）に応じてバックグラウンドで特化 AVX2（`kernels/morph/` 純粋 `.jots` 8 カーネル・全種 Stage 0＋Stage 1 両認証・`vmovmskps` 抽出）を再合成 → `verify_ir`＋`JOT-CERT/6`＋`JOT-HYBRID/8` → `RW→RX` 封印 → ロックフリー原子ホットスワップ＆安全回収（`jot morph --bench`：`StreamFilter` 1% **1.84× [21.8 GB/s]** / 98% **1.18–1.20×**、`CacheTriad` 4–16 MiB **1.52–1.76×** [ライブ換装 **5.9 ms Linux / 11.3 ms Win**]、`RealTimeWave2D` **2.78–3.51×**・**0 ドロップフレーム**・不正候補 5/5 ライブ拒否、`jot morph --demo --port 0` でゼロ CDN ブラウザ対比ダッシュボード提供）
- **フリースタンディング `L3 @silicon` ＆ 検証済みマイクロカーネル（`jot-os` on QEMU x86-64・Phase 4.9B）**：`jot build --format elf-kernel`（[src/jot_kernel_emit.hpp](src/jot_kernel_emit.hpp)）が外部リンカ／GRUB／libc ゼロで直接 QEMU 起動可能な静的 ELF64（PVH `XEN_ELFNOTE_PHYS32_ENTRY`＋Multiboot2＋`.note.jot.cert`＋4 KiB 厳格 W^X ページング＋前後ガードページ＋256-Entry 64-bit IDT＋100 Hz PIT 割込＋COM1＋Ring-0 AVX2＋許可リスト制封印 Ring-0 HAL `__jot_hal_dispatch`）を合成。純粋 `.jots` の `.text` 機械語は `JOT-CERT/6`＋`JOT-HYBRID/8` を無緩和のまま特権命令ゼロで通過。WCET 保証スケジューラ／Capability IPC／PMM 核 [kernels/os_sched_ipc.jots](kernels/os_sched_ipc.jots)（Stage 0 `28,476/40,000`・Stage 1 `jotc2` `27,305/40,000` `zero_alloc` 両認証）と完全マイクロカーネル [examples/jot_os_kernel.jots](examples/jot_os_kernel.jots)（31,248 B・Win/Linux バイト完全一致）が実 QEMU 11.2 x86-64 で約 0.45 s 起動し、W^X・PIT 割込・Ring-0 AVX2・MMIO/ポート拒否・PMM・Capability IPC 拒否・W^X `#PF` フォルト捕捉まで全実証
- **品質担保・Dual-OS CI（Phase 4.4.5〜4.15A）**：Windows MSVC（`/W4 /WX`）＆ Linux GCC 13（`-Wall -Wextra -Werror`）の両環境で **警告 0・63/63 敵対的スイート（`--suite <N>` 対応）・3,607 Win / 3,604 Linux `--review` 検査全通過**＋極小ジェネシスからの純 `.jots` 自走ブートストラップ `scripts/bootstrap_pure.{ps1,sh}`（15 バイナリ・11 スイート）全通過、GitHub Actions（[.github/workflows/ci.yml](.github/workflows/ci.yml)）で push / PR を自動ゲート化し、`--review` 全走査は週次＋手動実行ジョブ
- **純粋 `.jots` HPC・AI カーネル 11 種（Phase 3 / 3.5）**：`gemm_f32`（**Core i7-12700K 8 P-core で 950.4 GFLOP/s**・6,144 B 検証済 DLL・EPYC `256³` OpenBLAS 超え）、`flash_attn_tile_f32`（4 クエリ K/V 再利用・0 B 追加ヒープ）、`fft_radix4_f32`（64K で FFTW3 の 87.6%）、`q8_gemm_f32` / `q8_gemv_f32`（#1）、`softmax_f32`（PyTorch 比 2.06×）、`rmsnorm_f32`（PyTorch 比 11.5×）、`triad_nt_f32`（#1）、`stencil_heat2d_f32`、`spmv_csr_f32`、`gemv_f32`
- **ハードリアルタイム核（Phase 4.0 / 4.1）**：`req proof.zero_alloc()` と `req proof.wcet_cycles(N)` を Stage 0 / Stage 1 / ARM64（`JOT-ARM64-CERT/2`）の独立マシン語 WCET 解析器が静的検証。純粋 `.jots` カーネル 3 種（`rt_pid_control_f32` 2.46 µs #1・`rt_rigid_step_f32`・`rt_audio_biquad_f32`）と [src/jot_realtime.hpp](src/jot_realtime.hpp)（`RtClock` / `RtTripleBuffer` / `RtFixedStep` / `RtFramePacer`、4 kHz 1,000 フレーム **0 デッドライン逸脱**）
- **ゼロ CUDA SDK・GPU PTX バックエンド＆独立 GPU TCB（Phase 4.2 / 4.2.5）**：ゼロ `nvcc`・ゼロ LLVM で PTX 7.0+ を直接合成し、独立 `JOT-PTX-CERT/1`（[src/jot_ptx_tcb.hpp](src/jot_ptx_tcb.hpp)：バリア一様性・32 バンク衝突フリー・シェアードメモリ境界・WCET）＋CTA/ワープエミュレータ＋動的 `libcuda.so.1`/`nvcuda.dll` 実機実行・`GpuRtBridge`（[src/jot_cuda_runtime.hpp](src/jot_cuda_runtime.hpp)）を提供（**RTX 3070 Ti GEMM `4,145 GF/s`・Reduce `556 GB/s` [91.4% 理論帯域]**、**Colab Tesla T4 GEMM `2048³` `2,095 GF/s` [4.43×]・Reduce `288 GB/s` [90.0%]・5 カーネル PTX ビルド 19 ms [nvcc 比 39.1×]**、100 万剛体 139.4 µs [PyTorch 比 4.56×]、41/41 実機ビット一致）
- **クロス ISA（ARM64 ゼロリンカ AOT＋QEMU 独立実証）**：純粋計算ユニット＋全 14 CPU カーネルを汎用 `@wave` → AArch64 NEON（認証リテラルプール・`elf-obj`/`elf-so`/`elf-exe`・`JOT-ARM64-CERT/2` 静的 WCET）で合成し、Colab `qemu-aarch64-static` 8.2.2 上でゼロ libc ARM64 `elf-exe` の独立実機実行を実証

## Stage 0 / Stage 1 クイックスタート（Windows x86-64 / MSVC）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1        # bin\jot.exe + bin\jot_tests.exe（/W4 /WX、中間生成物ゼロ）
.\bin\jot_tests.exe --review                                    # 63 スイート + 3,607 Win / 3,604 Linux レビュー検査（--suite <N> で単体実行可）

# 極小 C++ ジェネシス種 (src/jot_genesis_main.cpp) からの完全脱 C++ ブートストラップ + 全 11 純 .jots スイート自走
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 -OutDir bin\pure

# ブラウザ上で動く自己合成 jot OS（純 .jots Wasm コンパイラ＆OS をビルドしてローカル起動）
powershell -ExecutionPolicy Bypass -File scripts\build_os_web.ps1 -ToolsDir bin\pure -OutDir bin\web
.\bin\pure\jot.exe os --demo --port 8780 --web-dir bin\web

# Stage 1 自己ホスト 3 段不動点ブートストラップ（jot0 -> jotc1 -> jotc2 -> jotc3）
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_stage1.ps1

# verify: parse → .jots/.jotb 双射 → verify_ir → Minimal TCB (JOT-CERT/6) → 3 段階ハイブリッド検証 (JOT-HYBRID/8)
.\bin\jot.exe verify stage1\jotc.jots
# view: 片方向 Human-View Projector（C++23 監査コード・生存区間・ポートモデル・出自マップ・x86-64 / ARM64 比較）
.\bin\jot.exe view stdlib\hashmap_u64.jots --arch both
# run: Capability サンドボックス + SupervisoryWatchdog 下での実行
.\bin\jot.exe run examples\cap_stdio_clock_report.jots --allow stdio,clock --timeout-ms 1000
# run: 封印サンドボックス + 決定論的記録／再生（JOT-TRACE/1）
.\bin\jot.exe run examples\cap_stdio_clock_report.jots --allow stdio,clock --sandbox .\work --record clock.jotlog
.\bin\jot.exe run --replay clock.jotlog
# view --explain: 各検証層がなぜ通ったか（証明出自・WCET クリティカルパス・インライナ判断）
.\bin\jot.exe view kernels\rt_pid_control_f32.jots --explain
# build: スタンドアロン AOT（外部リンカ不要）+ C / Rust FFI
.\bin\jot.exe build examples\dot_f64.jots --format dll -o dot_f64.dll --emit-c-header dot_f64.h --emit-rs dot_f64.rs
.\bin\jot.exe build examples\dot_f64.jots --format elf-obj --arch arm64 -o dot_f64_arm64.o
# build: スタンドアロン実行バイナリ（Linux 用は --format elf-exe）
.\bin\jot.exe build examples\cli_file_hash.jots --format pe-exe -o jothash.exe --emit-map; .\jothash.exe README.md   # + jothash.exe.jotmap
# build: ゼロリンカ・ベアメタル ELF64 マイクロカーネル（QEMU x86-64 直接起動可）
.\bin\jot.exe build examples\jot_os_kernel.jots --format elf-kernel -o jot_os.elf --emit-map
# morph: 検証済み動的再構成ベンチ（静的バイナリ vs ライブ換装＋5種不正注入拒否）＆ブラウザ視覚デモ
.\bin\jot.exe morph --bench
.\bin\jot.exe morph --demo --port 0
# bench: 全ユニット認証・正当性・実測比較（phase2_5 / phase_s1 / phase_s2 / phase_s3 自己ホスト不動点含む）
.\bin\jot.exe bench --json
```

Linux（Ubuntu 24.04 / GCC 13+）では `bash scripts/build_linux.sh` で `bin/jot` / `bin/jot_tests` を生成し、`jot build --format elf-so` の `.so` を `dlopen` で直接ロードできます。
