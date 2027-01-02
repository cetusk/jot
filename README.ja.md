<p align="center">
  <img src="docs/assets/jot-banner.svg" alt="jot" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>日本語</strong> · <a href="CHANGELOG.ja.md">変更履歴</a> · <a href="https://cetusk.github.io/jot/">Live jot OS (GitHub Pages)</a>
</p>

# jot

**jot** は、**AI（LLM・プログラム合成エージェント）による生成・最適化・自動修復に適した設計**を採る **4 層合成言語および自己ホスト・ネイティブツールチェーン** です。仕様契約（`L0 @axiom`）と低レベル最適化（`L1 @topology` → `L2 @wave` → `L3 @silicon`）を明確に分離し、生成された機械語を独立した極小検証器（Minimal TCB）で監査します。

外部のコンパイラ基盤（LLVM など）や外部リンカに依存せず、**x86-64 AVX2 / AVX-512F**・**ARM64 NEON**・**RISC-V 64（`RV64GC` + `RVV 1.0`）**・**NVIDIA PTX**・**Vulkan SPIR-V 1.3**・**WebAssembly 1.0** へ直接出力します。C / C++ / Rust / Fortran や GCC / Clang といった成熟した汎用エコシステムを置き換えるのではなく、**表現範囲と IR を意図的に絞ることで「AI にとって生成・修正しやすい正規化表現」「機械語レベルの独立検証」「軽量な自己ホスト」を両立させる**という別の設計点を探求しています。

---

## 設計思想

<p align="center">
  <img src="docs/assets/readme-architecture.svg" alt="jot 4-layer synthesis pipeline and independent Minimal TCB architecture" width="100%">
</p>

1. **AI による生成・反例駆動修復に適した言語構造**
   - 糖衣構文・暗黙型変換・演算子優先順位を持たない正規化 3 番地 SSA（`.jots` と 1 対 1 対応するバイナリグラフ `.jotb`）を採用し、型・メモリ境界（`proof.bounds`）・ループ停止性（`proof.terminates`）を局所的に明示します。記述の自由度と暗黙の文脈を減らすことで、AI が生成時の解釈ブレや意図しない副作用を起こしにくい構造にしています。
   - 単体ユニットの検証・ビルドが数十ミリ秒で完結し、違反箇所・行番号・SMT 反例を JSON で返すため、AI の「生成 → 検証 → 反例に基づく自動修復」ループを短時間で反復できます。
   - 人間による監査や確認には、本体セマンティクスに影響を与えない片方向プロジェクタ（`jot view` / `jot view --explain`）を使用します。
2. **純粋な契約層と使い捨て可能な最適化層（`L0 @axiom` vs `L1..L3`）**
   - `L0 @axiom` にハードウェア非依存の数理仕様・浮動小数点モード（`strict_ieee` / `bounded_reassoc`）・メモリ非重複・ゼロアロケーション・WCET 上限・Capability 権限を記述します。
   - メモリ配置（`L1 @topology`）、3 番地 SSA 計算グラフ（`L2 @wave`）、ISA 固有ローワリング（`L3 @silicon`）は交換・再合成可能な層として分離しています。
3. **非信頼生成器と独立 Minimal TCB（Zero-Trust Verification）**
   - コンパイラ本体も AI 合成器も「誤りうる候補生成器（Untrusted Generator）」として扱います。AI のハルシネーションやバグを含む出力であっても、IR・境界・CDCL SAT/SMT 検証器（`jotverify`）、3 段階ハイブリッド検証器（`jothybrid` / `JOT-HYBRID/8`）、および各ターゲット専用の極小バイナリ検証器（`JOT-CERT/6`, `JOT-S1-CERT/1`, `JOT-ARM64-CERT/2`, `JOT-PTX-CERT/1`, `JOT-WASM-CERT/1`）を生バイト列レベルで通過しない限り実行を許可しません。
4. **明示的 Capability とメモリ・実行時間の静的制約**
   - I/O・OS 機能は `@cap.grant(...)` で宣言された権限のみを正規ゲート経由で許可し、純粋計算ユニット（`@cap.grant(none)`）からはシステムコールや任意間接分岐を禁止します。
   - ハードリアルタイム用途では `proof.zero_alloc()` および `proof.wcet_cycles(N)` をマシン語レベルで静的検証します。
5. **軽量な自己ホストとクロス OS 決定論**
   - 最小限の C++ ジェネシス種（`src/jot_genesis_main.cpp`）から純粋 `.jots` の自己ホストコンパイラ（`stage1/jotc.jots`）を立ち上げ、`jotc1 → jotc2 → jotc3` の 3 段不動点（`SHA-256(jotc2) == SHA-256(jotc3)`）を Windows / Linux 間でバイト単位に一致させています。

---

## 主な成果と実測値

> **計測環境について（重要）**
> 本リポジトリのベンチマークは、以下の **2 つの異なる環境** で計測しています。
> 1. **ローカル PC（ベアメタル実機）**：**Intel Core i7-12700K**（物理 8 Golden Cove P-core / 20 スレッド, AVX2+FMA3）、**NVIDIA GeForce RTX 4070 Ti SUPER**（`sm_89`, 66 SMs, 16 GB GDDR6X, CUDA 13.3, Vulkan 1.4.341）、および旧計測の **NVIDIA GeForce RTX 3070 Ti**（`sm_86`, 608 GB/s GDDR6X）［Windows 11 / WSL2 Linux］
> 2. **Google Colab（共有クラウド仮想環境）**：**AMD EPYC 7B12**（8 vCPU, Ubuntu 24.04）、**Intel Xeon @ 2.20 GHz**、**NVIDIA Tesla T4**（`sm_75`, 70W, 320 GB/s）
>
> **Google Colab は共有の仮想化クラウド vCPU および 70W 版 T4 上で動作するため、絶対的な処理速度は専用ベアメタル環境より大きく低下します。** そのため、他コンパイラ・参照ライブラリ（GCC 13 / Clang 18 / Rust 1.75 / OpenBLAS / FFTW3 / PyTorch）との比較は必ず**同一の Colab インスタンス上で相対比較**し、ベアメタル実機での絶対性能はローカル PC 実測として分けて記載しています。

<p align="center">
  <img src="docs/assets/readme-metrics.svg" alt="jot measured engineering snapshot" width="100%">
</p>

### 1. ローカル PC 実測（ベアメタル実機：Core i7-12700K ＋ RTX 4070 Ti SUPER / RTX 3070 Ti）

| ワークロード / 実アプリ | 条件 | `jot` 実測値 | 補足 |
| :--- | :--- | ---: | :--- |
| **SGEMM `512³` / `1024³` / `2048³`** | i7-12700K（物理 8 P-core 並列） | **950.4 / 937.4 / 847.4 GF/s** | 1 P-core: `133–134 GF/s`・6,144 B 検証済み DLL（`7.50–7.68×`） |
| **GPU Tensor Core BF16 GEMM `2048³` / `1024³`（PTX）** | RTX 4070 Ti SUPER（`sm_89`） | **35.54 / 29.96 TFLOP/s**（`483.3 / 71.7 µs`） | ゼロ LLVM `mma.sync.aligned.m16n8k16`・レジスタ転送・`max\|gpu-ref\|=0`（`JOT-PTX-CERT/1`） |
| **GPU FP32 GEMM `1024³` / FlashAttn `1024²×64`** | RTX 4070 Ti SUPER（`sm_89`） | **8,456 GF/s** / **1,440 GF/s** | RTX 3070 Ti（`sm_86`）: `4,145 GF/s` / `620 GF/s`・1-way バンク衝突なし |
| **GPU Reduce `16M` / 広域物理衝突（PTX）** | RTX 4070 Ti SUPER（`sm_89`） | **601 GB/s** / **330.0 Gpair/s** | RTX 3070 Ti（`sm_86`）: `556 GB/s` / `182.6 Gpair/s`・`GpuRtBridge` ビット一致 |
| **Vulkan 1.3 SPIR-V コンピュート（`vulkan-1.dll`）** | RTX 4070 Ti SUPER（Vulkan `1.4.341`） | **0.295 ms**（パストレーサ）/ **0.116 ms**（共有リダクション） | ゼロ Vulkan SDK・`JOT-SPIRV-CERT/1` ゲート・CUDA `sm_89` ＆ CPU エミュ比差分 `0` |
| **リアルタイム 3D 物理（`app_realtime_physics_sim`）** | i7-12700K・4,096 体（35 KB） | **298.9 µs/frame**（**3,345 FPS**） | ゼロ libc・全スレッド数＆Win/Linux ビット一致 |
| **HTTP/1.1＋JSON サーバ（`cli_http_json_server`）** | ローカル Linux / Win（48 KB） | **21,660 req/s** (Linux) / **4,270** (Win) | ゼロ libc・同一バイナリの Colab 8-vCPU 実測は `6,901 req/s` |
| **DEFLATE 展開（`cli_zpack`）** | ローカル Win / Linux・1 MiB | **360 MB/s** (Win) / **353 MB/s** (Linux) | C `zlib` と同等水準・ゼロ libc（Stage 0 / Stage 1 両認証） |
| **3D ラスタライザ（`app_3d_viewer`）** | ローカル・Z-Buffer＋陰影（63 KB） | **493 FPS** (`scene`) / **1,006 FPS** (`torus`) | 内蔵 HTTP ビューア配信：`142 FPS` |
| **並列モンテカルロ（`cli_parallel_mc`）** | i7-12700K 20T・2,000 万回（38 KB） | **14.38×** (Win) / **13.74×** (Linux) | 全スレッド数でダイジェスト完全一致 |
| **ライブ換装（`jot morph`）** | ローカル・`StreamFilter` 選択率 1% | **21.8 GB/s**（静的比 `1.84×`） | 裏再合成＋TCB 検証＋原子ホットスワップ（`5.9–11.3 ms`） |

### 2. Google Colab 実測（共有クラウド：AMD EPYC 7B12 / Xeon 2.20 GHz / Tesla T4）

すべての `jot` 側数値は独立 Minimal TCB を通過した純粋 `.jots` 出力の実測値であり、**同一の Colab インスタンス上で**参照コンパイラ・ライブラリと並走計測しています。浮動小数点カーネルの結合則緩和（`bounded_reassoc`）には Higham 誤差上界解析を適用し、strict IEEE-754 と `-ffast-math` の双方を [ベンチマーク総括レポート](docs/SELF_HOSTING_BENCHMARK_REPORT.md) に記載しています。

| 分野 / カーネル | Colab 環境 | `jot` 実測値 | 参照実装（同一 Colab 上） | 補足 |
| :--- | :--- | ---: | ---: | :--- |
| **SGEMM `256³` / `512³` (1T)** | Colab AMD EPYC 7B12 | **88.4 / 87.0 GF/s** | OpenBLAS 1T: `86.3 / 87.7 GF/s` | `512³` で手書き ASM の OpenBLAS の 99.2% |
| **FFT Radix-4 `N=65536` (1T)** | Colab AMD EPYC 7B12 | **229.0 µs** | FFTW3f: `200.5 µs` / Clang `-Ofast`: `664 µs` | 専用コードレットを持つ FFTW3f の 87.6% |
| **FlashAttention `64×512×64` (1T)** | Colab AMD EPYC 7B12 | **237.2 µs** | Clang `-Ofast`: `571.7 µs` / PyTorch SDPA: `134.1 µs` | 追加ヒープ 0 B・4 クエリ K/V 再利用 |
| **Q8_0 GEMV `2048²` (1T)** | Colab AMD EPYC 7B12 | **222.1 µs** | Clang: `244.5 µs` / Rust: `280.8 µs` | 量子化推論カーネル（純粋 `.jots`） |
| **ハードリアルタイム 4 kHz (`250 µs`)** | Colab Intel Xeon 2.20 GHz | **0 / 1,000 逸脱** (`p50 8.73 µs`) | — | PID + 剛体 + 音声 Biquad を静的 WCET 証明付き実行 |
| **GPU Reduce `16M`（PTX）** | Colab NVIDIA Tesla T4 (70W) | **288 GB/s**（`233.3 µs`） | 理論帯域 320 GB/s の **90.0%** | CUDA SDK / `nvcc` なし・`JOT-PTX-CERT/1` |
| **GPU GEMM `2048³` FP32（PTX）** | Colab NVIDIA Tesla T4 (70W) | **2,095 GF/s**（`8.20 ms`） | cuBLAS は Tensor Core 経路が別途高速 | `64×64×16` レジスタタイル・1-way バンク衝突なし |
| **12 カーネル `.so` ビルド時間** | Colab AMD EPYC 7B12 | **21 ms**（TCB 証明込み） | Clang 18: `144 ms` / GCC 13: `206 ms` / Rust: `697 ms` | 自己ホスト（`stage1/jotc` 9 モジュール）：`~80–160 ms` |
| **コンパイラ Peak RSS（Linux）** | Colab Ubuntu 24.04 | **384–616 KiB** (単体) / **1,608 KiB** (自己ホスト) | GCC: `40.1 MiB` / Clang: `100.6 MiB` / Rust: `133.3 MiB` | `/usr/bin/time -f '%M'`（`JOT-S1-CERT/1` 検証込み） |

> **比較の前提について**
> GCC / Clang / Rust は完全な ISO 言語仕様・汎用最適化パイプライン・デバッグ情報・リンク機能を備えた汎用コンパイラです。`jot` は言語仕様と IR を狭い範囲に限定することで、ビルド時間とメモリフットプリント（および TCB の監査コスト）を小さく抑えています。

### 3. 実践ユースケース事例：本格 AI DAW（[Glaux](https://github.com/cetusk/Glaux)）の純 `jot` 実装

単体カーネルを超えた実アプリ規模での実証として、**Glaux v0.3.3**（Rust 約 19.4 万行＋Svelte/TS/Tauri 約 4.7 万行）を純 `.jots` で全面再実装しました（**約 39.4 万行・462 ファイル・29 検証済みユニット**、Rust / Node / WebView2 依存ゼロ）。音源 10 種・エフェクト 38 種・各種音声コーデック（WAV/FLAC/OGG/MP3/AAC/SF2/SFZ/MIDI）・ニューラルネット 3 モデル推論・124 ツール MCP サーバー・日本語 TrueType 描画付き 4K 60 fps ネイティブ GUI まで一貫して動作します。

<p align="center">
  <img src="docs/assets/jot-case-study-glaux.svg" alt="Glaux AI DAW の純 jot 実装とオリジナル（Rust + Svelte/Tauri）の比較" width="100%">
</p>

- **サイズとビルド速度（同一 16 スレッド環境）**: ビルド中ピーク容量 **27.0 MiB** 対 **2.56 GiB**＋`node_modules` 67 MB（**約 1/97**）、配布サイズ **18.4 MiB**（ML 重み 9.3 MiB 込・WebView 不要）対 **80.7 MiB**（`glaux-mcp.exe` 込 **139.7 MiB**）、クリーンビルド **3.06 秒**（全 29 ユニットの `jothybrid` 機械語証明込み **19.25 秒**）対 **594.9 秒**。
- **検証と耐障害性**: 全 **29 / 29** ユニットが `jotverify`（0 deferred）＋ `jothybrid` **VERIFIED** かつ SHA-256 再現ビルド一致。壊れた音声 2,300 件・不正 JSON-RPC 24,090 行で **クラッシュ 0**、音源／描画プロセスの強制終了 **178 / 178 回**すべて自動復旧。
- **トレードオフ**: 一般的なスカラ DSP は LLVM 最適化 Rust 比 **2.1〜3.6 倍遅い**（実時間の 7.6〜19.2 倍速。手動 SIMD 化した Reverb は 4.1 倍高速、1 スレッド ML 推論は全コア `tract` と同等以上）。CLAP/VST3 プラグインは対象外、OS ウィンドウ／音声／IME 連携は Win32 FFI（TCB 外）を使用。

### 4. 自己ホスト・品質ゲート・検証済みシステムコンポーネント

| 項目 | 到達状況 | 備考・条件 |
| :--- | :--- | :--- |
| **3 段自己ホスト不動点** | `SHA-256(jotc2) == SHA-256(jotc3)` | Windows (`pe-exe`)・Linux (`elf-exe` 静的 PIE) クロス OS バイト一致 |
| **純粋 `.jots` ツールチェーン** | **22 プログラム**（`stage1/jotc` + `tools/` 21 本） | 外部 libc / リンカなし、全 6 バックエンド（`x86-64`/`ARM64`/`RV64+RVV`/`PTX`/`SPIR-V 1.3`/`Wasm`）＋`jotlink`/`jotopt`/`jotmigrate`/`jotdesugar`/`jotprobe` を C++ 破棄後に全構築 |
| **標準ライブラリ (`lib/`)** | **32 モジュール**（`@import "std/..."` 純粋 `.jots`） | 数学 (`1 ULP`)・**128-bit Eisel-Lemire `strconv` (`0 ULP`)**・**線形代数 (`linalg`)**・**FFT (`fft`)**・**定数時間文字列ビルダ (`strbuf`)**・暗号 (SHA-256/ChaCha20-Poly1305)・**TLS 1.3 + X.509 v3 PKI + HTTPS クライアント + ベアメタル通信 (`net_baremetal`)**・**Thompson NFA 正規表現 (`regex`)**・**CSV/TOML (`csv_toml`)**・**UTF-8 (`RFC 3629`)**・**B-Tree**・**ベクタフォント (`vfont`)**・**Bounded-Tick**・**ゼロ JS Text2D**・DEFLATE・PNG・JSON・HTTP・ECS・2D/Audio/UI |
| **自動検証スイート** | **119 / 119 スイート**・**0 警告** | Win MSVC (`/W4 /WX`)・Linux GCC 13/14 (`-Wall -Wextra -Werror`)、**14 スイート完全ゼロ C++ `jottest`**（76 項目）、`--review` 3,607 / 3,604 検査 |

- **サンドボックス実行・説明性・記録再生**：`jot run --sandbox <dir>`、`jot run --record / --replay`（`JOT-TRACE/1`）、`jot view --explain [--json]`、`.jotmap`（PC → `file:line` 帰属）を備えています。
- **ホスト標準最適化ビルド・AVX-512F 自動ワイドニング・現地再合成（`jot build` / `jot probe` / `jot specialize`）**：6 種の正規 `@silicon[...]` ターゲット（`avx2_generic`, `avx2_golden_cove`, `avx2_zen4`, `avx512_generic`, `avx512_spr`, `avx512_zen5`）が `unroll(auto)`・`code.dsb_align(auto)`・段階 512-bit AVX-512F EVEX 浮動小数点生成（`v<16,f32>`, `v<8,f64>`, `JOT-EVEX512F/1`；`avx2_*` では EVEX 厳格拒否維持）を制御します。ローカルのネイティブ `jot build` は既定でホスト CPU を自動計測し、`JOT-AXIOM/1` 不変を保証したまま適合 256-bit SIMD ループを 512-bit AVX-512F へ自動昇格（要素別ループは `strict_ieee`/`bounded_reassoc` 双方、リダクションは `bounded_reassoc` のみ）して独立再検証します（他機種配布・再現ビルドは `--portable` または `JOT_PORTABLE=1`、変換後 IR の出力は `--emit-source <out.jots>`）。
- **検証済み動的再構成（`jot morph`）**：固定 `L0 @axiom` のもとでワークロード特性に応じて特化 AVX2 カーネルをバックグラウンド再合成 → 独立検証 → `RW→RX` 封印 → 原子ホットスワップを行います（`jot morph --bench` で不正候補 5/5 をライブ拒否、`jot morph --swap base.jots cand.jots` で任意ユニット換装対応）。
- **ベアメタル ELF64 マイクロカーネル（`examples/jot_os_kernel.jots`〜`v10.jots`）**：外部リンカ・GRUB なしで QEMU x86-64 上で実機起動する検証済み ELF64 マイクロカーネル群。厳格 W^X ページング、PIT 割込、マルチプロセス Ring-3 `iretq`/`syscall`/`sysret` IPC、PS/2 i8042 ハードウェア入力（`cap.hal_input_poll`）、実 VirtIO-blk DMA＋マルチファイル B-Tree Merkle-FS（`JOTV10FS`）＆シェル／エディタ永続化、実 VirtIO-net DMA＋ライブ RFC 1035 UDP DNS＋RFC 8446 TLS 1.3 HTTPS（`lib/net_baremetal.jots`）、およびゼロ JS AA ベクタフォント 2D デスクトップ → Bochs VBE VRAM 転送を単一カーネル（`jot OS v10`, `81 KB`, `proof.zero_alloc()`）で実証済み。
- **スタンドアロン ゼロ libc ネイティブデスクトップ GUI ＆ 音声 AOT（`examples/app_standalone_desktop.jots`）**：`@cap.grant(win)` を使う純粋 `.jots` アプリを、ブラウザ・JS・`jot run` ホスト・libc なしの単独 `pe-exe`（Win32 GDI + WaveOut）/ `elf-exe`（Linux FB/Audio）へ直接 AOT コンパイル。
- **汎用純粋 `.jots` GPU `@wave` ロワリング（`tools/jotc_spirv.jots` + `tools/jotc_ptx.jots`）**：任意の未知 1D `@wave` カーネルから `JOT-SPIRV-CERT/1` 認定 SPIR-V 1.3 および `JOT-PTX-CERT/1` 認定 PTX を直接生成し、CPU / SPIR-V / PTX の 3 系統 0-ULP ビット完全一致を実証。
- **ARM64 ＆ RISC-V 64 クロス AOT（`tools/jotc_arm64.jots`, `tools/jotc_rv64.jots`）**：同一 IR から AArch64 NEON（`JOT-ARM64-CERT/2`）および RISC-V 64 (`RV64GC + RVV 1.0`, `JOT-RV64-CERT/1`) の `elf-obj` / `elf-so` / `elf-exe` を直接生成し、実機 `qemu-aarch64` / `qemu-riscv64`（`VLEN=128/256/512`）での 0-ULP ビット一致を実証済みです。

---

## ブラウザ版 `jot OS`（WebAssembly 1.0）

- **オンラインデモ（GitHub Pages）**: **[https://cetusk.github.io/jot/](https://cetusk.github.io/jot/)**

純粋 `.jots` 製 WebAssembly コンパイラ（`tools/jotc_wasm.jots`）と `JOT-WASM-CERT/1` を用いて、ゼロ CDN・厳格 CSP のブラウザデスクトップ環境を構築しています。起動時に **6 つの `.wasm` モジュール**（`jotc_wasm`, `jotverify`, `jot_os_browser`, `jot_os_opt`, `jot_os_desk`, `jot_browser_shield`）と 9 つの標準ライブラリ（SHA-256 マニフェスト付き）をクライアント側で自己検証した上で起動します。

- **デスクトップ環境**：対話型 **jot Studio**（4 層 `L0 @axiom → L1 @topology → L2 @wave → Wasm` ＆ SMT 証明ライブ可視化・攻撃実験・ワンクリック配備）、モジュラー構成のウィンドウ管理（`web/os_{data,vault,touch,browser,studio}.js`）、3 ペイン Files、マルチタブ Editor、Terminal、Resource Monitor、Devices & I/O、System Settings（EN / 日本語・タイムゾーン・テーマ・音量）、16 MiB Merkle 分割 FIPS 180-4 SHA-256 永続 Vault（`jot.os.merkle/2`）、モバイル／タブレット対応レイアウト＆マルチタッチ操作パッド。
- **Wasm サンドボックスアプリ＆ゲーム**：**DataSheet**（検証済み 4×4 表計算＆棒グラフ）、**Pixel Filter**（リアルタイム Sobel エッジ／サーマル／CRT シェーダ＆ドラッグ比較）、**Starfighter HD**（WebGL2 3D / CPU ゼロコピー切替）、**Breakout**、**Music Player**、**Wave Synth**、**Calculator**（全アプリ `JOT-WASM-CERT/1` `zero_alloc`・操作バー常設・キーボード／マウス／ゲームパッド対応）。
- **Wasm Web Shield 搭載 Browser**：純粋 `.jots` 製 HTML サニタイザ＆URL 検問（`jot_browser_shield.wasm`）を通したマルチタブブラウザ。
- **ローカル AI 連携（任意）**：ループバック限定の `tools/jotbridge.jots` 経由で、既存のサブスクリプション CLI（`claude` / `codex` / `gemini`）やローカル Ollama と API キーなしで連携でき、AI が生成した `.jots` コードも同一の 4 段ゼロトラストゲートを通過します。

```powershell
# Windows: 純粋 .jots ツールチェーンとブラウザ OS をビルドしてローカル起動
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 -OutDir bin\pure
powershell -ExecutionPolicy Bypass -File scripts\build_os_web.ps1 -ToolsDir bin\pure -OutDir bin\web
.\bin\pure\jot.exe os --demo --port 8780 --web-dir bin\web
```

```bash
# Linux
CXX=g++-13 bash scripts/bootstrap_pure.sh --out-dir bin/pure
bash scripts/build_os_web.sh --tools-dir bin/pure --out-dir bin/web
./bin/pure/jot os --demo --port 8780 --web-dir bin/web
```

ワンコマンド起動スクリプト（`scripts/run_os_demo.ps1` / `scripts/run_os_demo.sh`）および GitHub Pages 向け静的デプロイワークフロー（`.github/workflows/pages.yml`）も同梱しています。

---

## クイックスタート

### Windows（x86-64 / MSVC）

```powershell
# 1. Stage 0 リファレンスビルド（/W4 /WX・警告 0）
powershell -ExecutionPolicy Bypass -File scripts\build.ps1

# 2. 敵対的テストスイート（118 スイート、--suite <N> で個別実行可）
.\bin\jot_tests.exe

# 3. 最小 C++ ジェネシス種からの完全脱 C++ ブートストラップ（22 純粋 .jots プログラム + 14 自走テスト）
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 -OutDir bin\pure

# 4. 検証・監査ビュー・シリコン自動プローブ・現地特化・サンドボックス実行・ゼロリンカ AOT ビルドの例
.\bin\jot.exe verify stage1\jotc.jots
.\bin\jot.exe view kernels\rt_pid_control_f32.jots --explain
.\bin\jot.exe probe --json
.\bin\jot.exe specialize examples\dot_f32.jots --probe --verify --format dll -o dot_local.dll --json
.\bin\jot.exe run examples\cap_stdio_clock_report.jots --allow stdio,clock --sandbox .\work --record run.jotlog
.\bin\jot.exe run --replay run.jotlog
.\bin\jot.exe build examples\cli_file_hash.jots --format pe-exe -o jothash.exe --emit-map
.\bin\jot.exe build examples\cli_file_hash.jots --format pe-exe --cpu native -o jothash_native.exe
.\bin\jot.exe build examples\jot_os_kernel.jots --format elf-kernel -o jot_os.elf --emit-map
.\bin\jot.exe morph --bench
```

### Linux（x86-64 / GCC 13+）

```bash
CXX=g++-13 bash scripts/build_linux.sh
./bin/jot_tests
CXX=g++-13 bash scripts/bootstrap_pure.sh --out-dir bin/pure
```

---

## リポジトリ構成

| ディレクトリ | 内容 |
| :--- | :--- |
| `src/` | 最小 C++ ジェネシス種（`jot_genesis_main.cpp`）および Stage 0 C++23 リファレンス処理系・TCB・ランタイム |
| `stage1/` | 純粋 `.jots` 自己ホスト最適化コンパイラ `jotc`（9 モジュール）および独立検証器 `JOT-S1-CERT/1` |
| `tools/` | 純粋 `.jots` ツール群 21 本（`jotfmt`, `jotview`, `jotdesugar`, `jotbuild`, `jotverify`, `jothybrid`, `jotc_arm64`, `jotc_rv64`, `jotc_ptx`, `jotc_spirv`, `jotc_wasm`, `jotlink`, `jotopt`, `jotmigrate`, `jotprobe`, `jotrun`, `jotmorph`, `jotos`, `jotbridge`, `jottest`, `jot`） |
| `lib/` | 純粋 `.jots` `@import` 標準ライブラリ 32 モジュール（`linalg`, `fft`, `strbuf`, `strconv`, `tls13`, `x509`, `net_baremetal`, `utf8`, `btree`, `vfont`, `tick`, `text2d`, `regex`, `csv_toml`, `https_client` 含む；リリース配布物に同梱し `@import "std/..."`・`-I <dir>`・`JOT_LIB_PATH` で解決可能） |
| `kernels/` | 検証済み HPC・AI・ハードリアルタイム・GPU PTX/SPIR-V（`gpu_custom_relu_fma_f32` 含む）・動的再構成・マイクロカーネル用カーネル群（33 本、`os_ring3_virtio.jots` 含む） |
| `os/` & `web/` | ブラウザ版 `jot OS` の純粋 `.jots` カーネル・自律最適化器・Web Shield およびモジュラーゼロ CDN フロントエンド |
| `examples/` | ゼロ libc 実行アプリ（`app_standalone_desktop`, `app_standalone_bf16_mmap`, `cli_async_io_ring_fixed` 含む）・TLS 1.3 PKI HTTPS クライアント・B-Tree/ベクタフォント＆Bounded-Tick アプリ・ベアメタル QEMU マイクロカーネル（`jot_os_kernel`〜`v10`） |
| `stdlib/` | C++ ホスト連携向け検証済みコンテナ・アルゴリズム（`Vec`, `RingBuf`, `HashMap`, Sort, UTF-8） |
| `tests/` | モジュラー 3-TU 並列敵対的検証スイート（`jot_adversarial_tests.cpp` + `jot_tests_phase5.cpp` + `jot_tests_phase7.cpp` + `jot_test_helpers.hpp`, 118 スイート + `--review` 全検査） |
| `scripts/` | Windows / Linux ビルド、3 段ブートストラップ、脱 C++ ブートストラップ、Wasm OS ビルド、衛生検査 |
| `docs/` | 設計書・ベンチマーク総括レポート・フェーズ別仕様・図版アセット |

---

## 適用範囲と現在の制約

`jot` は研究・実証を兼ねた特化型システムであり、以下の領域には明確な制約や今後の拡張余地があります。

- **汎用アプリケーション開発**：人間向けの表現力・エコシステム・パッケージ管理・IDE 統合の面では、C / C++ / Rust などの既存汎用言語が適しています。`jot` は検証可能な計算核、サンドボックス実行、AI 合成の受け皿としての明確な契約境界を重視しています。
- **GPU 混合精度・Tensor Core**：`JOT-PTX-CERT/1` およびワープエミュレータは IEEE-754 FP16/BF16、Ampere+ `cp.async`、Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}` を検証・実行可能（実機 NVIDIA RTX 4070 Ti SUPER Tensor Core とビット一致検証済み）ですが、高水準 `.jots` からの自動 Tensor Core ローワリングは今後の拡張領域です。
- **ネットワーク・非同期 I/O**：ゼロ libc の TCP/UDP、ノンブロッキング `cap.net_poll`（`poll`/`WSAPoll`）、HTTP/1.1、純粋 `.jots` 製 RFC 7748 X25519 + フル RFC 8446 TLS 1.3 クライアント（`TLS_CHACHA20_POLY1305_SHA256`）、純粋 `.jots` **RFC 5280 X.509 v3 PKI ルート CA 証明書チェーン完全検証**（`examples/cli_tls13_pki_client.jots`）、**ベアメタル `jot OS v7`（`examples/jot_os_kernel_v7.jots`, `57,504 B`, `proof.zero_alloc()`）による実機 QEMU VirtIO-net DMA → ARP → RFC 793 TCP → RFC 8446 TLS 1.3 → OpenSSL 3 HTTPS 200 OK 通信**、および **固定バッファ ゼロコピー登録対応カーネル非同期 I/O リング（`cap.io_ring_*`）**（Linux 生システムコール `425`/`426`/`427` `IORING_REGISTER_BUFFERS` + `IORING_OP_{READ,WRITE}_FIXED` ＆ Windows **`IOCP`** 事前ピン留めスロット、`examples/cli_async_io_ring_fixed.jots` ＆ `jot bench --io-ring` で実機検証済み）を備えています。カーネル SQPOLL スレッド常駐ポーリングは今後の拡張余地です。
- **対応アーキテクチャ**：ゼロ LLVM ネイティブ出力は **x86-64 AVX2 / AVX-512F**・**ARM64 NEON**・**RISC-V 64（`RV64GC + RVV 1.0`、`JOT-RV64-CERT/1` ＆ `EM_RISCV` ELF64）**・**NVIDIA PTX**・**Vulkan SPIR-V 1.3**・**WebAssembly 1.0** の **6 アーキテクチャ**に対応しています。

### Stage 0 / Stage 1・OS 別対応ケイパビリティ一覧

| ケイパビリティ | 主な操作 | Stage 0 Win / Linux | 純 `.jots` `jotbuild` Win (`pe-exe`) | 純 `.jots` `jotbuild` Linux (`elf-exe`) | ベアメタル (`elf-kernel`) |
|---|---|---|---|---|---|
| `none` | 純粋計算（システムコール・ゲートなし） | ○ / ○ | ○ | ○ | ○ |
| `stdio`, `fs_read`, `fs_write`, `clock`, `args`, `env`, `alloc`, `net`, `random`, `tty` | 基本・拡張ホスト I/O ＆ `cap.io_ring_*`（`IOCP` / `io_uring`） | ○ / ○ | ○ | ○ | — |
| `parallel` | `cap.parallel_for`, `cap.atomic_add`, `cap.atomic_cas` | ○ / ○ | ○ | ○ | — |
| `win` | `cap.win_{open,present,poll_event,close,audio_write}`（Win32 GDI / Linux FB・音声 / ヘッドレス） | ○ / ○ | ○ | ○ | — |
| `mmap` | `cap.mmap_{open_ro,size,read,close}`（ゼロコピー読取専用マッピング） | ○ / ○ | ○ | ○ | — |
| `proc`, `exec` | 子プロセス起動・署名検証済みコード読込 | ○ / ○ | ○ | ○ | — |
| `ffi` | `cap.ffi_{open,sym,call_u64,close}`＋ホスト FFI（`UNTRUSTED FFI BOUNDARY` 明示） | ○ / ○（`LoadLibraryA` / `dlopen`） | ○（`LoadLibraryA`） | フェイルクローズ（静的ゼロ libc） | — |
| `watchdog` | 協調デッドライン監視（`cap.watchdog_poll`） | ○ / ○ | ○ | ○ | ○ |
| `serial`, `irq`, `mmio` | フリースタンディング HAL（`cap.hal_*`, VirtIO DMA, PS/2, VBE LFB） | — | — | — | ○ |
| `gpu` | GPU PTX / Vulkan コンピュート（`--arch ptx` / `--arch spirv`） | ○ / ○ | PTX/SPIR-V コンパイル（`jotc_ptx` / `jotc_spirv`） | PTX/SPIR-V コンパイル（`jotc_ptx` / `jotc_spirv`） | — |

---

## ドキュメント

- **[docs/SELF_HOSTING_BENCHMARK_REPORT.md](docs/SELF_HOSTING_BENCHMARK_REPORT.md)** — 自己ホスト結果・全ベンチマーク実測表・比較条件
- **[docs/JOTHYBRID_MOCK_SPEC.md](docs/JOTHYBRID_MOCK_SPEC.md)** — `jothybrid` 決定論 OS モック仕様（`CapHost`）・実行予算・信頼境界
- **[skills/jot/SKILL.md](skills/jot/SKILL.md)** — `.jots` 記述仕様・`@import`・リアルタイム／GPU カーネル執筆ガイド
- **[AGENTS.md](AGENTS.md)** — リポジトリ構成・ビルドコマンド・不変条件
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** / **[docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md)** / **[docs/ROADMAP.md](docs/ROADMAP.md)** — 全体設計・プロトコル仕様・ロードマップ（`v0.5.x` マイクロアーキテクチャ特化・`@silicon` 活用計画含む）

<details>
<summary>フェーズ別実装仕様一覧（Milestone 0.1 〜 Phase 4.15C）</summary>

- 基礎・型・制御フロー・コンテナ：[MILESTONE_0_1](docs/MILESTONE_0_1_SPEC.md) / [PHASE_1](docs/PHASE_1_SPEC.md) / [PHASE_1_2](docs/PHASE_1_2_SPEC.md) / [PHASE_2](docs/PHASE_2_SPEC.md) / [PHASE_2_1](docs/PHASE_2_1_SPEC.md) / [PHASE_2_2](docs/PHASE_2_2_SPEC.md) / [PHASE_2_3](docs/PHASE_2_3_SPEC.md) / [PHASE_2_4](docs/PHASE_2_4_SPEC.md) / [PHASE_2_5](docs/PHASE_2_5_SPEC.md)
- Stage 1 自己ホスト：[PHASE_S1](docs/PHASE_S1_SPEC.md) / [PHASE_S2](docs/PHASE_S2_SPEC.md) / [PHASE_S3](docs/PHASE_S3_SPEC.md) / [PHASE_S4](docs/PHASE_S4_SPEC.md) / [PHASE_S5](docs/PHASE_S5_SPEC.md)
- HPC / AI カーネル・省メモリ・RT・GPU・ARM64：[PHASE_3](docs/PHASE_3_SPEC.md) / [PHASE_3_5](docs/PHASE_3_5_SPEC.md) / [PHASE_4_1](docs/PHASE_4_1_SPEC.md) / [PHASE_4_2](docs/PHASE_4_2_SPEC.md) / [PHASE_4_2_5](docs/PHASE_4_2_5_SPEC.md) / [PHASE_4_3](docs/PHASE_4_3_SPEC.md) / [PHASE_4_4](docs/PHASE_4_4_SPEC.md) / [PHASE_4_4_5](docs/PHASE_4_4_5_SPEC.md) / [PHASE_4_5](docs/PHASE_4_5_SPEC.md)
- セキュリティ・標準ライブラリ・完全脱 C++・動的再構成・マイクロカーネル：[PHASE_4_6](docs/PHASE_4_6_SPEC.md) / [PHASE_4_7](docs/PHASE_4_7_SPEC.md) / [PHASE_4_7_5](docs/PHASE_4_7_5_SPEC.md) / [PHASE_4_8](docs/PHASE_4_8_SPEC.md) / [PHASE_4_8_5](docs/PHASE_4_8_5_SPEC.md) / [PHASE_4_9A](docs/PHASE_4_9A_SPEC.md) / [PHASE_4_9B](docs/PHASE_4_9B_SPEC.md) / [PHASE_4_10A](docs/PHASE_4_10A_SPEC.md) / [PHASE_4_10B](docs/PHASE_4_10B_SPEC.md) / [PHASE_4_10C](docs/PHASE_4_10C_SPEC.md) / [PHASE_4_10D](docs/PHASE_4_10D_SPEC.md)
- WebAssembly 1.0・ブラウザ `jot OS`・自律最適化・AI ブリッジ：[PHASE_4_11](docs/PHASE_4_11_SPEC.md) / [PHASE_4_12](docs/PHASE_4_12_SPEC.md) / [PHASE_4_13](docs/PHASE_4_13_SPEC.md) / [PHASE_4_14](docs/PHASE_4_14_SPEC.md) / [PHASE_4_15](docs/PHASE_4_15_SPEC.md) / [PHASE_4_15B](docs/PHASE_4_15B_SPEC.md) / [PHASE_4_15C](docs/PHASE_4_15C_SPEC.md)

</details>

---

## ライセンス

[MIT License](LICENSE)
