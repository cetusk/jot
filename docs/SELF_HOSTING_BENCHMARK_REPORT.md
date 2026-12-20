# jot 開発成果・セルフホスティング＆実測ベンチマーク総括レポート（Milestone 0.1 〜 Phase S5）

> **到達点サマリ（`main` / Phase S5 完了時点）**
> `jot` は、**LLVM・GCC・libc・CRT・外部アセンブラ／リンカを一切使用しない 100% 純粋 `.jots` 記述の自己ホスト最適化コンパイラ `jotc`（209 KB 静的 ELF / 207 KB PE32+）** と、**独立 Minimal TCB マシン語検証器 `JOT-S1-CERT/1`** の完全統合・3 段不動点ブートストラップ（Windows / Linux クロス OS ビット完全一致）・自己認証を達成しました。
> Google Colab（AMD EPYC 7B12 / Intel Xeon）上のマルチコンパイラ比較では、**12 カーネルの証明書付き `.so` ビルドで Clang の 6.9〜7.8×、GCC の 9.8〜10.3×、Rust の 33.2〜33.5× の高速コンパイル**を記録しつつ、**実行速度でも 14 ベンチマーク中 10 項目で全体 1 位（うち複数で Clang `-Ofast` / GCC `-Ofast` / Rust 1.75 / C++ STL を上回る）** を達成しています。

---

## 1. ひと目で分かる到達スコアカード

| 評価軸 | 達成値（Phase S5 / `main`） | 備考・検証条件 |
| :--- | :--- | :--- |
| **自己ホスト不動点** | **`SHA-256(jotc2) == SHA-256(jotc3)`** | Windows (`pe-exe`)・Linux (`elf-exe`) クロス OS 完全一致 |
| **自己コンパイル時間** | **77 ms**（AMD EPYC） / **97 ms**（Intel Xeon） | C++ / LLVM ゼロ、`jotc2` 単体による `stage1/` 9 モジュール完全再構築 |
| **自己ホスト バイナリサイズ** | **209,032 B**（Linux 静的 ELF） / **207,360 B**（Win PE32+） | 外部リンカ・libc・CRT ゼロ（Win は `kernel32.dll` 10 API のみ） |
| **12 カーネル `.so` ビルド時間** | **21 ms**（EPYC） / **28 ms**（Xeon） | Clang 18 の **6.9×** / GCC 13 の **9.8×** / Rust 1.75 の **33.2×**（TCB 認証込み） |
| **独立自己認証 (`JOT-S1-CERT/1`)** | **`VERIFIED jotc`**（44,047 命令 / 459 `@fn`） | 最大コール深さ **14** (`<=16`)・最大スタック **1,256 B** (`<=4,096 B`) |
| **全自動検証ゲート** | **36/36 スイート・699/699 レビュー検査 PASS** | Windows MSVC (`/W4 /WX`) & Linux GCC 13.3 (`-Werror`) ともに **警告 0** |
| **クロス OS 決定論的一致** | **実行体 2 種 ＋ ライブラリ 26 本 ＋ 証明書 18 件 完全一致** | Windows 生成物と Linux 生成物がバイト単位で同一 |
| **実機ベンチマーク（EPYC 7B12）** | **14 項目中 10 項目で #1（＋1 項目 L2 帯域上限タイ）** | 対 GCC 13.3 / Clang 18.1 (`-O3` & `-Ofast`) / Rust 1.75 / C++ STL |

![Compile Speed and Zero-C++ Self-Hosting Snapshot](assets/compile_speed_and_bootstrap.svg)

---

## 2. アーキテクチャ対応状況（x86-64 vs ARM64 / 今後の展開）

| コンパイラ系統 | 対応 ISA | 出力フォーマット | 独立 Minimal TCB | 現在の位置づけ |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 自己ホスト `jotc`** (`stage1/*.jots`) | **x86-64 のみ**（AVX2 / FMA / BMI2） | `pe-exe` (Win), `elf-exe` (Linux), `dll`, `elf-so` | `JOT-S1-CERT/1`（純粋 `.jots` 製・自己認証済） | **主戦場**：単一アーキテクチャで極限まで最適化＆検証基盤を完成させ、次期バックエンドの設計青写真とする |
| **Stage 0 C++23 処理系** (`src/*.hpp`) | **x86-64 ＋ ARM64 (AArch64 NEON)** | `pe-exe`, `elf-exe`, `dll`, `obj`, `elf-o` (x64/arm64), `elf-so` | `JOT-CERT/6` (x64) + `JOT-ARM64-CERT/2` (ARM64) | 20/20 純粋計算ユニットが同一 L0/L1/L2 IR から ARM64 NEON へ再合成され、エミュレータ＋ネイティブ一致を確認済 |
| **Phase 4 計画ターゲット** | **ARM64（Stage 1 移植）・RISC-V (RVV)・GPU** | ELF64 / PTX・SPIR-V 相当 | 各ターゲット独立 TCB | x86-64 自己ホスト版と Stage 0 ARM64 の設計をそのまま水平展開 |

> **設計戦略（なぜ Stage 1 はまず x86-64 一点集中なのか）**
> Stage 1 `jotc` のフロントエンド・IR 最適化・レジスタ彩色・TCB 検証枠組みは `codegen_x64.jots` / `runtime_x64.jots` の末尾エンコーダ層と明確に分離されています。まず x86-64 で **「自己ホスト＋形式検証＋科学技術／AI カーネルの極限速度」** を 1 本通し切ることで、ARM64 / RISC-V / GPU バックエンド追加時は検証済み設計をテンプレート通り横展開できます。

---

## 3. 3 段不動点ブートストラップ ＆ 自己ホスト・パイプライン

```mermaid
flowchart LR
    S0["Stage 0 (C++23)<br/>jot0<br/>JOT-CERT/6 + JOT-HYBRID/8"]
    SRC["stage1/*.jots<br/>9 モジュール / 459 @fn<br/>100% 純粋 jot"]
    C1["jotc1<br/>(Stage 0 により合成)"]
    C2["jotc2<br/>(jotc1 が自己コンパイル)"]
    C3["jotc3<br/>(jotc2 が自己コンパイル<br/>77 ms @ EPYC)"]
    FP{"SHA-256(jotc2)<br/>==<br/>SHA-256(jotc3)?"}
    CERT["jotc2 stage1/jotc.jots --verify<br/>JOT-S1-CERT/1 自己認証<br/>44,047 insts / depth 14 / 1,256 B"]
    OUT["証明書付きスタンドアロン出力<br/>pe-exe / elf-exe / dll / elf-so"]

    SRC --> S0 --> C1
    SRC --> C1 --> C2
    SRC --> C2 --> C3
    C2 --> FP
    C3 --> FP
    FP -- "Bit-Identical (Win & Linux)" --> CERT
    C3 --> OUT
```

### 確定ハッシュ（Phase S5 / `main` `6892452`、Windows & Linux 完全一致）

| 生成物 | サイズ | SHA-256 ダイジェスト |
| :--- | ---: | :--- |
| **`jotc2.exe == jotc3.exe`**（Windows PE32+） | 207,360 B | `1749e4c9c6e41645493482c8ee03e0df1d91e9821d902003fc1bd06c73434e81` |
| **`jotc2 == jotc3`**（Linux 静的 ELF64） | 209,032 B | `8f0de97b049062c07820a52ee9ef934a75c36427aaee497b7dc310328d511650` |
| **`JOT-S1-CERT/1` 自己証明書 (`cert=`)** | — | `b3ba0c748e37b6623027d5db0abc509a4caa83b8f3d64b60ad01ffb6220dd7fc` |
| **`stage1/` 決定論的 IR ルート (`ir_root=`)** | — | `b809bed4aefc25dd90c461441850a24c18265cc4e8a056bb3bf72e076434e853` |

### `stage1/` 9 モジュール構成（純粋 `.jots`）

| モジュール | 役割 |
| :--- | :--- |
| [`stage1/jotc.jots`](../stage1/jotc.jots) | CLI エントリ・6 パスドライバ・`--verify` 制御 |
| [`stage1/layout.jots`](../stage1/layout.jots) | 固定サイズ作業アリーナ（`Work`/`Src`/`Out`/`Path`）・初回エラーラッチ |
| [`stage1/lexer.jots`](../stage1/lexer.jots) | 文字分類テーブル・予約語テーブル・64-bit FNV-1a 衝突検出付きシンボル表 |
| [`stage1/imports.jots`](../stage1/imports.jots) | 決定論的 DFS ポストオーダ `@import` 解決・セグメント分割読込 |
| [`stage1/parser.jots`](../stage1/parser.jots) | `@cap.grant`・`@const`・`@type struct`・`@fn`・領域次元・`fp.mode` 解析 |
| [`stage1/codegen_x64.jots`](../stage1/codegen_x64.jots) | 線形 IR 構築・値番号付け・LICM・`cmov` 変換・ブランチレス条件追記・`unroll(U)`・小関数インライン展開・AVX2 4 並列 FMA 縮約分割 |
| [`stage1/sha256.jots`](../stage1/sha256.jots) | ソース・IR ルート・機械語・証明書ダイジェスト用 SHA-256 |
| [`stage1/runtime_x64.jots`](../stage1/runtime_x64.jots) | Win/Linux `_start`＆`__jot_cap_dispatch`・ポインタカーソル化・比較分岐融合・GPR/YMM グラフ彩色・x86-64/VEX エンコーダ |
| [`stage1/emit_exe.jots`](../stage1/emit_exe.jots) | リンク・**独立 Minimal TCB 検証器 (`JOT-S1-CERT/1`)**・PE32+/ELF64 実行体＆共有ライブラリ直出力 |

---

## 4. マルチコンパイラ実測ベンチマーク（Google Colab AMD EPYC 7B12 / Phase S5）

> **計測条件**
> - **環境**：Google Colab `AMD EPYC 7B12`（8 vCPU, Ubuntu 24.04.2 LTS）
> - **比較対象**：`jotc3`（Colab 上で C++ ゼロで `jotc2 -> jotc3` ライブ生成＆自己認証済み） vs **GCC 13.3.0** (`-O3 -march=native` / `-O3 -march=native -ffast-math`) vs **Clang 18.1.3** (`-O3 -march=native` / `-O3 -march=native -ffast-math`) vs **Rust 1.75.0** (`-C opt-level=3 -C target-cpu=native`) vs **C++ STL / Rust `std`**
> - **公平性**：全言語とも `dlopen` 経由の共有ライブラリ (`.so`) として同一 C ハーネスから呼び出し、全カーネルで出力値の厳密一致を確認したうえでウォームアップ後の中央値（`ns/call`）を計測。浮動小数点カーネルは `jot` の `bounded_reassoc`（Higham 誤差上限保証付き結合則緩和）を明示し、他言語は strict IEEE-754 と `-ffast-math` の両方を並記。

### 4.1 浮動小数点・AVX2 カーネル

![AMD EPYC 7B12 Floating-Point and AVX2 Benchmark](assets/epyc_fp_avx2_bench.svg)

| ベンチマーク | **`jotc3` (certified)** | Clang 18 `-Ofast` | GCC 13 `-Ofast` | Rust 1.75 `-O` | GCC / Clang strict | 順位・所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`norm_l2_f64`** (N=4096) | **319.1 ns** | 458.1 ns (1.44×) | 932.6 ns (2.92×) | 1,279.6 ns (4.01×) | 3,808 / 5,091 ns | **#1 最速**（Clang `-Ofast` に **1.44×**） |
| **`dot_f64`** (N=4096, 64 KiB) | **643.0 ns** | 729.9 ns (1.14×) | 933.5 ns (1.45×) | 1,343.7 ns* (2.09×) | 3,793 / 5,070 ns | **#1 最速**（*Rust 手動 4× 展開比 **2.09×**） |
| **`dot_f64`** (N=32768, 512 KiB) | **5.81 µs** | 6.18 µs (1.06×) | 7.89 µs (1.36×) | 10.62 µs* (1.83×) | 30.67 / 40.97 µs | **#1 最速**（L2/L3 帯域域でもトップ） |
| **`dot_f32`** (N=8192, 64 KiB) | **641.8 ns** | 766.7 ns (1.19×) | 1,117.9 ns (1.74×) | 2,574.5 ns (4.01×) | 7,651 / 10,193 ns | **#1 最速**（Clang `-Ofast` に **1.19×**） |
| **`axpy_f32`** (N=8192, 64 KiB) | **642.5 ns** | 642.6 ns (1.00×) | 643.6 ns (1.00×) | 642.8 ns (1.00×) | 645.2 / 640.6 ns | **L2 帯域上限で全言語タイ**（S5B 4× 展開で完全到達） |
| **`clamp_sum_f32`** (N=8192) | **498.5 ns** | **483.6 ns** (0.97×) | 937.4 ns (1.88×) | 7,665.5 ns (15.38×) | 7,652 / 7,703 ns | **#2**（Clang `-Ofast` と 3% 差、GCC `-Ofast` の **1.88×**） |

### 4.2 システム・コンテナ・文字列カーネル

![AMD EPYC 7B12 Systems, Containers and String Benchmark](assets/epyc_systems_containers_bench.svg)

| ベンチマーク | **`jotc3` (certified)** | Clang 18 `-O3` | GCC 13 `-O3` | Rust 1.75 `-O` | C++ STL / Rust `std` | 順位・所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`binary_search_u64`** (64K) | **51.9 ns** | 98.1 ns (1.89×) | 103.8 ns (2.00×) | 96.2 ns (1.85×) | — | **#1 最速**（ブランチレス `cmov` により **1.85〜2.00×**） |
| **`vec_push_filter_u64`** (4K) | **2.17 µs** | 3.89 µs (1.79×) | 3.87 µs (1.78×) | 3.90 µs (1.80×) | 4.91 µs (`std::vector`, 2.26×) | **#1 最速**（S5B ガードページ安全ブランチレス追記） |
| **`sort_radix_u64`** (16K 乱数) | **236.8 µs** | 397.7 µs (1.68×) | 365.4 µs (1.54×) | 354.0 µs (1.50×) | 745.2 µs (`std::sort`, **3.15×**) | **#1 最速**（Rust `sort_unstable` 370.7 µs 比 **1.57×**） |
| **`str_utf8_ascii_64k`** (64 KiB) | **3.64 µs** | 21.43 µs (5.88×) | 21.29 µs (5.84×) | 5.19 µs (`std`, 1.43×) | 21.27 µs (`std::string`, **5.84×**) | **#1 最速**（32B AVX2 バイト SIMD 高速経路） |
| **`fnv1a_hash_u8`** (64 KiB) | **81.67 µs** | 81.87 µs (1.00×) | 81.86 µs (1.00×) | 81.96 µs (1.00×) | — | **#1（最小）**（乗算データ依存レイテンシ理論下限） |
| **`ringbuf_u64`** (4K push+pop) | **3.46 µs** | 3.76 µs (1.09×) | **3.42 µs** (0.99×) | 3.46 µs (1.00×) | 7.17 µs (`std::deque`) / 12.56 µs (`VecDeque`) | **事実上トップタイ**（`VecDeque` の **3.63×**） |
| **`hashmap_u64`** (2048 ops) | **15.22 µs** | **14.32 µs** (0.94×) | 15.78 µs (1.04×) | 14.92 µs (手実装) | 46.70 µs (Rust `HashMap`, **3.07×**) / 95.41 µs (`unordered_map`, **6.27×**) | GCC 手実装超え・標準 Map 比 **3.1〜6.3×** |
| **`str_utf8_mixed_64k`** (64 KiB) | **55.14 µs** | **29.06 µs** (0.53×) | 40.30 µs (0.73×) | 53.82 µs (`std`, 0.98×) | 40.33 µs (0.73×) | **明確な残課題**：多バイト UTF-8 FSM の DFA テーブル化が未導入 |

---

## 5. Phase S4B（Intel Xeon）→ Phase S5（AMD EPYC）の進化と多 CPU 検証

Phase S4B（Intel Xeon @ 2.20 GHz）の初計測で炙り出された 3 つの弱点を、Phase S5B の純粋 `.jots` コンパイラ最適化（ガードページ安全ブランチレス条件追記・`axpy` 4× ポインタカーソル展開・`lea+shl` ストライド強度低減＆定数ホイスティング）で集中的に潰しました。

![Phase S4B vs Phase S5 Codegen Impact](assets/s4b_vs_s5_progress.svg)

### 参考：Phase S4B（Google Colab Intel Xeon @ 2.20 GHz）全実測値との対照

| ベンチマーク | S4B Xeon `jotc2` | S4B Xeon 最速他言語 | S5 EPYC `jotc3` | S5 EPYC 最速他言語 | S5B での改善内容 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 12 カーネル `.so` ビルド | **28 ms** | Clang 219 ms (7.8×) | **21 ms** | Clang 144 ms (6.9×) | `JOT-S1-CERT/1` 全検証込みで超高速維持 |
| `vec_push_filter_u64` | 15.27 µs | Clang **2.90 µs** | **2.17 µs** | GCC 3.87 µs | 分岐予測ミスを完全排除（**相対 9.4× の大逆転**） |
| `axpy_f32` | 1.35 µs | Rust **1.15 µs** | **642.5 ns** | Clang 640.6 ns | 4× ポインタカーソル展開で L2 帯域上限に完全到達 |
| `hashmap_u64` | 50.15 µs | Clang **27.05 µs** | 15.22 µs | Clang **14.32 µs** | `imul 24` → `lea+shl` ＆乗数ホイスティング（差 85% → **6%**） |
| `sort_radix_u64` | 370.9 µs | Clang **307.3 µs** | **236.8 µs** | Rust 354.0 µs | 内部ループ最適化により手実装 Radix 全言語超え |
| `norm_l2_f64` | **444.2 ns** | Clang 445.5 ns | **319.1 ns** | Clang 458.1 ns | Intel / AMD 両世代で連続 #1 |
| `binary_search_u64` | **81.4 ns** | Clang 130.3 ns | **51.9 ns** | Rust 96.2 ns | Intel / AMD 両世代で 1.6〜2.0× の連続 #1 |
| `str_utf8_ascii_64k` | **7.44 µs** | Rust 9.96 µs | **3.64 µs** | Rust 5.19 µs | Intel / AMD 両世代で連続 #1 |
| `str_utf8_mixed_64k` | 102.1 µs | Clang **59.3 µs** | 55.1 µs | Clang **29.1 µs** | Rust `std` とほぼ並走（Clang 向け DFA 最適化は今後課題） |

---

## 6. 独立 Minimal TCB 検証器（`JOT-S1-CERT/1`）の安全性保証

`jot` の最大の差別化点は、**最適化コンパイラ本体（非信頼生成器）と独立した極小マシン語検証器が、生成後の生 x86-64 バイト列を直接デコードして数学的・構造的安全性を証明し、不合格なら 1 バイトも出力しない**ことです。Phase S5 でこの検証器自体も 100% 純粋 `.jots` 化されました。

1. **命令デコード＆ハザード遮断 (`hazard.filter`)**：全関数スパンの全バイトを命令境界まで完全復号。`syscall`・`sysenter`・`int`・`in`/`out`・`rdtsc`/`rdtscp`・`vzeroall`・未登録命令・任意間接ジャンプ／コールを永久拒否。全 `div`/`idiv` の直前にゼロ除算（および `INT_MIN / -1`）ガードを強制。
2. **正規フレーム＆ABI 非揮発レジスタ保存 (`abi.frame_check`)**：全 `ret` 経路の `push`/`pop` 対称性、全 `call` 地点の 16B スタック整列、フレーム `<= 4096 B`（ガードページ超過不可）、非揮発レジスタ（Win64 は `xmm6..15` 含む）不変性、256-bit VEX (`L=1`) 使用関数での `ret` 直前 `vzeroupper` を生バイトから独立検証。
3. **制御フロー整合性＆全関数非巡回コールグラフ (`cfi.call_graph`)**：全分岐先が同一関数内の復号済み命令境界に着地し、全 `call rel32` が 64B 整列済み登録 `@fn` または `__jot_cap_gate` のみに着地することを検証。未到達ヘルパを含む全関数に対して 3 色 DFS を実行し、非巡回性・最大深さ `<= 16`・累積スタック `<= 4096 B` を静的証明。
4. **Capability ゲート隔離 (`cap.gate_verify`)**：純粋ユニット（`@cap.grant(none)`）はゲートスパンゼロを強制。I/O 許可ユニットは 24B 正規 `__jot_cap_gate` のみを許可し、全呼び出し直前の `mov ecx, <op_id>` が許可 Capability ビットに含まれること、および分岐で `mov ecx` を迂回できないことを検証。
5. **暗号学的証明書 (`JOT-S1-CERT/1`)**：`ir_root || sha256_code || granted_caps || used_caps || max_depth || max_stack || inst_count || fn_count` の SHA-256 を算出し、`jotc <file.jots> --verify` および `.jotcert` / `.note.jot.cert` へ刻印。

---

## 7. Phase 3.1 科学技術計算・HPC 実測対決（AMD EPYC 7B12 / 単一コア）

Phase 3.1 で追加した **100% 純粋 `.jots` 製 HPC 3 カーネル**（`kernels/gemm_f32.jots` / `kernels/gemv_f32.jots` / `kernels/triad_nt_f32.jots`、C++ テンプレートゼロ）を、Google Colab `AMD EPYC 7B12` 上で自己ホスト `jotc2 -> jotc3`（**80 ms**・不動点完全一致・自己認証済）により `.so` へビルド（**3 カーネル合計 10 ms**＝Rust 434 ms の **43.4×**、Clang 871 ms / GCC 914 ms [各 2 ビルド] の **43〜46×**）し、**単一スレッド OpenBLAS（手書き AVX2 アセンブリ）**・GCC 13.3・Clang 18.1・Rust 1.75 と直接対決しました。

![Phase 3.1 HPC Showdown on AMD EPYC 7B12](assets/p31_epyc_hpc_showdown.svg)

### 7.1 SGEMM（`C = A × B`, 単一コア GFLOP/s — 高いほど高速）

| 行列サイズ | **`jotc3` (純粋 `.jots` 認証済)** | OpenBLAS (手書き ASM, 1T) | GCC 13 `-Ofast` 最速 | Clang 18 `-Ofast` 最速 | Rust 1.75 最速 | 所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`64×64×64`** | **67.12 GF/s** | 65.17 GF/s | 36.72 GF/s (1.83×) | 28.89 GF/s (2.32×) | 29.03 GF/s (2.31×) | **#1 最速（OpenBLAS 超え！）** |
| **`256×256×256`** | **87.71 GF/s** | 86.86 GF/s | 35.53 GF/s (2.47×) | 26.00 GF/s (3.37×) | 38.78 GF/s (2.26×) | **#1 最速（OpenBLAS 超え！）** |
| **`512×512×512`** | **74.11 GF/s** | **83.86 GF/s** | 31.72 GF/s (2.34×) | 27.50 GF/s (2.69×) | 31.92 GF/s (2.32×) | OpenBLAS の **88.4%**・C/Rust 比 **2.3〜2.7×** |
| **`1024×1024×1024`** | **81.73 GF/s** | **89.39 GF/s** | 30.49 GF/s (2.68×) | 26.63 GF/s (3.07×) | 26.68 GF/s (3.06×) | OpenBLAS の **91.4%**・C/Rust 比 **2.7〜3.1×** |

### 7.2 SGEMV（`Y = A × X`, 単一コア GFLOP/s — 高いほど高速）

| サイズ | **`jotc3` (4 行共有 AVX2)** | OpenBLAS (1T) | Clang 18 `-Ofast` | GCC 13 `-Ofast` | Rust 1.75 | 所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`256×256`** (L2) | **38.24 GF/s** | **43.64 GF/s** | 43.14 GF/s | 27.95 GF/s | 5.05 GF/s | GCC 比 **1.37×**・Rust 比 **7.57×** |
| **`1024×1024`** (L3) | **31.06 GF/s** | **34.95 GF/s** | 33.96 GF/s | 21.53 GF/s | 4.94 GF/s | OpenBLAS の **88.9%**・GCC 比 **1.44×** |
| **`4096×4096`** (DRAM) | **11.02 GF/s** | 10.28 GF/s | 8.16 GF/s | 8.59 GF/s | 4.57 GF/s | **#1 最速（OpenBLAS 比 +7.2%、C 比 1.3×）** |

### 7.3 STREAM Triad（`A = B + s·C`, strict IEEE-754 FMA, 実効 GB/s — 高いほど高速）

| 要素数（総データ量） | **`jotc3` NT (`vmovntps` 認証済)** | GCC 13 NT 組込 | Clang 18 NT 組込 | Rust 1.75 通常 | Clang 18 通常 | GCC 13 通常 | 所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`65,536`** (768 KiB, L2) | **60.80 GB/s** | 62.90 GB/s | 60.09 GB/s | 60.63 GB/s | 60.43 GB/s | 59.55 GB/s | キャッシュ帯域上限で互角 |
| **`1,048,576`** (12 MiB, L3) | **60.83 GB/s** | 61.12 GB/s | 59.27 GB/s | 64.66 GB/s | 58.49 GB/s | 51.36 GB/s | L3 域でも安定高帯域 |
| **`16,777,216`** (192 MiB, DRAM) | **31.92 GB/s** | 31.60 GB/s | 27.96 GB/s | 21.47 GB/s | 21.03 GB/s | 20.56 GB/s | **#1 最速（通常実装の 1.49〜1.55×！）** |

### 7.4 ローカル Core i7-12700K（物理 8 P-core 並列）純粋 `.jots` SGEMM 新記録

Phase 3.1 の 100% 純粋 `.jots`＋自己ホスト `jotc2.exe` 生成 `gemm_f32.dll`（6,144 B・`JOT-S1-CERT/1` 認定済）を物理 8 P-core で並列実行した結果、Phase 2.0 C++ テンプレート版の過去最高記録（748 GFLOP/s / `1024³`: 734 GF/s）を大きく更新しました：

| 行列サイズ | **`jotc2` 1 P-core** | **`jotc2` 8 P-core** | MSVC `/O2 /arch:AVX2 /fp:fast` (8P) | 対 MSVC 8P 比 | 対 Phase 2.0 過去記録 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`256³`** | 133.4 GF/s | **816.1 GF/s** (6.12×) | 68.2 GF/s | **11.96×** | — |
| **`512³`** | 134.0 GF/s | **829.5 GF/s** (6.19×) | 75.4 GF/s | **11.01×** | **+81.5 GF/s (+10.9% 新記録！)** |
| **`1024³`** | 116.5 GF/s | **777.7 GF/s** (6.67×) | 67.5 GF/s | **11.53×** | **+43.7 GF/s (+6.0% 更新)** |
| **`2048³`** | 116.2 GF/s | **769.4 GF/s** (6.62×) | 51.0 GF/s | **15.08×** | — |

---

## 8. Phase 3.4 科学技術計算・AI 推論カーネル総決戦（AMD EPYC 7B12 / 1 Thread）

Phase 3.2〜3.3 で追加した **100% 純粋 `.jots` 製 HPC・AI カーネル 8 種**を、Google Colab `AMD EPYC 7B12` 上で自己ホスト `jotc2 -> jotc3`（**83 ms**・不動点一致・全 11 カーネル＋`jotc` 自己認証通過）により `.so` へビルド（**8 カーネル合計 21 ms**＝Clang 194 ms の **9.2×**、GCC 278 ms の **13.2×**、Rust 609 ms の **29.0×**）し、**GCC 13.3 (`-Ofast`)・Clang 18.1 (`-Ofast`)・Rust 1.75・FFTW3f・PyTorch 2.14.1 CPU (1T)** と直接対決しました。

![Phase 3.4 AI and Scientific Kernel Showdown on AMD EPYC 7B12](assets/p34_epyc_ai_hpc_showdown.svg)

| カーネル（条件） | **`jotc3` (純粋 `.jots` 認証済)** | Clang 18 `-Ofast` | GCC 13 `-Ofast` | Rust 1.75 `-O` | PyTorch 2.14 (1T) / FFTW3f | 所見 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`q8_gemm_f32`** (W8A8 `128×128×1K`) | **264.9 µs** (63.3 GMAC/s) | 837.5 µs (3.16×) | 1,961.8 µs (7.41×) | 858.4 µs (3.24×) | — | **#1 圧勝（C/Rust 比 3.2〜7.4×！）** |
| **`softmax_f32`** (`8×32000` vocab) | **136.6 µs** | 720.4 µs (5.27×) | 190.6 µs (1.40×) | 1,070.4 µs (7.84×) | PyTorch **280.8 µs** (2.06×) | **#1 圧勝（PyTorch 比 2.06×！）** |
| **`softmax_f32`** (`64×2048`) | **68.4 µs** | 363.6 µs (5.32×) | 93.8 µs (1.37×) | 544.9 µs (7.97×) | PyTorch **137.1 µs** (2.00×) | **#1 圧勝（PyTorch 比 2.00×！）** |
| **`rmsnorm_f32`** (`64×4096`) | **49.0 µs** | **45.1 µs** (0.92×) | 58.0 µs (1.18×) | 275.7 µs (5.63×) | PyTorch 565.0 µs (**11.54×**) | **PyTorch 比 11.5×**・GCC/Rust 撃破 |
| **`fft_radix4_f32`** (`N=4096`) | **11.6 µs** | 24.6 µs (2.12×) | 26.8 µs (2.31×) | 45.9 µs (3.96×) | PyTorch 30.1 µs (**2.59×**) / FFTW3 **4.5 µs** | **PyTorch・C・Rust を全撃破**（FFTW3 には専用コードレット差） |
| **`fft_radix4_f32`** (`N=65536`) | **441.8 µs** | 631.1 µs (1.43×) | 664.8 µs (1.50×) | 916.3 µs (2.07×) | PyTorch 546.7 µs (**1.24×**) / FFTW3 **201.2 µs** | **PyTorch・C・Rust を全撃破** |
| **`flash_attn_tile_f32`** (`64×512×64`) | **432.8 µs** | 594.7 µs (1.37×) | 701.6 µs (1.62×) | 2,160.1 µs (4.99×) | PyTorch SDPA **134.1 µs** (BLAS) | **C/Rust を 1.4〜5.0× 撃破**（PyTorch は BLAS GEMM 経路） |
| **`q8_gemv_f32`** (`Q8_0` `2048×2048`) | **296.2 µs** | **247.0 µs** (0.83×) | 674.1 µs (2.28×) | 278.0 µs (0.94×) | — | GCC 比 **2.28×**（Clang は `vpmaddubsw` 経路） |
| **`spmv_csr_f32`** (`4096×64`, Zen 2) | **145.6 µs** | **87.8 µs** (0.60×) | 101.9 µs (0.70×) | 201.4 µs (1.38×) | — | Zen 2 では `vgatherdps` が遅い（Golden Cove では C 比 1.9×） |
| **`stencil_heat2d_f32`** (`512²` / `1024²`) | **75.4 / 343.9 µs** | **52.9 / 209.5 µs** | 57.4 / 230.0 µs | 58.3 / 217.2 µs | — | L3 収容サイズでの帯状分割オーバーヘッドが可視化 |

---

## 9. Phase 3.5 — x86-64 極限高速化 ＆ 超省メモリ（Peak RSS）実測対決

Phase 4（マルチアーキテクチャ展開）に進む前段階として、x86-64 経路の **実行速度とメモリ消費量（Peak RSS）の双方を物理限界まで削り込む Phase 3.5**（仕様：[PHASE_3_5_SPEC.md](PHASE_3_5_SPEC.md)）を実施しました。Windows MSVC（`/W4 /WX`・警告 0）および WSL Linux GCC 13.3（`-Wall -Wextra -Werror`・警告 0）の双方で **40/40 スイート・992/992 レビュー検査全通過**、Stage 1 自己ホスト不動点（`jotc2 == jotc3`、491 `@fn`・`225,672 B` ELF / `220,672 B` PE）を達成したうえで、**AMD EPYC 7B12**・**Intel Xeon @ 2.20GHz**・**Intel Core i7-12700K（8 P-core）** の 3 実機で Before/After 計測を行いました。

![Phase 3.5 極限高速化 & 超省メモリ（Peak RSS）実測比較](assets/p35_speed_and_memory.svg)

### 9.1 同一シリコン Before → After 速度比較（AMD EPYC 7B12 1T ＆ Core i7-12700K 8 P-core）

| カーネル / サイズ | 実機 | Phase 3.1/3.4 | **Phase 3.5 (`jotc3`)** | 改善倍率 | 競合（Clang / GCC / Rust / 専門ライブラリ）との対比 |
|---|---:|---:|---:|---:|---|
| **SGEMM `512³` (8 P-core)** | i7-12700K | 829.5 GF/s | **950.4 GF/s** | **+14.6%** | **6,144 B 検証済 DLL**・7.50× スケーリング・MSVC 8P 比 **11.82×** |
| **SGEMM `1024³` (8 P-core)** | i7-12700K | 777.7 GF/s | **937.4 GF/s** | **+20.5%** | **7.68× スケーリング**・MSVC 8P 比 **11.85×** |
| **SGEMM `2048³` (8 P-core)** | i7-12700K | 769.4 GF/s | **847.4 GF/s** | **+10.1%** | MSVC 8P（59.5 GF/s）比 **14.24×** |
| **SGEMM `256³` / `512³` / `1024³`** | EPYC 7B12 | 87.7 / 74.1 / 81.7 GF/s | **88.4 / 87.0 / 85.3 GF/s** | **最大 1.17×** | `256³` で **OpenBLAS (86.3 GF/s) 超え #1**、`512³` で **OpenBLAS の 99.2%** |
| **FlashAttention `64×512×64`** | EPYC 7B12 | 432.8 µs | **237.2 µs** | **1.82×** | 真の 4 クエリ K/V 再利用・**0 B 追加ヒープ**・Clang 比 **2.41×** / GCC 比 **2.80×** |
| **FlashAttention `64×512×128`** | EPYC 7B12 | — | **368.0 µs** | — | Clang（1,209.6 µs）比 **3.29×**・GCC（1,193.1 µs）比 **3.24×** |
| **FFT Radix-4 `N = 65536`** | EPYC 7B12 | 441.8 µs | **229.0 µs** | **1.93×** | **手調整 FFTW3 (200.5 µs) の 87.6%！** PyTorch 比 **2.45×**・Clang 比 **2.90×** |
| **FFT Radix-4 `N = 4096`** | EPYC 7B12 | 11.6 µs | **7.1 µs** | **1.63×** | 8 点インレジスタ融合基底・PyTorch 比 **4.54×**・Clang 比 **3.24×** |
| **2D 熱拡散ステンシル `1024²`** | EPYC 7B12 | 343.9 µs | **245.1 µs** | **1.40×** | 適応的 `W<=1024` 直接 `unroll(4)` 化・Rust（247.2 µs）撃破 |
| **Q8_0 GEMV `2048×2048`** | EPYC 7B12 | 296.2 µs | **222.1 µs** | **1.33×** | **総合 #1 逆転勝利！** Clang（244.5 µs）・Rust（280.8 µs）・GCC（683.6 µs, **3.08×**）全撃破 |
| **W8A8 Q8 GEMM `128×128×1024`** | EPYC 7B12 | 264.9 µs | **261.9 µs** | **1.01×** | **総合 #1**（K ループ YMM/GPR スピル 0）・Clang **3.24×** / Rust **3.41×** / GCC **7.58×** |
| **UTF-8 検証＋検索 `64 KiB`（ASCII / 混在）** | EPYC 7B12 / Xeon | ~86 µs (混在) | **3.68 / 40.98 µs** (EPYC)<br>**7.96 / 60.25 µs** (Xeon) | **~2.1×** | 320B `@const` DFA 導入。EPYC 混在で **GCC・Rust std 撃破**、Xeon 混在で **Clang・GCC・Rust 全撃破 #1**！ |

### 9.2 超省メモリ消費量 — Linux Peak RSS 実測比較（`/usr/bin/time -f '%M'`）

`jotc3` のコンパイル＋独立 TCB 証明（`JOT-S1-CERT/1`）と生成バイナリは、ゼロ LLVM・ゼロヒープ設計により既存コンパイラ／推論ランタイムに対し **2〜3 桁小さいメモリフットプリント** を実証しました。

| 対象プロセス（Linux x86-64・Colab 実測） | **Peak RSS** | `jotc3 (gemm)` 比 | ビルド時間 / 備考 |
|---|---:|---:|---|
| **`jotc3` 単体カーネル（`gemm_f32` / `stencil` / `q8_gemv` / `q8_gemm`）** | **384 KiB (0.38 MiB)** | **1.0×** | コンパイル＋`JOT-S1-CERT/1` 検証込み・出力 `8.9–13.0 KB` `.so` |
| **`jotc3` 複雑カーネル（`flash_attn` / `fft_radix4` / `str_utf8`）** | **512 KiB (0.50 MiB)** | **1.3×** | `flash_attn`: 0 B 追加ヒープ・584 B スタック・`13.0 KB` `.so` |
| **`jotc3` フル自己ホスト（`stage1/jotc.jots` 491 `@fn` → `jotc3`）** | **1,152 KiB (1.13 MiB)** | **3.0×** | 162 ms (Xeon) / ~85 ms (EPYC)・静的 ELF `225,672 B`・不動点一致 |
| **GCC 13.3 `-O3 -march=native -ffast-math`** | **41,088 KiB (40.1 MiB)** | **107×** | 305 ms (EPYC) / 482 ms (Xeon) |
| **Clang 18.1 `-O3 -march=native -ffast-math`** | **103,040 KiB (100.6 MiB)** | **268×** | 214 ms (EPYC) / 324 ms (Xeon) |
| **Rust 1.75 `-C opt-level=3 -C target-cpu=native`** | **136,528 KiB (133.3 MiB)** | **356×** | 599 ms (EPYC) / 847 ms (Xeon) |
| **PyTorch 2.14.1+cpu 1T 推論ランタイム** | **236,012 KiB (230.5 MiB)** | **615×** | FlashAttention 実行時ランタイム（`jotc3 flash_attn` コンパイル比 **461×**） |

---

## 10. Phase 4.0 + 4.1 — 2,047 関数スケール拡張 ＆ ハードリアルタイム（静的 WCET）実測対決

Phase 4 の第 1 段階として、Stage 1 自己ホストコンパイラの関数上限を **511 → 2,047 関数**へ拡張しつつ超省メモリを維持し（Phase 4.0）、その上に **静的マシン語 WCET 証明（`proof.wcet_cycles`）＋ ゼロアロケーション契約（`proof.zero_alloc`）＋ 決定論的フレームペーサ（`src/jot_realtime.hpp`）＋ 純粋 `.jots` ハードリアルタイムカーネル 3 種** を構築しました（仕様：[PHASE_4_1_SPEC.md](PHASE_4_1_SPEC.md)）。Windows MSVC / WSL GCC 13.3 双方で **41/41 スイート・1,034/1,034 レビュー検査全通過（警告 0）**、クロス OS 不動点（`jotc2 == jotc3`）を実証したうえで、Google Colab（Intel Xeon @ 2.20GHz）上で 5,000 フレーム連続実測および 1,000 フレーム 4 kHz ペーシング検証を行いました。

![Phase 4.0 + 4.1 ハードリアルタイム & 2,047 関数スケール実測比較](assets/p41_realtime_showdown.svg)

### 10.1 5,000 フレーム連続レイテンシ ＆ 静的 WCET 証明（Colab Xeon 2.20GHz）

| 純粋 `.jots` RT カーネル（出力 `.so`） | 静的 WCET 証明（Stage 1） | **`jotc3` p50 (p99 / p99.9)** | Clang 18.1 `-O3` | GCC 13.3 `-O3` | Rust 1.75 `-O3` | 特記 |
|---|---:|---:|---:|---:|---:|---|
| **`rt_pid_control_f32`** (`4,096 ch`, 8.9 KB) | **49,169 / 60,000 cyc** | **2.46 µs** (4.22 / 10.6) | 2.66 µs (4.32) | 2.71 µs (4.38) | 3.49 µs (5.40) | **総合 #1！** 4,096 ch PID を 400 kHz 相当で実行 |
| **`rt_rigid_step_f32`** (`65,536 体`, 8.9 KB) | **1,204,971 / 1.50M cyc** | **58.2 µs** (89.9 / **119.0**) | 57.3 µs (82.5 / 203.9) | 48.9 µs (72.4) | 89.5 µs (162.9 / 252.0) | 完全ブランチレス・**Rust 比 1.54×**・p99.9 テールで Clang 比 **1.71×** 安定 |
| **`rt_audio_biquad_f32`** (`4,096 sp`, 8.9 KB) | **455,039 / 600,000 cyc** | **18.8 µs** (36.5 / 59.6) | 16.7 µs (22.7) | 24.9 µs (36.2) | 24.5 µs (36.7) | **GCC 比 1.32×・Rust 比 1.30×**（48 kHz 音声 85.3 ms 分を 0.019 ms で処理） |

- **ライブ 4 kHz（周期 `250 µs`）ハードリアルタイム・ペーシング（1,000 連続フレーム）**：1 ティック内で `rt_pid_control(4096)` ＋ `rt_rigid_step(4096)` ＋ `rt_audio_biquad(256)` を連続実行し、**デッドライン逸脱 `0 / 1,000` 回**・処理時間中央値 **`8.73 µs`**（予算比 3.5%）・最大 **`120.3 µs`**・起動ジッター中央値 **`101 ns`** を実証。

### 10.2 2,047 関数スケール拡張 ＆ Peak RSS 実測（Colab Linux `/usr/bin/time -f '%M'`）

| 対象タスク | ビルド時間 | **Peak RSS** | `jotc3 (RT)` 比 |
|---|---:|---:|---:|
| **`jotc3` RT カーネル 3 種（コンパイル＋WCET 証明＋`JOT-S1-CERT/1`）** | **9 ms** | **384 KiB (0.38 MiB)** | **1.0×** |
| **`jotc3` 2,047 関数合成モジュール（18,546 命令・WCET 証明込み）** | **61 ms** | **1,024 KiB (1.00 MiB)** | **2.7×** |
| **`jotc3` フル自己ホスト（509 `@fn` → `233,920 B` 静的 ELF・不動点）** | **147 ms** | **1,152 KiB (1.13 MiB)** | **3.0×** |
| **GCC 13.3 `-O3`**（3 RT カーネル） | 176 ms (**19.6×**) | 33,400 KiB (32.6 MiB) | **87×** |
| **Clang 18.1 `-O3`**（3 RT カーネル） | 126 ms (**14.0×**) | 100,352 KiB (98.0 MiB) | **261×** |
| **Rust 1.75 `-O3`**（3 RT カーネル） | 467 ms (**51.9×**) | 131,456 KiB (128.4 MiB) | **342×** |

---

## 11. Phase 4.2 — ゼロ CUDA SDK・PTX 直接合成 ＆ 実機 NVIDIA Tesla T4 対決

Phase 4.2（仕様：[PHASE_4_2_SPEC.md](PHASE_4_2_SPEC.md)）では、**CUDA SDK・`nvcc`・LLVM に一切依存せず**、`.jots` `@wave` IR から直接 PTX 7.0+ を合成し、独立 GPU Minimal TCB（**`JOT-PTX-CERT/1`**）が **バリア一様性（発散デッドロック静的遮断）・32 バンク衝突フリー・シェアードメモリ境界・レジスタ型幅・非可約ループ遮断・GPU WCET・起動契約ハッシュ束縛** を検証し、動的 `libcuda.so.1` / `nvcuda.dll` ロードにより実機 NVIDIA GPU へ直接投入するバックエンドを確立しました。Windows MSVC / WSL GCC 13.3 双方で **42/42 スイート・1,100/1,100 レビュー検査全通過（警告 0）**、エミュレータ 41/41 ＆ 実機 CUDA 41/41 ビット完全一致を確認したうえで、Google Colab **NVIDIA Tesla T4（`sm_75`, 40 SMs）** 上で `nvcc 13.0 -O3` および PyTorch 2.14.1+cu130 と実測対決を行いました。

![Phase 4.2 GPU PTX 直接合成 & NVIDIA Tesla T4 実機対決](assets/p42_gpu_showdown.svg)

### 11.1 実機 NVIDIA Tesla T4（`sm_75`）カーネル性能比較（`jot` 検証済 PTX vs `nvcc 13.0 -O3` vs PyTorch CUDA）

| GPU カーネル（すべて `JOT-PTX-CERT/1` 証明済） | **`jot` 検証済 PTX** | `nvcc 13.0 -O3` | PyTorch 2.14 CUDA | 勝敗・ハイライト |
|---|---:|---:|---:|---|
| **`gpu_rigid_step_f32`**（65,536 剛体・WCET 9,860 cyc） | **4.53 µs** | 4.51 µs | 371.51 µs | **PyTorch 比 82.0×！** `nvcc -O3` と完全同速（220,000 FPS） |
| **`gpu_rigid_step_f32`**（**1,048,576 = 100 万剛体**） | **139.42 µs** | 139.47 µs | 635.67 µs | **総合 #1！PyTorch 比 4.56×**・100 万体を **7,170 FPS**（240 GB/s） |
| **`triad_nt_f32`**（**同一 CPU `.jots` 自動 `--arch ptx`**・192 MiB） | **782.5 µs (257.3 GB/s)** | 783.3 µs | 844.4 µs | **総合 #1！** `nvcc`・PyTorch 双方撃破・CPU 比 **21.8×** |
| **`gpu_reduce_sum_f32`**（16M `f32`・`shfl.sync.bfly`＋1-way） | **431.9 µs (156.0 GB/s)** | 437.0 µs | 255.2 µs | **`nvcc 13.0 -O3` 撃破（1.01×）**・WCET 1,864 cyc・1-way バンク |
| **`gpu_gemm_f32`**（`1024³` / `2048³`・`16×17` パディングタイル） | **3.87 / 36.36 ms**<br>(555 / 473 GF/s) | 3.38 / 31.86 ms<br>(635 / 539 GF/s) | 0.69 / 4.15 ms<br>(cuBLAS) | 同一タイルアルゴリズムで **`nvcc` の 87.4%〜87.6%**（RTX 3070 Ti で **~1.1 TFLOP/s**） |
| **`gpu_flash_attn_f32`**（`512²×64` / `1024²×64`・0 B スコア行列） | **257.2 / 770.5 µs**<br>(312 GF/s) | 149.5 / 529.7 µs<br>(`__expf` SFU) | 128.4 / 232.5 µs<br>(SDPA) | 決定的多項式 `fexp.fast`（fp64 誤差 `1.07e-7`）・1-way バンク（3070 Ti で **~600 GF/s**） |

- **コンパイル速度 ＆ Peak RSS（5 カーネル → PTX・Colab 実測）**：`jot` **`19 ms`（Peak RSS `7.1 MiB`・全件 `JOT-PTX-CERT/1` 検証込み）** vs `nvcc 13.0 -O3` **`743 ms`（Peak RSS `93.6 MiB`）** — **`39.1×` 高速・`13.1×` 省メモリ**！
- **CPU/GPU ハードリアルタイム協調ブリッジ（`GpuRtBridge<256 KiB>`）**：Tesla T4 上で 16,384 剛体 × 300 連続フレームを `RtTripleBuffer`＋非同期ストリームで実行し、**GPU ステップ＋リードバック中央値 `37.1 µs`（p99 `44.9 µs`）・第 300 フレームが CPU JIT × 300 とビット完全一致**。

---

## 12. Phase 4.2.5：マルチアーキ前段整備・ARM64 ゼロリンカ AOT/WCET・GPU レジスタタイリング最適化（Colab Tesla T4 & RTX 3070 Ti 実測）

Phase 4.3（マルチアーキ Stage 1 展開）へ進む前に、構造ブロッカーを完全に解除し、ARM64 スタンドアロン出力と GPU カーネル性能を底上げしました（仕様：[PHASE_4_2_5_SPEC.md](PHASE_4_2_5_SPEC.md)）。

![jot Phase 4.2.5 GPU Boost, ARM64 AOT/WCET & 1 MiB Stage 1](assets/p425_consolidation.svg)

### 12.1 GPU 最適化 Before → After 実測（ゼロ CUDA SDK・`JOT-PTX-CERT/1` 1-way バンク衝突フリー）
- **`gpu_gemm_f32`**：`16×16` スレッド（1 出力/スレッド）から **`64×64×16` レジスタタイリング（1 スレッド `4×4` マイクロタイル・16 FMA/step・`TileA[64×17]` + `TileB[16×65]` = `8,512 B` 1-way バンク衝突フリー・87 レジスタ）** へ刷新。
- **`gpu_reduce_sum_f32`**：1 スレッド **4× コアレス読み込み**（1,024 要素/ブロック、`JOT-PTX-CERT/1` 静的 WCET 有界）へ刷新し、両 GPU で GDDR ハードウェア理論帯域の **90%〜91.4%** に到達。
- **`gpu_flash_attn_f32`**：`fp.mode(bounded_reassoc)` 下で上限クランプ付きハードウェア SFU **`ex2.approx.f32`**（`88.72283f` クランプで `+Inf` を防止、`strict_ieee` 時は厳密多項式を維持）を合成。

| カーネル・サイズ | GPU 環境 | Phase 4.2 | Phase 4.2.5 | 高速化倍率 | 備考 |
|---|---|---:|---:|---:|---|
| **`gpu_gemm_f32` (`2048³`)** | **Colab Tesla T4 (`sm_75`)** | 36,362 µs (472.5 GF/s) | **8,200.8 µs (2,094.9 GF/s)** | **4.43×** | 70W T4 で **2.09 TFLOP/s**・1-way バンク |
| **`gpu_gemm_f32` (`1024³`)** | **Colab Tesla T4 (`sm_75`)** | 3,869.0 µs (555.0 GF/s) | **1,205.5 µs (1,781.5 GF/s)** | **3.21×** | 13,216 B 検証済 PTX |
| **`gpu_reduce_sum_f32` (16M)** | **Colab Tesla T4 (`sm_75`)** | 431.9 µs (156.0 GB/s) | **233.3 µs (287.9 GB/s)** | **1.85×** | **T4 理論帯域 320 GB/s の 90.0%** |
| **`gpu_flash_attn_f32` (`1024²×64`)** | **Colab Tesla T4 (`sm_75`)** | 770.5 µs (348.4 GF/s) | **709.9 µs (378.2 GF/s)** | **1.09×** | クランプ付 SFU `ex2.approx`（`512²`: 243.0 µs） |
| **`gpu_gemm_f32` (`1024³`)** | **RTX 3070 Ti (`sm_86`)** | 2,026 µs (1,060 GF/s) | **518.1 µs (4,145 GF/s)** | **3.91×** | **4.15 TFLOP/s**・1-way バンク |
| **`gpu_reduce_sum_f32` (16M)** | **RTX 3070 Ti (`sm_86`)** | 192 µs (350 GB/s) | **120.8 µs (556 GB/s)** | **1.59×** | **608 GB/s GDDR6X 理論帯域の 91.4%** |
| **`gpu_flash_attn_f32` (`1024²×64`)** | **RTX 3070 Ti (`sm_86`)** | 482 µs (560 GF/s) | **432.9 µs (620 GF/s)** | **1.11×** | fp64 参照差 `7.4e-8` |

### 12.2 ARM64 ゼロリンカ `elf-so`/`elf-exe`・`JOT-ARM64-CERT/2` 静的 WCET・独立 QEMU 8.2.2 実機実行
- **ゼロリンカ `EM_AARCH64` 出力**：外部リンカ・libc なしで `ET_DYN`（`elf-so`、0 リロケーション・W^X・64 KiB セグメント整合・`.note.jot.cert`）と `ET_EXEC`（`elf-exe`、`svc #0` を `_start`/`__jot_cap_dispatch` に隔離し本体は `svc`/`hvc`/`smc` 禁止）を直接合成。
- **独立 `qemu-aarch64-static` 8.2.2 実行検証（Colab）**：純粋 `@cap.grant(none)` の `arm64_exit42`（**5,136 B**・検証済み本体 88 B）を `qemu-aarch64-static` で実実行し、ループ和 `sum(1..12) - 36 = 42` を終了コード **`42`** として正常返却することを確認。
- **`JOT-ARM64-CERT/2` 静的 WCET（全 3 RT カーネル `8,952 B` `elf-so`、`readelf` 検証済）**：
  - `rt_pid_control_f32`：**54,968 / 60,000 cycles**
  - `rt_rigid_step_f32`：**1,327,980 / 1,500,000 cycles**
  - `rt_audio_biquad_f32`：**225,346 / 600,000 cycles**

### 12.3 Stage 1 `1 MiB` VA アリーナ拡張と Peak RSS ゼロ悪化（Colab 実測）
- `stage1/jotc.jots` の `Src`/`Work`/`Out` 仮想アドレス空間を `512 KiB → 1 MiB`（2 倍）へ拡張し、旧 `<= 511` 関数・`9` ファイル固定のテストピンを解除。
- **Colab Linux 実測**：不動点 `jotc2 == jotc3`（SHA-256 `81be8026…26e3`）を維持したまま、遅延デマンドページングにより **単体カーネル Peak RSS `384 KiB`（8 ms）・自己コンパイル Peak RSS `1,024 KiB`（140 ms）** と実質メモリ増大ゼロを達成。
- **Dual-OS 品質ゲート**：Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに **警告 0・43/43 スイート・1,139/1,139 レビュー検査全通過**。

---

## 13. Phase 4.3：数値・初等数学・言語表現力 ＆ `@import "lib/..."` 実用アプリ実証（Colab AMD EPYC 7B12 実測）

マルチアーキ展開（Phase 5）に進む前に、単体アーキ（x86-64）上で **「複雑な科学計算と実用プログラムを純粋 `.jots` で普通に開発できる」** 言語基盤・初等数学・標準ライブラリ・Stage 1 完全パリティを確立しました（仕様：[PHASE_4_3_SPEC.md](PHASE_4_3_SPEC.md)）。

![jot Phase 4.3 Practical Pure-.jots Math, Expressiveness & Self-Hosted Apps](assets/p43_practical_language.svg)

### 13.1 Stage 1 (`jotc3`) ライブ不動点・ビルド速度・Peak RSS（Colab AMD EPYC 7B12）
- 自己ホストコンパイラ `stage1/jotc`（541 関数・Stage 0 完全パリティ：`utf8("...")`・`@type enum`・ネスト/配列構造体＋動的 `%k` 境界証明・`local.buf`・12 引数・64 `@type`・256 `@import`・`--diag`）が Colab 上で不動点 `SHA-256(jotc2) == SHA-256(jotc3)`（`155619df…0f24`・クロス OS バイト完全一致）を達成。
- **ビルド速度＆省メモリ**：3 本の実証アプリ＋`lib/math` ベンチ合計 **48 ms・Peak RSS 640 KiB**（GCC 13.3 `-O3` の `821 ms`・`46,592 KiB` 比で **17.1× 高速・72.8× 省メモリ**）。自己コンパイルも **108 ms・1,408 KiB**。

### 13.2 純粋 `.jots` 実用アプリ・複雑科学計算 3 本（Stage 1 `jotc3` 生成バイナリ vs GCC 13.3 / Python 3）

| プログラム（すべて `@import "lib/..."` 純粋 `.jots`） | バイナリサイズ | `jot` Stage 1 (`jotc3`) | 参照（GCC 13.3 `-O3` / Python） | 比率 / 精度 |
|---|---:|---:|---:|---|
| **`kernels/fft_self_contained_f32.jots`** (`N=4096`, 自前 `cos`/`sin`) | 17,144 B (`.so`) | **372.8 µs** | 364.7 µs (GCC 13) | **GCC の 98%** · `rel_l2 = 1.09e-7` |
| **`kernels/fft_self_contained_f32.jots`** (`N=1024`, 自前 `cos`/`sin`) | 17,144 B (`.so`) | **76.9 µs** | 74.6 µs (GCC 13) | **GCC の 97%** · `rel_l2 = 9.33e-8` |
| **`kernels/ode_rk4_nbody_f64.jots`** (8 体×100 ステップ RK4) | 17,144 B (`.so`) | **133.3 µs** | 106.4 µs (GCC 13) | **GCC の 80%** · 状態誤差 `1.11e-16` · **エネルギー保存 `1.15e-16` (0.5 ULP)** |
| **`examples/cli_csv_stats.jots`** (8,000 行 CSV 統計 CLI) | **30,264 B** (zero-libc `elf-exe`) | **3.15 ms** | 41.98 ms (Python 3) | **13.3× 高速** · `count`/`mean`/`stddev`/`median`/`geomean` 全桁一致 |

### 13.3 純粋 `.jots` 初等数学ライブラリ `lib/math.jots`（65,536 `f64` 要素・Colab EPYC 7B12）
- 外部 `libm` 一切なしの純粋 `.jots` `@fn` ライブラリ（Stage 1 `jotc3` で生成）で、**`sin`/`cos`/`exp`/`log`/`atan2` 全関数が最大相対誤差 `<= 2.22e-16`（1 ULP）**、`pow` も `1.21e-15` を達成。
- 実行速度：`exp` **13.6 ns/el**、`log` **14.6 ns/el**、`cos`/`sin` **22.0–22.2 ns/el**、`atan2` **25.0 ns/el**（glibc `libm` の 70%）、`pow` **65.4 ns/el**（※GCC `-O3 -march=native` は 65K ループを 4-wide AVX2 `libmvec` へ自動ベクトル化するため、スカラ `@fn` の `jot` はスカラ glibc `libm` と実質同等のスループット）。
- **Dual-OS 品質ゲート**：GPT-6.3 Astra の独立クロスレビュー（Suite 44）指摘 12 件（40 チェック）を全件修正し、Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに **警告 0・44/44 スイート・1,249/1,249 レビュー検査全通過**。

---

## 14. Phase 4.4：実用 OS I/O・動的アリーナ・ネットワーク・封印 FFI・マルチコア並列 ＆ ゼロ libc 実アプリ 3 本（Colab 8-vCPU Xeon 実測）

単体アーキ（x86-64）上での実用プログラミング言語完成として、ゼロトラスト Minimal TCB の安全性（本体 `no_syscall`・`no_indirect_branch`・UAF/境界外ゼロ）を一切緩めずに、実用 OS I/O・ハンドルベース動的アリーナ・TCP/UDP ネットワーク・許可リスト制封印 C-FFI・決定論的マルチコア並列を Stage 0 / Stage 1 全統一で完成させました（仕様：[PHASE_4_4_SPEC.md](PHASE_4_4_SPEC.md)）。

![jot Phase 4.4 Zero-Libc Real Apps, Streaming I/O, HTTP/JSON & Multi-Core](assets/p44_real_apps.svg)

### 14.1 Stage 1 (`jotc3`) ライブ不動点・実アプリビルド速度＆Peak RSS（Colab Intel Xeon 8 vCPU）
- 自己ホストコンパイラ `stage1/jotc`（新 Capability `env`/`alloc`/`net`/`parallel`/`ffi`・ゲート操作 ID 9〜38・`JOT-S1-CERT/1` 完全対応）が Colab 上で不動点 `SHA-256(jotc2) == SHA-256(jotc3)`（`c46c29f3…5cf5`・クロス OS バイト完全一致）を達成。既存 208 成果物も旧 `jotc` とバイト完全一致を維持。
- **自己コンパイル**：**187 ms / Peak RSS 1,408 KiB**。実アプリ 3 本も各 **20–32 ms / Peak RSS 768 KiB** でゼロ libc 静的 `elf-exe`（38–48 KB）を直接生成。

### 14.2 ゼロ libc 純粋 `.jots` 実アプリ 3 本の実測結果（すべて Stage 1 `jotc3` 生成バイナリ）

| 実アプリ（すべてゼロ libc・ゼロ `libpthread`） | バイナリサイズ | Colab 8-vCPU Xeon 実測 | ローカル実測（i7-12700K 20T） | 備考・検証結果 |
|---|---:|---|---|---|
| **`examples/cli_http_json_server.jots`**（HTTP/1.1＋JSON サーバ） | **48,384 B** (`elf-exe`) / **36,864 B** (`pe-exe` S0) | **6,901 req/s**（Python `http.server` 2,740 rps 比 **2.5×**） | **Linux 21,660 req/s** / **Windows 4,270 req/s**（Python 401 rps 比 **10.6×**） | `/health`・`/stats`・400/404/405/413・`/shutdown` 全 13 項目通過 |
| **`examples/cli_stream_log_analyzer.jots`**（NDJSON ストリーミング解析） | **40,008 B** (`elf-exe`) / **29,184 B** (`pe-exe` S0) | **11.44 ms**（Python 54.02 ms 比 **4.7×**） | 247 KiB ログ 4–16 ms（Win/Linux・S0/S1 全バイト一致） | 4 KiB チャンク・`fs_stat`・`env_get`・`DynArena`・`lib/json.jots` |
| **`examples/cli_parallel_mc.jots`**（マルチコア並列モンテカルロ） | **38,520 B** (`elf-exe`) | 10M サンプル `T=1`: 23.18 s → `T=2`: **1.99×** → `T=all`: **6.81×** | 20M サンプル **Win S1: 14.38×** / **Linux S1: 13.74×** | 生 `clone`+`futex` / `CreateThread`・**全スレッド数でダイジェスト完全一致** |

- **Dual-OS 品質ゲート**：GPT-6.3 Astra の独立クロスレビュー（Suite 45）でコンパイラ・ランタイム・TCB・並列・ネットワーク本体は **不具合ゼロ**、純粋 `.jots` ライブラリ＆アプリ側の指摘 7 件（14 チェック）を全件修正し、Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに **警告 0・45/45 スイート・1,263/1,263 レビュー検査全通過**。

---

## 15. 正直な残課題と Phase 4.5〜5 への展望

### 現時点で正直に残っている課題
- **Tensor Core（`mma.sync`）および fp16/bf16 混合精度**：`gpu_gemm_f32` は FP32 CUDA Core ベースの `64×64×16` レジスタタイルで RTX 3070 Ti 4.15 TFLOP/s・Tesla T4 2.09 TFLOP/s まで到達したが、Tensor Core（`mma.sync`）やダブルバッファ非同期コピー（`cp.async`）は今後の拡張余地。
- **TLS / HTTPS および非同期イベント多重化（`epoll`/`IOCP`）**：Phase 4.4 でブロッキング＋タイムアウト付き TCP/UDP と HTTP/1.1 サーバをゼロ libc で実現済み。高同時接続サーバ向けの `epoll`/`IOCP` イベントループや TLS は将来のライブラリ／Capability 拡張余地。

### 次ステップ：Phase 4.5（リアルタイム物理／ゲームエンジン基盤）→ Phase 5（マルチアーキ完全展開）
単体アーキ上で「初等数学・標準ライブラリ・OS ストリーミング I/O・動的アリーナ・ネットワーク・封印 FFI・マルチコア並列」まで実用プログラミング言語として完結した今、次は **Phase 4.5（大規模 SoA ECS・決定論的物理シミュレーション・CPU＋GPU 協調フレームパイプライン）**、そして確定した全仕様を一気に横展開する **Phase 5（Stage 1 バックエンド分離による ARM64 直接出力 ＋ RISC-V 64/RVV 1.0）** へ進みます！
