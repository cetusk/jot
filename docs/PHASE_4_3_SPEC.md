# Phase 4.3 実装仕様書：数値・初等数学・言語表現力 ＆ `@import` 標準ライブラリ基盤

**ステータス**：仕様確定（v1.0）
**前提**：Phase 4.2.5 完了（43/43 スイート・1,139/1,139 レビュー検査・Windows MSVC & WSL GCC 13.3 警告 0・Stage 1 1 MiB VA 不動点・ARM64 ゼロリンカ AOT/WCET・GPU PTX 最適化）。
**目的**：マルチアーキ展開（Phase 5）に進む前に、**単体アーキ（x86-64、既存 ARM64/PTX 非破壊）上で「複雑な科学技術計算と実用プログラムを純粋 `.jots` で普通に開発できる」言語表現力・初等数学・インポート可能標準ライブラリ・開発者診断** を確立する。

---

## 0. 不変条件（絶対に壊さないもの）

1. **既存テスト・バイナリ完全後方互換**：Suites 1〜43 および既存 1,139 レビュー検査、既存 56 AOT 成果物、ARM64 `elf-obj`/`elf-so`/`elf-exe`、GPU PTX 全カーネルの正当性・検証を一切壊さない。
2. **Stage 1 3 段不動点＆省メモリ維持**：`jot0 → jotc1 → jotc2 → jotc3` で `SHA-256(jotc2) == SHA-256(jotc3)` および Windows / Linux 間のクロス OS バイト完全一致を維持。Linux Peak RSS は単体カーネル `<= 768 KiB`、自己コンパイル `<= 1,800 KiB`（目標 `<= 1,350 KiB`）を維持。
3. **Minimal TCB ゼロトラスト原則の厳守**：新しい命令・ローカル領域・多引数・配列フィールドのすべてに対し、Stage 0 (`JOT-CERT/6`, `JOT-HYBRID/8`) および Stage 1 (`JOT-S1-CERT/1`) の独立検証器が、ハザード・境界外・スタック超過・型不整合を静的に拒否すること。
4. **既存 Stage 1 出力互換**：既存の `ERROR <code>\n`（stdout）形式に依存するテストを壊さず、詳細診断は `--diag` オプションで追加提供する。
5. **Dual-OS 警告ゼロ**：Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに警告 0。

---

## 1. 数値・初等数学向けハードウェア基本演算 ＆ SIMD 拡充（Stage 0 + Stage 1 + TCB）

すべての新命令は `@wave` IR、Stage 0 コンパイラ＋独立デコーダ/TCB（`jot_tcb.hpp` / `jot_hybrid.hpp`）、Stage 1 コンパイラ＋独立検証器（`stage1/`）で同一セマンティクスを持つこと（ARM64 既存ユニットには影響させず、スカラ基本命令は必要に応じて ARM64 にも対応させる）。

### 1.1 浮動小数点丸め命令（SSE4.1 / AVX `vround*`）
- `ffloor(x)` / `fceil(x)` / `ftrunc(x)` / `fround(x)`（round-to-nearest-even）：
  - 対応型：`f32`, `f64`, `v<8,f32>`, `v<4,f64>`
  - x86-64 生成：`vroundss` / `vroundsd` / `vroundps` / `vroundpd`（imm8: `0x09`=floor, `0x0A`=ceil, `0x0B`=trunc, `0x08`=nearest-even、suppress precision exception bit `0x08` 付き）
  - 独立 TCB：VEX 0F3A `0x08`/`0x09`/`0x0A`/`0x0B`（`vroundps`/`vroundpd`/`vroundss`/`vroundsd`）を厳密デコード許可。

### 1.2 整数上位乗算・ビット回転
- `imul.hi_u64(a, b) -> u64`：`a * b`（128-bit 符号なし積）の上位 64-bit（x86-64 `mul` の `rdx`）
- `imul.hi_i64(a, b) -> i64`：`a * b`（128-bit 符号付き積）の上位 64-bit（x86-64 `imul` 単オペランドの `rdx`）
- `bit.rol(x, sh)` / `bit.ror(x, sh)`：`u64` / `u32` の左・右ビット回転（`rol` / `ror`、シフト量は下位 6/5 bit マスクで UB ゼロ）

### 1.3 型変換・SIMD 演算拡充
- スカラ変換の追加：
  - `cast.u64_to_f64(x)` / `cast.u32_to_f32(x)` / `cast.u64_to_f32(x)` / `cast.u32_to_f64(x)`（符号なし整数→浮動小数点：x86-64 で 63-bit 分岐または上位/下位分割による正確 IEEE-754 変換）
  - `cast.f64_to_u64_trunc(x)` / `cast.f32_to_u32_trunc(x)`（負数または NaN は `0`、上限超過は `UINT64_MAX`/`UINT32_MAX` へ飽和する決定論的・UB ゼロの変換）
  - `cast.bitcast_f32_to_u32(x)` / `cast.bitcast_u32_to_f32(x)` / `cast.bitcast_f64_to_u64(x)` / `cast.bitcast_u64_to_f64(x)`（`vmovd` / `vmovq` — `lib/math.jots` の指数部・仮数部操作および高速 `frexp`/`ldexp` の要！）
- SIMD 変換・`f64` SIMD 演算の追加：
  - `cast.v8i32_to_v8f32(x)` (`vcvtdq2ps`) / `cast.v8f32_to_v8i32_trunc(x)` (`vcvttps2dq`)
  - `mask.lt_f64(a, b)`（`vcmppd` imm8=1 `lt_oq`）および `select.vec` の `v<4,f64>` 対応（`vblendvpd`）
  - `reduce.max(v: v<4,f64>) -> f64`（`vmaxpd` + `vextractf128` + `vpermilpd`）
  - `iadd` / `isub` の `v<4,i64>` / `v<4,u64>` 対応（`vpaddq` / `vpsubq`）

---

## 2. 言語表現力の壁の打破（Stage 0 + Stage 1 統一）

### 2.1 ネスト構造体フィールド ＆ 固定長配列フィールド（`array<T,K>`）
- `@type struct` のフィールド型として既存のスカラ・宣言済み `@type` に加え、**固定長配列 `array<ElemType, K>`**（`1 <= K <= 4096`、空白なし、`ElemType` はスカラまたは宣言済み非巡回 `@type`）を許可：
  ```
  @type struct Body {
    field pos:array<f64,3> @offset(0)
    field vel:array<f64,3> @offset(24)
    field mass:f64 @offset(48)
    layout size=56 align=8
  }
  ```
- **ネストパス読み書き**：
  - `struct.load_field(R, %idx, outer.inner)` / `struct.store_field(R, %idx, outer.inner, %val)`：ドット区切りの多段構造体パス（最大深さ 8）をコンパイル時に合成オフセット `offset(outer) + offset(inner)` へ解決し、末端スカラ型を直接ロード・ストア。
- **固定長配列要素の読み書き**：
  - `struct.load_elem(R, %idx, field_path, %k)` / `struct.store_elem(R, %idx, field_path, %k, %val)`：
    - `field_path` は配列型（`array<Elem, K>`）を指す単一またはドット区切りパス。
    - `%k` が定数リテラル `0..K-1` の場合は静的オフセットに折り畳み、変数の場合は **`proof.bounds(%k < K)`** または帰納ループの `proof.affine_bounds` による静的境界証明を必須とする（未証明はコンパイル時拒否）。
    - `Elem` がさらに構造体の場合は `struct.load_elem_field(R, %idx, arr_path, %k, sub_path)` / `struct.store_elem_field(...)` または `elem_offset` 計算をサポート。

### 2.2 文字列／バイト列リテラル `@const bytes NAME = utf8("...")`
- 既存の `@const bytes NAME = hex(...)` は 100% 維持。
- 新形式 `@const bytes NAME = utf8("...")` を追加：
  - 受理エスケープ：`\n` (`0x0a`), `\r` (`0x0d`), `\t` (`0x09`), `\\` (`0x5c`), `\"` (`0x22`), `\0` (`0x00`), `\xHH`（2 桁小文字/大文字 16 進バイト）。
  - 制御文字（`< 0x20`, `0x7f`）の生埋め込みは拒否（正規表現・双射性を保持）。
  - `jot fmt` / `.jotb` 双射：UTF-8 リテラルは元のバイト列と完全可逆（`.jotb` は同一のバイト表表現、テキスト正規化で `utf8(...)` または `hex(...)` を一貫保持）。
  - Stage 0・Stage 1 両方で解析・`.rodata` 埋め込み・`const.len`/`const.load<T>` 対応。

### 2.3 ローカル検証済み作業バッファ `local.buf<T, N>`
- `@wave` / `@fn` 内で固定長スタック領域を宣言可能にする：
  ```
  %scratch:local_mut<f64, 16> = local.buf<f64, 16>()
  ```
- ルール：
  - `T` はスカラ型または宣言済み `@type`、`1 <= N`、総バイト数 `sizeof(T) * N <= 2048`（1 関数内の合計ローカルバッファは関数スタック上限 `proof.stack_bound` / `abi.call_graph(max_stack_bytes=...)` に自動加算。`abi.call_graph` の `kCallGraphMaxStack` 上限を `4096 B → 16384 B` へ安全拡張し、TCB が全フレーム合計 `<= 16384 B` かつ 1 フレーム `<= 4096 B` を静的検証、Windows 4 KiB ガードページ超え時は `_chkstk` 不要な `<= 4096 B/frame` ルールを厳守！）。
  - 読み書きは通常の `load.scalar(%scratch, %i)` / `store.scalar(%scratch, %i, %v)`（および構造体なら `struct.load_field` 等）をそのまま使用可能。境界証明（定数範囲または `proof.bounds(%i < N)`）を必須とする。
  - `%scratch` は `@fn` の `region_mut<T, N>` 引数として安全に渡せる（関数から返却・リークは型システムで禁止＝ダングリングポインタ不可能）。
  - 宣言時は決定論的初期化（未初期化読み出しを防ぐためゼロ初期化、または全要素書き込み）。デフォルトは決定論的ゼロ初期化（`rep stosq` 禁止のため小ループまたは `vpxor` + `vmovdqu` 展開でハザードゼロ・WCET 算入！）。

### 2.4 引数上限の引き上げ（Stage 0 & Stage 1 統一）
- **エントリ `@axiom`**：`kKernelCtxMaxArgs` を `7 → 12` へ引き上げ（`abi.reg_graph` でレジスタ超過分は呼び出し規約のスタック引数として決定論的に受け渡し、FFI ゲート `ffi_call_wave_generic` および C/Rust ヘッダ生成も 12 引数対応）。
- **`@fn` 内部関数**：Stage 0・Stage 1 ともに **最大 12 引数**（GPR/XMM レジスタ超過分は決定論的スタック渡し、CFI・スタック上限検証込み）へ引き上げ（旧 Stage 1 上限 4 引数の撤廃！）。

### 2.5 Stage 1 (`stage1/jotc`) パリティ回復 ＆ 拡張
- Stage 1 に不足していた命令・型を移植：
  - `sdiv.checked` / `srem.checked`（0 除算・`INT64_MIN / -1` 検査付き、`JOT-S1-CERT/1` 検証込み）
  - `bit.bswap`（`bswap`）
  - `@type enum`（`enum.tag` / `enum.payload` / `enum.store`）
  - §1 の新命令（`ffloor`/`fceil`/`ftrunc`/`fround`・`imul.hi_*`・`bit.rol`/`ror`・`bitcast`・`u64↔f64`・`v<4,f64>` 拡充）・§2.1〜2.4 の新機能（ネスト/配列フィールド・`utf8(...)`・`local.buf`・12 引数 `@fn`）
- Stage 1 構造体上限を `6 → 64`、構造体フィールド上限を `16 → 64`、`@import` ファイル上限を `64 → 256`（Stage 0 と統一）へ引き上げ。
- **Stage 1 詳細診断 `--diag`**：
  - 既存の `jotc <in> --verify` / `jotc <in> <out> <fmt>` の失敗時 stdout `ERROR <code>\n` は **100% 維持**。
  - `--diag` を末尾に付けた場合、失敗時に `ERROR <code> (<category>) <file>:<line>\n`（例：`ERROR 3 (parse) foo.jots:42`）を出力する。

### 2.6 Stage 0 開発者診断の改善
- `ParseError` に `column`（1 始まり列番号）と `file` を追加し、`jot verify` / `jot build` / `jot run` / `jot fmt` のエラー出力に `file:line:col: <message>` および該当ソース行の抜粋・キャレット表示を付与（既存の `--json` フィールドとも完全互換）。
- `verify_ir` / `JOT-CERT/6` 診断にソースファイル名・行番号（`Directive`/`Stmt` の元行番号をパース時に記録）を紐づけ、どの行の契約・命令が違反したかを即座に特定できるようにする。

---

## 3. `@import` 検索パス ＆ 純粋 `.jots` 標準ライブラリ群 `lib/`

### 3.1 安全な `@import "lib/..."` 解決（`..` は引き続き完全禁止）
- `parse_import_path` のセキュリティ制約（絶対パス・`..`・`\`・制御文字の全面禁止）は **そのまま維持**（Suite S2 互換）。
- ファイル解決順（Stage 0 & Stage 1 統一）：
  1. 現在のファイルのディレクトリ `dir / rel` が存在すればそれを使用（既存挙動と完全一致）。
  2. 存在せず、かつ `rel` が `"lib/"` で始まる場合、エントリファイルの親ディレクトリから最大 4 階層上まで辿り、`ancestor / rel` が正規ファイルとして存在すればそこに解決する（例：`kernels/foo.jots` や `examples/bar.jots` から `@import "lib/math.jots"` がそのまま通る！）。
- `@import` 上限を Stage 0 / Stage 1 共通で `kImportMaxFiles = 256` へ引き上げ。

### 3.2 新設する純粋 `.jots` ライブラリ `lib/`（すべて `@fn` / `@const` / `@type` 構成）
従来の `stdlib/*.jots`（単体 `@unit` 形式・C++ ハンドル向け）は 100% 無変更で互換維持し、新たに全 `.jots` プログラムから直接 `@import` 可能な `lib/` ライブラリを構築する：

1. **`lib/math.jots`**（検証済み初等数学 — `f64` & `f32`）
   - `math_sin_f64`, `math_cos_f64`, `math_tan_f64`, `math_atan_f64`, `math_atan2_f64`
   - `math_exp_f64`, `math_log_f64`, `math_log2_f64`, `math_pow_f64`, `math_tanh_f64`
   - `math_sin_f32`, `math_cos_f32`, `math_tan_f32`, `math_atan2_f32`, `math_exp_f32`, `math_log_f32`, `math_log2_f32`, `math_pow_f32`, `math_tanh_f32`
   - 精度契約（C `libm` `double` 参照比較）：
     - `f64` 関数：通常域で相対誤差 `<= 1e-12`（`sin`/`cos` は `[-1e6, 1e6]`、`exp` は `[-700, 700]`、`log` は `[1e-300, 1e300]`、`atan2` 全象限、`pow` 正基数＋整数指数）
     - `f32` 関数：通常域で相対誤差 `<= 1e-6`
     - 特殊値（`0`, `-0`, `NaN`, オーバーフロー/アンダーフロー境界）でクラッシュ・無限ループゼロ。
2. **`lib/prng.jots`**（決定論的疑似乱数）
   - `splitmix64_next`, `xoshiro256ss_seed`, `xoshiro256ss_next_u64`, `xoshiro256ss_uniform_f64` (`[0, 1)`), `xoshiro256ss_uniform_f32` (`[0, 1)`), `xoshiro256ss_normal_f64`（`lib/math.jots` を `@import` した Box-Muller 変換）。
3. **`lib/strconv.jots`**（数値 ⇔ UTF-8 文字列フォーマット＆パーサ）
   - `strconv_fmt_u64`, `strconv_fmt_i64`, `strconv_fmt_hex_u64`, `strconv_fmt_f64_fixed`（小数桁数指定 0..9、四捨五入・負数・`NaN`/`Inf` 対応）
   - `strconv_parse_u64`, `strconv_parse_i64`, `strconv_parse_f64`（符号・小数・指数 `e`/`E` 対応、成功バイト数＋値返却、オーバーフロー/不正入力の安全検出）。
4. **`lib/bytes.jots`**（UTF-8・バイト列ユーティリティ）
   - `bytes_eq`, `bytes_copy`, `bytes_find_byte`, `bytes_find_sub`, `bytes_trim_ascii_ws`, `bytes_utf8_valid`。
5. **`lib/sort.jots`**（汎用スライスソート・探索）
   - `sort_f64_asc`（挿入＋ヒープ/シェルソート、`NaN` 安全決定論順序）、`sort_u64_asc`、`bsearch_u64`。

---

## 4. 複雑計算・実用アプリ実証（3 本の純粋 `.jots` プログラム）

Phase 4.3 の全機能が実戦で噛み合うことを、以下の 3 本の新規純粋 `.jots` ユニットで実証する（すべて Stage 0 と Stage 1 両方でビルド・検証・ネイティブ実行一致！）：

1. **`kernels/fft_self_contained_f32.jots`**（複雑計算①）
   - C からの回転因子配列なしで、`@import "lib/math.jots"` を使って自前で `cos`/`sin` 回転因子を生成しながら Radix-2/4 複素 1D FFT を完結実行（$N = 16..4096$、`N` の 2 冪検証、C++ `std::cos`/`std::sin` 参照 DFT と相対誤差 `<= 1e-5`）。
2. **`kernels/ode_rk4_nbody_f64.jots`**（複雑計算②）
   - ネスト構造体＋固定長配列フィールド（`array<f64,3>` 位置・速度）＋`local.buf`＋`@import "lib/math.jots"` を使った 4 次 Runge-Kutta（RK4）重力 N-body 数値積分カーネル（ソフトニング付き重力ポテンシャル、100 ステップ積分後の総エネルギー保存誤差 `< 1e-9`・C++ 参照 RK4 と `< 1e-12` 一致）。
3. **`examples/cli_csv_stats.jots`**（実用 CLI アプリ③）
   - `@import "lib/strconv.jots"`・`lib/math.jots`・`lib/bytes.jots`・`lib/sort.jots`＋`utf8("...")` 文字列リテラル＋`local.buf` を使い、指定 CSV ファイルから数値列をパースして件数・平均・不偏標準偏差・中央値・幾何平均（`exp(mean(log(x)))`）を整形出力するスタンドアロン実行バイナリ（Stage 0 `pe-exe`/`elf-exe` および Stage 1 `jotc` 出力バイナリの両方で実実行＆期待出力一致）。

---

## 5. 品質ゲート・受け入れ基準（Suite 44 + 独立クロスレビュー）

1. **ビルド**：Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに警告 0。
2. **Stage 1 不動点**：`jot0 → jotc1 → jotc2 → jotc3` で `SHA-256(jotc2) == SHA-256(jotc3)`（Windows & Linux クロス OS バイト完全一致）。
3. **Peak RSS 予算（Linux）**：単体カーネル `<= 768 KiB`、自己コンパイル `<= 1,800 KiB`。
4. **テスト**：既存 43/43 スイート・1,139/1,139 レビュー検査が 100% 通過し、GPT-6.3 Astra による新規 **Suite 44**（全数値命令の精度・エッジケース、配列/ネスト構造体の境界拒否、`utf8(...)` エスケープ、`local.buf` スタック上限/漏洩拒否、12 引数 ABI、Stage 1 パリティ・`--diag`、`lib/*` 全関数オラクル検証、3 本の実証アプリの Stage 0 / Stage 1 一致）が両 OS で全通過。
5. **Colab 実測**：`lib/math.jots`・`fft_self_contained_f32`・`ode_rk4_nbody_f64`・`cli_csv_stats` のベンチマーク（vs GCC 13 / Clang 18 / Rust 1.75）および Stage 1 自己ホスト Peak RSS を `scripts/safe_colab.sh` で計測・記録。
