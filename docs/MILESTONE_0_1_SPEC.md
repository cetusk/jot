# Milestone 0.1 詳細実装契約書（Vertical Slice Spec）

本ドキュメントは、実機調査（Intel Core i7-12700K / Golden Cove P-core / AVX2+FMA3 / MSVC 14.38 C++23）に基づき、**Claude Opus 5.5（コア実装）** および **GPT-6.3 Astra（敵対的テスト・ベンチマーク・最適化・レビュー）** が共有する Milestone 0.1 の厳密なモジュール契約を定義する。

---

## 1. ターゲット環境・ゼロ肥大化ビルド契約

- **ターゲットシリコン**：`@silicon[x86_64.avx2_golden_cove]`（256-bit AVX2 + FMA3, `W = 8` `f32` レーン, `ymm0..ymm15`, EVEX/AVX-512 は禁止）
- **ビルドツール**：`C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.38.33130\bin\Hostx64\x64\cl.exe` + Windows SDK `10.0.22621.0`
- **ビルドスクリプト**：`scripts/build.ps1`
  - `vcvars64.bat` を経由せず直接 `PATH`/`INCLUDE`/`LIB` を設定して起動する。
  - 単一翻訳単位ビルドで `.obj` は `%TEMP%` へ出力し、`/link /INCREMENTAL:NO /DEBUG:NONE` を付与してリポジトリ内の中間生成物を **0バイト** に保つ。
  - 出力バイナリ（`.gitignore` 対象）：`bin/jot.exe` および `bin/jot_tests.exe`。

---

## 2. フラグシップ2カーネルの数学・安全・ABI契約

### Kernel A：`dot_f32`
- **Win64 外部シグネチャ**：`float dot_f32(uint64_t N, const float* A, const float* B)`
  - 引数：`N => rcx`, `A => rdx`, `B => r8`、戻り値：`xmm0`
- **境界仕様**：
  - `N == 0` の場合は `A`, `B` を一切参照せず `+0.0f` を返す。
  - `N > 0` の場合、`ffi.ingress_gate` で非NULL・32Bアラインメント・`N <= UINT64_MAX/4`・`region.disjoint(A, B)` を検査し、`_mm_lfence()` 通過後にカーネルを実行する。
- **アルゴリズム＆物理契約（Golden Cove 最適化）**：
  - 全使用レジスタを Win64 Volatile 集合（`{rax, rcx, rdx, r8..r11}` + `{ymm0..ymm5}`）に収める**純粋リーフ関数**（スタック退避ゼロ、`xmm6..15` 非破壊）。
  - 4並列アキュムレータ（`ymm0..3`）＋ 2ピンポンロード（`ymm4..5`）、1周32要素（128B）でポインタ加算＋**単一レジスタ `[base + disp8]`** アドレッシングを使用し Golden Cove の DSB マイクロ融合を維持。
  - 残り 8〜24 要素を 8 要素ループ、最後の端数 `1..7` 要素を **ページフォルト抑止付き `vmaskmovps`** で安全ロード（ガードページ直前でも1バイトも境界外を読まない）。
  - 水平木縮約 → `vzeroupper` (`C5 F8 77`) → `ret` (`C3`)。

### Kernel B：`branchless_filter_gt_f32`（AVX2 ゼロ分岐ストリーム圧縮）
- **Win64 外部シグネチャ**：`uint64_t branchless_filter_gt_f32(uint64_t N, const float* A, float* out, float thr)`
  - 引数：`N => rcx`, `A => rdx`, `out => r8`, `thr => xmm3`（※Win64位置スロット規約：第4引数の浮動小数点は `xmm3`！）、戻り値：書き出した要素数 `cnt => rax`
  - *(※内部ヘルパとして2KB LUTポインタを扱う場合は、Win64第5引数または静的読み取り専用領域のアドレスを安全にロードする)*
- **境界＆オーバーフロー不在の数学的証明**：
  - `N == 0` なら `0` を返す。
  - `N > 0` の場合、`ffi.ingress_gate` で `A != nullptr`, `out != nullptr`, `32B` アラインメント、`region.disjoint(A, out)` を検査し `_mm_lfence()` 後に実行する。
  - **メイン8要素ループ（`i = 0, 8, ..., align_down(N, 8) - 8`）**：
    - 不変条件 $0 \le \text{cnt} \le i \le N - 8 \implies \text{cnt} + 8 \le N$ が数学的に成立するため、`vcmpps (CMP_GT_OQ: 0x1E)` → `vmovmskps` → 2KB L1D常駐LUT経由 `vpmovzxbd` → `vpermps` → **無マスク32B `vmovups [out], ymm_packed`** → `popcnt` → `out += k*4` が **`out[N-1]` を1バイトも超えない**。
  - **端数処理（`rem = N & 7`, `1 <= rem <= 7`）**：
    - `vmaskmovps` で `A` から安全ロードし、`rem` ビットマスク（`mask &= (1u << rem) - 1`）を適用、`vpermps` で詰めた後、**書き出しも `vmaskmovps [out], ymm_store_mask, ymm_packed`**（先頭 `k = popcnt(mask)` レーンのみ有効）で行うことで、ガードページ直前でも境界外書き込み 0 バイトを保証する。
  - 純粋リーフ関数（`ymm0..5` 内完結）＋ `vzeroupper` ＋ `ret`。

---

## 3. モジュール分割とファイル契約（すべて `namespace jot`）

| ファイル | 責務 |
| :--- | :--- |
| `examples/dot_f32.jots` / `examples/filter_gt_f32.jots` | Milestone 0.1 の正規プロトコル入力例（L0 `@axiom`〜L3 `@silicon[x86_64.avx2_golden_cove]`） |
| `src/jot_ir.hpp` | `.jots` パーサ、インメモリ `.jotb` バイナリ直列化／逆直列化（1対1可逆）、SHA-256 決定論的ハッシュ計算 |
| `src/jot_tcb.hpp` | **Minimal TCB**：①IR証明証跡チェッカ（`cap.grant(none)` / `disjoint` / `align` / `affine_bounds` / `terminates` / `fp.mode`）、②**独立 x86-64 機械語デコーダ＆ハザードフィルタ**（`syscall`/`sysenter`/`int`/`clflush`/`EVEX(0x62)`/未検証間接ジャンプ/境界外相対分岐をハード拒絶、`vzeroupper`+`ret` 検証）、③`VerificationCertificate`（SHA-256署名）発行 |
| `src/jot_x64_encoder.hpp` | 100% 自前 x86-64 + VEX2/VEX3 機械語エンコーダ（`dot_f32`, `branchless_filter_gt_f32` 生成、64Bループ整列、サイドカー `Silicon Provenance Map` 出力） |
| `src/jot_runtime_win64.hpp` | ①`ExecutableUnit`（証明書ハッシュ一致必須、`VirtualAlloc(RW)` → `VirtualProtect(RX)` + `FlushInstructionCache` の厳格 `W^X` ローダ）、②`LockedArena`（空きRAM 50%上限かつOS用 2GB 以上常時確保、`SetProcessWorkingSetSizeEx` → 事前タッチ → `VirtualLock`）、③`PcorePinGuard`（`GetLogicalProcessorInformationEx` で `EfficiencyClass > 0` P-core 単一スレッド固定）、④`ffi_call_*` 境界ゲート（`_mm_lfence()` 含む）、⑤`RDTSCP` シリアライズ計測＆周波数低下サーマル自己検知 |
| `src/jot_main.cpp` | CLI（`jot verify <file.jots>`、`jot bench`：L1 `8KB` / L2 `256KB` / L3 `4MB` で対 MSVC `/O2 /arch:AVX2` `/fp:precise` & `/fp:fast` 実測比較） |
| `tests/jot_adversarial_tests.cpp` | **GPT-6.3 Astra 担当**：独立テスト＆敵対的セキュリティ試験（`PAGE_NOACCESS` ガードページ境界試験、不正機械語注入TCB突破試験、桁落ち・NaN・Subnormal数値試験、再現性ベンチ検証） |
| `scripts/build.ps1` | ゼロ肥大化ビルド＆実行スクリプト（`bin/jot.exe` / `bin/jot_tests.exe`） |

---

## 4. 受け入れ基準（Definition of Done）

1. `scripts/build.ps1` がエラー・警告ゼロ（`/W4`）かつリポジトリ内中間生成物 0 バイトでビルド完了する。
2. `jot verify` が `.jots` ⇔ `.jotb` 完全可逆性と Minimal TCB 検証・Provenance Map を出力する。
3. `jot_tests.exe` の全敵対的テスト（`PAGE_NOACCESS` ガードページ境界・TCB不正命令拒絶・証明書改ざん拒絶・桁落ち誤差境界・NaN/Inf/Subnormal）が 100% 合格する。
4. 実機 P-core（i7-12700K）の `jot bench` で、`branchless_filter_gt_f32` が MSVC `/O2 /arch:AVX2` を明確に圧勝（数倍速）し、`dot_f32` も MSVC と同等以上を達成する。
5. **GPT-6.3 Astra** および **Gemini 4 Neon** による独立クロスレビューで Critical/High 指摘がゼロになる。
