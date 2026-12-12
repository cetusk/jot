# Phase 1 詳細設計・モジュール契約書（Generic `@wave` Compiler, Sealed `index<R>` SpMV & 3-Tier Hybrid Verifier）

本ドキュメントは、実機 Golden Cove（i7-12700K / AVX2+FMA3）調査結果に基づき、固定テンプレート選択（`uop.template(...)`）から脱却し、**汎用 `@wave` SSA コンパイラ・値域証明済みスパース `index<R>`・完全ゼロ外部依存の3段階ハイブリッド検証核**を構築するための Phase 1 契約を定義する。

実装は安全かつ監査可能な2スライス（**Slice 1A** → **Slice 1B**）に分けて進行する。

---

## Slice 1A：汎用 `@wave` SSA コンパイラ・VSIB `vgatherdps`・封印 `index<R>` CSR SpMV

### 1. Minimal TCB (`src/jot_tcb.hpp`) への厳密な VSIB `vgatherdps` 拡張
- 対象命令：`vgatherdps`（`VEX.128/256.66.0F38.W0 92 /r`、`map=2, pp=1, W=0, op=0x92`）
- **専用 `Decoder::modrm_vsib()` の強制規約（すべてハード拒絶）**：
  1. `ModRM.mod != 3` かつ `ModRM.rm == 4`（SIB 必須）でなければ `#UD` 拒絶。
  2. `vsib_idx = ((sib >> 3) & 7u) | (X << 3)` を無条件で `use_vec(vsib_idx)` として登録（`index == 4` は `xmm4/ymm4` であり正常許可、`>= 6` は Win64 非揮発のため拒絶）。
  3. `ModRM.mod == 0 && (sib & 7u) == 5`（ベースなしの絶対32bitアドレス）を拒絶。それ以外は `use_gpr((sib & 7u) | (B << 3))`。
  4. **ハードウェア `#UD` ペアワイズ相異検査**：`m.reg == vvvv || m.reg == vsib_idx || vvvv == vsib_idx`（`dst`, `mask`, `vsib_idx` のいずれかが重複）なら `decode.ud` で拒絶。
- **エンコーダ (`src/jot_x64_encoder.hpp`)**：
  - `CodeBuffer::modrm_vsib()` を新設し、`index == 4`（`ymm4`）を正しく符号化できるようにする（従来の `modrm()` の `index == RSP` 禁止とは分離）。
  - 併せて汎用 `@wave` 下位生成に必要な最小スカラ/ベクトル命令（`vmovups_load`, `vmovss_load/store`, `vaddps/vsubps/vmulps/vminps/vmaxps`, `vpmaskmovd_load`, `vmovq`, `vmovd`, `mov_r32_mem`, `cmp_rr64`, `jcc(Cond::BE/AE/B/A/L/GE)` 等）をエンコーダに追加する（すべて既存 TCB ホワイトリスト内、または厳密ホワイトリスト準拠）。
- **IR チェッカ (`verify_ir`) の拡張**：
  - `@silicon` で `uop.template(...)` が省略され、代わりに `uop.lower(wave_ssa)` が宣言された場合、汎用 `@wave` SSA コンパイラ経路を許可する（既存の `uop.template(...)` ユニットとの後方互換性を完全維持）。
  - `@axiom` の型構文として `region<index<X>, NNZ>`（`X` は同ユニットの `region<...>` パラメータ）および `region<csr_ptr<NNZ>, NRows+1>` を認識・検証する。

### 2. 汎用 L2 `@wave` SSA コンパイラ＆ビット集合彩色レジスタ割当器 (`src/jot_wave_compiler.hpp`)
- **テンプレート非依存の直接合成**：`compile_wave(const UnitIR& ir)` が `@wave` ブロック内の SSA 命令列を解析し、x86-64 AVX2+FMA3 機械語と完全な `Silicon Provenance Map` を直接生成する。
- **Phase 1.1 `@wave` SSA プリミティブ（現行 `.jotb` v1 バイナリ形式と100%互換）**：
  - 型：`u32`, `u64`, `f32`, `v<8,f32>`, `v<8,u32>`, `mask<8>`
  - 定数・インデックス：`const.f32(...)`, `const.u64(...)`, `splat<8,f32>(%s)`, `iota<8>()`, `idx.align_down(%n, K)`, `idx.rem(%n, K)`
  - メモリ・スパース：`load.scalar`, `store.scalar`, `load.vec<8>(R, %i, align=32|4)`, `store.vec<8>(R_mut, %i, %v, align=32|4)`, `load.masked<8>`, `store.masked<8>`, `gather<8>(X, %vidx, %m)`
  - 演算・縮約：`fadd`, `fsub`, `fmul`, `ffma`, `fmin`, `fmax`, `mask.lt_u32`, `reduce.add`
  - 構造化制御：`wave.for %iv = %lb to %ub step K [unroll(U)] iter(%s = %init, ...) -> (...) { ... wave.yield(...) }`（1重ループおよび CSR 2重ループ対応）、`wave.return(%v)` / `wave.return_void`
- **前処理最適化＆厳密レジスタ割当**：
  1. 単一使用ロードの FMA / ALU メモリオペランド畳み込み（`[base + disp8]` マイクロ融合優先）。
  2. ループ内ポインタ強度低減（`[ptr + disp8]`＋カウント減算 `dec; jnz` マクロ融合）。
  3. `vgatherdps` の 3-クリーク干渉制約 `(dst, vidx, vmask)` の自動付与。
  4. **ビット集合干渉グラフ彩色（`uint64_t adj[64]`）**：`iter`/`wave.yield` のコピー融合後、Win64 揮発レジスタ集合（`7 GPRs: rax,rcx,rdx,r8..r11` ＋ `6 YMMs: ymm0..ymm5`）へゼロスピル彩色する。
- **テンプレートレス実証カーネル（4ユニットすべて `uop.lower(wave_ssa)` で生成・TCB 検証合格）**：
  1. `examples/axpy_f32.jots`：`Y[i] = alpha * X[i] + Y[i]`（4×アンロール＋`vmaskmovps` 安全端数）
  2. `examples/clamp_sum_f32.jots`：`sum(min(max(A[i], lo), hi))`（分岐レス `vmaxps`/`vminps`＋4並列縮約＋安全端数）
  3. `examples/wave_dot_f32.jots`：テンプレートなしで `@wave` SSA から直接生成した4並列 `dot_f32`（手書きテンプレート版 `dot_f32.jots` と同等の実測性能を確認）
  4. `examples/spmv_csr_f32.jots`：CSR 疎行列ベクトル積 `Y[r] = sum_{k=row_ptr[r]..row_ptr[r+1]-1} val[k] * X[col_idx[k]]`（**`vgatherdps`＋分岐レス `vpmaskmovd + vmaskmovps + vgatherdps` 端数処理**、行終端 `end` は GPR 保持で `cmp reg, reg; jbe` マクロ融合）

### 3. 値域証明済み封印インデックス型（`src/jot_runtime_win64.hpp`）
- **`SealedCsrMatrix`（構築時1回検証・以降ゼロ境界チェック）**：
  - `SealedCsrMatrix::seal(nrows, ncols, row_ptr, col_idx, val)` が以下を $O(\text{NRows} + \text{NNZ})$ で1回全検証する：
    1. `row_ptr` 非NULL・長さ `nrows + 1`、`row_ptr[0] == 0`、`row_ptr[r] <= row_ptr[r+1] <= nnz`（単調非減少・範囲内）。
    2. 全 `k in [0, nnz)` で `col_idx[k] < ncols`（`uint32_t` 範囲内）。
    3. 各配列の非重複とアラインメント・オーバーフロー検査。
  - 検証通過後に不変ハンドル `SealedCsrMatrix`（対象列数 `ncols` とデータSHA-256または領域境界を束縛）を発行する。
- **`ffi_call_spmv_csr_f32(unit, sealed_csr, X, ncols, Y)`**：
  - `sealed_csr.ncols() == ncols`、非NULL、アラインメント、`region.disjoint`（`Y` と全入力領域の非重複）のみ $O(1)$ で検査し、`_mm_lfence()` 後にゼロ境界チェックの `spmv_csr_f32` を実行する。
- **汎用 `KernelCtx`**：最大4本のポインタ・スカラー引数・`&kRodata` を `r9` 経由で渡すゼロスタック規約（Win64 揮発リーフ維持）。

---

## Slice 1B：3段階ハイブリッド検証スタック ＆ 容量上限付き LRU `.jot-cache`

### 1. Tier 1 — 記号的代数書き換え ＆ Higham $\gamma_k$ 誤差深さ検証 (`src/jot_hybrid_verify.hpp`)
- `@wave` SSA DAG と `@axiom` の `fp.mode` / `ensures` を自動照合：
  - `strict_ieee`：再結合・暗黙FMA縮約なし（厳密木同型）。
  - `bounded_reassoc`：加算・内積の正規化多重集合比較＋各SSA値の丸め深さ $d(v)$ を計算し、ループ展開数 $U$・ベクトル幅 $W$・木縮約段数 $\log_2(U \cdot W)$ から導出した $D_{\text{wave}}(N) \le D_{\text{axiom}}(N)$ を検証。

### 2. Tier 2 — ゼロ外部依存 局所ビット精密検証核（AIG + CDCL SAT / `QF_UFBV`）
- 外部バイナリ一切なし（C++23 内蔵 ~500 LoC）：
  - 64-bit / 32-bit インデックス分割恒等式（`(N>>5)*32 + ((N>>3)&3)*8 + (N&7) == N` 等）のビット精密証明。
  - `rem in 0..8` における `vpcmpgtd(broadcast(rem), [0..7])` のレーンマスク等価性全検証。
  - `rodata.compress_lut` の全 $2^8 = 256$ マスク入力に対する記号レーン圧縮の全探索証明。
  - レーン演算を非解釈関数として扱う合同閉包（Congruence Closure）により、直線機械語ブロックと `@wave` SSA ブロックの等価性をマイクロ秒で検証。

### 3. Tier 3 — 帰納的ループ変換検証 ＆ 容量上限付き LRU `.jot-cache` (`src/jot_cache.hpp`)
- `DecodedInst` CFG に対する零回実行基底・帰納ステップ・ランキングカウンタ減少（停止性）検証。
- `.jot-cache/index.bin`（固定64Bレコード）＋ `.jcert` ブロブによる Merkle ハッシュキャッシュ（デフォルト上限 **64 MiB**、超過時は LRU で 85% 水準まで自動パージ、`.gitignore` 対象）。
- **ゼロトラスト再ロード原則**：キャッシュヒット時も `ExecutableUnit::load()` は必ず `verify_machine_code()` と `certificate_intact()` を再実行してから `PAGE_EXECUTE_READ` へマップする。

---

## 受け入れ基準（Phase 1 Definition of Done）

1. `scripts/build.ps1` が `/W4 /WX` 警告・エラーゼロ、リポジトリ内中間生成物 0 バイトでビルド完了する。
2. テンプレートレス4カーネル（`axpy_f32`, `clamp_sum_f32`, `wave_dot_f32`, `spmv_csr_f32`）すべてが `@wave` SSA から直接コンパイルされ、Minimal TCB ＋ 3段階ハイブリッド検証を `VERIFIED` で通過する。
3. 実機 i7-12700K P-core の `jot bench` で、`spmv_csr_f32` が MSVC `/O2 /arch:AVX2`（`/fp:precise` & `/fp:fast`）を明確に上回り（1.3×〜2.5×+）、`wave_dot_f32` / `axpy_f32` / `clamp_sum_f32` も MSVC を圧倒または同等以上を達成する。
4. **GPT-6.3 Astra** による独立テスト（VSIB `#UD` 負例・`spmv_csr_f32` `PAGE_NOACCESS` ガードページ・`SealedCsrMatrix` 負例・Tier 1/2/3 負例・LRUキャッシュ上限パージ試験）および異種クロスレビューで Critical/High 指摘ゼロ。
