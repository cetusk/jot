# Phase 4.10B 実装仕様書：形式検証スタックの 100% 脱 C++ 化（純 `.jots` 機械語ハイブリッド検証器 `tools/jothybrid.jots` ＋ HMAC-SHA256 Merkle 証明キャッシュ）

## 1. 目的と位置づけ

Phase 4.10A により全ターゲットビルド（x86-64 / ARM64 / GPU PTX / ベアメタル OS `elf-kernel`）が 100% 純 `.jots` 化された。
現在 C++23（`src/`）に依存している最大の塊は、**3 段階ハイブリッド機械語検証器（`src/jot_hybrid_verify.hpp` 24,352 行）と HMAC 認証付き Merkle 証明キャッシュ（`src/jot_cache.hpp` 1,340 行）** である。

**Phase 4.10B** では、この機械語↔IR 等価検証・機械語レベル QF_BV SMT・機械語 CFG/ループ停止証明・HMAC Merkle 証明キャッシュの全体を、**100% 純 `.jots` の独立ツール `tools/jothybrid.jots`（＋ `tools/hybrid/*.jots`）** として新規実装し、`jotc2` 自身でビルド・自己認証（`JOT-S1-CERT/1`）可能にする。

### 不変条件（NON-NEGOTIABLE）
1. **`stage1/`・`src/`・既存 `tools/` 完全無変更**：`stage1/`（9 ファイル・`jotc2 == jotc3`・Linux Peak RSS `612 / 1,608 KiB`）、`src/`、`tools/jotfmt` / `jotview` / `jotverify` / `jotbuild` / `jotc_ptx` / `jotc_arm64` は一切変更しない（新規追加は `tools/jothybrid.jots` と `tools/hybrid/*.jots` のみ）。
2. **ゼロトラスト分離（Generator ≠ Verifier）**：`jothybrid` はコード生成を行わず、`.jots` ソースとコンパイル済み成果物（Stage 0 `jot build` および Stage 1 `jotbuild`/`jotc2` の全出力形式・生コードバイナリ）を独立に読み込み、独立 x86-64 デコーダ・独立 TCB・3 段階ハイブリッド検証を実行する。
3. **ゼロ緩和**：キャッシュヒット時であっても、必ず **定数時間 HMAC-SHA256 検証** と **抽出機械語への独立 TCB 再検証** を毎回通過させる。改ざん・破損・ハッシュ不一致があれば即時無効化（evict）してフル検証または REJECT を行う。
4. **`jotc2` 容量上限遵守**：`tools/jothybrid.jots` は 2,047 関数上限・512 KiB 認証コード上限・4 MiB VA 上限内に余裕を持って収まり、Windows `pe-exe` および Linux 静的 PIE `elf-exe` としてクロス OS バイト完全一致・`JOT-S1-CERT/1` 通過を満たす。

---

## 2. アーキテクチャとモジュール構成

### 2.1 再利用モジュール（重複ゼロ）
- `@import "common/jotir.jots"`：`.jots` パース、`@import` 解決（フリースタンディング `kernels/` 含む）、正規化、JOTB/1 Merkle ルート計算
- `@import "verify/sat_smt.jots"`：純 `.jots` 1-UIP CDCL SAT ＋ Strashed AIG ＋ QF_BV SMT ソルバ（`sa_*` / `sb_*` / `ss_*`）
- `@import "lib/crypto.jots"`：定数時間 SHA-256・HMAC-SHA256・`crypto_ct_eq`・`crypto_memzero`

### 2.2 新規モジュール（`tools/hybrid/*.jots` ＋ `tools/jothybrid.jots`）
| モジュール | 責務 |
|---|---|
| `tools/hybrid/bin_extract.jots` | PE32+ (`dll` / `pe-exe`) および ELF64 (`elf-so` / `elf-exe` / `elf-kernel`) コンテナ解析、`.jotcert` / `.note.jot.cert`（`JOT-AOT/1`）抽出・`record_sha256` / `unit` / `ir_root` / `granted_caps` 照合、認証済み機械語スライス・`__jot_cap_gate` オフセット（8 B スロットゼロ化後ハッシュ照合）・`.rodata` `@const` プール抽出、生 `--code` 入力対応（Stage 0 / Stage 1 両対応） |
| `tools/hybrid/x64_dec.jots` | テーブル駆動の構造化 x86-64 デコーダ（レガシー / `0F` 2 B / 2・3 B VEX・AVX2・FMA・VSIB `vgatherdps`・`vmovntps`・`sfence`・`vmovmskps` → `XInst[]`）＋ 独立 Minimal TCB（特権命令・`syscall`・間接分岐・EVEX・Rowhammer・未検査除算の遮断、スピルフレーム・`vzeroupper`・16 B 呼出整列・非巡回コールグラフ・ゲートサイト `mov ecx, op; call __jot_cap_gate` 検証） |
| `tools/hybrid/tier1_emu.jots` | **Tier 1（代数・具体差分等価検証＆機械語束縛）**：純 `.jots` IR 参照インタプリタ（`IrInterp`：`@wave`/`@fn` SSA・制御フロー・`local.buf`・`const.load`・`struct`/`enum`・`cap.*`・ハードウェア IEEE-754 `f32`/`f64`）＋ 具体 x86-64 エミュレータ（`Emu`：16 GPR・フラグ［`vucomis*` NaN 含む］・16 YMM `4×u64`・セグメント隔離メモリ・`nt_pending`/`sfence`・Win64 非揮発レジスタ保存検証）＋ 決定論 `CapHost`（ホスト ops `1..54` ＆ フリースタンディング HAL ops `55..63`）＋ 境界／PRNG 入力コーパス差分検証（戻り値・書込メモリバイト一致／Higham `gamma_k`・Cap トレース一致）＋ 機械語束縛（`@cap.grant`・`used_caps`・ゲートサイト・`vmovntps`+`sfence`・`vzeroupper`・`@const` サイト） |
| `tools/hybrid/tier2_smt.jots` | **Tier 2（機械語レベル QF_BV SMT・`sat_smt.jots` 駆動）**：`div`/`idiv` 支配ガード窓 `#DE` フリー UNSAT 証明、`rsp` 相対フレーム閉じ込め（スピル・退避 XMM・`local.buf`・16 B 呼出整列）、Capability ゲートマスク UNSAT 証明（`(required_cap_bit(op) & ~granted_caps) != 0` UNSAT）＆ `cap_args` 書込閉じ込め・読取専用 `KernelCtx` 保護、`@const` インデックス境界 UNSAT 証明、2 冪マスク（`proof.pow2`）非空虚証明 |
| `tools/hybrid/tier3_cfg.jots` | **Tier 3（機械語 CFG・支配関係・ループ停止・ゼロトリップ・エピローグ）**：関数スパン別基本ブロック＆CFG 構築、反復支配者計算と **厳密可約性（reducible CFG・単一入口自然ループ）** 検証、ループランク付け（`dec`/`sub`→0 または `proof.terminates` 対応ステップ予算）、`N=0` ゼロトリップ具体実行（範囲外アクセス 0・領域書込 0・正常復帰）、全到達ブロックの `ret` 到達・`vzeroupper` 前置・プロローグ／エピローグ対称性・非巡回コールグラフ＆最悪スタック深さ証明 |
| `tools/hybrid/proof_cache.jots` | **HMAC-SHA256 認証付き Merkle 証明キャッシュ**：キャッシュ外パス（Win `%LOCALAPPDATA%\jot\proof-cache.key` / Linux `$XDG_STATE_HOME/jot/proof-cache.key` or `$HOME/.local/state/jot/proof-cache.key`、未設定時は一時 CSPRNG 鍵）へ `cap.random_bytes` 32 B 鍵生成、`index.bin`（`JOTCIDX1`＋LRU＋32 B HMAC）と `<hex_key>.jcert`（`JOTCERT1`・`JOT-S1-HYBRID/1`＋32 B HMAC）、一時ファイル→`cap.fs_sync`→`cap.fs_rename` 原子書込、孤立 `.tmp` 掃除、既定 64 MiB LRU 退去（`--cache-max-bytes`）、ゼロトラスト `get()`（定数時間 HMAC 検証＋TCB 再検証＋改ざん時自動無効化＆フル再検証） |
| `tools/jothybrid.jots` | CLI エントリポイント（`@cap.grant(stdio, fs_read, fs_write, args, clock, env, random)`・8 リージョン VA アリーナ） |

---

## 3. CLI 契約と出力スキーマ

```text
jothybrid <unit.jots> (--binary <artifact> | --code <raw.bin>)
          [--cache-dir <dir>] [--cache-max-bytes <N>] [--no-cache]
          [--json] [--self-test]
```

- **終了コード**：
  - `0`：`VERIFIED`（新規 3 層検証通過、または HMAC 認証＋TCB 再検証通過キャッシュヒット）
  - `1`：`REJECTED`（各層の診断コード・PC・理由を出力）
  - `2`：引数・I/O・パース・コンテナ形式エラー
- **JSON 出力（`--json`・スキーマ `"jot.hybrid/1"`）**：
  - `schema`, `hybrid_schema` (`"JOT-S1-HYBRID/1"`), `verdict` (`"VERIFIED"` | `"REJECTED"` | `"ERROR"`), `cache` (`"hit"` | `"miss"` | `"disabled"`), `unit`, `format`, `producer`, `ir_root`, `sha256_code`, `cert_digest`, `report_digest`, `tier1` (`{pass, obligations, diff_runs, us}`), `tier2` (`{pass, obligations, unsat_proofs, us}`), `tier3` (`{pass, blocks, loops_ranked, zero_trip_ok, us}`), `diagnostics[]`（`{tier, code, pc, message}`）。
- **自己テスト（`--self-test`）**：
  - 内部デコーダ、`Emu` vs `IrInterp` 差分、Tier 2 `#DE` / Cap マスク UNSAT・SAT 反例、Tier 3 可約性／ランク付け、HMAC 証明キャッシュ（ヒット・1 バイト改ざん拒否＆自動回復・LRU 退去）を単体自己検証し、全通過で終了 `0`。

---

## 4. 受け入れ基準（Dual-OS ＆ 敵対的 QA ゲート）

1. **純 `.jots` ビルド＆自己認証**：
   - `jotc2` のみで `tools/jothybrid.jots` を Windows `pe-exe` および Linux 静的 PIE `elf-exe` としてビルドし、`jotc2 --verify --diag`（`JOT-S1-CERT/1`）通過 ＆ Win/Linux クロス OS バイト完全一致。
   - 関数数・コードサイズ・VA アリーナがすべて `jotc2` 上限内に収まること。
2. **クロスコンパイラ実成果物検証（Stage 0 ＋ Stage 1 両方）**：
   - 純 `.jots` 版 `jothybrid` が以下の **実ビルド成果物** すべてを `--no-cache` で `VERIFIED`（Tier 1/2/3 全通過）できること：
     - 純粋計算＆SIMD（`examples/dot_f32.jots`, `examples/dot_f64.jots`, `examples/filter_gt_f32.jots`, `kernels/triad_nt_f32.jots`, `kernels/rt_pid_control_f32.jots`, `kernels/os_sched_ipc.jots`）
     - 標準コンテナ（`stdlib/vec_push_filter_u64.jots`, `stdlib/hashmap_u64.jots`）
     - スタンドアロン CLI（`examples/cli_hello_jot.jots`, `examples/cli_copy_upper.jots`）
     - 動的換装カーネル（`kernels/morph/morph_filter_avx2_lut.jots`, `kernels/morph/morph_wave2d_avx2_u2.jots`）
     - ベアメタルマイクロカーネル（`examples/jot_os_kernel.jots` ＋ Stage 0 `jot_os.elf` および純 `.jots` 生成 `jot_os_pure.elf`）
3. **敵対的ミューテーション拒否（ゼロトラスト実証）**：
   - 別ユニットの `.jots` とバイナリの組（`ir_root` 不一致）→ 拒否
   - `.text` 内命令 1 バイト改変・戻り値改ざん → TCB / Tier 1 差分検出で拒否
   - 特権命令（`syscall`/`cli`/`hlt`）・間接分岐・`vzeroupper` 欠落 → TCB / Tier 3 拒否
   - 未検査 `div`/`idiv`・未付与 `mov ecx, op` ゲート呼出 → Tier 2 SMT 拒否
   - 非可約ループ（2 入口サイクル）→ Tier 3 可約性検査で拒否
   - キャッシュ `.jcert` 1 バイト改ざん / `index.bin` HMAC 破損 → 定数時間 HMAC 検証で即時拒否・自動退去＆再検証回復、LRU クォータ超過時の自動退去
4. **Dual-OS 全件ゲート（Suite 56 ＋ `review_phase_4_10b`）**：
   - Windows MSVC `/W4 /WX`・Linux GCC 13 `-Wall -Wextra -Werror` 警告 0・**56/56 スイート＋全 `--review` 検査 0 failed**。
   - `stage1/` 無変更・不動点維持・Linux Peak RSS `<= 620 / <= 1,620 KiB`・`scripts/check_hygiene.ps1` PASS。
