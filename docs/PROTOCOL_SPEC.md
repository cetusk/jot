# jot プロトコル概念・プリミティブ仕様（Draft v0.3）

> **⚠ 歴史的スナップショット（Historical early-design snapshot, v0.3）**
> この文書は初期設計段階（v0.3）のプロトコル概念仕様であり、現在の実装とは一致しない箇所があります。現行の言語・ツールチェーン仕様は
> [docs/ROADMAP.md](ROADMAP.md)、各フェーズ仕様 `docs/PHASE_*_SPEC.md`（最新：[PHASE_4_6_SPEC.md](PHASE_4_6_SPEC.md) /
> [PHASE_4_7_SPEC.md](PHASE_4_7_SPEC.md) / [PHASE_4_7_5_SPEC.md](PHASE_4_7_5_SPEC.md)）、および
> [skills/jot/SKILL.md](../skills/jot/SKILL.md)（`.jots` 記述・検証・ビルドの実用リファレンス）を正としてください。
> *This document is kept for its design rationale only; the phase specs and `skills/jot/SKILL.md` are authoritative.*

## 1. 二面エンコーディングと4層分離IR（Bijective Dual Encoding & 4-Layer IR）

**jot** は人間用のテキスト構文を持たず、互いに1対1（完全可逆）で変換可能な2つの表現形態のみを正規仕様とします。

1. **Canonical Symbolic Protocol (`*.jots`) — AI入出力・推論用**
   - 同じ意味とハードウェアスケジュールを持つプログラムが**一意のトークン列**に正規化される超高密度シンボリック表現。
   - 演算子優先順位・暗黙の型変換・オーバーロード・ヘッダインクルードを一切持たず、文脈自由文法（LL(1)）の制約付きデコーディングにより**AIの構文エラー率 0%** を保証します。
2. **Binary Graph IR (`*.jotb`) — インメモリ処理・容量制限付き証明キャッシュ用**
   - `*.jots` と完全同型なバイナリテーブル表現。パース処理を不要にし、インメモリ直結処理（中間ファイル非肥大化）と容量上限付きLRUマークルハッシュ証明キャッシュを実現します。

### 4層プロトコル境界（ISA非依存層とシリコン依存層の明確な分離）
- **Layer 0（`@axiom`）**：純粋な数理仕様、意図合意オラクル、浮動小数点モード（`fp.mode`）、許容誤差、ケイパビリティ（永続的ソース・オブ・トゥルース）
- **Layer 1（`@topology`）**：コア配置、アリーナ・動的予約領域、アクセスパターン逆算データレイアウト、値域証明済みインデックス型（ISA非依存）
- **Layer 2（`@wave`）**：抽象SIMD幅 `v<W, T>`、ソフトウェアパイプライン位相、分岐レス選択、状態遷移グラフ（x86-64 / ARM64 / RVV 間で移植可能）
- **Layer 3（`@silicon[arch.uarch]`）**：特定CPU世代向けの物理レジスタ・μopポート束縛・DSB配置・機械語ビット列（CPU世代ごとに自動再合成）

> **Human-View Projector（人間用ビューコンパイラ）について**
> 人間が検査する際は、`jot view <target.jotb>` のような片方向ツールが C++ 風の擬似コード・レジスタ生存図・実行ポート負荷ヒートマップ・出自追跡マップ（Provenance）へ逆コンパイル表示します。この出力結果はビルドパイプラインに一切入力されません。

---

## 2. 独自プリミティブ体系（6カテゴリ）

既存のC言語や伝統的アセンブリ（Intel/AT&T記法）の語彙を引きずらず、**数学的公理とシリコン物理現象**に直結した独自の直交プリミティブを定義します。

### 2.1 空間・メモリ階層・スパース対応プリミティブ（Spatial & Memory）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `region.arena` | 物理ページ境界（4KB / 2MB / 1GB）、NUMAノード、Page-Lock属性を持つ決定論的メモリ領域の宣言 |
| `arena.reserve_va` | 出力サイズ不定の処理向けに仮想空間のみ事前予約し、非ホットパスでオンデマンドコミット／スラブ拡張する決定論的領域 |
| `region.disjoint` | 複数領域間にオーバーラップ（エイリアス）が一切存在しないことの公理宣言・分割導出 |
| `index<R>` | 領域 `R` の境界 `[0, len(R))` 内であることが構築時に1回全検証され封印された値域証明済みインデックス型（疎行列・グラフ等の間接参照をゼロチェック化） |
| `layout.synthesize` | 論理レコード集合に対する物理配置（`soa`, `tile<SIMD_W, CacheLine>`, `bitpack`, `morton`）の束縛 |
| `tier.residency` | データのキャッシュ階層滞留指定（`reg_pin`, `l1_hot`, `l2_stream`, `nt_bypass`＝キャッシュ汚染回避直書き） |
| `core.channel` | 物理コア間のキャッシュライン境界整合済み所有権転送リング／位相バリア |

### 2.2 証明証跡＆数値モードプリミティブ（Proof Witnesses & FP Mode）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `fp.mode` | 浮動小数点の厳密実行規約（`strict_ieee` / `ftz_daz`＝非正規化数100倍劣化防止 / `bounded_reassoc`）と `MXCSR` 保存復元宣言 |
| `proof.affine_bounds` | アフィン（線形）インデックスが常に領域境界 `[0, N)` 内に収まることの証跡（実行時境界チェックを完全消去） |
| `proof.align` | アドレスが $2^k$ バイト（例：64Bキャッシュライン／32B・64B SIMD境界）に整合していることの証跡 |
| `proof.no_race` | マルチコア間で同一キャッシュラインに対する同時書き込み可能性がゼロであることの所有権証跡 |
| `proof.fp_error` | 代数書き換え＋誤差伝播補題で証明された条件数スケール丸め誤差上限（$\gamma_k \sum |x_i|$ 等）証跡 |
| `proof.equiv` | 3段階ハイブリッド検証（代数誤差解析＋局所ビット精密SMT＋帰納的ループ変換検証）の証明書ハッシュ |

### 2.3 時間波形・汎用制御プリミティブ（Temporal Wave & Control）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `wave.loop` | 開始間隔（Initiation Interval = $II$）とステージ位相（Prefetch → Load → Compute → Store）を明示したカウント型モジュロ・パイプライン |
| `wave.state_graph` | パーサ・木探索・収束反復などのデータ依存制御フローをコールスタックなしで表現する確率付き状態遷移グラフ |
| `ctrl.select` | 条件分岐命令（`jcc`）の生成を禁止し、`cmov` またはSIMDマスク合成を強制する完全分岐レス選択 |
| `ctrl.cold_trap` | 発生確率が極小の端数・異常系退避パスをホットコード領域外（別キャッシュライン）へ隔離する分岐 |
| `abi.reg_graph` / `abi.tail_graph` | 物理レジスタ集合を直結するゼロオーバーヘッド内部呼び出し契約およびスタックレス末尾継続契約 |

### 2.4 シリコンμop・機械語プリミティブ（Silicon & μop）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `uarch.target` | 対象シリコン物理モデル（例：`x86_64.zen5`, `x86_64.arrow_lake`, `arm64.neoverse_v2`）の指定 |
| `uop.op` | 対象ISAの機械語ビット列と1対1対応しつつ、入力レジスタ・出力レジスタ・フラグ変化をすべて明示SSA化した演算ノード |
| `uop.port_bind` | 命令の実行ポート割り当て期待値とクリティカルパス遅延制約（ポート・帯域律速の静的検出・超最適化ガイド） |
| `code.dsb_align` | CPUフロントエンドのμopキャッシュ（DSB: 32B/64Bウィンドウ）にホットループを完全収容するためのコード配置制約 |

### 2.5 シリコン安全・ケイパビリティ・暴走防止プリミティブ（Safety & Security）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `cap.grant` | Layer 0 で明示許可された権限（対象メモリ領域のみ／特定I/Oチャネルのみ）を宣言（`none` 指定時は外部I/O・システムコール完全禁止） |
| `safety.ramp_wave` | 大並列SIMD開始・終了時の $dI/dt$ 電圧スパイク（Vdroop / Overshoot）を防ぐ段階的稼働率ランプ波形の拘束 |
| `safety.thermal_budget` | 長時間高負荷計算時のサーマル上限（無権限Ring-3では `RDTSCP` 周波数低下自己検知へ自動フォールバック）およびウォッチドッグ周期の指定 |
| `proof.terminates` | ループまたは状態グラフが有限ステップ（またはウォッチドッグ上限内）で必ず停止することの証跡 |
| `proof.hazard_free` | 生 `syscall`/`int` 不在、`clflush` 連打（Rowhammer）不在、VRM共振振動ループ不在、Spectre v1/v2 構造的排除・`wx_cfi` 適合の静的検証証跡 |

### 2.6 意図合意・分割契約・外部境界・追跡プリミティブ（Grounding, FFI & Provenance）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `axiom.grounding` | Layer 0 仕様の物理単位（次元整合性）・保存則不変条件および人間合意用I/Oテストオラクルの定義 |
| `unit.contract` | 大規模プログラムを独立検証・MerkleハッシュキャッシュするためのAssume-Guarantee分割境界契約 |
| `ffi.ingress_gate` | 外部 C/C++/Fortran ABIからの進入境界。生ポインタのアラインメント・非重複を1回検証して内部証明トークンを発行（`lfence` 投機遮断付きゼロコピー連携） |
| `fault.channel` | 例外巻き戻しを使わず NaN/Inf 発散や定義域エラーを分岐レス状態マスク＋`ctrl.cold_trap` で伝播する異常通知契約 |
| `trace.provenance` | 実行バイナリ外のサイドカーとして保持する「機械語PCアドレス ⇔ Layer 2 波形 ⇔ Layer 0 数式」の逆引き追跡マップ |

---

## 3. 4層段階的プロトコルと人間用ビュー投影のイメージ

例：2つの非重複ベクトル領域 `A`, `B` の内積（L0 → L1 → L2 は ISA 非依存、L3 のみ AMD Zen 5 物理モデルへ特化合成）

### 3.1 AIが扱う正規化プロトコル（4層構造の抜粋）
```text
@unit dot_f32_v3
@cap.grant(none)

// --- Layer 0: Intent & Axiom (永続的ソース・オブ・トゥルース) ---
@axiom spec(N:u64, A:region<f32,N>, B:region<f32,N>) -> f32 {
  fp.mode(bounded_reassoc, ftz_daz=off)
  axiom.grounding(dim: A*B -> scalar, symmetry: spec(N,A,B) == spec(N,B,A))
  req region.disjoint(A, B) & proof.align(A, 64) & proof.align(B, 64)
  ensures abs(real(result) - sum_real(i in 0..N: real(A[i]) * real(B[i])))
          <= gamma_f32(ceil_log2(N) + 2) * sum_real(i in 0..N: abs(real(A[i]) * real(B[i])))
}

// --- Layer 1: Spatial Topology (ISA非依存の空間配置) ---
@topology topo(N, A, B) {
  tier.residency(A, l1_stream) & tier.residency(B, l1_stream)
  layout.synthesize(A, contiguous<align=64>) & layout.synthesize(B, contiguous<align=64>)
}

// --- Layer 2: Temporal Wave (ISA非依存の抽象ベクトル波形: x86-64 / ARM64 共通) ---
@wave pipe<W:simd_lanes>(N, A, B) verifies_algebraic(spec) {
  // 4並列アキュムレータでFMA依存鎖レイテンシを隠蔽し、端数はマスク縮約
  wave.loop iv(%i = 0 .. align_down(N, 4*W) step 4*W) {
    proof.terminates(steps = N / (4*W))
    proof.affine_bounds(%i + 4*W - 1 < N)
    %acc[0..3]:v<W,f32> = fma_tile4(%acc[0..3], load_tile4(A, %i), load_tile4(B, %i))
  }
  return masked_epilogue_and_tree_reduce(%acc[0..3], A, B, N)
}

// --- Layer 3: Silicon Bitstream (特定CPU世代専用に自動再合成) ---
@silicon[x86_64.avx512_zen5] lowers(pipe<W=16>) verifies_hybrid(spec)
@abi.reg_graph in(N=>rdi, A=>rsi, B=>rdx) out(result=>xmm0) preserve(none)
@code.dsb_align(64)
@proof.hazard_free(no_syscall, no_rowhammer, no_vrm_resonance, spectre_v1_v2_mitigated, wx_cfi)
{
  // 1周(64要素)あたり A:256B + B:256B = 512B をL1Dからロード
  // Zen 5 物理L1D帯域上限 = 128B/cycle (64B×2 loads/cycle) → 物理理論下界 II = 4 cycles
  wave.loop iv(%i:u64 = 0 .. align_down(N, 64) step 64) ii(cycles=4) {
    tier.prefetch(l1, A[%i + 256]) & tier.prefetch(l1, B[%i + 256])
    %a0..3 @reg(zmm4..7) @port(Load0, Load1) = uop.load_aligned_v16f32_x4(A, %i)
    %acc0..3' @reg(zmm0..3) @port(FP0, FP1, Load0, Load1) = uop.fma_mem_v16f32_x4(%acc0..3, %a0..3, B, %i)
  }
  ...
}
```

### 3.2 Human-View Projector が生成する監査ビュー（概念イメージ）
- **3段階ハイブリッド証明ステータス**：`VERIFIED (Algebraic FP Bound + Local Bit-Vector SMT + Inductive Loop Translation)`
- **ゼロトラスト安全監査**：`CAPABILITY: NONE (0 Syscalls) | Minimal TCB Signed | 0 Runtime Bounds Checks | 0 Spills`
- **シリコン物理効率予測（Zen 5）**：
  - `4.0 cycles / 64 floats = 512B / 4 cycles (128 B/cycle = 100% L1D Load Bandwidth Theoretical Limit)`
  - `FMA Port Utilization: 50% (L1D Bandwidth Bound; cf. Register-Tiled GEMM reaches 100% FMA = 64 FLOPs/cycle at II=2)`
  - `DSB μop-Cache Fit: Single 64B Window`
