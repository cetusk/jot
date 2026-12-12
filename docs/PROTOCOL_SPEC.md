# jot プロトコル概念・プリミティブ仕様（Draft v0.2）

## 1. 二面エンコーディング（Bijective Dual Encoding）

**jot** は人間用のテキスト構文を持たず、互いに1対1（完全可逆）で変換可能な2つの表現形態のみを正規仕様とします。

1. **Canonical Symbolic Protocol (`*.jots`) — AI入出力・推論用**
   - 同じ意味とハードウェアスケジュールを持つプログラムが**一意のトークン列**に正規化される超高密度シンボリック表現。
   - 演算子優先順位・暗黙の型変換・オーバーロード・ヘッダインクルードを一切持たず、文脈自由文法（LL(1)）の制約付きデコーディングにより**AIの構文エラー率 0%** を保証します。
2. **Binary Graph IR (`*.jotb`) — ストレージ・証明キャッシュ・コンパイラ高速処理用**
   - `*.jots` と完全同型なバイナリテーブル表現。パース処理を不要にし、`mmap` による即時ロードとマークルハッシュ（Merkle Hash）による分割証明キャッシュを実現します。

> **Human-View Projector（人間用ビューコンパイラ）について**
> 人間が検査する際は、`jot view <target.jotb>` のような片方向ツールが C++ 風の擬似コード・レジスタ生存図・実行ポート負荷ヒートマップ・出自追跡マップ（Provenance）へ逆コンパイル表示します。この出力結果はビルドパイプラインに一切入力されません。

---

## 2. 独自プリミティブ体系（6カテゴリ）

既存のC言語や伝統的アセンブリ（Intel/AT&T記法）の語彙を引きずらず、**数学的公理とシリコン物理現象**に直結した独自の直交プリミティブを定義します。

### 2.1 空間・メモリ階層プリミティブ（Spatial & Memory）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `region.arena` | 物理ページ境界（4KB / 2MB / 1GB）、NUMAノード、Page-Lock属性を持つ決定論的メモリ領域の宣言 |
| `region.disjoint` | 複数領域間にオーバーラップ（エイリアス）が一切存在しないことの公理宣言・分割導出 |
| `layout.synthesize` | 論理レコード集合に対する物理配置（`soa`, `tile<SIMD_W, CacheLine>`, `bitpack`, `morton`）の束縛 |
| `tier.residency` | データのキャッシュ階層滞留指定（`reg_pin`, `l1_hot`, `l2_stream`, `nt_bypass`＝キャッシュ汚染回避直書き） |
| `core.channel` | 物理コア間のキャッシュライン境界整合済み所有権転送リング／位相バリア |

### 2.2 証明証跡プリミティブ（Proof Witnesses）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `proof.affine_bounds` | インデックスが常に領域境界 `[0, N)` 内に収まることの線形整数証跡（実行時境界チェックを完全消去） |
| `proof.align` | アドレスが $2^k$ バイト（例：64Bキャッシュライン／32B・64B SIMD境界）に整合していることの証跡 |
| `proof.no_race` | マルチコア間で同一キャッシュラインに対する同時書き込み可能性がゼロであることの所有権証跡 |
| `proof.fp_error` | 浮動小数点の並列変形・FMA縮約後の条件数スケール丸め誤差上限（$\gamma_k \sum |x_i|$ 等、桁落ち時も数学的に厳密成立する誤差バウンド）証跡 |
| `proof.equiv` | Layer 3 機械語ブロックが Layer 0 数理公理と全入力に対して等価であることのSMT検証証明書ハッシュ |

### 2.3 時間波形・制御プリミティブ（Temporal Wave & Control）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `wave.loop` | 開始間隔（Initiation Interval = $II$）とステージ位相（Prefetch → Load → Compute → Store）を明示したモジュロ・パイプライン |
| `ctrl.select` | 条件分岐命令（`jcc`）の生成を禁止し、`cmov` またはSIMDマスク合成を強制する完全分岐レス選択 |
| `ctrl.cold_trap` | 発生確率が極小の端数・異常系退避パスをホットコード領域外（別キャッシュライン）へ隔離する分岐 |
| `abi.reg_graph` | 物理レジスタ集合を入力・出力・保持（Preserved）として明示結合するゼロオーバーヘッド内部呼び出し契約 |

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
| `safety.thermal_budget` | 長時間高負荷計算時のパッケージ温度上限・電力上限および監視ウォッチドッグ周期の指定 |
| `proof.terminates` | ループまたはパイプラインが有限ステップ（またはウォッチドッグ上限内）で必ず停止することの証跡 |
| `proof.hazard_free` | 生 `syscall`/`int` 不在、`clflush` 連打（Rowhammer）不在、VRM共振電力振動パターン不在、CFI（制御フロー完全性）適合の静的検証証跡 |

### 2.6 意図合意・分割契約・外部境界・追跡プリミティブ（Grounding, FFI & Provenance）
| プリミティブ概念 | 役割 |
| :--- | :--- |
| `axiom.grounding` | Layer 0 仕様の物理単位（次元整合性）・保存則不変条件および人間合意用I/Oテストオラクルの定義 |
| `unit.contract` | 大規模プログラムを独立検証・MerkleハッシュキャッシュするためのAssume-Guarantee分割境界契約 |
| `ffi.ingress_gate` | 外部 C/C++/Fortran ABIからの進入境界。生ポインタのアラインメント・非重複を1回検証して内部証明トークンを発行（ゼロコピー連携） |
| `fault.channel` | 例外巻き戻しを使わず NaN/Inf 発散や定義域エラーを分岐レス状態マスク＋`ctrl.cold_trap` で伝播する異常通知契約 |
| `trace.provenance` | 実行バイナリ外のサイドカーとして保持する「機械語PCアドレス ⇔ Layer 2 波形 ⇔ Layer 0 数式」の逆引き追跡マップ |

---

## 3. 概念イメージ比較（AIプロトコル vs 人間用ビュー投影）

例：2つの非重複ベクトル領域 `A`, `B` の内積（AMD Zen 5 の物理L1D読み出し帯域上限 `128 B/cycle` を100%飽和させる4並列アキュムレータ・カーネル）

### 3.1 AIが扱う正規化プロトコル（概念抜粋）
```text
@unit dot_f32_v2
@cap.grant(none)

@axiom spec(N:u64, A:region<f32,N>, B:region<f32,N>) -> f32 {
  axiom.grounding(dim: A*B -> scalar, symmetry: spec(N,A,B) == spec(N,B,A))
  req region.disjoint(A, B)
  req proof.align(A, 64) & proof.align(B, 64)
  // 桁落ち（真値0近傍）でも数学的に厳密成立する条件数スケール誤差上限
  ensures abs(real(result) - sum_real(i in 0..N: real(A[i]) * real(B[i])))
          <= gamma_f32(ceil_log2(N) + 2) * sum_real(i in 0..N: abs(real(A[i]) * real(B[i])))
}

@impl[x86_64.avx512_zen5] verifies(spec)
@abi.reg_graph in(N=>rdi, A=>rsi, B=>rdx) out(result=>xmm0) preserve(none)
@code.dsb_align(64)
@proof.hazard_free(no_syscall, no_rowhammer, no_vrm_resonance, wx_cfi)
{
  // 1周(64要素)あたり A:256B + B:256B = 512B をL1Dからロード
  // Zen 5 物理L1D帯域上限 = 128B/cycle (64B×2 loads/cycle) のため物理理論下界は II = 4 cycles
  %acc0:v16f32 @reg(zmm0) = uop.zero_v16f32()
  %acc1:v16f32 @reg(zmm1) = uop.zero_v16f32()
  %acc2:v16f32 @reg(zmm2) = uop.zero_v16f32()
  %acc3:v16f32 @reg(zmm3) = uop.zero_v16f32()

  wave.loop iv(%i:u64 = 0 .. align_down(N, 64) step 64) ii(cycles=4) {
    proof.terminates(steps = N / 64)
    proof.affine_bounds(%i + 63 < N)
    tier.prefetch(l1, A[%i + 256])
    tier.prefetch(l1, B[%i + 256])
    %a0 @reg(zmm4) @port(Load0) = uop.load_aligned_v16f32(A, %i + 0)
    %a1 @reg(zmm5) @port(Load1) = uop.load_aligned_v16f32(A, %i + 16)
    %a2 @reg(zmm6) @port(Load0) = uop.load_aligned_v16f32(A, %i + 32)
    %a3 @reg(zmm7) @port(Load1) = uop.load_aligned_v16f32(A, %i + 48)
    %acc0' @reg(zmm0) @port(FP0, Load0) = uop.fma_mem_v16f32(%acc0, %a0, B, %i + 0)
    %acc1' @reg(zmm1) @port(FP1, Load1) = uop.fma_mem_v16f32(%acc1, %a1, B, %i + 16)
    %acc2' @reg(zmm2) @port(FP0, Load0) = uop.fma_mem_v16f32(%acc2, %a2, B, %i + 32)
    %acc3' @reg(zmm3) @port(FP1, Load1) = uop.fma_mem_v16f32(%acc3, %a3, B, %i + 48)
  }
  // Masked epilogue for (N mod 64) via AVX-512 k-mask + horizontal vector reduction
  ...
}
```

### 3.2 Human-View Projector が生成する監査ビュー（概念イメージ）
- **等価性・誤差証明**：`VERIFIED (SMT Bit-Vector + Condition-Scaled Error <= γ_{log2(N)+2} * Σ|A_i B_i|)`
- **ゼロトラスト安全監査**：`CAPABILITY: NONE (0 Syscalls) | Termination Proven | 0 Runtime Bounds Checks | 0 Spills`
- **シリコン物理効率予測（Zen 5）**：
  - `4.0 cycles / 64 floats = 512B / 4 cycles (128 B/cycle = 100% L1D Load Bandwidth Theoretical Limit)`
  - `FMA Port Utilization: 50% (Memory-Bandwidth Bound; cf. Register-Tiled GEMM reaches 100% FMA = 64 FLOPs/cycle at II=2)`
  - `DSB μop-Cache Fit: Single 64B Window`
- 併せて人間が読みやすいC++風擬似コード、レジスタ割当表、および `Silicon Provenance Map`（機械語アドレスと数式の対応表）を出力します。
