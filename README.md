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
   - LLVM等の既存バックエンドに一切依存せず、CPU世代別物理モデルから直接ネイティブ機械語を合成します。Stage 0 は軽量なミニマル C++23 で独自コンパイラをブートストラップし（将来はセルフホスティング）、`jot` 自身もインメモリ直結合成により中間生成物の肥大化を構造的に防ぎます。
5. **Silicon Safety & Zero-Trust Minimal TCB（シリコン物理保護と極小信頼基点によるゼロトラスト検証）**
   - 大規模・長時間高負荷計算における $dI/dt$ 電圧スパイク抑制・無権限Ring-3周波数監視フォールバック付きサーマルガード・メモリクォータ保護を標準搭載します。
   - AIおよび探索器自体は「非信頼の候補生成器（Untrusted Generator）」として扱い、独立・極小の検証カーネルとバイナリ安全フィルタ（Minimal TCB）を通過した証明携帯機械語のみを実行許可します。

---

## ドキュメント構成

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
  - 4層AI合成パイプライン（L0〜L3）、3段階ハイブリッド検証、汎用データ構造・スパース対応、権限分離型シリコン保護＆ゼロトラスト悪用防止、ゼロ肥大化＆ブートストラップ方針の全体設計（v0.3）
- **[docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md)**
  - 二面エンコーディング仕様、6カテゴリ独自プリミティブ体系（`index<R>`・`wave.state_graph`・`fp.mode` 等を含む）、L0→L1→L2→L3 の段階的プロトコル例と人間用ビュー投影（v0.3）
- **[docs/ROADMAP.md](docs/ROADMAP.md)**
  - 極小縦貫スライス（Milestone 0.1）による最速実測実証から、x86-64 / ARM64 / GPU / RISC-V 展開までの段階的ロードマップ（v0.3）
- **[docs/AI_WORKFLOW.md](docs/AI_WORKFLOW.md)**
  - Gemini 4 Neon 窓口統括 × Gemini 4 Carbon 調査 × Claude Opus 5.5 実装 × GPT-6.3 Astra テスト/最適化・異種クロスレビューの開発体制プロトコル
- **フェーズ別実装仕様**
  - [docs/MILESTONE_0_1_SPEC.md](docs/MILESTONE_0_1_SPEC.md) / [docs/PHASE_1_SPEC.md](docs/PHASE_1_SPEC.md) / [docs/PHASE_1_2_SPEC.md](docs/PHASE_1_2_SPEC.md) / [docs/PHASE_2_SPEC.md](docs/PHASE_2_SPEC.md)

## Stage 0 クイックスタート（Windows x86-64 / MSVC）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
.\bin\jot_tests.exe --review
.\bin\jot.exe probe
.\bin\jot.exe verify examples\gemm_micro_6x16_f32.jots
.\bin\jot.exe view examples\wave_dot_f32.jots --arch both
.\bin\jot.exe bench --json
```
