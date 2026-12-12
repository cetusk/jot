# jot マルチAI開発体制・役割分担プロトコル（AI Workflow）

**jot** の開発では、本体設計思想である **「Untrusted Candidate Generator × Minimal TCB Verifier（異種系統による敵対的クロス検証）」** を開発チーム体制にもそのまま適用します。同一モデルが実装とレビュー・テストを兼任することによる思考の死角を構造的に排除します。

---

## 1. 確定ロール・モデル分担マトリクス

| 役割（Role） | 担当モデル | プロバイダ / 運用方式 | 主な責務 |
| :--- | :--- | :--- | :--- |
| **統括窓口・アーキテクト・保守（Lead / Interface / Maintenance）** | **Gemini 4 Neon** | Antigravity（メインスレッド窓口） | ユーザーとの唯一の窓口、全体仕様・アーキテクチャの整合性維持、タスク分割と委譲オーケストレーション、ドキュメント・ローカルHTMLハンドブック保守、最終統合判断。 |
| **技術・ISA・論文・ツール調査（Deep Research）** | **Gemini 4 Carbon** | Antigravity（調査委譲） | x86-64（VEX/EVEX）および ARM64 機械語符号化仕様、AMD Zen / Intel / ARM μarch 特性、Gappa・Bitwuzla・OR-Tools・Intel XED 等の一次情報調査と技術メモ作成。 |
| **コア実装（Core Implementation）** | **Claude Opus 5.5** | Claude（独立 Worktree 委譲） | Stage 0（ミニマル C++23）による Minimal TCB 検証カーネル、独自 x86-64/ARM64 機械語エンコーダ、安全隔離ランタイム、プロトコル処理系の堅牢な実装。 |
| **テスト・最適化・ソルバ定式化（Testing & Optimization）** | **GPT-6.3 Astra** | Codex（独立 Worktree 委譲） | 敵対的テスト（境界値・NaN・Subnormal・TCB突破攻撃テスト）、対 `clang++`/`gfortran` ベンチマーク検証、CP-SAT/ILP 超最適化定式化、SMTビットベクタ検証・μopサイクル極限チューニング。 |
| **クロスプロバイダ・レビュー（Adversarial Review）** | **GPT-6.3 Astra ＋ Gemini 4 Neon** | Codex ＋ Antigravity（2系統独立監査） | Claude Opus 5.5 が実装したコード（特に Minimal TCB・機械語エンコーダ・バイナリ安全フィルタ）に対する異種プロバイダ2系統での厳密コードレビュー・セキュリティ監査。 |

---

## 2. 開発ガバナンス・マージ基準

1. **窓口の一元化（Single Point of Contact）**
   - ユーザーへの報告・意思決定確認・進捗管理は常に **Gemini 4 Neon** が集約して行います。
2. **異種プロバイダによる独立検証（Cross-Provider Isolation）**
   - **Claude Opus 5.5** が実装したモジュールに対し、**GPT-6.3 Astra** が独立してテスト設計・攻撃的検証とコードレビューを行い、**Gemini 4 Neon** が仕様適合と最終統合レビューを実施します。
   - 特に **Minimal TCB（検証カーネル・ISA安全フィルタ・ローダ）** への変更は、上記2系統レビューの通過と全敵対的テスト合格をマージ必須条件とします。
3. **独立 Worktree 並列開発**
   - 実装（Opus 5.5）とテスト/ベンチマーク・最適化探索（GPT-6.3 Astra）は T3 Code の `delegate_task`（`isolation: "worktree"`）を活用し、メイン作業ツリーを汚さずに安全に並列進行します。
4. **ゼロ肥大化ビルド規約（Zero-Bloat Artifact Hygiene）**
   - Stage 0 ブートストラップ実装（C++23）および `jot` ツールチェーン自身において、巨大な外部依存ツリーや肥大化する中間オブジェクト群を持ち込まないことをレビュー基準に含めます。
