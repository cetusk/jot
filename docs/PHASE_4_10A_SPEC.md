# Phase 4.10A 実装仕様書：全ターゲットビルドの 100% 脱 C++ 化（`elf-kernel` ＆ `jot-os` の純 `.jots` ツール群統合）

## 1. 目的と位置づけ

Phase 4.10 は、**C++23（Stage 0）への依存を段階的かつ完全に撤廃する 4 段階計画（4.10A → 4.10B → 4.10C → 4.10D）** である。
第 1 段階となる **Phase 4.10A** では、Phase 4.9B で追加されたフリースタンディング Capability（`serial`, `irq`, `mmio`）、9 種の Ring-0 HAL オペコード（`55..63`）、`@import "kernels/..."` 解決、およびゼロリンカ・ベアメタル ELF64 出力（`--format elf-kernel`）を **100% 純粋 `.jots` ツール群（`tools/jotfmt`, `tools/jotview`, `tools/jotverify`, `tools/jotbuild`）へ完全移植** する。

### 到達目標
- **C++ コンパイラ／Stage 0 バイナリを一切使わず**、`jotc2` 自身でビルドされた純 `.jots` バイナリ群（`jotfmt` / `jotview` / `jotverify` / `jotbuild`）のみで、`kernels/os_sched_ipc.jots` および `examples/jot_os_kernel.jots` を **整形・可視化（`--explain`）・IR＋SAT/SMT 検証・自己認証（`JOT-S1-CERT/1`）・ゼロリンカ ELF64（`jot_os.elf` ＋ `.jotmap`）生成** し、**実 QEMU x86-64 上でブートして全 7 項目通過（`digest=2166bcecb1a390e9`, `EXIT=1`）＋ W^X `#PF` 捕捉（`EXIT=199`）** を実証する。
- これにより **x86-64（`pe-exe`/`elf-exe`/`dll`/`elf-so`）・ARM64 NEON・NVIDIA PTX・ベアメタル OS（`elf-kernel`）の全ターゲット出力が 100% 純 `.jots` で完結** する。

### 不変条件（NON-NEGOTIABLE）
1. **`stage1/` 完全無変更**：`stage1/jotc.jots`（9 ファイル）は 1 行も変更せず、クロス OS 不動点 `SHA-256(jotc2) == SHA-256(jotc3)`（PE `701a6200…0949` / ELF `71589d1c…3fea`）および Linux Peak RSS（`fft_radix4_f32 <= 620 KiB`, 自己コンパイル `<= 1,620 KiB`）を完全維持する。
2. **Stage 0 `src/` 無変更・既存ツール出力不変**：`src/` は原則無変更。既存 125 `.jots` ファイルに対する `jotfmt` / `jotview` / `jotverify` / `jotbuild` の既存ホスト出力（`pe-exe`/`elf-exe`/`dll`/`elf-so`）を劣化させない。
3. **ゼロトラスト TCB 無緩和**：`tools/build` の `JOT-S1-CERT/1` および `tools/verify` の IR/SAT 検証は特権命令・未付与権限・`wcet.blocking_cap`・ホスト／フリースタンディング権限混在を一切緩和しない。
4. **`jotc2` 容量上限遵守**：`tools/jotbuild.jots` は 2,047 関数上限・512 KiB 認証コード上限・4 MiB VA 上限内に余裕を持って収まり、`jotc2` 自身で Windows `pe-exe` および Linux 静的 PIE `elf-exe` としてクロス OS バイト完全一致でビルド・`JOT-S1-CERT/1` 認証を通過すること。

---

## 2. コンポーネント別設計

### 2.1 共通 IR・インポート解決（`tools/common/jotir.jots`）
Stage 0（`src/jot_ir.hpp:751-854`）と完全同等のフリースタンディング `@import "kernels/..."` 規則を実装する：
- ルートユニットの `@cap.grant(...)` に `serial` / `irq` / `mmio` のいずれかが含まれるかを判定（`freestanding = 1`）。
- `freestanding == 1` かつ `@import` パスが `"kernels/"` で始まる場合のみ：
  1. `"lib/"` と同様に親ディレクトリ方向へ最大 4 段（`up = 0..4`）フォールバック探索する。
  2. 読み込んだ `kernels/` ファイルから独立ユニット用ディレクティブ（`@module`, `@unit`, `@cap.grant`, `@axiom`, `@topology`, `@wave`, `@silicon`）とそのブロック本体を取り除き、`@import`, `@const`, `@type`, `@fn` 宣言のみを結合する。
- ホストユニット（`freestanding == 0`）による `@import "kernels/..."` は従来通り拒否（`ir.import_not_found` / `ir.import_bad_directive`）を維持する。

### 2.2 純 `.jots` フォーマッタ＆プロジェクタ（`tools/jotfmt.jots`, `tools/jotview.jots`, `tools/view/viewlib.jots`）
- **`tools/jotfmt.jots`**：`tools/common/jotir.jots` の更新のみで `kernels/os_sched_ipc.jots` および `examples/jot_os_kernel.jots` の正規化・`.jotb` 双射・`--merkle-root --resolve-imports` が Stage 0 と完全一致する。
- **`tools/view/viewlib.jots`**：
  - `serial` (`8192`) / `irq` (`16384`) / `mmio` (`32768`) の 3 権限トークンと 9 HAL オペコード（`hal_serial_write`..`hal_halt`）を末尾追加（既存オフセット非破壊）し、マスク `8191` → `65535`（`0xFFFF`）へ拡張。
  - `jotview examples/jot_os_kernel.jots --explain [--json]` および `kernels/os_sched_ipc.jots --explain [--json]` が全権限・WCET・`zero_alloc`・インライン判断を正確に出力する。

### 2.3 純 `.jots` IR＋SAT/SMT 検証器（`tools/verify/vlib.jots`, `tools/verify/verify_ir.jots`）
- `serial` (`0x2000`) / `irq` (`0x4000`) / `mmio` (`0x8000`) および 9 HAL オペコード（`55..63`）のシグネチャ・必須権限・アリティを追加（既存 `VL_TEXT` オフセットを壊さないよう別 `@const` テーブルまたは末尾追加で実装）。
- `ir.cap_spill_frame` 判定を `8159` → `65503`（`kIoCapsMask`）へ更新し、フリースタンディング権限でも `abi.spill_frame` を必須化。
- `proof.zero_alloc()` は `serial`/`irq`/`mmio` を許可（ホスト I/O 権限は引き続き `rt.forbidden_cap` 拒否）。
- `proof.wcet_cycles(N)` 下での `wcet.blocking_cap` 判定：6 種の `O(1)` 非ブロッキング HAL オペコード（`hal_ticks`, `hal_irq_stats`, `hal_port_in`, `hal_port_out`, `hal_mmio_read32`, `hal_mmio_write32`）を許可し、`hal_serial_write` / `hal_wait_irq` / `hal_halt` は `wcet.blocking_cap` で拒否。
- **Stage 0 パリティ修正（`vb_cap1` `local.buf` 引数規則）**：Stage 0（`src/jot_tcb.hpp`）に合わせ、同期 `cap.*` 呼出（`cap.parallel_for` / `cap.ffi_call` 以外、例：`cap.hal_irq_stats(%st, 8)` へ `local.buf<u64,8>` を渡すケース）を正当に受理する。

### 2.4 純 `.jots` ベアメタル ELF64 ビルダー（`tools/jotbuild.jots` ＋ `tools/build/emit_kernel.jots`）
`tools/jotbuild.jots` に `--format elf-kernel` を統合し、以下を実装する：
1. **言語・コード生成・`JOT-S1-CERT/1` 拡張（`tools/build/{lexer,parser,codegen_x64,emit_exe,imports,jb}.jots`）**：
   - `KEYWORDS` 末尾に 9 キーワード `237..245`（`cap.hal_serial_write` .. `cap.hal_halt`）を追加し、`OP_CLASS`/`OP_ARITY`/`OP_RESULT`/`OP_FLAGS`/`OP_OPERANDS`/`OP_TYPES`/`INL_KW`/`OP_RECIPE`/`CAP_NEED16` を 55..63 まで拡張。
   - `grant_line` に `serial`/`irq`/`mmio`、`rt_line` の `proof.zero_alloc()` に `0xE028`（`clock|watchdog|serial|irq|mmio`）を追加。
   - `emit_exe.jots` の `begin_text`/`cert_gate` マスクを `65503`（`0xFFDF`）へ拡張し、`cert_call` の op 上限を `64`、WCET 許可リストに 6 種の `O(1)` HAL オペコード（保守的コスト `200` サイクル）を追加。
   - `imports.jots` / `parser.jots` にフリースタンディング `@import "kernels/..."`（親 4 段探索＋独立ディレクティブ除去）を実装。
   - フォーマット隔離とクロス拒否：
     - `pe-exe`/`elf-exe`/`dll`/`elf-so` は `(granted_caps & 0xE000) != 0` を拒否。
     - `elf-kernel` は `(granted_caps & 8159) != 0`、ホスト op（`op < 55`・`cap.last_error` 含む）、およびホスト専用オプション（`--sandbox`, `--net-loopback-only`, `--env-allow`, `--max-parallel-threads`, `--max-io-mb`, `--max-io-ops`, `--max-alloc-mb`, `--emit-c-header`, `--emit-rs`）を拒否。
   - `Work[33] = 1`（実行 ABI）を保ちつつ専用フラグ `is_kernel` を導入し、`is_kernel == 1` 時は Linux `_start`/`__jot_cap_dispatch` を出力せず、`__jot_cap_gate`（24 B・64 B 整列）＋ 検証済み `.jots` 本体を `JOT-S1-CERT/1` で完全自己認証したうえで `emit_kernel.jots` へ渡す。
2. **ゼロリンカ ELF64 カーネルエミッタ（`tools/build/emit_kernel.jots`）**：
   - Stage 0 `src/jot_kernel_emit.hpp` と **構造・セキュリティ・HAL 許可リスト・QEMU 契約が 100% 同等** の静的 `ET_EXEC` ELF64（ロード基底 `0x00100000`・5 プログラムヘッダ）を純 `.jots` で直接合成する：
     - `PT_LOAD[0]`（`PF_R`）：ELF64 ヘッダ、Multiboot2 ヘッダ（`0xE85250D6`・先頭 32 KiB 内・チェックサム 0）、`.note.pvh`（`XEN_ELFNOTE_PHYS32_ENTRY` type `18` `"Xen\0"`）、`.note.jot.cert`（`0x4A4F5401` `"JOT\0"`・`JOT-S1-CERT/1` 出自＋`record_sha256`）、`.rodata`（`JotRodata`, `cert_digest`, `ir_root`, `@const` プール, `ExeConst`, GDT/TSS/`MapRow[]`/デバイス初期化表/文字列）。
     - `PT_LOAD[1]`（`PF_R|PF_X`）：`.boot`（32→64 ロングモード移行・CPUID 検査・4 KiB 厳格 W^X ページテーブル構築＋読戻し検証・前後ガードページ・`CR0.WP`/`EFER.NXE`/`OSXSAVE`/`XCR0=7`/`MXCSR=0x1F80`・COM1/8259 PIC/100 Hz PIT/256-Entry IDT＋IST1 フォルトスタック・`__jot_hal_dispatch`［`KernelCtx`/リージョン/スタック境界/ポート＆MMIO 厳格許可リスト検証］）＋ 64 B 整列された **`JOT-S1-CERT/1` 認証済み `.jots` 機械語本体**（`__jot_cap_gate + 16` スロットに `&__jot_hal_dispatch` をパッチ）。
     - `PT_LOAD[2]`（`PF_R|PF_W`, `filesz = 0`）：`.bss`（ページテーブル群・GDT/TSS・IDT・`KernelCtx`/`HalState`・前後ガードページ付き 32 KiB スタック・4 KiB フォルトスタック・前後ガードページ付き静的リージョン群）。
     - `PT_NOTE`（PVH＋JOT 証明書ノート）、`PT_GNU_STACK`（`PF_R|PF_W`）、および `.symtab`/`.strtab`/`.shstrtab`（`_boot32`, `_boot64`, `__jot_hal_dispatch`, `__jot_cap_gate`, `__jot_page_tables` 等）。
   - `--emit-map`（`JOT-MAP/1`）にも対応し、最終 `.text` 内の各命令オフセットとソース行を正確に対応付ける。

---

## 3. 受け入れ基準（Dual-OS ＆ 実 QEMU x86-64 ゲート）

1. **純 `.jots` ツール群の `jotc2` ビルド＆自己認証**：
   - `jotc2`（純 `.jots`）のみで `jotfmt`, `jotview`, `jotverify`, `jotbuild` の全 4 ツールを `pe-exe` / `elf-exe` ビルドし、Windows / Linux 間で **バイト完全一致** ＆ `JOT-S1-CERT/1` 全通過。
2. **純 `.jots` ツールのみによる `jot-os` 完全ワークフロー**：
   - `jotfmt`：`kernels/os_sched_ipc.jots`・`examples/jot_os_kernel.jots` とも Stage 0 `ir_root` 完全一致。
   - `jotview --explain [--json]`：両ファイルで正常出力（`serial, irq, mmio`, `zero_alloc`, `wcet` 表示）。
   - `jotverify`：両ファイル PASS、かつ未付与 HAL 権限・`wcet.blocking_cap`・ホストによる `kernels/` import を静的拒否。
   - `jotbuild examples/jot_os_kernel.jots --format elf-kernel -o jot_os_pure.elf --emit-map`：
     - Windows / Linux で生成された `jot_os_pure.elf` が **SHA-256 バイト完全一致**。
     - ELF64 / PVH / Multiboot2 / W^X / `.note.jot.cert` / `.symtab` / `__jot_cap_gate` パッチ / `.jotmap` 構造監査全通過。
3. **実 QEMU 11.2 x86-64 ブート実証（純 `.jots` 生成 `jot_os_pure.elf`）**：
   - 2 回連続ブートで `EXIT=1` かつ全 7 マイルストーン一致・決定論ダイジェスト **`[JOT-OS] ALL CHECKS PASSED digest=2166bcecb1a390e9`**（Stage 0 生成版と完全同一！）。
   - `.text` 書込注入イメージ（`fault_pure.elf`）が `CR0.WP` で `#PF`（`[JOT-OS FAULT vec=14 rip=... cr2=...]`, `EXIT=199`）を実機捕捉。
4. **敵対的テスト Suite 55 ＋ `review_phase_4_10a`（GPT-6.3 Astra）**：
   - Windows MSVC `/W4 /WX`・Linux GCC 13 `-Wall -Wextra -Werror` 警告 0・**55/55 スイート＋全 `--review` 検査 0 failed**。
   - `stage1/` 無変更・不動点維持・Linux Peak RSS `<= 620 / <= 1,620 KiB`・`scripts/check_hygiene.ps1` PASS。
