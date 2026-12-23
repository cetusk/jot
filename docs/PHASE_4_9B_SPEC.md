# Phase 4.9B 実装仕様書：フリースタンディング `L3 @silicon` ＆ 検証済みマイクロカーネル実証（`jot-os` on QEMU x86-64）

## 1. 目的と核心コンセプト

Phase 4.9A までに `jot` は、ゼロ libc ユーザ空間アプリ、自己ホスト 3 段不動点コンパイラ＋全 6 ツール、ハードリアルタイムカーネル、GPU PTX、および検証済み動的再構成バイナリ（`jot::MorphEngine`）を実証済みである。
Phase 4.9B では、**「Linux や Windows、C ランタイム、GRUB、外部リンカに一切頼らず、`jot` 単体からゼロリンカで直接ベアメタル x86-64 マイクロカーネルを合成・形式検証し、実 QEMU x86-64 上でブートしてハードウェア割込・W^X ページング・MMIO/ポート隔離・WCET 保証スケジューラ＆Capability IPC を実証する」** ことで、システムプログラミング言語としての究極の実証を行う。

### 不変のゼロトラスト原則（Zero-Trust Minimal TCB）
1. **TCB 無緩和**：`.jots` で書かれたカーネル本体の機械語に対して `JOT-CERT/6` および `JOT-HYBRID/8` の検証規則は **1 ビットも緩和しない**。
   - `.jots` 機械語には特権命令（`syscall`, `cli`, `sti`, `hlt`, `in`, `out`, `lgdt`, `lidt`, `mov crN`, `iretq`）および間接分岐を一切含めない。
2. **封印 Ring-0 HAL ゲート隔離（`__jot_hal_dispatch`）**：
   - `.jots` カーネルコードは既存の 24 B 封印トランポリン `__jot_cap_gate`（`mov ecx, <CapOpId>; call __jot_cap_gate`）のみを通じてハードウェアを操作する。
   - 特権命令を実行するのは、`jot build --format elf-kernel` が `.boot` と `__jot_hal_dispatch` に出力する極小・監査可能な Ring-0 ブート／HAL ディスパッチャのみに完全局所化する。
3. **Stage 1 / 既存バイナリ完全不変**：
   - `stage1/`（9 ファイル）、`DISPATCH_EXT_*`、`DISPATCH_POL_*`、`tools/jotbuild.jots`、`pe-exe` / `elf-exe` の出力バイトは **一切変更しない**。
   - クロス OS 不動点 `SHA-256(jotc2) == SHA-256(jotc3)` および Linux Peak RSS（`fft_radix4_f32 <= 620 KiB`、自己コンパイル `<= 1,620 KiB`）を無劣化維持する。

---

## 2. フリースタンディング Capability 体系と HAL オペコード

### 2.1 Capability ビット配置（`src/jot_ir.hpp`）
既存のホスト OS 向け 13 ビット（`bits 0..12`）を `kHostedCapsMask = 8191u`（`kCapOpHostedLast = kOpLastError = 54`）として固定し、`pe-exe` / `elf-exe` / `stage1_ext_config()` / `stage1_policy_config()` は `kHostedCapsMask` と `kCapOpHostedLast` のみを参照する。

フリースタンディング専用 Capability 3 ビット（`bits 13..15`）を新設する：

| ビット | 定数名 | トークン | 役割 |
|---|---|---|---|
| `1u << 13` | `kCapSerial` | `serial` | COM1 (16550 UART, `0x3F8`) シリアル出力 |
| `1u << 14` | `kCapIrq` | `irq` | PIT ハードウェアタイマー割込、安全待機 (`hlt`)、割込／ページング統計、クリーンシャットダウン |
| `1u << 15` | `kCapMmio` | `mmio` | 許可リスト制 I/O ポート読み書きおよび 4 B 整列 MMIO ウィンドウ読み書き |

- `kFreestandingCapsMask = kCapSerial | kCapIrq | kCapMmio`
- `kKnownCapsMask = kHostedCapsMask | kFreestandingCapsMask`（`0xFFFFu`）
- `kIoCapsMask = kKnownCapsMask & ~kCapWatchdog`

### 2.2 フリースタンディング HAL オペコード（`CapOpId` `55..63`・64-bit マスク収容）
既存の `uint64_t` オペコードビットマスク（`1..63`）を拡幅せずに収まる 9 個の HAL オペコードを定義する：

| ID | 名称 | 必須 Cap | シグネチャ | `wcet_cycles` | 挙動・境界規則 |
|---:|---|---|---|---|---|
| 55 | `cap.hal_serial_write` | `serial` | `(buf:region<u8,N>, len:u64) -> u64` | 不可（UART 待ち） | `min(len, N, 4096)` バイトを COM1 `0x3F8` へ出力し書込バイト数を返す |
| 56 | `cap.hal_ticks` | `irq` | `() -> u64` | **許可**（`O(1)`） | IRQ0 (PIT 100 Hz) ISR が原子加算する累積ティック数を返す |
| 57 | `cap.hal_wait_irq` | `irq` | `() -> u64` | 不可（`hlt` 待機） | Ring-0 HAL 内で `sti; hlt; cli` を実行し、起床後のティック数を返す |
| 58 | `cap.hal_irq_stats` | `irq` | `(out:region_mut<u64,N>, len:u64) -> u64` | **許可**（`O(1)`） | 最大 8 要素のテレメトリを書き込む（後述） |
| 59 | `cap.hal_port_in` | `mmio` | `(port:u64, width:u64) -> u64` | **許可**（`O(1)`） | 許可ポート・幅 `{1,2,4}` のみ読込。非許可時は `hal_denied` 加算＋`0xFFFFFFFFFFFFFFFF` |
| 60 | `cap.hal_port_out` | `mmio` | `(port:u64, width:u64, val:u64) -> u64` | **許可**（`O(1)`） | 許可ポート・幅 `{1,2,4}` のみ書込（成功 `0`）。非許可時は `hal_denied` 加算＋`1` |
| 61 | `cap.hal_mmio_read32` | `mmio` | `(phys_addr:u64) -> u64` | **許可**（`O(1)`） | 4 B 整列かつ許可 MMIO 範囲のみ読込。非許可時は `hal_denied` 加算＋`0xFFFFFFFFFFFFFFFF` |
| 62 | `cap.hal_mmio_write32` | `mmio` | `(phys_addr:u64, val:u64) -> u64` | **許可**（`O(1)`） | 4 B 整列かつ許可 MMIO 範囲のみ書込（成功 `0`）。非許可時は `hal_denied` 加算＋`1` |
| 63 | `cap.hal_halt` | `irq` | `(code:u64) -> u64` | 不可（停止） | QEMU `isa-debug-exit` (`0xF4`) へ `code & 0x7F` を出力後、ACPI `0x604` 終了＋`cli; hlt` ループ |

#### `cap.hal_irq_stats` 出力スロット（8 × `u64`）
- `[0]` `pit_ticks`：PIT IRQ0 割込回数
- `[1]` `spurious_irqs`：スプリアス IRQ 回数
- `[2]` `fault_count`：CPU 例外発生回数（正常時 `0`）
- `[3]` `cr3_phys`：有効な PML4 物理アドレス（4 KiB 整列・非ゼロ）
- `[4]` `wx_page_flags_ok`：ブート時に構築した W^X＋ガードページ設定フラグ検証結果（`1`）
- `[5]` `avx2_enabled`：`CR4.OSXSAVE`＋`XCR0[2:0]==7`＋`MXCSR==0x1F80` 有効化フラグ（`1`）
- `[6]` `hal_denied_count`：非許可ポート／MMIO／未付与 op の拒否回数
- `[7]` `boot_magic_tag`：ブート識別マジック（`0x4A4F544F53343942` = `"JOTOS49B"`）

#### 厳格なポート／MMIO 許可リスト（Ring-0 HAL 内および `JOT-HYBRID/8` モデル共通）
- **許可 I/O ポート**：
  - COM1 UART：`0x3F8..0x3FF`
  - PIT 8254：`0x40..0x43`
  - PIC 8259：`0x20..0x21`, `0xA0..0xA1`
  - CMOS/RTC：`0x70..0x71`
  - （幅 `width` は `1`, `2`, `4` のみ、かつ `port + width - 1` が同一許可範囲内に収まること。それ以外は全拒否）
- **許可 MMIO ウィンドウ（4 バイト整列 `phys_addr % 4 == 0` 必須）**：
  - VGA テキストバッファ：`0x000B8000..0x000B8FFC`
  - Local APIC：`0xFEE00000..0xFEE00FFC`
  - I/O APIC：`0xFEC00000..0xFEC00FFC`

### 2.3 隔離・リアルタイム検証規則（`src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`）
- **ホスト／フリースタンディング分離**：
  - `pe-exe` / `elf-exe` / `jot run` は `(granted_caps & kFreestandingCapsMask) != 0` のユニットを明確なエラーで拒否する。
  - `elf-kernel` は `(granted_caps & (kHostedCapsMask & ~kCapWatchdog)) != 0` のユニットを明確なエラーで拒否する。
- **`proof.zero_alloc()`**：フリースタンディング 3 権限（`serial`, `irq`, `mmio`）はゼロ動的確保であり許可する。
- **`proof.wcet_cycles(N)`**：上記表で「許可」とした 6 種の `O(1)` 非ブロッキング HAL オペコードのみ許可（保守的サイクル加算 `kWcetHalCall = 200`）し、`hal_wait_irq` / `hal_halt` / `hal_serial_write` は `wcet.blocking_cap` で静的拒否する。
- **`JOT-HYBRID/8` 決定論モデル（`src/jot_hybrid_verify.hpp`）**：
  - Tier 1 エミュレータの `CapHost` に ops `55..63` の決定論的モデル（仮想 COM1 シンク・単調増加ティック・同一ポート/MMIO 許可リスト）を追加し、Tier 1 / Tier 2（AIG/CDCL 権限＋バッファ境界 UNSAT 証明）/ Tier 3（CFG・フレーム・スタック・ゼロトリップ）すべてを無スキップで通過させる。

---

## 3. ゼロリンカ・ベアメタル ELF64 エミッタ（`src/jot_kernel_emit.hpp`）

CLI：`jot build <unit.jots> --format elf-kernel -o <out.elf> [--emit-map] [--json]`（x86-64 専用）

### 3.1 ELF64 物理／仮想レイアウト（ロード基底 `0x00100000` = 1 MiB）
外部リンカ・GRUB・ISO 不要で `qemu-system-x86_64 -kernel <out.elf>` から直接起動できる静的 `ET_EXEC` ELF64（`EM_X86_64`）をインメモリ合成する：

1. **`PT_LOAD[0]`（`PF_R`, `vaddr = paddr = 0x00100000`）**：
   - ELF64 ヘッダ＋プログラムヘッダ
   - 8 B 整列 **Multiboot2 ヘッダ**（`magic = 0xE85250D6`、先頭 32 KiB 内配置、entry-address タグ＋終端タグ）
   - `.note.pvh`（**PVH `XEN_ELFNOTE_PHYS32_ENTRY`** `name="Xen\0"`, `type=18`, `desc=uint32_t(boot32_phys)`）＋ **`.note.jot.cert`**（`name="JOT\0"`, `type=0x4A4F5401`, `JOT-CERT/6` + `JOT-HYBRID/8` 証明書）
   - `.rodata`（`JotRodata`, `cert_digest`, `ir_root`, `@const` プール, `ExeConst`）
2. **`PT_LOAD[1]`（`PF_R | PF_X`, ページ整列 `ro_end`）**：
   - `.boot`：32-bit 保護モード入口 `_boot32` → 64-bit ロングモード初期化 `_boot64` → 256 エントリ IDT スタブ（IRQ0 PIT タイマー ISR・スプリアス IRQ7/15・CPU 例外 `#DE/#UD/#GP/#PF` 診断ハンドラ）→ 封印 Ring-0 HAL ディスパッチャ `__jot_hal_dispatch`
   - 64 B 整列された **バイト同一の検証済み `.jots` 機械語本体**（末尾の `__jot_cap_gate` 8 B スロットに `&__jot_hal_dispatch` をパッチ）
3. **`PT_LOAD[2]`（`PF_R | PF_W`, ページ整列, `filesz = 0`）**：
   - `.bss`：4 階層ページテーブル領域（PML4, PDPT, PD, PT群）、64-bit GDT、256 エントリ IDT、**前後 4 KiB ガードページ付き 32 KiB カーネルスタック**、`KernelCtx`、`HalState`、およびカーネル入口の `region_mut<T, K>` 静的リージョン群（前後ガードページ付き）
4. **`PT_NOTE`**（PVH ノート＋`JOT` 証明書ノートを包含）、**`PT_GNU_STACK`**（`PF_R | PF_W`）

### 3.2 `.boot` が構築する Ring-0 ハードウェア保護
- **厳格 W^X 4 階層ページング**：
  - `0x00100000` 以降のカーネル領域は 4 KiB ページ単位（`PT`）でマッピング：
    - `PT_LOAD[0]`（`.rodata`/ヘッダ）：`P=1, RW=0, NX=1`（読取専用・実行禁止）
    - `PT_LOAD[1]`（`.boot`＋検証済み `.jots`）：`P=1, RW=0, NX=0`（読取・実行専用、書込禁止）
    - `PT_LOAD[2]`（`.bss`／スタック／リージョン）：`P=1, RW=1, NX=1`（読取・書込専用、実行禁止）
    - スタック／静的リージョン前後の **ガードページ**：`P=0`（非存在、`#PF` 即時捕捉）
  - 低位メモリ（VGA `0xB8000` 等）および APIC MMIO（`0xFEC00000`/`0xFEE00000`）は `NX=1` でマッピング。
  - `CR0.WP = 1`・`IA32_EFER.NXE = 1` を有効化（Ring-0 自身による `.text`/`.rodata` 破壊を CPU ハードウェアで遮断）。
- **AVX2 ＋ 厳密 IEEE-754 FPU 有効化**：
  - `CR0`（`PE|MP|WP|PG`, `EM=0, TS=0`）、`CR4`（`PAE|OSFXSR|OSXMMEXCPT|OSXSAVE`）、`XSETBV(XCR0 = 7)`（x87+SSE+AVX）、`LDMXCSR(0x1F80)`（FTZ=0, DAZ=0）。
- **COM1 + 8259 PIC + 100 Hz PIT + 256-Entry IDT**：
  - COM1 `0x3F8` を 115200 8N1 初期化。
  - 8259 PIC をベクタ `32..47` へリマップし、IRQ0（PIT）のみアンマスク。PIT Channel 0 を 100 Hz（分周 `11932`）に設定。
  - IRQ0 ISR は全 caller-saved レジスタを退避し `HalState.pit_ticks` を原子インクリメントして EOI (`out 0x20, 0x20`) → `iretq`。
  - CPU 例外（`#DE` 0, `#UD` 6, `#GP` 13, `#PF` 14）は `[JOT-OS FAULT vec=... rip=... cr2=...]` を COM1 へ出力して `isa-debug-exit` へ非ゼロコード `99` で終了。
- **クリーン終了契約**：検証済み `.jots` 入口が戻ると戻り値 `rax` で `hal_halt(rax)` を呼び出す（QEMU `-device isa-debug-exit,iobase=0xf4,iosize=0x04` の終了コードは `((code & 0x7F) << 1) | 1`、したがって `code == 0` なら QEMU 終了コード **`1`**）。

---

## 4. 純粋 `.jots` 検証済みマイクロカーネル（`jot-os`）

### 4.1 `kernels/os_sched_ipc.jots`（WCET 保証スケジューラ＋Capability IPC＋PMM 核）
- `req proof.zero_alloc()` および `req proof.wcet_cycles(40000)` を満たす純粋計算ユニット（Stage 0 `--no-cache` ＆ Stage 1 `jotc2 --verify` 両認証）。
- 機能（`@fn` 群としてエクスポート、`examples/jot_os_kernel.jots` から `@import`）：
  1. **固定優先度＋ラウンドロビンスケジューラ**（4 タスク、優先度 `0..3`、`READY`/`BLOCKED`/`DONE`、決定論的タイブレーク）
  2. **偽造不能 Capability テーブル＆失効管理**（権利ビット `SEND|RECV|GRANT|REVOKE`・世代エポック一致検査・失効 API）
  3. **有界ゼロコピー Capability IPC キュー**（権限不足／偽造トークン／失効トークンを静的境界内で即時拒否し拒否カウンタを記録）
  4. **物理ページフレームビットマップアロケータ（PMM）**（64 フレーム = 256 KiB 管理、枯渇検出・二重解放／範囲外解放の即時拒否）

### 4.2 `examples/jot_os_kernel.jots`（完全純 `.jots` ベアメタルマイクロカーネル）
- `@cap.grant(serial, irq, mmio)`、`req proof.zero_alloc()`、`@import "kernels/os_sched_ipc.jots"`（必要に応じて `lib/strconv.jots` も利用）。
- QEMU x86-64 上でブートし、COM1 シリアルへ構造化ログを出力しながら 7 項目の実機セルフテストを実行：
  1. `[JOT-OS] BOOT`: ページング `CR3` 非ゼロ・W^X フラグ有効・AVX2 有効・ブートマジック `"JOTOS49B"` 検証
  2. `[JOT-OS] IRQ`: `cap.hal_wait_irq()` で実ハードウェア PIT 100 Hz 割込を 5 回以上受信（`ticks >= 5`, `faults == 0`）
  3. `[JOT-OS] AVX2`: Ring-0 で AVX2 FMA 演算（8 要素ベクトル内積）を実行し IEEE-754 厳密値とビット完全一致
  4. `[JOT-OS] HAL`: 許可リスト内 VGA MMIO (`0xB8000`) 書込／読戻し一致 ＋ **非許可 MMIO (`0x00001000`) ＆ 非許可ポート (`0x0080`) の即時拒否**（`hal_denied >= 2`）
  5. `[JOT-OS] PMM`: 物理フレーム確保・全枯渇確認・解放・**二重解放拒否**・再確保確認
  6. `[JOT-OS] SCHED+IPC`: 4 タスク優先度スケジューリング＋Capability IPC 往復送受信 ＋ **偽造／失効 Capability IPC の即時拒否**
  7. `[JOT-OS] ALL CHECKS PASSED digest=<hex>` を出力して `cap.hal_halt(0)` で QEMU クリーン終了（終了コード `1`）。

---

## 5. 受け入れ基準（Dual-OS ＆ QEMU 実機ゲート）

1. **ビルド・警告ゼロ**：Windows MSVC `/W4 /WX`・Linux GCC 13 `-Wall -Wextra -Werror` 両環境で警告 0。
2. **形式検証**：
   - `jot verify kernels/os_sched_ipc.jots --no-cache` および Stage 1 `jotc2 kernels/os_sched_ipc.jots --verify --diag` がともに `VERIFIED`（`wcet` + `zero_alloc`）。
   - `jot verify examples/jot_os_kernel.jots --no-cache` が `RESULT: VERIFIED`（`JOT-CERT/6` + `JOT-HYBRID/8` 全 3 層通過）。
3. **ゼロリンカ ELF64 出力＆構造監査**：
   - `jot build examples/jot_os_kernel.jots --format elf-kernel -o jot_os.elf --emit-map` が Win/Linux 間で **バイト完全一致**の ELF64 を生成し、W^X `PT_LOAD`・PVH `XEN_ELFNOTE_PHYS32_ENTRY`・Multiboot2 ヘッダ・`.note.jot.cert`・`.jotmap` を満たす。
4. **実 QEMU x86-64 ブート実証**：
   - `qemu-system-x86_64 -kernel jot_os.elf -nographic -serial stdio -device isa-debug-exit,iobase=0xf4,iosize=0x04 -no-reboot -m 64M` が 5 秒以内に起動・全 7 項目通過・`[JOT-OS] ALL CHECKS PASSED` 出力・終了コード `1` でクリーン終了すること。
5. **敵対的テスト（Suite 54 ＋ `review_phase_4_9b`）**：
   - 特権命令注入拒否、未付与 HAL 権限拒否、`wcet_cycles` でのブロッキング HAL 拒否、ホスト／フリースタンディング権限混在拒否、QEMU 実ブート（利用可能環境）を網羅し、**54/54 スイート＋全 `--review` 検査 0 failed**。
6. **Stage 1 不動点・RSS・衛生**：
   - `stage1/` 無変更、`SHA-256(jotc2) == SHA-256(jotc3)`（PE `701a6200…0949` / ELF `71589d1c…3fea`）、Linux Peak RSS `<= 620 / <= 1,620 KiB`、`scripts/check_hygiene.ps1` PASS。
