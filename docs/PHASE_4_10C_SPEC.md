# Phase 4.10C 仕様書：実行・動的再構成・統合 CLI の 100% 脱 C++ 化（`proc` / 封印 `RW→RX` `exec` ・ `jotrun` ・ `jotmorph` ・ 統合 `jot` CLI）

> **目的**：Stage 1 核（`stage1/jotc.jots` 9 ファイル・クロス OS 不動点 `SHA-256(jotc2) == SHA-256(jotc3)`・Linux Peak RSS `612 / 1,608 KiB`）を **1 バイトも変更せずに完全維持** したまま、実行（`jot run`：サンドボックス・Watchdog・`JOT-TRACE/1` 記録／再生）、動的再構成（`jot morph`：`--bench` および `--demo` ライブ換装＋ゼロ CDN ブラウザダッシュボード）、および統合コマンドドライバ（`jot` CLI：`verify`/`fmt`/`view`/`build`/`run`/`morph`/`hybrid`）を **100% 純粋 `.jots` ゼロ libc バイナリ群** として完結させる。

---

## 1. 設計原則・不変条件（Non-Negotiable Invariants）

1. **Zero-Trust Minimal TCB 不変条件（無緩和）**：
   - 未検証バイト列を `RW→RX` マップ・任意ジャンプさせる生 JIT プリミティブは **永久禁止**。
   - 新設する `cap.exec_load` は、封印ランタイム内部で **完全な PE32+ `.dll` / ELF64 `.so` イメージ＋`JOT-AOT/1` 証明書（`uses_cap_gate == 0`）＋FIPS 180-4 SHA-256（`.text` バイト列一致）＋呼出元が独立 `jothybrid` から取得した 64 バイト期待ダイジェスト（`code_sha256[32] || cert_digest[32]`）の一致** を必ず検証し、前後ガードページ付き **厳格 W^X（`RW → RX`、RWX 一切不可）**＋`0xCC` 余白充填＋`FlushInstructionCache`／ページ属性確認を通過した場合のみ不透明ハンドルを返す。
   - `cap.exec_call` は、`.jots` 側に生仮想アドレスを一切渡さず、記号的 `CallFrame`（スカラ／呼出元検証済み `region` スライス／世代付き `DynArena` スライス）を封印ランタイム内で境界・書込権限・非重複検証のうえ子 `KernelCtxExt` へ変換し、`lfence` → Win64 ABI 呼出 → `vzeroupper` で安全実行する。
2. **Generator ≠ Verifier のプロセス境界隔離**：
   - `jotrun` / `jotmorph` / 統合 `jot` は、生成器（`jotbuild`）と独立検証器（`jotverify`, `jothybrid`）を **`cap.proc_spawn` による別 OS プロセス** として起動する（シェル `/bin/sh`・`cmd.exe` は一切不使用）。
   - `jotmorph --demo` のバックグラウンド換装は、非同期子プロセス（`jotbuild` → `jothybrid`）＋非ブロッキング `cap.proc_wait(h, 0, ...)` で別 CPU コア上に完全隔離し、60 Hz フォアグラウンド波面ループを **0 ドロップフレーム・データ競合ゼロ** で維持する。
3. **Stage 1 核の無変更維持（ブートストラップ階層化）**：
   - `stage1/`（9 ファイル）は一切編集しない。`jotc2` が既存 7 ツール（`jotfmt`, `jotview`, `jotverify`, `jothybrid`, `jotbuild`, `jotc_ptx`, `jotc_arm64`）をビルドし、その純 `.jots` `jotbuild` が新規 3 ツール（`jotrun`, `jotmorph`, `jot`）をビルド・自己認証する完全脱 C++ チェーンを構成する。
4. **Removable Optimization by Construction**：
   - `L0 @axiom` はハードウェア非依存の純粋仕様のまま固定し、`jotmorph` は全バリアントで `axiom_digest`（`"JOT-AXIOM/1"`）一致を強制する。
5. **Dual-OS 警告ゼロ・クロス OS バイト完全一致**：
   - MSVC (`/W4 /WX`) および GCC 13 (`-Wall -Wextra -Werror`) で警告 0。
   - `jotbuild` 出力の `jotrun` / `jotmorph` / `jot` の `pe-exe` / `elf-exe` は Windows / Linux 間で SHA-256 バイト完全一致。

---

## 2. 最小 2 権限の仕様：`proc`（bit 16, ops `64..68`）＆ 封印 `exec`（bit 17, ops `69..71`）

### 2.1 Capability Bitmask ＆ 安全性制約

| Bit | 定数名 | トークン | 対象 op | デフォルト | 禁止条件 |
|---:|---|---|---|---|---|
| 16 | `kCapProc = 1u << 16` | `proc` | `64..68` | 拒否 | `proof.zero_alloc()`, `proof.wcet_cycles(...)`, `elf-kernel`（freestanding 排他）, `--sandbox` 焼込 `ExePolicy` 下 |
| 17 | `kCapExec = 1u << 17` | `exec` | `69..71` | 拒否 | `proof.zero_alloc()`, `proof.wcet_cycles(...)`, `elf-kernel`（freestanding 排他）, `--sandbox` 焼込 `ExePolicy` 下 |

- `kHostedCapsMask` を `0x31FFF`（bits `0..12`, `16`, `17`）、`kKnownCapsMask` を `0x3FFFF` へ拡張する。
- `kFreestandingCapsMask`（bits `13..15`：`serial`, `irq`, `mmio`）との排他制約を維持する。
- `kCapOpLast = 71` へ拡張し、ホスト op 判定を `cap_op_is_hosted(op) := (op >= 1 && op <= 54) || (op >= 64 && op <= 71)`、HAL op 判定を `cap_op_is_hal(op) := (op >= 55 && op <= 63)` とする。
- `src/jot_hybrid_verify.hpp` の `ir_io_ops_mask` は 128-bit 対（`uint64_t[2]`）へ拡張し、`1ull << op` の UB を排除する。
- スタンドアロンランタイム（`src/jot_aot_exe_runtime.hpp` および `tools/build/emit_exe.jots`）は `allowed_ops_hi`（ops `64..127`）を `ExePolicy` / 拡張ディスパッチテーブルへ追加する。**既存 `stage1/` と `proc`/`exec` を使わない既存ツールのバイナリレイアウト・SHA-256 は一切変化しない。**
- Windows `pe-exe` の `PE_IMPORTS_EXT`（30 imports）は変更せず、既存の遅延 `GetProcAddress(LoadLibraryA("kernel32.dll"), ...)` 経由で以下を解決する：
  - `proc`: `CreateProcessA`, `CreatePipe`, `SetHandleInformation`, `PeekNamedPipe`, `TerminateProcess`, `GetExitCodeProcess`
  - `exec`: `VirtualProtect`, `FlushInstructionCache`, `VirtualQuery`
- Linux `elf-exe` は外部ライブラリ 0 の生 syscall（`pipe2`=293, `fork`=57/`clone`=56, `dup2`=33, `execve`=59, `wait4`=61, `kill`=62, `poll`=7, `read`=0, `write`=1, `close`=3, `mmap`=9, `mprotect`=10, `munmap`=11）のみで実装する。

### 2.2 `proc` オペコード仕様（ops `64..68`）

すべてのハンドルは 16-bit 世代タグ付き不透明 ID `(gen << 16) | slot`（`kProcSlots = 16`、ABA 防止）。シェル起動は一切禁止。

| ID | 名前 | シグネチャ (`kCapOps::sig`) | 引数 ＆ 動作 |
|---:|---|---|---|
| 64 | `cap.proc_spawn` | `"RuRuRu"` | `(Exe, exe_len, ArgvPack, argv_len, EnvPack, env_len) -> proc_handle`。<br>`Exe` は実行ファイルパス（NUL 禁止）。`ArgvPack` は NUL 区切りの `argv[1..]`（末尾 NUL 任意、`argv[0]` は `Exe`）。`EnvPack` は `env_len == 0` なら親環境継承、`env_len > 0` なら NUL 区切り `K=V\0` のみを持つ独立環境（`env_len == 1 && EnvPack[0] == 0` で空環境）。匿名 stdin/stdout/stderr パイプを生成し非継承設定のうえ直接起動する。 |
| 65 | `cap.proc_io` | `"uuWuu"` | `(handle, stream_op, Buf, len, timeout_ms) -> u64`。<br>`Buf[0..len)` は常に境界検証される。`stream_op == 0`: 子 stdin へ `Buf[0..len)` 書込（転送バイト数返却）。`1`: 子 stdout から最大 `len` B 読取（最大 `timeout_ms` 待機、EOF は `0`＋`last_error == 0`、タイムアウトは `0`＋`last_error == kCapErrTimeout`）。`2`: 子 stderr から最大 `len` B 読取。`3`: 子 stdin をクローズ（EOF 送信、`len == 0`）。`4`: 読取準備ポーリング（`len == 0`、最大 `timeout_ms` 待機、ビットマスク `1=stdout_ready | 2=stderr_ready | 4=exited` を返却）。 |
| 66 | `cap.proc_wait` | `"uuP"` | `(handle, timeout_ms, OutStatus) -> 0 | kCapError`。<br>`OutStatus` は `u64[2]`（`[0] = exited (0/1)`, `[1] = exit_code`）。`timeout_ms == 0` は非ブロッキングポーリング。未終了タイムアウト時は `OutStatus[0] = 0` で `kCapError`（`last_error = kCapErrTimeout`）。 |
| 67 | `cap.proc_kill` | `"u"` | `(handle) -> 0 | kCapError`。子プロセスを強制終了（`TerminateProcess(h, 137)` / `SIGKILL`）し回収する。 |
| 68 | `cap.proc_close` | `"u"` | `(handle) -> 0 | kCapError`。生存中なら強制終了＋回収のうえ全パイプ・ハンドルを閉じ、スロット世代をインクリメントする（ゾンビ／孤児プロセス 0 保証）。 |

### 2.3 封印 `exec` オペコード仕様（ops `69..71`）

すべてのハンドルは 16-bit 世代タグ付き不透明 ID `(gen << 16) | slot`（`kExecSlots = 32`）。`.jots` 側へコード／データ仮想アドレスは一切返さない。

| ID | 名前 | シグネチャ (`kCapOps::sig`) | 引数 ＆ 動作 |
|---:|---|---|---|
| 69 | `cap.exec_load` | `"RuRu"` | `(ImageBuf, image_len, Expect64, expect_len) -> exec_handle`。<br>`expect_len != 64` は即拒否。`ImageBuf[0..image_len)` が完全な PE32+ `.dll` または ELF64 `.so` であり、`.text`（`1..524288 B`）と `JOT-AOT/1` 証明書（`.jotcert` / `.note.jot.cert`, `uses_cap_gate == 0`）を含むことを厳密検証。封印ランタイム内で `.text` の FIPS 180-4 SHA-256 を算出し、**`sha256(.text) == jotcert.sha256_code == Expect64[0..32)` かつ `jotcert.cert_digest == Expect64[32..64)`** を定数時間比較で検証。通過後、前後 `PROT_NONE`/`PAGE_NOACCESS` ガードページ付き領域へ `RW` 展開（余白 `0xCC`）→ **`RX`（`PAGE_EXECUTE_READ` / `PROT_READ|PROT_EXEC`）封印**（RWX 厳禁）→ `FlushInstructionCache`＋Windows `VirtualQuery == PAGE_EXECUTE_READ` 確認。`.rodata` があれば別ページへ `RO`（`PAGE_READONLY` / `PROT_READ`）マップ。 |
| 70 | `cap.exec_call` | `"uWu"` | `(handle, CallFrame, frame_bytes) -> 0 | kCapError`。<br>`CallFrame` は `region_mut<u64, N>`（`frame_bytes >= 512`, `64 * u64`）：<br>- `[0]` = `out_rax`（出力）、`[1]` = `out_xmm0` 下位 64-bit（出力）、`[2]` = `argc`（`0..12`）、`[3]` = `flags`（`0` 必須）。<br>- 各引数 `i ∈ [0, argc)` は `[4 + 4*i .. +3]` = `(kind, val, off_bytes, len_bytes)`：<br>  - `kind == 0`: スカラ（`val` をそのまま渡す、`off_bytes == 0, len_bytes == 0`）<br>  - `kind == 1` / `2`: 呼出元 `KernelCtx::region_bounds[val]` の読取専用 / 書込可能スライス（`off + len <= bytes`, `kind==2 => writable`）<br>  - `kind == 3` / `4`: 呼出元 `DynArena` ハンドル `val` の読取専用 / 書込可能スライス（世代検証＋`off + len <= arena.len`）<br>- 書込可能スライス（`kind ∈ {2, 4}`）が他の任意スライスと重なる場合は即拒否（`disjoint` 強制）。<br>- 子 `KernelCtxExt`（384 B：`rodata = const_pool = ro_base`, `arg[0..11]`, `region_bounds`）を安全構築し、`lfence` → Win64 ABI（`rcx=arg[0], rdx=arg[1], r8=arg[2], r9=&child_ctx`）呼出 → `vzeroupper` → `CallFrame[0..1]` へ書戻す。 |
| 71 | `cap.exec_free` | `"u"` | `(handle) -> 0 | kCapError`。`RX` ページ群および `RO` ページ群を解放（`VirtualFree` / `munmap`）し、スロット消去＋世代インクリメント。 |

---

## 3. 純 `.jots` ツール 3 本の仕様（すべて `jotbuild` でビルド・`jotverify` + `jothybrid` 認証）

### 3.1 `tools/jotrun.jots`（＋ `tools/run/*.jots`）— 純 `.jots` サンドボックス実行 ＆ `JOT-TRACE/1` 記録・再生
- **付与権限**：`@cap.grant(stdio, fs_read, fs_write, clock, args, env, alloc, random, proc, exec)`
- **対応 CLI オプション**（Stage 0 `jot run` と互換）：
  - `jotrun <file.jots> [--allow <csv>] [--sandbox <dir>] [--timeout-ms <N>] [--set NAME=VALUE]... [--file <relpath>] [--arg <val>]... [--env K=V]... [--env-pass NAME]... [--stdin-file <path>] [--max-io-mb <N>] [--max-io-ops <N>] [--max-alloc-mb <N>] [--max-parallel-threads <1..32>] [--ffi SLOT=NAME]... [--record <trace.jotlog>] [--json] [--no-cache] [--cache-dir <dir>] [--cache-max-bytes <N>] [--tools-dir <dir>]`
  - `jotrun --replay <trace.jotlog> [<file.jots>] [--json] [--tools-dir <dir>]`
- **実行パス（3 経路すべてゼロ C++）**：
  1. **純粋計算ユニット（`@cap.grant(none)`）**：`jotverify` → `jotbuild --format dll/elf-so` → `jothybrid --binary` → `cap.exec_load` → `DynArena` + `CallFrame` 構成（`--set` / `--file` 対応）→ `cap.exec_call` でネイティブ高速実行（`--record`/`--replay` 指定時は `JOT-TRACE/1` 出力／検証）。
  2. **スタンドアロン CLI 互換 Capability ユニット（固定長 `region_mut` 引数のみ、`--record`/`--replay`/`--set`/`--file`/`--ffi` 未指定）**：`@cap.grant` Subset 検証（違反時 exit `5`）・freestanding 拒否（exit `2`）→ `jotverify` → `jotbuild --format pe-exe/elf-exe`（`--sandbox` / `--net-loopback-only` / `--env-allow` / `--max-io-mb` / `--max-io-ops` / `--max-alloc-mb` / `--max-parallel-threads` / `--emit-map` を焼込）→ `jothybrid --binary` → `cap.proc_spawn` + ストリーミング `proc_io` + `cap.clock_ns()` 監視 `proc_wait`（期限超過で `cap.proc_kill` ＆ exit `7`）。
  3. **任意シグネチャ Capability ユニット（`cap_stdio_clock_report`, `cap_fs_*`, `cap_watchdog_*`, `--ffi` 等）および `--record` / `--replay` モード**：`jotverify` → `jotbuild` → `jothybrid --binary` で認証済み機械語を取得し、純 `.jots` 監視エミュレータ（`__jot_cap_gate` を直接フック）上で以下を実行：
     - `--record` / 通常監視：`--sandbox`（`..`/絶対パス/ドライブレター/NUL 拒否）・`--allow`・クォータ（`max_io_ops`/`max_io_bytes`）・`--timeout-ms` Watchdog（`cap.clock_ns()` 監視・超過時 `watchdog_flag = 1` → exit `7`）・組込 `--ffi`（`add_u64`/`fnv1a64`/`fill_u8`）を厳格適用して実 OS Capability を代行し、Stage 0 `src/jot_cap_io.hpp` と **バイナリ完全互換の `JOT-TRACE/1`**（`"JOT-TRACE/1\0"`, `merkle_root[32]`, `cli_args`, `watchdog_seq`, `watchdog_reason`, `hw_threads`, 各エントリ `(seq, op, args[6], ret, last_error_code, error, io_ops, io_bytes, writes[])`, フッタ `(result_gpr, result_xmm, stdout_sha[32], stderr_sha[32], watchdog_tripped, exit_code)`, 末尾 SHA-256[32]）を記録する。
     - `--replay`：**OS 副作用ゼロ**で `JOT-TRACE/1`（Stage 0 生成・`jotrun` 生成どちらでも可）を復号・SHA-256 検証・`merkle_root` 一致検証し、記録済み応答／書込／`watchdog_seq` を注入して再現、`result_gpr`/`result_xmm`/`stdout_sha`/`stderr_sha`/`watchdog_tripped`/`exit_code` のいずれかが乖離すれば exit **`8`** を返す。
- **終了コード**（Stage 0 互換）：`0` 成功、`1` 引数／記録ファイル不正、`2` 検証／ロード／freestanding／Merkle 不一致、`5` 権限拒否（`cap.policy_denied`）、`6` 能力実行エラー、`7` Watchdog 発動、`8` リプレイ乖離。

### 3.2 `tools/jotmorph.jots`（＋ `tools/morph/*.jots`）— 純 `.jots` 検証済み動的再構成エンジン ＆ ブラウザデモ
- **付与権限**：`@cap.grant(stdio, fs_read, fs_write, clock, args, env, alloc, net, random, proc, exec)`
- **対応 CLI オプション**（Stage 0 `jot morph` と互換）：
  - `jotmorph --bench [--json] [--kernels-dir <dir>] [--tools-dir <dir>]`
  - `jotmorph --demo [--port <0..65535>] [--duration-sec <N>] [--kernels-dir <dir>] [--tools-dir <dir>]`
- **3 ファミリ 8 カーネル（`kernels/morph/*.jots` 無変更）**：
  - `StreamFilter` (`filter`): `morph_filter_avx2_lut`（ベースライン）, `morph_filter_sparse`, `morph_filter_dense`
  - `CacheTriad` (`triad`): `morph_triad_temporal`（ベースライン）, `morph_triad_nt`
  - `RealTimeWave2D` (`wave2d`): `morph_wave2d_scalar`（ベースライン）, `morph_wave2d_avx2`, `morph_wave2d_avx2_u2`
- **換装パイプライン（100% 脱 C++・プロセス隔離）**：
  1. `tools/common/jotir.jots` + `lib/crypto.jots` で `"JOT-AXIOM/1"` タグ付き **`axiom_digest`** を計算し、ベースラインと完全一致を検証（不一致は `morph.axiom_mismatch` で即拒否）。
  2. `cap.proc_spawn` で `jotbuild`（`dll` / `elf-so` 出力）→ `jothybrid --binary --json` を独立プロセス実行し、VERIFIED ＋ `code_sha256` ＋ `cert_digest` を取得。
  3. 封印 `cap.exec_load(img, img_len, expect64, 64)` で厳格 W^X `RW→RX` マップし、`cap.exec_call` でネイティブ AVX2 実行＋ベースラインとのビット完全一致を検証。旧ハンドルは `cap.exec_free` で安全回収。
- **5 種ライブ妨害注入（全 5 種を実パイプラインへ投入して拒否確認）**：
  - `syscall`（`.text` へ `0F 05` 注入 → `jothybrid` `hazard.syscall` 拒否）
  - `nv_clobber`（非揮発レジスタ破壊 → `jothybrid` `abi.nonvolatile_reg` 拒否）
  - `wcet_blowup`（`RealTimeWave2D` WCET 予算超過 → `jotbuild`/`jothybrid` `wcet.budget_exceeded` 拒否）
  - `axiom_weaken`（`@axiom` 改変 → コンパイル前 `morph.axiom_mismatch` 拒否）
  - `cert_tamper`（`jothybrid` 通過後に `cert_digest[0] ^= 1` → 封印 `cap.exec_load` `morph.cert_invalid` 拒否）
- **`--demo` ゼロ CDN ブラウザダッシュボード**：
  - `127.0.0.1` 限定リッスン（`cap.net_tcp_listen` + `cap.net_local_port` で `--port 0` エフェメラルポート対応）、起動直後に `JOT MORPH DEMO LISTENING http://127.0.0.1:<port>/` を出力。
  - 厳格 `Host` / `Origin` ループバック検証、CSP ヘッダ、全 6 エンドポイント（`GET /`, `GET /api/state`, `GET /api/wave`, `POST /api/regime`, `POST /api/sabotage`, `POST /api/shutdown`）を `lib/http.jots` + `lib/json.jots` で提供。
  - 非同期 `cap.proc_spawn` + 非ブロッキング `cap.proc_wait(h, 0, ...)` + `cap.net_poll` により、60 Hz フォアグラウンド波面ステップを 0 ドロップフレームで継続しつつバックグラウンド換装・妨害検証をライブ完結する。

### 3.3 `tools/jot.jots` — 統合純 `.jots` `jot` CLI ドライバ
- **付与権限**：`@cap.grant(stdio, fs_read, args, env, proc)`
- **解決規則**：実行ファイル自身と同一ディレクトリ（または `JOT_TOOLS_DIR` / `--tools-dir <dir>`）の純 `.jots` ツールバイナリ群（`jotfmt`, `jotview`, `jotverify`, `jothybrid`, `jotbuild`, `jotc_arm64`, `jotc_ptx`, `jotrun`, `jotmorph`；Windows は `.exe`、Linux は拡張子なし）を `cap.proc_spawn` で起動し、stdout/stderr を `cap.proc_io(stream_op=4)` ポーリングでリアルタイム転送、終了コードを透過返却する。
- **対応サブコマンド**：
  - `jot fmt <file.jots> [opts]` → `jotfmt`
  - `jot view <file.jots> [opts]` → `jotview`
  - `jot verify <file.jots> [--only <fn>] [--arch x86_64|arm64|ptx] [--no-cache] [--cache-dir <d>] [--cache-max-bytes <n>] [--json]`
    - `--arch ptx` → `jotc_ptx --verify`
    - `--arch arm64` → `jotc_arm64 --verify`
    - `--only <fn>` → `jotverify --only <fn>`
    - 既定（x86-64 フル検証）→ `jotverify` → `jotbuild`（一時 `.dll`/`.so` または `pe-exe`/`elf-exe` または `elf-kernel` 出力）→ `jothybrid --binary`（100% 脱 C++ フル 3 段階ハイブリッド検証！）
  - `jot hybrid ...` → `jothybrid` へ直接転送
  - `jot build <file.jots> [opts]` → `--arch ptx` / `--format ptx` は `jotc_ptx`、`--arch arm64` は `jotc_arm64`、x86-64 全形式（`dll`/`elf-so`/`pe-exe`/`elf-exe`/`elf-kernel` 含む）は `jotbuild`
  - `jot run ...` → `jotrun`
  - `jot morph ...` → `jotmorph`
  - `jot --help` / `jot help` / `jot --version` / `jot version` → 使用法・純 `.jots` ツールチェーンバージョン出力

---

## 4. 実装ステップ計画 ＆ 検証ゲート

### Step 4.10C-1：ランタイム ＆ コンパイラ基盤（`proc` + 封印 `exec`）
- `src/jot_ir.hpp`, `src/jot_tcb.hpp`, `src/jot_hybrid_verify.hpp`, `src/jot_cap_io.hpp`, `src/jot_aot_exe_runtime.hpp`, `src/jot_cli.hpp`
- `tools/common/jotir.jots`, `tools/verify/*`, `tools/hybrid/*`, `tools/build/*`（`stage1/` は完全無変更）
- 確認：MSVC + GCC 13 警告 0、既存 56/56 スイート無劣化、プローブユニットで `cap.proc_*` + `cap.exec_*` の両 OS 動作と TCB 拒否を確認。

### Step 4.10C-2：純 `.jots` 3 ツール実装（`jotrun` / `jotmorph` / 統合 `jot`）
- `tools/jotrun.jots`（＋分割モジュール `tools/run/*.jots`）
- `tools/jotmorph.jots`（＋分割モジュール `tools/morph/*.jots`）
- `tools/jot.jots`
- 確認：`jotbuild`（`jotc2` ビルド）による全 3 ツールビルド・`jotverify` + `jothybrid` + Stage 0 `jot verify --no-cache` 全通過・Win/Linux `pe-exe`/`elf-exe` SHA-256 バイト完全一致。

### Step 4.10C-3：独立敵対的 QA（Suite 57 + `review_phase_4_10c`）＆ Dual-OS 最終ゲート
- GPT-6.3 Astra (`reasoningEffort: "high"`) が Suite 57 + `review_phase_4_10c` を作成：
  1. `proc` / 封印 `exec` セキュリティ境界（シェル非経由、`--sandbox` / `zero_alloc` / `wcet_cycles` / `elf-kernel` での拒否、未認証バイト／改ざん `.text`／改ざん `cert_digest`／`uses_cap_gate != 0`／OOB・非書込・重複スライス・解放済ハンドルの全拒否）。
  2. `jotrun` 全経路（純粋カーネルネイティブ実行、サンドボックス CLI 実行、権限拒否 exit `5`、Watchdog タイムアウト exit `7`、**双方向 `JOT-TRACE/1`**［Stage 0 `--record` → `jotrun --replay` および `jotrun --record` → Stage 0 `--replay`］、改ざん・乖離時 exit `8`）。
  3. `jotmorph`（`--bench --json` 3 ファミリ実測高速化＋ビット一致＋5/5 妨害拒否＋0 ドロップ、`--demo --port 0` 実 HTTP E2E 全 6 エンドポイント＋5 種 `/api/sabotage` ライブ拒否＋クリーン終了）。
  4. 統合純 `.jots` `jot` CLI E2E（`fmt` / `view` / `verify` / `hybrid` / `build`［`pe-exe`/`elf-exe`/`elf-kernel`/`arm64`/`ptx`］/ `run` / `morph --bench` — C++ ゼロ完走）。
- Dual-OS 57/57 スイート + `--review` 全通過 + Stage 1 3 段不動点＆Linux Peak RSS 無劣化確認 + `scripts/check_hygiene.ps1` PASS + push。
