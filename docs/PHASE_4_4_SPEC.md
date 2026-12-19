# Phase 4.4 実装仕様書：実用 OS I/O・動的アリーナ・マルチコア並列・封印 Outbound FFI・ネットワーク ＆ 実アプリ実証

**ステータス**：仕様確定（v1.0）
**前提**：Phase 4.3 完了（44/44 スイート・1,249/1,249 レビュー検査・Windows MSVC & WSL GCC 13.3 警告 0・Stage 1 完全パリティ＆不動点・`lib/` 5 ライブラリ・Colab 実測完了）。
**目的**：単体アーキ（x86-64）上で、**「純粋 `.jots` だけで実用的なアプリケーション（大規模ファイルストリーミング CLI・マルチコア並列計算アプリ・HTTP/JSON ネットワークサーバ・外部 C ライブラリ連携アプリ）を、ゼロトラスト Minimal TCB の安全性を一切妥協せずに構築できる」** 実用言語としての完成を達成する。

---

## 0. 不変条件（絶対に壊さないもの）

1. **既存テスト・バイナリ完全後方互換**：Suites 1〜44 および既存 1,249 レビュー検査、既存 Stage 1 不動点バイナリ・既存 AOT 成果物を一切壊さない。新 Capability（`env`, `alloc`, `net`, `parallel`, `ffi`）や新命令を使わない既存ユニットの `pe-exe`/`elf-exe` 出力は従来どおりコンパクト・決定論的であること。
2. **Minimal TCB ゼロトラスト原則の厳守**：
   - 検証済み本体コードは引き続き `no_syscall`・`no_indirect_branch`・`wx_cfi`・全バッファ境界証明を厳守する。
   - すべての新 OS 操作・動的メモリ・並列起動・ネットワーク・外部 FFI は **封印された `__jot_cap_gate` + `__jot_cap_dispatch`**（またはコンパイル時生成の読み取り専用ディスパッチテーブル）のみを経由し、検証済み本体へ生 OS ハンドル・生ヒープポインタ・生関数ポインタを一切漏洩させない。
   - すべての失敗は例外送出やクラッシュではなく決定論的に `UINT64_MAX`（`kCapFailure`）を返し、`CapTelemetry::last_error` に記録する。
3. **Stage 1 不動点＆省メモリ維持**：`jot0 → jotc1 → jotc2 → jotc3` で `SHA-256(jotc2) == SHA-256(jotc3)`（Windows / Linux クロス OS バイト完全一致）、Linux Peak RSS 単体 `<= 768 KiB`・自己コンパイル `<= 1,800 KiB`（目標 `<= 1,600 KiB`）を維持。
4. **Dual-OS 警告ゼロ**：Windows MSVC (`/W4 /WX`)・WSL GCC 13.3 (`-Wall -Wextra -Werror`) ともに警告 0。

---

## 1. Capability ビット・ゲート操作 ID 体系の拡張

既存の Capability ビット（`1..32`）および操作 ID（`1..8`）は **完全固定・無変更** とし、以下を新規追加する：

### 1.1 Capability ビット（`src/jot_ir.hpp` / `src/jot_cap_io.hpp`）
- 既存：`kCapStdio=1`, `kCapFsRead=2`, `kCapFsWrite=4`, `kCapClock=8`, `kCapArgs=16`, `kCapWatchdog=32`
- 新規：
  - `kCapEnv      = 64`   (`@cap.grant(env)`)：環境変数読み取り
  - `kCapAlloc    = 128`  (`@cap.grant(alloc)`)：ハンドルベース動的アリーナ
  - `kCapNet      = 256`  (`@cap.grant(net)`)：TCP/UDP ソケット
  - `kCapParallel = 512`  (`@cap.grant(parallel)`)：決定論的マルチコア並列実行
  - `kCapFfi      = 1024` (`@cap.grant(ffi)`)：許可リスト制・封印 Outbound C-FFI

### 1.2 ゲート引数枠の拡張
- `KernelCtx::cap_args` を 4 枠 → **6 枠**（`uint64_t cap_args[6]`、あるいは既存 `KernelCtx` 320 B オフセット互換のため `cap_args[0..3]` は従来位置そのまま、追加 2 枠は拡張領域または `KernelCtx` の未使用パディング／`KernelCtxExt` に配置して既存オフセット検証テストと 100% 互換維持！）。

---

## 2. 実用 OS I/O ＆ システム Capability（Phase 4.4A）

### 2.1 `stderr`・環境変数・`sleep`
- **`cap.stderr_write(Buf, len) -> u64`**（要 `stdio`）：fd `2` / `STD_ERROR_HANDLE (-12)` へ書き込み。`CapPolicy::capture_stdio` 時は `CapTelemetry::stderr_captured` へ収集。
- **`cap.env_get(Name, name_len, Out, out_cap) -> u64`**（要 `env`）：環境変数値を `Out` へコピーし書き込んだバイト長を返す（未定義・NUL 含む名前・バッファ不足時は `UINT64_MAX`）。`jot run` では `CapPolicy::env_allowlist` / `env_overrides` でサンドボックス制御。
- **`cap.sleep_ns(ns: u64) -> u64`**（要 `clock`）：指定ナノ秒スリープ（`0` 返却）。単発呼び出しは上限 `60s`（`60_000_000_000 ns`）に丸め、`jot run` の `SupervisoryWatchdog` 期限超過・キャンセルを最大 5 ms 粒度で監視して即中断（タイムアウト時は `UINT64_MAX`）。

### 2.2 ストリーミングファイル記述子 I/O ＆ ファイルシステム操作
プロセス内に最大 **64 本**の封印 FD テーブル（ハンドル `1..64`、終了時に未クローズ分を自動クローズ）を保持する：
- **`cap.fs_open(Path, path_len, flags: u64) -> u64`**：
  - `flags` ビット：`bit 0 = READ`（要 `fs_read`）、`bit 1 = WRITE`（要 `fs_write`）、`bit 2 = CREATE`（要 `fs_write`）、`bit 3 = TRUNC`（要 `fs_write`）、`bit 4 = APPEND`（要 `fs_write`）。
  - 権限不足・未知ビット・ハンドル枯渇・サンドボックス違反時は `UINT64_MAX`。
- **`cap.fs_fd_read(fd: u64, Out, out_cap: u64) -> u64`**（要 `fs_read`）：現在位置から最大 `out_cap` バイト読み込み（EOF は `0`、エラー/不正 FD/書き込み専用 FD は `UINT64_MAX`）。
- **`cap.fs_fd_write(fd: u64, Buf, len: u64) -> u64`**（要 `fs_write`）：現在位置（または APPEND 時は末尾）へ書き込み。
- **`cap.fs_seek(fd: u64, offset: i64, whence: u64) -> u64`**（要 `fs_read` または `fs_write`）：`whence`: `0=SEEK_SET`, `1=SEEK_CUR`, `2=SEEK_END`。新しい絶対オフセットを返す（負オフセット・不正 `whence` は `UINT64_MAX`）。
- **`cap.fs_close(fd: u64) -> u64`**：FD をクローズしスロット解放（二重クローズ・不正 FD は `UINT64_MAX`）。
- **`cap.fs_stat(Path, path_len, OutMeta: region_mut<u64, 4>) -> u64`**（要 `fs_read`）：`OutMeta[0]=file_size`, `[1]=kind (0=file, 1=dir, 2=other)`, `[2]=mtime_ns`, `[3]=mode_bits` を書き込み `0` を返す。
- **`cap.fs_mkdir(Path, path_len) -> u64`** / **`cap.fs_remove(Path, path_len) -> u64`**（要 `fs_write`）：ディレクトリ作成・ファイル/空ディレクトリ削除（成功 `0`）。
- **`cap.fs_readdir(Path, path_len, Out: region_mut<u8, M>, out_cap: u64) -> u64`**（要 `fs_read`）：ディレクトリ内のファイル名（`.`/`..` 除外）を `\n` 区切り・辞書順ソートで `Out` に書き込みバイト長を返す。

### 2.3 CLI クォータ設定と `jot run` 実用改善
- `jot build --format pe-exe|elf-exe` に `--max-io-mb <MB>`（`0` で無制限 `UINT64_MAX`、デフォルトは後方互換の `256`）および `--max-io-ops <N>`（`0` で無制限、デフォルト `65536`）を追加。
- `jot run` に `--stdin-file <path>`・`--max-io-mb <MB>`・`--env <K=V>`・`--arg <val>`（複数指定可）を追加し、実用 CLI ユニットをそのまま `jot run` でも対話・パイプテスト可能にする。

---

## 3. ハンドルベース検証済み動的アリーナ（`@cap.grant(alloc)`、Phase 4.4A）

生ポインタを `.jots` に露出させず、任意サイズ（最大 `4 GiB`/アリーナ、最大 `64` 同時アリーナ）の動的メモリを確保・拡張・解放する：
- **`cap.arena_create(init_bytes: u64, max_bytes: u64) -> u64`**：`0 < init_bytes <= max_bytes <= 4 GiB` でゼロ初期化済みアリーナを確保しハンドル `1..64` を返す（バックエンドは `ScopedVaArena` / OS `VirtualAlloc`/`mmap` + ガードページ）。
- **`cap.arena_grow(handle: u64, new_bytes: u64) -> u64`**：`new_bytes <= max_bytes` の範囲でゼロ初期化拡張（縮小時は現在長維持またはエラー：仕様上 `new_bytes < cur_bytes` は現状維持で `cur_bytes` 返却、超過は `UINT64_MAX`）。
- **`cap.arena_len(handle: u64) -> u64`**：現在の確定バイト長を返す。
- **`cap.arena_read(handle: u64, byte_off: u64, Out, len: u64) -> u64`**：`byte_off + len <= cur_bytes`（オーバーフロー検査込み）かつ `Out` 境界内のときコピーし `len` を返す。
- **`cap.arena_write(handle: u64, byte_off: u64, In, len: u64) -> u64`**：`byte_off + len <= cur_bytes`（または `byte_off + len <= max_bytes` のとき自動拡張は行わず明示 `arena_grow` 必須として予測可能性を担保！）のとき書き込み `len` を返す。
- **`cap.arena_free(handle: u64) -> u64`**：即時解放。解放済みハンドルの再利用・二重解放は確実に `UINT64_MAX`（UAF・二重解放ゼロ）。プロセス終了時に未解放アリーナを自動解放。
- **クォータ保護**：`CapPolicy::max_alloc_bytes`（`jot run` デフォルト `64 MiB`、スタンドアロン exe デフォルト `512 MiB`、`--max-alloc-mb` で設定可）。

---

## 4. ネットワーキング（`@cap.grant(net)`、Phase 4.4A）

ハンドルテーブル（最大 `64` ソケット、ハンドル `1..64`、終了時自動クローズ）経由で TCP/UDP 通信を提供する：
- アドレス表現：`ip_u32: u64` はホスト語順 IPv4（例：`127.0.0.1` = `0x7F000001` = `2130706433`、`0.0.0.0` = `0`）、`port: u64` は `0..65535`（`0` は OS エフェメラルポート割当）。
- **サンドボックス既定値**：`CapPolicy::net_loopback_only = true`（`jot run` ではデフォルトで `127.0.0.1` のみ許可し、外部 IP 接続・`0.0.0.0` バインドを `cap.sandbox_denied` で拒否）。スタンドアロン `pe-exe`/`elf-exe` は実 OS ソケット（Linux は生 `syscall` `socket/bind/listen/accept/connect/sendto/recvfrom/poll/getsockname/setsockopt/close`、Windows は `kCapNet` 付与時のみ `ws2_32.dll` 動的ロード）で動作。
- 操作一覧：
  - **`cap.net_tcp_listen(ip_u32: u64, port: u64) -> u64`**（`SO_REUSEADDR` 付き、リスンソケットハンドル返却）
  - **`cap.net_local_port(sock: u64) -> u64`**（`getsockname` で実バインドポート `1..65535` を取得）
  - **`cap.net_tcp_accept(listen_sock: u64, timeout_ms: u64) -> u64`**（`poll`/`select` タイムアウト付き、タイムアウト時は `0`、接続受理時はクライアントハンドル `1..64`、エラー時は `UINT64_MAX`）
  - **`cap.net_tcp_connect(ip_u32: u64, port: u64, timeout_ms: u64) -> u64`**
  - **`cap.net_send(sock: u64, Buf, len: u64) -> u64`**
  - **`cap.net_recv(sock: u64, Out, out_cap: u64, timeout_ms: u64) -> u64`**（EOF `0`、タイムアウト `UINT64_MAX - 1` または別コード：仕様明確化のため **`cap.net_recv` は EOF=`0`、タイムアウト=`UINT64_MAX - 1` (`0xFFFFFFFFFFFFFFFE`)、実エラー=`UINT64_MAX`** と定義し、タイムアウトと切断を明確に区別！）
  - **`cap.net_close(sock: u64) -> u64`**
  - **`cap.net_udp_bind(ip_u32: u64, port: u64) -> u64`**
  - **`cap.net_udp_send_to(sock: u64, ip_u32: u64, port: u64, Buf, len: u64) -> u64`**
  - **`cap.net_udp_recv_from(sock: u64, Out, out_cap: u64, PeerOut: region_mut<u64, 2>, timeout_ms: u64) -> u64`**（`PeerOut[0]=src_ip_u32`, `PeerOut[1]=src_port`）

---

## 5. 許可リスト制・封印 Outbound C-FFI ゲート（`@cap.grant(ffi)`、Phase 4.4A）

検証済み本体に `call r` や任意アドレス分岐を一切許さず、外部 C/OS ライブラリを安全に呼び出す仕組み：
- **`@extern ffi_slot(slot_id: u64, name: "symbol_name")`（または `cap.ffi_call(slot_id, a0, a1, a2, a3) -> u64`）**：
  - 構文は最小かつ曖昧さゼロの `cap.ffi_call(slot_id, a0, a1, a2, a3) -> u64`（`slot_id` は定数または `u64` スロット番号 `0..63`、`a0..a3` は `u64` スカラまたは `region` ポインタ）。
  - すべての `region` ポインタ引数はコンパイラ＆ディスパッチャが `KernelCtx::region_bounds` に対して静的・動的に境界検証し、ホスト側 `CapPolicy::ffi_table[slot_id]` に登録された関数ポインタ＆シグネチャ（各引数の種別：`Scalar` / `ReadBuf(len_arg_idx)` / `WriteBuf(len_arg_idx)`）と一致した場合のみ封印ゲート経由で呼び出す！
  - 未登録スロット・境界外・読み取り専用領域への書き込み指定はすべて `cap.ffi_denied` / `cap.buffer_bounds` で `UINT64_MAX` を返す。
  - スタンドアロン `pe-exe` / `elf-exe` では `--ffi-allow` で指定されない限り `ffi` スロットは空（全呼び出し拒否）とし、未許可の外部ライブラリロードを構造的に不可能にする。C++ 組み込みホスト（`jot run` / `ffi_call_wave_supervised`）からは任意の C 関数（例：`zlib`・`sqlite3`・`SDL`・カスタム C コールバック）を `CapPolicy::ffi_table` に登録して安全に呼び出せる！

---

## 6. 言語内・決定論的マルチコア並列ディスパッチ（`@cap.grant(parallel)`、Phase 4.4B）

`.jots` プログラム自身からマルチコア並列処理を起動し、データ競合ゼロかつ決定論的に結果を回収する：
- **構文**：
  ```
  %status:u64 = cap.parallel_for(worker_fn, count, threads, SharedIn, MutOut, extra)
  ```
  - `worker_fn`：同一 `@module` 内の純粋 `@cap.grant(none)` な `@fn` 名。シグネチャは厳密に：
    `@fn worker(begin:u64, end:u64, In:region<T1, N1>, Out:region_mut<T2, N2>, extra:u64) -> u64`
  - コンパイラは `worker_fn` のエントリアドレスを `.rodata` の読み取り専用ディスパッチテーブル（`kParallelTable`）へ静的に配置し、ゲートには `worker_id` のみを渡す（本体コードに間接分岐なし！）。
  - 静的検査：`worker_fn` が純粋（Capability 呼び出しなし）・`SharedIn` と `MutOut` が `region.disjoint`（別リージョン）・`threads` は `0` で自動（最大 `min(hw_threads, 32)`）または `1..32` にクランプ。
  - 実行時セマンティクス：`[0, count)` を `T` 個の互いに素な区間 `[b_k, e_k)` に決定論的分割（`b_k = (count * k) / T`, `e_k = (count * (k+1)) / T`）し、各ワーカーを並列実行して全完了を待機、各ワーカー返り値の決定論的総和（`sum_{k=0..T-1} ret_k`）を返す！
  - **実行環境**：
    - `jot run` / 組み込みホスト：`std::thread` プールで Windows / Linux 両方並列実行。
    - スタンドアロン Windows `pe-exe`：`kernel32.dll` の `CreateThread` + `WaitForMultipleObjects` + `CloseHandle`（`kCapParallel` 付与時のみ IAT 追加）。
    - スタンドアロン Linux `elf-exe`：生 `clone` (`CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD`) + `futex`（ゼロ libc・ゼロ `libpthread`！）。

---

## 7. 純粋 `.jots` 実用ライブラリ追加 ＆ 3 本の実用アプリ実証

### 7.1 新規純粋 `.jots` ライブラリ（`lib/`）
1. **`lib/dynvec.jots`**（`@import "lib/dynvec.jots"`）：`cap.arena_*` 上に構築された動的伸縮バイト／`u64`／`f64` ベクタ操作群（`dyn_push_bytes`, `dyn_push_u64`, `dyn_push_f64`, `dyn_get_u64`, `dyn_get_f64`）。
2. **`lib/json.jots`**（`@import "lib/json.jots"`）：RFC-8259 準拠 JSON バリデータ・キー検索・数値/文字列/配列要素抽出（`json_validate`, `json_find_key`, `json_extract_string`, `json_parse_f64_array` — `lib/strconv.jots` と連携）。

### 7.2 3 本の実用アプリ実証（すべて Stage 0 と Stage 1 両方でビルド＆実機実行一致！）
1. **`examples/cli_stream_log_analyzer.jots`**（Phase 4.4A）
   - `@cap.grant(args, fs_read, fs_write, stdio, env, alloc)` + `@import "lib/json.jots"` + `lib/strconv.jots` + `lib/dynvec.jots`
   - 固定 4 KiB 読み込みチャンクで **100 KiB 超の NDJSON ログファイル** をストリーミング読み込みし、JSON レコードの `"latency_ms"` を動的アリーナへ蓄積、`fs_stat`・`env_get`・`stderr_write`・`fs_open(WRITE|CREATE|TRUNC)` で集計レポートを出力。
2. **`examples/cli_http_json_server.jots`**（Phase 4.4A）
   - `@cap.grant(args, net, stdio, clock, alloc)` + `@import "lib/json.jots"` + `lib/strconv.jots` + `lib/math.jots` + `lib/sort.jots`
   - ゼロ libc の純粋 `.jots` **HTTP/1.1 + JSON サーバ**：`127.0.0.1:0`（エフェメラルポート）で起動し、ポート番号を stdout に通知、`GET /health` → `200 OK {"status":"ok"}`、`POST /stats`（JSON 配列入力）→ `200 OK {"count":...,"mean":...,"median":...}`、`POST /shutdown` → 正常終了コード `0`！Windows・Linux 両環境で実 TCP 通信テスト。
3. **`examples/cli_parallel_mc.jots`**（Phase 4.4B）
   - `@cap.grant(args, parallel, stdio, clock)` + `@import "lib/math.jots"` + `lib/prng.jots` + `lib/strconv.jots`
   - `cap.parallel_for` を使い、決定論的マルチコア並列でモンテカルロ積分 / マンデルブロ集合面積計算を実行（1 スレッド vs 4/8 スレッドで **ビット完全一致の結果** と明確なマルチコア高速化を Windows・Linux・Colab で実証！）。

---

## 8. Stage 1 (`stage1/jotc`) パリティ ＆ 品質ゲート（Phase 4.4B + Suite 45）

1. **Stage 1 パリティ**：Phase 4.4 の全 Capability（`env`, `alloc`, `net`, `parallel`, `ffi`）と新ゲート操作（`fs_open`/`fd_read`/`fd_write`/`seek`/`close`/`stat`/`mkdir`/`readdir`、`stderr_write`、`env_get`、`sleep_ns`、`arena_*`、`net_*`、`ffi_call`、`parallel_for`）を Stage 1 (`stage1/jotc`) および `JOT-S1-CERT/1` へ完全統合し、上記 3 本の実用アプリを Stage 1 `jotc2` 単体でもビルド・自己認証・実行一致させる。
2. **Stage 1 不動点＆Peak RSS**：`SHA-256(jotc2) == SHA-256(jotc3)`（クロス OS 一致）、Linux Peak RSS 単体 `<= 768 KiB`・自己コンパイル `<= 1,800 KiB`。
3. **Dual-OS ゲート**：Windows MSVC (`/W4 /WX`, 0 警告) & WSL GCC 13.3 (`-Wall -Wextra -Werror`, 0 警告) で既存 44 スイート＋新規 **Suite 45**（GPT-6.3 Astra 独立クロスレビュー）全通過。
4. **Colab 実測**：`cli_stream_log_analyzer`・`cli_http_json_server`（実ループバック HTTP スループット/レイテンシ vs Python `http.server`）・`cli_parallel_mc`（1T vs 2T/4T 並列スケール）・Stage 1 Peak RSS を `scripts/safe_colab.sh` で計測・記録。
