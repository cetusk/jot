# Phase 4.8 Specification: Practical Standard Library (`lib/`) & Real-World Zero-Libc Applications

Phase 4.8 builds five production-grade, 100% pure-`.jots` `@import` standard library modules (`lib/crypto.jots`, `lib/deflate.jots`, `lib/png.jots`, `lib/http.jots`, `lib/kv.jots`, `lib/cli.jots`) and four standalone zero-libc applications (`examples/cli_zpack.jots`, `examples/app_aead_chat.jots`, `examples/app_kvdb.jots`, `examples/app_tty_tetris.jots`) — exercising the full Phase 4.6–4.7.5 stack (`@const` region passing, dominating-guard bounds, `req region.disjoint_all`, `*_at` zero-copy offset I/O, `cap.random_bytes`, `cap.fs_sync`/`fs_rename`/`fs_truncate`, `cap.net_poll`, `cap.tty_*`, `cap.last_error()`) with **zero compiler/TCB relaxations** and **100% Stage 0 / Stage 1 parity**.

**Core Invariant**: Zero compiler/TCB relaxations. Every library and every application MUST verify cleanly under BOTH Stage 0 (`JOT-CERT/6` + `JOT-HYBRID/8`) AND Stage 1 (`jotc2 --verify` / `JOT-S1-CERT/1`), compile cleanly with both Stage 0 and Stage 1 to static PIE Linux `elf-exe` and Windows `pe-exe`, and produce bit-identical results across both OSes and both compiler stages.

---

## Execution Structure

- **Phase 4.8A**: Pure-`.jots` Standard Library Suite (`lib/crypto.jots`, `lib/deflate.jots`, `lib/png.jots`, `lib/http.jots`, `lib/kv.jots`, `lib/cli.jots`) verified against RFC / external ground-truth oracles.
- **Phase 4.8B**: Four Production Zero-Libc Applications (`examples/cli_zpack.jots`, `examples/app_aead_chat.jots`, `examples/app_kvdb.jots`, `examples/app_tty_tetris.jots`) + live Dual-OS benchmarks (including head-to-head `cli_zpack` vs C `zlib`).
- **Phase 4.8 QA**: Independent QA, RFC/interop test vectors, crash-recovery & tamper tests in **Suite 51 + `review_phase_4_8`** (GPT-6.3 Astra) across both Windows MSVC and Linux GCC 13.

---

## Part A: Pure-`.jots` Standard Library Suite (`Phase 4.8A`)

All modules live under `lib/`, follow `skills/jot/SKILL.md` conventions, use Phase 4.7 ergonomics (`@const` read-only regions, dominating guards, `req region.disjoint_all`, `proof.stack_bound` sized cleanly for both Stage 0 and Stage 1), and have zero external C/libc dependencies.

### A1. `lib/crypto.jots` — Constant-Time Authenticated Cryptography
1. **Constant-time primitives** (no secret-dependent branches or memory indexing):
   - `crypto_ct_eq(A, B, %len) -> u64` (`1` if equal, `0` otherwise, scans all `%len` bytes unconditionally via XOR-accumulate).
   - `crypto_memzero(Buf, %len) -> void` (zeros `Buf[0..%len)`).
2. **SHA-256 (RFC 6234)**:
   - `crypto_sha256(Msg, %msg_len, Out32) -> void` (writes 32-byte digest into `Out32`).
   - Must match NIST/RFC 6234 test vectors (`""`, `"abc"`, 448-bit / 512-bit / multi-block inputs).
3. **HMAC-SHA256 (RFC 2104) & HKDF-SHA256 (RFC 5869)**:
   - `crypto_hmac_sha256(Key, %key_len, Msg, %msg_len, Out32) -> void` (handles keys `<= 64` and `> 64` bytes; verified against RFC 4231 Test Cases 1–7).
   - `crypto_hkdf_extract(Salt, %salt_len, Ikm, %ikm_len, Prk32) -> void`
   - `crypto_hkdf_expand(Prk32, Info, %info_len, Out, %out_len) -> u64` (verified against RFC 5869 Test Cases 1–3).
4. **ChaCha20 (RFC 8439) & Poly1305 (RFC 8439) & ChaCha20-Poly1305 AEAD**:
   - `crypto_chacha20_xor(Key32, Nonce12, %counter, In, Out, %len) -> void` (uses `bit.rol`, verified against RFC 8439 §2.3.2 & §2.4.2).
   - `crypto_poly1305(Key32, Msg, %msg_len, Tag16) -> void` (exact 130-bit arithmetic modulo $2^{130}-5$ using 64-bit limbs / `imul.hi_u64`, constant-time, verified against RFC 8439 §2.5.2).
   - `crypto_aead_encrypt(Key32, Nonce12, Aad, %aad_len, Plain, %plain_len, Cipher, Tag16) -> void`
   - `crypto_aead_decrypt(Key32, Nonce12, Aad, %aad_len, Cipher, %cipher_len, Tag16, Plain) -> u64` (`1` = authentic, `0` = authentication failed; uses `crypto_ct_eq` and calls `crypto_memzero(Plain, %cipher_len)` on authentication failure! Verified against RFC 8439 §2.8.2 & Appendix A.5).

### A2. `lib/deflate.jots` — RFC 1950/1951 Zlib/DEFLATE + CRC-32 / Adler-32
1. **Checksums**:
   - `deflate_crc32(Data, %len) -> u64` (IEEE 802.3 polynomial `0xEDB88320`, verified against `"123456789"` -> `0xCBF43926`).
   - `deflate_adler32(Data, %len) -> u64` (RFC 1950, verified against `"Wikipedia"` -> `0x11E60398`).
2. **DEFLATE & Zlib Compressor**:
   - `deflate_compress_raw(In, %in_len, Out, %out_cap, HashWork) -> u64` (RFC 1951 LZ77 hash-chain matcher + fixed Huffman / stored block fallback; returns compressed byte length or `UINT64_MAX` if `%out_cap` exceeded).
   - `zlib_compress(In, %in_len, Out, %out_cap, HashWork) -> u64` (RFC 1950 2-byte header + raw DEFLATE + 4-byte big-endian Adler-32; 100% readable by Python `zlib.decompress` and C `zlib`!).
3. **Full RFC 1951 DEFLATE & Zlib Decompressor**:
   - `deflate_decompress_raw(In, %in_len, Out, %out_cap, Work) -> u64` — supports **all three RFC 1951 block types** (BTYPE=00 stored, BTYPE=01 fixed Huffman, **BTYPE=10 dynamic Huffman**), bounds-checked against truncated/corrupted bitstreams and invalid distance/length codes (returns `UINT64_MAX` on malformed input or overflow).
   - `zlib_decompress(In, %in_len, Out, %out_cap, Work) -> u64` — validates zlib CMF/FLG header & FCHECK, decompresses, and verifies trailing Adler-32 checksum! Must decompress arbitrary streams produced by C `zlib` / Python `zlib.compress(level=0..9)`.

### A3. `lib/png.jots` — RFC 2083 PNG Encoder & Decoder
- Imports `lib/deflate.jots`.
- `png_encode_rgb24(Pixels, %width, %height, Out, %out_cap, Work) -> u64` (valid 8-byte PNG signature, IHDR, adaptive scanline filtering [None/Sub/Up] + `zlib_compress` IDAT, IEND, exact CRC-32 on every chunk).
- `png_decode_rgb24(PngBytes, %png_len, OutPixels, %out_cap, MetaOut, Work) -> u64` (validates signature, chunk CRCs, IHDR color type 2 [RGB24] / 8-bit depth, concatenates multi-IDAT chunks, `zlib_decompress`, unfilters all 5 PNG filter types None/Sub/Up/Average/Paeth, writes `MetaOut[0]=width, MetaOut[1]=height`, returns pixel byte count or `UINT64_MAX` on invalid/corrupted PNG).
- Must round-trip cleanly with Python `zlib`/PNG readers and browsers!

### A4. `lib/http.jots` — HTTP/1.1 Parser & Response Builder + Base64
- `http_parse_request(Buf, %len, MetaOut) -> u64` (parses method enum, path `(off, len)`, query `(off, len)`, `Content-Length`, `body_off`, `keep_alive` flag; rejects malformed headers/request-line cleanly without OOB).
- `http_find_header(Buf, %hdr_end, Name, %name_len, ValMetaOut) -> u64` (case-insensitive header name lookup).
- `http_write_response_head(Out, %out_cap, %status, ContentType, %ct_len, %body_len, %keep_alive) -> u64`.
- `http_base64_encode(In, %in_len, Out, %out_cap) -> u64` and `http_base64_decode(In, %in_len, Out, %out_cap) -> u64`.

### A5. `lib/kv.jots` — Crash-Safe WAL Binary Key-Value Engine
- Imports `lib/deflate.jots` (for CRC-32) and `lib/bytes.jots`.
- Binary WAL frame format (little-endian, self-validating):
  `[magic:u32 = 0x4A4B5631 "JKV1"][op:u8 (1=PUT, 2=DEL)][pad:u8][klen:u16][vlen:u32][crc32:u32][key bytes][val bytes]`
- Pure in-memory index + WAL codec functions:
  - `kv_encode_frame(Op, Key, %klen, Val, %vlen, Out, %out_cap) -> u64`
  - `kv_decode_frame(Buf, %off, %len, MetaOut) -> u64` (validates magic, bounds, and CRC-32 over header+key+val; distinguishes `0 = truncated/torn tail`, `>0 = valid frame size`, `UINT64_MAX = corrupt`).
  - `kv_index_init`, `kv_index_put`, `kv_index_del`, `kv_index_get`, `kv_index_count`, `kv_replay_wal(WalBuf, %wal_len, ...)` (replays all valid frames and returns exact `valid_end_offset` so caller can `cap.fs_truncate` any torn trailing write after a crash!).

### A6. `lib/cli.jots` — CLI Flag & Option Parsing Helpers
- Imports `lib/bytes.jots` and `lib/strconv.jots`.
- `cli_eq(Arg, %arg_len, Lit, %lit_len) -> u64`
- `cli_is_flag(Arg, %arg_len) -> u64`
- `cli_parse_u64(Arg, %arg_len, OutVal) -> u64` (strict full-string decimal u64 parser returning `1` on valid, `0` on invalid/overflow).
- `cli_starts_with(Arg, %arg_len, Prefix, %pre_len) -> u64`

---

## Part B: Four Production Zero-Libc Applications (`Phase 4.8B`)

All four applications live under `examples/`, use **zero libc / zero linker**, verify cleanly under BOTH Stage 0 (`JOT-CERT/6` + `JOT-HYBRID/8`) and Stage 1 (`jotc2 --verify`), build to both `pe-exe` and static PIE `elf-exe` with bit-identical cross-stage outputs, and include deterministic `--self-test` / CLI modes for automated Dual-OS QA:

1. **`examples/cli_zpack.jots`** (`@import "lib/deflate.jots"`, `"lib/png.jots"`, `"lib/cli.jots"`, `"lib/strconv.jots"`):
   - Modes:
     - `compress <in> <out>` / `decompress <in> <out>` (standard RFC 1950 `.zlib` streams, 100% interoperable with Python/C `zlib`!)
     - `png-gen <out.png> [W] [H]` (generates a real deterministic procedural RGB24 PNG image verifiable by any PNG viewer & `png_decode_rgb24`)
     - `png-check <in.png>` (decodes PNG, verifies CRCs/Adler-32, prints dimensions & pixel FNV/CRC digest)
     - `bench [bytes]` (compresses + decompresses deterministic mixed text/binary corpus and prints exact MB/s, ratio, and digest for direct comparison against C `zlib`!)
2. **`examples/app_aead_chat.jots`** (`@import "lib/crypto.jots"`, `"lib/cli.jots"`, `"lib/strconv.jots"`, `@cap.grant(stdio, net, random, clock, args)`):
   - Multi-client encrypted TCP relay server using **`cap.net_poll`** multiplexing, **`cap.random_bytes`** per-message 96-bit nonces + session salt, **`lib/crypto` HKDF-SHA256 + ChaCha20-Poly1305 AEAD**, **`cap.net_send_at`/`cap.net_recv_at`**, and **`cap.last_error()`**.
   - Modes:
     - `serve <port> <psk>` (live multi-client AEAD TCP relay server)
     - `self-test` (spins up a loopback listener + 2 concurrent clients inside one process via non-blocking `cap.net_poll`, performs authenticated encrypted round-trips across multiple clients, injects a 1-byte ciphertext tamper and verifies `crypto_aead_decrypt` rejects it with zeroized plaintext!).
3. **`examples/app_kvdb.jots`** (`@import "lib/kv.jots"`, `"lib/cli.jots"`, `"lib/strconv.jots"`, `@cap.grant(stdio, fs_read, fs_write, args)`):
   - Crash-safe ACID Key-Value DB CLI using **`cap.fs_open`/`fs_fd_read_at`/`fs_fd_write_at`/`fs_sync`/`fs_rename`/`fs_truncate`** and **`cap.last_error()`**.
   - Commands: `put <db> <key> <val>`, `get <db> <key>`, `del <db> <key>`, `compact <db>` (writes fresh compacted WAL to `<db>.tmp`, calls `cap.fs_sync`, then atomically `cap.fs_rename` over `<db>`!), `stats <db>`, and `crash-test <db>` (writes records, appends a simulated torn half-frame, recovers via `kv_replay_wal` + `cap.fs_truncate` + `cap.fs_sync`, verifies 100% intact keys and zero torn tail!).
4. **`examples/app_tty_tetris.jots`** (`@import "lib/prng.jots"`, `"lib/strconv.jots"`, `"lib/cli.jots"`, `@cap.grant(stdio, tty, clock, args)`):
   - Interactive Raw-TTY terminal Tetris using **`cap.tty_mode(1)` / `cap.tty_read_key` / `cap.tty_size` / `cap.tty_mode(0)`** + ANSI escape rendering + `cap.stdio_write_at` + `cap.clock_ns`.
   - Supports live interactive play (`a/d` or arrows, `w` rotate, `s` soft drop, `space` hard drop, `q` quit, cleanly restoring terminal mode on exit!) AND deterministic headless `--script <keys>` mode (reads scripted keystrokes via `tty_read_key` / arg, prints final ANSI board + deterministic score/line digest for automated Dual-OS QA!).

---

## Acceptance & Verification Gates

1. **Dual-OS Zero Warnings**: Windows MSVC (`/W4 /WX`, 0 warnings) & Linux GCC 13 (`-Wall -Wextra -Werror`, 0 warnings).
2. **Tests**: **51/51 suites** + **100% `--review`** PASS on both OSes (including Astra's new Suite 51 + `review_phase_4_8`).
3. **Full Dual-Stage Parity**: All 6 new `lib/` modules and all 4 new `examples/` applications verify cleanly under BOTH Stage 0 (`jot verify --no-cache`) AND Stage 1 (`jotc2 --verify`), and Stage 0 & Stage 1 executables produce bit-identical outputs on both OSes.
4. **RFC & Interop Verification**:
   - `lib/crypto.jots`: passes official RFC 6234 (SHA-256), RFC 4231 (HMAC-SHA256), RFC 5869 (HKDF), and RFC 8439 (ChaCha20, Poly1305, ChaCha20-Poly1305 AEAD) vectors.
   - `lib/deflate.jots` & `lib/png.jots`: round-trips seamlessly with Python/C `zlib` (levels 0..9 dynamic/fixed/stored Huffman) and standard PNG readers; head-to-head benchmark vs C `zlib` reported.
5. **Stage 1 Bootstrap & Peak RSS Preserved**: Cross-OS `SHA-256(jotc2) == SHA-256(jotc3)` match; Linux Peak RSS `fft_radix4_f32 <= 620 KiB` (budget 768), self-compile `<= 1,620 KiB` (budget 1,800).
6. **Hygiene**: `scripts/check_hygiene.ps1` PASS cleanly.
