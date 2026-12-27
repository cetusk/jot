// Phase 5.1: Merkle-Chunked FIPS 180-4 SHA-256 Vault (> 128 KiB up to 16 MiB)
// Uses jot_os_desk.wasm's formally verified SHA-256 (VAULT_SEAL / VAULT_VERIFY) per 128 KiB chunk
// plus a signed Merkle manifest root, while preserving 100% compatibility with v1 single-chunk vaults.
'use strict';

(() => {
  const enc = new TextEncoder();
  const CHUNK_BYTES = 131072; // 128 KiB (matches jot_os_desk.wasm vault scratch region)
  const MAX_VAULT_BYTES = 16 * 1024 * 1024; // 16 MiB workspace ceiling
  const VAULT_LS_KEY = 'jot_os_vault_v1';
  const VAULT_IDB_NAME = 'jot_os_vault_db';
  const VAULT_IDB_STORE = 'snapshots';

  function openVaultDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') { resolve(null); return; }
      const req = indexedDB.open(VAULT_IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(VAULT_IDB_STORE)) db.createObjectStore(VAULT_IDB_STORE);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function storagePutVault(record) {
    // Store small snapshots in localStorage too as an instant backup; large Merkle vaults live in IndexedDB.
    try {
      const ser = JSON.stringify(record);
      if (ser.length < 3500000) localStorage.setItem(VAULT_LS_KEY, ser);
      else localStorage.removeItem(VAULT_LS_KEY);
    } catch {}
    try {
      const db = await openVaultDb();
      if (!db) return;
      await new Promise((res, rej) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).put(record, 'latest');
        tx.oncomplete = () => res();
        tx.onerror = () => rej(tx.error);
      });
    } catch {}
  }

  async function storageGetVault() {
    try {
      const db = await openVaultDb();
      if (db) {
        const rec = await new Promise((res, rej) => {
          const tx = db.transaction(VAULT_IDB_STORE, 'readonly');
          const r = tx.objectStore(VAULT_IDB_STORE).get('latest');
          r.onsuccess = () => res(r.result || null);
          r.onerror = () => rej(r.error);
        });
        if (rec && rec.payload && rec.sha256) return rec;
      }
    } catch {}
    try {
      const raw = localStorage.getItem(VAULT_LS_KEY);
      if (!raw) return null;
      const rec = JSON.parse(raw);
      if (rec && rec.payload && rec.sha256) return rec;
    } catch {}
    return null;
  }

  async function storageClearVault() {
    try { localStorage.removeItem(VAULT_LS_KEY); } catch {}
    try {
      const db = await openVaultDb();
      if (!db) return;
      await new Promise((res, rej) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).delete('latest');
        tx.oncomplete = () => res();
        tx.onerror = () => rej(tx.error);
      });
    } catch {}
  }

  function sealChunk(dk, DCMD, slice) {
    const n = dk.writeVaultPayload(slice);
    dk.call(DCMD.VAULT_SEAL, n, 0, 0);
    return dk.readSha256Hex();
  }

  function verifyChunk(dk, DCMD, slice, expectedHex) {
    if (!dk.writeSha256Hex(expectedHex)) return false;
    const n = dk.writeVaultPayload(slice);
    return dk.call(DCMD.VAULT_VERIFY, n, 0, 0) === 1n;
  }

  function sealPayload(dk, DCMD, payloadStr) {
    const bytes = enc.encode(payloadStr);
    if (bytes.length > MAX_VAULT_BYTES) {
      return { ok: false, reason: 'too large (exceeds 16 MiB)' };
    }
    if (bytes.length <= CHUNK_BYTES) {
      const sha256 = sealChunk(dk, DCMD, bytes);
      return {
        ok: true,
        record: { version: 1, payload: payloadStr, sha256 },
        sha256,
        bytes: bytes.length,
        chunks: 1,
        merkle: false,
      };
    }
    const chunks = [];
    for (let off = 0; off < bytes.length; off += CHUNK_BYTES) {
      const slice = bytes.subarray(off, Math.min(bytes.length, off + CHUNK_BYTES));
      chunks.push(sealChunk(dk, DCMD, slice));
    }
    const manifestObj = {
      schema: 'jot.os.merkle/2',
      chunkSize: CHUNK_BYTES,
      totalBytes: bytes.length,
      chunks,
    };
    const manifestStr = JSON.stringify(manifestObj);
    const manifestBytes = enc.encode(manifestStr);
    if (manifestBytes.length > CHUNK_BYTES) {
      return { ok: false, reason: 'merkle manifest too large' };
    }
    const rootSha256 = sealChunk(dk, DCMD, manifestBytes);
    return {
      ok: true,
      record: { version: 2, payload: payloadStr, sha256: rootSha256, manifest: manifestStr },
      sha256: rootSha256,
      bytes: bytes.length,
      chunks: chunks.length,
      merkle: true,
    };
  }

  function verifyRecord(dk, DCMD, rec) {
    if (!rec || typeof rec.payload !== 'string' || typeof rec.sha256 !== 'string') {
      return { ok: false, reason: 'malformed' };
    }
    const bytes = enc.encode(rec.payload);
    if (rec.version === 2 || typeof rec.manifest === 'string') {
      if (typeof rec.manifest !== 'string') return { ok: false, reason: 'malformed' };
      const mBytes = enc.encode(rec.manifest);
      if (mBytes.length > CHUNK_BYTES) return { ok: false, reason: 'malformed' };
      if (!verifyChunk(dk, DCMD, mBytes, rec.sha256)) {
        return { ok: false, reason: 'tamper_rejected' };
      }
      let mObj;
      try { mObj = JSON.parse(rec.manifest); } catch { return { ok: false, reason: 'malformed' }; }
      if (!mObj || mObj.schema !== 'jot.os.merkle/2' || !Array.isArray(mObj.chunks)) {
        return { ok: false, reason: 'malformed' };
      }
      const cs = Number(mObj.chunkSize);
      if (!(cs > 0 && cs <= CHUNK_BYTES) || Number(mObj.totalBytes) !== bytes.length) {
        return { ok: false, reason: 'tamper_rejected' };
      }
      const expectedCount = Math.max(1, Math.ceil(bytes.length / cs));
      if (mObj.chunks.length !== expectedCount) {
        return { ok: false, reason: 'tamper_rejected' };
      }
      for (let i = 0; i < expectedCount; i++) {
        const start = i * cs;
        const slice = bytes.subarray(start, Math.min(bytes.length, start + cs));
        if (!verifyChunk(dk, DCMD, slice, mObj.chunks[i])) {
          return { ok: false, reason: 'tamper_rejected', badChunk: i };
        }
      }
      return { ok: true, bytes: bytes.length, chunks: expectedCount, merkle: true };
    }
    if (bytes.length > CHUNK_BYTES) return { ok: false, reason: 'malformed' };
    if (!verifyChunk(dk, DCMD, bytes, rec.sha256)) {
      return { ok: false, reason: 'tamper_rejected' };
    }
    return { ok: true, bytes: bytes.length, chunks: 1, merkle: false };
  }

  function tamperAudit(dk, DCMD, DW, rec) {
    const bytes = enc.encode(rec.payload).slice();
    const before = dk.num(DW.vaultBad);
    if (rec.version === 2 && typeof rec.manifest === 'string') {
      let mObj;
      try { mObj = JSON.parse(rec.manifest); } catch { return { rejected: false, vaultBad: before }; }
      const cs = Number(mObj.chunkSize) || CHUNK_BYTES;
      const midIdx = Math.floor(mObj.chunks.length / 2);
      const start = midIdx * cs;
      const slice = bytes.subarray(start, Math.min(bytes.length, start + cs)).slice();
      if (slice.length > 0) slice[Math.floor(slice.length / 2)] ^= 1;
      const ok = verifyChunk(dk, DCMD, slice, mObj.chunks[midIdx]);
      const after = dk.num(DW.vaultBad);
      return { rejected: !ok && after > before, vaultBad: after, merkle: true, chunk: midIdx };
    }
    if (bytes.length > 0) bytes[Math.floor(bytes.length / 2)] ^= 1;
    const ok = verifyChunk(dk, DCMD, bytes, rec.sha256);
    const after = dk.num(DW.vaultBad);
    return { rejected: !ok && after > before, vaultBad: after, merkle: false };
  }

  window.jotOsVault = {
    CHUNK_BYTES,
    MAX_VAULT_BYTES,
    storagePutVault,
    storageGetVault,
    storageClearVault,
    sealPayload,
    verifyRecord,
    tamperAudit,
  };
})();
