// Phase 4.15A: Unified Intelligent jot OS Desktop Shell
// Runs 4 concurrent zero-trust verified Wasm app windows scheduled by pure-.jots jot_os_desk.wasm
// (sharing bare-metal kernels/os_sched_ipc.jots + lib/crypto.jots SHA-256), with revocable
// Capability IPC, SHA-256-sealed Persistent Memory Vault, and live System 1 <-> System 2 AI optimization.
'use strict';

(() => {
  const $ = id => typeof document !== 'undefined' ? document.getElementById(id) : null;
  const enc = new TextEncoder(), dec = new TextDecoder();

  const DCMD = {
    NOOP: 0, BOOT: 1, SLOT_SET: 2, TICK: 3, IPC_GRANT: 4, IPC_SEND: 5,
    IPC_REVOKE: 6, IPC_FORGE: 7, VAULT_SEAL: 8, VAULT_VERIFY: 9, ESC_CLEAR: 10,
  };
  const DW = {
    digest: 0, booted: 1, ticks: 2, switches: 3, activeSlots: 4, focused: 5,
    totalExecUs: 6, frameBudget: 7, ipcDelivered: 10, ipcRevoked: 11, ipcRefused: 12, pmmInUse: 13,
    logLines: 20, escActive: 30, escSlot: 31, escCount: 32, sys2Swaps: 33,
    vaultHash64: 40, vaultSeals: 41, vaultOk: 42, vaultBad: 43,
    slotBase: 64, slotStride: 16,
    ipcBase: 160, ipcStride: 8,
    telemetry: 256,
  };
  const BUILTIN_APPS = [
    { id: 'breakout', label: 'Breakout (Arcade)', path: 'apps/app_os_breakout.jots' },
    { id: 'synth', label: 'Wave Synth (Audio)', path: 'apps/app_os_synth.jots' },
    { id: 'calc', label: 'Calculator', path: 'apps/app_os_calc.jots' },
  ];
  const REGIME_NAMES = ['Balanced', 'IPC Burst', 'Reject Storm', 'Sparse Stream', 'Dense Burst', 'Sched Storm'];
  const VAULT_LS_KEY = 'jot_os_vault_v1';
  const VAULT_IDB_NAME = 'jot_os_vault_db';
  const VAULT_IDB_STORE = 'snapshots';

  let dk = null;          // jot_os_desk.wasm controller
  let askFn = null;       // worker RPC
  let initialized = false;
  let deskActive = false;
  let focusedSlot = 0;
  let audioOn = false;
  let audioCtx = null;
  let audioNextTime = 0;
  let keysMask = 0n;
  let rafId = 0;
  let lastFrameMs = 0;
  let deskFps = 0, deskFrames = 0, deskFpsSince = 0;
  let deskDropped = 0;
  let sys1Timer = null;
  let lastLogCount = 0;
  let lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
  let appLibrary = new Map(); // id -> { id, label, unit, source, abiVer, certDigest, wcet, builtin }
  let builtinSourceCache = new Map();

  const slots = [0, 1, 2, 3].map(idx => ({
    idx,
    state: 0,        // 0=empty, 1=running, 2=paused
    prio: 3 - idx,
    budgetUs: 4000,
    appId: '',
    unit: '',
    label: 'Empty Window',
    source: '',
    abiVer: 2,
    w: 256, h: 256,
    mod: null,
    inst: null,
    fn: null,
    stPtr: 0, fbPtr: 0, auPtr: 0,
    fbU8: null, stU8: null, auI32: null,
    img: null, ctx: null,
    tick: 0n,
    execUs: 0,
    wcet: 0,
    certDigest: '',
    lastRet: 0n,
    paramA: 96n,
    paramB: 128n,
    mouse: { x: 128, y: 128, down: 0 },
    loading: false,
  }));

  const ipcRoutes = [
    { ep: 0, active: false, src: 0, dst: 1, token: 0n, lastVal: 0n, count: 0 },
    { ep: 1, active: false, src: 2, dst: 3, token: 0n, lastVal: 0n, count: 0 },
  ];

  // ---- Pure-.jots jot_os_desk.wasm attachment ------------------------------------------------------------------
  function attachDeskKernel(inst) {
    const x = inst.exports;
    const ptr = n => x['region.' + n].value;
    const deskV = new BigUint64Array(x.memory.buffer, Number(ptr('Desk')), 1024);
    const memV = new Uint8Array(x.memory.buffer, Number(ptr('Mem')), 262144);
    dk = {
      call: (cmd, a0 = 0, a1 = 0, a2 = 0) => BigInt.asUintN(64, x.jot_entry(
        BigInt(cmd), BigInt(a0), BigInt(a1), BigInt(a2),
        ptr('Sched'), ptr('Caps'), ptr('Ipc'), ptr('Pmm'), ptr('Frames'), ptr('Desk'), ptr('Mem')
      )),
      word: i => deskV[i],
      num: i => Number(deskV[i]),
      mem: (at, n) => memV.subarray(at, at + n),
      writeVaultPayload: bytes => {
        const n = Math.min(bytes.length, 131072);
        memV.set(bytes.subarray(0, n), 0);
        return n;
      },
      readSha256Hex: () => Array.from(memV.subarray(131072, 131072 + 32), b => b.toString(16).padStart(2, '0')).join(''),
      writeSha256Hex: hexStr => {
        const clean = String(hexStr || '').trim().toLowerCase();
        if (!/^[0-9a-f]{64}$/.test(clean)) return false;
        for (let i = 0; i < 32; i++) memV[131072 + i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
        return true;
      },
      readLog: () => {
        const total = Number(deskV[DW.logLines]);
        const count = Math.min(total, 128);
        const lines = [];
        for (let i = total - count; i < total; i++) {
          const at = 196608 + (i & 127) * 128;
          let end = at;
          while (end < at + 128 && memV[end] !== 0) end++;
          if (end > at) lines.push(dec.decode(memV.subarray(at, end)));
        }
        return { total, lines };
      },
    };
  }

  // ---- IndexedDB + localStorage Vault storage backend ----------------------------------------------------------
  function openVaultDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') return reject(new Error('no indexedDB'));
      const req = indexedDB.open(VAULT_IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(VAULT_IDB_STORE)) db.createObjectStore(VAULT_IDB_STORE);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('idb open failed'));
    });
  }

  async function storagePutVault(record) {
    try { localStorage.setItem(VAULT_LS_KEY, JSON.stringify(record)); } catch { /* quota */ }
    try {
      const db = await openVaultDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).put(record, 'latest');
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
      });
      db.close();
    } catch { /* localStorage already saved */ }
  }

  async function storageGetVault() {
    try {
      const db = await openVaultDb();
      const rec = await new Promise((resolve, reject) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readonly');
        const r = tx.objectStore(VAULT_IDB_STORE).get('latest');
        r.onsuccess = () => resolve(r.result || null);
        r.onerror = () => reject(r.error);
      });
      db.close();
      if (rec && typeof rec.payload === 'string' && typeof rec.sha256 === 'string') return rec;
    } catch { /* fallback to localStorage */ }
    try {
      const raw = localStorage.getItem(VAULT_LS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.payload === 'string' && typeof parsed.sha256 === 'string') return parsed;
      }
    } catch { /* empty */ }
    return null;
  }

  async function storageClearVault() {
    try { localStorage.removeItem(VAULT_LS_KEY); } catch { /* ignore */ }
    try {
      const db = await openVaultDb();
      await new Promise(resolve => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).delete('latest');
        tx.oncomplete = resolve;
        tx.onerror = resolve;
      });
      db.close();
    } catch { /* ignore */ }
  }

  // ---- Audio routing for focused ABI v2 window -----------------------------------------------------------------
  function playAudioFrame(pcmI32) {
    if (!audioOn || !pcmI32) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    if (!audioCtx) { audioCtx = new AC({ sampleRate: 44100 }); audioNextTime = 0; }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    const count = 735;
    let peak = 0;
    for (let i = 0; i < count; i++) {
      const a = Math.abs(pcmI32[i]);
      if (a > peak) peak = a;
    }
    if (peak < 4) return;
    const buf = audioCtx.createBuffer(1, count, 44100);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < count; i++) ch[i] = Math.max(-1, Math.min(1, pcmI32[i] / 32768));
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    if (audioNextTime < now + 0.015 || audioNextTime > now + 0.18) audioNextTime = now + 0.025;
    src.start(audioNextTime);
    audioNextTime += count / 44100;
  }

  // ---- Status banner & toast helpers ---------------------------------------------------------------------------
  function setDeskStatus(msg, cls = '') {
    const el = $('desk-status');
    if (el) { el.textContent = msg; el.className = 'desk-banner-msg ' + cls; }
  }

  // ---- Zero-Trust compile, certify & mount into a multitasking window slot -------------------------------------
  async function loadSourceIntoSlot(slotIdx, source, meta = {}, preserveState = false) {
    const slot = slots[slotIdx];
    if (!slot || !askFn || !dk) return { ok: false, reason: 'desktop not initialized' };
    slot.loading = true;
    renderWindowHeader(slotIdx);
    try {
      const built = await askFn('build', { source }, 60000);
      if (!built.verify.ok) {
        return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      }
      if (!built.compile.ok || !built.wasm) {
        return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      }
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) {
        return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
      }
      if (!adm.abi || !adm.abi.ok || !adm.module) {
        const msg = adm.abi ? adm.abi.reason : 'app ABI check failed';
        return { ok: false, gate: 4, reason: msg, diagnostics: [{ code: 'app.abi', line: 0, message: msg, counterexample: '' }] };
      }
      const prevState = preserveState && slot.stU8 ? slot.stU8.slice() : null;
      const inst = new WebAssembly.Instance(adm.module);
      const x = inst.exports;
      const isV2 = !!x['region.Audio'];
      const w = isV2 ? 256 : 128, h = isV2 ? 256 : 128;
      const fbPtr = Number(x['region.Fb'].value);
      const stPtr = Number(x['region.State'].value);
      const auPtr = isV2 ? Number(x['region.Audio'].value) : 0;
      const stU8 = new Uint8Array(x.memory.buffer, stPtr, 65536);
      if (prevState && prevState.length === 65536) stU8.set(prevState);

      slot.mod = adm.module;
      slot.inst = inst;
      slot.fn = x.jot_entry;
      slot.abiVer = isV2 ? 2 : 1;
      slot.w = w; slot.h = h;
      slot.fbPtr = fbPtr; slot.stPtr = stPtr; slot.auPtr = auPtr;
      slot.fbU8 = new Uint8Array(x.memory.buffer, fbPtr, w * h * 4);
      slot.stU8 = stU8;
      slot.auI32 = isV2 ? new Int32Array(x.memory.buffer, auPtr, 1024) : null;
      slot.source = source;
      slot.unit = (adm.cert && adm.cert.json && adm.cert.json.unit) || meta.unit || 'app';
      slot.label = meta.label || slot.unit;
      slot.appId = meta.id || ('saved:' + slot.unit);
      slot.wcet = (adm.cert && adm.cert.json && Number(adm.cert.json.wcet_cycles)) || 0;
      slot.certDigest = (adm.cert && adm.cert.json && adm.cert.json.cert_digest) || '';
      slot.tick = preserveState ? slot.tick : 0n;
      slot.state = 1;

      const cv = $('desk-cv-' + slotIdx);
      if (cv) {
        if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
        slot.ctx = cv.getContext('2d');
        slot.img = slot.ctx.createImageData(w, h);
      }

      // Register in pure-.jots jot_os_desk kernel
      const flags = 1 | ((slot.prio & 3) << 2) | ((slot.abiVer & 3) << 4) | (slotIdx === focusedSlot ? (1 << 6) : 0);
      dk.call(DCMD.SLOT_SET, slotIdx, flags, slot.budgetUs);

      // Register custom/AI/MCP apps in the OS Library
      if (!meta.builtin) {
        registerAppInLibrary({
          id: slot.appId,
          label: slot.label,
          unit: slot.unit,
          source,
          abiVer: slot.abiVer,
          certDigest: slot.certDigest,
          wcet: slot.wcet,
          builtin: false,
        });
      }
      renderAll();
      return { ok: true, gate: 0, unit: slot.unit, abiVer: slot.abiVer, wcet: slot.wcet, certDigest: slot.certDigest };
    } finally {
      slot.loading = false;
      renderWindowHeader(slotIdx);
    }
  }

  function registerAppInLibrary(entry) {
    if (!entry || !entry.id || !entry.source) return;
    appLibrary.set(entry.id, {
      id: entry.id,
      label: entry.label || entry.unit || entry.id,
      unit: entry.unit || entry.id,
      source: entry.source,
      abiVer: entry.abiVer || 2,
      certDigest: entry.certDigest || '',
      wcet: entry.wcet || 0,
      builtin: !!entry.builtin,
    });
    refreshAppPickers();
    renderVaultApps();
  }

  async function fetchBuiltinSource(id) {
    if (builtinSourceCache.has(id)) return builtinSourceCache.get(id);
    const meta = BUILTIN_APPS.find(a => a.id === id);
    if (!meta) throw new Error('unknown built-in app ' + id);
    const r = await fetch(meta.path);
    if (!r.ok) throw new Error(meta.path + ': HTTP ' + r.status);
    const src = await r.text();
    builtinSourceCache.set(id, src);
    registerAppInLibrary({ id: meta.id, label: meta.label, unit: meta.id, source: src, abiVer: 2, builtin: true });
    return src;
  }

  async function launchAppInSlot(slotIdx, appId) {
    if (!appId) {
      closeSlot(slotIdx);
      return { ok: true };
    }
    const lib = appLibrary.get(appId);
    let src = lib ? lib.source : '';
    let meta = lib ? { ...lib } : BUILTIN_APPS.find(a => a.id === appId);
    if (!src) {
      src = await fetchBuiltinSource(appId);
      meta = appLibrary.get(appId);
    }
    setDeskStatus('Certifying ' + (meta.label || appId) + ' for Window #' + (slotIdx + 1) + '…', 'active');
    const res = await loadSourceIntoSlot(slotIdx, src, meta, false);
    if (res.ok) {
      setDeskStatus('Running ' + res.unit + ' (ABI v' + res.abiVer + ', JOT-WASM-CERT/1 VERIFIED) in Window #' + (slotIdx + 1), 'ok');
    } else {
      setDeskStatus('Refused for Window #' + (slotIdx + 1) + ': ' + res.reason, 'bad');
    }
    return res;
  }

  function closeSlot(slotIdx) {
    const slot = slots[slotIdx];
    slot.state = 0;
    slot.mod = null; slot.inst = null; slot.fn = null;
    slot.appId = ''; slot.unit = ''; slot.label = 'Empty Window';
    slot.execUs = 0; slot.wcet = 0; slot.certDigest = '';
    if (slot.ctx) slot.ctx.clearRect(0, 0, slot.w, slot.h);
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, 0 | ((slot.prio & 3) << 2), slot.budgetUs);
    renderAll();
  }

  function togglePauseSlot(slotIdx) {
    const slot = slots[slotIdx];
    if (!slot || slot.state === 0) return;
    slot.state = slot.state === 1 ? 2 : 1;
    const flags = slot.state | ((slot.prio & 3) << 2) | ((slot.abiVer & 3) << 4) | (slotIdx === focusedSlot ? (1 << 6) : 0);
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, flags, slot.budgetUs);
    renderAll();
  }

  function setSlotPriority(slotIdx, prio) {
    const slot = slots[slotIdx];
    if (!slot) return;
    slot.prio = Math.max(0, Math.min(3, Number(prio) || 0));
    const flags = slot.state | ((slot.prio & 3) << 2) | ((slot.abiVer & 3) << 4) | (slotIdx === focusedSlot ? (1 << 6) : 0);
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, flags, slot.budgetUs);
    renderAll();
  }

  function focusSlot(slotIdx) {
    focusedSlot = Math.max(0, Math.min(3, slotIdx));
    const slot = slots[focusedSlot];
    if (dk && slot) {
      const flags = slot.state | ((slot.prio & 3) << 2) | ((slot.abiVer & 3) << 4) | (1 << 6);
      dk.call(DCMD.SLOT_SET, focusedSlot, flags, slot.budgetUs);
    }
    for (let i = 0; i < 4; i++) {
      const card = $('desk-win-' + i);
      if (card) card.classList.toggle('focused', i === focusedSlot);
    }
  }

  // ---- Capability IPC control ----------------------------------------------------------------------------------
  function grantIpcRoute(ep, src, dst) {
    if (!dk) return 0n;
    const tok = dk.call(DCMD.IPC_GRANT, ep, src, dst);
    ipcRoutes[ep] = { ep, active: tok !== 0n, src, dst, token: tok, lastVal: 0n, count: 0 };
    setDeskStatus('Capability IPC granted on ep' + ep + ': Window #' + (src + 1) + ' → Window #' + (dst + 1) + ' (token #' + tok + ')', 'ok');
    renderIpcPanel();
    drainDeskLog();
    return tok;
  }

  function revokeIpcRoute(ep) {
    if (!dk) return 0n;
    const cnt = dk.call(DCMD.IPC_REVOKE, ep, 0, 0);
    ipcRoutes[ep].active = false;
    ipcRoutes[ep].token = 0n;
    setDeskStatus('Capability IPC revoked on ep' + ep + ' (' + cnt + ' token(s) invalidated by os_cap_revoke)', '');
    renderIpcPanel();
    drainDeskLog();
    return cnt;
  }

  function testForgedIpc(ep = 0) {
    if (!dk) return { refused: false };
    const route = ipcRoutes[ep];
    // Attacker is a different slot attempting to use either route's token or a fabricated token
    const attacker = (route.src + 2) & 3;
    const fakeTok = route.token || 99n;
    const before = dk.num(DW.ipcRefused);
    const ret = dk.call(DCMD.IPC_FORGE, ep, attacker, fakeTok);
    const after = dk.num(DW.ipcRefused);
    const pmm = dk.num(DW.pmmInUse);
    const refused = ret === 0n && after > before && pmm === 0;
    setDeskStatus(
      refused
        ? 'SECURITY PASS: Forged IPC send from Window #' + (attacker + 1) + ' REFUSED by os_cap_check (0 PMM frames leaked)'
        : 'Unexpected forge result',
      refused ? 'ok' : 'bad'
    );
    renderAll();
    return { refused, ret: Number(ret), refusedCount: after, pmmInUse: pmm };
  }

  // ---- Pure-.jots Cryptographic Persistent Memory Vault --------------------------------------------------------
  function buildVaultPayload() {
    const savedApps = [];
    for (const a of appLibrary.values()) {
      if (!a.builtin) {
        savedApps.push({
          id: a.id, label: a.label, unit: a.unit, source: a.source,
          abiVer: a.abiVer, certDigest: a.certDigest, wcet: a.wcet,
        });
      }
    }
    const brain = window.jotAiBridge && window.jotAiBridge.exportBrainVault
      ? window.jotAiBridge.exportBrainVault() : null;
    const opt = window.jotOpt && window.jotOpt.exportVaultState
      ? window.jotOpt.exportVaultState() : null;
    return {
      schema: 'jot.os.vault/1',
      savedAt: Date.now(),
      focusedSlot,
      slots: slots.map(s => ({
        idx: s.idx, state: s.state, prio: s.prio, budgetUs: s.budgetUs, appId: s.appId,
      })),
      ipcRoutes: ipcRoutes.map(r => ({ ep: r.ep, active: r.active, src: r.src, dst: r.dst })),
      savedApps,
      brain,
      opt,
    };
  }

  async function saveVault(quiet = false) {
    if (!dk) return { ok: false, reason: 'kernel not ready' };
    const obj = buildVaultPayload();
    const payloadStr = JSON.stringify(obj);
    const bytes = enc.encode(payloadStr);
    if (bytes.length > 131072) {
      setDeskStatus('Vault payload exceeds 128 KiB limit (' + bytes.length + ' B)', 'bad');
      return { ok: false, reason: 'too large' };
    }
    const n = dk.writeVaultPayload(bytes);
    dk.call(DCMD.VAULT_SEAL, n, 0, 0);
    const sha256 = dk.readSha256Hex();
    await storagePutVault({ payload: payloadStr, sha256 });
    lastVaultInfo = {
      verified: true,
      sha256,
      savedAt: obj.savedAt,
      apps: obj.savedApps.length,
      elites: (obj.brain ? obj.brain.elites.length : 0) + (obj.opt ? obj.opt.archive.length : 0),
    };
    if (!quiet) {
      setDeskStatus('Workspace sealed by pure-.jots SHA-256 (' + sha256.slice(0, 16) + '…) · ' + obj.savedApps.length + ' saved apps, ' + lastVaultInfo.elites + ' learned structures', 'ok');
    }
    renderAll();
    return { ok: true, sha256, bytes: n, apps: obj.savedApps.length, elites: lastVaultInfo.elites };
  }

  async function restoreVault(quiet = false) {
    if (!dk) return { ok: false, reason: 'kernel not ready' };
    const rec = await storageGetVault();
    if (!rec) {
      if (!quiet) setDeskStatus('No saved vault snapshot found yet.', '');
      return { ok: false, reason: 'empty' };
    }
    const bytes = enc.encode(rec.payload);
    if (bytes.length > 131072 || !dk.writeSha256Hex(rec.sha256)) {
      setDeskStatus('Vault header malformed — refused.', 'bad');
      return { ok: false, reason: 'malformed' };
    }
    const n = dk.writeVaultPayload(bytes);
    const ok = dk.call(DCMD.VAULT_VERIFY, n, 0, 0);
    if (ok !== 1n) {
      lastVaultInfo.verified = false;
      setDeskStatus('VAULT TAMPER REJECTED by pure-.jots SHA-256! Refused to restore untrusted state.', 'bad');
      renderAll();
      return { ok: false, reason: 'tamper_rejected' };
    }
    const obj = JSON.parse(rec.payload);
    if (obj.schema !== 'jot.os.vault/1') return { ok: false, reason: 'bad_schema' };

    // Restore saved app library entries (will be independently re-verified when loaded into any window)
    if (Array.isArray(obj.savedApps)) {
      for (const a of obj.savedApps) registerAppInLibrary({ ...a, builtin: false });
    }
    if (obj.brain && window.jotAiBridge && window.jotAiBridge.importBrainVault) {
      window.jotAiBridge.importBrainVault(obj.brain);
    }
    if (obj.opt && window.jotOpt && window.jotOpt.importVaultState) {
      window.jotOpt.importVaultState(obj.opt);
    }
    if (Array.isArray(obj.slots)) {
      for (const s of obj.slots) {
        if (s.idx < 0 || s.idx > 3) continue;
        slots[s.idx].prio = s.prio;
        slots[s.idx].budgetUs = s.budgetUs || 4000;
        if (s.appId && s.state > 0) {
          await launchAppInSlot(s.idx, s.appId);
          if (s.state === 2) togglePauseSlot(s.idx);
        } else {
          closeSlot(s.idx);
        }
      }
    }
    if (Array.isArray(obj.ipcRoutes)) {
      for (const r of obj.ipcRoutes) {
        if (r.active) grantIpcRoute(r.ep, r.src, r.dst);
        else revokeIpcRoute(r.ep);
      }
    }
    if (typeof obj.focusedSlot === 'number') focusSlot(obj.focusedSlot);
    lastVaultInfo = {
      verified: true,
      sha256: rec.sha256,
      savedAt: obj.savedAt || Date.now(),
      apps: Array.isArray(obj.savedApps) ? obj.savedApps.length : 0,
      elites: (obj.brain && obj.brain.elites ? obj.brain.elites.length : 0) + (obj.opt && obj.opt.archive ? obj.opt.archive.length : 0),
    };
    if (!quiet) {
      setDeskStatus('Restored & SHA-256 VERIFIED workspace (' + rec.sha256.slice(0, 16) + '…) — all apps re-certified by JOT-WASM-CERT/1', 'ok');
    }
    renderAll();
    return { ok: true, sha256: rec.sha256, restoredApps: lastVaultInfo.apps, elites: lastVaultInfo.elites };
  }

  async function tamperVaultAudit() {
    if (!dk) return { rejected: false };
    let rec = await storageGetVault();
    if (!rec) {
      await saveVault(true);
      rec = await storageGetVault();
    }
    const bytes = enc.encode(rec.payload).slice();
    if (bytes.length < 4) return { rejected: false };
    bytes[Math.floor(bytes.length / 2)] ^= 1; // Flip 1 bit in-memory copy
    dk.writeSha256Hex(rec.sha256);
    const n = dk.writeVaultPayload(bytes);
    const before = dk.num(DW.vaultBad);
    const ok = dk.call(DCMD.VAULT_VERIFY, n, 0, 0);
    const after = dk.num(DW.vaultBad);
    const rejected = ok === 0n && after > before;
    setDeskStatus(
      rejected
        ? 'SECURITY PASS: 1-bit tampered Vault REJECTED by pure-.jots SHA-256 (crypto_ct_eq == 0). Live OS untouched.'
        : 'Tamper check failed',
      rejected ? 'ok' : 'bad'
    );
    renderAll();
    return { rejected, vaultBad: after };
  }

  // ---- System 2: Create new app or Optimize a live running window with Subscription AI (0 API key) -------------
  async function createAppWithAi(promptText, targetSlot = -1) {
    const bridge = window.jotAiBridge;
    if (!bridge) return { ok: false, reason: 'AI bridge unavailable' };
    const cfg = bridge.readAiConfig();
    if (!cfg.model) return { ok: false, reason: 'No AI model selected (start jotbridge or set BYOK key in AI Settings)' };
    let dst = targetSlot;
    if (dst < 0 || dst > 3) {
      const empty = slots.find(s => s.state === 0);
      dst = empty ? empty.idx : focusedSlot;
    }
    setDeskStatus('System 2 AI (' + cfg.model + ') synthesizing verified app for Window #' + (dst + 1) + '…', 'active');
    const evalCandidate = async src => {
      const built = await askFn('build', { source: src }, 60000);
      if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
      if (!adm.abi || !adm.abi.ok || !adm.module) {
        const msg = adm.abi ? adm.abi.reason : 'app ABI check failed';
        return { ok: false, gate: 4, reason: msg, diagnostics: [{ code: 'app.abi', line: 0, message: msg, counterexample: '' }] };
      }
      return { ok: true, gate: 0, reason: '', diagnostics: [], module: adm.module, cert: adm.cert.json, telemetry: adm.telemetry, source: src };
    };
    const res = await bridge.runAiRepairLoop({
      config: cfg,
      maxRounds: cfg.maxRounds || 5,
      prompt: 'Target Practical App ABI v2 (256x256 + Keyboard + Audio) using lib/gfx2d.jots and lib/ui.jots when helpful. User request: ' + promptText,
      wcetBudget: 80000000,
      evaluate: evalCandidate,
      onStep: st => setDeskStatus('System 2 Round ' + st.round + ': ' + st.status + (st.reason ? ' (' + st.reason + ')' : ''), st.status === 'VERIFIED' ? 'ok' : 'active'),
    });
    if (res.ok && res.source) {
      const unitM = /^@unit\s+(\S+)/m.exec(res.source);
      const unit = unitM ? unitM[1] : ('ai_app_' + (Date.now() % 10000));
      const mounted = await loadSourceIntoSlot(dst, res.source, {
        id: 'ai:' + unit,
        label: unit + ' (AI)',
        unit,
        builtin: false,
      }, false);
      if (mounted.ok) {
        focusSlot(dst);
        await saveVault(true);
        setDeskStatus('AI created & certified ' + unit + ' in ' + res.rounds + ' round(s) → Window #' + (dst + 1) + ' (saved to Vault)', 'ok');
        return { ok: true, slot: dst, unit, rounds: res.rounds };
      }
    }
    setDeskStatus('System 2 could not certify app after ' + (res.rounds || 0) + ' round(s): ' + (res.reason || 'rejected'), 'bad');
    return { ok: false, rounds: res.rounds || 0, reason: res.reason || 'rejected' };
  }

  async function optimizeSlotWithAi(slotIdx, customConfig = null) {
    const slot = slots[slotIdx];
    const bridge = window.jotAiBridge;
    if (!slot || !slot.source || !bridge) return { ok: false, reason: 'slot is empty' };
    const cfg = customConfig || bridge.readAiConfig();
    if (!cfg.model) return { ok: false, reason: 'No AI model ready (run jotbridge --serve for 0-API-key Subscription CLI)' };
    const origSource = slot.source;
    const origExec = slot.execUs;
    const origWcet = slot.wcet;
    setDeskStatus('System 2 optimizing Window #' + (slotIdx + 1) + ' (' + slot.unit + ', ' + origExec + ' us) via ' + cfg.model + '…', 'active');
    const optPrompt = [
      'Optimize the following live jot OS app (.jots) to reduce per-frame execution time and WCET while preserving its exact ABI v' + slot.abiVer + ' signature and interactive behavior.',
      'Current measured frame latency: ' + origExec + ' us (budget ' + slot.budgetUs + ' us), WCET: ' + origWcet + ' cycles.',
      'Rules: keep @cap.grant(none), req proof.zero_alloc(), same @axiom signature, valid 3-address SSA. Output ONLY the complete optimized .jots source.',
      '```jots',
      origSource.trim(),
      '```',
    ].join('\n');

    const evalCandidate = async src => {
      const built = await askFn('build', { source: src }, 60000);
      if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
      if (!adm.abi || !adm.abi.ok || !adm.module) {
        const msg = adm.abi ? adm.abi.reason : 'app ABI check failed';
        return { ok: false, gate: 4, reason: msg, diagnostics: [{ code: 'app.abi', line: 0, message: msg, counterexample: '' }] };
      }
      return { ok: true, gate: 0, reason: '', diagnostics: [], module: adm.module, cert: adm.cert.json, telemetry: adm.telemetry, source: src };
    };
    const res = await bridge.runAiRepairLoop({
      config: cfg,
      maxRounds: cfg.maxRounds || 5,
      prompt: optPrompt,
      wcetBudget: Math.max(20000000, origWcet || 80000000),
      evaluate: evalCandidate,
      onStep: st => setDeskStatus('System 2 Optimize Window #' + (slotIdx + 1) + ' R' + st.round + ': ' + st.status + (st.reason ? ' (' + st.reason + ')' : ''), st.status === 'VERIFIED' ? 'ok' : 'active'),
    });
    if (res.ok && res.source) {
      const mounted = await loadSourceIntoSlot(slotIdx, res.source, {
        id: 'opt:' + slot.unit,
        label: slot.unit + ' (AI Opt)',
        unit: slot.unit,
        builtin: false,
      }, true); // preserve 64 KiB State across hot-swap!
      if (mounted.ok) {
        dk.call(DCMD.ESC_CLEAR, slotIdx, 0, 0);
        await saveVault(true);
        setDeskStatus('SYSTEM 2 HOT-SWAPPED Window #' + (slotIdx + 1) + ' (' + slot.unit + ') in ' + res.rounds + ' round(s) — State preserved & sealed to Vault', 'ok');
        renderAll();
        return { ok: true, slot: slotIdx, rounds: res.rounds, wcet: mounted.wcet, certDigest: mounted.certDigest };
      }
    }
    setDeskStatus('System 2 rejected after ' + (res.rounds || 0) + ' rounds (active window untouched): ' + (res.reason || 'failed'), 'bad');
    return { ok: false, slot: slotIdx, rounds: res.rounds || 0, reason: res.reason || 'failed' };
  }

  // ---- 60 Hz Multitasking Frame Loop (All active windows run concurrently) -------------------------------------
  function deskFrame(now) {
    if (!deskActive || !initialized || !dk) { rafId = 0; return; }
    if (lastFrameMs > 0 && now - lastFrameMs > 34) deskDropped++;
    lastFrameMs = now;
    deskFrames++;
    if (now - deskFpsSince >= 1000) {
      deskFps = Math.round(deskFrames * 1000 / Math.max(1, now - deskFpsSince));
      deskFrames = 0;
      deskFpsSince = now;
    }

    let execPacked = 0n;
    let ipcActiveHint = 0n;

    for (let i = 0; i < 4; i++) {
      const s = slots[i];
      if (s.state !== 1 || !s.fn) continue;
      // Deliver latest Capability IPC payload into ParamA if this slot received one
      const ipcSeq = dk.word(DW.slotBase + i * DW.slotStride + 11);
      if (ipcSeq > 0n) {
        const ipcVal = dk.word(DW.slotBase + i * DW.slotStride + 10);
        s.paramA = ipcVal & 255n;
      }
      const isFocused = i === focusedSlot;
      const keys = isFocused ? keysMask : 0n;
      const t0 = performance.now();
      let ret = 0n;
      try {
        s.tick += 1n;
        if (s.abiVer === 2) {
          const ptr = (BigInt(s.mouse.down ? 1 : 0) << 32n) | (BigInt(s.mouse.y & 255) << 16n) | BigInt(s.mouse.x & 255);
          ret = BigInt.asUintN(64, s.fn(s.fbPtr, s.stPtr, s.auPtr, s.tick, ptr, keys, s.paramA, s.paramB));
          if (isFocused && audioOn && s.auI32) playAudioFrame(s.auI32);
        } else {
          ret = BigInt.asUintN(64, s.fn(s.tick, BigInt(s.mouse.x & 127), BigInt(s.mouse.y & 127), BigInt(s.mouse.down ? 1 : 0), s.paramA, s.paramB, s.stPtr, s.fbPtr));
        }
      } catch {
        s.state = 2; // safely pause trapping window; other windows unaffected
      }
      const us = Math.max(1, Math.min(65535, Math.round((performance.now() - t0) * 1000)));
      s.execUs = us;
      s.lastRet = ret;
      execPacked |= BigInt(us) << BigInt(i * 16);
      if (s.ctx && s.img && s.fbU8) {
        s.img.data.set(s.fbU8);
        s.ctx.putImageData(s.img, 0, 0);
      }

      // Route Capability IPC if an active endpoint originates from slot i
      for (const r of ipcRoutes) {
        if (r.active && r.src === i) {
          ipcActiveHint = 1n;
          // Send on change or periodically every 15 ticks so destination reacts smoothly
          const payload = (ret !== 0n ? ret : (s.tick * 7n + BigInt(s.mouse.x))) & 0xFFFFFFFFn;
          if ((s.tick % 15n) === 0n || ret !== r.lastVal) {
            const ok = dk.call(DCMD.IPC_SEND, r.ep, i, payload);
            if (ok === 1n) {
              r.lastVal = payload;
              r.count = dk.num(DW.ipcBase + r.ep * DW.ipcStride + 7);
            }
          }
        }
      }
    }

    dk.call(DCMD.TICK, execPacked, 16667n, ipcActiveHint);
    if ((dk.num(DW.ticks) & 15) === 0) renderLiveMeters();
    rafId = requestAnimationFrame(deskFrame);
  }

  // ---- Live System 1 bridge (feeds real multitasking load into jot_os_opt.wasm) --------------------------------
  function feedSystem1() {
    if (!dk || !deskActive) return;
    const tel = {
      ready_pct: dk.num(DW.telemetry + 0),
      starve_cnt: dk.num(DW.telemetry + 1),
      same_pct: dk.num(DW.telemetry + 2),
      rej_pct: dk.num(DW.telemetry + 3),
      hit_pct: dk.num(DW.telemetry + 4),
      regime: dk.num(DW.telemetry + 5),
      total_exec_us: dk.num(DW.telemetry + 6),
      active_slots: dk.num(DW.telemetry + 7),
    };
    const pill = $('desk-sys1-pill');
    const rgName = REGIME_NAMES[tel.regime] || 'Balanced';
    let extra = '';
    if (window.jotOpt && window.jotOpt.feedLiveWorkload) {
      const rep = window.jotOpt.feedLiveWorkload(tel);
      if (rep && rep.speedup) extra = ' · Macro ' + (rep.speedup / 100).toFixed(2) + 'x';
    }
    if (pill) pill.textContent = 'System 1: ' + rgName + ' (' + tel.total_exec_us + ' us)' + extra;
  }

  // ---- Rendering -----------------------------------------------------------------------------------------------
  function renderWindowHeader(idx) {
    const s = slots[idx];
    const title = $('desk-win-title-' + idx);
    const meta = $('desk-win-meta-' + idx);
    const pause = $('desk-pause-' + idx);
    const optBtn = $('desk-opt-' + idx);
    const card = $('desk-win-' + idx);
    if (title) title.textContent = s.loading ? 'Certifying…' : s.label;
    if (meta) {
      meta.textContent = s.state === 0
        ? 'idle'
        : (s.state === 2 ? 'paused' : s.execUs + ' us · ABI v' + s.abiVer + (s.wcet ? ' · WCET ' + s.wcet.toLocaleString('en') : ''));
    }
    if (pause) { pause.textContent = s.state === 2 ? 'Resume' : 'Pause'; pause.disabled = s.state === 0; }
    if (optBtn) optBtn.disabled = s.state === 0 || s.loading;
    if (card) {
      card.classList.toggle('focused', idx === focusedSlot);
      card.classList.toggle('empty-win', s.state === 0);
      card.classList.toggle('paused-win', s.state === 2);
    }
  }

  function refreshAppPickers() {
    for (let i = 0; i < 4; i++) {
      const sel = $('desk-pick-' + i);
      if (!sel) continue;
      const cur = slots[i].appId;
      const opts = [Object.assign(document.createElement('option'), { value: '', textContent: '— Close / Empty —' })];
      for (const b of BUILTIN_APPS) {
        opts.push(Object.assign(document.createElement('option'), { value: b.id, textContent: b.label }));
      }
      for (const a of appLibrary.values()) {
        if (!a.builtin) opts.push(Object.assign(document.createElement('option'), { value: a.id, textContent: '★ ' + a.label }));
      }
      sel.replaceChildren(...opts);
      sel.value = cur || '';
    }
  }

  function renderIpcPanel() {
    if (!dk) return;
    for (let ep = 0; ep < 2; ep++) {
      const r = ipcRoutes[ep];
      const st = $('desk-ipc-st-' + ep);
      const btn = $('desk-ipc-toggle-' + ep);
      if (st) {
        st.textContent = r.active
          ? 'GRANTED (Win #' + (r.src + 1) + ' → Win #' + (r.dst + 1) + ' · ' + dk.num(DW.ipcBase + ep * DW.ipcStride + 7) + ' msgs · last=' + dk.word(DW.ipcBase + ep * DW.ipcStride + 6) + ')'
          : 'Revoked / Disconnected';
      }
      if (btn) btn.textContent = r.active ? 'Revoke Cap' : 'Grant Cap';
    }
  }

  function renderVaultApps() {
    const el = $('desk-vault-apps');
    if (!el) return;
    const custom = Array.from(appLibrary.values()).filter(a => !a.builtin);
    if (!custom.length) {
      el.innerHTML = '<span class="dim">No custom AI / MCP apps saved yet — create one from the Dock below!</span>';
      return;
    }
    el.replaceChildren(...custom.map(a => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'small';
      b.textContent = 'Launch ' + a.label;
      b.title = 'Verified SHA-256 app (' + (a.certDigest || '').slice(0, 12) + ')';
      b.onclick = () => launchAppInSlot(focusedSlot, a.id);
      return b;
    }));
  }

  function renderLiveMeters() {
    if (!dk) return;
    if ($('desk-digest')) $('desk-digest').textContent = dk.word(DW.digest).toString(16).padStart(16, '0');
    if ($('desk-kpi-active')) $('desk-kpi-active').textContent = dk.num(DW.activeSlots) + ' / 4';
    if ($('desk-kpi-fps')) $('desk-kpi-fps').textContent = deskFps + ' FPS · ' + deskDropped + ' dropped';
    if ($('desk-kpi-sched')) $('desk-kpi-sched').textContent = dk.num(DW.switches).toLocaleString('en');
    if ($('desk-kpi-ipc')) $('desk-kpi-ipc').textContent = dk.num(DW.ipcDelivered) + ' ok / ' + dk.num(DW.ipcRefused) + ' refused';
    if ($('desk-kpi-pmm')) $('desk-kpi-pmm').textContent = dk.num(DW.pmmInUse) + ' / 64 frames';
    if ($('desk-kpi-exec')) $('desk-kpi-exec').textContent = dk.num(DW.totalExecUs) + ' us';
    if ($('desk-vault-pill')) {
      $('desk-vault-pill').textContent = lastVaultInfo.verified
        ? 'Vault SHA-256 Verified (' + lastVaultInfo.sha256.slice(0, 10) + '…)'
        : 'Vault: Unsaved';
      $('desk-vault-pill').className = 'badge ' + (lastVaultInfo.verified ? 'ready' : '');
    }
    const esc = dk.num(DW.escActive) === 1;
    const escEl = $('desk-esc-alert');
    if (escEl) {
      escEl.hidden = !esc;
      if (esc) {
        const sl = dk.num(DW.escSlot);
        $('desk-esc-msg').textContent = 'Window #' + (sl + 1) + ' (' + (slots[sl].label || 'app') + ') exceeded frame budget — System 2 AI optimization ready';
      }
    }
    for (let i = 0; i < 4; i++) renderWindowHeader(i);
    renderIpcPanel();
    drainDeskLog();
  }

  function drainDeskLog() {
    if (!dk) return;
    const { total, lines } = dk.readLog();
    if (total === lastLogCount) return;
    lastLogCount = total;
    const ul = $('desk-log');
    if (!ul) return;
    ul.replaceChildren(...lines.map(line => {
      const li = document.createElement('li');
      li.textContent = line;
      if (/TAMPER|refused/.test(line)) li.className = 'reject-line';
      else if (/VERIFIED|sealed|cleared/.test(line)) li.className = 'heal-line';
      else if (/grant|delivered/.test(line)) li.className = 'evolve-line';
      return li;
    }));
    ul.scrollTop = ul.scrollHeight;
  }

  function renderAll() {
    refreshAppPickers();
    renderVaultApps();
    renderLiveMeters();
  }

  // ---- DOM Construction & Event Wiring -------------------------------------------------------------------------
  function buildWindowCards() {
    const grid = $('desk-grid');
    if (!grid) return;
    grid.innerHTML = '';
    for (let i = 0; i < 4; i++) {
      const card = document.createElement('article');
      card.id = 'desk-win-' + i;
      card.className = 'desk-win' + (i === focusedSlot ? ' focused' : '');
      card.innerHTML =
        '<div class="win-bar">' +
          '<div class="win-title-wrap"><span class="win-dot"></span><b id="desk-win-title-' + i + '">Empty Window</b><span id="desk-win-meta-' + i + '" class="dim win-meta">idle</span></div>' +
          '<div class="win-tools">' +
            '<select id="desk-pick-' + i + '" class="win-sel" aria-label="Window ' + (i + 1) + ' app"></select>' +
            '<select id="desk-prio-' + i + '" class="win-prio" title="Microkernel scheduler priority (0..3)">' +
              '<option value="3">P3</option><option value="2">P2</option><option value="1">P1</option><option value="0">P0</option>' +
            '</select>' +
            '<button id="desk-pause-' + i + '" type="button" class="ghost small">Pause</button>' +
            '<button id="desk-opt-' + i + '" type="button" class="small" title="Optimize this live app with System 2 Subscription AI (0 API key)">AI Opt</button>' +
          '</div>' +
        '</div>' +
        '<div class="win-body">' +
          '<canvas id="desk-cv-' + i + '" width="256" height="256" aria-label="Window ' + (i + 1) + ' display"></canvas>' +
        '</div>';
      card.onpointerdown = () => focusSlot(i);
      grid.appendChild(card);

      $('desk-prio-' + i).value = String(slots[i].prio);
      $('desk-prio-' + i).onchange = e => setSlotPriority(i, e.target.value);
      $('desk-pick-' + i).onchange = e => launchAppInSlot(i, e.target.value);
      $('desk-pause-' + i).onclick = e => { e.stopPropagation(); togglePauseSlot(i); };
      $('desk-opt-' + i).onclick = e => { e.stopPropagation(); optimizeSlotWithAi(i); };

      const cv = $('desk-cv-' + i);
      const track = ev => {
        const s = slots[i];
        const r = cv.getBoundingClientRect();
        s.mouse.x = Math.max(0, Math.min(s.w - 1, Math.floor((ev.clientX - r.left) * s.w / Math.max(1, r.width))));
        s.mouse.y = Math.max(0, Math.min(s.h - 1, Math.floor((ev.clientY - r.top) * s.h / Math.max(1, r.height))));
        s.mouse.down = (ev.buttons & 1) ? 1 : 0;
      };
      cv.onpointermove = track;
      cv.onpointerdown = ev => { focusSlot(i); cv.setPointerCapture(ev.pointerId); track(ev); };
      cv.onpointerup = cv.onpointercancel = track;
    }
  }

  function mapKeyBit(code) {
    switch (code) {
      case 'ArrowLeft': case 'KeyA': return 0n;
      case 'ArrowRight': case 'KeyD': return 1n;
      case 'ArrowUp': case 'KeyW': return 2n;
      case 'ArrowDown': case 'KeyS': return 3n;
      case 'Space': return 4n;
      case 'Enter': return 5n;
      case 'KeyZ': return 6n;
      case 'KeyX': return 7n;
      case 'Backspace': return 18n;
      case 'Escape': return 19n;
      default:
        if (code && code.startsWith('Digit') && code.length === 6) return BigInt(8 + (code.charCodeAt(5) - 48));
        return -1n;
    }
  }

  function wireControls() {
    window.addEventListener('keydown', ev => {
      if (!deskActive) return;
      const tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const bit = mapKeyBit(ev.code);
      if (bit >= 0n) { keysMask |= (1n << bit); ev.preventDefault(); }
    });
    window.addEventListener('keyup', ev => {
      const bit = mapKeyBit(ev.code);
      if (bit >= 0n) keysMask &= ~(1n << bit);
    });

    if ($('desk-dock-breakout')) $('desk-dock-breakout').onclick = () => launchAppInSlot(focusedSlot, 'breakout');
    if ($('desk-dock-synth')) $('desk-dock-synth').onclick = () => launchAppInSlot(focusedSlot, 'synth');
    if ($('desk-dock-calc')) $('desk-dock-calc').onclick = () => launchAppInSlot(focusedSlot, 'calc');
    if ($('desk-dock-sound')) $('desk-dock-sound').onchange = e => { audioOn = !!e.target.checked; };
    if ($('desk-dock-save')) $('desk-dock-save').onclick = () => saveVault(false);

    if ($('desk-ai-form')) {
      $('desk-ai-form').onsubmit = async ev => {
        ev.preventDefault();
        const inp = $('desk-ai-input');
        const txt = inp ? inp.value.trim() : '';
        if (!txt) return;
        await createAppWithAi(txt);
      };
    }

    for (let ep = 0; ep < 2; ep++) {
      const btn = $('desk-ipc-toggle-' + ep);
      if (btn) {
        btn.onclick = () => {
          if (ipcRoutes[ep].active) revokeIpcRoute(ep);
          else {
            const src = Number($('desk-ipc-src-' + ep).value);
            const dst = Number($('desk-ipc-dst-' + ep).value);
            grantIpcRoute(ep, src, dst);
          }
        };
      }
    }
    if ($('desk-ipc-forge')) $('desk-ipc-forge').onclick = () => testForgedIpc(0);
    if ($('desk-vault-save')) $('desk-vault-save').onclick = () => saveVault(false);
    if ($('desk-vault-restore')) $('desk-vault-restore').onclick = () => restoreVault(false);
    if ($('desk-vault-tamper')) $('desk-vault-tamper').onclick = () => tamperVaultAudit();
    if ($('desk-vault-clear')) {
      $('desk-vault-clear').onclick = async () => {
        await storageClearVault();
        lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
        setDeskStatus('Persistent Vault cleared.', '');
        renderAll();
      };
    }
    if ($('desk-vault-export')) {
      $('desk-vault-export').onclick = async () => {
        const res = await saveVault(true);
        const rec = await storageGetVault();
        if (!res.ok || !rec) return;
        const blob = new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'jot-os-vault-' + rec.sha256.slice(0, 12) + '.json';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        setDeskStatus('Exported signed Vault JSON (SHA-256 ' + rec.sha256.slice(0, 16) + '…)', 'ok');
      };
    }
    if ($('desk-esc-go')) {
      $('desk-esc-go').onclick = () => {
        const sl = dk ? dk.num(DW.escSlot) : focusedSlot;
        optimizeSlotWithAi(sl);
      };
    }
  }

  async function initDesk(deskModule, ask) {
    if (initialized) {
      setActive(true);
      return;
    }
    askFn = ask;
    const gate = () => 0n;
    attachDeskKernel(await WebAssembly.instantiate(deskModule, { env: { __jot_cap_gate: gate } }));
    const digest = dk.call(DCMD.BOOT).toString(16).padStart(16, '0');
    buildWindowCards();
    wireControls();
    setDeskStatus('Booted pure-.jots multitasking kernel (digest ' + digest + ') — certifying apps…', 'active');

    // Attempt zero-trust Vault restore first; otherwise launch 3 practical apps side-by-side
    const restored = await restoreVault(true);
    if (!restored.ok) {
      await launchAppInSlot(0, 'breakout');
      await launchAppInSlot(1, 'synth');
      await launchAppInSlot(2, 'calc');
      grantIpcRoute(0, 0, 1); // Breakout -> Wave Synth via real os_sched_ipc capability token!
      focusSlot(0);
      setDeskStatus('Desktop OS ready — 3 verified ABI v2 apps running concurrently at 60 FPS with live Capability IPC', 'ok');
    } else {
      setDeskStatus('Welcome back! Restored SHA-256 VERIFIED workspace (' + restored.sha256.slice(0, 12) + '…) across reload', 'ok');
    }

    initialized = true;
    deskFpsSince = performance.now();
    renderAll();
    setActive(true);
    if (!sys1Timer) sys1Timer = setInterval(feedSystem1, 2000);
  }

  function setActive(on) {
    deskActive = !!on;
    if (deskActive && initialized && !rafId) {
      lastFrameMs = 0;
      deskFpsSince = performance.now();
      rafId = requestAnimationFrame(deskFrame);
    }
  }

  window.jotDesk = {
    init: initDesk,
    setActive,
    launchAppInSlot,
    closeSlot,
    focusSlot,
    grantIpcRoute,
    revokeIpcRoute,
    testForgedIpc,
    saveVault,
    restoreVault,
    tamperVaultAudit,
    createAppWithAi,
    optimizeSlotWithAi,
    registerAppInLibrary,
    triggerSlowSlotForTest: (slotIdx = 1) => {
      if (!dk) return null;
      const hi = BigInt(6000) << BigInt(slotIdx * 16);
      for (let i = 0; i < 5; i++) dk.call(DCMD.TICK, hi, 16667n, 0n);
      renderLiveMeters();
      return { escActive: dk.num(DW.escActive), escSlot: dk.num(DW.escSlot) };
    },
    snapshot: () => dk ? {
      digest: dk.word(DW.digest).toString(16).padStart(16, '0'),
      activeSlots: dk.num(DW.activeSlots),
      ticks: dk.num(DW.ticks),
      switches: dk.num(DW.switches),
      ipcDelivered: dk.num(DW.ipcDelivered),
      ipcRefused: dk.num(DW.ipcRefused),
      pmmInUse: dk.num(DW.pmmInUse),
      escActive: dk.num(DW.escActive),
      escSlot: dk.num(DW.escSlot),
      sys2Swaps: dk.num(DW.sys2Swaps),
      vaultSeals: dk.num(DW.vaultSeals),
      vaultOk: dk.num(DW.vaultOk),
      vaultBad: dk.num(DW.vaultBad),
      vault: lastVaultInfo,
      dropped: deskDropped,
      slots: slots.map(s => ({ idx: s.idx, state: s.state, unit: s.unit, abiVer: s.abiVer, execUs: s.execUs, tick: Number(s.tick) })),
    } : null,
  };
})();
