// Phase 4.15B: Real Everyday jot OS Desktop Environment
// Fullscreen OS shell with free-floating draggable/resizable windows, Top Menu Bar, Bottom Dock,
// Spotlight (Ctrl+K), Persistent SHA-256 VFS (/home/...), Files, Notes, Code Studio (.jots IDE),
// Terminal, Music Player (background 44.1 kHz WebAudio), Breakout, Wave Synth, Calculator,
// AI App Creator (0 API key Subscription CLI / BYOK), and System Monitor.
// Powered underneath by pure-.jots jot_os_desk.wasm (os_sched_ipc.jots + lib/crypto.jots SHA-256).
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
  const REGIME_NAMES = ['Balanced', 'IPC Burst', 'Reject Storm', 'Sparse Stream', 'Dense Burst', 'Sched Storm'];
  const VAULT_LS_KEY = 'jot_os_vault_v1';
  const VAULT_IDB_NAME = 'jot_os_vault_db';
  const VAULT_IDB_STORE = 'snapshots';

  const WASM_BUILTIN = [
    { id: 'music',    label: 'Music Player', icon: '🎵', path: 'apps/app_os_music.jots',    w: 360, h: 420, bgAudio: true,  desc: '3-track pure-.jots synthesizer music player & visualizer' },
    { id: 'breakout', label: 'Breakout',     icon: '🎮', path: 'apps/app_os_breakout.jots', w: 360, h: 420, bgAudio: false, desc: 'Retro arcade game (Arrows/A/D or Mouse)' },
    { id: 'synth',    label: 'Wave Synth',   icon: '🎹', path: 'apps/app_os_synth.jots',    w: 360, h: 420, bgAudio: false, desc: 'Playable keyboard synthesizer (Keys 1-8 / Mouse)' },
    { id: 'calc',     label: 'Calculator',   icon: '🧮', path: 'apps/app_os_calc.jots',     w: 330, h: 390, bgAudio: false, desc: 'Verified calculator (Keys 0-9 / Mouse)' },
  ];

  const NATIVE_APPS = [
    { id: 'files',    label: 'Files',          icon: '📁', w: 560, h: 400, desc: 'Browse & manage files in persistent /home' },
    { id: 'notes',    label: 'Notes',          icon: '📝', w: 520, h: 400, desc: 'Text & Markdown editor with Ctrl+S Vault save' },
    { id: 'studio',   label: 'Code Studio',    icon: '💻', w: 680, h: 480, desc: 'Write, formally verify & run .jots apps inside jot OS' },
    { id: 'terminal', label: 'Terminal',       icon: '⌨️', w: 580, h: 380, desc: 'Interactive OS shell (ls, cat, ps, verify, run, vault)' },
    { id: 'ai',       label: 'AI Creator',     icon: '✨', w: 500, h: 420, desc: 'Describe an app -> AI builds, proves & installs it' },
    { id: 'monitor',  label: 'System Monitor', icon: '📊', w: 680, h: 480, desc: 'Microkernel processes, Self-Optimizer, IPC & Vault security' },
  ];

  const STARTER_JOTS = [
    '@import "lib/gfx2d.jots"',
    '@import "lib/ui.jots"',
    '@module rainbow_pad_mod',
    '@unit rainbow_pad',
    '@cap.grant(none)',
    '@fn rp_frame(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Tick:u64, Ptr:u64, Keys:u64) -> u64 {',
    '  proof.stack_bound(1024)',
    '  %bg:u32 = call.direct(gfx_rgb, 14, 18, 30)',
    '  call.direct(gfx_clear, Fb, 65536, %bg)',
    '  %px:u64 = call.direct(ui_ptr_x, Ptr)',
    '  %py:u64 = call.direct(ui_ptr_y, Ptr)',
    '  %dn:u64 = call.direct(ui_ptr_down, Ptr)',
    '  %r0:u64 = imul(Tick, 3)',
    '  %r1:u64 = bit.and(%r0, 255)',
    '  %g0:u64 = iadd(%r1, 90)',
    '  %g1:u64 = bit.and(%g0, 255)',
    '  %b0:u64 = iadd(%r1, 180)',
    '  %b1:u64 = bit.and(%b0, 255)',
    '  %c:u32 = call.direct(gfx_rgb, %r1, %g1, %b1)',
    '  %rad:u64 = select.scalar(cmp.ne(%dn, 0), 28, 16)',
    '  call.direct(gfx_circle, Fb, 65536, 256, 256, %px, %py, %rad, %c)',
    '  %txt:u32 = call.direct(gfx_rgb, 236, 244, 255)',
    '  %w:u64 = call.direct(gfx_u64, Fb, 65536, 256, 256, 12, 12, Tick, %txt, 1)',
    '  wave.return(%px)',
    '}',
    '@axiom spec(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64 {',
    '  fp.mode(strict_ieee, ftz_daz=off)',
    '  axiom.grounding(dim: (Tick, Ptr, Keys, ParamA, ParamB) -> (Fb, State, Audio), map: rainbow_pad, oracle: spec(Fb, State, Audio, 0, 0, 0, 0, 0) == 0)',
    '  req region.disjoint_all(Fb, State, Audio)',
    '  req proof.align(Fb, 4)',
    '  req proof.align(State, 8)',
    '  req proof.align(Audio, 4)',
    '  req proof.borrow(Fb, exclusive)',
    '  req proof.borrow(State, exclusive)',
    '  req proof.borrow(Audio, exclusive)',
    '  req proof.zero_alloc()',
    '  ensures writes(Fb, State, Audio)',
    '}',
    '@topology topo(Fb, State, Audio, Tick, Ptr, Keys, ParamA, ParamB) {',
    '  tier.residency(Fb, l2_stream)',
    '  tier.residency(State, l1_hot)',
    '  tier.residency(Audio, l1_hot)',
    '  layout.synthesize(Fb, contiguous<align=4>)',
    '  layout.synthesize(State, contiguous<align=8>)',
    '  layout.synthesize(Audio, contiguous<align=4>)',
    '  core.pin(pcore, efficiency_class > 0)',
    '}',
    '@wave pipe<W=1>(Fb, State, Audio, Tick, Ptr, Keys, ParamA, ParamB) verifies_algebraic(spec) {',
    '  %z:u64 = const.u64(0)',
    '  %nz:bool = cmp.ne(Tick, 0)',
    '  wave.if (%nz) -> (%r:u64) {',
    '    wave.for %i = 0 to 1 step 1 unroll(1) {',
    '      proof.terminates(steps = 1)',
    '      proof.affine_bounds(%i < 1)',
    '      store.scalar(State, 8191, Tick)',
    '    }',
    '    %r1:u64 = call.direct(rp_frame, Fb, State, Tick, Ptr, Keys)',
    '    wave.yield(%r1)',
    '  }',
    '  wave.else {',
    '    wave.yield(%z)',
    '  }',
    '  wave.return(%r)',
    '}',
    '@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {',
    '  abi.reg_graph in(Fb=>rcx, State=>rdx, Audio=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)',
    '  abi.spill_frame(auto, max_scratch=2048)',
    '  abi.call_graph(max_depth=8, max_stack_bytes=16384, acyclic=true)',
    '  code.dsb_align(64)',
    '  uop.lower(wave_ssa)',
    '  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)',
    '}',
  ].join('\n').replace('select.scalar(cmp.ne(%dn, 0), 28, 16)', 'select.scalar(%dn_nz, 28, 16)')
    .replace('  %r0:u64 = imul(Tick, 3)', '  %dn_nz:bool = cmp.ne(%dn, 0)\n  %r0:u64 = imul(Tick, 3)') + '\n';

  function defaultVfs() {
    return {
      '/home/Documents/Welcome.txt': [
        'Welcome to jot OS!',
        '==================',
        'ブラウザ上で動く、数学的証明付き・自己最適化デスクトップ OS です。',
        '',
        'できること:',
        '  🎵 Music Player   — 3曲入りの純 .jots シンセ音楽プレイヤー（バックグラウンド再生対応）',
        '  🎮 Breakout       — 検証済み Wasm アーケードゲーム（←→ / A・D / マウス）',
        '  💻 Code Studio    — OS 内で .jots アプリを書いて証明・ビルド・即時起動＆デスクトップ常駐',
        '  📝 Notes & Files  — 文章・コードの作成＆SHA-256 署名付き Vault への永続保存',
        '  ⌨️ Terminal       — ls, cat, ps, verify, run, ipc, vault, neofetch が動く本物の端末',
        '  ✨ AI Creator     — API キー不要のサブスク AI で自然な日本語から新アプリを生成',
        '  📊 System Monitor — マイクロカーネル負荷・自己最適化・改ざん防御テストを可視化',
        '',
        'ヒント: 右上の 🔊 Sound を ON にして Music Player を開くと音楽が流れます！',
        '       Ctrl+K でクイックランチャーが開きます。',
      ].join('\n'),
      '/home/Documents/Todo.md': [
        '# jot OS やりたいことメモ',
        '- [x] Music Player で音楽を流しながら作業する',
        '- [x] Code Studio で /home/Projects/rainbow_pad.jots を動かしてみる',
        '- [ ] Terminal で `neofetch` や `ps` を打ってみる',
        '- [ ] AI Creator で自分だけのオリジナルアプリを作る',
        '- [ ] 右上の 🔒 Save でワークスペースを SHA-256 保存してリロードを試す',
      ].join('\n'),
      '/home/Projects/rainbow_pad.jots': STARTER_JOTS,
    };
  }

  // ---- Core State ----------------------------------------------------------------------------------------------
  let dk = null;
  let askFn = null;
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
  let clockTimer = null;
  let lastLogCount = 0;
  let lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
  let appLibrary = new Map(); // id -> { id, label, icon, unit, source, abiVer, certDigest, wcet, builtin, bgAudio }
  let builtinSourceCache = new Map();
  let vfs = defaultVfs();
  let vfsCwd = '/home/Documents';
  let activeNotePath = '/home/Documents/Welcome.txt';
  let activeStudioPath = '/home/Projects/rainbow_pad.jots';
  let termCwd = '/home';
  let termHistory = [];

  // Window manager state: winId -> { id, appId, kind:'native'|'wasm', slotIdx, title, icon, x, y, w, h, z, minimized, maximized, prevRect, el, bodyEl }
  const windows = new Map();
  let topZ = 20;
  let focusedWinId = '';

  const slots = [0, 1, 2, 3].map(idx => ({
    idx,
    state: 0,
    prio: 3 - idx,
    budgetUs: 4000,
    appId: '',
    unit: '',
    label: 'Empty',
    icon: '📦',
    bgAudio: false,
    source: '',
    abiVer: 2,
    w: 256, h: 256,
    mod: null, inst: null, fn: null,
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
    winId: '',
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

  // ---- IndexedDB + localStorage Vault backend ------------------------------------------------------------------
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
    } catch { /* localStorage saved */ }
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
    } catch { /* fallback */ }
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

  // ---- Persistent Virtual File System (/home/...) --------------------------------------------------------------
  function normPath(p, cwd = '/home') {
    let raw = String(p || '').trim();
    if (!raw) return cwd;
    if (!raw.startsWith('/')) raw = cwd.replace(/\/+$/, '') + '/' + raw;
    const parts = [];
    for (const seg of raw.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') parts.pop();
      else parts.push(seg);
    }
    return '/' + parts.join('/');
  }

  function vfsDirs() {
    const set = new Set(['/home', '/home/Documents', '/home/Projects', '/home/Apps']);
    for (const k of Object.keys(vfs)) {
      const parts = k.split('/').filter(Boolean);
      let cur = '';
      for (let i = 0; i < parts.length - 1; i++) { cur += '/' + parts[i]; set.add(cur); }
    }
    return Array.from(set).sort();
  }

  function vfsList(dir) {
    const base = normPath(dir || '/home', '/home').replace(/\/+$/, '') || '/';
    const prefix = base === '/' ? '/' : base + '/';
    const dirs = new Set();
    const files = [];
    for (const d of vfsDirs()) {
      if (d.startsWith(prefix)) {
        const rest = d.slice(prefix.length);
        if (rest && !rest.includes('/')) dirs.add(rest);
      }
    }
    for (const k of Object.keys(vfs).sort()) {
      if (k.startsWith(prefix)) {
        const rest = k.slice(prefix.length);
        if (rest && !rest.includes('/')) files.push({ name: rest, path: k, bytes: vfs[k].length });
      }
    }
    return { dir: base, dirs: Array.from(dirs).sort(), files };
  }

  function vfsRead(p) {
    const np = normPath(p, '/home');
    return Object.prototype.hasOwnProperty.call(vfs, np) ? vfs[np] : null;
  }

  function vfsWrite(p, content) {
    const np = normPath(p, '/home');
    vfs[np] = String(content ?? '');
    renderFilesWindow();
    refreshStudioFileList();
    return np;
  }

  function vfsDelete(p) {
    const np = normPath(p, '/home');
    if (Object.prototype.hasOwnProperty.call(vfs, np)) {
      delete vfs[np];
      renderFilesWindow();
      refreshStudioFileList();
      return true;
    }
    return false;
  }

  // ---- Audio mixer (supports focused app + background Music Player!) -------------------------------------------
  function ensureAudio() {
    if (!audioOn) return null;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    if (!audioCtx) { audioCtx = new AC({ sampleRate: 44100 }); audioNextTime = 0; }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  function playMixedAudio(buffers) {
    if (!audioOn || !buffers.length) return;
    const count = 735;
    let peak = 0;
    const mix = new Float32Array(count);
    for (const pcm of buffers) {
      for (let i = 0; i < count; i++) {
        const v = pcm[i] / 32768;
        mix[i] += v;
        const a = Math.abs(v);
        if (a > peak) peak = a;
      }
    }
    if (peak < 0.0005) return;
    const ctx = ensureAudio();
    if (!ctx) return;
    const buf = ctx.createBuffer(1, count, 44100);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < count; i++) ch[i] = Math.max(-1, Math.min(1, mix[i]));
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    if (audioNextTime < now + 0.015 || audioNextTime > now + 0.18) audioNextTime = now + 0.025;
    src.start(audioNextTime);
    audioNextTime += count / 44100;
  }

  function setAudioEnabled(on) {
    audioOn = !!on;
    const btn = $('os-bar-sound');
    if (btn) {
      btn.textContent = audioOn ? '🔊 Sound ON' : '🔇 Sound OFF';
      btn.classList.toggle('active-pill', audioOn);
    }
    if (audioOn) ensureAudio();
  }

  // ---- OS Notification Toast -----------------------------------------------------------------------------------
  let notifyTimer = 0;
  function notify(msg, cls = '') {
    const el = $('os-toast');
    if (el) {
      el.textContent = msg;
      el.className = 'os-toast show ' + cls;
      clearTimeout(notifyTimer);
      notifyTimer = setTimeout(() => { el.className = 'os-toast ' + cls; }, cls === 'bad' ? 5000 : 3200);
    }
    const st = $('desk-status');
    if (st) { st.textContent = msg; st.className = 'desk-banner-msg ' + cls; }
  }

  // ---- Window Manager (Draggable, Resizable, Z-order, Minimize/Maximize/Close) ---------------------------------
  function createOrFocusWindow(opts) {
    const existing = windows.get(opts.id);
    if (existing) {
      existing.minimized = false;
      existing.el.hidden = false;
      focusWindow(opts.id);
      renderDock();
      return existing;
    }
    const stage = $('os-stage');
    if (!stage) return null;
    const sw = Math.max(820, stage.clientWidth || 1200);
    const sh = Math.max(540, stage.clientHeight || 720);
    const cascade = (windows.size % 6) * 28;
    const w = Math.min(opts.w || 420, sw - 40);
    const h = Math.min(opts.h || 420, sh - 80);
    const x = typeof opts.x === 'number' ? opts.x : Math.min(sw - w - 16, 130 + cascade);
    const y = typeof opts.y === 'number' ? opts.y : Math.min(sh - h - 76, 18 + cascade);

    const el = document.createElement('section');
    el.className = 'os-win' + (opts.kind === 'wasm' ? ' wasm-win' : '');
    el.id = 'os-win-' + opts.id;
    el.style.left = x + 'px';
    el.style.top = y + 'px';
    el.style.width = w + 'px';
    el.style.height = h + 'px';
    el.style.zIndex = String(++topZ);

    const badgeHtml = opts.kind === 'wasm'
      ? '<button type="button" class="win-cert-pill" title="Mathematically verified by JOT-WASM-CERT/1 (zero-alloc). Click to optimize with AI.">🔒 Verified</button>'
      : '';

    el.innerHTML =
      '<div class="os-win-bar">' +
        '<div class="win-lights">' +
          '<button type="button" class="wl wl-close" title="Close"></button>' +
          '<button type="button" class="wl wl-min" title="Minimize to Dock"></button>' +
          '<button type="button" class="wl wl-max" title="Maximize / Restore"></button>' +
        '</div>' +
        '<div class="os-win-title"><span>' + (opts.icon || '📦') + '</span><b class="win-name"></b><span class="win-sub dim"></span></div>' +
        '<div class="os-win-right">' + badgeHtml + '</div>' +
      '</div>' +
      '<div class="os-win-body"></div>' +
      '<div class="os-win-resize" aria-hidden="true"></div>';

    el.querySelector('.win-name').textContent = opts.title || opts.id;
    stage.appendChild(el);

    const win = {
      id: opts.id,
      appId: opts.appId || opts.id,
      kind: opts.kind || 'native',
      slotIdx: typeof opts.slotIdx === 'number' ? opts.slotIdx : -1,
      title: opts.title || opts.id,
      icon: opts.icon || '📦',
      x, y, w, h,
      z: topZ,
      minimized: false,
      maximized: false,
      prevRect: null,
      el,
      bodyEl: el.querySelector('.os-win-body'),
    };
    windows.set(win.id, win);

    el.onpointerdown = () => focusWindow(win.id);
    el.querySelector('.wl-close').onclick = e => { e.stopPropagation(); closeWindow(win.id); };
    el.querySelector('.wl-min').onclick = e => { e.stopPropagation(); minimizeWindow(win.id); };
    el.querySelector('.wl-max').onclick = e => { e.stopPropagation(); toggleMaximizeWindow(win.id); };
    const certBtn = el.querySelector('.win-cert-pill');
    if (certBtn) {
      certBtn.onclick = e => {
        e.stopPropagation();
        if (win.slotIdx >= 0) optimizeSlotWithAi(win.slotIdx);
      };
    }

    // Drag titlebar
    const bar = el.querySelector('.os-win-bar');
    bar.onpointerdown = ev => {
      if (ev.target.closest('button, select, input')) return;
      focusWindow(win.id);
      if (win.maximized) return;
      bar.setPointerCapture(ev.pointerId);
      const sx = ev.clientX, sy = ev.clientY, ox = win.x, oy = win.y;
      bar.onpointermove = mv => {
        const sw2 = stage.clientWidth || 1200, sh2 = stage.clientHeight || 720;
        win.x = Math.max(-win.w + 90, Math.min(sw2 - 90, ox + (mv.clientX - sx)));
        win.y = Math.max(0, Math.min(sh2 - 96, oy + (mv.clientY - sy)));
        el.style.left = win.x + 'px';
        el.style.top = win.y + 'px';
      };
      bar.onpointerup = bar.onpointercancel = () => { bar.onpointermove = null; };
    };
    bar.ondblclick = ev => {
      if (!ev.target.closest('button')) toggleMaximizeWindow(win.id);
    };

    // Resize handle
    const rsz = el.querySelector('.os-win-resize');
    rsz.onpointerdown = ev => {
      ev.stopPropagation();
      focusWindow(win.id);
      if (win.maximized) return;
      rsz.setPointerCapture(ev.pointerId);
      const sx = ev.clientX, sy = ev.clientY, ow = win.w, oh = win.h;
      rsz.onpointermove = mv => {
        win.w = Math.max(280, ow + (mv.clientX - sx));
        win.h = Math.max(240, oh + (mv.clientY - sy));
        el.style.width = win.w + 'px';
        el.style.height = win.h + 'px';
      };
      rsz.onpointerup = rsz.onpointercancel = () => { rsz.onpointermove = null; };
    };

    focusWindow(win.id);
    renderDock();
    return win;
  }

  function focusWindow(winId) {
    const win = windows.get(winId);
    if (!win) return;
    focusedWinId = winId;
    win.z = ++topZ;
    win.el.style.zIndex = String(win.z);
    for (const w of windows.values()) w.el.classList.toggle('focused', w.id === winId);
    if ($('os-bar-app')) $('os-bar-app').textContent = win.title;
    if (win.kind === 'wasm' && win.slotIdx >= 0) focusSlot(win.slotIdx);
  }

  function minimizeWindow(winId) {
    const win = windows.get(winId);
    if (!win) return;
    win.minimized = true;
    win.el.hidden = true;
    renderDock();
  }

  function toggleMaximizeWindow(winId) {
    const win = windows.get(winId);
    const stage = $('os-stage');
    if (!win || !stage) return;
    if (!win.maximized) {
      win.prevRect = { x: win.x, y: win.y, w: win.w, h: win.h };
      win.maximized = true;
      win.x = 8; win.y = 6;
      win.w = Math.max(400, stage.clientWidth - 16);
      win.h = Math.max(300, stage.clientHeight - 78);
    } else if (win.prevRect) {
      Object.assign(win, win.prevRect);
      win.maximized = false;
    }
    win.el.style.left = win.x + 'px';
    win.el.style.top = win.y + 'px';
    win.el.style.width = win.w + 'px';
    win.el.style.height = win.h + 'px';
  }

  function closeWindow(winId) {
    const win = windows.get(winId);
    if (!win) return;
    if (win.kind === 'wasm' && win.slotIdx >= 0) closeSlot(win.slotIdx);
    win.el.remove();
    windows.delete(winId);
    if (focusedWinId === winId) {
      const top = Array.from(windows.values()).filter(w => !w.minimized).sort((a, b) => b.z - a.z)[0];
      if (top) focusWindow(top.id);
      else if ($('os-bar-app')) $('os-bar-app').textContent = 'Desktop';
    }
    renderDock();
  }

  // ---- Wasm App Slot Loader & Scheduler Binding ----------------------------------------------------------------
  function registerAppInLibrary(entry) {
    if (!entry || !entry.id || !entry.source) return;
    appLibrary.set(entry.id, {
      id: entry.id,
      label: entry.label || entry.unit || entry.id,
      icon: entry.icon || '✨',
      unit: entry.unit || entry.id,
      source: entry.source,
      abiVer: entry.abiVer || 2,
      certDigest: entry.certDigest || '',
      wcet: entry.wcet || 0,
      builtin: !!entry.builtin,
      bgAudio: !!entry.bgAudio,
    });
    renderDesktopIcons();
    renderDock();
    renderMonitorWindow();
  }

  async function fetchBuiltinSource(id) {
    if (builtinSourceCache.has(id)) return builtinSourceCache.get(id);
    const meta = WASM_BUILTIN.find(a => a.id === id);
    if (!meta) throw new Error('unknown built-in app ' + id);
    const r = await fetch(meta.path);
    if (!r.ok) throw new Error(meta.path + ': HTTP ' + r.status);
    const src = await r.text();
    builtinSourceCache.set(id, src);
    registerAppInLibrary({
      id: meta.id, label: meta.label, icon: meta.icon, unit: 'app_os_' + meta.id,
      source: src, abiVer: 2, builtin: true, bgAudio: meta.bgAudio,
    });
    return src;
  }

  function mountWasmWindow(slotIdx, layout = {}) {
    const s = slots[slotIdx];
    const winId = 'wasm-' + slotIdx;
    const meta = WASM_BUILTIN.find(a => a.id === s.appId);
    const win = createOrFocusWindow({
      id: winId,
      appId: s.appId,
      kind: 'wasm',
      slotIdx,
      title: s.label,
      icon: s.icon || (meta ? meta.icon : '✨'),
      w: layout.w || (meta ? meta.w : 360),
      h: layout.h || (meta ? meta.h : 420),
      x: layout.x,
      y: layout.y,
    });
    s.winId = winId;
    win.title = s.label;
    win.appId = s.appId;
    win.el.querySelector('.win-name').textContent = s.label;
    if (!win.bodyEl.querySelector('canvas')) {
      win.bodyEl.innerHTML =
        '<div class="wasm-win-wrap">' +
          '<canvas id="desk-cv-' + slotIdx + '" width="' + s.w + '" height="' + s.h + '"></canvas>' +
          '<div class="wasm-win-foot">' +
            '<span id="desk-win-meta-' + slotIdx + '" class="dim">ready</span>' +
            '<div class="wasm-foot-btns">' +
              '<button type="button" class="ghost xs" data-act="pause">Pause</button>' +
              '<button type="button" class="ghost xs" data-act="code" title="Open source in Code Studio">Code</button>' +
              '<button type="button" class="xs" data-act="opt" title="Optimize with Subscription AI (0 API key)">⚡ AI Opt</button>' +
            '</div>' +
          '</div>' +
        '</div>';
      const cv = win.bodyEl.querySelector('canvas');
      const track = ev => {
        const r = cv.getBoundingClientRect();
        s.mouse.x = Math.max(0, Math.min(s.w - 1, Math.floor((ev.clientX - r.left) * s.w / Math.max(1, r.width))));
        s.mouse.y = Math.max(0, Math.min(s.h - 1, Math.floor((ev.clientY - r.top) * s.h / Math.max(1, r.height))));
        s.mouse.down = (ev.buttons & 1) ? 1 : 0;
      };
      cv.onpointermove = track;
      cv.onpointerdown = ev => { focusWindow(winId); cv.setPointerCapture(ev.pointerId); track(ev); if (s.bgAudio && !audioOn) setAudioEnabled(true); };
      cv.onpointerup = cv.onpointercancel = track;
      win.bodyEl.querySelector('[data-act="pause"]').onclick = () => togglePauseSlot(slotIdx);
      win.bodyEl.querySelector('[data-act="code"]').onclick = () => {
        const path = '/home/Projects/' + (s.unit || 'app') + '.jots';
        vfsWrite(path, s.source);
        activeStudioPath = path;
        openApp('studio');
      };
      win.bodyEl.querySelector('[data-act="opt"]').onclick = () => optimizeSlotWithAi(slotIdx);
    }
    const cv = $('desk-cv-' + slotIdx);
    if (cv) {
      if (cv.width !== s.w || cv.height !== s.h) { cv.width = s.w; cv.height = s.h; }
      s.ctx = cv.getContext('2d');
      s.img = s.ctx.createImageData(s.w, s.h);
    }
    return win;
  }

  async function loadSourceIntoSlot(slotIdx, source, meta = {}, preserveState = false, layout = {}) {
    const slot = slots[slotIdx];
    if (!slot || !askFn || !dk) return { ok: false, reason: 'desktop not initialized' };
    slot.loading = true;
    try {
      const built = await askFn('build', { source }, 60000);
      if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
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
      slot.icon = meta.icon || (slot.unit.includes('music') ? '🎵' : '✨');
      slot.bgAudio = !!meta.bgAudio || slot.unit === 'app_os_music';
      slot.appId = meta.id || ('saved:' + slot.unit);
      slot.wcet = (adm.cert && adm.cert.json && Number(adm.cert.json.wcet_cycles)) || 0;
      slot.certDigest = (adm.cert && adm.cert.json && adm.cert.json.cert_digest) || '';
      slot.tick = preserveState ? slot.tick : 0n;
      slot.state = 1;

      mountWasmWindow(slotIdx, layout);
      const flags = 1 | ((slot.prio & 3) << 2) | ((slot.abiVer & 3) << 4) | (slotIdx === focusedSlot ? (1 << 6) : 0);
      dk.call(DCMD.SLOT_SET, slotIdx, flags, slot.budgetUs);

      if (!meta.builtin) {
        registerAppInLibrary({
          id: slot.appId, label: slot.label, icon: slot.icon, unit: slot.unit,
          source, abiVer: slot.abiVer, certDigest: slot.certDigest, wcet: slot.wcet,
          builtin: false, bgAudio: slot.bgAudio,
        });
      }
      renderMonitorWindow();
      renderDock();
      return { ok: true, gate: 0, unit: slot.unit, abiVer: slot.abiVer, wcet: slot.wcet, certDigest: slot.certDigest };
    } finally {
      slot.loading = false;
    }
  }

  async function launchAppInSlot(slotIdx, appId, layout = {}) {
    if (!appId) { closeSlot(slotIdx); return { ok: true }; }
    const lib = appLibrary.get(appId);
    let src = lib ? lib.source : '';
    let meta = lib ? { ...lib } : WASM_BUILTIN.find(a => a.id === appId);
    if (!src) {
      src = await fetchBuiltinSource(appId);
      meta = appLibrary.get(appId);
    }
    notify('Certifying ' + (meta.label || appId) + '…', 'active');
    const res = await loadSourceIntoSlot(slotIdx, src, meta, false, layout);
    if (res.ok) notify('🔒 ' + (meta.label || res.unit) + ' verified & running (JOT-WASM-CERT/1)', 'ok');
    else notify('Refused: ' + res.reason, 'bad');
    return res;
  }

  function closeSlot(slotIdx) {
    const slot = slots[slotIdx];
    slot.state = 0;
    slot.mod = null; slot.inst = null; slot.fn = null;
    slot.appId = ''; slot.unit = ''; slot.label = 'Empty';
    slot.execUs = 0; slot.wcet = 0; slot.certDigest = '';
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, 0 | ((slot.prio & 3) << 2), slot.budgetUs);
    const w = windows.get('wasm-' + slotIdx);
    if (w) { w.el.remove(); windows.delete(w.id); }
    renderMonitorWindow();
    renderDock();
  }

  function togglePauseSlot(slotIdx) {
    const s = slots[slotIdx];
    if (!s || s.state === 0) return;
    s.state = s.state === 1 ? 2 : 1;
    const flags = s.state | ((s.prio & 3) << 2) | ((s.abiVer & 3) << 4) | (slotIdx === focusedSlot ? (1 << 6) : 0);
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, flags, s.budgetUs);
    const w = windows.get('wasm-' + slotIdx);
    if (w) {
      w.el.classList.toggle('paused-win', s.state === 2);
      const b = w.bodyEl.querySelector('[data-act="pause"]');
      if (b) b.textContent = s.state === 2 ? 'Resume' : 'Pause';
    }
    renderMonitorWindow();
  }

  function focusSlot(slotIdx) {
    focusedSlot = Math.max(0, Math.min(3, slotIdx));
    const s = slots[focusedSlot];
    if (dk && s) {
      const flags = s.state | ((s.prio & 3) << 2) | ((s.abiVer & 3) << 4) | (1 << 6);
      dk.call(DCMD.SLOT_SET, focusedSlot, flags, s.budgetUs);
    }
  }

  // ---- High-level App Launcher (handles both Native OS Apps & Verified Wasm Apps) ------------------------------
  async function openApp(appId, opts = {}) {
    if (appId === 'files') return openFilesWindow();
    if (appId === 'notes') return openNotesWindow(opts.path);
    if (appId === 'studio') return openStudioWindow(opts.path);
    if (appId === 'terminal') return openTerminalWindow();
    if (appId === 'ai') return openAiCreatorWindow();
    if (appId === 'monitor') return openMonitorWindow();
    // Wasm app: focus if already running, otherwise pick an empty slot (or recycle lowest priority)
    const already = slots.find(s => s.state > 0 && s.appId === appId);
    if (already) {
      const w = windows.get('wasm-' + already.idx);
      if (w) { w.minimized = false; w.el.hidden = false; focusWindow(w.id); renderDock(); return { ok: true, slot: already.idx }; }
    }
    const empty = slots.find(s => s.state === 0);
    const dst = empty ? empty.idx : 3;
    return launchAppInSlot(dst, appId, opts);
  }

  // ---- Built-in Native OS Windows: Files, Notes, Code Studio, Terminal, AI Creator, System Monitor -------------
  function openFilesWindow() {
    const win = createOrFocusWindow({ id: 'files', appId: 'files', kind: 'native', title: 'Files', icon: '📁', w: 560, h: 390, x: 110, y: 26 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="app-toolbar">' +
          '<button type="button" class="ghost xs" id="fl-up">↑ Up</button>' +
          '<code id="fl-cwd" class="fl-cwd">/home/Documents</code>' +
          '<span class="spacer"></span>' +
          '<button type="button" class="xs" id="fl-new-txt">+ New Note</button>' +
          '<button type="button" class="xs" id="fl-new-jots">+ New .jots App</button>' +
        '</div>' +
        '<div class="fl-split">' +
          '<aside class="fl-side" id="fl-dirs"></aside>' +
          '<div class="fl-list" id="fl-items"></div>' +
        '</div>';
      win.bodyEl.querySelector('#fl-up').onclick = () => {
        vfsCwd = normPath(vfsCwd + '/..', '/home') || '/home';
        if (vfsCwd === '/') vfsCwd = '/home';
        renderFilesWindow();
      };
      win.bodyEl.querySelector('#fl-new-txt').onclick = () => {
        const name = 'Note_' + (Object.keys(vfs).length + 1) + '.txt';
        const p = vfsWrite(vfsCwd + '/' + name, '# ' + name + '\n\n');
        activeNotePath = p;
        openNotesWindow(p);
      };
      win.bodyEl.querySelector('#fl-new-jots').onclick = () => {
        const n = Object.keys(vfs).filter(k => k.endsWith('.jots')).length + 1;
        const unit = 'my_app_' + n;
        const p = vfsWrite('/home/Projects/' + unit + '.jots', STARTER_JOTS.replaceAll('rainbow_pad', unit));
        activeStudioPath = p;
        openStudioWindow(p);
      };
    }
    renderFilesWindow();
    return win;
  }

  function renderFilesWindow() {
    const dirsEl = $('fl-dirs'), itemsEl = $('fl-items'), cwdEl = $('fl-cwd');
    if (!dirsEl || !itemsEl) return;
    if (cwdEl) cwdEl.textContent = vfsCwd;
    dirsEl.replaceChildren(...vfsDirs().map(d => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'fl-dir-btn' + (d === vfsCwd ? ' on' : '');
      b.textContent = '📁 ' + d.replace(/^\/home\/?/, 'home/');
      b.onclick = () => { vfsCwd = d; renderFilesWindow(); };
      return b;
    }));
    const listed = vfsList(vfsCwd);
    const rows = [];
    for (const d of listed.dirs) {
      const row = document.createElement('div');
      row.className = 'fl-row';
      row.innerHTML = '<span>📁 <b>' + d + '</b></span><span class="dim">folder</span>';
      row.onclick = () => { vfsCwd = normPath(vfsCwd + '/' + d, '/home'); renderFilesWindow(); };
      rows.push(row);
    }
    for (const f of listed.files) {
      const row = document.createElement('div');
      row.className = 'fl-row';
      const ico = f.name.endsWith('.jots') ? '⚡' : '📄';
      row.innerHTML = '<span>' + ico + ' <b>' + f.name + '</b></span><span class="dim">' + f.bytes + ' B</span>';
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'ghost xs'; del.textContent = '✕';
      del.onclick = e => { e.stopPropagation(); vfsDelete(f.path); saveVault(true); };
      row.appendChild(del);
      row.onclick = () => {
        if (f.name.endsWith('.jots')) openStudioWindow(f.path);
        else openNotesWindow(f.path);
      };
      rows.push(row);
    }
    if (!rows.length) {
      const empty = document.createElement('p');
      empty.className = 'dim'; empty.style.padding = '12px';
      empty.textContent = 'Folder is empty.';
      rows.push(empty);
    }
    itemsEl.replaceChildren(...rows);
  }

  function openNotesWindow(path) {
    if (path) activeNotePath = path;
    const win = createOrFocusWindow({ id: 'notes', appId: 'notes', kind: 'native', title: 'Notes', icon: '📝', w: 520, h: 400, x: 150, y: 54 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="app-toolbar">' +
          '<select id="nt-file" class="os-sel"></select>' +
          '<button type="button" class="primary xs" id="nt-save">Save (Vault)</button>' +
          '<span id="nt-meta" class="dim xs-note"></span>' +
        '</div>' +
        '<textarea id="nt-text" class="nt-area" spellcheck="false"></textarea>';
      win.bodyEl.querySelector('#nt-file').onchange = e => {
        activeNotePath = e.target.value;
        const txt = vfsRead(activeNotePath) || '';
        $('nt-text').value = txt;
        $('nt-meta').textContent = txt.length + ' chars';
      };
      const doSave = async () => {
        vfsWrite(activeNotePath, $('nt-text').value);
        const r = await saveVault(true);
        $('nt-meta').textContent = r.ok ? 'Saved & SHA-256 sealed' : 'Saved to VFS';
        notify('Saved ' + activeNotePath + ' to SHA-256 Vault', 'ok');
      };
      win.bodyEl.querySelector('#nt-save').onclick = doSave;
      win.bodyEl.querySelector('#nt-text').onkeydown = e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); doSave(); }
      };
      win.bodyEl.querySelector('#nt-text').oninput = () => {
        $('nt-meta').textContent = $('nt-text').value.length + ' chars (unsaved)';
      };
    }
    const sel = $('nt-file');
    const docs = Object.keys(vfs).filter(k => !k.endsWith('.jots')).sort();
    if (sel) {
      sel.replaceChildren(...docs.map(p => Object.assign(document.createElement('option'), { value: p, textContent: p })));
      if (!docs.includes(activeNotePath) && docs.length) activeNotePath = docs[0];
      sel.value = activeNotePath;
    }
    if ($('nt-text')) {
      const txt = vfsRead(activeNotePath) || '';
      $('nt-text').value = txt;
      if ($('nt-meta')) $('nt-meta').textContent = txt.length + ' chars';
    }
    return win;
  }

  function refreshStudioFileList() {
    const sel = $('st-file');
    if (!sel) return;
    const files = Object.keys(vfs).filter(k => k.endsWith('.jots')).sort();
    sel.replaceChildren(...files.map(p => Object.assign(document.createElement('option'), { value: p, textContent: p })));
    if (files.includes(activeStudioPath)) sel.value = activeStudioPath;
  }

  function openStudioWindow(path) {
    if (path) activeStudioPath = path;
    const win = createOrFocusWindow({ id: 'studio', appId: 'studio', kind: 'native', title: 'Code Studio (.jots IDE)', icon: '💻', w: 690, h: 490, x: 200, y: 40 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="app-toolbar">' +
          '<select id="st-file" class="os-sel"></select>' +
          '<button type="button" class="xs" id="st-verify">Verify (SMT)</button>' +
          '<button type="button" class="primary xs" id="st-run">Build &amp; Run Window</button>' +
          '<button type="button" class="good xs" id="st-install">Install to Desktop</button>' +
          '<button type="button" class="ghost xs" id="st-save">Save</button>' +
        '</div>' +
        '<textarea id="st-code" class="st-code" spellcheck="false"></textarea>' +
        '<pre id="st-out" class="st-out">Ready — edit any .jots app and click "Build & Run Window" to compile via jotc_wasm.wasm and launch live.</pre>';
      win.bodyEl.querySelector('#st-file').onchange = e => {
        activeStudioPath = e.target.value;
        $('st-code').value = vfsRead(activeStudioPath) || '';
      };
      win.bodyEl.querySelector('#st-save').onclick = async () => {
        vfsWrite(activeStudioPath, $('st-code').value);
        await saveVault(true);
        $('st-out').textContent = 'Saved ' + activeStudioPath + ' to SHA-256 Vault.';
      };
      win.bodyEl.querySelector('#st-verify').onclick = async () => {
        const src = $('st-code').value;
        $('st-out').textContent = 'Running pure-.jots jotverify.wasm (IR + SMT)…';
        const b = await askFn('build', { source: src }, 60000);
        if (!b.verify.ok) {
          $('st-out').textContent = 'REJECTED by jotverify.wasm:\n' + b.verify.reason;
        } else {
          const s = b.smt ? (b.smt.proved + '/' + b.smt.queries + ' SMT proved') : 'verified';
          $('st-out').textContent = 'VERIFIED in ' + b.verify.ms.toFixed(1) + ' ms (' + s + ') · Wasm ' + (b.wasm ? b.wasm.length + ' B' : 'n/a');
        }
      };
      const runFromStudio = async install => {
        const src = $('st-code').value;
        vfsWrite(activeStudioPath, src);
        $('st-out').textContent = 'Proving & compiling with jotverify.wasm -> jotc_wasm.wasm -> JOT-WASM-CERT/1…';
        const unitM = /^@unit\s+(\S+)/m.exec(src);
        const unit = unitM ? unitM[1] : 'custom_app';
        const empty = slots.find(s => s.state === 0);
        const dst = empty ? empty.idx : 3;
        const res = await loadSourceIntoSlot(dst, src, {
          id: 'user:' + unit, label: unit, icon: '⚡', unit, builtin: false,
        }, false);
        if (res.ok) {
          $('st-out').textContent = 'LAUNCHED ' + res.unit + ' (ABI v' + res.abiVer + ', WCET ' + res.wcet.toLocaleString('en') + ', cert ' + res.certDigest.slice(0, 16) + '…)';
          if (install) {
            await saveVault(true);
            notify('Installed ' + res.unit + ' onto Desktop & Dock!', 'ok');
          }
        } else {
          $('st-out').textContent = 'REFUSED (gate ' + res.gate + '):\n' + res.reason;
        }
      };
      win.bodyEl.querySelector('#st-run').onclick = () => runFromStudio(false);
      win.bodyEl.querySelector('#st-install').onclick = () => runFromStudio(true);
    }
    refreshStudioFileList();
    if ($('st-code')) $('st-code').value = vfsRead(activeStudioPath) || STARTER_JOTS;
    return win;
  }

  async function runTerminalCommand(rawLine) {
    const line = String(rawLine || '').trim();
    if (!line) return '';
    const parts = line.match(/(?:[^\s"]+|"[^"]*")+/g) || [];
    const cmd = (parts[0] || '').toLowerCase();
    const args = parts.slice(1).map(a => a.replace(/^"|"$/g, ''));

    if (cmd === 'help') {
      return [
        'jot OS Shell commands:',
        '  ls [dir]           List files in persistent VFS',
        '  cd <dir> | pwd     Change / show directory',
        '  cat <file>         Show file contents',
        '  touch <file>       Create empty file',
        '  rm <file>          Remove file',
        '  ps                 List live Wasm processes from jot_os_desk.wasm',
        '  verify <file.jots> Formally verify .jots via jotverify.wasm',
        '  run <app|file>     Certify & launch app window (music, breakout, synth, calc, or .jots)',
        '  ipc [grant|revoke|forge]  Operate shared bare-metal Capability IPC',
        '  vault [save|verify|tamper] Operate pure-.jots SHA-256 Vault',
        '  neofetch | uname   Show jot OS kernel info',
        '  clear              Clear terminal',
      ].join('\n');
    }
    if (cmd === 'pwd') return termCwd;
    if (cmd === 'ls') {
      const l = vfsList(args[0] ? normPath(args[0], termCwd) : termCwd);
      return l.dirs.map(d => d + '/').concat(l.files.map(f => f.name + '  (' + f.bytes + ' B)')).join('\n') || '(empty)';
    }
    if (cmd === 'cd') {
      const target = normPath(args[0] || '/home', termCwd);
      termCwd = target === '/' ? '/home' : target;
      return termCwd;
    }
    if (cmd === 'cat') {
      if (!args[0]) return 'usage: cat <file>';
      const txt = vfsRead(normPath(args[0], termCwd));
      return txt === null ? 'cat: not found: ' + args[0] : txt;
    }
    if (cmd === 'touch') {
      if (!args[0]) return 'usage: touch <file>';
      const p = vfsWrite(normPath(args[0], termCwd), '');
      return 'created ' + p;
    }
    if (cmd === 'rm') {
      if (!args[0]) return 'usage: rm <file>';
      return vfsDelete(normPath(args[0], termCwd)) ? 'removed ' + args[0] : 'rm: not found: ' + args[0];
    }
    if (cmd === 'ps') {
      const hdr = 'SLOT  STATE    PRIO  ABI  EXEC_US  WCET        UNIT';
      const rows = slots.map(s =>
        '  ' + s.idx + '   ' + (s.state === 1 ? 'RUN     ' : s.state === 2 ? 'PAUSE   ' : 'EMPTY   ') +
        ' P' + s.prio + '    v' + s.abiVer + '   ' + String(s.execUs).padStart(5) + '    ' +
        String(s.wcet || 0).padEnd(11) + ' ' + (s.unit || '-')
      );
      return [hdr, ...rows].join('\n');
    }
    if (cmd === 'verify') {
      if (!args[0]) return 'usage: verify <file.jots>';
      const src = vfsRead(normPath(args[0], termCwd));
      if (!src) return 'verify: file not found: ' + args[0];
      const b = await askFn('build', { source: src }, 60000);
      if (!b.verify.ok) return 'REJECTED: ' + b.verify.reason;
      const smt = b.smt ? (b.smt.proved + '/' + b.smt.queries + ' SMT proved') : 'OK';
      return 'VERIFIED ' + args[0] + ' (' + smt + ', ' + b.verify.ms.toFixed(1) + ' ms, wasm ' + (b.wasm ? b.wasm.length : 0) + ' B)';
    }
    if (cmd === 'run') {
      if (!args[0]) return 'usage: run <music|breakout|synth|calc|file.jots>';
      const arg = args[0];
      if (WASM_BUILTIN.some(a => a.id === arg) || NATIVE_APPS.some(a => a.id === arg) || appLibrary.has(arg)) {
        await openApp(arg);
        return 'launched ' + arg;
      }
      const src = vfsRead(normPath(arg, termCwd));
      if (!src) return 'run: unknown app or file: ' + arg;
      const unitM = /^@unit\s+(\S+)/m.exec(src);
      const unit = unitM ? unitM[1] : 'term_app';
      const empty = slots.find(s => s.state === 0);
      const res = await loadSourceIntoSlot(empty ? empty.idx : 3, src, { id: 'user:' + unit, label: unit, icon: '⚡', unit, builtin: false }, false);
      return res.ok ? 'VERIFIED & LAUNCHED ' + res.unit + ' (cert ' + res.certDigest.slice(0, 16) + ')' : 'REFUSED: ' + res.reason;
    }
    if (cmd === 'ipc') {
      const sub = (args[0] || 'status').toLowerCase();
      if (sub === 'grant') {
        const src = Number(args[1] || 0), dst = Number(args[2] || 1);
        const tok = grantIpcRoute(0, src, dst);
        return 'granted ep0 ' + src + ' -> ' + dst + ' token=' + tok;
      }
      if (sub === 'revoke') { const c = revokeIpcRoute(0); return 'revoked ep0 (' + c + ' tokens)'; }
      if (sub === 'forge') { const f = testForgedIpc(0); return 'forge audit refused=' + f.refused + ' total_refused=' + f.refusedCount + ' pmm_in_use=' + f.pmmInUse; }
      return 'IPC delivered=' + dk.num(DW.ipcDelivered) + ' refused=' + dk.num(DW.ipcRefused) + ' pmm_in_use=' + dk.num(DW.pmmInUse);
    }
    if (cmd === 'vault') {
      const sub = (args[0] || 'status').toLowerCase();
      if (sub === 'save') { const r = await saveVault(false); return r.ok ? 'SEALED sha256=' + r.sha256 : 'FAIL: ' + r.reason; }
      if (sub === 'verify') { const r = await restoreVault(false); return r.ok ? 'VERIFIED sha256=' + r.sha256 : 'FAIL: ' + r.reason; }
      if (sub === 'tamper') { const r = await tamperVaultAudit(); return 'tamper_rejected=' + r.rejected + ' bad_count=' + r.vaultBad; }
      return 'vault verified=' + lastVaultInfo.verified + ' sha256=' + (lastVaultInfo.sha256 || 'none');
    }
    if (cmd === 'uname') return 'jot OS 4.15B wasm32-jot-microkernel (zero-LLVM, JOT-WASM-CERT/1)';
    if (cmd === 'date') return new Date().toLocaleString();
    if (cmd === 'neofetch') {
      return [
        '   ◈ jot OS 4.15B (Zero-Trust Intelligent Browser OS)',
        '   Kernel:   pure-.jots jot_os_desk.wasm (digest ' + (dk ? dk.word(DW.digest).toString(16).padStart(16, '0') : '-') + ')',
        '   Verifier: jotverify.wasm (SMT) + JOT-WASM-CERT/1 (zero_alloc)',
        '   Apps:     ' + dk.num(DW.activeSlots) + '/4 Wasm windows · 9 verified stdlib VFS modules',
        '   Vault:    ' + (lastVaultInfo.verified ? 'SHA-256 Verified (' + lastVaultInfo.sha256.slice(0, 12) + '…)' : 'Ready'),
      ].join('\n');
    }
    return 'jot-sh: unknown command: ' + cmd + ' (try "help")';
  }

  function openTerminalWindow() {
    const win = createOrFocusWindow({ id: 'terminal', appId: 'terminal', kind: 'native', title: 'Terminal', icon: '⌨️', w: 590, h: 380, x: 240, y: 120 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<pre id="tm-out" class="tm-out">jot OS Shell 4.15B — type "help", "neofetch", "ps", "ls", or "run music".\n</pre>' +
        '<form id="tm-form" class="tm-form"><span id="tm-prompt" class="tm-prompt">jot:/home$</span><input id="tm-in" type="text" autocomplete="off" spellcheck="false" placeholder="Enter command…"></form>';
      const out = win.bodyEl.querySelector('#tm-out');
      const inp = win.bodyEl.querySelector('#tm-in');
      const prm = win.bodyEl.querySelector('#tm-prompt');
      win.bodyEl.querySelector('#tm-form').onsubmit = async ev => {
        ev.preventDefault();
        const line = inp.value.trim();
        inp.value = '';
        if (!line) return;
        termHistory.push(line);
        if (line.toLowerCase() === 'clear') { out.textContent = ''; return; }
        out.textContent += '\n' + prm.textContent + ' ' + line + '\n';
        const res = await runTerminalCommand(line);
        if (res) out.textContent += res + '\n';
        prm.textContent = 'jot:' + termCwd + '$';
        out.scrollTop = out.scrollHeight;
      };
    }
    setTimeout(() => { const inp = $('tm-in'); if (inp) inp.focus(); }, 20);
    return win;
  }

  function openAiCreatorWindow() {
    const win = createOrFocusWindow({ id: 'ai', appId: 'ai', kind: 'native', title: 'AI App Creator (0 API Key)', icon: '✨', w: 500, h: 420, x: 300, y: 70 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="ai-win">' +
          '<p class="desk-intro" style="margin:0">作りたいアプリを自然な言葉で入力すると、ローカル AI が純 <code>.jots</code> コードを合成し、数学的検証（SMT＋<code>JOT-WASM-CERT/1</code>）を通ったものだけをデスクトップへ即インストールします。</p>' +
          '<div class="ai-chips">' +
            '<button type="button" class="xs" data-p="Interactive bouncing neon balls physics sandbox with mouse gravity">Bouncing Physics</button>' +
            '<button type="button" class="xs" data-p="Digital Pomodoro 25-minute countdown timer with Start Pause Reset buttons">Pomodoro Timer</button>' +
            '<button type="button" class="xs" data-p="Simple pixel drawing canvas with 4 color palette buttons and Clear button">Pixel Paint</button>' +
            '<button type="button" class="xs" data-p="Retro arcade snake game controlled with arrow keys and score counter">Snake Game</button>' +
          '</div>' +
          '<form id="ai-win-form" class="ai-win-form">' +
            '<textarea id="ai-win-prompt" rows="3" placeholder="例: マウスでお絵かきできるシンプルなペイントアプリを作って…"></textarea>' +
            '<div class="ai-win-actions">' +
              '<span id="ai-win-status" class="dim xs-note">Ready</span>' +
              '<button type="submit" class="primary small" id="ai-win-go">Create &amp; Install App</button>' +
            '</div>' +
          '</form>' +
          '<pre id="ai-win-log" class="st-out">Tip: Start with scripts\\run_os_demo.ps1 to connect your local claude / codex / gemini subscription CLI with 0 API keys (or configure BYOK in Creative Brain -> AI Settings).</pre>' +
        '</div>';
      win.bodyEl.querySelectorAll('[data-p]').forEach(b => {
        b.onclick = () => { $('ai-win-prompt').value = b.dataset.p; };
      });
      win.bodyEl.querySelector('#ai-win-form').onsubmit = async ev => {
        ev.preventDefault();
        const prompt = $('ai-win-prompt').value.trim();
        if (!prompt) return;
        $('ai-win-go').disabled = true;
        $('ai-win-log').textContent = 'Synthesizing with Subscription AI + counterexample repair…\n';
        try {
          const r = await createAppWithAi(prompt);
          $('ai-win-log').textContent += r.ok
            ? 'SUCCESS: Certified & installed "' + r.unit + '" in ' + r.rounds + ' round(s)!'
            : 'FAILED after ' + r.rounds + ' round(s): ' + r.reason;
        } finally {
          $('ai-win-go').disabled = false;
        }
      };
    }
    return win;
  }

  function openMonitorWindow() {
    const win = createOrFocusWindow({ id: 'monitor', appId: 'monitor', kind: 'native', title: 'System Monitor & Security', icon: '📊', w: 700, h: 500, x: 260, y: 44 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="mon-wrap">' +
          '<div class="desk-kpis">' +
            '<div><dt>WINDOWS</dt><dd id="desk-kpi-active">0 / 4</dd></div>' +
            '<div><dt>FRAME RATE</dt><dd id="desk-kpi-fps">0 FPS · 0 dropped</dd></div>' +
            '<div><dt>SCHED SWITCHES</dt><dd id="desk-kpi-sched">0</dd></div>' +
            '<div><dt>CAPABILITY IPC</dt><dd id="desk-kpi-ipc">0 ok / 0 refused</dd></div>' +
            '<div><dt>PMM FRAMES</dt><dd id="desk-kpi-pmm">0 / 64</dd></div>' +
            '<div><dt>TOTAL EXEC</dt><dd id="desk-kpi-exec">0 us</dd></div>' +
          '</div>' +
          '<p id="desk-status" class="desk-banner-msg">Kernel healthy.</p>' +
          '<div id="desk-esc-alert" class="desk-esc-alert" hidden><span id="desk-esc-msg"></span><button id="desk-esc-go" type="button" class="primary xs">Optimize with AI (System 2)</button></div>' +
          '<div class="mon-sec">' +
            '<h3>Live Wasm Tasks (jot_os_desk.wasm · os_sched_ipc.jots)</h3>' +
            '<div id="mon-procs" class="mon-procs"></div>' +
          '</div>' +
          '<div class="mon-split">' +
            '<div class="mon-sec">' +
              '<h3>Capability IPC &amp; Security Demo</h3>' +
              '<div class="ipc-row"><b>ep0</b> <select id="desk-ipc-src-0"><option value="0">Slot 0</option><option value="1">Slot 1</option><option value="2">Slot 2</option><option value="3">Slot 3</option></select> → <select id="desk-ipc-dst-0"><option value="0">Slot 0</option><option value="1" selected>Slot 1</option><option value="2">Slot 2</option><option value="3">Slot 3</option></select> <button id="desk-ipc-toggle-0" type="button" class="xs">Grant Cap</button></div>' +
              '<p id="desk-ipc-st-0" class="dim xs-note">Disconnected</p>' +
              '<div class="mcp-row"><button id="desk-ipc-forge" type="button" class="warn-btn xs">Test Forged IPC Attack</button><button id="mon-open-opt" type="button" class="xs">Open Self-Optimizer Lab</button></div>' +
            '</div>' +
            '<div class="mon-sec">' +
              '<h3>SHA-256 Persistent Vault (lib/crypto.jots)</h3>' +
              '<div class="mcp-row">' +
                '<button id="desk-vault-save" type="button" class="primary xs">Seal &amp; Save</button>' +
                '<button id="desk-vault-restore" type="button" class="xs">Restore &amp; Verify</button>' +
                '<button id="desk-vault-tamper" type="button" class="warn-btn xs">Test 1-Bit Tamper</button>' +
                '<button id="desk-vault-clear" type="button" class="ghost xs">Clear</button>' +
              '</div>' +
              '<p id="mon-vault-meta" class="dim xs-note">Not sealed yet</p>' +
            '</div>' +
          '</div>' +
          '<div class="mon-sec"><h3>Microkernel Audit Log</h3><ol id="desk-log" class="log" style="max-height:110px"></ol></div>' +
        '</div>';
      win.bodyEl.querySelector('#desk-ipc-toggle-0').onclick = () => {
        if (ipcRoutes[0].active) revokeIpcRoute(0);
        else grantIpcRoute(0, Number($('desk-ipc-src-0').value), Number($('desk-ipc-dst-0').value));
      };
      win.bodyEl.querySelector('#desk-ipc-forge').onclick = () => testForgedIpc(0);
      win.bodyEl.querySelector('#desk-vault-save').onclick = () => saveVault(false);
      win.bodyEl.querySelector('#desk-vault-restore').onclick = () => restoreVault(false);
      win.bodyEl.querySelector('#desk-vault-tamper').onclick = () => tamperVaultAudit();
      win.bodyEl.querySelector('#desk-vault-clear').onclick = async () => {
        await storageClearVault();
        lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
        notify('Persistent Vault cleared.', '');
        renderMonitorWindow();
      };
      win.bodyEl.querySelector('#desk-esc-go').onclick = () => optimizeSlotWithAi(dk ? dk.num(DW.escSlot) : focusedSlot);
      win.bodyEl.querySelector('#mon-open-opt').onclick = () => { if (window.__jotSwitchTab) window.__jotSwitchTab('opt'); };
    }
    renderMonitorWindow();
    return win;
  }

  function renderMonitorWindow() {
    if (!dk) return;
    if ($('desk-kpi-active')) $('desk-kpi-active').textContent = dk.num(DW.activeSlots) + ' / 4';
    if ($('desk-kpi-fps')) $('desk-kpi-fps').textContent = deskFps + ' FPS · ' + deskDropped + ' dropped';
    if ($('desk-kpi-sched')) $('desk-kpi-sched').textContent = dk.num(DW.switches).toLocaleString('en');
    if ($('desk-kpi-ipc')) $('desk-kpi-ipc').textContent = dk.num(DW.ipcDelivered) + ' ok / ' + dk.num(DW.ipcRefused) + ' refused';
    if ($('desk-kpi-pmm')) $('desk-kpi-pmm').textContent = dk.num(DW.pmmInUse) + ' / 64';
    if ($('desk-kpi-exec')) $('desk-kpi-exec').textContent = dk.num(DW.totalExecUs) + ' us';

    const procs = $('mon-procs');
    if (procs) {
      procs.replaceChildren(...slots.map(s => {
        const row = document.createElement('div');
        row.className = 'mon-proc-row';
        row.innerHTML =
          '<span><b>#' + s.idx + '</b> ' + s.icon + ' ' + s.label + '</span>' +
          '<span class="dim">' + (s.state === 1 ? s.execUs + ' us · WCET ' + s.wcet.toLocaleString('en') : s.state === 2 ? 'paused' : 'empty') + '</span>';
        if (s.state > 0) {
          const b = document.createElement('button');
          b.type = 'button'; b.className = 'xs'; b.textContent = '⚡ AI Opt';
          b.onclick = () => optimizeSlotWithAi(s.idx);
          row.appendChild(b);
        }
        return row;
      }));
    }
    const r0 = ipcRoutes[0];
    if ($('desk-ipc-st-0')) {
      $('desk-ipc-st-0').textContent = r0.active
        ? 'GRANTED (Slot ' + r0.src + ' → Slot ' + r0.dst + ' · ' + dk.num(DW.ipcBase + 7) + ' msgs)'
        : 'Disconnected / Revoked';
    }
    if ($('desk-ipc-toggle-0')) $('desk-ipc-toggle-0').textContent = r0.active ? 'Revoke Cap' : 'Grant Cap';
    if ($('mon-vault-meta')) {
      $('mon-vault-meta').textContent = lastVaultInfo.verified
        ? 'SHA-256 VERIFIED: ' + lastVaultInfo.sha256.slice(0, 24) + '… (' + lastVaultInfo.apps + ' saved apps, ' + Object.keys(vfs).length + ' files)'
        : 'Unsaved (' + Object.keys(vfs).length + ' files in /home)';
    }
    if ($('os-bar-vault')) {
      $('os-bar-vault').textContent = lastVaultInfo.verified ? '🔒 Vault ' + lastVaultInfo.sha256.slice(0, 8) : '🔒 Save Vault';
      $('os-bar-vault').classList.toggle('active-pill', lastVaultInfo.verified);
    }
    const esc = dk.num(DW.escActive) === 1;
    if ($('desk-esc-alert')) {
      $('desk-esc-alert').hidden = !esc;
      if (esc) {
        const sl = dk.num(DW.escSlot);
        $('desk-esc-msg').textContent = 'Slot #' + sl + ' (' + slots[sl].label + ') over frame budget — System 2 ready';
      }
    }
    drainDeskLog();
  }

  function drainDeskLog() {
    if (!dk) return;
    const { total, lines } = dk.readLog();
    if (total === lastLogCount && $('desk-log') && $('desk-log').childElementCount > 0) return;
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

  // ---- Desktop Icons, Bottom Dock & Spotlight Quick Search -----------------------------------------------------
  function allDesktopItems() {
    const items = [
      ...NATIVE_APPS.map(a => ({ id: a.id, label: a.label, icon: a.icon, desc: a.desc, kind: 'native' })),
      ...WASM_BUILTIN.map(a => ({ id: a.id, label: a.label, icon: a.icon, desc: a.desc, kind: 'wasm' })),
    ];
    for (const a of appLibrary.values()) {
      if (!a.builtin) items.push({ id: a.id, label: a.label, icon: a.icon || '✨', desc: 'Verified custom .jots app', kind: 'wasm' });
    }
    return items;
  }

  function renderDesktopIcons() {
    const el = $('os-icons');
    if (!el) return;
    el.replaceChildren(...allDesktopItems().map(item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'os-icon';
      b.title = item.desc;
      b.innerHTML = '<span class="os-icon-glyph">' + item.icon + '</span><span class="os-icon-lbl"></span>';
      b.querySelector('.os-icon-lbl').textContent = item.label;
      b.onclick = () => openApp(item.id);
      return b;
    }));
  }

  function renderDock() {
    const el = $('os-dock');
    if (!el) return;
    const runningIds = new Set();
    for (const w of windows.values()) runningIds.add(w.appId);
    const items = allDesktopItems();
    el.replaceChildren(...items.map(item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'dock-item' + (runningIds.has(item.id) ? ' running' : '');
      b.title = item.label + ' — ' + item.desc;
      b.innerHTML = '<span class="dock-glyph">' + item.icon + '</span><span class="dock-dot"></span>';
      b.onclick = () => openApp(item.id);
      return b;
    }));
  }

  function toggleSpotlight(force) {
    const ov = $('os-spotlight');
    if (!ov) return;
    const show = typeof force === 'boolean' ? force : ov.hidden;
    ov.hidden = !show;
    if (show) {
      const inp = $('os-spot-in');
      inp.value = '';
      renderSpotlight('');
      setTimeout(() => inp.focus(), 10);
    }
  }

  function renderSpotlight(q) {
    const list = $('os-spot-list');
    if (!list) return;
    const query = String(q || '').trim().toLowerCase();
    const matches = allDesktopItems().filter(i => !query || i.label.toLowerCase().includes(query) || i.desc.toLowerCase().includes(query));
    list.replaceChildren(...matches.map(item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'spot-row';
      b.innerHTML = '<span>' + item.icon + ' <b>' + item.label + '</b></span><span class="dim">' + item.desc + '</span>';
      b.onclick = () => { toggleSpotlight(false); openApp(item.id); };
      return b;
    }));
  }

  // ---- Capability IPC & Vault Operations -----------------------------------------------------------------------
  function grantIpcRoute(ep, src, dst) {
    if (!dk) return 0n;
    const tok = dk.call(DCMD.IPC_GRANT, ep, src, dst);
    ipcRoutes[ep] = { ep, active: tok !== 0n, src, dst, token: tok, lastVal: 0n, count: 0 };
    notify('Capability IPC granted ep' + ep + ': Slot ' + src + ' → Slot ' + dst, 'ok');
    renderMonitorWindow();
    return tok;
  }

  function revokeIpcRoute(ep) {
    if (!dk) return 0n;
    const cnt = dk.call(DCMD.IPC_REVOKE, ep, 0, 0);
    ipcRoutes[ep].active = false;
    ipcRoutes[ep].token = 0n;
    notify('Capability IPC revoked ep' + ep + ' (' + cnt + ' tokens invalidated)', '');
    renderMonitorWindow();
    return cnt;
  }

  function testForgedIpc(ep = 0) {
    if (!dk) return { refused: false };
    const route = ipcRoutes[ep];
    const attacker = (route.src + 2) & 3;
    const fakeTok = route.token || 99n;
    const before = dk.num(DW.ipcRefused);
    const ret = dk.call(DCMD.IPC_FORGE, ep, attacker, fakeTok);
    const after = dk.num(DW.ipcRefused);
    const pmm = dk.num(DW.pmmInUse);
    const refused = ret === 0n && after > before && pmm === 0;
    notify(refused ? '🛡 SECURITY PASS: Forged IPC attack REFUSED by os_cap_check (0 frames leaked)' : 'Unexpected forge result', refused ? 'ok' : 'bad');
    renderMonitorWindow();
    return { refused, ret: Number(ret), refusedCount: after, pmmInUse: pmm };
  }

  function buildVaultPayload() {
    const savedApps = [];
    for (const a of appLibrary.values()) {
      if (!a.builtin) {
        savedApps.push({ id: a.id, label: a.label, icon: a.icon, unit: a.unit, source: a.source, abiVer: a.abiVer, certDigest: a.certDigest, wcet: a.wcet });
      }
    }
    const brain = window.jotAiBridge && window.jotAiBridge.exportBrainVault ? window.jotAiBridge.exportBrainVault() : null;
    const opt = window.jotOpt && window.jotOpt.exportVaultState ? window.jotOpt.exportVaultState() : null;
    return {
      schema: 'jot.os.vault/1',
      savedAt: Date.now(),
      focusedSlot,
      vfs,
      slots: slots.map(s => ({ idx: s.idx, state: s.state, prio: s.prio, budgetUs: s.budgetUs, appId: s.appId })),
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
      notify('Vault payload exceeds 128 KiB limit (' + bytes.length + ' B)', 'bad');
      return { ok: false, reason: 'too large' };
    }
    const n = dk.writeVaultPayload(bytes);
    dk.call(DCMD.VAULT_SEAL, n, 0, 0);
    const sha256 = dk.readSha256Hex();
    await storagePutVault({ payload: payloadStr, sha256 });
    lastVaultInfo = {
      verified: true, sha256, savedAt: obj.savedAt,
      apps: obj.savedApps.length,
      elites: (obj.brain ? obj.brain.elites.length : 0) + (obj.opt ? obj.opt.archive.length : 0),
    };
    if (!quiet) notify('🔒 Workspace & /home files sealed by SHA-256 (' + sha256.slice(0, 12) + '…)', 'ok');
    renderMonitorWindow();
    return { ok: true, sha256, bytes: n, apps: obj.savedApps.length, elites: lastVaultInfo.elites };
  }

  async function restoreVault(quiet = false) {
    if (!dk) return { ok: false, reason: 'kernel not ready' };
    const rec = await storageGetVault();
    if (!rec) return { ok: false, reason: 'empty' };
    const bytes = enc.encode(rec.payload);
    if (bytes.length > 131072 || !dk.writeSha256Hex(rec.sha256)) return { ok: false, reason: 'malformed' };
    const n = dk.writeVaultPayload(bytes);
    if (dk.call(DCMD.VAULT_VERIFY, n, 0, 0) !== 1n) {
      lastVaultInfo.verified = false;
      notify('🛡 VAULT TAMPER REJECTED by pure-.jots SHA-256!', 'bad');
      renderMonitorWindow();
      return { ok: false, reason: 'tamper_rejected' };
    }
    const obj = JSON.parse(rec.payload);
    if (obj.schema !== 'jot.os.vault/1') return { ok: false, reason: 'bad_schema' };
    if (obj.vfs && typeof obj.vfs === 'object') vfs = { ...defaultVfs(), ...obj.vfs };
    if (Array.isArray(obj.savedApps)) {
      for (const a of obj.savedApps) registerAppInLibrary({ ...a, builtin: false });
    }
    if (obj.brain && window.jotAiBridge && window.jotAiBridge.importBrainVault) window.jotAiBridge.importBrainVault(obj.brain);
    if (obj.opt && window.jotOpt && window.jotOpt.importVaultState) window.jotOpt.importVaultState(obj.opt);
    if (Array.isArray(obj.slots)) {
      const positions = [{ x: 118, y: 24 }, { x: 496, y: 24 }, { x: 874, y: 24 }, { x: 260, y: 90 }];
      for (const s of obj.slots) {
        if (s.idx < 0 || s.idx > 3) continue;
        slots[s.idx].prio = s.prio;
        slots[s.idx].budgetUs = s.budgetUs || 4000;
        if (s.appId && s.state > 0) {
          await launchAppInSlot(s.idx, s.appId, positions[s.idx]);
          if (s.state === 2) togglePauseSlot(s.idx);
        } else closeSlot(s.idx);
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
      verified: true, sha256: rec.sha256, savedAt: obj.savedAt || Date.now(),
      apps: Array.isArray(obj.savedApps) ? obj.savedApps.length : 0,
      elites: (obj.brain && obj.brain.elites ? obj.brain.elites.length : 0) + (obj.opt && obj.opt.archive ? obj.opt.archive.length : 0),
    };
    if (!quiet) notify('🔒 Restored & SHA-256 verified workspace (' + rec.sha256.slice(0, 12) + '…)', 'ok');
    renderFilesWindow();
    renderMonitorWindow();
    return { ok: true, sha256: rec.sha256, restoredApps: lastVaultInfo.apps, elites: lastVaultInfo.elites };
  }

  async function tamperVaultAudit() {
    if (!dk) return { rejected: false };
    let rec = await storageGetVault();
    if (!rec) { await saveVault(true); rec = await storageGetVault(); }
    const bytes = enc.encode(rec.payload).slice();
    bytes[Math.floor(bytes.length / 2)] ^= 1;
    dk.writeSha256Hex(rec.sha256);
    const n = dk.writeVaultPayload(bytes);
    const before = dk.num(DW.vaultBad);
    const ok = dk.call(DCMD.VAULT_VERIFY, n, 0, 0);
    const after = dk.num(DW.vaultBad);
    const rejected = ok === 0n && after > before;
    notify(rejected ? '🛡 SECURITY PASS: 1-bit tampered Vault REJECTED by pure-.jots SHA-256!' : 'Tamper check failed', rejected ? 'ok' : 'bad');
    renderMonitorWindow();
    return { rejected, vaultBad: after };
  }

  // ---- System 2: Create or Optimize App with Subscription AI (0 API key) ---------------------------------------
  async function createAppWithAi(promptText, targetSlot = -1) {
    const bridge = window.jotAiBridge;
    if (!bridge) return { ok: false, reason: 'AI bridge unavailable' };
    const cfg = bridge.readAiConfig();
    if (!cfg.model) return { ok: false, reason: 'No AI model ready (launch via scripts\\run_os_demo.ps1 for 0-API-key Subscription CLI)' };
    let dst = targetSlot;
    if (dst < 0 || dst > 3) {
      const empty = slots.find(s => s.state === 0);
      dst = empty ? empty.idx : 3;
    }
    notify('✨ AI (' + cfg.model + ') building verified app…', 'active');
    const evalCandidate = async src => {
      const built = await askFn('build', { source: src }, 60000);
      if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
      if (!adm.abi || !adm.abi.ok || !adm.module) return { ok: false, gate: 4, reason: adm.abi ? adm.abi.reason : 'ABI failed', diagnostics: [] };
      return { ok: true, gate: 0, reason: '', diagnostics: [], module: adm.module, cert: adm.cert.json, telemetry: adm.telemetry, source: src };
    };
    const res = await bridge.runAiRepairLoop({
      config: cfg,
      maxRounds: cfg.maxRounds || 5,
      prompt: 'Target Practical App ABI v2 (256x256 + Keyboard + Audio) using lib/gfx2d.jots and lib/ui.jots when helpful. User request: ' + promptText,
      wcetBudget: 80000000,
      evaluate: evalCandidate,
      onStep: st => notify('✨ AI Round ' + st.round + ': ' + st.status + (st.reason ? ' (' + st.reason + ')' : ''), st.status === 'VERIFIED' ? 'ok' : 'active'),
    });
    if (res.ok && res.source) {
      const unitM = /^@unit\s+(\S+)/m.exec(res.source);
      const unit = unitM ? unitM[1] : ('ai_app_' + (Date.now() % 10000));
      vfsWrite('/home/Projects/' + unit + '.jots', res.source);
      const mounted = await loadSourceIntoSlot(dst, res.source, { id: 'ai:' + unit, label: unit, icon: '✨', unit, builtin: false }, false);
      if (mounted.ok) {
        await saveVault(true);
        notify('✨ Installed "' + unit + '" onto Desktop & Dock in ' + res.rounds + ' round(s)!', 'ok');
        return { ok: true, slot: dst, unit, rounds: res.rounds };
      }
    }
    notify('AI could not certify app: ' + (res.reason || 'rejected'), 'bad');
    return { ok: false, rounds: res.rounds || 0, reason: res.reason || 'rejected' };
  }

  async function optimizeSlotWithAi(slotIdx, customConfig = null) {
    const slot = slots[slotIdx];
    const bridge = window.jotAiBridge;
    if (!slot || !slot.source || !bridge) return { ok: false, reason: 'slot is empty' };
    const cfg = customConfig || bridge.readAiConfig();
    if (!cfg.model) return { ok: false, reason: 'No AI model ready' };
    notify('⚡ System 2 optimizing ' + slot.label + ' via ' + cfg.model + '…', 'active');
    const optPrompt = [
      'Optimize this live jot OS app (.jots) for lower frame latency and WCET while preserving its exact ABI v' + slot.abiVer + ' signature and behavior.',
      'Current exec: ' + slot.execUs + ' us, WCET: ' + slot.wcet + ' cycles. Keep @cap.grant(none) and req proof.zero_alloc(). Output ONLY the complete .jots unit.',
      '```jots', slot.source.trim(), '```',
    ].join('\n');
    const evalCandidate = async src => {
      const built = await askFn('build', { source: src }, 60000);
      if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
      if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
      const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
      if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
      if (!adm.abi || !adm.abi.ok || !adm.module) return { ok: false, gate: 4, reason: adm.abi ? adm.abi.reason : 'ABI failed', diagnostics: [] };
      return { ok: true, gate: 0, reason: '', diagnostics: [], module: adm.module, cert: adm.cert.json, telemetry: adm.telemetry, source: src };
    };
    const res = await bridge.runAiRepairLoop({
      config: cfg,
      maxRounds: cfg.maxRounds || 5,
      prompt: optPrompt,
      wcetBudget: Math.max(20000000, slot.wcet || 80000000),
      evaluate: evalCandidate,
      onStep: st => notify('⚡ Optimizing ' + slot.label + ' R' + st.round + ': ' + st.status, st.status === 'VERIFIED' ? 'ok' : 'active'),
    });
    if (res.ok && res.source) {
      const unitM = /^@unit\s+(\S+)/m.exec(res.source);
      const nextUnit = unitM ? unitM[1] : slot.unit;
      const mounted = await loadSourceIntoSlot(slotIdx, res.source, {
        id: 'opt:' + nextUnit, label: slot.label, icon: slot.icon, unit: nextUnit, builtin: false, bgAudio: slot.bgAudio,
      }, true);
      if (mounted.ok) {
        dk.call(DCMD.ESC_CLEAR, slotIdx, 0, 0);
        await saveVault(true);
        notify('⚡ Hot-swapped optimized ' + nextUnit + ' in ' + res.rounds + ' round(s) (state preserved)', 'ok');
        renderMonitorWindow();
        return { ok: true, slot: slotIdx, rounds: res.rounds, wcet: mounted.wcet, certDigest: mounted.certDigest };
      }
    }
    notify('Optimization rejected (active window untouched): ' + (res.reason || 'failed'), 'bad');
    return { ok: false, slot: slotIdx, rounds: res.rounds || 0, reason: res.reason || 'failed' };
  }

  // ---- 60 Hz Multitasking Frame Loop + Background Music Audio Mixer --------------------------------------------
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
    const audioBuffers = [];

    for (let i = 0; i < 4; i++) {
      const s = slots[i];
      if (s.state !== 1 || !s.fn) continue;
      const ipcSeq = dk.word(DW.slotBase + i * DW.slotStride + 11);
      if (ipcSeq > 0n) s.paramA = dk.word(DW.slotBase + i * DW.slotStride + 10) & 255n;

      const win = windows.get('wasm-' + i);
      const isFocusedWasm = win && focusedWinId === win.id && !win.minimized;
      const keys = isFocusedWasm ? keysMask : 0n;
      const t0 = performance.now();
      let ret = 0n;
      try {
        s.tick += 1n;
        if (s.abiVer === 2) {
          const ptr = (BigInt(s.mouse.down ? 1 : 0) << 32n) | (BigInt(s.mouse.y & 255) << 16n) | BigInt(s.mouse.x & 255);
          ret = BigInt.asUintN(64, s.fn(s.fbPtr, s.stPtr, s.auPtr, s.tick, ptr, keys, s.paramA, s.paramB));
          if (audioOn && s.auI32 && (isFocusedWasm || s.bgAudio)) audioBuffers.push(s.auI32);
        } else {
          ret = BigInt.asUintN(64, s.fn(s.tick, BigInt(s.mouse.x & 127), BigInt(s.mouse.y & 127), BigInt(s.mouse.down ? 1 : 0), s.paramA, s.paramB, s.stPtr, s.fbPtr));
        }
      } catch {
        s.state = 2;
      }
      const us = Math.max(1, Math.min(65535, Math.round((performance.now() - t0) * 1000)));
      s.execUs = us;
      s.lastRet = ret;
      execPacked |= BigInt(us) << BigInt(i * 16);
      if (s.ctx && s.img && s.fbU8 && (!win || !win.minimized)) {
        s.img.data.set(s.fbU8);
        s.ctx.putImageData(s.img, 0, 0);
      }

      for (const r of ipcRoutes) {
        if (r.active && r.src === i) {
          ipcActiveHint = 1n;
          const payload = (ret !== 0n ? ret : (s.tick * 7n + BigInt(s.mouse.x))) & 0xFFFFFFFFn;
          if ((s.tick % 15n) === 0n || ret !== r.lastVal) {
            if (dk.call(DCMD.IPC_SEND, r.ep, i, payload) === 1n) {
              r.lastVal = payload;
              r.count = dk.num(DW.ipcBase + r.ep * DW.ipcStride + 7);
            }
          }
        }
      }
    }

    if (audioBuffers.length) playMixedAudio(audioBuffers);
    dk.call(DCMD.TICK, execPacked, 16667n, ipcActiveHint);

    if ((dk.num(DW.ticks) & 15) === 0) {
      for (let i = 0; i < 4; i++) {
        const meta = $('desk-win-meta-' + i);
        if (meta && slots[i].state > 0) meta.textContent = slots[i].execUs + ' us · ABI v' + slots[i].abiVer;
      }
      renderMonitorWindow();
    }
    rafId = requestAnimationFrame(deskFrame);
  }

  function feedSystem1() {
    if (!dk || !deskActive) return;
    const tel = {
      ready_pct: dk.num(DW.telemetry + 0), starve_cnt: dk.num(DW.telemetry + 1),
      same_pct: dk.num(DW.telemetry + 2), rej_pct: dk.num(DW.telemetry + 3),
      hit_pct: dk.num(DW.telemetry + 4), regime: dk.num(DW.telemetry + 5),
      total_exec_us: dk.num(DW.telemetry + 6), active_slots: dk.num(DW.telemetry + 7),
    };
    const pill = $('os-bar-sys1');
    const rgName = REGIME_NAMES[tel.regime] || 'Balanced';
    let extra = '';
    if (window.jotOpt && window.jotOpt.feedLiveWorkload) {
      const rep = window.jotOpt.feedLiveWorkload(tel);
      if (rep && rep.speedup) extra = ' · ' + (rep.speedup / 100).toFixed(2) + 'x';
    }
    if (pill) pill.textContent = '⚡ ' + rgName + extra;
    const aiPill = $('os-bar-ai');
    if (aiPill && window.jotAiBridge) {
      const ready = window.jotAiBridge.isBridgeReady();
      const cfg = window.jotAiBridge.readAiConfig();
      aiPill.textContent = ready ? '✦ AI Ready (' + cfg.model.replace(/^cli:/, '') + ')' : '✦ AI Offline';
      aiPill.classList.toggle('active-pill', ready);
    }
  }

  function updateClock() {
    const el = $('os-bar-clock');
    if (!el) return;
    const d = new Date();
    el.textContent = String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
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

  function wireGlobalControls() {
    window.addEventListener('keydown', ev => {
      if (!deskActive) return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        toggleSpotlight();
        return;
      }
      if (ev.key === 'Escape' && $('os-spotlight') && !$('os-spotlight').hidden) {
        toggleSpotlight(false);
        return;
      }
      const tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const bit = mapKeyBit(ev.code);
      if (bit >= 0n) { keysMask |= (1n << bit); ev.preventDefault(); }
    });
    window.addEventListener('keyup', ev => {
      const bit = mapKeyBit(ev.code);
      if (bit >= 0n) keysMask &= ~(1n << bit);
    });

    if ($('os-menu-btn')) {
      $('os-menu-btn').onclick = e => {
        e.stopPropagation();
        const m = $('os-menu-pop');
        if (m) m.hidden = !m.hidden;
      };
      document.addEventListener('click', () => { const m = $('os-menu-pop'); if (m) m.hidden = true; });
    }
    if ($('os-menu-brain')) $('os-menu-brain').onclick = () => window.__jotSwitchTab && window.__jotSwitchTab('brain');
    if ($('os-menu-opt')) $('os-menu-opt').onclick = () => window.__jotSwitchTab && window.__jotSwitchTab('opt');
    if ($('os-menu-monitor')) $('os-menu-monitor').onclick = () => openApp('monitor');
    if ($('os-menu-save')) $('os-menu-save').onclick = () => saveVault(false);
    if ($('os-menu-shutdown')) $('os-menu-shutdown').onclick = () => { const b = $('shutdown'); if (b) b.click(); };

    if ($('os-bar-spot')) $('os-bar-spot').onclick = () => toggleSpotlight(true);
    if ($('os-bar-sound')) $('os-bar-sound').onclick = () => setAudioEnabled(!audioOn);
    if ($('os-bar-sys1')) $('os-bar-sys1').onclick = () => openApp('monitor');
    if ($('os-bar-vault')) $('os-bar-vault').onclick = () => saveVault(false);
    if ($('os-bar-ai')) $('os-bar-ai').onclick = () => openApp('ai');

    if ($('os-spot-in')) $('os-spot-in').oninput = e => renderSpotlight(e.target.value);
    if ($('os-spotlight')) $('os-spotlight').onclick = e => { if (e.target.id === 'os-spotlight') toggleSpotlight(false); };
  }

  async function initDesk(deskModule, ask) {
    if (initialized) { setActive(true); return; }
    askFn = ask;
    attachDeskKernel(await WebAssembly.instantiate(deskModule, { env: { __jot_cap_gate: () => 0n } }));
    const digest = dk.call(DCMD.BOOT).toString(16).padStart(16, '0');
    wireGlobalControls();
    renderDesktopIcons();
    renderDock();
    updateClock();
    if (!clockTimer) clockTimer = setInterval(updateClock, 15000);
    notify('Booting jot OS Desktop (kernel ' + digest + ')…', 'active');

    const restored = await restoreVault(true);
    if (!restored.ok) {
      // Familiar welcoming default layout: Music Player + Breakout + Notes (Welcome) + Calculator
      await launchAppInSlot(0, 'breakout', { x: 196, y: 20, w: 344, h: 396 });
      await launchAppInSlot(1, 'music',    { x: 556, y: 20, w: 344, h: 396 });
      await launchAppInSlot(2, 'calc',     { x: 916, y: 20, w: 320, h: 380 });
      openNotesWindow('/home/Documents/Welcome.txt');
      const nw = windows.get('notes');
      if (nw) { nw.x = 196; nw.y = 430; nw.w = 520; nw.h = 250; nw.el.style.left = nw.x + 'px'; nw.el.style.top = nw.y + 'px'; nw.el.style.width = nw.w + 'px'; nw.el.style.height = nw.h + 'px'; }
      grantIpcRoute(0, 0, 1);
      focusWindow('wasm-0');
      notify('Welcome to jot OS! Click 🔊 Sound ON to listen to Music Player while working or playing.', 'ok');
    } else {
      notify('Welcome back! Restored SHA-256 verified workspace (' + restored.sha256.slice(0, 12) + '…)', 'ok');
    }

    initialized = true;
    deskFpsSince = performance.now();
    renderMonitorWindow();
    setActive(true);
    if (!sys1Timer) sys1Timer = setInterval(feedSystem1, 2000);
  }

  function setActive(on) {
    deskActive = !!on;
    if (typeof document !== 'undefined') document.body.classList.toggle('os-desktop-mode', deskActive);
    if (deskActive && initialized && !rafId) {
      lastFrameMs = 0;
      deskFpsSince = performance.now();
      rafId = requestAnimationFrame(deskFrame);
    }
  }

  window.jotDesk = {
    init: initDesk,
    setActive,
    openApp,
    closeWindow,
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
    setAudioEnabled,
    vfsList,
    vfsRead,
    vfsWrite,
    vfsDelete,
    runTerminalCommand,
    getOpenWindows: () => Array.from(windows.values()).map(w => ({ id: w.id, appId: w.appId, kind: w.kind, title: w.title, minimized: w.minimized, x: w.x, y: w.y, w: w.w, h: w.h })),
    triggerSlowSlotForTest: (slotIdx = 1) => {
      if (!dk) return null;
      const hi = BigInt(6000) << BigInt(slotIdx * 16);
      for (let i = 0; i < 5; i++) dk.call(DCMD.TICK, hi, 16667n, 0n);
      renderMonitorWindow();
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
      vfsCount: Object.keys(vfs).length,
      openWindows: windows.size,
      slots: slots.map(s => ({ idx: s.idx, state: s.state, unit: s.unit, abiVer: s.abiVer, execUs: s.execUs, tick: Number(s.tick) })),
    } : null,
  };
})();
