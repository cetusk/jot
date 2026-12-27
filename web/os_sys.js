// Phase 4.15C: jot OS System Services — Hardware/Interface Probe, AI Auto-Discovery Hub,
// Master Volume GainNode Mixer, and Browser <-> Local PC File/Clipboard Integration.
'use strict';

(() => {
  // ---- Master Audio Engine (GainNode + Live Peak Meter + Multi-Stream Mixing) ----------------------------------
  let audioCtx = null;
  let masterGain = null;
  let audioNextTime = 0;
  let audioMuted = true;     // Starts muted until user enables audio (browser autoplay policy)
  let masterVolume = 0.75;   // 0.0 .. 1.0
  let lastAudioPeak = 0;     // 0 .. 100
  let activeSinkId = '';     // '' = system default speakers/headphones
  let audioOutputs = [];     // { deviceId, label }

  function ensureAudio() {
    if (audioMuted) return null;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    if (!audioCtx) {
      audioCtx = new AC({ sampleRate: 44100 });
      masterGain = audioCtx.createGain();
      masterGain.gain.value = masterVolume;
      masterGain.connect(audioCtx.destination);
      audioNextTime = 0;
      if (activeSinkId && typeof audioCtx.setSinkId === 'function') {
        audioCtx.setSinkId(activeSinkId).catch(() => {});
      }
    }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  async function listAudioOutputs() {
    const out = [{ deviceId: '', label: 'System Default Output' }];
    try {
      if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
        const devs = await navigator.mediaDevices.enumerateDevices();
        let idx = 1;
        for (const d of devs) {
          if (d.kind === 'audiooutput' && d.deviceId && d.deviceId !== 'default') {
            out.push({ deviceId: d.deviceId, label: d.label || ('Audio Output #' + idx++) });
          }
        }
      }
    } catch { /* ignore */ }
    audioOutputs = out;
    return out;
  }

  async function setAudioOutput(deviceId) {
    activeSinkId = String(deviceId || '');
    const ctx = ensureAudio() || audioCtx;
    if (ctx && typeof ctx.setSinkId === 'function') {
      try {
        await ctx.setSinkId(activeSinkId);
        return { ok: true, sinkId: activeSinkId };
      } catch (e) {
        return { ok: false, reason: e.message };
      }
    }
    return { ok: false, reason: 'setSinkId unsupported by this browser' };
  }

  function setVolume(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    masterVolume = clamped / 100;
    if (clamped > 0 && audioMuted) audioMuted = false;
    if (masterGain) masterGain.gain.value = audioMuted ? 0 : masterVolume;
    if (!audioMuted) ensureAudio();
    return { volume: Math.round(masterVolume * 100), muted: audioMuted };
  }

  function setMuted(mute) {
    audioMuted = !!mute;
    if (masterGain) masterGain.gain.value = audioMuted ? 0 : masterVolume;
    if (!audioMuted) ensureAudio();
    return { volume: Math.round(masterVolume * 100), muted: audioMuted };
  }

  function playMixedPcm(buffers) {
    if (audioMuted || !buffers.length) { lastAudioPeak = Math.max(0, lastAudioPeak - 8); return; }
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
    lastAudioPeak = Math.min(100, Math.round(peak * masterVolume * 140));
    if (peak < 0.0005) return;
    const ctx = ensureAudio();
    if (!ctx || !masterGain) return;
    const buf = ctx.createBuffer(1, count, 44100);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < count; i++) ch[i] = Math.max(-1, Math.min(1, mix[i]));
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(masterGain);
    const now = ctx.currentTime;
    if (audioNextTime < now + 0.015 || audioNextTime > now + 0.18) audioNextTime = now + 0.025;
    src.start(audioNextTime);
    audioNextTime += count / 44100;
  }

  function getAudioState() {
    return {
      muted: audioMuted,
      volume: Math.round(masterVolume * 100),
      peak: lastAudioPeak,
      sampleRate: audioCtx ? audioCtx.sampleRate : 44100,
      ctxState: audioCtx ? audioCtx.state : 'standby',
      sinkId: activeSinkId,
      sinkSupported: typeof AudioContext !== 'undefined' && typeof AudioContext.prototype.setSinkId === 'function',
      outputs: audioOutputs,
    };
  }

  // ---- Real-Time Hardware Gamepad HID Service (Xbox / PlayStation / Switch / USB) ------------------------------
  let padListeners = [];
  function pollGamepads() {
    let keysMask = 0n, stickX = 128, stickY = 128;
    const pads = [];
    try {
      if (navigator.getGamepads) {
        const list = navigator.getGamepads() || [];
        for (const g of list) {
          if (!g || !g.connected) continue;
          const ax = (g.axes && g.axes[0]) || 0;
          const ay = (g.axes && g.axes[1]) || 0;
          const btn = i => !!(g.buttons && g.buttons[i] && (g.buttons[i].pressed || g.buttons[i].value > 0.35));
          const left  = btn(14) || ax < -0.28;
          const right = btn(15) || ax > 0.28;
          const up    = btn(12) || ay < -0.28;
          const down  = btn(13) || ay > 0.28;
          const fire  = btn(0) || btn(5) || btn(7);  // A / R1 / R2 -> Space (bit 4)
          const start = btn(9);                      // Start -> Enter (bit 5)
          const boost = btn(1) || btn(4) || btn(6);  // B / L1 / L2 -> Z (bit 6)
          const spec  = btn(2) || btn(3);            // X / Y -> X (bit 7)
          if (left)  keysMask |= (1n << 0n);
          if (right) keysMask |= (1n << 1n);
          if (up)    keysMask |= (1n << 2n);
          if (down)  keysMask |= (1n << 3n);
          if (fire)  keysMask |= (1n << 4n);
          if (start) keysMask |= (1n << 5n);
          if (boost) keysMask |= (1n << 6n);
          if (spec)  keysMask |= (1n << 7n);
          keysMask |= (1n << 20n); // bit 20: hardware gamepad active!
          if (!pads.length) {
            stickX = Math.max(0, Math.min(255, Math.round((ax + 1) * 127.5)));
            stickY = Math.max(0, Math.min(255, Math.round((ay + 1) * 127.5)));
          }
          const pressedNames = [];
          if (left) pressedNames.push('L'); if (right) pressedNames.push('R');
          if (up) pressedNames.push('U'); if (down) pressedNames.push('D');
          if (fire) pressedNames.push('A/Fire'); if (boost) pressedNames.push('B/Boost');
          if (spec) pressedNames.push('X/Y'); if (start) pressedNames.push('Start');
          pads.push({ id: g.id, index: g.index, ax: Number(ax.toFixed(2)), ay: Number(ay.toFixed(2)), pressed: pressedNames });
        }
      }
    } catch { /* ignore */ }
    return { connected: pads.length > 0, count: pads.length, pads, keysMask, stickX, stickY };
  }

  function onGamepadChange(cb) {
    if (typeof cb === 'function') padListeners.push(cb);
  }

  if (typeof window !== 'undefined') {
    const emitPad = (ev, connected) => {
      const id = ev && ev.gamepad ? ev.gamepad.id : 'Gamepad';
      for (const fn of padListeners) { try { fn({ connected, id }); } catch {} }
    };
    window.addEventListener('gamepadconnected', ev => emitPad(ev, true));
    window.addEventListener('gamepaddisconnected', ev => emitPad(ev, false));
  }

  // ---- Hardware & Browser Interface Recognition ----------------------------------------------------------------
  let cachedGpu = null;
  function detectGpu() {
    if (cachedGpu) return cachedGpu;
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (!gl) { cachedGpu = { api: 'Canvas 2D', renderer: 'Software / No WebGL', vendor: 'Browser' }; return cachedGpu; }
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      const vendor = ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
      cachedGpu = { api: gl instanceof WebGL2RenderingContext ? 'WebGL 2.0' : 'WebGL 1.0', renderer: String(renderer || 'GPU'), vendor: String(vendor || 'Unknown') };
    } catch {
      cachedGpu = { api: 'Canvas 2D', renderer: 'Unavailable', vendor: 'Browser' };
    }
    return cachedGpu;
  }

  async function probeInterfaces(fpsEstimate = 60) {
    const gpu = detectGpu();
    let storage = { usageMB: 0, quotaMB: 0, supported: false };
    try {
      if (navigator.storage && navigator.storage.estimate) {
        const est = await navigator.storage.estimate();
        storage = {
          usageMB: Number(((est.usage || 0) / (1024 * 1024)).toFixed(2)),
          quotaMB: Math.round((est.quota || 0) / (1024 * 1024)),
          supported: true,
        };
      }
    } catch { /* ignore */ }

    let gamepads = [];
    try {
      if (navigator.getGamepads) {
        gamepads = Array.from(navigator.getGamepads()).filter(Boolean).map(g => g.id);
      }
    } catch { /* ignore */ }

    const isLoopback = /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname);
    let bridgePingMs = -1;
    let bridgeModels = [];
    if (isLoopback) {
      try {
        const t0 = performance.now();
        const r = await fetch('api/ollama/tags', { method: 'GET' });
        if (r.ok) {
          bridgePingMs = Math.max(1, Math.round(performance.now() - t0));
          const j = await r.json().catch(() => ({}));
          if (Array.isArray(j.models)) bridgeModels = j.models.map(m => m.name || m.model).filter(Boolean);
        }
      } catch { /* offline */ }
    }

    await listAudioOutputs();
    const audio = getAudioState();
    const wasmSimd = typeof WebAssembly === 'object' && WebAssembly.validate(new Uint8Array([
      0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11
    ]));

    return {
      cpu: {
        cores: navigator.hardwareConcurrency || 0,
        memoryGB: navigator.deviceMemory || 0,
        platform: navigator.userAgentData ? navigator.userAgentData.platform : (navigator.platform || 'Web'),
        wasmSimd,
        sharedArrayBuffer: typeof SharedArrayBuffer === 'function',
      },
      display: {
        viewport: window.innerWidth + '×' + window.innerHeight,
        screen: screen.width + '×' + screen.height,
        dpr: Number((window.devicePixelRatio || 1).toFixed(2)),
        fps: fpsEstimate,
        gpu,
      },
      audio,
      input: {
        pointer: true,
        keyboard: true,
        touch: (navigator.maxTouchPoints || 0) > 0,
        gamepads,
      },
      localLink: {
        online: navigator.onLine,
        hostOrigin: location.origin,
        bridgeConnected: bridgePingMs >= 0,
        bridgePingMs,
        bridgeModels,
        clipboardApi: !!(navigator.clipboard && navigator.clipboard.writeText),
        fileSystemAccess: typeof window.showOpenFilePicker === 'function',
        indexedDb: typeof indexedDB !== 'undefined',
        storage,
      },
    };
  }

  // ---- Existing AI Auto-Discovery & Selection Hub --------------------------------------------------------------
  async function scanAvailableAis() {
    const discovered = [];
    // 1. Probe loopback jotbridge / Ollama relay (/api/ollama/tags)
    const isLoopback = /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname);
    let localModels = [];
    let relayOk = false;
    let latencyMs = 0;
    if (isLoopback) {
      try {
        const t0 = performance.now();
        const r = await fetch('api/ollama/tags');
        if (r.ok) {
          relayOk = true;
          latencyMs = Math.max(1, Math.round(performance.now() - t0));
          const data = await r.json().catch(() => ({}));
          if (Array.isArray(data.models)) localModels = data.models.map(m => m.name || m.model).filter(Boolean);
        }
      } catch { /* relay offline */ }
    }

    const cliCatalog = [
      { id: 'cli:claude', name: 'Claude Code CLI', kind: 'Subscription CLI', cost: '0 API Key' },
      { id: 'cli:codex',  name: 'OpenAI Codex CLI', kind: 'Subscription CLI', cost: '0 API Key' },
      { id: 'cli:gemini', name: 'Google Gemini CLI', kind: 'Subscription CLI', cost: '0 API Key' },
    ];
    for (const c of cliCatalog) {
      const found = localModels.includes(c.id);
      discovered.push({
        id: c.id,
        provider: 'ollama',
        model: c.id,
        name: c.name,
        kind: c.kind,
        cost: c.cost,
        available: found,
        latencyMs: found ? latencyMs : 0,
        note: found ? 'Detected on local PC via jotbridge (127.0.0.1)'
          : (!isLoopback ? 'Static Web Mode — use BYOK below or run locally via scripts/run_os_demo.ps1'
            : (relayOk ? 'CLI not detected on PATH' : 'Start via scripts/run_os_demo.ps1')),
      });
    }
    // Also surface any extra local models (e.g., cli:mock or Ollama models like qwen2.5-coder:7b)
    for (const m of localModels) {
      if (cliCatalog.some(c => c.id === m)) continue;
      discovered.push({
        id: m,
        provider: 'ollama',
        model: m,
        name: m.startsWith('cli:') ? ('Local CLI · ' + m.slice(4)) : ('Local Ollama · ' + m),
        kind: m.startsWith('cli:') ? 'Subscription CLI' : 'Local LLM',
        cost: 'Local / Free',
        available: true,
        latencyMs,
        note: 'Active on loopback relay (127.0.0.1)',
      });
    }

    // 2. Check Browser-Native Built-in AI (Chrome/Edge Prompt API)
    const hasNativeAi = typeof window.LanguageModel !== 'undefined' || (typeof window.ai !== 'undefined' && !!window.ai.languageModel);
    discovered.push({
      id: 'browser:native',
      provider: 'browser',
      model: 'browser-native',
      name: 'Browser Built-in AI',
      kind: 'On-Device Browser API',
      cost: 'Built-in',
      available: hasNativeAi,
      latencyMs: 0,
      note: hasNativeAi ? 'Prompt API detected in browser' : 'Not exposed in this browser session',
    });

    // 3. Check configured BYOK cloud keys in sessionStorage
    const cloudCatalog = [
      { id: 'byok:gemini', provider: 'gemini', model: 'gemini-3.1-pro-preview', name: 'Google Gemini (BYOK)' },
      { id: 'byok:openai', provider: 'openai', model: 'gpt-6.3-astra', name: 'OpenAI (BYOK)' },
      { id: 'byok:anthropic', provider: 'anthropic', model: 'claude-opus-5-6', name: 'Anthropic Claude (BYOK)' },
    ];
    for (const cl of cloudCatalog) {
      let hasKey = false;
      try { hasKey = !!(sessionStorage.getItem('jot_os_byok_key_' + cl.provider) || '').trim(); } catch {}
      discovered.push({
        id: cl.id,
        provider: cl.provider,
        model: cl.model,
        name: cl.name,
        kind: 'Cloud API (Session Key)',
        cost: 'BYOK',
        available: hasKey,
        latencyMs: 0,
        note: hasKey ? 'Session key active (sessionStorage only)' : 'Optional — enter session key below to enable',
      });
    }

    // Sync host.js Ollama auto-detection as well
    if (window.jotAiBridge && window.jotAiBridge.detectOllama) {
      window.jotAiBridge.detectOllama(true).catch(() => {});
    }
    return { relayOk, latencyMs, discovered };
  }

  // ---- Browser <-> Local PC File & Clipboard Helpers -----------------------------------------------------------
  function downloadLocalFile(filename, content, mime = 'text/plain;charset=utf-8') {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function pickLocalFiles(onFiles) {
    const inp = document.createElement('input');
    inp.type = 'file';
    inp.multiple = true;
    inp.onchange = async () => {
      const imported = [];
      for (const f of Array.from(inp.files || [])) {
        if (f.size > 65536) continue; // Respect 128 KiB SHA-256 Vault budget safely
        const text = await f.text();
        imported.push({ name: f.name, text, bytes: f.size });
      }
      if (onFiles) onFiles(imported);
    };
    inp.click();
  }

  async function copyToLocalClipboard(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(String(text || ''));
        return true;
      }
    } catch { /* fallback */ }
    return false;
  }

  async function readFromLocalClipboard() {
    try {
      if (navigator.clipboard && navigator.clipboard.readText) {
        return await navigator.clipboard.readText();
      }
    } catch { /* permission denied */ }
    return null;
  }

  window.jotOsSys = {
    setVolume,
    setMuted,
    playMixedPcm,
    getAudioState,
    listAudioOutputs,
    setAudioOutput,
    pollGamepads,
    onGamepadChange,
    probeInterfaces,
    scanAvailableAis,
    downloadLocalFile,
    pickLocalFiles,
    copyToLocalClipboard,
    readFromLocalClipboard,
  };
})();
