// Phase 4.15C: jot OS System Services — Hardware/Interface Probe, AI Auto-Discovery Hub,
// Master Volume GainNode Mixer, and Browser <-> Local PC File/Clipboard Integration.
'use strict';

(() => {
  // ---- Studio Audio Mastering Bus (EQ + Stereo Haas + Procedural Hall Reverb + Limiter + Polyphonic SFX) ------
  let audioCtx = null;
  let masterGain = null;
  let audioInputBus = null;
  let audioNoiseBuf = null;
  let audioNextTime = 0;
  let audioMuted = true;     // Starts muted until user interacts or unmutes (browser autoplay policy)
  let masterVolume = 0.78;   // 0.0 .. 1.0
  let lastAudioPeak = 0;     // 0 .. 100
  let activeSinkId = '';     // '' = system default speakers/headphones
  let audioOutputs = [];     // { deviceId, label }

  function buildProceduralHallIr(ctx, seconds = 1.15, decay = 2.6) {
    const len = Math.floor(ctx.sampleRate * seconds);
    const ir = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const env = Math.pow(1 - t, decay) * (i < 480 ? i / 480 : 1);
        const raw = (Math.random() * 2 - 1) * env;
        lp = lp * 0.58 + raw * 0.42; // warm damped reflections
        data[i] = lp * 0.55;
      }
    }
    return ir;
  }

  function ensureAudio() {
    if (audioMuted) return null;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    if (!audioCtx) {
      audioCtx = new AC({ sampleRate: 44100 });
      // Input bus -> Warm Low-Shelf + Anti-Aliasing Low-Pass -> Stereo Widener + Reverb -> Compressor -> Master
      audioInputBus = audioCtx.createGain();
      audioInputBus.gain.value = 0.92;

      const lowShelf = audioCtx.createBiquadFilter();
      lowShelf.type = 'lowshelf';
      lowShelf.frequency.value = 115;
      lowShelf.gain.value = 3.5;

      const smoothLp = audioCtx.createBiquadFilter();
      smoothLp.type = 'lowpass';
      smoothLp.frequency.value = 8800;
      smoothLp.Q.value = 0.7;

      const comp = audioCtx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.knee.value = 18;
      comp.ratio.value = 4.2;
      comp.attack.value = 0.003;
      comp.release.value = 0.14;

      masterGain = audioCtx.createGain();
      masterGain.gain.value = masterVolume;

      // Dry stereo Haas widener (5.5ms R micro-delay)
      const dryGain = audioCtx.createGain();
      dryGain.gain.value = 0.84;
      const merger = audioCtx.createChannelMerger(2);
      const rDelay = audioCtx.createDelay(0.05);
      rDelay.delayTime.value = 0.0055;
      dryGain.connect(merger, 0, 0);
      dryGain.connect(rDelay);
      rDelay.connect(merger, 0, 1);
      merger.connect(comp);

      // Wet procedural stereo hall reverb
      const wetGain = audioCtx.createGain();
      wetGain.gain.value = 0.24;
      const conv = audioCtx.createConvolver();
      conv.buffer = buildProceduralHallIr(audioCtx, 1.1, 2.7);
      smoothLp.connect(dryGain);
      smoothLp.connect(conv);
      conv.connect(wetGain);
      wetGain.connect(comp);

      audioInputBus.connect(lowShelf);
      lowShelf.connect(smoothLp);
      comp.connect(masterGain);
      masterGain.connect(audioCtx.destination);

      // Shared white-noise buffer for procedural explosions & impacts
      const nLen = Math.floor(audioCtx.sampleRate * 0.6);
      audioNoiseBuf = audioCtx.createBuffer(1, nLen, audioCtx.sampleRate);
      const nd = audioNoiseBuf.getChannelData(0);
      for (let i = 0; i < nLen; i++) nd[i] = Math.random() * 2 - 1;

      audioNextTime = 0;
      if (activeSinkId && typeof audioCtx.setSinkId === 'function') {
        audioCtx.setSinkId(activeSinkId).catch(() => {});
      }
    }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  function playStudioSfx(kind, midi = 69, intensity = 0.7) {
    if (audioMuted) return;
    const ctx = ensureAudio();
    if (!ctx || !audioInputBus) return;
    const t = ctx.currentTime;
    const vol = Math.max(0.05, Math.min(1.0, intensity));
    const freq = 440 * Math.pow(2, ((midi || 69) - 69) / 12);

    if (kind === 'laser') {
      const o1 = ctx.createOscillator(), o2 = ctx.createOscillator(), g = ctx.createGain(), f = ctx.createBiquadFilter();
      o1.type = 'sawtooth'; o2.type = 'triangle';
      o1.frequency.setValueAtTime(1420, t); o1.frequency.exponentialRampToValueAtTime(210, t + 0.13);
      o2.frequency.setValueAtTime(715, t);  o2.frequency.exponentialRampToValueAtTime(140, t + 0.13);
      f.type = 'bandpass'; f.frequency.setValueAtTime(2200, t); f.frequency.exponentialRampToValueAtTime(480, t + 0.13); f.Q.value = 1.6;
      g.gain.setValueAtTime(0.20 * vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
      o1.connect(f); o2.connect(f); f.connect(g); g.connect(audioInputBus);
      o1.start(t); o2.start(t); o1.stop(t + 0.15); o2.stop(t + 0.15);
    } else if (kind === 'explode') {
      const sub = ctx.createOscillator(), sg = ctx.createGain();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(125, t); sub.frequency.exponentialRampToValueAtTime(28, t + 0.34);
      sg.gain.setValueAtTime(0.38 * vol, t); sg.gain.exponentialRampToValueAtTime(0.001, t + 0.36);
      sub.connect(sg); sg.connect(audioInputBus);
      sub.start(t); sub.stop(t + 0.37);
      if (audioNoiseBuf) {
        const ns = ctx.createBufferSource(), nf = ctx.createBiquadFilter(), ng = ctx.createGain();
        ns.buffer = audioNoiseBuf;
        nf.type = 'lowpass'; nf.frequency.setValueAtTime(1600, t); nf.frequency.exponentialRampToValueAtTime(140, t + 0.42);
        ng.gain.setValueAtTime(0.28 * vol, t); ng.gain.exponentialRampToValueAtTime(0.001, t + 0.44);
        ns.connect(nf); nf.connect(ng); ng.connect(audioInputBus);
        ns.start(t); ns.stop(t + 0.45);
      }
    } else if (kind === 'brick') {
      const o1 = ctx.createOscillator(), o2 = ctx.createOscillator(), g = ctx.createGain();
      o1.type = 'triangle'; o2.type = 'sine';
      o1.frequency.setValueAtTime(freq, t);
      o2.frequency.setValueAtTime(freq * 2.003, t);
      g.gain.setValueAtTime(0.24 * vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
      o1.connect(g); o2.connect(g); g.connect(audioInputBus);
      o1.start(t); o2.start(t); o1.stop(t + 0.25); o2.stop(t + 0.25);
    } else if (kind === 'paddle') {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(280, t); o.frequency.exponentialRampToValueAtTime(540, t + 0.06);
      g.gain.setValueAtTime(0.22 * vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      o.connect(g); g.connect(audioInputBus);
      o.start(t); o.stop(t + 0.09);
    } else if (kind === 'hit') {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sawtooth';
      o.frequency.setValueAtTime(190, t); o.frequency.exponentialRampToValueAtTime(52, t + 0.25);
      g.gain.setValueAtTime(0.26 * vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.27);
      o.connect(g); g.connect(audioInputBus);
      o.start(t); o.stop(t + 0.28);
    }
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

  const pcmMixBuf = new Float32Array(735);
  function playMixedPcm(buffers) {
    if (audioMuted || !buffers.length) { lastAudioPeak = Math.max(0, lastAudioPeak - 8); return; }
    const count = 735;
    let peak = 0;
    pcmMixBuf.fill(0);
    for (let b = 0; b < buffers.length; b++) {
      const pcm = buffers[b];
      for (let i = 0; i < count; i++) {
        const v = pcm[i] / 32768;
        pcmMixBuf[i] += v;
        const a = v < 0 ? -v : v;
        if (a > peak) peak = a;
      }
    }
    lastAudioPeak = Math.min(100, Math.round(peak * masterVolume * 140));
    if (peak < 0.0005) return;
    const ctx = ensureAudio();
    if (!ctx || !masterGain) return;
    const buf = ctx.createBuffer(1, count, 44100);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < count; i++) {
      const s = pcmMixBuf[i];
      ch[i] = s > 1 ? 1 : (s < -1 ? -1 : s);
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(audioInputBus || masterGain);
    const now = ctx.currentTime;
    if (audioNextTime < now + 0.015 || audioNextTime > now + 0.18) audioNextTime = now + 0.025;
    src.start(audioNextTime);
    audioNextTime += count / 44100;
  }

  function isAudioMuted() { return audioMuted; }
  function getAudioPeak() { return lastAudioPeak; }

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
  const EMPTY_PAD_STATE = Object.freeze({ connected: false, count: 0, pads: Object.freeze([]), keysMask: 0n, stickX: 128, stickY: 128 });
  function pollGamepads() {
    try {
      if (!navigator.getGamepads) return EMPTY_PAD_STATE;
      const list = navigator.getGamepads();
      if (!list || !list.length) return EMPTY_PAD_STATE;
      let hasAny = false;
      for (let i = 0; i < list.length; i++) {
        if (list[i] && list[i].connected) { hasAny = true; break; }
      }
      if (!hasAny) return EMPTY_PAD_STATE;
      let keysMask = 0n, stickX = 128, stickY = 128;
      const pads = [];
      for (let i = 0; i < list.length; i++) {
        const g = list[i];
        if (!g || !g.connected) continue;
        const ax = (g.axes && g.axes[0]) || 0;
        const ay = (g.axes && g.axes[1]) || 0;
        const btn = k => !!(g.buttons && g.buttons[k] && (g.buttons[k].pressed || g.buttons[k].value > 0.35));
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
      return pads.length ? { connected: true, count: pads.length, pads, keysMask, stickX, stickY } : EMPTY_PAD_STATE;
    } catch { return EMPTY_PAD_STATE; }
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

  // Deduplicated loopback relay probe (avoids redundant parallel /api/ollama/tags fetches on boot)
  let relayProbeCache = null;
  let relayProbeAt = 0;
  let relayProbeInFlight = null;
  async function probeLoopbackRelay(force = false) {
    const isLoopback = /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname);
    if (!isLoopback) return { isLoopback: false, relayOk: false, latencyMs: -1, models: [] };
    const now = performance.now();
    if (!force && relayProbeCache && (now - relayProbeAt) < 3000) return relayProbeCache;
    if (relayProbeInFlight) return relayProbeInFlight;
    relayProbeInFlight = (async () => {
      let relayOk = false, latencyMs = -1, models = [];
      try {
        const t0 = performance.now();
        const r = await fetch('api/ollama/tags', { method: 'GET' });
        if (r.ok) {
          relayOk = true;
          latencyMs = Math.max(1, Math.round(performance.now() - t0));
          const j = await r.json().catch(() => ({}));
          if (Array.isArray(j.models)) models = j.models.map(m => m.name || m.model).filter(Boolean);
        }
      } catch { /* offline */ }
      relayProbeCache = { isLoopback: true, relayOk, latencyMs, models };
      relayProbeAt = performance.now();
      relayProbeInFlight = null;
      return relayProbeCache;
    })();
    return relayProbeInFlight;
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

    const [relay] = await Promise.all([probeLoopbackRelay(false), listAudioOutputs()]);
    const bridgePingMs = relay.relayOk ? relay.latencyMs : -1;
    const bridgeModels = relay.models;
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
  async function scanAvailableAis(force = false) {
    const discovered = [];
    // 1. Probe loopback jotbridge / Ollama relay (/api/ollama/tags) via deduplicated cache
    const relay = await probeLoopbackRelay(force);
    const isLoopback = relay.isLoopback;
    const localModels = relay.models;
    const relayOk = relay.relayOk;
    const latencyMs = relay.relayOk ? relay.latencyMs : 0;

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
          : (!isLoopback ? 'GitHub Pages (static HTTPS) cannot run local PC CLIs for security — run scripts/run_os_demo.ps1 and open http://127.0.0.1:8780/ to use your local CLIs, or connect BYOK below'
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
    let nativeAiAvail = false;
    let nativeAiNote = 'Not exposed in this browser session';
    try {
      const lm = typeof window.LanguageModel !== 'undefined' ? window.LanguageModel
        : (typeof window.ai !== 'undefined' && window.ai.languageModel ? window.ai.languageModel : null);
      if (lm) {
        if (typeof lm.availability === 'function') {
          const st = await lm.availability();
          nativeAiAvail = (st === 'available' || st === 'readily');
          nativeAiNote = nativeAiAvail ? 'On-device Prompt API ready (no API key needed)'
            : (st === 'downloadable' || st === 'after-download' ? 'Prompt API detected (on-device model downloadable — click Use or enable in browser flags)'
              : (st === 'downloading' ? 'On-device model downloading in browser…' : 'Prompt API present but unavailable (' + st + ')'));
        } else if (typeof lm.capabilities === 'function') {
          const cap = await lm.capabilities();
          const st = cap && cap.available ? cap.available : 'no';
          nativeAiAvail = (st === 'readily' || st === 'available');
          nativeAiNote = nativeAiAvail ? 'On-device Prompt API ready (no API key needed)' : ('Prompt API status: ' + st);
        } else {
          nativeAiAvail = true;
          nativeAiNote = 'Prompt API detected in browser';
        }
      }
    } catch { /* ignore */ }
    discovered.push({
      id: 'browser:native',
      provider: 'browser',
      model: 'browser-native',
      name: 'Browser Built-in AI',
      kind: 'On-Device Browser API',
      cost: 'Built-in',
      available: nativeAiAvail,
      latencyMs: 0,
      note: nativeAiNote,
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

    // Sync host.js Ollama state without firing a duplicate HTTP request
    try {
      if (window.jotAiBridge && window.jotAiBridge.syncOllamaModels) {
        window.jotAiBridge.syncOllamaModels(relayOk, localModels);
      }
    } catch {}
    // On static HTTPS web (GitHub Pages), surface BYOK Cloud APIs first so users see instant connect options
    if (!isLoopback) {
      discovered.sort((a, b) => Number(b.available) - Number(a.available) || Number(b.cost === 'BYOK') - Number(a.cost === 'BYOK'));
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
    playStudioSfx,
    isAudioMuted,
    getAudioPeak,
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
