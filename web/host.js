// jot OS hardware shell: canvas, 60 Hz timer, input devices, zero-trust load gate and optional AI HTTP bridge.
// The kernel, AST brain, MAP-Elites learner, verifier, compiler and certificate checker are pure .jots in .wasm.
'use strict';

const $ = id => typeof document !== 'undefined' ? document.getElementById(id) : null;
const dec = new TextDecoder(), enc = new TextEncoder();

const APPS = ['wave2d', 'particles', 'life', 'mandelbrot', 'plasma', 'entropy'];
const PRACTICAL_APPS = [
  { id: 'breakout', label: 'Breakout (256px)', path: 'apps/app_os_breakout.jots' },
  { id: 'synth', label: 'Wave Synth + Audio', path: 'apps/app_os_synth.jots' },
  { id: 'calc', label: 'Calculator', path: 'apps/app_os_calc.jots' },
];
const FAULTS = [[1, 'OOB Bounds'], [2, 'Zero-Alloc Breach'], [3, 'WCET Blowup'], [4, 'Cap Escape'], [5, 'Wasm Tamper']];
const GATES = ['', 'jotverify.wasm', 'jotc_wasm.wasm', 'JOT-WASM-CERT/1', 'the app ABI check'];
const PARADIGMS = ['field', 'ca', 'particle'];
const OPERATORS = ['fresh', 'mutate', 'rewire', 'insert', 'prune', 'tweak', 'crossover', 'leap'];
const SYMMETRIES = ['none', 'mirror', 'quad', 'kaleido'];
const COLORS = ['wave', 'fire', 'ocean', 'neon', 'rainbow'];
const WISHES = ['field', 'ca', 'particle', 'symmetry', 'kaleido', 'swirl', 'math', 'fire', 'ocean', 'neon', 'rainbow', 'calm', 'chaos', 'fast'];
const SENSE_META = [
  ['coverage', 'Coverage', 1000],
  ['spatial_entropy', 'Entropy', 1000],
  ['edge_structure', 'Structure', 1000],
  ['temporal_motion', 'Motion', 1000],
  ['symmetry', 'Symmetry', 1000],
  ['responsiveness', 'Response', 1000],
  ['wcet_efficiency', 'WCET eff', 1000],
];

// ---- os/jot_os_browser.jots: commands, words of the region Os, offsets in the region Mem -----------------------
const BOOT = 0, TICK = 1, INTENT = 2, FAULT = 3, AUTHOR = 4, VERDICT = 5, TAMPER = 6, AUTO = 7, USER = 9;
const OBSERVE = 10, BRAIN_MODE = 11, RATE = 12, SELECT_NICHE = 13, PROMPT = 14;
const W = {
  digest: 0, failed: 1, tick: 16, switches: 17, ipc: 18, allocs: 19, inUse: 21, refused: 22, lost: 24,
  gen: 32, wantApp: 41, wantA: 42, wantB: 43, autoOn: 45, candApp: 56, candFault: 59, wcetMax: 61, liveApp: 64, lines: 72,
  mode: 256, autoThink: 257, speed: 258, wantBrain: 259, candBrain: 260, fgWish: 261,
  discoveries: 262, evals: 263, bestFit: 264, bestCell: 265, liveCell: 266, livePara: 267,
  liveNodes0: 268, liveNodes1: 269, liveOp: 270, liveMath: 271, liveFit: 272,
  occMask: 273, occCount: 274, liveHash: 275, liveAge: 278, liveSym: 279, liveColor: 280,
  lastPromoted: 281, lastCell: 282, lastFit: 283,
  candPara: 284, candNodes0: 285, candNodes1: 286, candFolds: 287, candOp: 288, candMath: 289, candWcet: 291,
  opTries: 296, opRewards: 304, senses: 312, wishes: 320, bestOp: 331, ucbScores: 332,
  cogIpcOk: 340, cogIpcLost: 341, repairs: 342, dull: 343, promoted: 344, lastX: 345, lastY: 346,
  archive: 1024,
};
const LOG_AT = 65536, LOG_LINES = 128, LOG_WIDTH = 128, MODULE_AT = 131072, MODULE_MAX = 131072;
const REGIONS = ['Sched', 'Caps', 'Ipc', 'Pmm', 'Frames', 'Run', 'Os', 'Mem'];
const SESSION_KEY_PREFIX = 'jot_os_byok_key_';

// ---- Pure AI Co-Synthesizer & Counterexample-Driven Repair Loop (DOM-free, testable in Node) -------------------
function buildAiSystemPrompt(wcetBudget = 50000000) {
  return [
    'You are a jot (.jots) synthesis engine running in headless non-interactive mode (NO tools, NO file writes, NO questions).',
    'Output ONLY a complete, valid .jots unit inside a single ```jots ... ``` fenced code block. ZERO prose before or after the code block.',
    'STRICT .jots syntax rules:',
    '- NO comments (no // or #). Every top-level block starts with @import, @module, @unit, @cap.grant, @fn, @axiom, @topology, @wave, or @silicon.',
    '- NEVER put { and } on the same line: every "{" must be at the end of a line and every "}" must be alone on its own line.',
    '- Strictly 3-address SSA (no nested expressions). Every wave.while needs proof.terminates(max_steps = N). Every dynamic load/store needs proof.bounds(%idx < CAP) immediately before it (or %idx = bit.and(%raw, CAP-1)).',
    '- Optional imports from the verified browser stdlib VFS:',
    '    @import "lib/math.jots"  (provides math_sin_f32, math_cos_f32, math_atan2_f32, math_exp_f32, math_tanh_f32, math_sqrt_f32)',
    '    @import "lib/prng.jots"  (provides splitmix64_next(S:region_mut<u64,1>), xoshiro256ss_seed/next)',
    '- @module <name>_mod',
    '- @unit <name>',
    '- @cap.grant(none)',
    '- @axiom spec(Tick:u64, MouseX:u64, MouseY:u64, Buttons:u64, ParamA:u64, ParamB:u64, State:region_mut<u32,16384>, Fb:region_mut<u32,16384>) -> u64 {',
    '    fp.mode(strict_ieee, ftz_daz=off)',
    '    axiom.grounding(dim: (Tick, Mouse, Buttons, Param, State) -> (State, Fb), map: ai_app)',
    '    req region.disjoint(State, Fb)',
    '    req proof.align(State, 4)',
    '    req proof.align(Fb, 4)',
    '    req proof.zero_alloc()',
    '    req proof.wcet_cycles(' + Number(wcetBudget) + ')',
    '    ensures writes(State, Fb)',
    '  }',
    '- @topology topo(Tick, MouseX, MouseY, Buttons, ParamA, ParamB, State, Fb) with l2_stream & contiguous<align=4>',
    '- @wave pipe<W=1>(Tick, MouseX, MouseY, Buttons, ParamA, ParamB, State, Fb) verifies_algebraic(spec) { ... }',
    '- @silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {',
    '    abi.reg_graph in(Tick=>rcx, MouseX=>rdx, MouseY=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)',
    '    abi.spill_frame(auto, max_scratch=2048)',
    '    code.dsb_align(64)',
    '    uop.lower(wave_ssa)',
    '    proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)',
    '  }',
    '- Strictly 3-address SSA (no nested expressions: each instruction takes simple %var or literal operands only).',
    '- Every wave.for MUST include proof.terminates(steps = N) and proof.affine_bounds(%i < N).',
    '- Every Fb/State index MUST be provably < 16384 (e.g., %idx:u64 = bit.and(%raw, 16383) or affine y*128+x).',
    '- Write RGBA pixels to Fb[y*128+x] as u32: 0xFF000000 | (b << 16) | (g << 8) | r. Respond to Tick and MouseX/MouseY/Buttons.',
    '',
    'For practical games, tools, calculators, or synthesizers, you may alternatively target Practical App ABI v2 (256x256 + Keyboard + 44.1kHz PCM Audio):',
    '- Verified high-level VFS libraries available via @import:',
    '    @import "lib/gfx2d.jots"  (gfx_rgb, gfx_clear, gfx_pset, gfx_rect, gfx_rect_outline, gfx_line, gfx_circle, gfx_glyph, gfx_u64)',
    '    @import "lib/audio.jots"  (aud_note_inc, aud_osc_sine/tri/saw/sqr, aud_env_adsr, aud_scale, aud_mix_sat, aud_write_sample)',
    '    @import "lib/ui.jots"     (ui_ptr_x/y/down, ui_key_down/edge, ui_in_rect, ui_pack4, ui_button)',
    '- ABI v2 signature: @axiom spec(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64',
    '- Keys bits: 0=Left/A, 1=Right/D, 2=Up/W, 3=Down/S, 4=Space, 5=Enter, 6=Z, 7=X, 8..17=Digits 0..9, 18=Backspace, 19=Esc.',
    '- Ptr packs (pressed<<32)|(y<<16)|x in 0..255. Audio receives 735 Q15 mono samples per frame.',
    '- Keep ABI v2 apps compact (~80-220 lines) so formal SMT verification succeeds on the first try.',
    '- Valid scalar ops ONLY: const.u64(N), const.u32(N), const.i32(N), iadd, isub, imul, udiv, urem, bit.and, bit.or, bit.xor, bit.shl, bit.shr, cmp.eq, cmp.ne, cmp.lt, cmp.le, cmp.gt, cmp.ge, select.scalar, cast.trunc<T>, cast.zext<T>, load.scalar<T>(Reg, idx), store.scalar(Reg, idx, val). Never invent add/sub/mul/mod or C-style if/for/while/return.',
    '- Every SSA name (%x) must be unique in its function (never reassign %x; use %x1, %x2). Every wave.if/wave.else yielding a value MUST yield the exact same type in both branches.',
    '- Initialize game/app state inside @fn when Tick == 1 (or State[0] == 0) using wave.if, and keep all State indices provably < 8192 (bit.and(%idx, 8191) + proof.bounds(%idx < 8192)).',
    '- Verified stdlib helper signatures:',
    '    gfx_rgb(r:u64, g:u64, b:u64) -> u32',
    '    gfx_clear(Fb:region_mut<u32,65536>, N:u64, col:u32) -> void',
    '    gfx_rect(Fb:region_mut<u32,65536>, N:u64, W:u64, H:u64, x:u64, y:u64, rw:u64, rh:u64, col:u32) -> void',
    '    gfx_circle(Fb:region_mut<u32,65536>, N:u64, W:u64, H:u64, cx:u64, cy:u64, rad:u64, col:u32) -> void',
    '    gfx_u64(Fb:region_mut<u32,65536>, N:u64, W:u64, H:u64, x:u64, y:u64, val:u64, scale:u64, col:u32) -> void',
    '    ui_ptr_x(Ptr:u64) -> u64, ui_ptr_y(Ptr:u64) -> u64, ui_ptr_down(Ptr:u64) -> u64, ui_key_down(Keys:u64, bit:u64) -> u64',
    '- Minimal VALID ABI v2 skeleton (follow exact syntax, no nested expressions, always proof.bounds before load/store on dynamic index, always proof.terminates(max_steps=N) on wave.while):',
    '```jots',
    '@import "lib/gfx2d.jots"',
    '@import "lib/ui.jots"',
    '@module app_demo_mod',
    '@unit app_demo',
    '@cap.grant(none)',
    '@fn app_step(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64 {',
    '  proof.stack_bound(1024)',
    '  %bg:u32 = call.direct(gfx_rgb, 14, 18, 28)',
    '  call.direct(gfx_clear, Fb, 65536, %bg)',
    '  %px:u64 = load.scalar<u64>(State, 0)',
    '  %kl:u64 = call.direct(ui_key_down, Keys, 0)',
    '  %kr:u64 = call.direct(ui_key_down, Keys, 1)',
    '  %ml:bool = cmp.ne(%kl, 0)',
    '  %mr:bool = cmp.ne(%kr, 0)',
    '  %canl:bool = cmp.ge(%px, 4)',
    '  %l1:u64 = isub(%px, 4)',
    '  %l2:u64 = select.scalar(%canl, %l1, 0)',
    '  %px1:u64 = select.scalar(%ml, %l2, %px)',
    '  %canr:bool = cmp.le(%px1, 220)',
    '  %r1:u64 = iadd(%px1, 4)',
    '  %r2:u64 = select.scalar(%canr, %r1, 224)',
    '  %px2:u64 = select.scalar(%mr, %r2, %px1)',
    '  store.scalar(State, 0, %px2)',
    '  %col:u32 = call.direct(gfx_rgb, 72, 212, 186)',
    '  call.direct(gfx_rect, Fb, 65536, 256, 256, %px2, 210, 32, 12, %col)',
    '  wave.return(%px2)',
    '}',
    '@axiom spec(Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64 {',
    '  fp.mode(strict_ieee, ftz_daz=off)',
    '  axiom.grounding(dim: Fb -> State -> Audio, map: app_demo(Tick, Ptr, Keys), oracle: spec(Fb, State, Audio, 0, 0, 0, 0, 0) == 0)',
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
    '    %r1:u64 = call.direct(app_step, Fb, State, Audio, Tick, Ptr, Keys, ParamA, ParamB)',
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
    '```',
  ].join('\n');
}

function extractJotsSource(raw) {
  let text = String(raw || '').replace(/\r\n/g, '\n').trim();
  const fenced = /```(?:jots|jot)?\s*\n([\s\S]*?)```/i.exec(text);
  if (fenced) text = fenced[1].trim();
  else {
    const start = text.search(/^@(?:import|module|unit)\b/m);
    if (start >= 0) text = text.slice(start).trim();
  }
  // Strip accidental C++/shell comments that models occasionally emit outside strings
  text = text.split('\n').filter(line => !/^\s*(?:\/\/|#)/.test(line)).join('\n');
  return text.trim() + '\n';
}

function buildRepairHints(diags) {
  const hints = [];
  const joined = diags.map(d => (String(d.code || '') + ' ' + String(d.message || '') + ' ' + String(d.counterexample || '')).toLowerCase()).join('\n');
  if (/bound|oob|range|index/.test(joined)) {
    hints.push('BOUNDS FIX: Before every dynamic load.scalar/store.scalar on region of size CAP, mask or clamp the index (e.g. %i_s:u64 = bit.and(%i, 8191) or select.scalar) AND place proof.bounds(%i_s < CAP) immediately before the access.');
  }
  if (/terminat|max_steps|loop/.test(joined)) {
    hints.push('LOOP FIX: Every wave.while MUST start with proof.terminates(max_steps = N) for a finite constant N; every wave.for MUST have proof.terminates(steps = N) and proof.affine_bounds(%i < N).');
  }
  if (/wcet|cycle|budget/.test(joined)) {
    hints.push('WCET FIX: Reduce loop trip counts (max_steps) or avoid per-pixel nested loops; draw with gfx_clear + gfx_rect / gfx_circle instead of 65536-iteration scalar loops.');
  }
  if (/zero_alloc|arena|alloc/.test(joined)) {
    hints.push('ZERO-ALLOC FIX: Remove any arena allocation and store all persistent data inside the State:region_mut<u64,8192> buffer.');
  }
  if (/stack|call_graph/.test(joined)) {
    hints.push('STACK FIX: Add proof.stack_bound(2048) to every @fn and abi.call_graph(max_depth=8, max_stack_bytes=8192, acyclic=true) inside @silicon.');
  }
  if (/parse|syntax|expect|token|brace|unknown/.test(joined)) {
    hints.push('SYNTAX FIX: Remove all comments, avoid nested expressions (strict 3-address SSA), ensure every "{" ends a line and every "}" is on its own line, and use only valid ops (iadd, isub, imul, bit.and/or/xor/shl/shr, cmp.*, select.scalar, call.direct).');
  }
  if (/redef|ssa|type|mismatch|undef/.test(joined)) {
    hints.push('SSA/TYPE FIX: Give every %var a unique name within its @fn, declare explicit types (%v:u64 = ...), and ensure wave.if / wave.else yield identical types.');
  }
  if (/abi|export|region/.test(joined)) {
    hints.push('ABI FIX: Match the exact ABI v2 signature: (Fb:region_mut<u32,65536>, State:region_mut<u64,8192>, Audio:region_mut<i32,1024>, Tick:u64, Ptr:u64, Keys:u64, ParamA:u64, ParamB:u64) -> u64.');
  }
  return hints;
}

function formatRepairPrompt(prevSource, verdict) {
  const gateName = GATES[verdict.gate] || ('gate ' + verdict.gate);
  const diags = Array.isArray(verdict.diagnostics) && verdict.diagnostics.length
    ? verdict.diagnostics
    : [{ code: 'verify.failed', line: 0, message: verdict.reason || 'rejected', counterexample: '' }];
  const hints = buildRepairHints(diags);
  return [
    'Your previous .jots program was REJECTED by ' + gateName + '.',
    'Structured diagnostics JSON:',
    JSON.stringify({ gate: gateName, reason: verdict.reason || '', diagnostics: diags }, null, 2),
    hints.length ? ('Targeted repair guidance:\n- ' + hints.join('\n- ')) : '',
    'Fix EVERY reported issue (including bounds/counterexample, zero_alloc, WCET budget, or ABI) and output ONLY the complete repaired .jots unit.',
    'Previous source:',
    '```jots',
    prevSource.trim(),
    '```',
  ].filter(Boolean).join('\n');
}

const DEFAULT_ENDPOINTS = {
  ollama: 'api/ollama/chat',
  gemini: 'https://generativelanguage.googleapis.com/v1beta/models/',
  openai: 'https://api.openai.com/v1/chat/completions',
  anthropic: 'https://api.anthropic.com/v1/messages',
  openai_compat: 'http://127.0.0.1:1234/v1/chat/completions',
};

async function callAiProvider(config, messages, fetchImpl = fetch) {
  const provider = config.provider || 'ollama';
  const model = (config.model || '').trim();
  const apiKey = (config.apiKey || '').trim();
  if (!model) throw new Error('Select or enter a model name first.');

  if (provider === 'browser') {
    const api = (typeof window !== 'undefined' && window.LanguageModel)
      ? window.LanguageModel
      : (typeof window !== 'undefined' && window.ai && window.ai.languageModel ? window.ai.languageModel : null);
    if (!api || typeof api.create !== 'function') {
      throw new Error('Browser Built-in AI (Prompt API) is not available in this browser.');
    }
    const sysMsg = messages.filter(m => m.role === 'system').map(m => m.content).join('\n');
    const convo = messages.filter(m => m.role !== 'system').map(m => (m.role === 'assistant' ? 'Assistant: ' : 'User: ') + m.content).join('\n\n');
    const opts = {};
    if (sysMsg) opts.systemPrompt = sysMsg;
    if (config.signal) opts.signal = config.signal;
    const session = await api.create(opts);
    try {
      const reply = await session.prompt(convo || 'Hello', config.signal ? { signal: config.signal } : undefined);
      if (!reply) throw new Error('Browser Built-in AI returned an empty response');
      return String(reply);
    } finally {
      try { if (session && typeof session.destroy === 'function') session.destroy(); } catch {}
    }
  }

  if (provider === 'ollama') {
    const url = config.endpoint || DEFAULT_ENDPOINTS.ollama;
    const bodyObj = { model, messages, stream: false, options: { temperature: 0.25 } };
    if (config.submodel) bodyObj.submodel = String(config.submodel).trim();
    if (config.effort) bodyObj.effort = String(config.effort).trim();
    const r = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(bodyObj),
      signal: config.signal,
    });
    const text = await r.text();
    let data = null;
    try { data = JSON.parse(text); } catch { /* non-JSON error */ }
    if (!r.ok) {
      const detail = data && data.error ? data.error : text.slice(0, 160);
      if (model.startsWith('cli:')) {
        const hint = r.status === 502
          ? 'CLI timed out or returned an error (try a faster model / lower Effort, or verify CLI login)'
          : detail;
        throw new Error('Local AI Bridge (' + model + (config.submodel ? ' / ' + config.submodel : '') + ') HTTP ' + r.status + ': ' + hint);
      }
      throw new Error('Ollama HTTP ' + r.status + ': ' + detail);
    }
    const content = data && data.message && typeof data.message.content === 'string'
      ? data.message.content : (data && typeof data.response === 'string' ? data.response : '');
    if (!content) throw new Error((model.startsWith('cli:') ? 'Local AI Bridge' : 'Ollama') + ' returned an empty response');
    return content;
  }

  if (provider === 'gemini') {
    if (!apiKey) throw new Error('Gemini API key is required (stored in sessionStorage only).');
    const baseUrl = (config.endpoint || DEFAULT_ENDPOINTS.gemini).replace(/\/?$/, '/');
    const url = baseUrl + encodeURIComponent(model) + ':generateContent';
    const sys = messages.find(m => m.role === 'system');
    const contents = messages.filter(m => m.role !== 'system').map(m => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: m.content }],
    }));
    const payload = { contents, generationConfig: { temperature: 0.25 } };
    if (sys) payload.systemInstruction = { parts: [{ text: sys.content }] };
    const r = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
      body: JSON.stringify(payload),
      signal: config.signal,
    });
    const data = await r.json().catch(() => null);
    if (!r.ok) throw new Error('Gemini HTTP ' + r.status + ': ' + (data && data.error && data.error.message || r.statusText));
    const parts = data && data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts;
    const content = Array.isArray(parts) ? parts.map(p => p.text || '').join('') : '';
    if (!content) throw new Error('Gemini returned an empty response');
    return content;
  }

  if (provider === 'anthropic') {
    if (!apiKey) throw new Error('Anthropic API key is required (stored in sessionStorage only).');
    const url = config.endpoint || DEFAULT_ENDPOINTS.anthropic;
    const sys = messages.find(m => m.role === 'system');
    const chat = messages.filter(m => m.role !== 'system').map(m => ({ role: m.role, content: m.content }));
    const r = await fetchImpl(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
        'anthropic-dangerous-direct-browser-access': 'true',
      },
      body: JSON.stringify({ model, max_tokens: 4096, temperature: 0.25, system: sys ? sys.content : undefined, messages: chat }),
      signal: config.signal,
    });
    const data = await r.json().catch(() => null);
    if (!r.ok) throw new Error('Anthropic HTTP ' + r.status + ': ' + (data && data.error && data.error.message || r.statusText));
    const content = Array.isArray(data && data.content) ? data.content.map(c => c.text || '').join('') : '';
    if (!content) throw new Error('Anthropic returned an empty response');
    return content;
  }

  // openai or openai_compat
  const url = provider === 'openai_compat'
    ? (config.endpoint || DEFAULT_ENDPOINTS.openai_compat)
    : (config.endpoint || DEFAULT_ENDPOINTS.openai);
  if (provider === 'openai' && !apiKey) throw new Error('OpenAI API key is required (stored in sessionStorage only).');
  const headers = { 'Content-Type': 'application/json' };
  if (apiKey) headers.Authorization = 'Bearer ' + apiKey;
  const r = await fetchImpl(url, {
    method: 'POST',
    headers,
    body: JSON.stringify({ model, messages, temperature: 0.25 }),
    signal: config.signal,
  });
  const data = await r.json().catch(() => null);
  if (!r.ok) throw new Error('OpenAI HTTP ' + r.status + ': ' + (data && data.error && data.error.message || r.statusText));
  const content = data && data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content || '';
  if (!content) throw new Error('OpenAI returned an empty response');
  return content;
}

async function runAiRepairLoop({ prompt, config, wcetBudget = 50000000, maxRounds = 5, fetchImpl = fetch, evaluate, onStep = () => {} }) {
  const limit = Math.max(1, Math.min(5, Number(maxRounds) || 5));
  const messages = [
    { role: 'system', content: buildAiSystemPrompt(wcetBudget) },
    { role: 'user', content: 'Synthesize a complete verified jot OS app for this user request. Reply ONLY with ```jots ... ``` code (no prose, no questions):\n' + prompt },
  ];
  const steps = [];
  for (let round = 1; round <= limit; round++) {
    if (config.signal && config.signal.aborted) throw Object.assign(new Error('Cancelled by user'), { name: 'AbortError' });
    onStep({ round, maxRounds: limit, status: round === 1 ? 'GENERATING' : 'REPAIRING', message: 'waiting for ' + (config.model || config.provider) + (config.submodel ? ' (' + config.submodel + ')' : '') });
    const raw = await callAiProvider(config, messages, fetchImpl);
    if (config.signal && config.signal.aborted) throw Object.assign(new Error('Cancelled by user'), { name: 'AbortError' });
    const source = extractJotsSource(raw);
    onStep({ round, maxRounds: limit, status: 'VERIFYING', bytes: source.length, message: 'received ' + source.length + ' B -> proving & compiling' });
    const verdict = await evaluate(source, round);
    const ok = verdict && verdict.gate === 0 && !!verdict.module;
    const step = {
      round,
      status: ok ? 'VERIFIED' : 'REJECTED',
      gate: verdict ? verdict.gate : 4,
      reason: verdict ? verdict.reason : 'evaluation failed',
      diagnostics: verdict && Array.isArray(verdict.diagnostics) ? verdict.diagnostics : [],
      smt: verdict ? verdict.smt : null,
      cert: verdict ? verdict.cert : null,
      telemetry: verdict ? verdict.telemetry : null,
      source,
    };
    steps.push(step);
    onStep(step);
    if (ok) {
      return { ok: true, rounds: round, source, module: verdict.module, cert: verdict.cert, telemetry: verdict.telemetry, steps };
    }
    messages.push({ role: 'assistant', content: '```jots\n' + source.trim() + '\n```' });
    messages.push({ role: 'user', content: formatRepairPrompt(source, step) });
  }
  const last = steps[steps.length - 1];
  return { ok: false, rounds: steps.length, reason: last ? last.reason : 'exhausted repair rounds', steps };
}

// ---- Kernel attachment -----------------------------------------------------------------------------------------
let kernel = null;
let pit = 0n;                       // 60 Hz ticks: the only thing the kernel may ask this shell for

function attachKernel(instance) {
  const x = instance.exports;
  const at = REGIONS.map(r => x['region.' + r].value);
  const osAt = at[6], memAt = at[7];
  const words = new DataView(x.memory.buffer);
  kernel = {
    call: (cmd, a = 0, b = 0, c = 0) => BigInt.asUintN(64, x.jot_os_browser(BigInt(cmd), BigInt(a), BigInt(b), BigInt(c), ...at)),
    word: k => words.getBigUint64(osAt + 8 * k, true),
    setWord: (k, v) => words.setBigUint64(osAt + 8 * k, BigInt(v), true),
    num: k => Number(words.getBigUint64(osAt + 8 * k, true)),
    mem: (off, n) => new Uint8Array(x.memory.buffer, memAt + off, n),
    memView: () => new DataView(x.memory.buffer, memAt),
  };
}

// ---- worker with the .jots toolchain -----------------------------------------------------------------------------
const base = typeof location !== 'undefined' ? new URL('./', location.href).href : '';
let worker = null, seq = 0;
const waiting = new Map();

function startWorker() {
  worker = new Worker('worker.js');
  worker.onmessage = ev => {
    const p = waiting.get(ev.data.id);
    waiting.delete(ev.data.id);
    if (!p) return;
    clearTimeout(p.timer);
    if (ev.data.error) p.reject(new Error(ev.data.error)); else p.resolve(ev.data.result);
  };
  worker.onerror = ev => dropWorker('worker error: ' + (ev.message || 'unknown'));
}

function dropWorker(why) {
  if (worker) worker.terminate();
  worker = null;
  for (const p of waiting.values()) { clearTimeout(p.timer); p.reject(new Error(why)); }
  waiting.clear();
}

function ask(kind, body = {}, limitMs = 30000) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    const timer = setTimeout(() => dropWorker(kind + ' did not finish in ' + limitMs / 1000 + ' s'), limitMs);
    waiting.set(id, { resolve, reject, timer });
    worker.postMessage({ id, kind, ...body });
  });
}

// A program that made the toolchain hang costs its worker; the next one gets a fresh, re-certified toolchain.
async function toolchain(kind, body) {
  if (!worker) {
    startWorker();
    await ask('boot', { base });
  }
  return ask(kind, body);
}

// ---- running application ------------------------------------------------------------------------------------------
let screen2d = null, pace2d = null;
let running = null, previous = null;
let lastTelemetry = null, stdlibCount = 0;
const mouse = { x: 64, y: 64, buttons: 0, clicked: 0 };
let keysMask = 0n;
let audioCtx = null, audioEnabled = false, audioNextTime = 0;
const KEY_BITS = {
  ArrowLeft: 0, KeyA: 0, ArrowRight: 1, KeyD: 1, ArrowUp: 2, KeyW: 2, ArrowDown: 3, KeyS: 3,
  Space: 4, Enter: 5, KeyZ: 6, KeyX: 7,
  Digit0: 8, Digit1: 9, Digit2: 10, Digit3: 11, Digit4: 12,
  Digit5: 13, Digit6: 14, Digit7: 15, Digit8: 16, Digit9: 17,
  Backspace: 18, Escape: 19,
};

function ensureAudio() {
  if (!audioEnabled || typeof AudioContext === 'undefined') return null;
  if (!audioCtx) {
    try { audioCtx = new AudioContext({ sampleRate: 44100 }); } catch { audioCtx = new AudioContext(); }
    audioNextTime = audioCtx.currentTime;
  }
  if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
  return audioCtx;
}

function scheduleAudioFrame(samplesI32) {
  if (!audioEnabled || !samplesI32) return;
  let peak = 0;
  for (let i = 0; i < 735; i++) { const v = Math.abs(samplesI32[i]); if (v > peak) peak = v; }
  if (peak === 0) return;
  const ctx = ensureAudio();
  if (!ctx) return;
  const buf = ctx.createBuffer(1, 735, 44100);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < 735; i++) ch[i] = samplesI32[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  const now = ctx.currentTime;
  if (audioNextTime < now) audioNextTime = now + 0.015;
  if (audioNextTime > now + 0.12) audioNextTime = now + 0.03;
  src.start(audioNextTime);
  audioNextTime += 735 / 44100;
}

// `module` comes from the worker, which compiles nothing that JOT-WASM-CERT/1 did not verify first.
async function load(module, cert, own, originTag = '') {
  const instance = await WebAssembly.instantiate(module);
  const x = instance.exports, st = x['region.State'].value, fb = x['region.Fb'].value;
  const au = x['region.Audio'] ? x['region.Audio'].value : 0;
  const isV2 = !!x['region.Audio'] && Number(x['region.Fb.bytes'] && x['region.Fb.bytes'].value) === 256 * 256 * 4;
  const w = isV2 ? 256 : 128, h = isV2 ? 256 : 128, fbBytes = w * h * 4;
  return {
    x, st, fb, au, abiVer: isV2 ? 2 : 1, w, h, own, originTag, unit: cert.unit, tick: isV2 ? 1 : 0,
    state: new Uint8Array(x.memory.buffer, st, 65536),
    pixels: new Uint8Array(x.memory.buffer, fb, fbBytes),
    audio: isV2 ? new Int32Array(x.memory.buffer, au, 1024) : null,
    image: new ImageData(new Uint8ClampedArray(x.memory.buffer, fb, fbBytes), w, h),
  };
}

// Between two frames: the same program keeps its state and its clock, a different one starts at tick 0/1.
function hotSwap(next) {
  if (running && running.unit === next.unit && running.abiVer === next.abiVer) {
    next.state.set(running.state);
    next.pixels.set(running.pixels);
    next.tick = running.tick;
  }
  previous = running;
  running = next;
  const cv = $('screen');
  if (cv && (cv.width !== next.w || cv.height !== next.h)) {
    cv.width = next.w;
    cv.height = next.h;
    screen2d = cv.getContext('2d');
  }
  const abiBadge = $('abi-badge');
  if (abiBadge) abiBadge.textContent = next.abiVer === 2 ? 'ABI v2 · 256×256 · Keys+Audio' : 'ABI v1 · 128×128';
}

function renderApp() {
  if (!running || !screen2d) return;
  const r = running, buttons = mouse.buttons | mouse.clicked;
  mouse.clicked = 0;
  try {
    if (r.abiVer === 2) {
      const ptr = (BigInt(buttons ? 1 : 0) << 32n) | (BigInt(mouse.y & 255) << 16n) | BigInt(mouse.x & 255);
      r.x.jot_entry(r.fb, r.st, r.au, BigInt(r.tick), ptr, keysMask, BigInt(params.a), BigInt(params.b));
      if (r.audio) scheduleAudioFrame(r.audio);
    } else {
      r.x.jot_entry(BigInt(r.tick), BigInt(mouse.x & 127), BigInt(mouse.y & 127), BigInt(buttons), BigInt(params.a), BigInt(params.b), r.st, r.fb);
    }
  } catch (e) {
    running = previous;
    previous = null;
    report(USER, 4, 0, 'trap at tick ' + r.tick + ': ' + e.message);
    toast('bad', r.unit + ' trapped, the previous generation is back');
    if (!r.own) sendIntent();
    return;
  }
  r.tick++;
  screen2d.putImageData(r.image, 0, 0);
}

// ---- the pipeline: jotverify.wasm, jotc_wasm.wasm, JOT-WASM-CERT/1, app ABI + 6-frame sensory probe --------------
let busy = false, wanted = false, userSource = null, aiBusy = false;

function setPulse(cls, text) {
  const p = $('brain-pulse'), s = $('brain-state');
  if (p) p.className = 'pulse ' + cls;
  if (s) s.textContent = text;
}

function report(cmd, gate, ms, reason) {
  const diag = enc.encode(reason).subarray(0, 1024);
  kernel.mem(MODULE_AT, diag.length).set(diag);
  return kernel.call(cmd, gate, Math.round(ms), diag.length);
}

function writeSenses(vector) {
  const dv = kernel.memView();
  for (let i = 0; i < 8; i++) dv.setBigUint64(MODULE_AT + 8 * i, BigInt(Math.max(0, Math.round(vector[i] || 0))), true);
}

async function judge(source, tamper, wcetBudget = kernel.num(W.wcetMax)) {
  const isV2Source = /region_mut<\s*i32\s*,\s*1024\s*>/.test(source) && /region_mut<\s*u32\s*,\s*65536\s*>/.test(source);
  const effWcet = isV2Source ? 0 : wcetBudget;
  const v = { gate: 0, ms: 0, reason: '', diagnostics: [], smt: null, module: null, cert: null, telemetry: null, codeBytes: 0 };
  const fail = (gate, reason, diagnostics) => {
    v.gate = gate;
    v.reason = reason;
    v.diagnostics = Array.isArray(diagnostics) && diagnostics.length
      ? diagnostics : [{ code: 'gate.' + gate, line: 0, message: reason, counterexample: '' }];
    stage(gate, 'bad', 'REJECTED');
    return v;
  };
  stage(1, 'run', 'proving');
  const b = await toolchain('build', { source });
  v.ms += b.verify.ms;
  v.smt = b.smt || null;
  if (!b.verify.ok) return fail(1, b.verify.reason, b.verify.diagnostics);
  const smtText = v.smt && v.smt.queries ? ' (' + v.smt.proved + '/' + v.smt.queries + ' SMT)' : '';
  stage(1, 'ok', 'VERIFIED ' + b.verify.ms.toFixed(1) + ' ms' + smtText);
  v.ms += b.compile.ms;
  if (!b.compile.ok) return fail(2, b.compile.reason, b.compile.diagnostics);
  v.codeBytes = b.wasm.length;
  stage(2, 'ok', 'BUILT ' + b.compile.ms.toFixed(1) + ' ms, ' + b.wasm.length.toLocaleString('en') + ' B');
  let bytes = b.wasm, flipped = -1;
  if (tamper) {
    if (bytes.length > MODULE_MAX) return fail(3, 'the module does not fit the tamper buffer');
    kernel.mem(MODULE_AT, bytes.length).set(bytes);
    flipped = Number(kernel.call(TAMPER, bytes.length));
    bytes = kernel.mem(MODULE_AT, bytes.length).slice();
  }
  showHex(bytes, flipped);
  stage(3, 'run', 'checking');
  const a = await toolchain('admit', { bytes, wcet: effWcet });
  v.ms += a.cert.ms;
  v.cert = a.cert.json;
  showCert(a.cert.json);
  if (!a.cert.ok) return fail(3, a.cert.reason, a.cert.diagnostics);
  stage(3, 'ok', 'VERIFIED ' + a.cert.ms.toFixed(1) + ' ms');
  if (!a.abi.ok) return fail(4, a.abi.reason, [{ code: 'app.abi', line: 0, message: a.abi.reason, counterexample: '' }]);
  v.module = a.module;
  v.telemetry = a.telemetry;
  return v;
}

async function runCandidate(source, own, originTag = '') {
  const isBrain = !own && kernel.num(W.candBrain) === 1;
  const fault = own ? 0 : kernel.num(W.candFault);
  const label = own ? (originTag || 'your edit') : fault ? 'self-audit candidate' : isBrain ? 'OS brain AST' : 'classic preset';
  resetStages(label + ', ' + source.length.toLocaleString('en') + ' B of .jots');
  setPulse(own && originTag ? 'ai' : 'active', isBrain ? 'proving AST' : 'verifying');
  let v;
  try {
    v = await judge(source, fault === 5);
  } catch (e) {
    v = { gate: 4, ms: 0, reason: 'toolchain: ' + e.message, diagnostics: [], module: null, cert: null, telemetry: null, codeBytes: 0 };
    stage(4, 'bad', 'REJECTED');
  }
  const released = report(own ? USER : VERDICT, v.gate, v.ms, v.reason) === 1n;
  if (released && v.module) {
    if (v.telemetry) lastTelemetry = v.telemetry;
    let goLive = true;
    if (isBrain) {
      setPulse('active', 'observing senses');
      writeSenses(v.telemetry ? v.telemetry.vector : [0, 0, 0, 0, 0, 0, 0, 1]);
      const wcet = v.cert && typeof v.cert.wcet_cycles === 'number' ? v.cert.wcet_cycles : 0;
      goLive = kernel.call(OBSERVE, wcet, v.codeBytes || 0, 0) === 1n;
    }
    if (goLive) {
      const next = await load(v.module, v.cert, own, originTag);
      hotSwap(next);
      const cell = kernel.num(W.liveCell);
      const tag = isBrain && cell < 64 ? 'live · niche #' + cell + ' · fit ' + kernel.num(W.liveFit) : 'generation ' + kernel.num(W.gen);
      stage(4, 'ok', tag);
      toast('ok', (own ? (originTag || 'your edit') : next.unit) + ' certified, ' + tag);
      flash('swapped');
      $('reject').classList.add('past');
      if (!own) {
        showSource(source);
        if (!isBrain) adoptParams();
      }
    } else {
      const cell = kernel.num(W.lastCell), fit = kernel.num(W.lastFit);
      stage(4, 'ok', 'archived · niche #' + cell + ' · fit ' + fit);
      $('reject').classList.add('past');
    }
    setPulse('idle', kernel.num(W.autoThink) ? 'brain listening' : 'brain idle');
    return { ok: true, live: goLive, gate: 0, reason: '', cert: v.cert, telemetry: v.telemetry };
  }
  const line = 'REJECTED by ' + GATES[v.gate] + ': ' + v.reason;
  $('reject').hidden = false;
  $('reject').classList.remove('past');
  $('reject').textContent = line;
  toast('bad', line);
  flash('rejecting');
  setPulse('idle', 'self-repair scheduled');
  return { ok: false, live: false, gate: v.gate, reason: v.reason, diagnostics: v.diagnostics };
}

async function pump() {
  if (busy || aiBusy) return;
  busy = true;
  try {
    if (userSource !== null) {
      const source = userSource;
      userSource = null;
      const r = await runCandidate(source, true);
      note(r.ok ? 'ok' : 'bad', r.ok ? 'Certified and running.' : 'REJECTED by ' + GATES[r.gate] + ': ' + r.reason);
      $('compile').disabled = false;
    } else if (wanted) {
      wanted = false;
      setPulse('active', 'synthesizing AST');
      const n = Number(kernel.call(AUTHOR));
      if (n > 0) {
        const source = dec.decode(kernel.mem(0, n));
        if (!running || kernel.num(W.candFault) > 0 || kernel.num(W.candBrain) === 0) showSource(source);
        await runCandidate(source, false);
      } else {
        setPulse('idle', kernel.num(W.autoThink) ? 'brain listening' : 'brain idle');
      }
    }
  } finally {
    busy = false;
  }
}

// ---- frame loop: one kernel tick per frame, 60 per second -------------------------------------------------------
const PERIOD = 1000 / 60;
let last = 0, owed = 0, frames = 0, fpsSince = 0;
const pace = new Float32Array(180);
let paceAt = 0;

function dueTicks(now) {
  if (!last) { last = now; return 1; }
  const dt = now - last;
  last = now;
  pace[paceAt++ % pace.length] = dt;
  if (dt > 0.75 * PERIOD) { owed = 0; return Math.max(1, Math.round(dt / PERIOD)); }
  owed += dt;
  if (owed < PERIOD - 1) return 0;
  owed = Math.max(0, owed - PERIOD);
  return 1;
}

function displaySettled() {
  return new Promise(done => {
    const t0 = performance.now();
    let prev = 0, steady = 0;
    const probe = now => {
      steady = prev && now - prev < 1.5 * PERIOD ? steady + 1 : 0;
      prev = now;
      if (steady >= 12 || now - t0 > 2000) done(); else requestAnimationFrame(probe);
    };
    requestAnimationFrame(probe);
  });
}

let brainActive = false, brainStarted = false, brainRafId = 0;

function frame(now) {
  if (!brainActive) { brainRafId = 0; return; }
  brainRafId = requestAnimationFrame(frame);
  if (document.hidden) return;
  const due = dueTicks(now);
  if (due === 0) return;
  pit += BigInt(due);
  if (kernel.call(TICK) === 1n) wanted = true;
  renderApp();
  frames++;
  if (now - fpsSince >= 500) {
    $('m-fps').textContent = (frames * 1000 / (now - fpsSince)).toFixed(0);
    frames = 0;
    fpsSince = now;
  }
  if (pit % 6n < BigInt(due)) telemetry();
  if ((wanted || userSource !== null) && !aiBusy) pump();
}

// ---- Cognitive Desktop UI state & renderers ---------------------------------------------------------------------
const params = { a: 96, b: 128 };
let logged = 0, dirty = false, osSource = '', toastTimer = 0;
let mapCells = [], senseRows = [], ucbRows = [], lastMapSig = '';
let ollamaAvailable = false, ollamaModels = [], ollamaSynced = false;

function buildCognitiveDom() {
  const grid = $('map-grid');
  grid.replaceChildren();
  mapCells = [];
  // Y=7 at top (high dynamics), Y=0 at bottom; X=0..7 left to right (spatial complexity)
  for (let y = 7; y >= 0; y--) {
    for (let x = 0; x < 8; x++) {
      const cell = y * 8 + x;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'niche';
      btn.dataset.cell = String(cell);
      btn.title = 'Niche (' + x + ',' + y + ') — empty';
      btn.onmouseenter = btn.onfocus = () => inspectNiche(cell);
      btn.onclick = () => selectNiche(cell);
      grid.append(btn);
      mapCells[cell] = btn;
    }
  }
  const senses = $('senses');
  senses.replaceChildren();
  senseRows = SENSE_META.map(([key, label, max]) => {
    const row = document.createElement('div');
    row.className = 'bar-row';
    const name = document.createElement('span'), track = document.createElement('div'), fill = document.createElement('div'), out = document.createElement('output');
    name.textContent = label;
    track.className = 'bar-track';
    fill.className = 'bar-fill';
    fill.style.width = '0%';
    out.textContent = '0';
    track.append(fill);
    row.append(name, track, out);
    senses.append(row);
    return { key, max, fill, out };
  });
  const ucb = $('ucb-bars');
  ucb.replaceChildren();
  ucbRows = OPERATORS.map(op => {
    const row = document.createElement('div');
    row.className = 'ucb-row';
    const name = document.createElement('span'), track = document.createElement('div'), fill = document.createElement('div'), out = document.createElement('output');
    name.textContent = op;
    track.className = 'bar-track';
    fill.className = 'bar-fill';
    fill.style.width = '0%';
    out.textContent = '0';
    track.append(fill);
    row.append(name, track, out);
    ucb.append(row);
    return { row, fill, out };
  });
}

function readNiche(cell) {
  const occ = kernel.word(W.occMask);
  if (((occ >> BigInt(cell)) & 1n) === 0n) return null;
  const baseW = W.archive + 64 * cell;
  return {
    cell,
    x: cell & 7,
    y: cell >> 3,
    paradigm: kernel.num(baseW),
    nodes: kernel.num(baseW + 1),
    sym: kernel.num(baseW + 6),
    color: kernel.num(baseW + 8),
    math: kernel.num(baseW + 9),
    op: kernel.num(baseW + 13),
    fitness: kernel.num(baseW + 56),
    wcet: kernel.num(baseW + 57),
    bytes: kernel.num(baseW + 58),
    age: kernel.num(baseW + 59),
    rating: kernel.num(baseW + 60) - 1000,
    liveNodes: kernel.num(baseW + 61),
  };
}

function inspectNiche(cell) {
  if (!kernel) return;
  const info = readNiche(cell);
  const el = $('map-hover');
  if (!info) {
    el.textContent = 'Niche #' + cell + ' (' + (cell & 7) + ',' + (cell >> 3) + '): undiscovered';
    return;
  }
  el.textContent = '#' + cell + ' ' + (PARADIGMS[info.paradigm] || 'ast') +
    ' · fit ' + info.fitness + ' · ' + info.liveNodes + ' nodes' +
    (info.math ? ' · lib/math' : '') +
    ' · wcet ' + info.wcet.toLocaleString('en') + ' · gen ' + info.age +
    (info.rating ? ' · vote ' + (info.rating > 0 ? '+' : '') + info.rating : '');
}

function selectNiche(cell) {
  if (!kernel) return;
  if (kernel.call(SELECT_NICHE, cell) === 1n) {
    wanted = true;
    inspectNiche(cell);
    pump();
  }
}

function updateCognitivePanels() {
  const k = kernel;
  const occCount = k.num(W.occCount), evals = k.num(W.evals), bestFit = k.num(W.bestFit);
  const liveCell = k.num(W.liveCell), bestCell = k.num(W.bestCell), lastCell = k.num(W.lastCell);
  $('m-niches').textContent = occCount + ' / 64 (' + evals + ')';
  $('map-sub').textContent = occCount + ' / 64 niches · best ' + bestFit;

  const sig = occCount + ':' + evals + ':' + liveCell + ':' + bestCell + ':' + lastCell + ':' + k.num(W.liveFit);
  if (sig !== lastMapSig) {
    lastMapSig = sig;
    const occ = k.word(W.occMask);
    for (let c = 0; c < 64; c++) {
      const btn = mapCells[c];
      if (!btn) continue;
      const filled = ((occ >> BigInt(c)) & 1n) === 1n;
      if (!filled) {
        btn.className = 'niche';
        btn.style.background = '';
        btn.textContent = '';
        btn.title = 'Niche #' + c + ' (' + (c & 7) + ',' + (c >> 3) + ') — empty';
        continue;
      }
      const baseW = W.archive + 64 * c;
      const para = k.num(baseW) % 3, fit = k.num(baseW + 56), age = k.num(baseW + 59);
      const alpha = (0.22 + 0.72 * Math.min(1, fit / 7000)).toFixed(2);
      btn.className = 'niche filled p' + para +
        (c === liveCell ? ' live' : '') +
        (c === bestCell ? ' best' : '') +
        (c === lastCell ? ' recent' : '');
      btn.style.background = 'rgba(var(--nc), ' + alpha + ')';
      btn.textContent = String(Math.min(99, Math.round(fit / 100)));
      btn.title = '#' + c + ' ' + PARADIGMS[para] + ' fit=' + fit + ' age=' + age;
    }
  }

  // Sensory meters (live OS senses or last probe)
  const useKernelSenses = evals > 0;
  for (let i = 0; i < senseRows.length; i++) {
    const row = senseRows[i];
    const val = useKernelSenses ? k.num(W.senses + i) : (lastTelemetry ? lastTelemetry[row.key] || 0 : 0);
    row.fill.style.width = Math.min(100, Math.round(val * 100 / row.max)) + '%';
    row.out.textContent = String(val);
  }
  const execUs = useKernelSenses ? k.num(W.senses + 7) : (lastTelemetry ? lastTelemetry.exec_us || 0 : 0);

  // UCB1 operator learner bars
  const bestOp = k.num(W.bestOp);
  let maxScore = 1;
  const scores = [];
  for (let i = 0; i < 8; i++) {
    const s = k.num(W.ucbScores + i);
    scores.push(s);
    if (s < 90000 && s > maxScore) maxScore = s;
  }
  for (let i = 0; i < 8; i++) {
    const tries = k.num(W.opTries + i), score = scores[i];
    const pct = tries === 0 ? 100 : Math.min(100, Math.round(score * 100 / maxScore));
    ucbRows[i].row.classList.toggle('top', i === bestOp);
    ucbRows[i].fill.style.width = pct + '%';
    ucbRows[i].out.textContent = String(tries);
  }

  const liveApp = k.num(W.liveApp);
  const paraName = PARADIGMS[k.num(W.livePara)] || 'ast';
  $('brain-sub').textContent = liveApp === 7
    ? paraName + ' · ' + k.num(W.liveNodes0) + '→' + k.num(W.liveNodes1) + ' nodes' + (k.num(W.liveMath) ? ' · lib/math' : '')
    : (liveApp === 6 ? 'user / AI program' : 'classic preset');
  $('brain-stats').textContent =
    'exec ' + execUs + ' us · cogIPC ' + k.num(W.cogIpcOk) + '/' + k.num(W.cogIpcLost) +
    ' · repairs ' + k.num(W.repairs) + ' · promoted ' + k.num(W.promoted) +
    ' · VFS ' + stdlibCount + ' libs';
}

function telemetry() {
  const k = kernel, n = v => k.num(v).toLocaleString('en');
  $('m-sched').textContent = n(W.switches);
  $('m-ipc').textContent = n(W.ipc) + ' / ' + n(W.refused) + ' refused';
  $('m-pmm').textContent = n(W.allocs) + ' / ' + n(W.inUse) + ' in use';
  $('m-gen').textContent = n(W.gen);
  const lost = k.num(W.lost);
  $('m-drop').textContent = lost + ' dropped frame' + (lost === 1 ? '' : 's');
  $('m-drop').classList.toggle('bad', lost > 0);
  if (running) {
    $('app-title').textContent = running.unit + (running.originTag ? ' (' + running.originTag + ')' : running.own ? ' (your edit)' : '');
    const liveApp = k.num(W.liveApp);
    const sub = liveApp === 7 && !running.own
      ? (PARADIGMS[k.num(W.livePara)] || 'ast') + ' · fit ' + k.num(W.liveFit) + ' · tick ' + running.tick.toLocaleString('en')
      : 'tick ' + running.tick.toLocaleString('en');
    $('app-sub').textContent = sub;
  }
  const classicMode = k.num(W.liveApp) < 6;
  const want = k.num(W.wantApp);
  $('apps').childNodes.forEach((b, i) => b.classList.toggle('on', classicMode && i === want));
  updateCognitivePanels();
  drawPace();
  drainLog();
}

function drainLog() {
  const total = kernel.num(W.lines);
  if (total === logged) return;
  const list = $('log'), stick = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  for (logged = Math.max(logged, total - LOG_LINES); logged < total; logged++) {
    const raw = kernel.mem(LOG_AT + (logged % LOG_LINES) * LOG_WIDTH, LOG_WIDTH);
    const end = raw.indexOf(0), text = dec.decode(raw.subarray(0, end < 0 ? LOG_WIDTH : end));
    appendLogLine(text);
  }
  while (list.childElementCount > 300) list.firstElementChild.remove();
  if (stick) list.scrollTop = list.scrollHeight;
}

function appendLogLine(text, cls = '') {
  const list = $('log');
  if (!list) return;
  const li = document.createElement('li');
  li.textContent = text;
  if (cls) li.className = cls;
  else if (/^\[(reject|escape)|rejected by/.test(text)) li.className = 'reject-line';
  else if (/^\[heal|certified/.test(text)) li.className = 'heal-line';
  else if (/^\[(evolve|observe|intent|rate)/.test(text)) li.className = 'evolve-line';
  else if (/^\[(brain|ai)/.test(text)) li.className = 'brain-line';
  else if (/self-audit|^\[audit/.test(text)) li.className = 'audit-line';
  list.append(li);
}

function drawPace() {
  if (!pace2d) return;
  const w = 360, h = 28;
  pace2d.clearRect(0, 0, w, h);
  pace2d.fillStyle = '#202938';
  pace2d.fillRect(0, h - 11, w, 1);                      // 16.7 ms
  for (let i = 0; i < pace.length; i++) {
    const dt = pace[(paceAt + i) % pace.length], y = Math.min(h, dt / PERIOD * 10);
    pace2d.fillStyle = dt > 1.5 * PERIOD ? '#f2b84b' : '#4cc9b0';
    pace2d.fillRect(i * 2, h - y, 1, y);
  }
}

function resetStages(sub) {
  $('pipe-sub').textContent = sub;
  document.querySelectorAll('#stages li').forEach(li => { li.className = ''; li.querySelector('em').textContent = 'waiting'; });
  $('cert').replaceChildren();
  $('hex').textContent = 'no module';
}

function stage(k, cls, text) {
  const li = document.querySelector('#stages li[data-stage="' + k + '"]');
  if (!li) return;
  li.className = cls;
  li.querySelector('em').textContent = text;
}

function showCert(j) {
  const rows = j ? [['unit', j.unit], ['verdict', j.verdict], ['module', j.module_bytes + ' B, ' + j.insts + ' instructions, ' + j.imports + ' imports'],
    ['wcet', j.wcet_cycles === null ? 'unbounded' : Number(j.wcet_cycles).toLocaleString('en') + ' of ' + Number(j.wcet_budget_cycles).toLocaleString('en') + ' steps'],
    ['zero_alloc', String(j.zero_alloc)], ['cert_digest', j.cert_digest], ['sha256_code', j.sha256_code], ['ir_root', j.ir_root]] : [];
  $('cert').replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = k;
    dd.textContent = v === undefined || v === null || v === '' || /^0{64}$/.test(v) ? '-' : v;
    return [dt, dd];
  }));
}

function showHex(bytes, flipped) {
  const from = flipped < 0 ? 0 : Math.max(0, (flipped & ~15) - 80), out = document.createDocumentFragment();
  let run = '';
  for (let o = from; o < Math.min(bytes.length, from + 192); o += 16) {
    const row = bytes.subarray(o, Math.min(o + 16, bytes.length));
    run += o.toString(16).padStart(5, '0') + ' ';
    row.forEach((b, i) => {
      run += ' ';
      const h = b.toString(16).padStart(2, '0');
      if (o + i !== flipped) { run += h; return; }
      const m = document.createElement('mark');
      m.textContent = h;
      out.append(run, m);
      run = '';
    });
    run += '   '.repeat(16 - row.length) + '  ' + Array.from(row, b => b > 31 && b < 127 ? String.fromCharCode(b) : '.').join('') + '\n';
  }
  out.append(run);
  $('hex').replaceChildren(out);
}

function setEditor(text) {
  $('source').value = text;
  numberLines();
}

function numberLines() {
  const n = $('source').value.split('\n').length, g = $('gutter');
  if (g.dataset.n !== String(n)) {
    g.dataset.n = n;
    g.textContent = Array.from({ length: n }, (_, i) => i + 1).join('\n');
  }
  g.scrollTop = $('source').scrollTop;
}

function showSource(source) {
  osSource = source;
  $('src-sub').textContent = (/^@unit (\S+)/m.exec(source) || ['', '?'])[1] + '.jots, ' + source.length.toLocaleString('en') + ' B';
  if (!dirty) setEditor(source);
}

function setDirty(on) {
  dirty = on;
  $('discard').hidden = !on;
  $('src-title').textContent = on ? 'Your edit' : 'Source written by the OS';
}

function note(cls, text) {
  $('edit-note').className = cls;
  $('edit-note').textContent = text;
}

function toast(cls, text) {
  const t = $('toast');
  if (!t) return;
  t.textContent = text;
  t.className = 'show ' + cls;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = cls; }, cls === 'bad' ? 5000 : 2200);
}

function flash(cls) {
  const w = $('window');
  if (!w) return;
  w.classList.remove('rejecting', 'swapped');
  w.classList.add(cls);
  setTimeout(() => w.classList.remove(cls), 1500);
}

function setParams(a, b) {
  params.a = a;
  params.b = b;
  $('pa').value = $('pa-v').textContent = a;
  $('pb').value = $('pb-v').textContent = b;
}

let sliding = 0;
function adoptParams() {
  if (!sliding) setParams(kernel.num(W.wantA), kernel.num(W.wantB));
}

function sendIntent(app = kernel.num(W.wantApp)) {
  kernel.call(INTENT, app, params.a, params.b);
}

// ---- Optional AI configuration & Ollama auto-detection ----------------------------------------------------------
const MODEL_PRESETS = {
  ollama: ['qwen2.5-coder:7b', 'qwen2.5-coder:14b', 'qwen2.5-coder:32b', 'deepseek-coder-v2:16b', 'codellama:13b', 'llama3.2:latest'],
  gemini: ['gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-2.5-flash-lite', 'gemini-2.0-flash'],
  openai: ['gpt-4.1-mini', 'gpt-4.1', 'o4-mini', 'gpt-4o-mini', 'gpt-4o'],
  anthropic: ['claude-sonnet-4-20250514', 'claude-3-7-sonnet-latest', 'claude-3-5-sonnet-latest', 'claude-3-5-haiku-latest'],
  openai_compat: ['local-model', 'qwen2.5-coder-7b-instruct', 'deepseek-coder-v2', 'llama-3.3-70b-instruct'],
};

function selectedModel() {
  const sel = $('ai-model').value;
  return sel === '__custom__' ? ($('ai-model-custom').value || '').trim() : sel.trim();
}

const CLI_LABELS = {
  'cli:claude': 'Claude Code · Subscription CLI (No API Key)',
  'cli:codex': 'Codex CLI · Subscription CLI (No API Key)',
  'cli:gemini': 'Gemini CLI · Subscription CLI (No API Key)',
  'cli:mock': 'Mock CLI · Test Bridge (No API Key)',
};

function populateModelSelect(provider, prefer = '') {
  const sel = $('ai-model');
  const list = provider === 'ollama' && ollamaModels.length ? ollamaModels : (MODEL_PRESETS[provider] || []);
  const options = list.map(name => {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = CLI_LABELS[name] || name;
    return opt;
  });
  const customOpt = document.createElement('option');
  customOpt.value = '__custom__';
  customOpt.textContent = 'Custom…';
  options.push(customOpt);
  sel.replaceChildren(...options);
  if (prefer && list.includes(prefer)) sel.value = prefer;
  else if (list.length) sel.value = list[0];
  else sel.value = '__custom__';
  $('ai-model-custom').hidden = sel.value !== '__custom__';
}

function readAiConfig() {
  const provider = $('ai-provider').value;
  const key = ($('ai-key').value || '').trim() || (sessionStorage.getItem(SESSION_KEY_PREFIX + provider) || '');
  return {
    provider,
    model: selectedModel(),
    apiKey: key,
    endpoint: provider === 'openai_compat' ? $('ai-endpoint').value.trim() : '',
    maxRounds: Math.max(1, Math.min(5, Number($('ai-rounds').value) || 5)),
  };
}

function updateAiBadge() {
  const provider = $('ai-provider').value;
  const model = selectedModel();
  const key = ($('ai-key').value || '').trim();
  const badge = $('ai-badge');
  if (provider === 'ollama') {
    const isCli = model.startsWith('cli:') || ollamaModels.some(m => m.startsWith('cli:'));
    badge.className = 'badge ' + (ollamaAvailable ? (isCli ? 'ai-on' : 'ready') : '');
    badge.textContent = ollamaAvailable
      ? (isCli ? 'Sub CLI · ' + (model.replace(/^cli:/, '') || 'ready') + ' (0 API key)' : 'Ollama · ' + (model || 'ready'))
      : 'Offline · OS Brain';
  } else {
    const ready = provider === 'openai_compat' ? !!$('ai-endpoint').value.trim() : !!key;
    badge.className = 'badge ' + (ready ? 'ai-on' : '');
    badge.textContent = ready ? 'BYOK · ' + provider + (model ? ' (' + model + ')' : '') : 'BYOK · set key';
  }
}

function syncProviderFields() {
  const p = $('ai-provider').value;
  $('ai-key-wrap').hidden = p === 'ollama';
  $('ai-endpoint-wrap').hidden = p !== 'openai_compat';
  $('ai-detect').hidden = p !== 'ollama';
  populateModelSelect(p);
  const stored = sessionStorage.getItem(SESSION_KEY_PREFIX + p) || '';
  $('ai-key').value = stored;
  updateAiBadge();
}

async function detectOllama(quiet = false) {
  if (typeof location !== 'undefined' && !/^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname)) {
    ollamaAvailable = false;
    ollamaModels = [];
    return false;
  }
  try {
    const r = await fetch('api/ollama/tags');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    const list = Array.isArray(data && data.models) ? data.models.map(m => m.name).filter(Boolean) : [];
    ollamaAvailable = true;
    ollamaModels = list;
    if ($('ai-provider').value === 'ollama') populateModelSelect('ollama', list[0] || '');
    const cliCount = list.filter(m => m.startsWith('cli:')).length;
    $('ai-status').textContent = cliCount > 0
      ? 'Subscription AI CLI Bridge detected (0 API keys, ' + cliCount + ' CLI' + (cliCount === 1 ? '' : 's') + ': ' + list.join(', ') + ').'
      : list.length
        ? 'Local Ollama detected via 127.0.0.1 relay (' + list.length + ' model' + (list.length === 1 ? '' : 's') + ').'
        : 'Local bridge reachable, no models detected yet.';
  } catch {
    ollamaAvailable = false;
    ollamaModels = [];
    if ($('ai-provider').value === 'ollama') populateModelSelect('ollama');
    if (!quiet) $('ai-status').textContent = 'No local Subscription CLI bridge (jotbridge --serve) or Ollama detected on relay port. Offline OS Brain or BYOK remain available.';
  }
  updateAiBadge();
}

function renderRepairTrace(steps) {
  const list = $('repair-trace');
  list.hidden = steps.length === 0;
  list.replaceChildren(...steps.map(s => {
    const li = document.createElement('li');
    const cls = s.status === 'VERIFIED' || s.status === 'INSTANTIATED' ? 'ok' : s.status === 'REJECTED' ? 'bad' : 'run';
    li.className = 'repair-step ' + cls;
    const round = document.createElement('b');
    round.textContent = 'R' + s.round;
    const pill = document.createElement('span');
    pill.className = 'pill';
    pill.textContent = s.status;
    const msg = document.createElement('span');
    msg.className = 'msg';
    if (s.status === 'VERIFIED' || s.status === 'INSTANTIATED') {
      const wcet = s.cert && typeof s.cert.wcet_cycles === 'number' ? ' · wcet ' + s.cert.wcet_cycles.toLocaleString('en') : '';
      const cov = s.telemetry ? ' · cov ' + s.telemetry.coverage + ' mot ' + s.telemetry.temporal_motion : '';
      msg.textContent = (s.cert && s.cert.unit || 'unit') + ' passed 4/4 gates' + wcet + cov;
    } else if (s.status === 'REJECTED') {
      const d = s.diagnostics && s.diagnostics[0];
      const cx = d && d.counterexample ? ' [' + d.counterexample + ']' : '';
      msg.textContent = (GATES[s.gate] || 'gate') + ': ' + (d ? d.code + ': ' + d.message + cx : s.reason);
    } else {
      msg.textContent = s.message || 'synthesizing…';
    }
    li.append(round, pill, msg);
    return li;
  }));
}

async function runPromptOffline(text) {
  const raw = enc.encode(text).subarray(0, 2048);
  kernel.mem(MODULE_AT, raw.length).set(raw);
  const mask = Number(kernel.call(PROMPT, raw.length));
  const chips = $('wish-chips');
  const hit = WISHES.filter((_, i) => (mask & (1 << i)) !== 0);
  chips.hidden = false;
  chips.replaceChildren(...(hit.length ? hit : ['novel seed']).map(w => {
    const s = document.createElement('span');
    s.className = 'chip';
    s.textContent = w;
    return s;
  }));
  wanted = true;
  telemetry();
  await pump();
}

async function runAiCoSynth(text) {
  const config = readAiConfig();
  if (config.provider === 'ollama' && !ollamaAvailable) {
    await detectOllama(false);
    if (!ollamaAvailable) {
      $('ai-drawer').hidden = false;
      toast('bad', 'Ollama not detected — configure BYOK in AI Settings or use Guide OS Brain offline.');
      return;
    }
  }
  if ((config.provider === 'gemini' || config.provider === 'openai' || config.provider === 'anthropic') && !config.apiKey) {
    $('ai-drawer').hidden = false;
    toast('bad', 'Enter a ' + config.provider + ' API key in AI Settings (stored in sessionStorage only).');
    return;
  }
  if (aiBusy) return;
  aiBusy = true;
  $('intent-ai').disabled = true;
  const trace = [];
  setPulse('ai', 'AI repair r1/' + config.maxRounds);
  appendLogLine('[ai] co-synthesizing via ' + config.provider + ' (' + config.model + ') for: ' + text.slice(0, 80), 'brain-line');
  try {
    const res = await runAiRepairLoop({
      prompt: text,
      config,
      wcetBudget: kernel.num(W.wcetMax),
      maxRounds: config.maxRounds,
      evaluate: async (source, round) => {
        setPulse('ai', 'AI proving r' + round + '/' + config.maxRounds);
        resetStages('AI round ' + round + '/' + config.maxRounds + ', ' + source.length.toLocaleString('en') + ' B');
        showSource(source);
        return judge(source, false);
      },
      onStep: step => {
        const idx = trace.findIndex(t => t.round === step.round);
        if (idx >= 0) trace[idx] = step; else trace.push(step);
        renderRepairTrace(trace);
        if (step.status === 'REJECTED') {
          appendLogLine('[ai] round ' + step.round + ' REJECTED by ' + GATES[step.gate] + ': ' + step.reason, 'reject-line');
          setPulse('ai', 'AI repairing r' + (step.round + 1) + '/' + config.maxRounds);
        }
      },
    });
    if (res.ok) {
      const released = report(USER, 0, 0, '') === 1n;
      if (released) {
        if (res.telemetry) lastTelemetry = res.telemetry;
        const next = await load(res.module, res.cert, true, 'AI r' + res.rounds);
        hotSwap(next);
        showSource(res.source);
        trace[trace.length - 1] = { ...trace[trace.length - 1], status: 'INSTANTIATED' };
        renderRepairTrace(trace);
        stage(4, 'ok', 'AI live · round ' + res.rounds + ' · gen ' + kernel.num(W.gen));
        toast('ok', 'AI app certified & running in ' + res.rounds + ' round' + (res.rounds === 1 ? '' : 's'));
        flash('swapped');
        $('reject').classList.add('past');
        appendLogLine('[ai] certified & instantiated in ' + res.rounds + ' round(s): ' + res.cert.unit, 'heal-line');
      }
    } else {
      report(USER, trace.length ? trace[trace.length - 1].gate : 1, 0, res.reason || 'AI repair exhausted');
      toast('bad', 'AI repair failed after ' + res.rounds + ' rounds: ' + res.reason);
      flash('rejecting');
    }
  } catch (e) {
    toast('bad', 'AI co-synth error: ' + e.message);
    appendLogLine('[ai] error: ' + e.message, 'reject-line');
  } finally {
    aiBusy = false;
    $('intent-ai').disabled = false;
    setPulse('idle', kernel.num(W.autoThink) ? 'brain listening' : 'brain idle');
    telemetry();
  }
}

async function loadPracticalApp(path, label) {
  try {
    const r = await fetch(path, { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const src = await r.text();
    $('auto-think').checked = false;
    kernel.call(BRAIN_MODE, 0, 0, Number($('speed-pref').value) || 1);
    setEditor(src);
    setDirty(false);
    await runCandidate(src, true, label);
  } catch (e) {
    toast('bad', 'Could not load ' + label + ': ' + e.message);
  }
}

async function loadMcpApp() {
  try {
    const mr = await fetch('mcp_app.json', { cache: 'no-store' });
    if (!mr.ok) throw new Error('No MCP app pushed yet (run jotbridge --mcp --web-dir bin/web)');
    const meta = await mr.json();
    const sr = await fetch(meta.file || 'mcp_app.jots', { cache: 'no-store' });
    if (!sr.ok) throw new Error('HTTP ' + sr.status);
    const src = await sr.text();
    $('auto-think').checked = false;
    kernel.call(BRAIN_MODE, 0, 0, Number($('speed-pref').value) || 1);
    setEditor(src);
    setDirty(false);
    await runCandidate(src, true, 'MCP · ' + (meta.name || 'app'));
  } catch (e) {
    toast('bad', e.message);
  }
}

function wireDesktop() {
  buildCognitiveDom();

  const pWrap = $('practical-apps');
  if (pWrap) {
    PRACTICAL_APPS.forEach(a => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = a.label;
      b.onclick = () => loadPracticalApp(a.path, a.id);
      pWrap.append(b);
    });
  }
  if ($('mcp-load')) $('mcp-load').onclick = loadMcpApp;
  if ($('audio-toggle')) {
    $('audio-toggle').onchange = e => {
      audioEnabled = e.target.checked;
      if (audioEnabled) ensureAudio();
    };
  }
  window.addEventListener('keydown', ev => {
    const tag = ev.target && ev.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    const bit = KEY_BITS[ev.code];
    if (bit !== undefined) {
      keysMask |= (1n << BigInt(bit));
      if (running && running.abiVer === 2 && (bit <= 4 || bit === 18)) ev.preventDefault();
    }
  });
  window.addEventListener('keyup', ev => {
    const bit = KEY_BITS[ev.code];
    if (bit !== undefined) keysMask &= ~(1n << BigInt(bit));
  });
  window.addEventListener('blur', () => { keysMask = 0n; });

  APPS.forEach((name, i) => {
    const b = document.createElement('button');
    b.textContent = name;
    b.onclick = () => sendIntent(i);
    $('apps').append(b);
  });
  FAULTS.forEach(([kind, name]) => {
    const b = document.createElement('button');
    b.textContent = name;
    b.onclick = () => kernel.call(FAULT, kind);
    $('faults').append(b);
  });
  for (const id of ['pa', 'pb']) {
    $(id).oninput = () => {
      setParams(Number($('pa').value), Number($('pb').value));
      clearTimeout(sliding);
      sliding = setTimeout(() => { sliding = 0; sendIntent(); }, 120);
    };
  }
  $('auto').onchange = () => {
    const on = $('auto').checked ? 1 : 0;
    if (on) {
      $('auto-think').checked = false;
      kernel.call(BRAIN_MODE, 1, 1, Number($('speed-pref').value));
    }
    kernel.call(AUTO, on, 360);
  };

  // Brain steering controls
  $('rate-up').onclick = () => { const f = Number(kernel.call(RATE, 1)); toast('ok', 'Rewarded live genome · fitness ' + f); telemetry(); };
  $('rate-down').onclick = () => { const f = Number(kernel.call(RATE, 2)); toast('bad', 'Penalized live genome · fitness ' + f); telemetry(); };
  $('op-mutate').onclick = () => { kernel.call(RATE, 3, 0, 0); wanted = true; pump(); };
  $('op-cross').onclick = () => { kernel.call(RATE, 4, 0, 0); wanted = true; pump(); };
  $('op-novel').onclick = () => { kernel.call(RATE, 5, 0, 0); wanted = true; pump(); };
  const pushBrainMode = () => {
    const on = $('auto-think').checked ? 1 : 0;
    const speed = Number($('speed-pref').value) || 0;
    if (on) $('auto').checked = false;
    kernel.call(BRAIN_MODE, 0, on, speed);
    setPulse('idle', on ? 'brain listening' : 'brain idle');
  };
  $('auto-think').onchange = pushBrainMode;
  $('speed-pref').onchange = pushBrainMode;

  // Unified Intent & AI Co-Synthesizer
  $('intent-form').onsubmit = ev => {
    ev.preventDefault();
    const text = $('intent-input').value.trim();
    if (text) runPromptOffline(text);
    else { kernel.call(RATE, 5, 0, 0); wanted = true; pump(); }
  };
  $('intent-ai').onclick = () => {
    const text = $('intent-input').value.trim() || 'interactive colorful mathematical wave shader';
    runAiCoSynth(text);
  };
  $('ai-toggle').onclick = () => {
    $('ai-drawer').hidden = !$('ai-drawer').hidden;
    if (!$('ai-drawer').hidden && $('ai-provider').value === 'ollama' && !ollamaAvailable) detectOllama(false);
  };
  $('ai-provider').onchange = syncProviderFields;
  $('ai-model').onchange = () => {
    $('ai-model-custom').hidden = $('ai-model').value !== '__custom__';
    if (!$('ai-model-custom').hidden) $('ai-model-custom').focus();
    updateAiBadge();
  };
  $('ai-model-custom').oninput = updateAiBadge;
  $('ai-endpoint').oninput = updateAiBadge;
  $('ai-key').oninput = () => {
    const p = $('ai-provider').value;
    const v = $('ai-key').value.trim();
    if (v) sessionStorage.setItem(SESSION_KEY_PREFIX + p, v);
    else sessionStorage.removeItem(SESSION_KEY_PREFIX + p);
    updateAiBadge();
  };
  $('ai-key-clear').onclick = () => {
    const p = $('ai-provider').value;
    $('ai-key').value = '';
    sessionStorage.removeItem(SESSION_KEY_PREFIX + p);
    updateAiBadge();
  };
  $('ai-detect').onclick = () => detectOllama(false);
  syncProviderFields();

  // Pointer input on 128x128 (ABI v1) or 256x256 (ABI v2) canvas
  const c = $('screen');
  const track = ev => {
    const w = running ? running.w : 128, h = running ? running.h : 128;
    const r = c.getBoundingClientRect();
    mouse.x = Math.max(0, Math.min(w - 1, Math.floor((ev.clientX - r.left) * w / r.width)));
    mouse.y = Math.max(0, Math.min(h - 1, Math.floor((ev.clientY - r.top) * h / r.height)));
    mouse.buttons = ev.buttons & 7;
  };
  c.onpointermove = track;
  c.onpointerdown = ev => { c.setPointerCapture(ev.pointerId); track(ev); mouse.clicked |= mouse.buttons; };
  c.onpointerup = c.onpointercancel = track;
  c.onlostpointercapture = window.onblur = () => { mouse.buttons = 0; };
  c.oncontextmenu = ev => ev.preventDefault();

  // Live .jots editor
  $('source').oninput = () => { if (!dirty) setDirty(true); note('', ''); numberLines(); };
  $('source').onscroll = () => { $('gutter').scrollTop = $('source').scrollTop; };
  $('discard').onclick = () => { setDirty(false); note('', ''); setEditor(osSource); };
  $('compile').onclick = () => {
    $('compile').disabled = true;
    note('', 'The OS is proving your source.');
    userSource = $('source').value;
  };
  $('compile').disabled = false;

  $('shutdown').onclick = async () => {
    try {
      const r = await fetch('api/shutdown', { method: 'POST' });
      if (!r.ok || !(await r.json()).shutting_down) throw new Error('HTTP ' + r.status);
      $('status').textContent = 'running, server stopped';
      $('shutdown').textContent = 'Server stopped';
      $('shutdown').disabled = true;
    } catch {
      toast('bad', 'No jotos server answers here: this page is served by something else, or it has already stopped.');
    }
  };
}

async function boot() {
  screen2d = $('screen').getContext('2d');
  pace2d = $('pace').getContext('2d');
  document.addEventListener('visibilitychange', () => { last = 0; owed = 0; frames = 0; fpsSince = performance.now(); });
  $('status').textContent = 'certifying the toolchain';
  startWorker();
  const { trust, os, opt, desk, stdlib } = await ask('boot', { base }, 60000);
  stdlibCount = Array.isArray(stdlib) ? stdlib.length : 0;
  window.__jotOptModule = opt || null;
  window.__jotDeskModule = desk || null;
  window.__jotAsk = ask;
  let brainStartPromise = null;
  async function ensureBrainRunning() {
    if (!kernel || !brainActive) return;
    if (!brainStarted) {
      if (brainStartPromise) return brainStartPromise;
      brainStartPromise = (async () => {
        if (!ollamaSynced) detectOllama(true).catch(() => {});
        wanted = true; // BOOT leaves the wish for the first AST brain program behind
        for (let tries = 0; tries < 4 && !running && brainActive; tries++) {
          wanted = true;
          await pump();
          if (kernel.num(40) !== 1) break;
        }
        kernel.call(BRAIN_MODE, 0, $('auto-think').checked ? 1 : 0, Number($('speed-pref').value) || 1);
        telemetry();
        await displaySettled();
        brainStarted = true;
        $('status').textContent = 'running';
        setPulse('idle', $('auto-think').checked ? 'brain listening' : 'brain idle');
        if (brainActive && !brainRafId) {
          last = 0; owed = 0; frames = 0; fpsSince = performance.now();
          brainRafId = requestAnimationFrame(frame);
        }
      })();
      return brainStartPromise;
    }
    if (!brainRafId) {
      last = 0; owed = 0; frames = 0; fpsSince = performance.now();
      brainRafId = requestAnimationFrame(frame);
    }
  }

  const switchTab = mode => {
    const isOpt = mode === 'opt';
    const isDesk = mode === 'desk';
    const isBrain = !isOpt && !isDesk;
    brainActive = isBrain;
    if ($('view-brain')) $('view-brain').hidden = !isBrain;
    if ($('view-opt')) $('view-opt').hidden = !isOpt;
    if ($('view-desk')) $('view-desk').hidden = !isDesk;
    if ($('tab-brain')) $('tab-brain').classList.toggle('active', isBrain);
    if ($('tab-opt')) $('tab-opt').classList.toggle('active', isOpt);
    if ($('tab-desk')) $('tab-desk').classList.toggle('active', isDesk);
    if (window.jotDesk) window.jotDesk.setActive(isDesk);
    if (isOpt && window.jotOpt && window.__jotOptModule) {
      window.jotOpt.init(window.__jotOptModule, ask);
    }
    if (isDesk && window.jotDesk && window.__jotDeskModule) {
      window.jotDesk.init(window.__jotDeskModule, ask);
    }
    if (isBrain) ensureBrainRunning();
  };
  window.__jotSwitchTab = switchTab;
  if ($('tab-desk')) $('tab-desk').onclick = () => switchTab('desk');
  if ($('tab-brain')) $('tab-brain').onclick = () => switchTab('brain');
  if ($('tab-opt')) $('tab-opt').onclick = () => switchTab('opt');
  const initialMode = 'desk';
  const gate = op => {
    if (op !== 56) throw new Error('capability op ' + op + ' is not provided');   // hal_ticks
    return pit;
  };
  attachKernel(await WebAssembly.instantiate(os, { env: { __jot_cap_gate: gate } }));
  const digest = kernel.call(BOOT).toString(16).padStart(16, '0');
  $('digest').textContent = digest;
  const healthy = kernel.word(W.failed) === 0n;
  $('led').className = 'led ' + (healthy ? 'ok' : 'bad');
  $('status').textContent = healthy ? 'running' : 'self check failed';
  for (const t of trust) {
    appendLogLine('[trust] ' + t.name + ' ' + t.bytes.toLocaleString('en') + ' B VERIFIED by JOT-WASM-CERT/1 in ' + t.ms.toFixed(0) + ' ms, cert ' + t.cert.cert_digest.slice(0, 16));
  }
  if (stdlibCount > 0) {
    appendLogLine('[trust] stdlib VFS mounted: ' + stdlib.map(f => f.path).join(', '));
  }
  if (!healthy) return;
  wireDesktop();
  adoptParams();
  telemetry();
  switchTab(initialMode);
}

function exportBrainVault() {
  if (!kernel) return null;
  const occMask = kernel.word(W.occMask);
  const elites = [];
  for (let c = 0; c < 64; c++) {
    if (((occMask >> BigInt(c)) & 1n) === 0n) continue;
    const base = W.archive + c * 64;
    const words = [];
    for (let k = 0; k < 64; k++) words.push(kernel.word(base + k).toString());
    elites.push({ c, words });
  }
  const opTries = [], opRewards = [];
  for (let i = 0; i < 8; i++) {
    opTries.push(kernel.num(W.opTries + i));
    opRewards.push(kernel.num(W.opRewards + i));
  }
  return {
    occMask: occMask.toString(),
    occCount: kernel.num(W.occCount),
    discoveries: kernel.num(W.discoveries),
    evals: kernel.num(W.evals),
    bestFit: kernel.num(W.bestFit),
    bestCell: kernel.num(W.bestCell),
    opTries,
    opRewards,
    elites,
  };
}

function importBrainVault(st) {
  if (!kernel || !st) return false;
  if (st.occMask !== undefined) kernel.setWord(W.occMask, BigInt(st.occMask));
  if (st.occCount !== undefined) kernel.setWord(W.occCount, st.occCount);
  if (st.discoveries !== undefined) kernel.setWord(W.discoveries, st.discoveries);
  if (st.evals !== undefined) kernel.setWord(W.evals, st.evals);
  if (st.bestFit !== undefined) kernel.setWord(W.bestFit, st.bestFit);
  if (st.bestCell !== undefined) kernel.setWord(W.bestCell, st.bestCell);
  if (Array.isArray(st.opTries)) {
    for (let i = 0; i < 8 && i < st.opTries.length; i++) kernel.setWord(W.opTries + i, st.opTries[i]);
  }
  if (Array.isArray(st.opRewards)) {
    for (let i = 0; i < 8 && i < st.opRewards.length; i++) kernel.setWord(W.opRewards + i, st.opRewards[i]);
  }
  if (Array.isArray(st.elites)) {
    for (const el of st.elites) {
      if (el.c < 0 || el.c > 63 || !Array.isArray(el.words)) continue;
      const base = W.archive + el.c * 64;
      for (let k = 0; k < 64 && k < el.words.length; k++) kernel.setWord(base + k, BigInt(el.words[k]));
    }
  }
  updateCognitivePanels();
  return true;
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  window.jotAiBridge = {
    callAiProvider,
    extractJotsSource,
    formatRepairPrompt,
    readAiConfig,
    detectOllama,
    syncOllamaModels: (ok, models) => {
      ollamaSynced = true;
      ollamaAvailable = !!ok;
      ollamaModels = Array.isArray(models) ? models.slice() : [];
      if ($('ai-provider') && $('ai-provider').value === 'ollama') populateModelSelect('ollama');
      updateAiBadge();
    },
    runAiRepairLoop,
    loadPracticalApp,
    loadMcpApp,
    exportBrainVault,
    importBrainVault,
    isBridgeReady: () => ollamaAvailable,
  };
  boot().catch(e => {
    if ($('led')) $('led').className = 'led bad';
    if ($('status')) $('status').textContent = 'boot refused';
    toast('bad', e.message);
  });
}
