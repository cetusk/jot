// jot OS build worker: runs the pure-.jots toolchain (jotverify.wasm, jotc_wasm.wasm) off the frame loop.
// It decides nothing itself: every verdict below is the exit code and the JSON of a .jots program.
'use strict';

const U64_MAX = (1n << 64n) - 1n;
const APP_EXTENT = 65536;       // bytes of State and of Fb in the sealed app ABI
const OS_CAPS = 1 << 14;        // jot_os_browser is granted irq (the 60 Hz PIT) and nothing else
const ALL_TOOL_CAPS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);  // stdio, fs_read, fs_write, args
const VERIFY_TOOL_CAPS = ALL_TOOL_CAPS | (1 << 6);                // + env (JOT_LIB_PATH; browser returns not-found)
const enc = new TextEncoder(), dec = new TextDecoder();

let compiler = null;            // WebAssembly.Module of jotc_wasm.wasm
let prover = null;              // WebAssembly.Module of jotverify.wasm
let stdlibFiles = new Map();    // 'lib/<name>.jots' -> Uint8Array, checked against lib/manifest.json; never written after boot

// One run of a .jots command line tool: fresh instance, fresh memory, in-memory files, no other authority.
function runTool(module, args, files) {
  const out = [], err = [];
  let memory = null;
  const view = (p, n) => new Uint8Array(memory.buffer, Number(p), Number(n));
  const fill = (src, p, cap) => {
    const n = Math.min(src.length, Number(cap));
    view(p, n).set(src.subarray(0, n));
    return BigInt(src.length);
  };
  const gate = (op, a, b, c, d) => {
    switch (op) {
      case 1: out.push(view(a, b).slice()); return b;                                      // stdio_write
      case 9: err.push(view(a, b).slice()); return b;                                      // stderr_write
      case 3: { const f = files.get(dec.decode(view(a, b))); return f ? fill(f, c, d) : U64_MAX; }  // fs_read
      case 4: files.set(dec.decode(view(a, b)), view(c, d).slice()); return d;             // fs_write
      case 6: return Number(a) < args.length ? fill(enc.encode(args[Number(a)]), b, c) : U64_MAX;   // args_copy
      case 7: return BigInt(args.length);                                                  // args_count
      case 10: return U64_MAX;                                                             // env_get (none in browser)
      default: throw new Error('capability op ' + op + ' is not provided');
    }
  };
  const instance = new WebAssembly.Instance(module, { env: { __jot_cap_gate: gate } });
  memory = instance.exports.memory;
  const t0 = performance.now();
  const code = Number(BigInt.asUintN(64, instance.exports._start()));
  const ms = performance.now() - t0;
  const text = parts => parts.map(p => dec.decode(p)).join('');
  let json = null;
  try { json = JSON.parse(text(out)); } catch { /* a tool that prints no JSON is reported as is */ }
  return { code, ms, out: text(out), err: text(err), json };
}

function firstDiagnostic(run) {
  const d = run.json && Array.isArray(run.json.diagnostics) && run.json.diagnostics[0];
  if (d) {
    const at = d.line ? ' (line ' + d.line + ')' : '', cx = d.counterexample ? ' [' + d.counterexample + ']' : '';
    return d.code + ': ' + d.message + cx + at;
  }
  if (run.json && run.json.error) return run.json.error;
  return (run.err || run.out).trim().split('\n')[0] || 'exit code ' + run.code;
}

// Every finding of a tool, in one shape: what a repair loop needs. A failure that a tool reports as text only (a syntax
// error, an unknown @import) becomes one entry, so a refused program never comes back without a diagnostic.
function diagnosticsOf(run, ok) {
  const list = run.json && Array.isArray(run.json.diagnostics) ? run.json.diagnostics : [];
  if (!ok && list.length === 0) {
    const reason = firstDiagnostic(run), m = /^line (\d+): (?:([a-z0-9_.]+): )?/.exec(reason);
    return [{ code: m && m[2] || 'tool.error', line: m ? Number(m[1]) : 0, message: m ? reason.slice(m[0].length) : reason, counterexample: '' }];
  }
  return list.map(d => ({
    code: String(d.code || ''), line: Number(d.line) || 0, message: String(d.message || ''),
    counterexample: d.counterexample ? String(d.counterexample) : '',
  }));
}

// JOT-WASM-CERT/1 over raw module bytes. This is the only road to WebAssembly.instantiate in this program.
function certify(bytes, { caps = 0, wcet = 0, zeroAlloc = false } = {}) {
  const args = ['--verify-wasm', 'm.wasm', '--caps', String(caps), '--json'];
  if (wcet) args.push('--wcet', String(wcet));
  if (zeroAlloc) args.push('--zero-alloc');
  const run = runTool(compiler, args, new Map([['m.wasm', bytes]]));
  const ok = run.code === 0 && !!run.json && run.json.verdict === 'VERIFIED';
  return { ok, code: run.code, ms: run.ms, json: run.json, reason: ok ? '' : firstDiagnostic(run), diagnostics: diagnosticsOf(run, ok) };
}

async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
  return r;
}

// jotc_wasm.wasm is the root of trust. Streaming needs `application/wasm`; any other server gets the ArrayBuffer road.
async function loadCompiler(url) {
  const r = await fetchBytes(url);
  const copy = r.clone();
  let module = null;
  if (typeof WebAssembly.compileStreaming === 'function') {
    try { module = await WebAssembly.compileStreaming(copy); } catch { module = null; }
  }
  const bytes = new Uint8Array(await r.arrayBuffer());
  return { bytes, module: module || await WebAssembly.compile(bytes) };
}

const hex = buffer => Array.from(new Uint8Array(buffer), b => b.toString(16).padStart(2, '0')).join('');

// The library modules that programs may @import: lib/manifest.json names them, their sizes and their SHA-256.
async function loadStdlib(base) {
  const load = async path => new Uint8Array(await (await fetchBytes(base + path)).arrayBuffer());
  const manifest = JSON.parse(dec.decode(await load('lib/manifest.json')));
  if (!manifest || manifest.schema !== 'jot.stdlib.vfs/1' || !Array.isArray(manifest.files)) throw new Error('lib/manifest.json is not jot.stdlib.vfs/1');
  const listed = await Promise.all(manifest.files.map(async f => {
    if (!/^lib\/[a-z0-9_]+\.jots$/.test(f.path)) throw new Error('lib/manifest.json names a file outside lib/');
    const bytes = await load(f.path);
    if (bytes.length !== f.bytes) throw new Error(f.path + ': ' + bytes.length + ' bytes, lib/manifest.json says ' + f.bytes);
    if (hex(await crypto.subtle.digest('SHA-256', bytes)) !== f.sha256) throw new Error(f.path + ' does not have the SHA-256 of lib/manifest.json');
    return [f.path, bytes];
  }));
  const files = new Map(listed);
  if (files.size !== listed.length) throw new Error('lib/manifest.json names a file twice');
  return { files, manifest };
}

async function boot(base) {
  // Pipeline all network fetches in parallel at boot instead of waiting sequentially.
  const rootP = loadCompiler(base + 'jotc_wasm.wasm');
  const modBytesP = Promise.all(['jotverify.wasm', 'jot_os_browser.wasm', 'jot_os_opt.wasm', 'jot_os_desk.wasm'].map(
    async f => new Uint8Array(await (await fetchBytes(base + f)).arrayBuffer())));
  const stdlibP = loadStdlib(base);

  const root = await rootP;
  compiler = root.module;
  const trust = [];
  const admit = (name, bytes, policy) => {
    const c = certify(bytes, policy);
    trust.push({ name, bytes: bytes.length, ms: c.ms, ok: c.ok, reason: c.reason, cert: c.json });
    if (!c.ok) throw new Error(name + ' refused by JOT-WASM-CERT/1: ' + c.reason);
  };
  admit('jotc_wasm.wasm', root.bytes, { caps: ALL_TOOL_CAPS });
  const [pv, os, opt, desk] = await modBytesP;
  admit('jotverify.wasm', pv, { caps: VERIFY_TOOL_CAPS });
  admit('jot_os_browser.wasm', os, { caps: OS_CAPS, zeroAlloc: true });
  admit('jot_os_opt.wasm', opt, { caps: 0, zeroAlloc: true });
  admit('jot_os_desk.wasm', desk, { caps: OS_CAPS, zeroAlloc: true });

  const [[pvMod, osMod, optMod, deskMod], stdlib] = await Promise.all([
    Promise.all([
      WebAssembly.compile(pv),
      WebAssembly.compile(os),
      WebAssembly.compile(opt),
      WebAssembly.compile(desk),
    ]),
    stdlibP,
  ]);
  stdlibFiles = stdlib.files;
  prover = pvMod;
  return { trust, os: osMod, opt: optMod, desk: deskMod, stdlib: stdlib.manifest.files };
}

// Stage 1 and 2: jotverify.wasm, then jotc_wasm.wasm. The bytes returned here are not trusted yet.
// `diagnostics` holds the findings of the stage that decided, `smt` the proof statistics of jotverify.
function build(source) {
  const files = new Map(stdlibFiles);
  files.set('app.jots', enc.encode(source));
  const v = runTool(prover, ['app.jots', '--json'], files);
  const verify = { ok: v.code === 0, code: v.code, ms: v.ms, json: v.json, reason: v.code === 0 ? '' : firstDiagnostic(v), diagnostics: diagnosticsOf(v, v.code === 0) };
  const smt = v.json ? {
    queries: v.json.smt_queries || 0, proved: v.json.smt_proved || 0, refuted: v.json.smt_refuted || 0,
    deferred: v.json.smt_deferred || 0, conflicts: v.json.cdcl_conflicts || 0,
  } : null;
  if (!verify.ok) return { verify, diagnostics: verify.diagnostics, smt };
  const c = runTool(compiler, ['app.jots', '-o', 'app.wasm', '--json'], files);
  const wasm = files.get('app.wasm');
  const ok = c.code === 0 && !!wasm;
  const compile = { ok, code: c.code, ms: c.ms, json: c.json, reason: ok ? '' : firstDiagnostic(c), diagnostics: diagnosticsOf(c, ok) };
  return { verify, compile, wasm: ok ? wasm : null, diagnostics: verify.diagnostics.concat(compile.diagnostics), smt };
}

const APP2_FB_BYTES = 256 * 256 * 4;
const APP3_FB_BYTES = 640 * 360 * 4;
const APP2_AUDIO_BYTES = 1024 * 4;

function detectAppAbi(x) {
  if (!x || typeof x.jot_entry !== 'function' || x.jot_entry.length !== 8 || !x.memory) return null;
  const st = x['region.State'], fb = x['region.Fb'], au = x['region.Audio'];
  const sb = Number(x['region.State.bytes'] && x['region.State.bytes'].value);
  const fbb = Number(x['region.Fb.bytes'] && x['region.Fb.bytes'].value);
  const aub = Number(x['region.Audio.bytes'] && x['region.Audio.bytes'].value);
  if (st && fb && au && sb === APP_EXTENT && fbb === APP3_FB_BYTES && aub === APP2_AUDIO_BYTES) {
    return { ver: 3, w: 640, h: 360, fbBytes: APP3_FB_BYTES, stBytes: APP_EXTENT, audioBytes: APP2_AUDIO_BYTES };
  }
  if (st && fb && au && sb === APP_EXTENT && fbb === APP2_FB_BYTES && aub === APP2_AUDIO_BYTES) {
    return { ver: 2, w: 256, h: 256, fbBytes: APP2_FB_BYTES, stBytes: APP_EXTENT, audioBytes: APP2_AUDIO_BYTES };
  }
  if (st && fb && sb === APP_EXTENT && fbb === APP_EXTENT) {
    return { ver: 1, w: 128, h: 128, fbBytes: APP_EXTENT, stBytes: APP_EXTENT, audioBytes: 0 };
  }
  return null;
}

// Stage 4: the sealed app ABI (v1 128x128, v2 256x256, or v3 640x360 HD + Keyboard/Gamepad + Audio) and a trial of three frames.
function trial(module) {
  if (WebAssembly.Module.imports(module).length !== 0) return 'the module has imports';
  const x = new WebAssembly.Instance(module).exports;
  const abi = detectAppAbi(x);
  if (!abi) {
    return 'the unit does not export sealed app ABI v1 (128x128), v2 (256x256), or v3 (640x360 HD)';
  }
  const st = x['region.State'].value, fb = x['region.Fb'].value;
  try {
    if (abi.ver >= 2) {
      const au = x['region.Audio'].value;
      const cx = BigInt(abi.w >> 1), cy = BigInt(abi.h >> 1);
      for (let t = 1n; t <= 3n; t++) {
        const ptr = ((t & 1n) << 32n) | (cy << 16n) | cx;
        x.jot_entry(fb, st, au, t, ptr, t & 1n, 128n, 128n);
      }
    } else {
      for (let t = 0n; t < 3n; t++) x.jot_entry(t, 64n, 64n, t & 1n, 96n, 128n, st, fb);
    }
  } catch (e) {
    return 'trap in the trial frames: ' + e.message;
  }
  return '';
}

// ---- what a certified app does on the screen: six frames, two instances, eight integers ---------------------------
const PIXELS = 128 * 128;

const permille = x => Math.max(0, Math.min(1000, Math.round(1000 * x)));

// 0 at 0, 1 at `peak`, and a fast fall beyond it: too little and too much both score low.
function bell(x, peak) {
  const r = x / peak, y = 2 * r / (1 + r * r);
  return r > 1 ? y * y : y;
}

// Mean difference of two frames per color channel, 0..255.
function meanDifference(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
  return sum / (3 * PIXELS);
}

// Share of the pixels that visibly differ (a channel by more than 8) from the most common color.
function coverageOf(fb) {
  const colors = new Uint32Array(PIXELS);
  for (let p = 0; p < PIXELS; p++) colors[p] = fb[4 * p] << 16 | fb[4 * p + 1] << 8 | fb[4 * p + 2];
  const sorted = colors.slice().sort();
  let ground = sorted[0], most = 0;
  for (let i = 0, from = 0; i < PIXELS; i++) {
    if (sorted[i] !== sorted[from]) from = i;
    if (i - from + 1 > most) { most = i - from + 1; ground = sorted[i]; }
  }
  const r = ground >> 16, g = ground >> 8 & 255, b = ground & 255;
  let n = 0;
  for (let i = 0; i < fb.length; i += 4) if (Math.abs(fb[i] - r) > 8 || Math.abs(fb[i + 1] - g) > 8 || Math.abs(fb[i + 2] - b) > 8) n++;
  return n / PIXELS;
}

// Shannon entropy of the colors, two bits per channel, as a share of the 6 bits that 64 colors can have.
function entropyOf(fb) {
  const bins = new Uint32Array(64);
  for (let i = 0; i < fb.length; i += 4) bins[(fb[i] >> 6) << 4 | (fb[i + 1] >> 6) << 2 | fb[i + 2] >> 6]++;
  let bits = 0;
  for (const n of bins) if (n) bits -= n / PIXELS * Math.log2(n / PIXELS);
  return bits / 6;
}

// Mean step per channel between neighbors, right and down. White noise has 85, a smooth full-width ramp 2.
function gradientOf(fb) {
  let sum = 0;
  for (let y = 0; y < 128; y++) {
    for (let x = 0; x < 128; x++) {
      const i = 4 * (y * 128 + x);
      for (let c = i; c < i + 3; c++) sum += (x < 127 ? Math.abs(fb[c + 4] - fb[c]) : 0) + (y < 127 ? Math.abs(fb[c + 512] - fb[c]) : 0);
    }
  }
  return sum / (3 * 2 * 127 * 128);
}

// Mean correlation of the luminance with its mirror images (left-right, top-bottom) and its half turn. A flat frame has none.
function symmetryOf(fb) {
  const l = new Float64Array(PIXELS);
  let sum = 0, square = 0;
  for (let p = 0; p < PIXELS; p++) {
    l[p] = 77 * fb[4 * p] + 150 * fb[4 * p + 1] + 29 * fb[4 * p + 2] >> 8;
    sum += l[p];
    square += l[p] * l[p];
  }
  const spread = PIXELS * square - sum * sum;   // integers below 2^53: exact
  if (spread === 0) return 0;
  let total = 0;
  for (const flip of [127, 127 * 128, PIXELS - 1]) {   // p ^ flip mirrors x, y or both
    let cross = 0;
    for (let p = 0; p < PIXELS; p++) cross += l[p] * l[p ^ flip];
    total += Math.max(0, (PIXELS * cross - sum * sum) / spread);
  }
  return total / 3;
}

function downsampleTo128(fb, w, h) {
  const out = new Uint8Array(APP_EXTENT);
  for (let y = 0; y < 128; y++) {
    const sy = Math.floor(y * h / 128);
    for (let x = 0; x < 128; x++) {
      const sx = Math.floor(x * w / 128);
      const si = 4 * (sy * w + sx);
      const di = 4 * (y * 128 + x);
      out[di] = fb[si]; out[di + 1] = fb[si + 1]; out[di + 2] = fb[si + 2]; out[di + 3] = fb[si + 3];
    }
  }
  return out;
}

// Frames 0..2 with a resting pointer, 3..5 with a pressed and moving one; a second instance never sees the pointer move.
function probeApp(module, cert) {
  const start = () => {
    const x = new WebAssembly.Instance(module).exports;
    const abi = detectAppAbi(x);
    const st = x['region.State'].value, fb = x['region.Fb'].value;
    if (abi.ver >= 2) {
      const au = x['region.Audio'].value;
      return {
        abi,
        frame: (t, mx, my, buttons, keys = 0n) => {
          const sx = BigInt(Math.floor(Number(mx) * abi.w / 128) & 1023);
          const sy = BigInt(Math.floor(Number(my) * abi.h / 128) & 1023);
          const ptr = ((buttons & 1n) << 32n) | (sy << 16n) | sx;
          return x.jot_entry(fb, st, au, t + 1n, ptr, keys, 128n, 128n);
        },
        shot: () => downsampleTo128(new Uint8Array(x.memory.buffer, fb, abi.fbBytes), abi.w, abi.h),
        audioPeak: () => {
          const a = new Int32Array(x.memory.buffer, au, 735);
          let pk = 0;
          for (let i = 0; i < 735; i++) { const v = Math.abs(a[i]); if (v > pk) pk = v; }
          return pk;
        },
      };
    }
    return {
      abi,
      frame: (t, mx, my, buttons) => x.jot_entry(t, mx, my, buttons, 96n, 128n, st, fb),
      shot: () => new Uint8Array(x.memory.buffer, fb, APP_EXTENT).slice(),
      audioPeak: () => 0,
    };
  };
  const app = start(), control = start(), shots = [];
  let ms = 0, audioPeak = 0;
  for (let t = 0n; t < 6n; t++) {
    const t0 = performance.now();
    if (t < 3n) app.frame(t, 64n, 64n, 0n, 0n);
    else app.frame(t, 44n + t * 9n, 52n + t * 7n, 1n, (1n << 9n) | 1n);
    if (t > 0n) ms += performance.now() - t0;
    const pk = app.audioPeak();
    if (pk > audioPeak) audioPeak = pk;
    shots.push(app.shot());
    control.frame(t, 64n, 64n, 0n, 0n);
  }
  const fb2 = shots[2], fb3 = shots[3], fb5 = shots[5];
  const reaction = meanDifference(fb5, control.shot());
  const used = cert && typeof cert.wcet_cycles === 'number' ? cert.wcet_cycles : Infinity, budget = cert ? Number(cert.wcet_budget_cycles) || 0 : 0;
  const telemetry = {
    coverage: permille(coverageOf(fb5)),
    spatial_entropy: permille(entropyOf(fb5)),
    edge_structure: permille(bell(gradientOf(fb5), 16)),
    temporal_motion: permille(bell((meanDifference(fb2, fb5) + meanDifference(fb3, fb5)) / 2, 8)),
    symmetry: permille(symmetryOf(fb5)),
    responsiveness: permille(reaction / (reaction + 4)),
    wcet_efficiency: budget > 0 ? permille(1 - used / Math.max(1, budget)) : 800,
    exec_us: Math.max(1, Math.round(ms * 1000 / 5)),
    abi_ver: app.abi.ver,
    width: app.abi.w,
    height: app.abi.h,
    audio_peak: audioPeak,
  };
  telemetry.vector = [
    telemetry.coverage, telemetry.spatial_entropy, telemetry.edge_structure,
    telemetry.temporal_motion, telemetry.symmetry, telemetry.responsiveness,
    telemetry.wcet_efficiency, telemetry.exec_us,
  ];
  return telemetry;
}

// A trap in the trial or in the probe refuses the app: no module leaves this function without six clean frames.
function admitApp(bytes, wcet) {
  const cert = certify(bytes, { caps: 0, wcet, zeroAlloc: true });
  if (!cert.ok) return { cert };
  const module = new WebAssembly.Module(bytes);
  const t0 = performance.now();
  let reason;
  try { reason = trial(module); } catch (e) { reason = e.message; }
  let telemetry = null;
  if (reason === '') {
    try { telemetry = probeApp(module, cert.json); } catch (e) { reason = 'trap in the probe frames: ' + e.message; }
  }
  const abi = { ok: reason === '', ms: performance.now() - t0, reason };
  return { cert, abi, telemetry, module: abi.ok ? module : null };
}

// ---- Phase 4.13: Hierarchical Self-Optimizing OS Core (Equivalence Oracle & Real Micro-Benchmark Probe) --------
const OPT_REGIMES = [
  { id: 0, name: 'balanced',      readyPct: 45, starvePct: 8,  ipcSamePct: 25, ipcRejPct: 25, compThr: 500 },
  { id: 1, name: 'ipc_burst',     readyPct: 30, starvePct: 4,  ipcSamePct: 95, ipcRejPct: 3,  compThr: 500 },
  { id: 2, name: 'reject_storm',  readyPct: 25, starvePct: 4,  ipcSamePct: 5,  ipcRejPct: 92, compThr: 500 },
  { id: 3, name: 'sparse_stream', readyPct: 5,  starvePct: 2,  ipcSamePct: 20, ipcRejPct: 20, compThr: 980 },
  { id: 4, name: 'dense_burst',   readyPct: 35, starvePct: 5,  ipcSamePct: 20, ipcRejPct: 15, compThr: 20  },
  { id: 5, name: 'sched_storm',   readyPct: 90, starvePct: 35, ipcSamePct: 30, ipcRejPct: 20, compThr: 500 },
];
const OPT_SLICE_SCALE = 16; // 16 micro-slices per OS tick -> crisp integer us resolution & 60 FPS headroom
const optWorkloadCache = new Map();

function optRng(seed) {
  let x = BigInt(seed) || 1n;
  return () => {
    x ^= (x << 13n) & U64_MAX;
    x ^= x >> 7n;
    x ^= (x << 17n) & U64_MAX;
    return x;
  };
}

function optMakeWorkload(regimeId) {
  const rid = Number(regimeId) || 0;
  if (optWorkloadCache.has(rid)) return optWorkloadCache.get(rid);
  const cfg = OPT_REGIMES[rid] || OPT_REGIMES[0];
  const rng = optRng(413001 + rid * 997);

  // Subsystem 0: 1024 tasks x 4 u64 [state, prio, wait_ticks, work_cost]
  const tasks = new BigUint64Array(4096);
  let readyCnt = 0, starveCnt = 0;
  for (let t = 0; t < 1024; t++) {
    const rdy = Number(rng() % 100n) < cfg.readyPct ? 1n : 0n;
    const prio = rng() % 16n;
    const starve = Number(rng() % 100n) < cfg.starvePct;
    const wait = starve ? (80n + (rng() % 80n)) : (rng() % 75n);
    const cost = 4n + (rng() % 60n);
    tasks[t * 4] = rdy;
    tasks[t * 4 + 1] = prio;
    tasks[t * 4 + 2] = wait;
    tasks[t * 4 + 3] = cost;
    if (rdy === 1n) { readyCnt++; if (wait >= 80n) starveCnt++; }
  }

  // Subsystem 1: 64 cap slots x 4 arrays + 2048 IPC frames x 4 u64 [src, dst, token, payload]
  const caps = new BigUint64Array(256);
  for (let s = 0; s < 64; s++) {
    caps[s] = BigInt(s + 1);            // epoch
    caps[64 + s] = 1n;                  // rights: SEND bit
    caps[128 + s] = BigInt(0x1000 + s); // object id
    caps[192 + s] = BigInt(s & 3);      // owner
  }
  const inbox = new BigUint64Array(8192);
  let sameCh = 0, badTok = 0;
  for (let i = 0; i < 2048; i++) {
    let s = Number(rng() % 64n), src = BigInt(s & 3), tok = (BigInt(s + 1) << 6n) | BigInt(s);
    const roll = Number(rng() % 100n);
    if (roll < cfg.ipcRejPct) {
      tok = (BigInt(s + 99) << 6n) | BigInt(s); // forged/revoked epoch
      badTok++;
    } else if (roll < cfg.ipcRejPct + cfg.ipcSamePct) {
      s = 7; src = 3n; tok = (8n << 6n) | 7n;
      sameCh++;
    }
    inbox[i * 4] = src;
    inbox[i * 4 + 1] = BigInt((i + 1) & 3);
    inbox[i * 4 + 2] = tok;
    inbox[i * 4 + 3] = rng() & 0xFFFFFFFFn;
  }

  // Subsystem 2: 16384 u32 telemetry stream elements in [0, 1000)
  const stream = new Uint32Array(16384);
  let hitCnt = 0;
  for (let i = 0; i < 16384; i++) {
    const v = Number(rng() % 1000n);
    stream[i] = v;
    if (v >= cfg.compThr) hitCnt++;
  }

  const wl = {
    id: rid, name: cfg.name,
    sched: { N: 1024n, starveCap: 80n, agingShift: 4n, mode: 0n, tasks, readyPct: Math.round(readyCnt * 100 / 1024), starveCnt },
    ipc: { count: 2048n, flags: 0n, caps, inbox, samePct: Math.round(sameCh * 100 / 2048), rejPct: Math.round(badTok * 100 / 2048) },
    compute: { N: 16384n, thr: BigInt(cfg.compThr), scale: 37n, bias: 11n, stream, hitPct: Math.round(hitCnt * 100 / 16384) },
  };
  wl.oracle = [optOracleSched(wl.sched), optOracleIpc(wl.ipc), optOracleCompute(wl.compute)];
  optWorkloadCache.set(rid, wl);
  return wl;
}

function optOracleSched(w) {
  const sh = w.agingShift & 7n;
  let bid = U64_MAX, bkey = 0n, rc = 0n, sc = 0n;
  for (let t = 0n; t < 1024n; t++) {
    if (t >= w.N) continue;
    const base = Number(t) * 4;
    if (w.tasks[base] !== 1n) continue;
    const pr = w.tasks[base + 1], wt = w.tasks[base + 2];
    const sv = wt >= w.starveCap;
    const key = ((pr << sh) + wt + (sv ? 65536n : 0n) + 1n) & U64_MAX;
    if (key > bkey) { bkey = key; bid = t; }
    rc++;
    if (sv) sc++;
  }
  const bscore = bkey > 0n ? bkey - 1n : 0n;
  return { ret: bid, out: [bid, bscore, rc, sc] };
}

function optOracleIpc(w) {
  const FNV0 = 14695981039346656037n, FNVP = 1099511628211n;
  let dlv = 0n, rej = 0n, chk = FNV0;
  const out = new BigUint64Array(8192);
  for (let i = 0n; i < 2048n; i++) {
    if (i >= w.count) continue;
    const b = Number(i) * 4;
    const src = w.inbox[b], dst = w.inbox[b + 1], tok = w.inbox[b + 2], pay = w.inbox[b + 3];
    const slot = Number(tok & 63n), ep = tok >> 6n;
    const ok = ep !== 0n && w.caps[slot] === ep && w.caps[192 + slot] === src && (w.caps[64 + slot] & 1n) === 1n;
    if (ok) {
      const obj = w.caps[128 + slot];
      const ob = Number(dlv) * 4;
      out[ob] = src; out[ob + 1] = dst; out[ob + 2] = obj; out[ob + 3] = pay;
      chk = ((chk ^ pay ^ obj) * FNVP) & U64_MAX;
      dlv++;
    } else {
      rej++;
    }
  }
  return { ret: dlv, meta: [dlv, rej, chk], out };
}

function optOracleCompute(w) {
  const FNV0 = 14695981039346656037n, FNVP = 1099511628211n, M32 = 0xFFFFFFFFn;
  let cnt = 0n, sum = 0n, xh = FNV0;
  const out = new Uint32Array(16384);
  for (let i = 0n; i < 16384n; i++) {
    if (i >= w.N) continue;
    const v = BigInt(w.stream[Number(i)]);
    if (v >= w.thr) {
      const y = (((v * w.scale + w.bias) ^ (v >> 3n)) & M32);
      out[Number(cnt)] = Number(y);
      sum = (sum + y) & U64_MAX;
      xh = ((xh ^ y) * FNVP) & U64_MAX;
      cnt++;
    }
  }
  return { ret: cnt, meta: [cnt, sum, xh], out };
}

function runOptOnce(inst, sub, wl) {
  const x = inst.exports;
  if (sub === 0) {
    const tP = x['region.Tasks'].value, oP = x['region.Out'].value;
    new BigUint64Array(x.memory.buffer, tP, 4096).set(wl.sched.tasks);
    const ret = BigInt.asUintN(64, x.jot_entry(wl.sched.N, wl.sched.starveCap, wl.sched.agingShift, wl.sched.mode, tP, oP));
    const out = new BigUint64Array(x.memory.buffer, oP, 4);
    return { ret, out: [out[0], out[1], out[2], out[3]] };
  }
  if (sub === 1) {
    const cP = x['region.Caps'].value, iP = x['region.Inbox'].value, oP = x['region.Outbox'].value, mP = x['region.Meta'].value;
    new BigUint64Array(x.memory.buffer, cP, 256).set(wl.ipc.caps);
    new BigUint64Array(x.memory.buffer, iP, 8192).set(wl.ipc.inbox);
    const ret = BigInt.asUintN(64, x.jot_entry(wl.ipc.count, wl.ipc.flags, cP, iP, oP, mP));
    const meta = new BigUint64Array(x.memory.buffer, mP, 3);
    const out = new BigUint64Array(x.memory.buffer, oP, Number(ret) * 4).slice();
    return { ret, meta: [meta[0], meta[1], meta[2]], out };
  }
  const iP = x['region.In'].value, oP = x['region.Out'].value, mP = x['region.Meta'].value;
  new Uint32Array(x.memory.buffer, iP, 16384).set(wl.compute.stream);
  const ret = BigInt.asUintN(64, x.jot_entry(wl.compute.N, wl.compute.thr, wl.compute.scale, wl.compute.bias, iP, oP, mP));
  const meta = new BigUint64Array(x.memory.buffer, mP, 3);
  const out = new Uint32Array(x.memory.buffer, oP, Number(ret)).slice();
  return { ret, meta: [meta[0], meta[1], meta[2]], out };
}

function checkOptOracle(module, sub, regimeId) {
  if (WebAssembly.Module.imports(module).length !== 0) return 'subsystem module has imports';
  const inst = new WebAssembly.Instance(module);
  const x = inst.exports;
  if (typeof x.jot_entry !== 'function' || !x.memory) return 'missing jot_entry or memory';
  if (sub === 0) {
    if (!x['region.Tasks'] || !x['region.Out'] || Number(x['region.Tasks.bytes']?.value) !== 32768 || Number(x['region.Out.bytes']?.value) !== 128) {
      return 'sched ABI mismatch (Tasks:u64[4096], Out:u64[16])';
    }
  } else if (sub === 1) {
    if (!x['region.Caps'] || !x['region.Inbox'] || !x['region.Outbox'] || !x['region.Meta'] ||
        Number(x['region.Caps.bytes']?.value) !== 2048 || Number(x['region.Inbox.bytes']?.value) !== 65536 ||
        Number(x['region.Outbox.bytes']?.value) !== 65536 || Number(x['region.Meta.bytes']?.value) !== 128) {
      return 'ipc ABI mismatch';
    }
  } else {
    if (!x['region.In'] || !x['region.Out'] || !x['region.Meta'] ||
        Number(x['region.In.bytes']?.value) !== 65536 || Number(x['region.Out.bytes']?.value) !== 65536 ||
        Number(x['region.Meta.bytes']?.value) !== 128) {
      return 'compute ABI mismatch';
    }
  }
  const regimesToCheck = [regimeId, (regimeId + 3) % 6];
  for (const rid of regimesToCheck) {
    const wl = optMakeWorkload(rid);
    const ref = wl.oracle[sub];
    let got;
    try { got = runOptOnce(inst, sub, wl); } catch (e) { return 'trap in oracle run: ' + e.message; }
    if (got.ret !== ref.ret) return 'semantic drift: return ' + got.ret + ' != oracle ' + ref.ret;
    if (sub === 0) {
      for (let i = 0; i < 4; i++) if (got.out[i] !== ref.out[i]) return 'semantic drift: Out[' + i + '] ' + got.out[i] + ' != ' + ref.out[i];
    } else if (sub === 1) {
      for (let i = 0; i < 3; i++) if (got.meta[i] !== ref.meta[i]) return 'semantic drift: Meta[' + i + '] ' + got.meta[i] + ' != ' + ref.meta[i];
      for (let i = 0; i < Number(ref.ret) * 4; i++) if (got.out[i] !== ref.out[i]) return 'semantic drift: Outbox[' + i + '] mismatch';
    } else {
      for (let i = 0; i < 3; i++) if (got.meta[i] !== ref.meta[i]) return 'semantic drift: Meta[' + i + '] ' + got.meta[i] + ' != ' + ref.meta[i];
      for (let i = 0; i < Number(ref.ret); i++) if (got.out[i] !== ref.out[i]) return 'semantic drift: Out[' + i + '] mismatch';
    }
  }
  return '';
}

function measureOptModule(module, sub, regimeId) {
  const wl = optMakeWorkload(regimeId);
  const inst = new WebAssembly.Instance(module);
  const x = inst.exports;
  const warm = sub === 0 ? 120 : (sub === 1 ? 60 : 30);
  const iters = sub === 0 ? 1200 : (sub === 1 ? 600 : 300);
  let t0, t1;
  if (sub === 0) {
    const tP = x['region.Tasks'].value, oP = x['region.Out'].value;
    new BigUint64Array(x.memory.buffer, tP, 4096).set(wl.sched.tasks);
    for (let i = 0; i < warm; i++) x.jot_entry(wl.sched.N, wl.sched.starveCap, wl.sched.agingShift, wl.sched.mode, tP, oP);
    t0 = performance.now();
    for (let i = 0; i < iters; i++) x.jot_entry(wl.sched.N, wl.sched.starveCap, wl.sched.agingShift, wl.sched.mode, tP, oP);
    t1 = performance.now();
  } else if (sub === 1) {
    const cP = x['region.Caps'].value, iP = x['region.Inbox'].value, oP = x['region.Outbox'].value, mP = x['region.Meta'].value;
    new BigUint64Array(x.memory.buffer, cP, 256).set(wl.ipc.caps);
    new BigUint64Array(x.memory.buffer, iP, 8192).set(wl.ipc.inbox);
    for (let i = 0; i < warm; i++) x.jot_entry(wl.ipc.count, wl.ipc.flags, cP, iP, oP, mP);
    t0 = performance.now();
    for (let i = 0; i < iters; i++) x.jot_entry(wl.ipc.count, wl.ipc.flags, cP, iP, oP, mP);
    t1 = performance.now();
  } else {
    const iP = x['region.In'].value, oP = x['region.Out'].value, mP = x['region.Meta'].value;
    new Uint32Array(x.memory.buffer, iP, 16384).set(wl.compute.stream);
    for (let i = 0; i < warm; i++) x.jot_entry(wl.compute.N, wl.compute.thr, wl.compute.scale, wl.compute.bias, iP, oP, mP);
    t0 = performance.now();
    for (let i = 0; i < iters; i++) x.jot_entry(wl.compute.N, wl.compute.thr, wl.compute.scale, wl.compute.bias, iP, oP, mP);
    t1 = performance.now();
  }
  const perCallUs = ((t1 - t0) * 1000) / iters;
  return { per_call_us: perCallUs, tick_us: Math.max(1, Math.round(perCallUs * OPT_SLICE_SCALE)) };
}

function admitOpt(bytes, sub, wcet, regimeId) {
  const cert = certify(bytes, { caps: 0, wcet: Number(wcet) || 0, zeroAlloc: true });
  if (!cert.ok) return { cert, gate: 3, reason: cert.reason, oracle: { ok: false, reason: 'skipped' } };
  const module = new WebAssembly.Module(bytes);
  const t0 = performance.now();
  const reason = checkOptOracle(module, Number(sub), Number(regimeId) || 0);
  const oracle = { ok: reason === '', ms: performance.now() - t0, reason };
  if (!oracle.ok) return { cert, oracle, gate: 4, reason };
  const timing = measureOptModule(module, Number(sub), Number(regimeId) || 0);
  const wl = optMakeWorkload(Number(regimeId) || 0);
  return {
    cert, oracle, gate: 0, reason: '',
    measured_us: timing.tick_us, per_call_us: timing.per_call_us,
    wcet_cycles: cert.json ? Number(cert.json.wcet_cycles) || 0 : 0,
    code_bytes: bytes.length,
    workload_stats: {
      ready_pct: wl.sched.readyPct, starve_cnt: wl.sched.starveCnt,
      same_pct: wl.ipc.samePct, rej_pct: wl.ipc.rejPct, hit_pct: wl.compute.hitPct,
    },
    module,
  };
}

self.onmessage = async ev => {
  const { id, kind, base, source, bytes, wcet, sub, regime, module } = ev.data;
  try {
    let result;
    if (kind === 'boot') result = await boot(base);
    else if (kind === 'build') result = build(source);
    else if (kind === 'admit') result = admitApp(bytes, wcet);
    else if (kind === 'admitOpt') result = admitOpt(bytes, sub, wcet, regime);
    else if (kind === 'benchOpt') {
      const timing = measureOptModule(module, Number(sub), Number(regime) || 0);
      const wl = optMakeWorkload(Number(regime) || 0);
      result = {
        measured_us: timing.tick_us, per_call_us: timing.per_call_us,
        workload_stats: {
          ready_pct: wl.sched.readyPct, starve_cnt: wl.sched.starveCnt,
          same_pct: wl.ipc.samePct, rej_pct: wl.ipc.rejPct, hit_pct: wl.compute.hitPct,
        },
      };
    }
    else throw new Error('unknown request ' + kind);
    self.postMessage({ id, result });
  } catch (e) {
    self.postMessage({ id, error: String(e && e.message || e) });
  }
};
