// jot OS build worker: runs the pure-.jots toolchain (jotverify.wasm, jotc_wasm.wasm) off the frame loop.
// It decides nothing itself: every verdict below is the exit code and the JSON of a .jots program.
'use strict';

const U64_MAX = (1n << 64n) - 1n;
const APP_EXTENT = 65536;       // bytes of State and of Fb in the sealed app ABI
const OS_CAPS = 1 << 14;        // jot_os_browser is granted irq (the 60 Hz PIT) and nothing else
const ALL_TOOL_CAPS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);  // stdio, fs_read, fs_write, args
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
  const root = await loadCompiler(base + 'jotc_wasm.wasm');
  compiler = root.module;
  const trust = [];
  const admit = (name, bytes, policy) => {
    const c = certify(bytes, policy);
    trust.push({ name, bytes: bytes.length, ms: c.ms, ok: c.ok, reason: c.reason, cert: c.json });
    if (!c.ok) throw new Error(name + ' refused by JOT-WASM-CERT/1: ' + c.reason);
  };
  admit('jotc_wasm.wasm', root.bytes, { caps: ALL_TOOL_CAPS });
  const [pv, os] = await Promise.all(['jotverify.wasm', 'jot_os_browser.wasm'].map(
    async f => new Uint8Array(await (await fetchBytes(base + f)).arrayBuffer())));
  admit('jotverify.wasm', pv, { caps: ALL_TOOL_CAPS });
  admit('jot_os_browser.wasm', os, { caps: OS_CAPS, zeroAlloc: true });
  const stdlib = await loadStdlib(base);
  stdlibFiles = stdlib.files;
  prover = await WebAssembly.compile(pv);
  return { trust, os: await WebAssembly.compile(os), stdlib: stdlib.manifest.files };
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

// Stage 4: the sealed app ABI and a trial of three frames, on an instance of a module that is already certified.
function trial(module) {
  if (WebAssembly.Module.imports(module).length !== 0) return 'the module has imports';
  const x = new WebAssembly.Instance(module).exports;
  const st = x['region.State'], fb = x['region.Fb'];
  if (typeof x.jot_entry !== 'function' || x.jot_entry.length !== 8 || !x.memory || !st || !fb) {
    return 'the unit does not export the sealed app ABI (6 u64, State, Fb)';
  }
  const sb = x['region.State.bytes'], fbb = x['region.Fb.bytes'];
  if (Number(sb && sb.value) !== APP_EXTENT || Number(fbb && fbb.value) !== APP_EXTENT) return 'State and Fb must be u32 x 16384';
  try {
    for (let t = 0n; t < 3n; t++) x.jot_entry(t, 64n, 64n, t & 1n, 96n, 128n, st.value, fb.value);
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

// Frames 0..2 with a resting pointer, 3..5 with a pressed and moving one; a second instance never sees the pointer move.
function probeApp(module, cert) {
  const start = () => {
    const x = new WebAssembly.Instance(module).exports, st = x['region.State'].value, fb = x['region.Fb'].value;
    return {
      frame: (t, mx, my, buttons) => x.jot_entry(t, mx, my, buttons, 96n, 128n, st, fb),
      shot: () => new Uint8Array(x.memory.buffer, fb, APP_EXTENT).slice(),
    };
  };
  const app = start(), control = start(), shots = [];
  let ms = 0;
  for (let t = 0n; t < 6n; t++) {
    const t0 = performance.now();
    if (t < 3n) app.frame(t, 64n, 64n, 0n); else app.frame(t, 44n + t * 9n, 52n + t * 7n, 1n);
    if (t > 0n) ms += performance.now() - t0;
    shots.push(app.shot());
    control.frame(t, 64n, 64n, 0n);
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
    wcet_efficiency: permille(1 - used / Math.max(1, budget)),
    exec_us: Math.max(1, Math.round(ms * 1000 / 5)),
  };
  telemetry.vector = Object.values(telemetry);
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

self.onmessage = async ev => {
  const { id, kind, base, source, bytes, wcet } = ev.data;
  try {
    let result;
    if (kind === 'boot') result = await boot(base);
    else if (kind === 'build') result = build(source);
    else if (kind === 'admit') result = admitApp(bytes, wcet);
    else throw new Error('unknown request ' + kind);
    self.postMessage({ id, result });
  } catch (e) {
    self.postMessage({ id, error: String(e && e.message || e) });
  }
};
