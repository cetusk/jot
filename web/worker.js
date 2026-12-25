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

// JOT-WASM-CERT/1 over raw module bytes. This is the only road to WebAssembly.instantiate in this program.
function certify(bytes, { caps = 0, wcet = 0, zeroAlloc = false } = {}) {
  const args = ['--verify-wasm', 'm.wasm', '--caps', String(caps), '--json'];
  if (wcet) args.push('--wcet', String(wcet));
  if (zeroAlloc) args.push('--zero-alloc');
  const run = runTool(compiler, args, new Map([['m.wasm', bytes]]));
  const ok = run.code === 0 && !!run.json && run.json.verdict === 'VERIFIED';
  return { ok, code: run.code, ms: run.ms, json: run.json, reason: ok ? '' : firstDiagnostic(run) };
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
  prover = await WebAssembly.compile(pv);
  return { trust, os: await WebAssembly.compile(os) };
}

// Stage 1 and 2: jotverify.wasm, then jotc_wasm.wasm. The bytes returned here are not trusted yet.
function build(source) {
  const files = new Map([['app.jots', enc.encode(source)]]);
  const v = runTool(prover, ['app.jots', '--json'], files);
  const verify = { ok: v.code === 0, code: v.code, ms: v.ms, json: v.json, reason: v.code === 0 ? '' : firstDiagnostic(v) };
  if (!verify.ok) return { verify };
  const c = runTool(compiler, ['app.jots', '-o', 'app.wasm', '--json'], files);
  const wasm = files.get('app.wasm');
  const ok = c.code === 0 && !!wasm;
  const compile = { ok, code: c.code, ms: c.ms, json: c.json, reason: ok ? '' : firstDiagnostic(c) };
  return { verify, compile, wasm: ok ? wasm : null };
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

function admitApp(bytes, wcet) {
  const cert = certify(bytes, { caps: 0, wcet, zeroAlloc: true });
  if (!cert.ok) return { cert };
  const module = new WebAssembly.Module(bytes);
  const t0 = performance.now();
  let reason;
  try { reason = trial(module); } catch (e) { reason = e.message; }
  const abi = { ok: reason === '', ms: performance.now() - t0, reason };
  return { cert, abi, module: abi.ok ? module : null };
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
