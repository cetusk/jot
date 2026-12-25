// jot OS hardware shell: canvas, 60 Hz timer, input devices and the zero-trust load gate. Nothing else lives here.
// The kernel, the synthesizer, the verifier, the compiler and the certificate checker are .jots programs in .wasm.
'use strict';

const $ = id => document.getElementById(id);
const dec = new TextDecoder(), enc = new TextEncoder();

const APPS = ['wave2d', 'particles', 'life', 'mandelbrot', 'plasma', 'entropy'];
const FAULTS = [[1, 'OOB Bounds'], [2, 'Zero-Alloc Breach'], [3, 'WCET Blowup'], [4, 'Cap Escape'], [5, 'Wasm Tamper']];
const GATES = ['', 'jotverify.wasm', 'jotc_wasm.wasm', 'JOT-WASM-CERT/1', 'the app ABI check'];

// ---- os/jot_os_browser.jots: commands, words of the region Os, offsets in the region Mem -----------------------
const BOOT = 0, TICK = 1, INTENT = 2, FAULT = 3, AUTHOR = 4, VERDICT = 5, TAMPER = 6, AUTO = 7, USER = 9;
const W = { digest: 0, failed: 1, switches: 17, ipc: 18, allocs: 19, inUse: 21, refused: 22, lost: 24, gen: 32, wantApp: 41, wantA: 42, wantB: 43,
            candFault: 59, wcetMax: 61, lines: 72 };
const LOG_AT = 65536, LOG_LINES = 128, LOG_WIDTH = 128, MODULE_AT = 131072, MODULE_MAX = 131072;
const REGIONS = ['Sched', 'Caps', 'Ipc', 'Pmm', 'Frames', 'Run', 'Os', 'Mem'];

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
    num: k => Number(words.getBigUint64(osAt + 8 * k, true)),
    mem: (off, n) => new Uint8Array(x.memory.buffer, memAt + off, n),
  };
}

// ---- worker with the .jots toolchain -----------------------------------------------------------------------------
const base = new URL('./', location.href).href;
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
  worker.terminate();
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
const screen2d = $('screen').getContext('2d');
let running = null, previous = null;
const mouse = { x: 64, y: 64, buttons: 0, clicked: 0 };

// `module` comes from the worker, which compiles nothing that JOT-WASM-CERT/1 did not verify first.
async function load(module, cert, own) {
  const instance = await WebAssembly.instantiate(module);
  const x = instance.exports, st = x['region.State'].value, fb = x['region.Fb'].value;
  return {
    x, st, fb, own, unit: cert.unit, tick: 0,
    state: new Uint8Array(x.memory.buffer, st, 65536),
    pixels: new Uint8Array(x.memory.buffer, fb, 65536),
    image: new ImageData(new Uint8ClampedArray(x.memory.buffer, fb, 65536), 128, 128),
  };
}

// Between two frames: the same program keeps its state and its clock, a different one starts at tick 0.
function hotSwap(next) {
  if (running && running.unit === next.unit) {
    next.state.set(running.state);
    next.pixels.set(running.pixels);
    next.tick = running.tick;
  }
  previous = running;
  running = next;
}

function renderApp() {
  if (!running) return;
  const r = running, buttons = mouse.buttons | mouse.clicked;
  mouse.clicked = 0;
  try {
    r.x.jot_entry(BigInt(r.tick), BigInt(mouse.x), BigInt(mouse.y), BigInt(buttons), BigInt(params.a), BigInt(params.b), r.st, r.fb);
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

// ---- the pipeline: jotverify.wasm, jotc_wasm.wasm, JOT-WASM-CERT/1, app ABI ------------------------------------------
let busy = false, wanted = false, userSource = null;

function report(cmd, gate, ms, reason) {
  const diag = enc.encode(reason).subarray(0, 1024);
  kernel.mem(MODULE_AT, diag.length).set(diag);
  return kernel.call(cmd, gate, Math.round(ms), diag.length);
}

async function judge(source, tamper) {
  const v = { gate: 0, ms: 0, reason: '', module: null, cert: null };
  const fail = (gate, reason) => { v.gate = gate; v.reason = reason; stage(gate, 'bad', 'REJECTED'); return v; };
  stage(1, 'run', 'proving');
  const b = await toolchain('build', { source });
  v.ms += b.verify.ms;
  if (!b.verify.ok) return fail(1, b.verify.reason);
  stage(1, 'ok', 'VERIFIED ' + b.verify.ms.toFixed(1) + ' ms');
  v.ms += b.compile.ms;
  if (!b.compile.ok) return fail(2, b.compile.reason);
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
  const a = await toolchain('admit', { bytes, wcet: kernel.num(W.wcetMax) });
  v.ms += a.cert.ms;
  v.cert = a.cert.json;
  showCert(a.cert.json);
  if (!a.cert.ok) return fail(3, a.cert.reason);
  stage(3, 'ok', 'VERIFIED ' + a.cert.ms.toFixed(1) + ' ms');
  if (!a.abi.ok) return fail(4, a.abi.reason);
  v.module = a.module;
  return v;
}

async function runCandidate(source, own) {
  const fault = own ? 0 : kernel.num(W.candFault);
  resetStages((own ? 'your edit' : fault ? 'self-audit candidate' : 'candidate by the OS') + ', ' + source.length.toLocaleString('en') + ' B of .jots');
  let v, next = null;
  try {
    v = await judge(source, fault === 5);
    if (v.gate === 0) next = await load(v.module, v.cert, own);
  } catch (e) {
    v = { gate: 4, ms: 0, reason: 'toolchain: ' + e.message };
    stage(4, 'bad', 'REJECTED');
  }
  // The OS has the last word: it releases the hot swap or schedules the repair.
  const released = report(own ? USER : VERDICT, v.gate, v.ms, v.reason) === 1n;
  if (released && next) {
    hotSwap(next);
    stage(4, 'ok', 'generation ' + kernel.num(W.gen));
    toast('ok', (own ? 'your edit' : next.unit) + ' certified, generation ' + kernel.num(W.gen));
    flash('swapped');
    $('reject').classList.add('past');
    if (!own) adoptParams();
  } else {
    const line = 'REJECTED by ' + GATES[v.gate] + ': ' + v.reason;
    $('reject').hidden = false;
    $('reject').classList.remove('past');
    $('reject').textContent = line;
    toast('bad', line);
    flash('rejecting');
  }
  return { ok: released, gate: v.gate, reason: v.reason };
}

async function pump() {
  if (busy) return;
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
      const n = Number(kernel.call(AUTHOR));
      if (n > 0) {
        const source = dec.decode(kernel.mem(0, n));
        showSource(source);
        await runCandidate(source, false);
      }
    }
  } finally {
    busy = false;
  }
}

// ---- frame loop: one kernel tick per frame, 60 per second ---------------------------------------------------------------
const PERIOD = 1000 / 60;
let last = 0, owed = 0, frames = 0, fpsSince = 0;
const pace = new Float32Array(180);
let paceAt = 0;

// Timer ticks due since the last frame. Displays near 60 Hz are locked to it; faster ones share a tick between frames.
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

// The 60 Hz timer starts once the browser delivers frames steadily: page start-up is not a dropped frame of the OS.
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

function frame(now) {
  requestAnimationFrame(frame);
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
  if (wanted || userSource !== null) pump();
}

document.addEventListener('visibilitychange', () => { last = 0; owed = 0; frames = 0; fpsSince = performance.now(); });

// ---- desktop ------------------------------------------------------------------------------------------------------------------
const params = { a: 96, b: 128 };
let logged = 0, dirty = false, osSource = '', toastTimer = 0;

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
    $('app-title').textContent = running.unit + (running.own ? ' (your edit)' : '');
    $('app-sub').textContent = 'tick ' + running.tick.toLocaleString('en');
  }
  const want = k.num(W.wantApp);
  $('apps').childNodes.forEach((b, i) => b.classList.toggle('on', i === want));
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
    const li = document.createElement('li');
    li.textContent = text;
    if (/^\[(reject|escape)|rejected by/.test(text)) li.className = 'reject-line';
    else if (/^\[heal|certified/.test(text)) li.className = 'heal-line';
    else if (/^\[evolve/.test(text)) li.className = 'evolve-line';
    else if (/self-audit|^\[audit/.test(text)) li.className = 'audit-line';
    list.append(li);
  }
  while (list.childElementCount > 300) list.firstElementChild.remove();
  if (stick) list.scrollTop = list.scrollHeight;
}

const pace2d = $('pace').getContext('2d');
function drawPace() {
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
  t.textContent = text;
  t.className = 'show ' + cls;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = cls; }, cls === 'bad' ? 5000 : 2000);
}

function flash(cls) {
  const w = $('window');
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
function adoptParams() {      // the sliders follow the newest wish, which the OS may have made itself
  if (!sliding) setParams(kernel.num(W.wantA), kernel.num(W.wantB));
}

function sendIntent(app = kernel.num(W.wantApp)) {
  kernel.call(INTENT, app, params.a, params.b);
}

function wireDesktop() {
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
  $('auto').onchange = () => kernel.call(AUTO, $('auto').checked ? 1 : 0, 360);

  const c = $('screen');
  const track = ev => {
    const r = c.getBoundingClientRect(), clamp = v => Math.max(0, Math.min(127, Math.floor(v)));
    mouse.x = clamp((ev.clientX - r.left) * 128 / r.width);
    mouse.y = clamp((ev.clientY - r.top) * 128 / r.height);
    mouse.buttons = ev.buttons & 7;
  };
  c.onpointermove = track;
  c.onpointerdown = ev => { c.setPointerCapture(ev.pointerId); track(ev); mouse.clicked |= mouse.buttons; };
  c.onpointerup = c.onpointercancel = track;
  c.onlostpointercapture = window.onblur = () => { mouse.buttons = 0; };
  c.oncontextmenu = ev => ev.preventDefault();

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
  $('status').textContent = 'certifying the toolchain';
  startWorker();
  const { trust, os } = await ask('boot', { base }, 60000);
  const gate = op => {
    if (op !== 56) throw new Error('capability op ' + op + ' is not provided');   // hal_ticks
    return pit;
  };
  attachKernel(await WebAssembly.instantiate(os, { env: { __jot_cap_gate: gate } }));
  const digest = kernel.call(BOOT).toString(16).padStart(16, '0');
  $('digest').textContent = digest;
  const healthy = kernel.word(W.failed) === 0n;
  $('led').className = 'led ' + (healthy ? 'ok' : 'bad');
  $('status').textContent = healthy ? 'starting' : 'self check failed';
  for (const t of trust) {
    const li = document.createElement('li');
    li.textContent = '[trust] ' + t.name + ' ' + t.bytes.toLocaleString('en') + ' B VERIFIED by JOT-WASM-CERT/1 in ' + t.ms.toFixed(0) + ' ms, cert ' + t.cert.cert_digest.slice(0, 16);
    $('log').append(li);
  }
  if (!healthy) return;
  wireDesktop();
  adoptParams();
  wanted = true;                    // BOOT leaves the wish for the first program behind
  await pump();
  telemetry();
  await displaySettled();
  $('status').textContent = 'running';
  fpsSince = performance.now();
  requestAnimationFrame(frame);
}

boot().catch(e => {
  $('led').className = 'led bad';
  $('status').textContent = 'boot refused';
  toast('bad', e.message);
});
