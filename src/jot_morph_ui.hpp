// jot_morph_ui.hpp -- Phase 4.9A: the page `jot morph --demo` serves at GET / (no external resource; everything it shows comes
// from GET /api/state and GET /api/wave of the same server)
#pragma once

#include <string_view>

namespace jot {

// Served concatenated. Several literals, because MSVC limits the length of one.
inline constexpr std::string_view kMorphDashboard[] = {
    R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>jot morph: certified live-morphing machine code</title>
<style>
:root{color-scheme:dark;--page:#101010;--card:#191919;--line:#2c2c2c;--text:#efefef;--dim:#9c9c9c;--live:#338ced;--static:#e76624;
--good:#0aac23;--bad:#dc3c3d;--mono:ui-monospace,"Cascadia Mono",Consolas,"DejaVu Sans Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--text);font:14px/1.45 system-ui,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
.wrap{max-width:1480px;margin:0 auto;padding:20px 24px 40px;display:grid;gap:16px}
header{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center}
h1{font-size:20px;margin:0;font-weight:650;letter-spacing:-.01em}
h2{font-size:14px;margin:0;font-weight:600}
.sub{color:var(--dim)}
.grow{flex:1}
.pill{display:inline-flex;gap:7px;align-items:center;border:1px solid var(--line);border-radius:99px;padding:4px 12px;background:var(--card);white-space:nowrap}
.pill b{font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;background:var(--good)}
.isbad .dot{background:var(--bad)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.row{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
.main{display:grid;gap:16px;grid-template-columns:minmax(0,1.9fr) minmax(280px,1fr)}
.pair{display:grid;gap:16px;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr)}
@media(max-width:1000px){.main,.pair{grid-template-columns:minmax(0,1fr)}}
button{font:inherit;color:inherit;background:#232323;border:1px solid #3a3a3a;border-radius:8px;padding:6px 12px;cursor:pointer}
button:hover{background:#2d2d2d}
button:focus-visible,input:focus-visible{outline:2px solid var(--live);outline-offset:2px}
button:disabled{opacity:.5;cursor:default}
button[aria-pressed=true]{background:var(--text);color:#111;border-color:var(--text)}
.seg{display:inline-flex}
.seg button{border-radius:0;margin-left:-1px}
.seg button:first-child{border-radius:8px 0 0 8px;margin-left:0}
.seg button:last-child{border-radius:0 8px 8px 0}
label{display:inline-flex;gap:10px;align-items:center}
input[type=range]{width:220px;accent-color:var(--text)}
input[type=checkbox]{width:16px;height:16px;accent-color:var(--good)}
output{min-width:64px;font-weight:600}
.top{display:flex;flex-wrap:wrap;gap:8px 28px;align-items:flex-end;margin:12px 0 8px}
.hero{font-size:44px;font-weight:680;line-height:1;letter-spacing:-.03em}
.stat{display:grid;gap:2px}
.stat span{color:var(--dim);font-size:12px;display:flex;align-items:center;gap:7px}
.stat strong{font-size:18px;font-weight:600}
.key{width:14px;height:3px;border-radius:2px;display:inline-block}
#chart{display:flex;flex-direction:column}
#plot{position:relative;flex:1;min-height:300px}
#plot[hidden]{display:none}
#plot svg{position:absolute;inset:0;width:100%;height:100%;display:block}
#tip{position:absolute;pointer-events:none;background:#262626;border:1px solid #444;border-radius:8px;padding:8px 10px;font-size:12px;display:none;white-space:nowrap;z-index:2}
#tip div{display:flex;gap:8px;align-items:center}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th{color:var(--dim);font-weight:500;text-align:left;position:sticky;top:0;background:var(--card)}
th,td{padding:5px 12px 5px 0;border-bottom:1px solid #242424;white-space:nowrap}
td.wide{white-space:normal;min-width:260px;color:var(--dim)}
.num{text-align:right}
#wave{width:100%;aspect-ratio:1;display:block;border-radius:8px;margin-top:12px;background:#383838}
.ramp{height:8px;border-radius:4px;background:linear-gradient(90deg,#6aabf1,#338ced,#383838,#eb6263,#f2a3a3)}
.scale{display:grid;grid-template-columns:auto 1fr auto;gap:10px;align-items:center;color:var(--dim);font-size:12px;margin-top:10px}
.attacks{display:grid;gap:8px;margin-top:12px}
.attack{display:grid;grid-template-columns:172px minmax(0,1fr);gap:12px;align-items:center}
.attack button{background:#c23131;border-color:#c23131;color:#fff;font-weight:600;text-align:left}
.attack button:hover{background:#d63b3b}
.attack .sub{font-size:12.5px}
.code{font-family:var(--mono);font-size:12px}
.verdict{margin-top:14px;padding:12px;border-radius:8px;border:1px solid var(--line);background:#141414;min-height:92px}
.tag{display:inline-block;margin-right:8px;font-weight:650;font-size:12px}
.tag.ok{color:#36c24b}
.tag.no{color:#f07172}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:5px 16px;margin:12px 0}
dt{color:var(--dim)}
dd{margin:0;overflow-wrap:anywhere}
pre{margin:0;font:12px/1.5 var(--mono);background:#121212;border:1px solid #242424;border-radius:8px;padding:10px 12px;height:236px;overflow:auto}
#gone{display:none;border-color:#6b5a1f}
</style>
</head>
<body>
<div class="wrap">
<header>
<div><h1>jot morph</h1><div class="sub">Verified machine code, replaced while it runs. The @axiom never changes.</div></div>
<div class="grow"></div>
<div class="pill" id="parity"><i class="dot"></i><b>&nbsp;</b></div>
<div class="pill" id="drops"><i class="dot"></i><b>&nbsp;</b></div>
<button id="stop" type="button">Shut down server</button>
</header>
<div class="card" id="gone" role="status">The server has stopped. Restart it with <span class="code">jot morph --demo</span>.</div>
<section class="card row" aria-label="Controls">
<div class="seg" id="workloads" role="group" aria-label="Workload"></div>
<label id="selBox">Selectivity <input id="sel" type="range" min="1" max="99" step="1"><output id="selOut"></output></label>
<label id="wsBox">Working set <input id="ws" type="range" min="6" max="15" step="1"><output id="wsOut"></output></label>
<label><input id="auto" type="checkbox"> Auto-morph</label>
<div class="row" id="variants" role="group" aria-label="Morph to a variant" style="gap:8px"></div>
</section>
<div class="main">
<section class="card" id="chart">
<div class="row"><h2 id="chartTitle">&nbsp;</h2><div class="grow"></div>
<div class="seg" id="views" role="group" aria-label="View"></div></div>
<div class="top">
<div class="stat"><span>Live vs static</span><div class="hero" id="speed">&nbsp;</div></div>
<div class="stat"><span><i class="key" style="background:var(--live)"></i>Live-morphing <b id="liveName" class="code"></b></span><strong id="liveNow">&nbsp;</strong></div>
<div class="stat"><span><i class="key" style="background:var(--static)"></i>Static baseline <b id="staticName" class="code"></b></span><strong id="staticNow">&nbsp;</strong></div>
</div>
<div id="plot"><svg id="svg" role="img" aria-label="Static baseline and live-morphing over the last 20 seconds"></svg><div id="tip"></div></div>
<div id="table" class="scroll" style="height:420px" hidden></div>
</section>
<section class="card">
<div class="row"><h2>Acoustic wave, 128 &times; 128</h2><div class="grow"></div><span class="sub" id="waveGen"></span></div>
<canvas id="wave" width="128" height="128" role="img" aria-label="Pressure field of the running simulation"></canvas>
<div class="scale"><span>&minus;0.25</span><div class="ramp"></div><span>+0.25</span></div>
<div class="sub" style="margin-top:8px;font-size:12.5px">Every frame is computed by the certified unit that is active right now, and compared bit for bit with the static baseline.</div>
</section>
</div>
<div class="pair">
<section class="card">
<h2>Attack the engine</h2>
<div class="sub" style="font-size:12.5px;margin-top:4px">Each button corrupts a real candidate and sends it through the same checks as any other.</div>
<div class="attacks" id="attacks"></div>
<div class="verdict" id="verdict" aria-live="polite"><span class="sub">No attack yet.</span></div>
</section>
<section class="card">
<div class="row"><h2>Certified silicon inspector</h2><div class="grow"></div><span class="sub" id="slotGen"></span></div>
<dl id="slot"></dl>
<pre id="asm" tabindex="0" aria-label="Disassembly of the active unit"></pre>
</section>
</div>
<section class="card">
<h2>Audit log</h2>
<div class="scroll" style="max-height:280px;margin-top:10px" id="audit" tabindex="0" aria-label="Audit log"></div>
</section>
</div>
)HTML",
    R"HTML(<script>
"use strict";
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const svgEl = (tag, attrs, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const short = v => v.replace(/^morph_[a-z0-9]+_/, "");
const COLORS = { live: "#338ced", static: "#e76624" };
const WINDOW_MS = 20000;
let S = null, view = "rate", hoverX = null, alive = true, asmKey = "", touched = -1e9;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
function gone() { alive = false; $("gone").style.display = "block"; document.querySelectorAll("button,input").forEach(b => b.disabled = true); }
async function regime(body) { try { await api("/api/regime", body); await refresh(); } catch (e) { console.warn(e); } }

// ---- controls ----
const WORK = [["wave2d", "RealTimeWave2D"], ["filter", "StreamFilter"], ["triad", "CacheTriad"]];
for (const [id, label] of WORK) {
  const b = el("button", "", label); b.type = "button"; b.dataset.id = id;
  b.onclick = () => regime({ workload: id });
  $("workloads").append(b);
}
for (const [id, label] of [["rate", "Throughput"], ["us", "Latency"], ["table", "Table"]]) {
  const b = el("button", "", label); b.type = "button"; b.dataset.id = id;
  b.onclick = () => { view = id; draw(); };
  $("views").append(b);
}
const kib = v => v < 1024 ? v + " KiB" : v / 1024 + " MiB";
let timer = 0;
function slide(show, body) { touched = performance.now(); show(); clearTimeout(timer); timer = setTimeout(() => regime(body()), 120); }
const showSel = () => $("selOut").textContent = $("sel").value + " %";
const showWs = () => $("wsOut").textContent = kib(2 ** $("ws").value);
$("sel").oninput = () => slide(showSel, () => ({ selectivity: $("sel").value / 100 }));
$("ws").oninput = () => slide(showWs, () => ({ working_set_kib: 2 ** $("ws").value }));
$("auto").onchange = () => regime({ auto_morph: $("auto").checked });
$("stop").onclick = async () => { try { await api("/api/shutdown", {}); } catch (e) { console.warn(e); } gone(); };

// ---- attacks ----
const ATTACKS = [
  ["syscall", "Inject syscall", "Writes 0F 05 into the code before the TCB sees it"],
  ["nv_clobber", "Clobber nonvolatile", "Overwrites a register the ABI says must survive"],
  ["wcet_blowup", "Blow WCET budget", "Prepends a 2^32-iteration loop (wave kernel)"],
  ["axiom_weaken", "Weaken @axiom", "Asks for bounded_reassoc instead of strict_ieee"],
  ["cert_tamper", "Tamper cert digest", "Flips one digest bit after verification"]];
for (const [kind, label, what] of ATTACKS) {
  const row = el("div", "attack"), b = el("button", "", label), note = el("div", "sub", what);
  b.type = "button";
  b.onclick = async () => {
    b.disabled = true;
    const t0 = performance.now();
    try {
      const v = await api("/api/sabotage", { kind });
      note.replaceChildren(el("span", "tag " + (v.rejected ? "ok" : "no"), v.rejected ? "✓ Rejected" : "✗ Not rejected"), el("span", "code", v.code + (v.pc ? " at " + v.pc : "")));
      const line = el("div"), detail = el("div", "", v.message);
      line.append(el("span", "tag " + (v.rejected ? "ok" : "no"), v.rejected ? "✓ REJECTED" : "✗ NOT REJECTED"), el("span", "code", v.code + " at " + v.where));
      detail.style.margin = "6px 0";
      $("verdict").replaceChildren(line, detail, el("div", "sub", v.attempt.injected || ""),
        el("div", "sub", `Generation ${v.active_generation} ${v.active_generation_unchanged ? "still running" : "CHANGED"}, ${v.dropped_frames_during_attack} frames dropped meanwhile, answered in ${Math.round(performance.now() - t0)} ms`));
      await refresh();
    } catch (e) { note.textContent = "Request failed: " + e.message; }
    b.disabled = !alive;
  };
  row.append(b, note);
  $("attacks").append(row);
}

// ---- wave field ----
const LUT = (() => {  // diverging: blue, neutral, red; 511 steps over -0.25 .. 0.25
  const stops = [[0x9d, 0xc8, 0xf7], [0x33, 0x8c, 0xed], [0x38, 0x38, 0x38], [0xeb, 0x62, 0x63], [0xf9, 0xc9, 0xc9]], at = [0, .25, .5, .75, 1], out = new Uint8Array(511 * 3);
  for (let i = 0; i < 511; ++i) {
    const x = i / 510; let k = 0; while (k < 3 && x > at[k + 1]) ++k;
    const t = (x - at[k]) / (at[k + 1] - at[k]);
    for (let c = 0; c < 3; ++c) out[i * 3 + c] = Math.round(stops[k][c] + (stops[k + 1][c] - stops[k][c]) * t);
  }
  return out;
})();
const ctx = $("wave").getContext("2d"), img = ctx.createImageData(128, 128);
async function waveLoop() {
  while (alive) {
    const t0 = performance.now();
    try {
      const w = await api("/api/wave"), d = img.data;
      for (let i = 0; i < w.values.length; ++i) {
        const k = Math.max(0, Math.min(510, Math.round((w.values[i] * w.unit * 2 + .5) * 510))) * 3;
        d[i * 4] = LUT[k]; d[i * 4 + 1] = LUT[k + 1]; d[i * 4 + 2] = LUT[k + 2]; d[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      $("waveGen").textContent = `frame ${w.frame}, generation ${w.generation}`;
    } catch (e) { /* the state loop reports a lost server */ }
    await new Promise(r => setTimeout(r, Math.max(10, 40 - (performance.now() - t0))));
  }
}
)HTML",
    R"HTML(
// ---- chart ----
const num = v => v === 0 ? "0" : v >= 1000 ? Math.round(v).toLocaleString("en-US") : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
const unit = () => view === "us" ? "µs per call" : S.unit;
const column = who => (view === "us" ? 1 : 3) + (who === "live" ? 1 : 0);
function niceMax(v) { const p = 10 ** Math.floor(Math.log10(v || 1)); return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map(m => m * p).find(m => m >= v * 1.08) || 10 * p; }
function draw() {
  if (!S) return;
  for (const b of $("views").children) b.setAttribute("aria-pressed", b.dataset.id === view);
  $("plot").hidden = view === "table"; $("table").hidden = view !== "table";
  if (view === "table") return drawTable();
  const svg = $("svg"), W = svg.clientWidth, H = svg.clientHeight, L = 56, R = 64, T = 26, B = 26;
  if (!W) return;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const h = S.history, end = h.length ? h[h.length - 1][0] : S.uptime_ms, begin = end - WINDOW_MS;
  const rows = h.filter(r => r[0] >= begin), cs = column("static"), cl = column("live");
  const sorted = rows.flatMap(r => [r[cs], r[cl]]).sort((a, b) => a - b);
  // One preempted sample must not flatten the chart: the axis covers 99 % of the samples and the lines are clipped.
  const top = niceMax(sorted.length ? sorted[Math.floor((sorted.length - 1) * .99)] : 1);
  const X = t => L + (t - begin) / WINDOW_MS * (W - L - R), Y = v => T + (1 - Math.min(v, top) / top) * (H - T - B);
  const out = [];
  for (let i = 0; i <= 4; ++i) {
    const v = top * i / 4, y = Y(v);
    out.push(svgEl("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: i ? "#262626" : "#444" }), svgEl("text", { x: L - 8, y: y + 4, "text-anchor": "end", fill: "#9c9c9c", "font-size": 11 }, num(v)));
  }
  for (let s = 0; s <= 20; s += 5) out.push(svgEl("text", { x: X(end - s * 1000), y: H - 6, "text-anchor": "middle", fill: "#9c9c9c", "font-size": 11 }, s ? `−${s} s` : "now"));
  out.push(svgEl("text", { x: 0, y: 12, fill: "#9c9c9c", "font-size": 11 }, unit()));
  let lastLabel = -1e9;
  for (const e of S.audit) {
    if (e.t_ms < begin || e.t_ms > end || e.seq === 0) continue;
    const x = X(e.t_ms), swap = e.outcome === "SWAPPED";
    if (swap && e.family !== S.workload) continue;
    out.push(svgEl("line", { x1: x, x2: x, y1: T - 6, y2: H - B, stroke: swap ? "#8a8a8a" : "#dc3c3d", "stroke-width": 1, "stroke-opacity": swap ? 1 : .55 }));
    if (!swap) out.push(svgEl("text", { x, y: T - 9, "text-anchor": "middle", fill: "#f07172", "font-size": 11 }, "✗"));
    else if (x - lastLabel > 96) { out.push(svgEl("text", { x: x + 5, y: T + 4, fill: "#efefef", "font-size": 11 }, `${short(e.variant)} (gen ${e.generation})`)); lastLabel = x; }
  }
  const lines = [["static", cs], ["live", cl]];
  for (const [who, c] of lines) {
    let d = "", prev = -1e9;
    for (const r of rows) { d += (r[0] - prev > 600 ? "M" : "L") + X(r[0]).toFixed(1) + " " + Y(r[c]).toFixed(1); prev = r[0]; }
    out.push(svgEl("path", { d, fill: "none", stroke: COLORS[who], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  }
  if (rows.length) {
    const r = rows[rows.length - 1]; let ys = Y(r[cs]), yl = Y(r[cl]);
    out.push(svgEl("circle", { cx: X(r[0]), cy: ys, r: 4, fill: COLORS.static, stroke: "#191919", "stroke-width": 2 }), svgEl("circle", { cx: X(r[0]), cy: yl, r: 4, fill: COLORS.live, stroke: "#191919", "stroke-width": 2 }));
    if (Math.abs(ys - yl) < 14) { const mid = (ys + yl) / 2, liveUp = yl <= ys; yl = mid + (liveUp ? -7 : 7); ys = mid + (liveUp ? 7 : -7); }
    out.push(svgEl("text", { x: W - R + 12, y: ys + 4, fill: "#efefef", "font-size": 12 }, "Static"), svgEl("text", { x: W - R + 12, y: yl + 4, fill: "#efefef", "font-size": 12 }, "Live"));
  }
  const tip = $("tip");
  if (hoverX !== null && rows.length) {
    const t = begin + (hoverX - L) / (W - L - R) * WINDOW_MS, r = rows.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a), x = X(r[0]);
    out.push(svgEl("line", { x1: x, x2: x, y1: T, y2: H - B, stroke: "#efefef", "stroke-opacity": .5 }));
    const item = (who, label, v) => { const d = el("div"), k = el("i", "key"); k.style.background = COLORS[who]; d.append(k, el("b", "", `${num(v)} ${unit()}`), el("span", "sub", label)); return d; };
    tip.replaceChildren(item("live", "live", r[cl]), item("static", "static", r[cs]), el("div", "sub", `${((end - r[0]) / 1000).toFixed(1)} s ago, generation ${r[5]}`));
    tip.style.display = "block";
    tip.style.top = T + "px";
    tip.style.left = (x + 14 + tip.offsetWidth > W ? x - 14 - tip.offsetWidth : x + 14) + "px";
  } else tip.style.display = "none";
  svg.replaceChildren(...out);
}
$("plot").onpointermove = e => { hoverX = e.clientX - $("plot").getBoundingClientRect().left; draw(); };
$("plot").onpointerleave = () => { hoverX = null; draw(); };
addEventListener("resize", draw);
function grid(heads, rows) {  // heads: [title, class]; cells: text or element
  const t = el("table"), hr = el("tr"), th = el("thead"), tb = el("tbody");
  for (const [h, c] of heads) hr.append(el("th", c, h));
  for (const r of rows) { const tr = el("tr"); r.forEach((c, i) => { const td = el("td", heads[i][1]); td.append(c); tr.append(td); }); tb.append(tr); }
  th.append(hr); t.append(th, tb);
  return t;
}
function drawTable() {
  const u = S.unit;
  $("table").replaceChildren(grid([["Seconds ago", "num"], ["Static " + u, "num"], ["Live " + u, "num"], ["Static µs", "num"], ["Live µs", "num"], ["Generation", "num"]],
    S.history.slice(-60).reverse().map(r => [((S.history[S.history.length - 1][0] - r[0]) / 1000).toFixed(1), num(r[3]), num(r[4]), num(r[1]), num(r[2]), String(r[5])])));
}

// ---- state ----
function render() {
  const a = S.active_slot, fam = S.families[S.workload];
  const pill = (id, ok, text) => { $(id).classList.toggle("isbad", !ok); $(id).lastElementChild.textContent = text; };
  pill("parity", S.parity === "BIT-EXACT", (S.parity === "BIT-EXACT" ? "✓ " : "✗ ") + S.parity);
  pill("drops", S.dropped_frames === 0, `${S.dropped_frames} dropped of ${S.frame.toLocaleString("en-US")} frames`);
  for (const b of $("workloads").children) b.setAttribute("aria-pressed", b.dataset.id === S.workload);
  $("selBox").hidden = S.workload !== "filter"; $("wsBox").hidden = S.workload !== "triad";
  $("selBox").style.display = S.workload === "filter" ? "" : "none"; $("wsBox").style.display = S.workload === "triad" ? "" : "none";
  if (performance.now() - touched > 800) {
    $("sel").value = Math.round(S.selectivity * 100); showSel();
    $("ws").value = Math.round(Math.log2(S.working_set_kib)); showWs();
  }
  $("auto").checked = S.auto_morph;
  const box = $("variants"), names = fam.variants.join();
  if (box.dataset.names !== names) {
    box.dataset.names = names;
    box.replaceChildren(...fam.variants.map(v => { const b = el("button", "code", short(v)); b.type = "button"; b.dataset.v = v; b.title = "Morph to " + v; b.onclick = async () => { b.disabled = true; await regime({ variant: v }); b.disabled = !alive; }; return b; }));
  }
  for (const b of box.children) b.setAttribute("aria-pressed", b.dataset.v === fam.active_variant);
  $("chartTitle").textContent = { wave2d: "RealTimeWave2D: 5-point stencil step", filter: "StreamFilter: keep elements above a threshold", triad: "CacheTriad: Out = A + alpha * B" }[S.workload];
  $("speed").textContent = S.speedup.toFixed(2) + "×";
  $("liveName").textContent = short(a.variant); $("staticName").textContent = short(S.static_variant);
  $("liveNow").textContent = `${num(S.live_rate)} ${S.unit}, ${num(S.live_us)} µs`;
  $("staticNow").textContent = `${num(S.static_rate)} ${S.unit}, ${num(S.static_us)} µs`;
  $("slotGen").textContent = "generation " + a.generation;
  const same = S.checksum_static === S.checksum_live;
  const facts = [["Variant", a.variant], ["Page protection", a.wx_mode], ["Compile + verify", `${a.compile_ms.toFixed(2)} ms + ${a.verify_ms.toFixed(1)} ms`],
    ["Code", `${a.code_bytes} bytes, ${a.instructions} instructions`],
    ["WCET", a.wcet_budget_cycles ? `${a.wcet_upper_cycles.toLocaleString("en-US")} of ${a.wcet_budget_cycles.toLocaleString("en-US")} cycles allowed` : "no budget in this @axiom"],
    ["Output checksum", `${S.checksum_live} ${same ? "✓ same as static" : "✗ static " + S.checksum_static}`],
    ["axiom_digest", a.axiom_digest], ["cert_digest", a.cert_digest], ["ir_root", a.ir_root]];
  $("slot").replaceChildren(...facts.flatMap(([k, v], i) => [el("dt", "", k), el("dd", i === 0 || i === 1 || i > 4 ? "code" : "", v)]));
  const key = a.variant + a.generation;
  if (key !== asmKey) { asmKey = key; $("asm").textContent = a.disasm_preview; $("asm").scrollTop = 0; }
  $("audit").replaceChildren(grid([["Time", "num"], ["Outcome", ""], ["Generation", "num"], ["Variant", ""], ["Attack", ""], ["Compile ms", "num"], ["Verify ms", "num"], ["Finding", ""], ["Detail", "wide"]],
    S.audit.slice().reverse().map(e => {
      const swap = e.outcome === "SWAPPED";
      return [(e.t_ms / 1000).toFixed(1) + " s", el("span", "tag " + (swap ? "ok" : "no"), swap ? "✓ SWAPPED" : "✗ REJECTED"), swap ? String(e.generation) : "", el("span", "code", e.variant), e.sabotage === "none" ? "" : e.sabotage,
        e.compile_ms.toFixed(2), e.verify_ms.toFixed(1), el("span", "code", swap ? "cert " + e.cert_digest.slice(0, 12) : e.code + (e.where.startsWith("pc=") ? " " + e.where : "")), swap ? "" : e.message];
    })));
  draw();
}
let misses = 0;
async function refresh() {
  try { S = await api("/api/state"); misses = 0; } catch (e) { if (++misses >= 3) gone(); return; }
  if (alive) render();
}
(async () => { while (alive) { await refresh(); await new Promise(r => setTimeout(r, 200)); } })();
waveLoop();
</script>
</body>
</html>
)HTML",
};

}  // namespace jot
