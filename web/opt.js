// Phase 4.13: Hierarchical Self-Optimizing OS Core (Macro Governor x 3 Micro Rewriters) cockpit shell.
// All governance decisions (bottleneck, WCET partitioning, UCB1 macro strategy, 3x8 archive recall,
// System 2 escalation) and all micro-kernel .jots code generation execute inside pure-.jots jot_os_opt.wasm.
'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const dec = new TextDecoder();

  // Command opcodes & Opt[] word offsets matching os/jot_os_opt.jots
  const CMD = { NOOP: 0, BOOT: 1, OBSERVE: 2, AUTHOR: 3, VERDICT: 4, POLICY: 5, TAMPER: 6, RECALL: 7 };
  const OW = {
    digest: 0, booted: 1, ticks: 2, regime: 4, prevRegime: 5, regimeChanges: 6,
    deadline: 7, wcetCap: 8, strat: 9, stratOvr: 10, bneck: 11, totalUs: 12, baseTotalUs: 13, totalWcet: 14,
    dlHits: 15, dlMiss: 16, speedup: 17, swapsOk: 18, swapsRej: 19, recalls: 20, repairs: 21, evals: 22,
    escActive: 23, escSub: 24, escReason: 25, plateau: 26, escCount: 27, autoOpt: 28, logLines: 29,
    wantSynth: 33, candSub: 34, candAlg: 35, candWcet: 36, candFault: 37, candReason: 38, candGoal: 39,
    lastGate: 41, lastSub: 42, lastAlg: 43, lastProm: 44, budgetOk: 45,
    oracleRej: 46, tcbRej: 47, verifyRej: 48,
    subBase: 64, subStride: 32,
    stratTries: 192, stratRewards: 196, stratUcb: 200,
    archive: 512,
  };

  const SUBS = [
    { id: 0, key: 'sched',   label: 'Micro-Scheduler',   algs: ['baseline_call', 'inline_branchless', 'unroll4_tourn', 'unroll8_tourn', 'sparse_skip4'] },
    { id: 1, key: 'ipc',     label: 'Micro-IPC Router',  algs: ['baseline_call', 'inline_branchless', 'unroll2_fused', 'unroll4_fused', 'epoch_cache', 'reject_skip4'] },
    { id: 2, key: 'compute', label: 'Micro-Compute',     algs: ['baseline_branch', 'branchless_cmp', 'sparse_skip4', 'dense_fast4', 'unroll4_bl', 'unroll8_bl'] },
  ];
  const REGIMES = [
    { id: 0, name: 'Balanced',      desc: 'Mixed 45% ready · 25% IPC reject · 50% stream' },
    { id: 1, name: 'IPC Burst',     desc: '95% same-channel IPC token locality' },
    { id: 2, name: 'Reject Storm',  desc: '92% forged/revoked IPC capability attack' },
    { id: 3, name: 'Sparse Stream', desc: '5% ready tasks · 2% stream selectivity' },
    { id: 4, name: 'Dense Burst',   desc: '98% stream selectivity · full data-plane' },
    { id: 5, name: 'Sched Storm',   desc: '90% ready tasks · 35% starvation pressure' },
  ];
  const STRATS = ['Bottleneck-First', 'Deadline-Guard', 'Pareto-WCET', 'Regime-Recall'];
  const OPT_GATES = ['PASS', 'jotverify.wasm', 'jotc_wasm.wasm', 'JOT-WASM-CERT/1', 'Equivalence Oracle'];
  const GOALS = ['MIN_LATENCY', 'MIN_WCET', 'BALANCED', 'RESILIENT'];
  const FAULTS = [
    [1, 'Semantic Drift (Oracle)'],
    [2, 'WCET Over Budget (TCB)'],
    [3, 'OOB Bounds (SMT)'],
    [4, 'Cap Escape (Zero-Alloc)'],
    [5, 'Wasm Tamper (Bit-Flip)'],
  ];

  let askFn = null;
  let core = null;
  let initialized = false;
  let busy = false;
  let currentRegime = 0;
  let autoShift = false;
  let autoOpt = true;
  let shiftTimer = null;
  let loopTimer = null;
  let inspectedSub = 0;

  const active = [
    { alg: 0, mod: null, src: '', us: 0, wcet: 0, bytes: 0, baseUs: 0 },
    { alg: 0, mod: null, src: '', us: 0, wcet: 0, bytes: 0, baseUs: 0 },
    { alg: 0, mod: null, src: '', us: 0, wcet: 0, bytes: 0, baseUs: 0 },
  ];
  const baselineMods = [null, null, null];
  const history = []; // { regime, totalUs, baseUs, deadline }

  function attachCore(inst) {
    const x = inst.exports;
    const optPtr = x['region.Opt'].value;
    const memPtr = x['region.Mem'].value;
    const optV = new BigUint64Array(x.memory.buffer, optPtr, 16384);
    const memV = new Uint8Array(x.memory.buffer, memPtr, 262144);
    core = {
      call: (cmd, a0 = 0, a1 = 0, a2 = 0) =>
        BigInt.asUintN(64, x.jot_entry(BigInt(cmd), BigInt(a0), BigInt(a1), BigInt(a2), optPtr, memPtr)),
      word: i => optV[i],
      setWord: (i, v) => { optV[i] = BigInt(v); },
      num: i => Number(optV[i]),
      readSource: len => dec.decode(memV.subarray(0, len)),
      writeTelemetry: vec16 => {
        const dv = new DataView(x.memory.buffer, memPtr + 131072, 128);
        for (let i = 0; i < 16; i++) dv.setBigUint64(i * 8, BigInt(Math.max(0, Math.round(vec16[i] || 0))), true);
      },
      writeBytes: bytes => {
        const n = Math.min(bytes.length, 131072);
        memV.set(bytes.subarray(0, n), 131072);
        return n;
      },
      readBytes: n => memV.subarray(131072, 131072 + n).slice(),
      readLog: () => {
        const total = Number(optV[OW.logLines]);
        const count = Math.min(total, 128);
        const lines = [];
        for (let i = total - count; i < total; i++) {
          const at = 65536 + (i & 127) * 128;
          let end = at;
          while (end < at + 128 && memV[end] !== 0) end++;
          if (end > at) lines.push(dec.decode(memV.subarray(at, end)));
        }
        return lines;
      },
    };
  }

  function setStatus(msg, cls = '') {
    const el = $('opt-status');
    if (el) { el.textContent = msg; el.className = 'opt-banner-msg ' + cls; }
  }

  async function buildAndCertifyCandidate(sub, alg, fault, wcetBudget, regimeId, usePlanned = false) {
    const len = usePlanned
      ? Number(core.call(CMD.AUTHOR, 99, 99, fault))
      : Number(core.call(CMD.AUTHOR, sub, alg, fault));
    const src = core.readSource(len);
    const built = await askFn('build', { source: src }, 60000);
    if (!built.verify.ok) {
      return { gate: 1, reason: built.verify.reason, src, wcet: 0, us: 0, bytes: 0, mod: null };
    }
    if (!built.compile.ok || !built.wasm) {
      return { gate: 2, reason: built.compile.reason, src, wcet: 0, us: 0, bytes: 0, mod: null };
    }
    let wasmBytes = built.wasm;
    if (fault === 5) {
      const n = core.writeBytes(wasmBytes);
      core.call(CMD.TAMPER, n, 0, 0);
      wasmBytes = core.readBytes(n);
    }
    const adm = await askFn('admitOpt', { bytes: wasmBytes, sub, wcet: wcetBudget, regime: regimeId }, 60000);
    if (adm.gate !== 0) {
      return { gate: adm.gate, reason: adm.reason, src, wcet: adm.cert?.json?.wcet_cycles || 0, us: 0, bytes: wasmBytes.length, mod: null };
    }
    return {
      gate: 0, reason: '', src,
      wcet: adm.wcet_cycles, us: adm.measured_us, bytes: adm.code_bytes,
      mod: adm.module, stats: adm.workload_stats,
    };
  }

  async function measureCurrentAndBaseline(regimeId) {
    let stats = { ready_pct: 45, starve_cnt: 8, same_pct: 25, rej_pct: 25, hit_pct: 50 };
    for (let s = 0; s < 3; s++) {
      if (baselineMods[s]) {
        const b = await askFn('benchOpt', { module: baselineMods[s], sub: s, regime: regimeId }, 30000);
        active[s].baseUs = b.measured_us;
        stats = b.workload_stats;
      }
      if (active[s].mod) {
        if (active[s].alg === 0 && active[s].baseUs > 0) {
          active[s].us = active[s].baseUs;
        } else {
          const r = await askFn('benchOpt', { module: active[s].mod, sub: s, regime: regimeId }, 30000);
          active[s].us = r.measured_us;
          stats = r.workload_stats;
        }
      }
    }
    return stats;
  }

  function pushTelemetry(stats) {
    const vec = [
      active[0].us, active[1].us, active[2].us,
      active[0].wcet, active[1].wcet, active[2].wcet,
      stats.ready_pct, stats.starve_cnt, stats.same_pct, stats.rej_pct, stats.hit_pct,
      active[0].baseUs, active[1].baseUs, active[2].baseUs,
      0, 0,
    ];
    core.writeTelemetry(vec);
  }

  async function runOneOptimizeCycle(forcedSub = 99) {
    if (!initialized || busy) return;
    busy = true;
    try {
      const stats = await measureCurrentAndBaseline(currentRegime);
      pushTelemetry(stats);
      const want = Number(core.call(CMD.OBSERVE, currentRegime, forcedSub, autoOpt ? 1 : 0));
      history.push({
        regime: currentRegime,
        totalUs: core.num(OW.totalUs),
        baseUs: core.num(OW.baseTotalUs),
        deadline: core.num(OW.deadline),
      });
      if (history.length > 60) history.shift();
      render();

      if (want === 1) {
        const sub = core.num(OW.candSub);
        const alg = core.num(OW.candAlg);
        const budget = core.num(OW.candWcet);
        const rsn = core.num(OW.candReason);
        setStatus((rsn === 2 ? 'ARCHIVE RECALL ' : 'SYNTHESIZING ') + SUBS[sub].key + ' -> ' + SUBS[sub].algs[alg] + ' (WCET <= ' + budget.toLocaleString('en') + ')', 'active');
        const res = await buildAndCertifyCandidate(sub, alg, 0, budget, currentRegime, true);
        const prom = Number(core.call(CMD.VERDICT, res.gate, res.us, res.wcet));
        if (res.gate === 0 && prom === 1) {
          active[sub].alg = alg;
          active[sub].mod = res.mod;
          active[sub].src = res.src;
          active[sub].us = res.us;
          active[sub].wcet = res.wcet;
          active[sub].bytes = res.bytes;
          inspectedSub = sub;
          setStatus('HOT-SWAPPED ' + SUBS[sub].key + ' -> ' + SUBS[sub].algs[alg] + ' (' + res.us + ' us vs baseline ' + active[sub].baseUs + ' us)', 'ok');
        } else if (res.gate !== 0) {
          setStatus('REJECTED by ' + OPT_GATES[res.gate] + ': ' + res.reason + ' (kept ' + SUBS[sub].algs[active[sub].alg] + ')', 'bad');
        } else {
          setStatus('Evaluated ' + SUBS[sub].key + ':' + SUBS[sub].algs[alg] + ' (' + res.us + ' us) — kept faster ' + SUBS[sub].algs[active[sub].alg] + ' (' + active[sub].us + ' us)', '');
        }
        // Re-record updated tick summary right after swap
        pushTelemetry(stats);
        core.call(CMD.OBSERVE, currentRegime, 99, 0);
        render();
      }
    } finally {
      busy = false;
    }
  }

  async function triggerSabotage(faultKind) {
    if (!initialized || busy) return;
    busy = true;
    try {
      const sub = inspectedSub;
      const alg = active[sub].alg;
      const budget = core.num(OW.subBase + sub * OW.subStride + 6);
      setStatus('SELF-AUDIT: injecting fault #' + faultKind + ' into ' + SUBS[sub].key + '…', 'active');
      const res = await buildAndCertifyCandidate(sub, alg, faultKind, budget, currentRegime);
      core.call(CMD.VERDICT, res.gate, res.us, res.wcet);
      const gateName = OPT_GATES[res.gate] || ('gate ' + res.gate);
      if (res.gate !== 0) {
        setStatus('BLOCKED by ' + gateName + ': ' + res.reason + ' · Active kernel untouched (0 dropped ticks)', 'ok');
      } else {
        setStatus('UNEXPECTED: fault #' + faultKind + ' was not rejected', 'bad');
      }
      renderSourceViewer(res.src, SUBS[sub].label + ' · Sabotage #' + faultKind + ' [' + (res.gate ? 'REJECTED by ' + gateName : 'PASSED') + ']');
      render();
    } finally {
      busy = false;
    }
  }

  async function manualSwap(sub, alg) {
    if (!initialized || busy) return;
    busy = true;
    try {
      const budget = core.num(OW.subBase + sub * OW.subStride + 6);
      setStatus('Synthesizing ' + SUBS[sub].key + ' -> ' + SUBS[sub].algs[alg] + '…', 'active');
      const res = await buildAndCertifyCandidate(sub, alg, 0, budget, currentRegime);
      const prom = Number(core.call(CMD.VERDICT, res.gate, res.us, res.wcet));
      if (res.gate === 0 && prom === 1) {
        active[sub].alg = alg;
        active[sub].mod = res.mod;
        active[sub].src = res.src;
        active[sub].us = res.us;
        active[sub].wcet = res.wcet;
        active[sub].bytes = res.bytes;
        inspectedSub = sub;
        setStatus('Swapped ' + SUBS[sub].key + ' -> ' + SUBS[sub].algs[alg] + ' (' + res.us + ' us, WCET ' + res.wcet.toLocaleString('en') + ')', 'ok');
      } else {
        setStatus('Rejected (' + OPT_GATES[res.gate] + '): ' + res.reason, 'bad');
      }
      render();
    } finally {
      busy = false;
    }
  }

  function renderSourceViewer(src, title) {
    const codeEl = $('opt-source');
    const titleEl = $('opt-src-title');
    if (titleEl) titleEl.textContent = title;
    if (codeEl) codeEl.textContent = src || '// No source authored yet';
  }

  function renderChart() {
    const cv = $('opt-chart');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const w = cv.width, h = cv.height;
    ctx.fillStyle = '#0b0f15';
    ctx.fillRect(0, 0, w, h);
    if (!history.length) return;
    const maxV = Math.max(100, ...history.map(p => Math.max(p.totalUs, p.baseUs, p.deadline))) * 1.15;
    const yOf = v => h - 6 - (Math.min(v, maxV) / maxV) * (h - 14);
    const step = w / Math.max(1, history.length - 1);

    // Deadline line
    const dlY = yOf(history[history.length - 1].deadline);
    ctx.strokeStyle = 'rgba(255, 93, 108, 0.55)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(0, dlY); ctx.lineTo(w, dlY); ctx.stroke();
    ctx.setLineDash([]);

    // Baseline curve
    ctx.strokeStyle = 'rgba(133, 147, 168, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    history.forEach((p, i) => { const x = i * step, y = yOf(p.baseUs); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();

    // Self-optimized total curve
    ctx.strokeStyle = '#4cc9b0';
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((p, i) => { const x = i * step, y = yOf(p.totalUs); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  }

  function render() {
    if (!core) return;
    const reg = core.num(OW.regime);
    const bneck = core.num(OW.bneck);
    const totUs = core.num(OW.totalUs);
    const baseUs = core.num(OW.baseTotalUs);
    const dl = core.num(OW.deadline);
    const totWc = core.num(OW.totalWcet);
    const cap = core.num(OW.wcetCap);
    const sp = core.num(OW.speedup) / 1000;
    const strat = core.num(OW.strat);
    const esc = core.num(OW.escActive) === 1;

    $('opt-digest').textContent = core.word(OW.digest).toString(16).padStart(16, '0');
    $('opt-total-us').textContent = totUs + ' us';
    $('opt-total-us').className = totUs <= dl ? 'good-num' : 'bad-num';
    $('opt-base-us').textContent = baseUs + ' us';
    $('opt-speedup').textContent = sp.toFixed(2) + 'x';
    $('opt-wcet-total').textContent = totWc.toLocaleString('en') + ' / ' + cap.toLocaleString('en');
    $('opt-swaps').textContent = core.num(OW.swapsOk) + ' ok / ' + core.num(OW.swapsRej) + ' rej';
    $('opt-recalls').textContent = String(core.num(OW.recalls));
    $('opt-strat-name').textContent = STRATS[strat] || '?';
    $('opt-bneck-name').textContent = SUBS[bneck]?.label || '?';

    // Regime buttons
    for (const r of REGIMES) {
      const btn = $('opt-reg-' + r.id);
      if (btn) btn.classList.toggle('active', r.id === currentRegime);
    }

    // Macro WCET partition bar
    const b0 = core.num(OW.subBase + 6), b1 = core.num(OW.subBase + 32 + 6), b2 = core.num(OW.subBase + 64 + 6);
    const bsum = Math.max(1, b0 + b1 + b2);
    $('opt-bar-s0').style.width = (b0 * 100 / bsum).toFixed(1) + '%';
    $('opt-bar-s1').style.width = (b1 * 100 / bsum).toFixed(1) + '%';
    $('opt-bar-s2').style.width = (b2 * 100 / bsum).toFixed(1) + '%';
    $('opt-bar-legend').textContent =
      'sched ' + b0.toLocaleString('en') + ' · ipc ' + b1.toLocaleString('en') + ' · compute ' + b2.toLocaleString('en') +
      ' (sum ' + (b0 + b1 + b2).toLocaleString('en') + ' <= cap ' + cap.toLocaleString('en') + ')';

    // Macro UCB1 strategies
    const ucbHost = $('opt-macro-ucb');
    if (ucbHost) {
      const scores = [0, 1, 2, 3].map(i => core.num(OW.stratUcb + i));
      const maxSc = Math.max(1, ...scores);
      ucbHost.innerHTML = '';
      for (let i = 0; i < 4; i++) {
        const tries = core.num(OW.stratTries + i);
        const row = document.createElement('div');
        row.className = 'ucb-row' + (i === strat ? ' top' : '');
        row.innerHTML = '<span>' + STRATS[i].slice(0, 10) + '</span><span class="bar-track"><span class="bar-fill" style="width:' +
          Math.round(scores[i] * 100 / maxSc) + '%"></span></span><output>' + tries + '</output>';
        ucbHost.appendChild(row);
      }
    }

    // System 2 Escalation card
    const escCard = $('opt-escalation');
    if (escCard) {
      escCard.classList.toggle('alert', esc);
      const escSub = core.num(OW.escSub);
      $('opt-esc-state').textContent = esc
        ? 'ESCALATION ACTIVE -> System 2 Subscription AI requested for ' + SUBS[escSub].label + ' (plateau=' + core.num(OW.plateau) + ', total ' + totUs + 'us > deadline ' + dl + 'us)'
        : 'System 1 Nominal (' + core.num(OW.dlHits) + ' deadline hits / ' + core.num(OW.dlMiss) + ' misses) — or invoke Subscription AI on ' + SUBS[inspectedSub].label;
    }

    // 3 Micro-Subsystem cards
    const cardsEl = $('opt-sub-cards');
    if (cardsEl) {
      cardsEl.innerHTML = '';
      for (let s = 0; s < 3; s++) {
        const sb = OW.subBase + s * OW.subStride;
        const alg = core.num(sb);
        const us = core.num(sb + 1);
        const wc = core.num(sb + 2);
        const base = core.num(sb + 4);
        const bgt = core.num(sb + 6);
        const goal = core.num(sb + 7);
        const ssp = core.num(sb + 8) / 1000;
        const swaps = core.num(sb + 9);
        const share = core.num(sb + 13) / 10;
        const rej = core.num(sb + 14);
        const card = document.createElement('div');
        card.className = 'sub-card' + (s === bneck ? ' focus' : '') + (s === inspectedSub ? ' selected' : '');
        const algBtns = SUBS[s].algs.map((nm, idx) =>
          '<button type="button" class="mini-alg' + (idx === alg ? ' active' : '') + '" data-sub="' + s + '" data-alg="' + idx + '">' + idx + ':' + nm + '</button>'
        ).join('');
        card.innerHTML =
          '<div class="sub-head"><b>' + SUBS[s].label + '</b>' +
            '<span class="sub-badges">' +
              (s === bneck ? '<span class="badge warn">BOTTLENECK</span>' : '') +
              '<span class="badge">' + GOALS[goal] + '</span>' +
              '<span class="badge ready">' + ssp.toFixed(2) + 'x</span>' +
            '</span></div>' +
          '<div class="sub-metrics">' +
            '<div><span>Active</span><strong>' + SUBS[s].algs[alg] + '</strong></div>' +
            '<div><span>Latency</span><strong>' + us + ' us</strong> <em class="dim">(base ' + base + ' · ' + share.toFixed(0) + '%)</em></div>' +
            '<div><span>WCET</span><strong>' + wc.toLocaleString('en') + '</strong> <em class="dim">/ ' + bgt.toLocaleString('en') + '</em></div>' +
            '<div><span>Swaps</span><strong>' + swaps + '</strong> <em class="dim">(' + rej + ' blocked)</em></div>' +
          '</div>' +
          '<div class="sub-algs">' + algBtns + '</div>' +
          '<div class="sub-foot">' +
            '<button type="button" class="ghost small" data-inspect="' + s + '">Inspect .jots</button>' +
            '<button type="button" class="small" data-step="' + s + '">Optimize Now</button>' +
          '</div>';
        cardsEl.appendChild(card);
      }
      cardsEl.querySelectorAll('[data-inspect]').forEach(b => {
        b.onclick = () => {
          inspectedSub = Number(b.dataset.inspect);
          renderSourceViewer(active[inspectedSub].src, SUBS[inspectedSub].label + ' · ' + SUBS[inspectedSub].algs[active[inspectedSub].alg] + ' (' + active[inspectedSub].bytes + ' B wasm)');
          render();
        };
      });
      cardsEl.querySelectorAll('[data-step]').forEach(b => {
        b.onclick = () => runOneOptimizeCycle(Number(b.dataset.step));
      });
      cardsEl.querySelectorAll('[data-alg]').forEach(b => {
        b.onclick = () => manualSwap(Number(b.dataset.sub), Number(b.dataset.alg));
      });
    }

    // 3x6 Regime-Indexed Structural Archive
    const arcEl = $('opt-archive');
    if (arcEl) {
      arcEl.innerHTML = '';
      const head = document.createElement('div');
      head.className = 'arc-row arc-head';
      head.innerHTML = '<span>Sub \\ Regime</span>' + REGIMES.map(r => '<span>' + r.name + '</span>').join('');
      arcEl.appendChild(head);
      for (let s = 0; s < 3; s++) {
        const row = document.createElement('div');
        row.className = 'arc-row';
        row.innerHTML = '<span class="arc-lbl">' + SUBS[s].key + '</span>';
        for (let r = 0; r < 6; r++) {
          const ab = OW.archive + (s * 8 + r) * 8;
          const occ = core.num(ab) === 1;
          const alg = core.num(ab + 1);
          const us = core.num(ab + 2);
          const spv = (core.num(ab + 5) / 1000).toFixed(2);
          const cell = document.createElement('button');
          cell.type = 'button';
          cell.className = 'arc-cell' + (occ ? ' filled' : '') + (r === reg ? ' cur-reg' : '');
          cell.disabled = !occ;
          cell.textContent = occ ? ('a' + alg + ' · ' + spv + 'x') : '—';
          cell.title = occ ? (SUBS[s].algs[alg] + ' (' + us + ' us, ' + spv + 'x vs baseline) — click to recall') : 'Not yet explored';
          cell.onclick = async () => {
            if (busy) return;
            currentRegime = r;
            core.call(CMD.RECALL, s, r, 0);
            await manualSwap(s, alg);
          };
          row.appendChild(cell);
        }
        arcEl.appendChild(row);
      }
    }

    // Current source viewer
    if (active[inspectedSub]?.src && $('opt-source') && !$('opt-source').textContent.includes('Sabotage')) {
      renderSourceViewer(active[inspectedSub].src, SUBS[inspectedSub].label + ' · ' + SUBS[inspectedSub].algs[active[inspectedSub].alg] + ' (' + active[inspectedSub].bytes + ' B wasm)');
    }

    // Pure-.jots audit log
    const logEl = $('opt-log');
    if (logEl) {
      const lines = core.readLog().slice(-24).reverse();
      logEl.innerHTML = '';
      for (const ln of lines) {
        const li = document.createElement('li');
        if (ln.includes('[reject]') || ln.includes('[escalate]')) li.className = 'bad';
        else if (ln.includes('[swap]') || ln.includes('[recall]')) li.className = 'ok';
        li.textContent = ln;
        logEl.appendChild(li);
      }
    }
    renderChart();
  }

  function buildSystem2Prompt(sub, budget) {
    const s = SUBS[sub];
    return [
      'You are System 2 (Subscription AI) assisting the jot OS Macro Governor.',
      'Target subsystem: ' + s.label + ' (' + s.key + '). Current regime: ' + REGIMES[currentRegime].name + '.',
      'Current measured latency: ' + active[sub].us + ' us (baseline ' + active[sub].baseUs + ' us). Strict WCET budget: <= ' + budget + ' cycles.',
      'Output ONLY a complete, valid .jots unit (in a ```jots code block) preserving the EXACT fixed L0 @axiom signature and bit-exact semantics of the current kernel:',
      '```jots',
      active[sub].src || '',
      '```',
      'Rules: @cap.grant(none), req proof.zero_alloc(), req proof.wcet_cycles(' + budget + '), strictly 3-address SSA, every loop bounded, 100% bit-exact with the original @axiom.',
    ].join('\n');
  }

  async function escalateToAi(subOverride = null, opts = {}) {
    const sub = subOverride !== null ? subOverride : (core && core.num(OW.escActive) ? core.num(OW.escSub) : inspectedSub);
    const bridge = opts.bridge || (typeof window !== 'undefined' ? window.jotAiBridge : null);
    if (!bridge) throw new Error('AI bridge unavailable');
    const config = opts.config || bridge.readAiConfig();
    if (!opts.config && config.provider === 'ollama' && !bridge.isBridgeReady()) {
      await bridge.detectOllama(false);
    }
    const fetchImpl = opts.fetchImpl || fetch;
    const maxRounds = Math.max(1, Math.min(5, Number(opts.maxRounds || config.maxRounds || 5)));
    const budget = core ? core.num(OW.subBase + sub * OW.subStride + 6) : 98000;
    const messages = [
      { role: 'system', content: 'You are a zero-trust .jots micro-kernel optimizer. Output ONLY valid .jots code.' },
      { role: 'user', content: buildSystem2Prompt(sub, budget) },
    ];
    const steps = [];
    setStatus('SYSTEM 2 ESCALATION: querying ' + (config.model || config.provider) + ' for ' + SUBS[sub].key + '…', 'active');
    for (let round = 1; round <= maxRounds; round++) {
      const raw = await bridge.callAiProvider(config, messages, fetchImpl);
      const src = bridge.extractJotsSource(raw);
      const b = await askFn('build', { source: src }, 30000);
      let gate = 0, reason = '', mod = null, us = 0, wcet = 0, bytes = 0, diags = [];
      if (!b.verify.ok) { gate = 1; reason = b.verify.reason; diags = b.verify.diagnostics || []; }
      else if (!b.compile.ok) { gate = 2; reason = b.compile.reason; diags = b.compile.diagnostics || []; }
      else {
        bytes = b.wasm.length;
        const a = await askFn('admitOpt', { bytes: b.wasm, sub, wcet: budget, regime: currentRegime }, 30000);
        if (!a.cert.ok) { gate = 3; reason = a.cert.reason; diags = a.cert.diagnostics || []; }
        else if (!a.oracle.ok) { gate = 4; reason = a.oracle.reason; diags = [{ code: 'oracle.mismatch', line: 0, message: a.oracle.reason, counterexample: '' }]; }
        else { mod = a.module; us = a.measured_us; wcet = a.cert.json ? (a.cert.json.wcet_cycles || 0) : 0; }
      }
      steps.push({ round, gate, status: gate === 0 ? 'VERIFIED' : 'REJECTED', reason, us, wcet, bytes });
      if (gate === 0 && mod) {
        active[sub].mod = mod;
        active[sub].src = src;
        active[sub].us = us;
        active[sub].wcet = wcet;
        active[sub].bytes = bytes;
        inspectedSub = sub;
        setStatus('SYSTEM 2 HOT-SWAPPED ' + SUBS[sub].key + ' in ' + round + ' round(s) (' + us + ' us, WCET ' + wcet + ', bit-exact)', 'ok');
        renderSourceViewer(src, SUBS[sub].label + ' · System 2 AI Verified (' + bytes + ' B wasm, r' + round + ')');
        if (core) render();
        return { ok: true, rounds: round, sub, us, wcet, bytes, src, steps };
      }
      messages.push({ role: 'assistant', content: '```jots\n' + src.trim() + '\n```' });
      messages.push({ role: 'user', content: bridge.formatRepairPrompt(src, { gate, reason, diagnostics: diags }) });
    }
    const last = steps[steps.length - 1];
    setStatus('SYSTEM 2 REJECTED after ' + steps.length + ' rounds: ' + (last ? last.reason : 'failed') + ' (active kernel untouched)', 'bad');
    return { ok: false, rounds: steps.length, sub, reason: last ? last.reason : 'failed', steps };
  }

  function wireControls() {
    const regEl = $('opt-regimes');
    if (regEl) {
      regEl.innerHTML = '';
      for (const r of REGIMES) {
        const b = document.createElement('button');
        b.type = 'button';
        b.id = 'opt-reg-' + r.id;
        b.textContent = r.name;
        b.title = r.desc;
        b.onclick = () => { currentRegime = r.id; runOneOptimizeCycle(); };
        regEl.appendChild(b);
      }
    }
    const fEl = $('opt-faults');
    if (fEl) {
      fEl.innerHTML = '';
      for (const [k, label] of FAULTS) {
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = label;
        b.onclick = () => triggerSabotage(k);
        fEl.appendChild(b);
      }
    }
    $('opt-step-btn').onclick = () => runOneOptimizeCycle();
    $('opt-auto-opt').onchange = e => { autoOpt = e.target.checked; };
    $('opt-auto-shift').onchange = e => {
      autoShift = e.target.checked;
      if (shiftTimer) { clearInterval(shiftTimer); shiftTimer = null; }
      if (autoShift) {
        shiftTimer = setInterval(() => {
          if (!document.hidden && !$('view-opt').hidden) {
            currentRegime = (currentRegime + 1) % REGIMES.length;
            runOneOptimizeCycle();
          }
        }, 7000);
      }
    };
    $('opt-strat-sel').onchange = e => {
      core.call(CMD.POLICY, Number(e.target.value), 0, 0);
      render();
    };
    $('opt-dl-input').onchange = e => {
      const v = Math.max(10, Math.min(5000, Number(e.target.value) || 500));
      core.call(CMD.POLICY, 99, 0, v);
      render();
    };
    if ($('opt-esc-btn')) {
      $('opt-esc-btn').onclick = async () => {
        if (busy) return;
        busy = true;
        $('opt-esc-btn').disabled = true;
        try { await escalateToAi(); } catch (e) { setStatus('System 2 AI error: ' + e.message, 'bad'); }
        finally { busy = false; $('opt-esc-btn').disabled = false; }
      };
    }
    $('opt-cap-input').onchange = e => {
      const v = Math.max(146000, Math.min(500000, Number(e.target.value) || 200000));
      core.call(CMD.POLICY, 99, v, 0);
      render();
    };
  }

  async function initOptCore(optModule, ask) {
    if (initialized) return;
    askFn = ask;
    attachCore(await WebAssembly.instantiate(optModule));
    core.call(CMD.BOOT, 4132026, 500, 200000);
    wireControls();
    setStatus('Bootstrapping baseline certified micro-kernels (sched / ipc / compute)…', 'active');
    render();
    for (let s = 0; s < 3; s++) {
      const budget = core.num(OW.subBase + s * OW.subStride + 6);
      const res = await buildAndCertifyCandidate(s, 0, 0, budget, currentRegime);
      core.call(CMD.VERDICT, res.gate, res.us, res.wcet);
      if (res.gate === 0) {
        baselineMods[s] = res.mod;
        active[s] = { alg: 0, mod: res.mod, src: res.src, us: res.us, wcet: res.wcet, bytes: res.bytes, baseUs: res.us };
      }
    }
    initialized = true;
    setStatus('Hierarchical Self-Optimizer active (3 certified baseline subsystems online)', 'ok');
    render();
    await runOneOptimizeCycle();
    if (!loopTimer) {
      loopTimer = setInterval(() => {
        if (!document.hidden && !$('view-opt').hidden && autoOpt && !busy) runOneOptimizeCycle();
      }, 2400);
    }
  }

  function exportVaultState() {
    if (!core) return null;
    const stratTries = [], stratRewards = [];
    for (let i = 0; i < 4; i++) {
      stratTries.push(core.num(OW.stratTries + i));
      stratRewards.push(core.num(OW.stratRewards + i));
    }
    const archive = [];
    for (let s = 0; s < 3; s++) {
      for (let r = 0; r < 8; r++) {
        const b = OW.archive + (s * 8 + r) * 8;
        if (core.num(b) === 1) {
          const words = [];
          for (let k = 0; k < 8; k++) words.push(core.word(b + k).toString());
          archive.push({ s, r, words });
        }
      }
    }
    return {
      stratTries, stratRewards,
      swapsOk: core.num(OW.swapsOk),
      recalls: core.num(OW.recalls),
      archive,
    };
  }

  function importVaultState(st) {
    if (!core || !st) return false;
    if (Array.isArray(st.stratTries)) {
      for (let i = 0; i < 4 && i < st.stratTries.length; i++) core.setWord(OW.stratTries + i, st.stratTries[i]);
    }
    if (Array.isArray(st.stratRewards)) {
      for (let i = 0; i < 4 && i < st.stratRewards.length; i++) core.setWord(OW.stratRewards + i, st.stratRewards[i]);
    }
    if (Array.isArray(st.archive)) {
      for (const cell of st.archive) {
        if (cell.s < 0 || cell.s > 2 || cell.r < 0 || cell.r > 7 || !Array.isArray(cell.words)) continue;
        const b = OW.archive + (cell.s * 8 + cell.r) * 8;
        for (let k = 0; k < 8 && k < cell.words.length; k++) core.setWord(b + k, BigInt(cell.words[k]));
      }
    }
    render();
    return true;
  }

  function feedLiveWorkload(tel) {
    if (!core || !initialized || !tel) return null;
    const r = Math.max(0, Math.min(5, Number(tel.regime) || 0));
    const vec = [
      active[0].us || 100, active[1].us || 100, active[2].us || 100,
      active[0].wcet || 12000, active[1].wcet || 36000, active[2].wcet || 98000,
      tel.ready_pct || 45, tel.starve_cnt || 4, tel.same_pct || 25, tel.rej_pct || 10, tel.hit_pct || 50,
      active[0].baseUs || 120, active[1].baseUs || 120, active[2].baseUs || 120,
      0, 0,
    ];
    core.writeTelemetry(vec);
    core.call(CMD.OBSERVE, r, 99, 0);
    return {
      regime: core.num(OW.regime),
      strat: core.num(OW.strat),
      speedup: core.num(OW.speedup),
      escActive: core.num(OW.escActive),
    };
  }

  window.jotOpt = {
    init: initOptCore,
    step: runOneOptimizeCycle,
    sabotage: triggerSabotage,
    escalateToAi,
    exportVaultState,
    importVaultState,
    feedLiveWorkload,
    setRegime: r => { currentRegime = r; return runOneOptimizeCycle(); },
    snapshot: () => core ? {
      digest: core.word(OW.digest).toString(16).padStart(16, '0'),
      regime: core.num(OW.regime),
      totalUs: core.num(OW.totalUs),
      baseUs: core.num(OW.baseTotalUs),
      speedup: core.num(OW.speedup),
      swapsOk: core.num(OW.swapsOk),
      swapsRej: core.num(OW.swapsRej),
      recalls: core.num(OW.recalls),
      escActive: core.num(OW.escActive),
      budgetOk: core.num(OW.budgetOk),
    } : null,
  };
})();
