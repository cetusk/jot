// Phase 6.1: jot Studio — Interactive 4-Layer Synthesis & SMT Proof Live Visualizer
// Lets first-time visitors experience L0 @axiom -> L1 @topology -> L2 @wave -> L3 Wasm/TCB live in browser.
'use strict';

(() => {
  const $ = id => (typeof document !== 'undefined' ? document.getElementById(id) : null);

  function create(ctx) {
    const {
      icUi, getSettings, notify, createOrFocusWindow, verifyJotsSource,
      registerAppInLibrary, openApp, fetchBuiltinSource, starterTemplate,
    } = ctx;

    const SABOTAGE_BOUNDS = starterTemplate.replace(
      'store.scalar(State, 0, Tick)',
      'store.scalar(State, 99999, Tick)'
    );

    const SABOTAGE_LOOP = starterTemplate.replace(
      'proof.terminates(max_steps = 16)\n',
      ''
    );

    const SABOTAGE_CAP = starterTemplate.replace(
      '@cap.grant(none)',
      '@cap.grant(fs_write)'
    );

    const PRESETS = [
      {
        id: 'wave',
        labelEn: '1. Safe 60 FPS Wave',
        labelJa: '1. 安全な 60 FPS 波動アプリ',
        expect: 'PASS',
        descEn: 'Full 4-layer .jots app: passes CDCL SAT-SMT + JOT-WASM-CERT/1 (zero_alloc) and deploys live to desktop.',
        descJa: '4 層すべての検証（CDCL SAT-SMT + JOT-WASM-CERT/1）を通過し、そのままデスクトップ起動できる正常例。',
        source: () => starterTemplate,
      },
      {
        id: 'oob',
        labelEn: '2. Sabotage: Buffer Overflow',
        labelJa: '2. 攻撃実験: バッファ境界外書込',
        expect: 'REJECT',
        descEn: 'Injects store.scalar(State, 99999, Tick) out of State<u64,8192>: watch jotverify.wasm reject it mathematically before Wasm emission.',
        descJa: '8192 要素の State に対し index 99999 への書込を注入。コンパイル前に SMT ソルバが数学的に拒否します。',
        source: () => SABOTAGE_BOUNDS,
      },
      {
        id: 'loop',
        labelEn: '3. Sabotage: Unbounded Loop',
        labelJa: '3. 攻撃実験: 無限ループ契約欠落',
        expect: 'REJECT',
        descEn: 'Strips proof.terminates(max_steps = 16) from wave.while: the verifier refuses non-terminating code.',
        descJa: 'wave.while から終了性証明 proof.terminates を削除。停止性が証明できないコードは拒否されます。',
        source: () => SABOTAGE_LOOP,
      },
      {
        id: 'cap',
        labelEn: '4. Sabotage: Illegal fs_write',
        labelJa: '4. 攻撃実験: 不正な権限昇格',
        expect: 'REJECT',
        descEn: 'Requests @cap.grant(fs_write) inside a zero-cap app sandbox: JOT-WASM-CERT/1 blocks unauthorized host capabilities.',
        descJa: 'サンドボックスアプリで不正に @cap.grant(fs_write) を要求。ゼロ権限ゲートが即座にブロックします。',
        source: () => SABOTAGE_CAP,
      },
      {
        id: 'sheet',
        labelEn: '5. Verified DataSheet App',
        labelJa: '5. 検証済み表計算＆グラフ',
        expect: 'PASS',
        descEn: 'Pure-.jots interactive 4x4 spreadsheet + live bar chart (zero_alloc, @cap.grant(none)).',
        descJa: '純粋 .jots 製 4×4 表計算＆リアルタイム棒グラフアプリ（zero_alloc・ゼロ権限）。',
        builtinId: 'sheet',
      },
      {
        id: 'imfx',
        labelEn: '6. Verified Pixel Filter Lab',
        labelJa: '6. 検証済み画像フィルタ Lab',
        expect: 'PASS',
        descEn: 'Pure-.jots real-time Sobel edge / thermal / CRT pixel shader with interactive split-screen wipe.',
        descJa: '純粋 .jots 製リアルタイム Sobel エッジ／サーマル／CRT 画像フィルタ（ドラッグ比較対応）。',
        builtinId: 'imfx',
      },
    ];

    let activePresetId = 'wave';
    let lastVerified = null;

    function analyzeLayers(src) {
      const s = String(src || '');
      const unitM = s.match(/@unit\s+([A-Za-z0-9_]+)/);
      const capM = s.match(/@cap\.grant\(([^)]*)\)/);
      const fpM = s.match(/fp\.mode\(([^)]*)\)/);
      const hasZeroAlloc = /proof\.zero_alloc\(\)/.test(s);
      const hasDisjoint = /region\.disjoint/.test(s);
      const hasTopo = /@topology\b/.test(s);
      const tierCount = (s.match(/tier\.residency\(/g) || []).length;
      const layoutCount = (s.match(/layout\.synthesize\(/g) || []).length;
      const fnCount = (s.match(/^@fn\s+/gm) || []).length;
      const boundsCount = (s.match(/proof\.(?:affine_)?bounds\(/g) || []).length;
      const termCount = (s.match(/proof\.terminates\(/g) || []).length;
      const loopCount = (s.match(/\bwave\.(?:for|while)\b/g) || []).length;
      const hasSilicon = /@silicon\[/.test(s);
      const hazardM = s.match(/proof\.hazard_free\(([^)]*)\)/);
      return {
        unit: unitM ? unitM[1] : 'custom_unit',
        cap: capM ? capM[1].trim() : 'none',
        fp: fpM ? fpM[1].trim() : 'strict_ieee',
        hasZeroAlloc, hasDisjoint, hasTopo, tierCount, layoutCount,
        fnCount, boundsCount, termCount, loopCount, hasSilicon,
        hazards: hazardM ? hazardM[1].split(',').length : 0,
        lines: s.split('\n').length,
      };
    }

    function renderLayerCards(src) {
      const box = $('st-layers');
      if (!box) return;
      const info = analyzeLayers(src);
      const capOk = info.cap === 'none';
      const loopOk = info.loopCount <= info.termCount;
      const cards = [
        {
          tag: 'L0 @axiom',
          title: 'Pure Contract',
          ok: info.hasZeroAlloc && capOk,
          lines: [
            '@unit ' + info.unit,
            '@cap.grant(' + info.cap + ')' + (capOk ? ' ✓' : ' ⚠'),
            (info.hasZeroAlloc ? 'proof.zero_alloc() ✓' : 'zero_alloc missing'),
            (info.hasDisjoint ? 'region.disjoint ✓' : 'disjoint unchecked'),
          ],
        },
        {
          tag: 'L1 @topology',
          title: 'Memory & Residency',
          ok: info.hasTopo,
          lines: [
            'tier.residency ×' + info.tierCount,
            'layout.synthesize ×' + info.layoutCount,
            'fp: ' + info.fp.slice(0, 22),
            'Disposable / replaceable',
          ],
        },
        {
          tag: 'L2 @wave',
          title: 'Canonical SSA Graph',
          ok: loopOk && info.fnCount > 0,
          lines: [
            '@fn helpers: ' + info.fnCount,
            'loops: ' + info.loopCount + ' / terminates: ' + info.termCount + (loopOk ? ' ✓' : ' ⚠'),
            'bounds witnesses: ' + info.boundsCount,
            'source lines: ' + info.lines,
          ],
        },
        {
          tag: 'L3 @silicon / Wasm',
          title: 'Zero-Trust TCB Gate',
          ok: !!(lastVerified && lastVerified.ok),
          lines: lastVerified ? (lastVerified.ok ? [
            'JOT-WASM-CERT/1 PASS ✓',
            'Wasm: ' + lastVerified.wasmBytes + ' B (' + lastVerified.ms + ' ms)',
            'Digest: ' + String(lastVerified.digest || '').slice(0, 14) + '…',
            'ABI v2: ' + (lastVerified.abiOk ? 'READY ✓' : 'custom'),
          ] : [
            'REJECTED @ ' + (lastVerified.stage || 'TCB'),
            String(lastVerified.reason || 'verification failed').slice(0, 44),
            'Elapsed: ' + (lastVerified.ms || 0) + ' ms',
            'Untrusted code blocked ✓',
          ]) : [
            '@silicon block: ' + (info.hasSilicon ? 'present' : 'absent'),
            'hazard rules: ' + info.hazards,
            'Click Verify & Compile',
            'to run in-browser TCB',
          ],
        },
      ];
      box.replaceChildren(...cards.map(c => {
        const el = document.createElement('div');
        el.className = 'st-layer' + (c.ok ? ' ok' : (lastVerified && !lastVerified.ok && c.tag.startsWith('L3') ? ' bad' : ''));
        const hd = document.createElement('div');
        hd.className = 'st-layer-hd';
        const tg = document.createElement('span'); tg.className = 'st-tag'; tg.textContent = c.tag;
        const ti = document.createElement('b'); ti.textContent = c.title;
        hd.append(tg, ti);
        el.appendChild(hd);
        for (const ln of c.lines) {
          const d = document.createElement('div');
          d.className = 'st-line';
          d.textContent = ln;
          el.appendChild(d);
        }
        return el;
      }));
    }

    function renderGateStatus(res) {
      const g = $('st-gates');
      const out = $('st-output');
      const runBtn = $('st-deploy');
      if (!g || !out) return;
      const stages = [
        { k: 'jotverify', label: '1. Parse + CDCL SAT-SMT (jotverify.wasm)' },
        { k: 'jotc_wasm', label: '2. Zero-LLVM Wasm Emit (jotc_wasm.wasm)' },
        { k: 'JOT-WASM-CERT/1', label: '3. Raw Bytecode Audit (JOT-WASM-CERT/1)' },
        { k: 'abi', label: '4. Sandbox ABI v2 & Zero-Cap Admission' },
      ];
      const failIdx = !res ? -1 : (res.ok ? 99 : stages.findIndex(s => s.k === res.stage));
      g.replaceChildren(...stages.map((st, idx) => {
        const row = document.createElement('div');
        let cls = 'st-gate';
        let badge = 'IDLE';
        if (res) {
          if (res.ok) { cls += ' pass'; badge = 'PASS'; }
          else if (idx < failIdx) { cls += ' pass'; badge = 'PASS'; }
          else if (idx === failIdx || (failIdx < 0 && idx === 0)) { cls += ' fail'; badge = 'BLOCKED'; }
          else { cls += ' skip'; badge = 'SKIPPED'; }
        }
        row.className = cls;
        const b1 = document.createElement('span'); b1.textContent = st.label;
        const b2 = document.createElement('b'); b2.textContent = badge;
        row.append(b1, b2);
        return row;
      }));
      if (!res) {
        out.textContent = 'Ready. Pick a preset or edit the .jots source, then click "Verify & Compile" to run the pure-Wasm zero-trust pipeline live in your browser.';
        if (runBtn) runBtn.disabled = true;
        return;
      }
      if (res.ok) {
        out.className = 'st-out pass';
        out.textContent =
          'VERIFIED (' + res.ms + ' ms)\n' +
          '  unit:         ' + res.unit + '\n' +
          '  wasm_bytes:   ' + res.wasmBytes + ' B\n' +
          '  wcet_cycles:  ' + res.wcet + '\n' +
          '  cert_digest:  ' + res.digest + '\n' +
          '  sandbox_abi:  ' + (res.abiOk ? 'ABI v2 zero-cap READY — click "Deploy & Run on Desktop"!' : ('custom (' + res.abiReason + ')'));
        if (runBtn) runBtn.disabled = !res.abiOk;
      } else {
        out.className = 'st-out fail';
        const diags = (res.diagnostics || []).slice(0, 6).map(d => '  ! ' + (typeof d === 'string' ? d : JSON.stringify(d))).join('\n');
        out.textContent =
          'REJECTED at ' + (res.stage || 'TCB') + ' (' + (res.ms || 0) + ' ms)\n' +
          '  reason: ' + (res.reason || 'verification failed') + (diags ? '\n' + diags : '') + '\n' +
          '  -> Untrusted code was mathematically blocked before execution.';
        if (runBtn) runBtn.disabled = true;
      }
    }

    async function runVerification() {
      const ta = $('st-src');
      const btn = $('st-verify');
      if (!ta) return;
      if (btn) btn.disabled = true;
      const out = $('st-output');
      if (out) { out.className = 'st-out'; out.textContent = 'Running in-browser jotverify.wasm + jotc_wasm.wasm + JOT-WASM-CERT/1…'; }
      try {
        lastVerified = await verifyJotsSource(ta.value);
        renderLayerCards(ta.value);
        renderGateStatus(lastVerified);
        notify(lastVerified.ok ? ('Studio VERIFIED ' + lastVerified.unit + ' (' + lastVerified.wasmBytes + ' B)') : ('Studio BLOCKED at ' + lastVerified.stage), lastVerified.ok ? 'ok' : 'warn');
      } catch (e) {
        lastVerified = { ok: false, stage: 'jotverify', reason: String(e && e.message || e), ms: 0 };
        renderLayerCards(ta.value);
        renderGateStatus(lastVerified);
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    async function selectPreset(presetId, autoVerify = true) {
      const p = PRESETS.find(x => x.id === presetId) || PRESETS[0];
      activePresetId = p.id;
      const ta = $('st-src');
      const desc = $('st-preset-desc');
      const isJa = (getSettings().lang === 'ja');
      if (desc) desc.textContent = isJa ? p.descJa : p.descEn;
      document.querySelectorAll('.st-preset-btn').forEach(b => b.classList.toggle('on', b.dataset.preset === p.id));
      let src = '';
      try {
        src = p.builtinId ? await fetchBuiltinSource(p.builtinId) : p.source();
      } catch (e) {
        src = starterTemplate;
        notify('Preset load fallback: ' + e.message, 'warn');
      }
      if (ta) ta.value = src;
      lastVerified = null;
      renderLayerCards(src);
      renderGateStatus(null);
      if (autoVerify) await runVerification();
    }

    function openStudioWindow(initialPreset = 'wave') {
      const win = createOrFocusWindow({
        id: 'studio', appId: 'studio', kind: 'native',
        title: 'jot Studio — 4-Layer Synthesis & SMT Proof Lab', icon: '❖',
        w: 940, h: 610, x: 96, y: 26,
      });
      if (!win.bodyEl.dataset.wired) {
        win.bodyEl.dataset.wired = '1';
        const isJa = (getSettings().lang === 'ja');
        win.bodyEl.innerHTML =
          '<div class="st-wrap">' +
            '<div class="st-hero">' +
              '<div><b>jot 4-Layer Live Studio</b><span class="dim xs-note" id="st-preset-desc"></span></div>' +
              '<div class="st-actions">' +
                '<button id="st-verify" type="button" class="primary xs">' + icUi('shield-ok', 12) + ' Verify &amp; Compile</button>' +
                '<button id="st-deploy" type="button" class="good xs" disabled>' + icUi('zap', 12) + ' Deploy &amp; Run on Desktop</button>' +
              '</div>' +
            '</div>' +
            '<div id="st-presets" class="st-presets"></div>' +
            '<div id="st-layers" class="st-layers"></div>' +
            '<div class="st-main">' +
              '<div class="st-code-pane">' +
                '<div class="st-pane-hd"><span>Editable .jots Source (Canonical 3-Address SSA)</span><span class="dim xs-note">Try breaking proof.bounds or @cap.grant!</span></div>' +
                '<textarea id="st-src" class="st-src" spellcheck="false"></textarea>' +
              '</div>' +
              '<div class="st-audit-pane">' +
                '<div class="st-pane-hd"><span>Zero-Trust Verification Pipeline (In-Browser Wasm)</span><span class="dim xs-note">0 C++ · 0 Server</span></div>' +
                '<div id="st-gates" class="st-gates"></div>' +
                '<pre id="st-output" class="st-out"></pre>' +
              '</div>' +
            '</div>' +
          '</div>';

        const pBar = $('st-presets');
        for (const p of PRESETS) {
          const b = document.createElement('button');
          b.type = 'button';
          b.className = 'st-preset-btn' + (p.expect === 'REJECT' ? ' sab' : '');
          b.dataset.preset = p.id;
          b.textContent = isJa ? p.labelJa : p.labelEn;
          b.onclick = () => selectPreset(p.id, true);
          pBar.appendChild(b);
        }

        $('st-src').addEventListener('input', () => {
          lastVerified = null;
          renderLayerCards($('st-src').value);
          renderGateStatus(null);
        });
        $('st-verify').onclick = () => runVerification();
        $('st-deploy').onclick = async () => {
          const ta = $('st-src');
          if (!ta || !lastVerified || !lastVerified.ok || !lastVerified.abiOk) return;
          const unit = lastVerified.unit || 'studio_app';
          const p = PRESETS.find(x => x.id === activePresetId);
          if (p && p.builtinId) {
            await openApp(p.builtinId);
            return;
          }
          const appId = 'studio_' + unit;
          registerAppInLibrary({
            id: appId, label: unit + ' (Studio)', icon: '❖', unit,
            source: ta.value, abiVer: 2, certDigest: lastVerified.digest || '',
            wcet: lastVerified.wcet || 0, builtin: false,
          });
          await openApp(appId);
          notify('Deployed verified Wasm app: ' + unit, 'ok');
        };
        selectPreset(initialPreset, true);
      } else if (initialPreset && initialPreset !== activePresetId) {
        selectPreset(initialPreset, true);
      }
      return win;
    }

    return { openStudioWindow };
  }

  window.jotOsStudio = { create };
})();
