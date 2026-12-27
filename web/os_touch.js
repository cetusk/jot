// Phase 5.1: Mobile / Tablet Responsive Helpers & Multi-Touch Virtual Game Controls
'use strict';

(() => {
  function isTouchDevice() {
    if (typeof window === 'undefined') return false;
    try {
      if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) return true;
    } catch {}
    return (typeof navigator !== 'undefined' && (navigator.maxTouchPoints || 0) > 0) || window.innerWidth <= 860;
  }

  function isNarrowViewport() {
    return typeof window !== 'undefined' && window.innerWidth <= 860;
  }

  function clampWindowLayout(x, y, w, h, stageEl) {
    const sw = (stageEl && stageEl.clientWidth) || (typeof window !== 'undefined' ? window.innerWidth - 64 : 1024);
    const sh = (stageEl && stageEl.clientHeight) || (typeof window !== 'undefined' ? window.innerHeight - 48 : 720);
    if (isNarrowViewport()) {
      const nw = Math.max(280, Math.min(w, sw - 8));
      const nh = Math.max(260, Math.min(h, sh - 8));
      return { x: Math.max(4, Math.floor((sw - nw) / 2)), y: Math.max(4, Math.min(y, Math.max(4, sh - nh - 4))), w: nw, h: nh };
    }
    const nw = Math.min(w, Math.max(320, sw - 16));
    const nh = Math.min(h, Math.max(240, sh - 16));
    const nx = Math.max(4, Math.min(x, Math.max(4, sw - nw - 4)));
    const ny = Math.max(4, Math.min(y, Math.max(4, sh - nh - 4)));
    return { x: nx, y: ny, w: nw, h: nh };
  }

  function bindTouchKey(btn, bit, onKeyBit, onFocus) {
    let active = false;
    const set = down => {
      if (active === down) return;
      active = down;
      btn.classList.toggle('pressed', down);
      if (down && onFocus) onFocus();
      onKeyBit(bit, down);
    };
    btn.addEventListener('pointerdown', ev => {
      ev.preventDefault();
      try { btn.setPointerCapture(ev.pointerId); } catch {}
      set(true);
    });
    btn.addEventListener('pointerup', ev => { ev.preventDefault(); set(false); });
    btn.addEventListener('pointercancel', () => set(false));
    btn.addEventListener('lostpointercapture', () => set(false));
  }

  function renderTouchPad(container, appId, onKeyBit, onFocus) {
    if (!container) return;
    container.replaceChildren();
    const mk = (label, bit, cls = '') => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'touch-key ' + cls;
      b.textContent = label;
      b.setAttribute('aria-label', label);
      bindTouchKey(b, bit, onKeyBit, onFocus);
      return b;
    };

    const left = document.createElement('div');
    left.className = 'touch-group';
    const right = document.createElement('div');
    right.className = 'touch-group';

    if (appId === 'breakout') {
      left.append(mk('◀ LEFT', 0n, 'wide'), mk('RIGHT ▶', 1n, 'wide'));
      right.append(mk('RESTART', 4n, 'act'));
    } else if (appId === 'music') {
      left.append(mk('1', 9n), mk('2', 10n), mk('3', 11n));
      right.append(mk('⏯ PLAY', 4n, 'act wide'));
    } else if (appId === 'synth') {
      for (let i = 1; i <= 8; i++) left.append(mk(String(i), BigInt(8 + i), 'piano'));
    } else if (appId === 'calc') {
      right.append(mk('C', 18n), mk('=', 5n, 'act wide'));
    } else {
      // Starfighter HD & custom AI games: D-Pad + Fire / Boost
      const dpad = document.createElement('div');
      dpad.className = 'touch-dpad';
      const sp = () => Object.assign(document.createElement('span'), { className: 'touch-sp' });
      dpad.append(sp(), mk('▲', 2n), sp(), mk('◀', 0n), mk('▼', 3n), mk('▶', 1n));
      left.append(dpad);
      right.append(mk('FIRE', 4n, 'act'), mk('BOOST', 6n, 'sec'));
    }

    container.append(left);
    if (right.childNodes.length) container.append(right);
  }

  window.jotOsTouch = {
    isTouchDevice,
    isNarrowViewport,
    clampWindowLayout,
    renderTouchPad,
  };
})();
