// Phase 4.16G: jot OS Unified Vector SVG Icon System (Zero CDN, Zero Emoji Mismatch, Strict CSP Safe)
// Provides:
//   - appIconHtml(appId, size): Bespoke layered duotone squircle app icons for Rail, Desktop, Titlebars & Apps Store
//   - uiIconHtml(name, size):   Consistent 1.75px-stroke crisp UI glyphs across all toolbars, menus, tabs & status strip
'use strict';

(() => {
  const UI_PATHS = {
    'arrow-left':  '<path d="M19 12H5"/><path d="M12 19l-7-7 7-7"/>',
    'arrow-right': '<path d="M5 12h14"/><path d="M12 5l7 7-7 7"/>',
    'arrow-up':    '<path d="M12 19V5"/><path d="M5 12l7-7 7 7"/>',
    'refresh':     '<path d="M21 12a9 9 0 1 1-2.64-6.36"/><path d="M21 3v6h-6"/>',
    'rotate-ccw':  '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    'home':        '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/>',
    'star':        '<polygon points="12 2.5 15.1 8.8 22 9.8 17 14.7 18.2 21.5 12 18.2 5.8 21.5 7 14.7 2 9.8 8.9 8.8 12 2.5"/>',
    'shield':      '<path d="M12 2.5L4.5 5.6v5.7c0 5.1 3.2 9.4 7.5 10.7 4.3-1.3 7.5-5.6 7.5-10.7V5.6L12 2.5z"/>',
    'shield-ok':   '<path d="M12 2.5L4.5 5.6v5.7c0 5.1 3.2 9.4 7.5 10.7 4.3-1.3 7.5-5.6 7.5-10.7V5.6L12 2.5z"/><path d="M8.8 12.2l2.2 2.2 4.4-4.6"/>',
    'globe':       '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3a13.5 13.5 0 0 1 0 18"/><path d="M12 3a13.5 13.5 0 0 0 0 18"/>',
    'search':      '<circle cx="10.8" cy="10.8" r="7"/><path d="M20.5 20.5l-4.6-4.6"/>',
    'play':        '<polygon points="6 4 20 12 6 20 6 4" fill="currentColor" stroke="none"/>',
    'pause':       '<rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/>',
    'stop':        '<rect x="5.5" y="5.5" width="13" height="13" rx="2" fill="currentColor" stroke="none"/>',
    'copy':        '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    'paste':       '<path d="M9 4h6v3H9z"/><path d="M9 5H6a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-3"/>',
    'save':        '<path d="M5 3h11l4 4v13a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/><path d="M8 3v6h7V3"/><rect x="8" y="13" width="8" height="8"/>',
    'trash':       '<path d="M3 6h18"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/><path d="M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14"/>',
    'edit':        '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>',
    'folder':      '<path d="M3 6.5A1.5 1.5 0 0 1 4.5 5H9l2 2h8.5A1.5 1.5 0 0 1 21 8.5v10a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z"/>',
    'folder-plus': '<path d="M3 6.5A1.5 1.5 0 0 1 4.5 5H9l2 2h8.5A1.5 1.5 0 0 1 21 8.5v10a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z"/><path d="M12 10.5v5"/><path d="M9.5 13h5"/>',
    'file':        '<path d="M14 2.5H6a1.5 1.5 0 0 0-1.5 1.5v16A1.5 1.5 0 0 0 6 21.5h12a1.5 1.5 0 0 0 1.5-1.5V8z"/><path d="M14 2.5V8h5.5"/>',
    'file-code':   '<path d="M14 2.5H6a1.5 1.5 0 0 0-1.5 1.5v16A1.5 1.5 0 0 0 6 21.5h12a1.5 1.5 0 0 0 1.5-1.5V8z"/><path d="M14 2.5V8h5.5"/><path d="M10 13l-2 2 2 2"/><path d="M14 13l2 2-2 2"/>',
    'file-md':     '<path d="M14 2.5H6a1.5 1.5 0 0 0-1.5 1.5v16A1.5 1.5 0 0 0 6 21.5h12a1.5 1.5 0 0 0 1.5-1.5V8z"/><path d="M14 2.5V8h5.5"/><path d="M8 13h8"/><path d="M8 16.5h5"/>',
    'download':    '<path d="M12 3v12"/><path d="M7.5 10.5L12 15l4.5-4.5"/><path d="M4 19h16"/>',
    'upload':      '<path d="M12 15V3"/><path d="M7.5 7.5L12 3l4.5 4.5"/><path d="M4 19h16"/>',
    'code':        '<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>',
    'terminal':    '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>',
    'zap':         '<polygon points="13 2 4 14 11.5 14 10.5 22 20 10 12.5 10 13 2"/>',
    'gamepad':     '<rect x="2.5" y="6.5" width="19" height="11" rx="4.5"/><path d="M6.5 12h4"/><path d="M8.5 10v4"/><circle cx="15.5" cy="11" r="1" fill="currentColor"/><circle cx="17.8" cy="13" r="1" fill="currentColor"/>',
    'eye':         '<path d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="2.8"/>',
    'fork':        '<circle cx="6" cy="5.5" r="2"/><circle cx="18" cy="5.5" r="2"/><circle cx="12" cy="18.5" r="2"/><path d="M6 7.5v2a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3v-2"/><path d="M12 12.5v4"/>',
    'key':         '<circle cx="8" cy="14.5" r="4"/><path d="M11 11.5l8.5-8.5"/><path d="M16.5 6l2.5 2.5"/><path d="M14 8.5l2 2"/>',
    'ext':         '<path d="M14 4h6v6"/><path d="M10 14L20 4"/><path d="M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    'volume-on':   '<polygon points="4 9 9 9 14 4.5 14 19.5 9 15 4 15 4 9"/><path d="M17.5 8.5a5 5 0 0 1 0 7"/><path d="M20 6a8.5 8.5 0 0 1 0 12"/>',
    'volume-mute': '<polygon points="4 9 9 9 14 4.5 14 19.5 9 15 4 15 4 9"/><path d="M17 9.5l5 5"/><path d="M22 9.5l-5 5"/>',
    'lock':        '<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>',
    'activity':    '<polyline points="2.5 12 6.5 12 9.5 4.5 14.5 19.5 17.5 12 21.5 12"/>',
    'cpu':         '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="0.6"/><path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/>',
    'sparkles':    '<path d="M12 2.5l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.9L12 2.5z"/><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z"/>',
    'grid':        '<rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/>',
    'layers':      '<polygon points="12 3 21 7.8 12 12.6 3 7.8 12 3"/><polyline points="3 12.4 12 17.2 21 12.4"/><polyline points="3 16.8 12 21.6 21 16.8"/>',
    'package':     '<path d="M12 2.5l8.5 4.8v9.4L12 21.5l-8.5-4.8V7.3L12 2.5z"/><path d="M12 12.2V21.5"/><path d="M20.5 7.3L12 12.2 3.5 7.3"/>',
    'book':        '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v18H6.5A2.5 2.5 0 0 0 4 22V4.5z"/><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>',
    'chat':        '<path d="M20.5 11.5a7.5 7.5 0 0 1-7.5 7.5 7.7 7.7 0 0 1-3.6-.9L3.5 20l1.4-5.2A7.5 7.5 0 1 1 20.5 11.5z"/>',
    'sliders':     '<line x1="4" y1="6" x2="20" y2="6"/><circle cx="9" cy="6" r="2"/><line x1="4" y1="12" x2="20" y2="12"/><circle cx="15" cy="12" r="2"/><line x1="4" y1="18" x2="20" y2="18"/><circle cx="10" cy="18" r="2"/>',
    'command':     '<path d="M18 3a3 3 0 0 0-3 3v12a3 3 0 0 0 3 3 3 3 0 0 0 3-3 3 3 0 0 0-3-3H6a3 3 0 0 0-3 3 3 3 0 0 0 3 3 3 3 0 0 0 3-3V6a3 3 0 0 0-3-3 3 3 0 0 0-3 3 3 3 0 0 0 3 3h12a3 3 0 0 0 3-3 3 3 0 0 0-3-3z"/>',
    'power':       '<path d="M12 3v9"/><path d="M17.6 6.4a8 8 0 1 1-11.2 0"/>',
    'min':         '<line x1="5" y1="12" x2="19" y2="12"/>',
    'max':         '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    'close':       '<line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/>',
    'plus':        '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>',
    'sun':         '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2.5 12h2M19.5 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    'clock':       '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/>',
    'palette':     '<circle cx="12" cy="12" r="9"/><circle cx="9" cy="10" r="1.2" fill="currentColor"/><circle cx="13" cy="8.5" r="1.2" fill="currentColor"/><circle cx="16" cy="11.5" r="1.2" fill="currentColor"/><circle cx="10.5" cy="14.8" r="1.4" fill="currentColor"/>',
    'settings':    '<circle cx="12" cy="12" r="3.2"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    'brand':       '<polygon points="12 2.5 21 12 12 21.5 3 12 12 2.5" fill="rgba(240,168,72,0.18)" stroke="currentColor"/><polygon points="12 7 16.5 12 12 17 7.5 12 12 7" fill="currentColor" stroke="none"/>',
  };

  function uiIconHtml(name, size = 14, cls = '') {
    const body = UI_PATHS[name] || UI_PATHS.sparkles;
    return '<svg class="jot-ic' + (cls ? ' ' + cls : '') + '" width="' + size + '" height="' + size + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + body + '</svg>';
  }

  // Bespoke Duotone Layered App Icons (original jot OS precision hardware/software aesthetic)
  const APP_SVGS = {
    studio:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#0d1f2b" stroke="#48e2f6" stroke-opacity=".6"/>' +
      '<polygon points="16 6.5 25.5 11.2 16 16 6.5 11.2 16 6.5" fill="#48e2f6" fill-opacity=".28" stroke="#48e2f6" stroke-width="1.4"/>' +
      '<polyline points="6.5 16 16 20.8 25.5 16" fill="none" stroke="#f0a848" stroke-width="1.5" stroke-linecap="round"/>' +
      '<polyline points="6.5 20.8 16 25.5 25.5 20.8" fill="none" stroke="#48d4ba" stroke-width="1.5" stroke-linecap="round"/>',

    sheet:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#102521" stroke="#48d4ba" stroke-opacity=".55"/>' +
      '<rect x="6.5" y="7" width="19" height="10" rx="1.8" fill="#163530" stroke="#48d4ba" stroke-width="1.2"/>' +
      '<path d="M6.5 11.5h19M13 7v10M19.5 7v10" stroke="#48d4ba" stroke-opacity=".55" stroke-width="1"/>' +
      '<rect x="7.5" y="21" width="3.5" height="4.5" rx=".8" fill="#48e2f6"/>' +
      '<rect x="12.5" y="19.5" width="3.5" height="6" rx=".8" fill="#6db5f5"/>' +
      '<rect x="17.5" y="18" width="3.5" height="7.5" rx=".8" fill="#f0a848"/>' +
      '<rect x="22.5" y="20" width="2.5" height="5.5" rx=".8" fill="#48d4ba"/>',

    imfx:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#1d142b" stroke="#b98cff" stroke-opacity=".55"/>' +
      '<circle cx="16" cy="16" r="8.5" fill="#2a1c42" stroke="#c89eff" stroke-width="1.4"/>' +
      '<path d="M16 7.5a8.5 8.5 0 0 1 0 17z" fill="#48e2f6" fill-opacity=".65"/>' +
      '<line x1="16" y1="6.5" x2="16" y2="25.5" stroke="#f0d268" stroke-width="1.5"/>',

    browser:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#102238" stroke="#3aa8e8" stroke-opacity=".55"/>' +
      '<circle cx="16" cy="16" r="9.2" fill="#163554" stroke="#48d4ba" stroke-width="1.6"/>' +
      '<ellipse cx="16" cy="16" rx="4.4" ry="9.2" fill="none" stroke="#6ec6ff" stroke-width="1.35"/>' +
      '<path d="M7.2 16h17.6M9.5 11.2h13M9.5 20.8h13" stroke="#6ec6ff" stroke-opacity=".75" stroke-width="1.2"/>' +
      '<path d="M22.5 7.5l3.2 1.3v2.5c0 2.1-1.3 3.9-3.2 4.5-1.9-.6-3.2-2.4-3.2-4.5V8.8l3.2-1.3z" fill="#48d4ba" stroke="#081522" stroke-width="1.1"/>',

    files:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#231a10" stroke="#f0a848" stroke-opacity=".55"/>' +
      '<path d="M6.5 10.5a2 2 0 0 1 2-2h4.2l2 2.2h8.8a2 2 0 0 1 2 2v9.3a2 2 0 0 1-2 2h-15a2 2 0 0 1-2-2v-11.5z" fill="#d98c2e"/>' +
      '<path d="M6.5 13.5h19v8.5a2 2 0 0 1-2 2h-15a2 2 0 0 1-2-2v-8.5z" fill="#f4b95a"/>' +
      '<rect x="10.5" y="16.8" width="11" height="2" rx="1" fill="#231a10" opacity=".45"/>',

    notes:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#121e2b" stroke="#6db5f5" stroke-opacity=".5"/>' +
      '<path d="M9 6.5h9.5L23 11v14a1.5 1.5 0 0 1-1.5 1.5H9A1.5 1.5 0 0 1 7.5 25V8A1.5 1.5 0 0 1 9 6.5z" fill="#1b2c40" stroke="#7bc3ff" stroke-width="1.4"/>' +
      '<path d="M18.2 6.8V11H22.6" fill="none" stroke="#7bc3ff" stroke-width="1.3"/>' +
      '<path d="M11 14.5h9.5M11 18h7.5M11 21.5h5.5" stroke="#48d4ba" stroke-width="1.6" stroke-linecap="round"/>' +
      '<rect x="18.2" y="20.4" width="2" height="2.4" rx=".5" fill="#f0a848"/>',

    terminal:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#0d171c" stroke="#48d4ba" stroke-opacity=".55"/>' +
      '<rect x="5" y="6.5" width="22" height="19" rx="3" fill="#070d11" stroke="#284c56" stroke-width="1.3"/>' +
      '<polyline points="9.2 12.5 13.4 16 9.2 19.5" fill="none" stroke="#48d4ba" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>' +
      '<line x1="15.5" y1="19.5" x2="22" y2="19.5" stroke="#f0a848" stroke-width="2.1" stroke-linecap="round"/>',

    ai:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#1d1430" stroke="#a78bfa" stroke-opacity=".6"/>' +
      '<path d="M16 5.5l2.5 7.5 7.5 2.5-7.5 2.5-2.5 7.5-2.5-7.5L6 15.5l7.5-2.5L16 5.5z" fill="#a78bfa" stroke="#e4dcff" stroke-width="1"/>' +
      '<circle cx="16" cy="15.5" r="2.2" fill="#48d4ba"/>' +
      '<path d="M23.5 7.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8.8-2.2z" fill="#f0a848"/>',

    packages:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#181c2c" stroke="#8aa8f8" stroke-opacity=".5"/>' +
      '<rect x="6.5" y="6.5" width="8" height="8" rx="2" fill="#48d4ba"/>' +
      '<rect x="17.5" y="6.5" width="8" height="8" rx="2" fill="#f0a848"/>' +
      '<rect x="6.5" y="17.5" width="8" height="8" rx="2" fill="#8aa8f8"/>' +
      '<rect x="17.5" y="17.5" width="8" height="8" rx="2" fill="#a78bfa" opacity=".85"/>',

    monitor:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#111d24" stroke="#48d4ba" stroke-opacity=".5"/>' +
      '<rect x="5" y="7" width="22" height="18" rx="3" fill="#091118" stroke="#253b4a" stroke-width="1.2"/>' +
      '<polyline points="7 18.5 11 18.5 13.5 11 17 21 19.8 14.5 22 17 25 17" fill="none" stroke="#48d4ba" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>' +
      '<circle cx="25" cy="17" r="1.7" fill="#f0a848"/>',

    devices:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#171b24" stroke="#96b0d4" stroke-opacity=".5"/>' +
      '<rect x="9.5" y="9.5" width="13" height="13" rx="2.5" fill="#232c3d" stroke="#f0a848" stroke-width="1.5"/>' +
      '<rect x="13" y="13" width="6" height="6" rx="1" fill="#48d4ba"/>' +
      '<path d="M12.5 5.5v4M19.5 5.5v4M12.5 22.5v4M19.5 22.5v4M5.5 12.5h4M5.5 19.5h4M22.5 12.5h4M22.5 19.5h4" stroke="#96b0d4" stroke-width="1.5" stroke-linecap="round"/>',

    starfighter:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#1a102b" stroke="#ff7a59" stroke-opacity=".6"/>' +
      '<circle cx="16" cy="12" r="5.5" fill="#f0a848" opacity=".88"/>' +
      '<path d="M4 21.5h24" stroke="#48d4ba" stroke-opacity=".6" stroke-width="1.1"/>' +
      '<polygon points="16 6.8 25.5 23.2 18.5 20.5 16 24.5 13.5 20.5 6.5 23.2" fill="#e6f2ff" stroke="#182238" stroke-width="1"/>' +
      '<polygon points="16 10.5 18 17 16 18.5 14 17" fill="#48d4ba"/>' +
      '<circle cx="16" cy="24.2" r="2" fill="#ff7a59"/>',

    breakout:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#111829" stroke="#58b8ff" stroke-opacity=".55"/>' +
      '<rect x="5.5" y="6.5" width="6.2" height="3.2" rx="1" fill="#ff5474"/>' +
      '<rect x="12.9" y="6.5" width="6.2" height="3.2" rx="1" fill="#ff9e44"/>' +
      '<rect x="20.3" y="6.5" width="6.2" height="3.2" rx="1" fill="#f6d84e"/>' +
      '<rect x="5.5" y="11" width="6.2" height="3.2" rx="1" fill="#48d4ba"/>' +
      '<rect x="12.9" y="11" width="6.2" height="3.2" rx="1" fill="#58b8ff"/>' +
      '<rect x="20.3" y="11" width="6.2" height="3.2" rx="1" fill="#a78bfa"/>' +
      '<circle cx="18.5" cy="18.5" r="2.3" fill="#ffffff"/>' +
      '<rect x="9.5" y="23.2" width="13" height="2.8" rx="1.4" fill="#48d4ba"/>',

    music:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#23122a" stroke="#f06cc4" stroke-opacity=".58"/>' +
      '<rect x="7" y="17" width="3" height="8" rx="1.2" fill="#48d4ba"/>' +
      '<rect x="12" y="11" width="3" height="14" rx="1.2" fill="#f06cc4"/>' +
      '<rect x="17" y="8" width="3" height="17" rx="1.2" fill="#f0a848"/>' +
      '<rect x="22" y="14" width="3" height="11" rx="1.2" fill="#7aaeff"/>',

    synth:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#0e1e26" stroke="#48d4ba" stroke-opacity=".55"/>' +
      '<path d="M5 14c2.4-7 4.8-7 7.2 0s4.8 7 7.2 0 4.8-7 7.6 0" fill="none" stroke="#48d4ba" stroke-width="2.2" stroke-linecap="round"/>' +
      '<rect x="6" y="20.5" width="20" height="5" rx="1.5" fill="#1b303d" stroke="#48d4ba" stroke-opacity=".4"/>' +
      '<path d="M10 20.5v5M14 20.5v5M18 20.5v5M22 20.5v5" stroke="#0e1e26" stroke-width="1.2"/>',

    calc:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#171e2b" stroke="#7fb2e8" stroke-opacity=".5"/>' +
      '<rect x="7" y="6" width="18" height="6" rx="1.6" fill="#0b111b" stroke="#48d4ba" stroke-opacity=".55"/>' +
      '<rect x="7" y="14.5" width="4.5" height="4.5" rx="1.2" fill="#2e3b52"/>' +
      '<rect x="13.7" y="14.5" width="4.5" height="4.5" rx="1.2" fill="#2e3b52"/>' +
      '<rect x="20.5" y="14.5" width="4.5" height="4.5" rx="1.2" fill="#f0a848"/>' +
      '<rect x="7" y="21" width="4.5" height="4.5" rx="1.2" fill="#2e3b52"/>' +
      '<rect x="13.7" y="21" width="4.5" height="4.5" rx="1.2" fill="#2e3b52"/>' +
      '<rect x="20.5" y="21" width="4.5" height="4.5" rx="1.2" fill="#48d4ba"/>',

    settings:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#181c24" stroke="#9eb4cf" stroke-opacity=".55"/>' +
      '<circle cx="16" cy="16" r="7.4" fill="none" stroke="#9eb4cf" stroke-width="2.1" stroke-dasharray="3.6 2.2"/>' +
      '<circle cx="16" cy="16" r="4.6" fill="#232a38" stroke="#f0a848" stroke-width="1.5"/>' +
      '<circle cx="16" cy="16" r="1.9" fill="#48d4ba"/>',

    custom:
      '<rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#102220" stroke="#48d4ba" stroke-opacity=".58"/>' +
      '<polygon points="16 5.5 25 10.7 25 21.3 16 26.5 7 21.3 7 10.7" fill="#153230" stroke="#48d4ba" stroke-width="1.4"/>' +
      '<polygon points="17 9.5 11.5 16.5 15.8 16.5 15 22.5 20.5 15.5 16.2 15.5" fill="#f0a848"/>',
  };

  function appIconHtml(appId, size = 24, cls = '') {
    const key = APP_SVGS[appId] ? appId : 'custom';
    return '<svg class="jot-app-ic' + (cls ? ' ' + cls : '') + '" width="' + size + '" height="' + size + '" viewBox="0 0 32 32" aria-hidden="true">' + APP_SVGS[key] + '</svg>';
  }

  function fileIconHtml(name, size = 15) {
    const n = String(name || '').toLowerCase();
    if (n.endsWith('.jots')) return uiIconHtml('zap', size, 'ic-jots');
    if (n.endsWith('.md')) return uiIconHtml('file-md', size, 'ic-md');
    if (n.endsWith('.html') || n.endsWith('.htm')) return uiIconHtml('globe', size, 'ic-html');
    if (n.endsWith('.json') || n.endsWith('.js') || n.endsWith('.css')) return uiIconHtml('file-code', size, 'ic-code');
    return uiIconHtml('file', size, 'ic-txt');
  }

  let brandUid = 0;
  function buildPlasmaLens(width, power, steps) {
    const top = [], bot = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps, s = 1 - t;
      const x = s * s * s * 5.05 + 3 * s * s * t * 9 + 3 * s * t * t * 23 + t * t * t * 26.95;
      const y = s * s * s * 19.5 + 3 * s * s * t * 19.5 + 3 * s * t * t * 12.5 + t * t * t * 12.5;
      const h = (i === 0 || i === steps) ? 0 : width * 0.5 * Math.pow(Math.sin(Math.PI * t), power);
      top.push(x.toFixed(2) + ' ' + (y - h).toFixed(2));
      bot.push(x.toFixed(2) + ' ' + (y + h).toFixed(2));
    }
    return 'M' + top.concat(bot.reverse()).join('L') + 'Z';
  }
  const BRAND_BLADE = buildPlasmaLens(3.1, 2.4, 48);
  const BRAND_CORE = buildPlasmaLens(1.15, 2.6, 36);
  const BRAND_PLATE = 'M5.4 3H12V5.05H6.05L5.05 6.05V25.95L6.05 26.95H12V29H5.4L3 26.6V5.4Z';

  function brandIconInner(p, withTile) {
    const defs =
      '<linearGradient id="' + p + 'm" x1="0" y1="0" x2=".8" y2="1">' +
        '<stop offset="0" stop-color="#edf3f8"/><stop offset=".46" stop-color="#9baebf"/>' +
        '<stop offset=".53" stop-color="#e9f1f7"/><stop offset="1" stop-color="#bcc8d4"/>' +
      '</linearGradient>' +
      '<linearGradient id="' + p + 'g" gradientUnits="userSpaceOnUse" x1="5.05" x2="26.95" y1="16" y2="16" color-interpolation="sRGB">' +
        '<stop offset="0" stop-color="#ffffff"/><stop offset=".16" stop-color="#ecfeff"/>' +
        '<stop offset=".36" stop-color="#5ce8ef"/><stop offset=".5" stop-color="#52f0f7"/>' +
        '<stop offset=".64" stop-color="#5ce8ef"/><stop offset=".84" stop-color="#ecfeff"/><stop offset="1" stop-color="#ffffff"/>' +
      '</linearGradient>' +
      '<linearGradient id="' + p + 'c" gradientUnits="userSpaceOnUse" x1="5.05" x2="26.95" y1="16" y2="16" color-interpolation="sRGB">' +
        '<stop offset="0" stop-color="#ffffff" stop-opacity=".15"/><stop offset=".32" stop-color="#c8fdff" stop-opacity=".55"/>' +
        '<stop offset=".5" stop-color="#ffffff" stop-opacity=".82"/><stop offset=".68" stop-color="#c8fdff" stop-opacity=".55"/>' +
        '<stop offset="1" stop-color="#ffffff" stop-opacity=".15"/>' +
      '</linearGradient>' +
      '<filter id="' + p + 'b1" filterUnits="userSpaceOnUse" x="3.5" y="4" width="25" height="24" color-interpolation-filters="sRGB"><feGaussianBlur stdDeviation="2.6 1.15"/></filter>' +
      '<filter id="' + p + 'b2" filterUnits="userSpaceOnUse" x="4.5" y="5" width="23" height="22" color-interpolation-filters="sRGB"><feGaussianBlur stdDeviation="1.15 .42"/></filter>' +
      '<clipPath id="' + p + 'k"><rect x="4.8" y="4.8" width="22.4" height="22.4"/></clipPath>' +
      '<path id="' + p + 'd" d="' + BRAND_BLADE + '"/>' +
      '<g id="' + p + 'p"><path d="' + BRAND_PLATE + '" fill="url(#' + p + 'm)"/><path d="M5.6 3.35H11.7M3.35 5.6V26.4" fill="none" stroke="#edf3f8" stroke-width=".26" opacity=".62"/></g>';
    const body =
      (withTile ? '<rect x=".5" y=".5" width="31" height="31" rx="6.5" fill="#090f16" stroke="#22303e" stroke-width="1"/>' : '') +
      '<g clip-path="url(#' + p + 'k)">' +
        '<use href="#' + p + 'd" fill="url(#' + p + 'g)" opacity=".54" filter="url(#' + p + 'b1)"/>' +
        '<use href="#' + p + 'd" fill="url(#' + p + 'g)" opacity=".68" filter="url(#' + p + 'b2)"/>' +
        '<use href="#' + p + 'd" fill="url(#' + p + 'g)"/>' +
        '<path d="' + BRAND_CORE + '" fill="url(#' + p + 'c)"/>' +
      '</g>' +
      '<g><use href="#' + p + 'p"/><use href="#' + p + 'p" transform="translate(32 0) scale(-1 1)"/></g>';
    return { defs, body };
  }

  function brandIconHtml(size = 28, withTile = true, cls = 'rail-brand-img') {
    const p = 'jb' + (++brandUid) + '_';
    const { defs, body } = brandIconInner(p, withTile);
    return '<svg class="' + cls + '" width="' + size + '" height="' + size + '" viewBox="0 0 32 32" aria-hidden="true"><defs>' + defs + '</defs>' + body + '</svg>';
  }

  function brandOsLogoHtml(cls = 'set-brand-logo') {
    const p = 'jo' + (++brandUid) + '_';
    const { defs, body } = brandIconInner(p, false);
    const widths = [1.4, 1.25, 1.1, 0.95, 0.8];
    const opacities = [0.94, 0.79, 0.61, 0.40, 0.22];
    const colors = ['#e6fbff', '#c0f4fa', '#8fecf5', '#5ce8ef', '#2ec4d0'];
    let edge = 14.75, slices = '';
    for (let i = 0; i < widths.length; i++) {
      edge -= 0.25 + widths[i];
      slices += '<rect x="' + edge.toFixed(2) + '" y="3" width="' + widths[i] + '" height="2.5" fill="' + colors[i] + '" opacity="' + opacities[i] + '"/>';
    }
    return '<svg class="' + cls + '" viewBox="0 0 218 52" role="img" aria-label="jot OS">' +
      '<defs>' + defs + '<symbol id="' + p + 'mk" viewBox="0 0 32 32">' + body + '</symbol></defs>' +
      '<use href="#' + p + 'mk" x="4" y="4" width="44" height="44"/>' +
      '<g transform="translate(60 5)" color="#edf3f8">' +
        '<g fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="butt" stroke-linejoin="round">' +
          '<path d="M16 12V31.8C16 37.8 13.4 40.2 7.4 40.2H1.4"/>' +
          '<path d="M35.75 13.25 C44.25 13.25 44.25 17.15 44.25 23.0 C44.25 28.85 44.25 32.75 35.75 32.75 C27.25 32.75 27.25 28.85 27.25 23.0 C27.25 17.15 27.25 13.25 35.75 13.25Z"/>' +
          '<path d="M56.5 4V26.4C56.5 31.6 58.2 32.65 62.5 32.65H68.5 M51.0 13.3H68.5"/>' +
        '</g>' +
        '<g><rect x="14.75" y="3" width="2.5" height="2.5" fill="#ffffff"/>' + slices + '</g>' +
        '<g transform="translate(90 0)" fill="none" stroke="currentColor" stroke-width="2.55" stroke-linecap="butt">' +
          '<path d="M11.0 4.5 C20.75 4.5 20.75 10.2 20.75 18.625 C20.75 27.05 20.75 32.75 11.0 32.75 C1.25 32.75 1.25 27.05 1.25 18.625 C1.25 10.2 1.25 4.5 11.0 4.5Z"/>' +
          '<path d="M30.5 29.8 C34.8 33.4 49.0 33.8 49.5 25.4 C50.1 15.8 30.2 21.8 30.2 12.1 C30.2 3.4 44.5 2.9 49.0 6.8"/>' +
        '</g>' +
      '</g>' +
    '</svg>';
  }

  function mountBrandChrome() {
    if (typeof document === 'undefined') return;
    const top = document.getElementById('top-brand-ic');
    if (top) top.innerHTML = brandIconHtml(22, true, 'jot-ic');
    const rail = document.getElementById('rail-brand');
    if (rail) rail.innerHTML = brandIconHtml(34, true, 'rail-brand-img');
    const menu = document.getElementById('menu-brand-ic');
    if (menu) menu.innerHTML = brandIconHtml(17, false, 'jot-ic');
    const fav = document.querySelector('link[rel="icon"]');
    if (fav) {
      const { defs, body } = brandIconInner('jfav_', true);
      const raw = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs>' + defs + '</defs>' + body + '</svg>';
      fav.type = 'image/svg+xml';
      fav.href = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(raw);
    }
  }

  window.jotIcons = { app: appIconHtml, ui: uiIconHtml, file: fileIconHtml, brandIcon: brandIconHtml, brandOsLogo: brandOsLogoHtml, mountBrandChrome };
  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountBrandChrome, { once: true });
    else mountBrandChrome();
  }
})();
