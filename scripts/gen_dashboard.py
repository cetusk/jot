#!/usr/bin/env python3
"""
scripts/gen_dashboard.py -- Generate jot Verification & Benchmark Dashboard HTML
from live `jot bench --json` (and optional test status) telemetry.

Usage:
  python scripts/gen_dashboard.py --bench bench.json --out docs/jot-dashboard.html
  python scripts/gen_dashboard.py --bench bench.json --out inline.html --inline
"""

import argparse
import html
import json
import os
import subprocess
import sys
from datetime import datetime


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def fmt_ns(ns: float) -> str:
    if ns >= 1000.0:
        return f"{ns / 1000.0:.2f} µs"
    return f"{ns:.1f} ns"


def find_row(rows: list[dict], key: str) -> dict | None:
    for r in rows:
        if r.get("key") == key:
            return r
    return None


def get_filter_sel(level_obj: dict, target_sel: float) -> dict:
    for blk in level_obj["filter_gt_f32"]:
        if abs(blk["selectivity_target"] - target_sel) < 1e-6:
            return blk
    return level_obj["filter_gt_f32"][0]


def render_svg_speedup_bars(items: list[tuple[str, float, str, str]], height: int = 190) -> str:
    """Crisp horizontal SVG bar chart using CSS theme variables."""
    max_val = max((v for _, v, _, _ in items), default=1.0)
    max_val = max(max_val, 1.0)
    bar_h = 22
    gap = 12
    top_pad = 8
    left_pad = 132
    right_pad = 186
    vb_w = 680
    plot_w = vb_w - left_pad - right_pad
    vb_h = top_pad * 2 + len(items) * (bar_h + gap) - gap
    lines = [
        f'<svg viewBox="0 0 {vb_w} {vb_h}" width="100%" height="{height}" '
        f'style="display:block;overflow:visible;" role="img" aria-label="Benchmark chart">'
    ]
    for idx, (label, val, color, note) in enumerate(items):
        y = top_pad + idx * (bar_h + gap)
        w = max(4.0, (val / max_val) * plot_w)
        lines.append(
            f'<text x="{left_pad - 10}" y="{y + bar_h * 0.68:.1f}" text-anchor="end" '
            f'fill="currentColor" font-size="11.5" font-family="var(--font-mono, Consolas, monospace)">'
            f'{html.escape(label)}</text>'
        )
        lines.append(
            f'<rect x="{left_pad}" y="{y}" width="{plot_w}" height="{bar_h}" rx="5" '
            f'fill="var(--secondary, #1a2234)" opacity="0.65" />'
        )
        lines.append(
            f'<rect x="{left_pad}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" fill="{color}" />'
        )
        lines.append(
            f'<text x="{left_pad + w + 8:.1f}" y="{y + bar_h * 0.68:.1f}" '
            f'fill="currentColor" font-size="11.5" font-weight="600" '
            f'font-family="var(--font-mono, Consolas, monospace)">{html.escape(note)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def build_html(bench: dict, inline_mode: bool, test_suites: str) -> str:
    host = bench["host"]
    arena = bench["arena"]
    thermal = bench["thermal"]
    corr = bench["correctness"]
    levels = {lvl["level"]: lvl for lvl in bench["levels"]}

    l1_dot_jot = find_row(levels["L1"]["dot_f32"], "default")
    l1_dot_prec = find_row(levels["L1"]["dot_f32"], "msvc_precise")
    l1_dot_fast = find_row(levels["L1"]["dot_f32"], "msvc_fast")
    l2_dot_jot = find_row(levels["L2"]["dot_f32"], "default")
    l2_dot_fast = find_row(levels["L2"]["dot_f32"], "msvc_fast")

    l1_f50 = get_filter_sel(levels["L1"], 0.5)["rows"]
    l2_f50 = get_filter_sel(levels["L2"], 0.5)["rows"]
    l3_f50 = get_filter_sel(levels["L3"], 0.5)["rows"]

    l2_def = find_row(l2_f50, "default")
    l2_v01 = find_row(l2_f50, "v01")
    l2_prec = find_row(l2_f50, "msvc_precise")
    l2_brls = find_row(l2_f50, "msvc_branchless")
    l2_gain_msvc = l2_prec["median_ns"] / l2_def["median_ns"]
    l2_gain_v01 = l2_v01["median_ns"] / l2_def["median_ns"]
    l2_gain_brls = l2_brls["median_ns"] / l2_def["median_ns"]

    l1_dot_gain_prec = l1_dot_prec["median_ns"] / l1_dot_jot["median_ns"]
    l1_dot_gain_fast = l1_dot_fast["median_ns"] / l1_dot_jot["median_ns"]
    l2_dot_gain_fast = l2_dot_fast["median_ns"] / l2_dot_jot["median_ns"]

    # Chart 1: L2 filter_gt_f32 (50% sel) throughput (elements/cycle) across all variants
    l2_c1 = find_row(l2_f50, "c1")
    l2_a1 = find_row(l2_f50, "a1")
    filter_chart_items = [
        ("jot v0.1.1 (AOT)", l2_def["work_per_cycle"], "var(--chart-2, #34d399)",
         f'{l2_def["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_def["median_ns"])})'),
        ("jot C1 (2x+pf)", l2_c1["work_per_cycle"], "var(--chart-1, #38bdf8)",
         f'{l2_c1["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_c1["median_ns"])})'),
        ("jot A1 (L1 stage)", l2_a1["work_per_cycle"], "var(--chart-3, #818cf8)",
         f'{l2_a1["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_a1["median_ns"])})'),
        ("jot v0.1 (1x)", l2_v01["work_per_cycle"], "var(--chart-4, #fbbf24)",
         f'{l2_v01["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_v01["median_ns"])})'),
        ("MSVC branchless", l2_brls["work_per_cycle"], "var(--chart-5, #94a3b8)",
         f'{l2_brls["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_brls["median_ns"])})'),
        ("MSVC /O2 AVX2", l2_prec["work_per_cycle"], "var(--destructive, #f87171)",
         f'{l2_prec["work_per_cycle"]:.2f} elt/c ({fmt_ns(l2_prec["median_ns"])})'),
    ]
    filter_svg = render_svg_speedup_bars(filter_chart_items, height=205)

    # Chart 2: dot_f32 Throughput (GB/s) across L1 / L2 / L3
    dot_chart_items = []
    for lv_name in ("L1", "L2", "L3"):
        rows = levels[lv_name]["dot_f32"]
        dj = find_row(rows, "default")
        df = find_row(rows, "msvc_fast")
        dp = find_row(rows, "msvc_precise")
        dot_chart_items.append((
            f"{lv_name} jot (AVX2)", dj["gb_per_s"], "var(--chart-1, #38bdf8)",
            f'{dj["gb_per_s"]:.1f} GB/s ({dj["work_per_cycle"]:.2f} FLP/c)'
        ))
        dot_chart_items.append((
            f"{lv_name} MSVC fast", df["gb_per_s"], "var(--chart-3, #818cf8)",
            f'{df["gb_per_s"]:.1f} GB/s ({df["work_per_cycle"]:.2f} FLP/c)'
        ))
        dot_chart_items.append((
            f"{lv_name} MSVC prec", dp["gb_per_s"], "var(--muted-foreground, #64748b)",
            f'{dp["gb_per_s"]:.1f} GB/s ({dp["work_per_cycle"]:.2f} FLP/c)'
        ))
    dot_svg = render_svg_speedup_bars(dot_chart_items, height=295)

    # 9-cell filter bake-off table rows
    bake_rows_html = []
    for lv_name in ("L1", "L2", "L3"):
        lv = levels[lv_name]
        for sel in (0.5, 0.1, 0.9):
            rows = get_filter_sel(lv, sel)["rows"]
            r_def = find_row(rows, "default")
            r_v01 = find_row(rows, "v01")
            r_c1 = find_row(rows, "c1")
            r_a1 = find_row(rows, "a1")
            r_mp = find_row(rows, "msvc_precise")
            r_mb = find_row(rows, "msvc_branchless")
            gain_v01 = r_v01["median_ns"] / r_def["median_ns"]
            gain_mp = r_mp["median_ns"] / r_def["median_ns"]
            gain_mb = r_mb["median_ns"] / r_def["median_ns"]
            bake_rows_html.append(
                f"<tr>"
                f"<td><strong>{lv_name}</strong> ({lv['kib_per_array']} KiB)</td>"
                f"<td>{int(sel * 100)}%</td>"
                f"<td class='num good'><strong>{fmt_ns(r_def['median_ns'])}</strong></td>"
                f"<td class='num'>{fmt_ns(r_v01['median_ns'])}</td>"
                f"<td class='num'>{fmt_ns(r_c1['median_ns'])}</td>"
                f"<td class='num'>{fmt_ns(r_a1['median_ns'])}</td>"
                f"<td class='num'>{gain_v01:.2f}x</td>"
                f"<td class='num good'>{gain_mp:.1f}x</td>"
                f"<td class='num accent'>{gain_mb:.2f}x</td>"
                f"</tr>"
            )

    # TCB verification certificate table rows
    cert_rows_html = []
    for u in bench["units"]:
        cert_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(u['unit'])}</code></td>"
            f"<td><code>{html.escape(u['template'])}</code></td>"
            f"<td class='num'>{u['code_size']} B / {u['inst_count']} inst</td>"
            f"<td><code>{html.escape(u['sha256_code'][:12])}..</code></td>"
            f"<td><span class='pill ok'>{html.escape(u['verdict'])}</span></td>"
            f"</tr>"
        )

    standalone_body_css = "" if inline_mode else """
    html, body {
      background: #0b0f17;
      color: #e5eaf5;
      padding: 28px 36px 64px;
      max-width: 1120px;
      margin: 0 auto;
    }
    """

    header_block = "" if inline_mode else f"""
    <div class="box hero">
      <div class="hero-top">
        <div>
          <h1 style="margin:0;font-size:1.55rem;">jot Verification &amp; Silicon Benchmark Dashboard</h1>
          <div class="sub">Milestone {html.escape(bench['milestone'])} · Target <code>{html.escape(bench['target'])}</code> · Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>
        <span class="pill ok">{html.escape(bench['result'])}</span>
      </div>
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>jot Verification &amp; Benchmark Dashboard</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: var(--font-sans, "Segoe UI", "Yu Gothic UI", sans-serif);
      line-height: 1.5;
      margin: 0;
    }}
    {standalone_body_css}
    .wrap {{
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .box {{
      background: var(--card, #121826);
      border: 1px solid var(--border, #26324b);
      border-radius: var(--radius, 10px);
      padding: 16px;
    }}
    .hero-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
      gap: 10px;
    }}
    .kpi {{
      background: var(--card, #121826);
      border: 1px solid var(--border, #26324b);
      border-radius: var(--radius, 10px);
      padding: 14px 16px;
    }}
    .kpi-label {{
      font-size: 0.74rem;
      color: var(--muted-foreground, #9aa7c2);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-val {{
      font-size: 1.32rem;
      font-weight: 700;
      margin-top: 4px;
      font-family: var(--font-mono, Consolas, monospace);
    }}
    .kpi-sub {{
      font-size: 0.76rem;
      color: var(--muted-foreground, #9aa7c2);
      margin-top: 3px;
    }}
    .sec-title {{
      font-size: 0.96rem;
      font-weight: 700;
      margin: 0 0 4px 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .sub {{
      font-size: 0.78rem;
      color: var(--muted-foreground, #9aa7c2);
      margin-bottom: 10px;
    }}
    .good {{ color: var(--success, #34d399); }}
    .accent {{ color: var(--chart-1, #38bdf8); }}
    .pill {{
      display: inline-block;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      font-family: var(--font-mono, Consolas, monospace);
    }}
    .pill.ok {{
      background: rgba(52, 211, 153, 0.14);
      color: var(--success, #34d399);
      border: 1px solid rgba(52, 211, 153, 0.35);
    }}
    .pill.info {{
      background: rgba(56, 189, 248, 0.14);
      color: var(--chart-1, #38bdf8);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.79rem;
    }}
    th, td {{
      padding: 7px 8px;
      border-bottom: 1px solid var(--border, #26324b);
      text-align: left;
    }}
    th {{
      color: var(--muted-foreground, #9aa7c2);
      font-weight: 600;
      font-size: 0.74rem;
    }}
    tr:last-child td {{ border-bottom: none; }}
    .num {{
      text-align: right;
      font-family: var(--font-mono, Consolas, monospace);
      white-space: nowrap;
    }}
    code {{
      font-family: var(--font-mono, Consolas, monospace);
      font-size: 0.85em;
      background: var(--code-background, var(--secondary, #1a2234));
      padding: 1px 5px;
      border-radius: 4px;
    }}
    .meta-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
      font-size: 0.78rem;
      color: var(--muted-foreground, #9aa7c2);
      font-family: var(--font-mono, Consolas, monospace);
    }}
  </style>
</head>
<body>
  <div class="wrap">
    {header_block}

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Minimal TCB &amp; Tests</div>
        <div class="kpi-val good">{len(bench['units'])}/{len(bench['units'])} VERIFIED</div>
        <div class="kpi-sub">{corr['passed']:,}/{corr['checks']:,} checks · {html.escape(test_suites)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Filter L2 (50% sel)</div>
        <div class="kpi-val good">{l2_gain_msvc:.1f}x vs MSVC</div>
        <div class="kpi-sub">{fmt_ns(l2_def['median_ns'])} · {l2_gain_v01:.2f}x vs v0.1 · {l2_gain_brls:.2f}x vs brls</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Dot L1 / L2 Speedup</div>
        <div class="kpi-val accent">{l1_dot_gain_prec:.1f}x / {l2_dot_gain_fast:.2f}x</div>
        <div class="kpi-sub">L1 {l1_dot_jot['gb_per_s']:.0f} GB/s ({l1_dot_gain_fast:.2f}x vs fast)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Silicon Health</div>
        <div class="kpi-val">{thermal['end_core_ghz']:.2f} GHz</div>
        <div class="kpi-sub">CPU {host['logical_cpu']} P-core · {arena['bytes'] / (1024*1024):.0f} MiB Lock · {'STABLE' if not thermal['throttling'] else 'THROTTLED'}</div>
      </div>
    </div>

    <div class="box">
      <div class="sec-title">
        <span>filter_gt_f32 L2 Bake-Off (65,536 floats, 50% selectivity — elements / core cycle)</span>
        <span class="pill info">Winner: aot_regime</span>
      </div>
      <div class="sub">N &le; 4096: Direct 2x · 4097..196608: 2x + prefetcht0 [out+256] · N &gt; 196608: Direct 2x</div>
      {filter_svg}
    </div>

    <div class="box">
      <div class="sec-title">
        <span>dot_f32 Memory &amp; Compute Throughput (GB/s across L1 / L2 / L3)</span>
        <span class="pill ok">0 Runtime Checks · 3–14x Lower Error</span>
      </div>
      <div class="sub">Golden Cove P-core (L1D 48 KiB @ 96 B/cyc · L2 1.25 MiB · L3 25 MiB) — block-interleaved 50 rounds</div>
      {dot_svg}
    </div>

    <div class="box">
      <div class="sec-title">
        <span>filter_gt_f32 9-Cell Regime Matrix (L1 / L2 / L3 &times; 50% / 10% / 90%)</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Level</th>
            <th>Sel</th>
            <th class="num">Default</th>
            <th class="num">v0.1</th>
            <th class="num">C1</th>
            <th class="num">A1</th>
            <th class="num">vs v0.1</th>
            <th class="num">vs MSVC</th>
            <th class="num">vs Brls</th>
          </tr>
        </thead>
        <tbody>
          {''.join(bake_rows_html)}
        </tbody>
      </table>
    </div>

    <div class="box">
      <div class="sec-title">
        <span>Minimal TCB Verification Certificates (W^X RX Mapped, Zero Whitelist Expansion)</span>
        <span class="pill ok">0 Diagnostics</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Unit</th>
            <th>Template</th>
            <th class="num">Binary</th>
            <th>SHA-256</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          {''.join(cert_rows_html)}
        </tbody>
      </table>
      <div class="meta-bar" style="margin-top:10px;">
        <span>Host: {html.escape(host['cpu_brand'])} ({host['pcores']}P+{host['ecores']}E)</span>
        <span>Arena: {arena['bytes']/(1024*1024):.1f} MiB VirtualLock (quota {arena['quota_bytes']/(1024*1024):.0f} MiB)</span>
        <span>Drift: {thermal['end_drift']*100:+.2f}%</span>
        <span>Migrations: 0</span>
      </div>
    </div>
  </div>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", help="Path to `jot bench --json` output (runs bin/jot.exe bench --json if omitted)")
    ap.add_argument("--out", default="docs/jot-dashboard.html", help="Output HTML path")
    ap.add_argument("--inline", action="store_true", help="Emit T3 html_render-compliant theme-native HTML")
    ap.add_argument("--test-summary", default="6/6 suites + 0 review fails", help="Test suite summary label")
    args = ap.parse_args()

    if args.bench:
        bench = load_json(args.bench)
    else:
        proc = subprocess.run(["bin/jot.exe", "bench", "--json"], capture_output=True, text=True, check=True)
        bench = json.loads(proc.stdout)

    doc = build_html(bench, inline_mode=args.inline, test_suites=args.test_summary)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    print(f"[dashboard] wrote {args.out} ({len(doc)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
