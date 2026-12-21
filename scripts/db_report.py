"""Static HTML dashboard generated only from PostgreSQL queries (views v_yield_by_lot, v_defect_pareto,
v_tool_health). Usage: DATABASE_URL=... python scripts/db_report.py [output.html]"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from waferdmaic import db, paths

CSS = """
body{font-family:system-ui,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1d2430;max-width:1100px}
h1{font-size:20px} h2{font-size:16px;margin-top:28px;border-bottom:1px solid #ccd;padding-bottom:4px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0} td,th{padding:3px 9px;border-bottom:1px solid #e3e6ee;text-align:right}
th{background:#f3f5f9} td:first-child,th:first-child{text-align:left}
.bar{display:inline-block;height:10px;background:#4a78c2;vertical-align:middle}
.tiles{display:flex;gap:14px;flex-wrap:wrap}.tile{border:1px solid #ccd;border-radius:6px;padding:10px 14px;min-width:150px}
.tile b{display:block;font-size:20px}.note{color:#5b6475;font-size:12px}
"""


def table(df, fmt=None, bar=None):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            s = fmt[c].format(v) if c in fmt and v is not None else html.escape(str(v))
            if bar and c == bar[0]:
                s += f' <span class="bar" style="width:{max(0.0, float(v)) / bar[1] * 120:.0f}px"></span>'
            cells.append(f"<td>{s}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def build(conn, min_lot_wafers: int = 20) -> str:
    tot = db.query(conn, """SELECT count(*) AS wafers, count(DISTINCT lot_id) AS lots, sum(die_count) AS dies,
                                   1 - sum(fail_count)::float / sum(die_count) AS die_yield FROM wafer""").iloc[0]
    prod = db.query(conn, """SELECT die_count, count(*) AS lots, sum(wafers) AS wafers, avg(die_yield) AS mean_lot_yield,
                                    percentile_cont(0.5) WITHIN GROUP (ORDER BY defect_density_cm2) AS median_d_cm2
                             FROM v_yield_by_lot GROUP BY die_count ORDER BY wafers DESC LIMIT 8""")
    top_product = int(prod.iloc[0]["die_count"])
    worst = db.query(conn, """SELECT lot_name, wafers, die_yield, defect_density_cm2 FROM v_yield_by_lot
                              WHERE die_count = %s AND wafers >= %s ORDER BY die_yield ASC LIMIT 12""", (top_product, min_lot_wafers))
    pareto = db.query(conn, "SELECT recipe, predicted_class, wafers, pct, cum_pct FROM v_defect_pareto ORDER BY recipe, pareto_rank, predicted_class")
    tools = db.query(conn, """SELECT tool_id, availability, performance, quality, oee, n_unscheduled_downs, mtbf_h, mttr_h, synthetic
                             FROM v_tool_health ORDER BY oee""")
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Wafer yield and inspection dashboard</title><style>{CSS}</style></head><body>",
             "<h1>Wafer yield and inspection dashboard</h1>",
             "<p class='note'>Every number on this page is read from PostgreSQL views. Wafer data: real wafer maps from the public "
             "WM-811K dataset (die area is an assumption, see README). Tool data: SYNTHETIC event logs from a seeded generator.</p>",
             "<div class='tiles'>",
             f"<div class='tile'>wafers<b>{int(tot['wafers']):,}</b></div>",
             f"<div class='tile'>lots<b>{int(tot['lots']):,}</b></div>",
             f"<div class='tile'>dies<b>{int(tot['dies']):,}</b></div>",
             f"<div class='tile'>pooled die yield<b>{tot['die_yield']:.2%}</b></div></div>",
             "<h2>Largest products (dies per wafer) - v_yield_by_lot</h2>",
             table(prod, {"mean_lot_yield": "{:.3f}", "median_d_cm2": "{:.3f}"}),
             f"<h2>Lowest-yield lots (at least {min_lot_wafers} wafers) of product {top_product} - v_yield_by_lot</h2>",
             table(worst, {"die_yield": "{:.3f}", "defect_density_cm2": "{:.3f}"}, bar=("defect_density_cm2", float(worst["defect_density_cm2"].max() or 1))),
             "<h2>Defect-class Pareto on the test split, per inspection recipe - v_defect_pareto</h2>"]
    for rec, g in pareto.groupby("recipe"):
        parts.append(f"<p><b>{html.escape(rec)}</b></p>")
        parts.append(table(g.drop(columns="recipe"), {"pct": "{:.1f}", "cum_pct": "{:.1f}"}, bar=("pct", 100.0)))
    parts += ["<h2>Tool health (SYNTHETIC event logs) - v_tool_health</h2>",
              table(tools, {k: "{:.3f}" for k in ("availability", "performance", "quality", "oee")} | {"mtbf_h": "{:.1f}", "mttr_h": "{:.1f}"},
                    bar=("oee", 1.0)),
              "</body></html>"]
    return "\n".join(parts)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RESULTS / "dashboard.html"
    with db.connect() as conn:
        out.write_text(build(conn))
    print("wrote", out.name)


if __name__ == "__main__":
    main()
