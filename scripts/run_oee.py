"""Tool performance on SYNTHETIC event logs (seeded generator in waferdmaic/oee.py).

Writes data/synthetic/tool_events.csv (committed, regenerated identically from the seed) and
results/oee.json. None of these numbers describe real equipment.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import oee, paths  # noqa: E402

SEED = 20261221
DAYS = 28


def main():
    ev = oee.generate(days=DAYS, seed=SEED)
    out_csv = paths.REPO / "data" / "synthetic" / "tool_events.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out_csv, index=False)
    t = oee.oee(ev)
    paths.write_json("oee.json", {
        "SYNTHETIC": True,
        "note": "synthetic tool event logs from a seeded generator; not real equipment data",
        "seed": SEED,
        "days": DAYS,
        "n_events": int(len(ev)),
        "tools": t.to_dict(orient="records"),
        "fleet": {
            "oee_mean": float(t["oee"].mean()),
            "worst_tool": t.loc[t["oee"].idxmin(), "tool_id"],
            "worst_oee": float(t["oee"].min()),
            "best_tool": t.loc[t["oee"].idxmax(), "tool_id"],
            "best_oee": float(t["oee"].max()),
        },
    })
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(t))
    for k, (col, lbl) in enumerate((("availability", "availability"), ("performance", "performance"), ("quality", "quality"), ("oee", "OEE"))):
        ax.bar(x + (k - 1.5) * 0.2, t[col], width=0.2, label=lbl)
    ax.set_xticks(x, t["tool_id"])
    ax.set_ylim(0, 1.05)
    ax.set_title("SYNTHETIC tool event logs: OEE components per tool (seeded generator)", fontsize=9)
    ax.legend(fontsize=8, ncol=4, loc="lower center")
    fig.tight_layout()
    fig.savefig(paths.figure("oee_synthetic.png"), dpi=120)
    plt.close(fig)
    print(t[["tool_id", "availability", "performance", "quality", "oee", "mtbf_h", "mttr_h"]].round(3))


if __name__ == "__main__":
    main()
