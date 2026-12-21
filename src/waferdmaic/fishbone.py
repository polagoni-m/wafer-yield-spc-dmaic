"""Draw an Ishikawa (fishbone) diagram with matplotlib."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw(effect: str, causes: dict[str, list[str]], path, title: str = ""):
    cats = list(causes)
    top, bottom = cats[: (len(cats) + 1) // 2], cats[(len(cats) + 1) // 2 :]
    fig, ax = plt.subplots(figsize=(15, 7.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(-5, 5)
    ax.axis("off")
    ax.annotate("", xy=(13.0, 0), xytext=(0.5, 0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="k"))
    ax.text(13.1, 0, effect, va="center", ha="left", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round", fc="#f2f2f2", ec="k"))
    for row, sign in ((top, 1), (bottom, -1)):
        for i, cat in enumerate(row):
            x0 = 2.0 + i * 3.8
            ax.plot([x0, x0 + 2.2], [sign * 4.0, 0], color="C0", lw=1.8)
            ax.text(x0, sign * 4.35, cat, ha="center", va="center", fontsize=10, fontweight="bold", color="C0")
            for j, c in enumerate(causes[cat]):
                y = sign * (3.4 - j * 0.62)
                xb = x0 + 2.2 * (1 - abs(y) / 4.0)
                ax.plot([xb - 1.4, xb], [y, y], color="grey", lw=0.8)
                ax.text(xb - 1.45, y, c, ha="right", va="center", fontsize=7.5)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
