"""README hero: the measured update sizes from site/data.js, as light and dark PNGs (same data as the page hero).

uv run --group plots python scripts/site/make_hero.py site/data.js docs/figures
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
with open(src) as f:
    txt = f.read()
D = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
R, K, s0 = D["saw"]["reset"], D["saw"]["keep"], D["saw"]["step0"]
x = range(s0, s0 + len(R))
for name, bg, ink, grid, red, grey in (
    ("light", "#ffffff", "#141414", "#e7e7e7", "#c4402f", "#8c8c8c"),
    ("dark", "#0d1117", "#ececea", "#2a2a29", "#e0644f", "#8b8b88"),
):
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.6), facecolor=bg)
    ax.set_facecolor(bg)
    for m in x:
        if (m - 1) % 10 == 0:
            ax.axvline(m, color=grid, lw=0.8, zorder=0)
    ax.plot(x, K, color=grey, lw=1.8)
    ax.plot(x, R, color=red, lw=2.0)
    ax.text(x[-1] + 1, R[-1] + 0.25, "Adam restarts\nafter each merge", color=red, fontsize=10, va="bottom")
    ax.text(x[-1] + 1, K[-1] - 0.1, "Adam state kept", color=grey, fontsize=10, va="top")
    ax.set_ylim(0, 2.3)
    ax.set_xlim(s0, x[-1] + 14)
    ax.set_yticks([])
    ax.set_xticks([m for m in x if (m - 1) % 10 == 0])
    ax.tick_params(colors=ink, length=0, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(
        "training step (a merge every 10 steps)  ·  size of every weight update, measured", color=ink, fontsize=9
    )
    fig.tight_layout()
    fig.savefig(f"{out}/hero_{name}.png", dpi=200, facecolor=bg)
    plt.close(fig)
print("wrote", out)
