"""README hero in the page's loom style, light and dark PNGs, from site/data.js.

Thread width is each party's measured weight-update size (transformer, seed 0, Adam restarted after each merge, steps
1991-2060); the threads meeting at every merge is a drawing of the averaging.

uv run --group plots python scripts/site/make_hero.py site/data.js docs/figures
"""

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

src, out = sys.argv[1], sys.argv[2]
with open(src) as f:
    txt = f.read()
D = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
T, s0 = D["threads"], D["saw"]["step0"]
N, mx = len(T[0]), max(max(u) for u in T)
names = ("Python", "Books", "Court opinions")
for theme, bg, ink, cols in (
    ("light", "#f3eee4", "#2a2723", ("#b8432f", "#34507a", "#5f7f5d")),
    ("dark", "#17161a", "#ece6da", ("#e07a5f", "#7d9ccf", "#93b591")),
):
    fig, ax = plt.subplots(figsize=(9, 2.4), facecolor=bg)
    ax.set_facecolor(bg)
    ts = [k / 8 for k in range(8 * (N - 1) + 1)]
    for p, u in enumerate(T):
        base = (1 - p) * 1.0

        def lane(t, base=base):
            pos = ((s0 + t - 0.5) % 10) / 10  # 0 at a merge (between steps), in [0, 1)
            return base * math.sin(math.pi * pos) ** 0.5

        def wid(t, u=u):
            i = min(N - 2, int(t))
            f = t - i
            return 1.2 + 7 * (u[i] * (1 - f) + u[i + 1] * f) / mx

        pts = [(t, lane(t)) for t in ts]
        segs = [[pts[k], pts[k + 1]] for k in range(len(pts) - 1)]
        ax.add_collection(LineCollection(segs, linewidths=[wid(t) for t in ts[:-1]], colors=cols[p], capstyle="round"))
        ax.text(-1.2, base, names[p], color=cols[p], ha="right", va="center", fontsize=9, family="monospace")
    for i in range(1, N):
        if (s0 + i - 1) % 10 == 0:
            ax.plot(i - 0.5, 0, "o", color=ink, ms=5)
    ax.set_xlim(-12, N)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{out}/hero_{theme}.png", dpi=200, facecolor=bg)
    plt.close(fig)
print("wrote", out)
