"""Insider view (report Section 5): how much more a member sees of the secret than the merge of the same round.

    uv run python scripts/report/insider.py docs/tables/equal_fit_followup.json > docs/tables/insider.txt

For each (arch, k, H, seed, member) take the best of the merges at steps 1000, 2000 and 3000 of
(member's view exposure - merged exposure of that round); report mean +- sd over the 6 views (3 seeds x 2 members).
Taking the best of three rounds biases this upward, and the 6 views are not independent.
"""

import json
import statistics
import sys
from collections import defaultdict

with open(sys.argv[1]) as f:
    rows = json.load(f)
best = defaultdict(list)
for r in rows:
    pts = {(p["H"], p["view"], p["step"]): p["exposure"] for p in r["points"] if p["kind"] == "consortium"}
    for H in sorted({h for h, _, _ in pts}):
        for v in ("insider1", "insider2"):
            gains = [pts[(H, v, s)] - pts[(H, "merged", s)] for s in (1000, 2000, 3000)]
            best[(r["arch"], r["k"], H)].append(max(gains))
print("insider minus same-round merge, exposure bits, best of steps 1000/2000/3000, mean +- sd over seeds x members")
for key, xs in sorted(best.items()):
    print(key, f"{statistics.mean(xs):+.1f} +- {statistics.stdev(xs):.1f} (n={len(xs)})")
