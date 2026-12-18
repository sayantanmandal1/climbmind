"""Supervision report: learning trend, where runs end (recurring mistakes), exams."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/game/train")
rows = list(csv.DictReader((out / "episodes.csv").open(encoding="utf-8")))
since = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for lo in range(0, len(rows), 20):
    block = rows[lo:lo + 20]
    d = [int(r["distance_m"]) for r in block]
    ends = Counter(r["end"] for r in block)
    print(f"ep {block[0]['episode']:>5}-{block[-1]['episode']:<5} mean {mean(d):6.0f}  median {median(d):6.0f}  "
          f"max {max(d):6}  {dict(ends)}")
recent = [r for r in rows if int(r["episode"]) > since][-40:]
spots = Counter(int(r["distance_m"]) // 10 * 10 for r in recent if r["end"] != "time limit")
print("recent failure spots (m: count):", dict(sorted(spots.items(), key=lambda kv: -kv[1])[:8]))
exams = out / "exams.csv"
if exams.exists():
    for r in csv.DictReader(exams.open(encoding="utf-8")):
        print(f"EXAM ep {r['episode']:>5}: median {r['median_m']:>6}  runs {r['distances']:<20} {r['ends']}")
