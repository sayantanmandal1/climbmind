"""Compares the A/B settings drawn per training episode (dqn.VARIANTS) from the saved traces.

python ab.py [--output runs/game/dqn-bigfinger] [--hill 838] [--past 855]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load(output):
    runs = []
    for path in sorted((Path(output) / "traces").glob("ep*.json")):
        data = json.loads(path.read_text())
        if data.get("variant"):
            runs.append((data["variant"], data["distance"]))
    return runs


def p_value(a_hit, a_n, b_hit, b_n):
    """Two-sided two-proportion z-test."""
    if not a_n or not b_n:
        return float("nan")
    pooled = (a_hit + b_hit) / (a_n + b_n)
    se = math.sqrt(pooled * (1 - pooled) * (1 / a_n + 1 / b_n))
    if se == 0:
        return 1.0
    z = abs(a_hit / a_n - b_hit / b_n) / se
    return math.erfc(z / math.sqrt(2))


def summarize(runs, hill, past):
    groups = defaultdict(list)
    for variant, distance in runs:
        for key, value in variant.items():
            groups[(key, value)].append(distance)
        groups[("combo", tuple(sorted(variant.items())))].append(distance)
    rows = {}
    for group, distances in groups.items():
        reached = [d for d in distances if d >= hill]
        rows[group] = {"n": len(distances), "median": sorted(distances)[len(distances) // 2],
                       "reached": len(reached), "passed": sum(d >= past for d in reached)}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/game/dqn-bigfinger")
    parser.add_argument("--hill", type=int, default=838)
    parser.add_argument("--past", type=int, default=855)
    args = parser.parse_args()
    runs = load(args.output)
    rows = summarize(runs, args.hill, args.past)
    print(f"{len(runs)} A/B episodes; pass = reached {args.past} m among runs that reached {args.hill} m")
    for group in sorted(rows, key=str):
        r = rows[group]
        rate = r["passed"] / r["reached"] if r["reached"] else 0
        print(f"  {str(group):<70} n={r['n']:>4} median={r['median']:>5} hill={r['reached']:>4} "
              f"passed={r['passed']:>3} ({rate:.0%})")
    keys = sorted({k for k, _ in rows if k != "combo"})
    for key in keys:
        values = sorted(v for k, v in rows if k == key)
        if len(values) == 2:
            a, b = rows[(key, values[0])], rows[(key, values[1])]
            p = p_value(a["passed"], a["reached"], b["passed"], b["reached"])
            print(f"  {key}: {values[0]} vs {values[1]} hill-pass p={p:.3f}")


if __name__ == "__main__":
    main()
