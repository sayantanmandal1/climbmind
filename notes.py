"""Course notes: learned safe approach speeds for the track's recurring death spots.

A human who keeps crashing on the same hill remembers "take that crest slowly". This does the same from
data, with no hand-set numbers per hill. For every current death spot W, and every candidate approach
window (10 m wide, 10-50 m before W) and speed threshold, it compares how often runs that were slow vs
fast in that window got past W (two-proportion z-test). The strongest split becomes a cap only if it is
clearly significant (z >= MIN_Z, which allows for the ~100 splits tried per spot) and worth having
(at least MIN_GAIN more survival). Notes are rebuilt from the latest runs at every trainer start, so caps
appear, move and disappear as the agent improves and new spots show up.

Big Finger, Dec 25 (800 runs): at <= 6 m/s over 790-800 m, 98% got past the 800 m crest vs 76% faster
(z 6.0); over 890-900 m, <= 14 m/s passed 900 m 92% vs 59% (z 4.5). No other spot showed an effect.
"""
import json
import math
from pathlib import Path

PROFILE_BIN = 5         # metres per speed sample
RECENT = 800            # runs used for the notes
WINDOW = 10             # metres per approach window
LEADS = range(10, 55, 5)  # approach windows start this many metres before the spot
THRESHOLDS = range(4, 26, 2)  # m/s
MIN_SIDE = 20           # runs needed on each side of a split
MIN_Z, MIN_GAIN = 3.5, .15
LEAD_IN = 10            # also enforce the cap this many metres before its window
PASS_AFTER = 20         # a run "got past" W if it ended beyond W+20 m
FAILURES = ("crash", "stuck")
CACHE = "notes_cache.json"


def profile(trace):
    """Mean speed per PROFILE_BIN metres; None where the run has no samples."""
    sums, counts = {}, {}
    for row in trace:
        b = int(row[1]) // PROFILE_BIN
        sums[b] = sums.get(b, 0.0) + row[4]
        counts[b] = counts.get(b, 0) + 1
    top = max(counts, default=-1)
    return [round(sums[b] / counts[b], 2) if b in counts else None for b in range(top + 1)]


def load_runs(output):
    """Compact (distance, end, profile) for the latest traced runs, cached so each trace is read once."""
    output = Path(output)
    cache_path = output / CACHE
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    changed = False
    for path in sorted((output / "traces").glob("ep*.json"))[-RECENT:]:
        if path.stem in cache:
            continue
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        cache[path.stem] = [d["distance"], d["end"], profile(d["trace"])]
        changed = True
    keys = sorted(cache)[-RECENT:]
    cache = {k: cache[k] for k in keys}
    if changed:
        cache_path.write_text(json.dumps(cache))
    return [cache[k] for k in keys]


def approach_speed(prof, start, end):
    vals = [v for v in prof[start // PROFILE_BIN:end // PROFILE_BIN] if v is not None]
    return sum(vals) / len(vals) if len(vals) >= 2 else None


def best_split(samples):
    """samples: (speed, passed). Returns (z, threshold, slow pass rate, fast pass rate) or None."""
    best = None
    for th in THRESHOLDS:
        slow = [p for v, p in samples if v <= th]
        fast = [p for v, p in samples if v > th]
        if len(slow) < MIN_SIDE or len(fast) < MIN_SIDE:
            continue
        p1, p2 = sum(slow) / len(slow), sum(fast) / len(fast)
        pooled = (sum(slow) + sum(fast)) / len(samples)
        if pooled in (0, 1):
            continue
        z = (p1 - p2) / math.sqrt(pooled * (1 - pooled) * (1 / len(slow) + 1 / len(fast)))
        if best is None or z > best[0]:
            best = (z, th, p1, p2)
    return best


def speed_caps(runs, spots):
    """runs: (distance, end, profile). Returns {spot: (window start m, window end m, cap m/s)}."""
    caps = {}
    for wall in spots:
        best = None
        for lead in LEADS:
            start, end = wall - lead, wall - lead + WINDOW
            samples = []
            for distance, ending, prof in runs:
                if distance < end:
                    continue
                passed = distance >= wall + PASS_AFTER
                if not passed and ending not in FAILURES:
                    continue
                v = approach_speed(prof, start, end)
                if v is not None:
                    samples.append((v, passed))
            split = best_split(samples)
            if split is not None and (best is None or split[0] > best[0]):
                best = (*split, start, end)
        if best is not None and best[0] >= MIN_Z and best[2] - best[3] >= MIN_GAIN:
            caps[wall] = (best[4], best[5], best[1])
    return caps


def govern(action, f, position, caps):
    """Inside a capped approach window: over the cap no gas, well over it brake."""
    for start, end, cap in caps.values():
        if start - LEAD_IN <= position <= end:
            if f["speed"] > cap + 4:
                return -1
            if f["speed"] > cap and action == 1:
                return 0
    return action
