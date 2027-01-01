"""Strategy coach: learns, from measured outcomes, how to drive the wall where most runs die.

Every hand-written hill rule so far was judged on a few dozen runs and several turned out worse than
no rule. Here each full run draws one strategy by Thompson sampling: a Beta posterior over "passed the
current wall, given it reached it" per strategy, so runs concentrate on whatever passes most often
and a strategy that stops paying off loses its share again. "ai" (network + anti-flip shield only)
is always one of the arms, so the assists can never lock in below plain learning. The network trains
on every run, including the assisted ones, so it absorbs whichever technique works.

When the wall moves (the old one is solved), the counts carry over shrunk so the winner keeps a head
start but has to prove itself on the new wall.
"""
import json
from pathlib import Path

import practice

# climb_pitch: feather the gas on a slow grounded climb until the nose reaches this (rad);
# back_seconds: after a stall, reverse this long into the dip before charging again.
STRATEGIES = {
    "ai": {},
    "climb80": {"forward": True, "back_seconds": 0.0, "climb_pitch": 0.80},
    "climb80-back": {"forward": True, "back_seconds": 1.5, "climb_pitch": 0.80},
    "climb65": {"forward": True, "back_seconds": 0.0, "climb_pitch": 0.65},
    "climb65-back": {"forward": True, "back_seconds": 1.5, "climb_pitch": 0.65},
    "climb95": {"forward": True, "back_seconds": 0.0, "climb_pitch": 0.95},
}
PASS_MARGIN = 20       # metres beyond the wall's start that count as having passed it
HISTORY = 300          # full-run distances kept to locate the wall
CARRY = .25            # share of the counts kept when the wall moves


class Coach:
    def __init__(self, output: Path):
        self.path = Path(output) / "coach.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.state.setdefault("history", [])
        self.state.setdefault("wall", None)
        stats = self.state.setdefault("stats", {})
        for name in STRATEGIES:
            stats.setdefault(name, [0, 0])
        for name in list(stats):
            if name not in STRATEGIES:
                del stats[name]

    @property
    def wall(self):
        return self.state["wall"]

    def _locate(self):
        found = practice.find_wall(self.state["history"])
        old = self.state["wall"]
        if found is None or (old is not None and abs(found - old) <= practice.BAND):
            return
        if old is not None:
            for s in self.state["stats"].values():
                s[0], s[1] = round(s[0] * CARRY), round(s[1] * CARRY)
        self.state["wall"] = found

    def seed(self, distances):
        """Starts the wall search from earlier full runs (e.g. a log from before the coach existed)."""
        self.state["history"] = [int(d) for d in distances][-HISTORY:]
        self._locate()
        self.save()

    def pick(self, rng):
        stats = self.state["stats"]
        return max(STRATEGIES, key=lambda n: rng.betavariate(1 + stats[n][0], 1 + stats[n][1] - stats[n][0]))

    def best(self):
        stats = self.state["stats"]
        return max(STRATEGIES, key=lambda n: (1 + stats[n][0]) / (2 + stats[n][1]))

    def record(self, name, distance):
        """Logs one full run; returns True/False for passed/failed the wall, None if it never reached it."""
        self.state["history"] = (self.state["history"] + [int(distance)])[-HISTORY:]
        self._locate()
        wall, outcome = self.state["wall"], None
        if wall is not None and name in STRATEGIES and distance >= wall:
            outcome = distance >= wall + PASS_MARGIN
            s = self.state["stats"][name]
            s[0] += int(outcome)
            s[1] += 1
        self.save()
        return outcome

    def summary(self):
        stats = self.state["stats"]
        return ", ".join(f"{n} {p}/{t}" for n, (p, t) in stats.items())

    def save(self):
        self.path.write_text(json.dumps(self.state))
