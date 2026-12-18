"""Wall practice: replay the hardest section of the track from an emulator snapshot.

Full runs spend ~35 s driving to a spot where most of them die (e.g. the 357 m crest), so the
agent sees the decisive seconds only once per run. Here the most common death point (the
"wall") is found from recent full runs, the game is snapshotted a little before it during a
healthy run, and a share of training episodes restart from that snapshot. Exams always start
from 0 m, so scores stay comparable with full runs.
"""
import json
import time
from pathlib import Path

WINDOW = 150           # recent full runs used to find the wall
BAND = 10              # metres: deaths within one band count as the same wall
MIN_SHARE = .15        # at least this share of recent full runs must die at the wall
MIN_WALL = 100
LEAD = 30              # snapshot this many metres before the wall
SHARE = .5             # share of training episodes that practise the wall
REFRESH = 20           # re-take the snapshot after this many uses, so approaches vary
EPSILON = .10          # extra exploration while practising
SNAPSHOT = "wall"


def find_wall(distances):
    """Start of the BAND-metre window containing the most deaths, or None if no clear wall."""
    recent = [d for d in distances[-WINDOW:] if d >= MIN_WALL]
    if len(distances[-WINDOW:]) < 30 or not recent:
        return None
    best, count = None, 0
    for start in sorted(set(recent)):
        n = sum(start <= d < start + BAND for d in recent)
        if n > count:
            best, count = start, n
    return best if count >= MIN_SHARE * len(distances[-WINDOW:]) else None


def healthy(f):
    """A state worth saving: upright, moving forward, on the ground and with fuel to spare."""
    return abs(f["pitch"]) < .5 and f["speed"] > 3 and f["grounded"] and f["fuel"] > .35


class Practice:
    def __init__(self, output: Path):
        self.path = output / "practice.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.wall = None

    def update(self, full_run_distances):
        self.wall = find_wall(full_run_distances)
        if self.wall is not None and self.state.get("wall") is not None \
                and abs(self.state["wall"] - self.wall) > BAND:
            self.state = {}          # the wall moved on: the old snapshot practises a solved section
            self._save()

    @property
    def checkpoint(self):
        return None if self.wall is None else max(MIN_WALL // 2, self.wall - LEAD)

    def ready(self):
        return self.wall is not None and "distance" in self.state and self.state.get("uses", 0) < REFRESH

    def wants_snapshot(self, peak, f):
        if self.wall is None or self.ready():
            return False
        return self.checkpoint <= peak < self.wall - 10 and healthy(f)

    def saved(self, distance):
        self.state = {"wall": self.wall, "distance": distance, "uses": 0,
                      "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._save()

    def used(self):
        self.state["uses"] = self.state.get("uses", 0) + 1
        self._save()

    def discard(self):
        self.state = {}
        self._save()

    def _save(self):
        self.path.write_text(json.dumps(self.state))
