"""Expert demonstration: turns a recorded human run on the same map into a per-metre profile.

The Countryside track is the same every run, so a human run with the same car (Big Finger,
fully upgraded) tells us, for every metre of the road, how fast an expert was going and how
much of the time they held gas or brake. `profile.json` is that "ghost" and is used as a
reference by the agents.

Reads the 1280x558 HUD layout of the downloaded video:
  distance label  white digits under the progress-bar marker (y 38-78, x 400-900)
  pedals          the plate of a pressed pedal is drawn tilted, so its top edge drops ~9 px

    python demo.py extract runs/demos/<id>_720.mp4 --out runs/demos/expert.csv
    python demo.py profile runs/demos/expert.csv --out runs/game/expert_profile.json
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from vision import DistanceReader, normalise

W, H = 1280, 558
FPS = 10
HUD_BOX = (38, 78, 400, 900)
PEDALS = {"brake": (95, 250), "gas": (1080, 1215)}
PLATE_ROWS = (360, 560)
PRESSED_TOP = 28          # plate top edge: ~23 px when released, ~32 px when pressed
MAX_SPEED = 40.0          # m/s; anything faster between two readings is a misread
SPEED_WINDOW = 5          # metres either side used to time the expert through a metre


def hud_distance(frame, reader):
    """Metres shown on the HUD label, or None when it is unreadable."""
    y0, y1, x0, x1 = HUD_BOX
    white = frame[y0:y1, x0:x1].min(-1) > 215
    cols = np.append(white.any(0), False)
    glyphs, start = [], None
    for i, on in enumerate(cols):
        if on and start is None:
            start = i
        elif not on and start is not None:
            g = white[:, start:i]
            ys = np.nonzero(g.any(1))[0]
            if i - start >= 3:
                glyphs.append((start, g[ys.min():ys.max() + 1]))
            start = None
    if not glyphs:
        return None
    tallest = max(g.shape[0] for _, g in glyphs)
    text, previous_end = "", None
    for x, g in glyphs:
        if g.shape[0] < .85 * tallest:      # the shorter "m" unit ends the number
            break
        if previous_end is not None and x - previous_end > 30:
            text = ""
        n = normalise(g).astype(np.int16)
        scale = 18 / g.shape[0]
        text += min(reader.templates,
                    key=lambda t: np.abs(t[1] - n).sum() + 4 * abs(t[2] - g.shape[1] * scale))[0]
        previous_end = x + g.shape[1]
    return int(text) if text.isdigit() else None


def pedal_down(frame, pedal):
    x0, x1 = PEDALS[pedal]
    region = frame[PLATE_ROWS[0]:PLATE_ROWS[1], x0:x1].astype(np.int16)
    grey = (region.min(-1) > 140) & (region.max(-1) - region.min(-1) < 25)
    rows = np.nonzero(grey.sum(1) > 40)[0]
    return bool(len(rows)) and rows.min() >= PRESSED_TOP


def frames(path, fps=FPS):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                return
            yield np.frombuffer(data, np.uint8).reshape(H, W, 3)
    finally:
        proc.kill()


def clean(times, readings):
    """Keeps readings that move forward at a plausible speed; the HUD never counts down."""
    kept, last_t, last_d = [], None, None
    for t, d in zip(times, readings):
        if d is None:
            continue
        if last_d is None:
            ok = d < 50
        else:
            ok = last_d <= d <= last_d + MAX_SPEED * (t - last_t) + 2
        if ok:
            kept.append((t, d))
            last_t, last_d = t, d
    return kept


def profile(rows, window=SPEED_WINDOW):
    """Per-metre expert reference: speed through the metre and gas/brake share near it."""
    kept = clean([r["t"] for r in rows], [r["distance"] for r in rows])
    if len(kept) < 2:
        return []
    t = np.array([k[0] for k in kept])
    d = np.array([k[1] for k in kept], float)
    first_t = {}
    for ti, di in zip(t, d):
        first_t.setdefault(int(di), ti)
    marks = np.array(sorted(first_t))
    reach = np.interp(np.arange(int(d[-1]) + 1), marks, [first_t[m] for m in marks])
    t_all = np.array([r["t"] for r in rows])
    gas = np.array([r["gas"] for r in rows], float)
    brake = np.array([r["brake"] for r in rows], float)
    out = []
    for m in range(len(reach)):
        lo, hi = max(0, m - window), min(len(reach) - 1, m + window)
        dt = reach[hi] - reach[lo]
        span = (t_all >= reach[lo]) & (t_all <= reach[hi])
        out.append({"m": m, "speed": round((hi - lo) / dt, 2) if dt > 0 else None,
                    "gas": round(float(gas[span].mean()), 2) if span.any() else None,
                    "brake": round(float(brake[span].mean()), 2) if span.any() else None})
    return out


def extract(args):
    reader = DistanceReader()
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t", "distance", "gas", "brake"])
        for i, frame in enumerate(frames(args.video)):
            d = hud_distance(frame, reader)
            writer.writerow([round(i / FPS, 2), "" if d is None else d,
                             int(pedal_down(frame, "gas")), int(pedal_down(frame, "brake"))])
            if i % 3000 == 0:
                print(f"{i / FPS:7.0f}s  {d}", flush=True)


def build(args):
    with open(args.csv) as handle:
        rows = [{"t": float(r["t"]), "distance": int(r["distance"]) if r["distance"] else None,
                 "gas": int(r["gas"]), "brake": int(r["brake"])} for r in csv.DictReader(handle)]
    result = profile(rows)
    Path(args.out).write_text(json.dumps({"source": args.source, "metres": result}))
    print(f"profile: {len(result)} metres")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("video")
    e.add_argument("--out", required=True)
    p = sub.add_parser("profile")
    p.add_argument("csv")
    p.add_argument("--out", required=True)
    p.add_argument("--source", default="")
    args = parser.parse_args()
    {"extract": extract, "profile": build}[args.command](args)


if __name__ == "__main__":
    main()
