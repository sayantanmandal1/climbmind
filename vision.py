"""Turns a 640x360 Hill Climb Racing frame into the physical features the agent reasons about.

Everything here is plain NumPy so it runs in a few milliseconds per frame on the CPU.
"""
import json
import math
from pathlib import Path

import numpy as np

TOP, BOTTOM = 45, 285          # rows below the HUD and above the pedals/gauges
CAR_LEFT, CAR_RIGHT = 0, 270   # the camera keeps the car left; the FUEL LOW icon sits further right
TEMPLATES = Path(__file__).with_name("digits.json")
# Lowest usable row per column: the pedals and gauges cover the bottom of the screen.
COLUMN_BOTTOM = np.full(640, BOTTOM)
COLUMN_BOTTOM[:125] = 242
COLUMN_BOTTOM[515:] = 242
COLUMN_BOTTOM[165:440] = 262
COLUMN_BOTTOM[165:230] = 238   # round boost button


def sky_mask(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (b > 225) & (g > 205) & (r < 200)


def red_mask(f):
    r, g, b = f[..., 0].astype(np.int16), f[..., 1].astype(np.int16), f[..., 2].astype(np.int16)
    return (r > 150) & (g < 90) & (b < 90) & (r - g > 90)


def ground_profile(f):
    """y of the terrain surface for every screen column (lowest sky pixel + 1)."""
    sky = sky_mask(f[TOP:BOTTOM])
    rows = np.arange(TOP, BOTTOM)[:, None]
    sky &= rows < COLUMN_BOTTOM[None, :]
    lowest = np.where(sky, rows, -1).max(0)
    profile = np.where(lowest < 0, TOP, lowest + 1).astype(float)
    # terrain hidden behind a HUD element (sky reaches the usable limit) is unknown
    profile[lowest + 1 >= COLUMN_BOTTOM] = np.nan
    return profile


def car_pixels(f):
    band = red_mask(f[TOP:BOTTOM, CAR_LEFT:CAR_RIGHT])
    band[250 - TOP:, 240 - CAR_LEFT:] = False   # red "FUEL LOW" warning text
    cols = band.sum(0)
    if cols.sum() < 150:
        return None
    width = 150
    window = np.convolve(cols, np.ones(width), mode="valid")
    left = int(window.argmax())
    ys, xs = np.nonzero(band[:, left:left + width])
    if len(xs) < 150:
        return None
    return xs + left + CAR_LEFT, ys + TOP


def wheel_side(f, xs, ys, cx, cy, pitch, margin=25):
    """Mean offset of grey tyre-rim pixels along the car's 'up' normal (negative = wheels below)."""
    x0, x1 = max(0, xs.min() - margin), min(f.shape[1], xs.max() + margin)
    y0, y1 = max(TOP, ys.min() - margin), min(BOTTOM, ys.max() + margin)
    box = f[y0:y1, x0:x1].astype(np.int16)
    r, g, b = box[..., 0], box[..., 1], box[..., 2]
    grey = (abs(r - g) < 14) & (abs(g - b) < 14) & (r > 120) & (r < 235)
    gy, gx = np.nonzero(grey)
    if len(gx) < 30:
        return None
    gx, gy = gx + x0 - cx, -(gy + y0 - cy)
    nx, ny = -math.sin(pitch), math.cos(pitch)
    return float(np.mean(gx * nx + gy * ny))


def car_pose(f, previous_pitch=0.0):
    """Centroid, absolute pitch (rad, nose-up positive) and lowest body row of the red car."""
    pixels = car_pixels(f)
    if pixels is None:
        return None
    xs, ys = pixels
    cx, cy = xs.mean(), ys.mean()
    low = ys.argmax()
    cov = np.cov(np.stack([xs - cx, -(ys - cy)]))
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, 1]
    angle = math.atan2(vy, vx)
    # PCA gives an axis, not a direction: keep the candidate closest to the last pitch.
    candidates = [angle + k * math.pi for k in (-2, -1, 0, 1, 2)]
    pitch = min(candidates, key=lambda a: abs(a - previous_pitch))
    # ...then verify with the wheels, which must sit on the car's "down" side.
    side = wheel_side(f, xs, ys, cx, cy, pitch)
    if side is not None and side > 4:
        pitch = min((pitch + math.pi, pitch - math.pi), key=lambda a: abs(a - previous_pitch))
    elongation = float(vals[1] / max(vals[0], 1e-6))
    return {"x": float(cx), "y": float(cy), "pitch": pitch, "bottom": float(ys[low]),
            "bottom_x": int(xs[low]), "left": int(xs.min()), "right": int(xs.max()),
            "length": float(4 * math.sqrt(vals[1])),
            "elongation": elongation, "count": int(len(xs))}


def slope_at(profile, x, half=18):
    """Robust terrain grade (rise/run, uphill positive) around column x; ignores grass tufts."""
    lo, hi = int(max(0, x - half)), int(min(len(profile) - 1, x + half))
    if hi - lo < 10:
        return 0.0
    seg = profile[lo:hi + 1]
    k = max(4, (hi - lo) // 2)
    slopes = (seg[k:] - seg[:-k]) / k
    slopes = slopes[~np.isnan(slopes)]
    if len(slopes) < 3:
        return float("nan")
    return float(-np.median(slopes))  # screen y grows downward


def fuel_level(f):
    rows = f[9:22, 42:136].astype(np.int16)
    r, g, b = rows[..., 0], rows[..., 1], rows[..., 2]
    filled = (b < 90) & (np.maximum(r, g) > 170)
    cols = filled.mean(0) > 0.3
    if not cols.any():
        return 0.0
    return float((np.nonzero(cols)[0].max() + 1) / cols.size)


# ---------------------------------------------------------------- visual odometry
ROAD_X0 = 200            # columns ahead of the car; the far background hills move with parallax
PX_PER_M = 12.0          # road scroll per HUD metre, calibrated on Countryside exam recordings


def road_signal(f):
    """Brightness of the near road's dark-brown band, sampled just below its top edge per column.

    The HUD distance only shows the furthest point reached, so it freezes while the car rolls
    back. The road texture scrolls with the car in both directions and is unaffected by the
    camera's vertical motion because it is sampled relative to the band edge.
    """
    a = f[TOP:BOTTOM, ROAD_X0:].astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    brown = (r > 55) & (r < 190) & (r - g > 12) & (g - b > 12) & (b < 100)
    found = brown.any(0)
    top = brown.argmax(0)
    cols = np.nonzero(found)[0]
    signal = np.full(a.shape[1], np.nan)
    rows = np.clip(top[cols] + np.arange(2, 10)[:, None], 0, a.shape[0] - 1)
    signal[cols] = a.mean(-1)[rows, cols].mean(0)
    return signal


def road_scroll(previous, current, max_shift=40):
    """Pixels the road moved left between two road_signal()s (positive = car moved forward)."""
    n = len(previous)
    shifts = np.arange(-max_shift, max_shift + 1)
    idx = np.arange(n)[None, :] + shifts[:, None]          # previous[i + s] pairs with current[i]
    valid = (idx >= 0) & (idx < n)
    x = np.where(valid, previous[np.clip(idx, 0, n - 1)], np.nan)
    y = np.broadcast_to(current, x.shape)
    ok = ~(np.isnan(x) | np.isnan(y))
    count = ok.sum(1)
    if count.max() < 150:
        return None
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    c = np.maximum(count, 1)
    mx, my = x.sum(1) / c, y.sum(1) / c
    dx, dy = np.where(ok, x - mx[:, None], 0.0), np.where(ok, y - my[:, None], 0.0)
    error = ((dx - dy) ** 2).sum(1) / ((dx ** 2).sum(1) + (dy ** 2).sum(1) + 1e-6)
    error[count < 150] = np.inf
    return int(shifts[error.argmin()])


# ---------------------------------------------------------------- distance OCR
def text_band(f):
    band = f[24:45, 150:600].astype(np.int16)
    white = (band[..., 0] > 215) & (band[..., 1] > 215) & (band[..., 2] > 215)
    return white


def glyphs(f):
    """Splits the white distance label into glyph bitmaps ordered left to right."""
    rows = text_band(f)
    cols = rows.any(0)
    # Join split digits, not one-column specks beside a digit.
    bridge = ~cols[2:-2] & cols[:-4] & cols[4:]
    rows[:, 2:-2] |= (rows[:, 1:-3] & rows[:, 3:-1]) & bridge
    cols = rows.any(0)
    spans, start = [], None
    for i, on in enumerate(np.append(cols, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            spans.append((start, i))
            start = None
    out = []
    for a, b in spans:
        g = rows[:, a:b]
        ys = np.nonzero(g.any(1))[0]
        if len(ys) == 0 or b - a < 2:
            continue
        g = g[ys.min():ys.max() + 1]
        out.append((a, g))
    return out


def normalise(g, size=(14, 10)):
    h, w = g.shape
    yi = (np.arange(size[0]) * h / size[0]).astype(int)
    xi = (np.arange(size[1]) * w / size[1]).astype(int)
    return g[yi][:, xi].astype(np.uint8)


class DistanceReader:
    def __init__(self, path=TEMPLATES):
        self.templates = []
        if path.exists():
            for label, items in json.loads(path.read_text()).items():
                for item in items:
                    self.templates.append((label, np.array(item["bits"], dtype=np.int16), item["width"]))

    def classify(self, g):
        n = normalise(g).astype(np.int16)
        width = g.shape[1]
        return min(self.templates, key=lambda t: np.abs(t[1] - n).sum() + 4 * abs(t[2] - width))[0]

    def read(self, f):
        """Returns metres shown on the HUD, or None if the label is not readable."""
        if not self.templates:
            return None
        parts = glyphs(f)
        # the "m" unit is the first ~12 px tall glyph; digits (18 px) directly precede it
        unit = next((i for i, (_, g) in enumerate(parts)
                     if 10 <= g.shape[0] <= 14 and g.shape[1] >= 9), None)
        if unit is None:
            return None
        text = ""
        for _, g in reversed(parts[:unit]):
            if g.shape[0] < 16:
                break
            text = self.classify(g) + text
        return int(text) if text else None

    def number(self, f, y0, y1, x0, x1):
        """Reads a white integer (any glyph height >= 10 px) inside a box; spaces are ignored."""
        white = (f[y0:y1, x0:x1].astype(np.int16) > 215).all(-1)
        cols = np.append(white.any(0), False)
        text, start = "", None
        for i, on in enumerate(cols):
            if on and start is None:
                start = i
            elif not on and start is not None:
                g = white[:, start:i]
                ys = np.nonzero(g.any(1))[0]
                g = g[ys.min():ys.max() + 1]
                if g.shape[0] >= 10:
                    n = normalise(g).astype(np.int16)
                    scale = 18 / g.shape[0]
                    text += min(self.templates,
                                key=lambda t: np.abs(t[1] - n).sum() + 4 * abs(t[2] - g.shape[1] * scale))[0]
                start = None
        return int(text) if text.isdigit() else None
