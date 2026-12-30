"""Reinforcement learning in the real Android Hill Climb Racing game.

The agent sees only the screen (via the emulator's gRPC framebuffer), turns it into the same
seven physical signals the simulator agent used, and presses GAS / BRAKE / nothing ten times a
second. Q-values start from the simulator policy and are then corrected online by real crashes,
stalls and fuel outs (Q-learning + experience replay).
"""
import argparse
import csv
import gzip
import json
import math
import random
import subprocess
import time
from collections import deque
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import device
import vision
from emulator import BRAKE, GAS
from game import Session, countryside_run, in_run

STEP = 0.1                      # seconds per decision, same as the simulator DT
ACTIONS = (-1, 0, 1)            # brake, coast, gas (simulator order)
NAMES = {-1: "BRAKE", 0: "COAST", 1: "GAS"}
# identical bin edges to lab.Hill.observation so simulator Q-values transfer directly
CUTS = ((0, 4, 8, 12, 16, 20), (-1.3, -.8, -.4, -.15, .15, .4, .8, 1.3), (-.8, -.25, .25, .8),
        (-.48, -.2, .2, .48), (-.48, -.2, .2, .48), (.2, .45))
STATE_VERSION = 3               # v3: extra pitch bins at +-1.3 rad ("wheelie" vs "about to flip")
FLIP_PITCH, FLIP_FRAMES = 2.0, 4
DANGER_PITCH = .9
GLITCH_JUMP = 1.2               # rad per frame; real rotations are < ~0.4 rad per 0.1 s
AHEAD_PX = 120                  # ~5 m of terrain ahead of the bumper at the default zoom
STUCK_SECONDS = 25              # v8: 10 s cut off cars that were re-attempting a hill
MAX_HUD_SPEED = 40.0             # m/s, generous upper bound for the Countryside Jeep
HUD_DISTANCE_MARGIN = 3          # metres of tolerance for HUD and frame timing
HUD_BLIND_SECONDS = 1.0         # longer gaps need forward motion corroboration
HUD_SPEED_WINDOW = .6           # seconds of HUD history behind the HUD-based speed estimate
# v19: off. The network learned on the raw scroll speed; after the HUD fusion (v14/v16) its 840 m hill pass
# rate fell 52% -> 23% -> 10% over 950 runs and never recovered in 3,000 more.
SPEED_FUSION = False
FAIL_PENALTY = -7.0
ALPHA, GAMMA = .2, .975
NSTEP = 8                       # credit each outcome to the last 0.8 s of decisions
REWARD_VERSION = 5              # implausible HUD jumps no longer contribute to progress
FONT = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 14) if Path("C:/Windows/Fonts/consola.ttf").exists() \
    else ImageFont.load_default()


def encode(features):
    values = (features["speed"], features["pitch"], features["spin"], features["grade0"],
              features["grade5"], features["fuel"])
    bins = [sum(v > cut for cut in cuts) for v, cuts in zip(values, CUTS)]
    return "".join(map(str, (*bins, int(features["grounded"]))))


def migrate_q(q, version):
    """Re-keys a Q-table saved with the v2 pitch bins (7 bins) to the v3 layout (9 bins)."""
    if version == STATE_VERSION:
        return q
    remap = {0: (0, 1), 6: (7, 8)}
    out = {}
    for key, row in q.items():
        old = int(key[1])
        for new in remap.get(old, (old + 1,)):
            out[key[0] + str(new) + key[2:]] = list(row)
    return out


def ticks(frames_at_10hz):
    """A frame count tuned at 10 Hz, converted to the current decision rate."""
    return max(1, round(frames_at_10hz * .1 / STEP))


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def greedy(q, state):
    row = q.get(state)
    return ACTIONS[max((2, 1, 0), key=row.__getitem__)] if row is not None else 1


def first_valid(values, fallback):
    return next((v for v in values if not math.isnan(v)), fallback)


def fused_speed(scroll_speed, history, t, distance):
    """The road-scroll match fails on ~40% of moving ticks (reads 0 at 10-20 m/s). While the HUD is
    advancing at a measurable rate it is a reliable forward speed, so it wins; the scroll still covers rolling
    back. The scroll also spikes high (18-26 m/s at the 834 m run-up where ticks per metre give ~10), so a
    scroll far above the HUD rate is replaced by it."""
    hud_t, hud_m = next(((ht, hm) for ht, hm in history if t - ht <= HUD_SPEED_WINDOW), (t, distance))
    if t - hud_t >= .3 and distance > hud_m:
        hud = (distance - hud_m) / (t - hud_t)
        return hud if scroll_speed > 1.6 * hud + 2 else max(scroll_speed, hud)
    return scroll_speed


class Tracker:
    """Frame -> physical features, with temporal smoothing and pitch unwrapping."""

    def __init__(self):
        self.reader = vision.DistanceReader()
        self.reset()

    def reset(self):
        self.pitch, self.spin, self.distance = 0.0, 0.0, 0
        self.accepted_t: float | None = None
        self.accepted_odometer = 0.0
        self.glitches = 0
        self.history = deque(maxlen=30)
        self.road, self.odometer = None, 0.0
        self.motion = deque(maxlen=8)
        self.last_t = None
        self.f = {"speed": 0.0, "pitch": 0.0, "spin": 0.0, "grade0": 0.0, "grade5": 0.0,
                  "fuel": 1.0, "grounded": True, "distance": 0, "odometer": 0.0, "car": None}

    def update_distance(self, reading: int | None, t: float) -> None:
        if self.accepted_t is None:
            self.accepted_t = t
        # The HUD displays a peak, not position. A repeated OCR error is still not progress.
        time_limit = MAX_HUD_SPEED * (t - self.accepted_t)
        motion_limit = MAX_HUD_SPEED * HUD_BLIND_SECONDS + max(0.0, self.odometer - self.accepted_odometer)
        if reading is not None and 0 <= reading - self.distance <= HUD_DISTANCE_MARGIN + min(time_limit, motion_limit):
            self.distance, self.accepted_t, self.accepted_odometer = reading, t, self.odometer

    def update(self, frame, t):
        f = self.f
        pose = vision.car_pose(frame, self.pitch)
        profile = vision.ground_profile(frame)
        if pose is not None:
            dt = max(t - self.last_t, 1e-3) if self.last_t else STEP
            pitch = wrap(pose["pitch"])
            jump = wrap(pitch - self.pitch)
            # the PCA/wheel check occasionally flips the axis by pi for a frame: only accept a
            # huge jump once it has been seen on 3 consecutive frames
            if abs(jump) > GLITCH_JUMP:
                self.glitches += 1
                if self.glitches < 3:
                    pitch, jump = self.pitch, 0.0
            else:
                self.glitches = 0
            keep = .5 ** (dt / .1)      # same smoothing time constant at any frame rate
            self.spin = keep * self.spin + (1 - keep) * (jump / dt)
            self.pitch = pitch
            pose["pitch"] = pitch
            front = pose["right"] + 6
            f["grade0"] = first_valid([vision.slope_at(profile, front + d, 20)             for d in (35, 60, 85)], f["grade0"])
            f["grade5"] = first_valid([vision.slope_at(profile, front + AHEAD_PX + d, 25)
                                       for d in (0, 35, -35)], f["grade5"])
            gap = profile[pose["bottom_x"]] - pose["bottom"]
            if not math.isnan(gap):
                f["grounded"] = bool(gap < 30)
        f["car"] = pose
        self.last_t = t
        f["pitch"], f["spin"] = self.pitch, self.spin
        f["fuel"] = vision.fuel_level(frame)
        road = vision.road_signal(frame)
        if self.road is not None:
            shift = vision.road_scroll(self.road, road)
            if shift is not None:
                self.odometer += shift / vision.PX_PER_M
        self.road = road
        self.motion.append((t, self.odometer))
        self.update_distance(self.reader.read(frame), t)
        self.history.append((t, self.distance))
        # signed speed from the road scroll: negative while rolling back, which the HUD
        # (furthest point reached) cannot show
        old_t, old_m = self.motion[0]
        if t - old_t >= .2:
            f["speed"] = (self.odometer - old_m) / (t - old_t)
        if SPEED_FUSION:
            f["speed"] = fused_speed(f["speed"], self.history, t, self.distance)
        f["distance"], f["odometer"] = self.distance, self.odometer
        return f


def snapshot_command(action, name):
    """Emulator console snapshot save/load; the console answers KO (exit code 0) on failure."""
    reply = device.adb("emu", "avd", "snapshot", action, name, timeout=240, text=True)
    if "KO" in reply or "OK" not in reply:
        raise RuntimeError(reply.strip() or f"empty reply to snapshot {action}")


class Recorder:
    """Streams annotated frames into a small H.264 file (about 1-2 MB per minute)."""

    def __init__(self, path, fps=10):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "640x400", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "30", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def write(self, frame, lines):
        canvas = Image.new("RGB", (640, 400), (18, 20, 28))
        canvas.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(canvas)
        for i, line in enumerate(lines):
            draw.text((8, 362 + 18 * i), line, fill=(235, 235, 235), font=FONT)
        self.proc.stdin.write(canvas.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


class RealHill:
    def __init__(self, session):
        self.session = session
        self.tracker = Tracker()

    def on_countryside(self, frame, seconds=3.0):
        """The first frames of a run fade in, so look for the grass over a short window."""
        deadline = time.time() + seconds
        while not countryside_run(frame):
            if time.time() > deadline:
                return False
            time.sleep(.1)
            frame = self.session.frame()
        return True

    def reset(self):
        frame = self.session.restart()
        if not self.on_countryside(frame):
            print("wrong stage on screen: re-selecting Countryside", flush=True)
            frame = self.session.select_stage()
            if not self.on_countryside(frame):
                raise RuntimeError("Countryside was selected but the run does not look like it")
            frame = self.session.frame()
        self.tracker.reset()
        deadline = time.time() + 5
        while time.time() < deadline:   # wait until the HUD shows the new run at 0 m
            if self.tracker.reader.read(frame) in (0, 1):
                break
            time.sleep(.1)
            frame = self.session.frame()
        self.t0 = self.next_tick = time.time()
        self.peak, self.best_time, self.off_run, self.end = 0, self.t0, 0, ""
        self.position, self.last_odometer = 0.0, 0.0
        self.flipped = 0
        self.steps = 0
        self.frame = frame
        return self.tracker.update(frame, self.t0)

    def _shift_clock(self, dt):
        """The emulator is frozen while a snapshot is written; that time is not driving time."""
        tr = self.tracker
        self.t0 += dt
        self.best_time += dt
        self.next_tick += dt
        if tr.accepted_t is not None:
            tr.accepted_t += dt
        if tr.last_t is not None:
            tr.last_t += dt
        tr.motion = deque(((t + dt, m) for t, m in tr.motion), maxlen=tr.motion.maxlen)
        tr.history = deque(((t + dt, d) for t, d in tr.history), maxlen=tr.history.maxlen)

    def save_snapshot(self, name):
        """Saves the running game (~30 s, the guest is paused meanwhile). Returns success."""
        self.session.emu.release()
        start = time.time()
        try:
            snapshot_command("save", name)
        except Exception as error:
            print(f"snapshot save failed: {error!r}", flush=True)
            return False
        finally:
            self._shift_clock(time.time() - start)
        return True

    def reset_from(self, name, distance):
        """Restarts from a saved snapshot at `distance` m. Returns None if it cannot be trusted."""
        emu = self.session.emu
        emu.release()
        try:
            snapshot_command("load", name)
        except Exception as error:
            print(f"snapshot load failed: {error!r}", flush=True)
            return None
        # the snapshot was taken with a pedal down: lift both so the guest matches our state
        emu.pressed = {}
        emu._touch({1: (*GAS, 0), 2: (*BRAKE, 0)})
        deadline = time.time() + 15
        reading = None
        while time.time() < deadline:
            frame = self.session.frame()
            if in_run(frame) and countryside_run(frame):
                reading = self.tracker.reader.read(frame)
                # the game keeps driving for ~1 s after the save command, so it is saved a little further on
                if reading is not None and distance - HUD_DISTANCE_MARGIN - 2 <= reading <= distance + 25:
                    break
            time.sleep(.2)
        else:
            print(f"snapshot {name} did not resume at {distance} m (HUD {reading})", flush=True)
            return None
        self.tracker.reset()
        self.tracker.distance = reading
        self.t0 = self.next_tick = time.time()
        self.peak, self.best_time, self.off_run, self.end = reading, self.t0, 0, ""
        self.position, self.last_odometer = float(reading), 0.0
        self.flipped = 0
        self.steps = 0
        self.frame = frame
        return self.tracker.update(frame, self.t0)

    def progress(self, f):
        """Signed metres moved this step, anchored to the HUD.

        New ground comes from the HUD; below the furthest point the road odometry tracks
        rollbacks, so sliding back costs what climbing earned and regaining it earns it back.
        """
        moved = f["odometer"] - self.last_odometer
        self.last_odometer = f["odometer"]
        if f["distance"] > self.peak:
            position = float(f["distance"])
        else:
            position = min(float(self.peak), self.position + moved)
        delta = max(-3.0, min(3.0, position - self.position))
        self.position = position
        return delta

    def step(self, action):
        self.session.emu.hold({1: "gas", -1: "brake"}.get(action))
        # frame counts below are defined at 10 Hz; ticks() keeps them fixed in seconds at any STEP
        if self.steps % ticks(10) == ticks(10) - 1:
            self.session.emu.refresh()
        self.next_tick += STEP
        delay = self.next_tick - time.time()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_tick = time.time()   # we fell behind (busy host); do not try to catch up
        frame = self.session.frame()
        now = time.time()
        self.steps += 1
        last_fuel = self.tracker.f["fuel"]
        if not in_run(frame):
            self.off_run += 1
            if self.off_run >= ticks(3):
                self.end = "out of fuel" if last_fuel < .05 else "crash"
                self.session.emu.release()
                return self.tracker.f, FAIL_PENALTY
            return self.tracker.f, 0.0
        self.off_run = 0
        self.frame = frame
        f = self.tracker.update(frame, now)
        reward = self.progress(f) * .12 - .035
        if f["distance"] > self.peak:
            self.peak, self.best_time = f["distance"], now
        # leaning past ~50 degrees costs a little every step, so the lesson "ease off the gas
        # in a wheelie" arrives while the car is still recoverable
        reward -= .2 * max(0.0, abs(f["pitch"]) - DANGER_PITCH)
        self.flipped = self.flipped + 1 if abs(f["pitch"]) > FLIP_PITCH else 0
        if self.flipped >= ticks(FLIP_FRAMES):
            # upside down: the game needs ~2 s more to show the crash screen; end now so the
            # penalty is charged to the decisions that caused the flip, not to the aftermath
            self.end = "crash"
            self.session.emu.release()
            return f, reward + FAIL_PENALTY
        if now - self.best_time > STUCK_SECONDS:
            self.end = "stuck"
            reward += FAIL_PENALTY
        return f, reward


def checkpoint(path, **data):
    if "q" in data:
        data.setdefault("state_version", STATE_VERSION)
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def read_checkpoint(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def overlay(kind, episode, action, f, q, state, best, epsilon, elapsed):
    row = q.get(state, [0.0, 0.0, 0.0]) if q is not None else [0.0, 0.0, 0.0]
    return [f"{kind} #{episode:<4} {NAMES[action]:<5} t={elapsed:5.1f}s  dist {f['distance']:>5} m  "
            f"best {best:>5} m  explore {epsilon:4.0%}",
            f"speed {f['speed']:5.1f} m/s  pitch {math.degrees(f['pitch']):5.0f}deg  fuel {f['fuel']:4.0%}  "
            f"Q[brake {row[0]:5.2f} coast {row[1]:5.2f} gas {row[2]:5.2f}]"]


HEARTBEAT = None  # touched every 50 steps during training so the supervisor can detect hangs


def play(env, policy, episode, kind, recorder=None, q=None, learn=None, epsilon=0.0, best=0,
         time_limit=None):
    f = env.reset()
    state = encode(f)
    trace = []
    while not env.end:
        action = policy(state)
        if recorder is not None:
            recorder.write(env.frame, overlay(kind, episode, action, f, q, state, max(best, env.peak),
                                              epsilon, time.time() - env.t0))
        f, reward = env.step(action)
        next_state = encode(f)
        if time_limit and time.time() - env.t0 > time_limit and not env.end:
            env.end = "time limit"
        if learn is not None:
            learn(state, action, reward, next_state, bool(env.end) and env.end != "time limit",
                  bool(env.end))
        trace.append((round(time.time() - env.t0, 2), f["distance"], action,
                      round(f["pitch"], 3), round(f["speed"], 2), round(f["fuel"], 3)))
        state = next_state
        if HEARTBEAT is not None and env.steps % 50 == 0:
            HEARTBEAT.touch()
    env.session.emu.release()
    return {"episode": episode, "distance": env.peak, "end": env.end,
            "seconds": round(time.time() - env.t0, 1), "steps": env.steps, "trace": trace}


def load_q(args):
    latest = args.output / "latest.json.gz"
    if latest.exists():
        saved = read_checkpoint(latest)
        replay = saved.get("replay", []) if saved.get("reward_version") == REWARD_VERSION else []
        if not replay and saved.get("replay"):
            print("reward definition changed: keeping Q-table, discarding old replay memory", flush=True)
        return migrate_q(saved["q"], saved.get("state_version")), saved["episode"], saved.get("best", 0), replay
    sim = read_checkpoint(args.init)["q"]
    print(f"warm start from simulator policy: {len(sim)} states", flush=True)
    return migrate_q({k: list(v) for k, v in sim.items()}, None), 0, 0, []


def train(args):
    global HEARTBEAT
    args.output.mkdir(parents=True, exist_ok=True)
    HEARTBEAT = args.output / "heartbeat"
    HEARTBEAT.touch()
    q, start, best, replay = load_q(args)
    memory = deque((tuple(t) for t in replay), maxlen=args.memory)
    env = RealHill(Session())
    rng = random.Random(7 + start)

    def update(state, action, reward, next_state, done, k=1):
        row = q.setdefault(state, [0.0, 0.0, 0.0])
        future = 0.0 if done else max(q.get(next_state, (0.0, 0.0, 0.0)))
        i = ACTIONS.index(action)
        row[i] += ALPHA * (reward + GAMMA ** k * future - row[i])

    window = deque()

    def emit(next_state, done):
        state, action, _ = window[0]
        ret = sum(GAMMA ** j * r for j, (_, _, r) in enumerate(window))
        item = (state, action, ret, next_state, done, len(window))
        update(*item)
        memory.append(item)
        window.popleft()

    def learn(state, action, reward, next_state, done, last=False):
        # n-step Q-learning: a crash or roll-back is charged to the decisions that caused it
        window.append((state, action, reward))
        if last:
            while window:
                emit(next_state, done)
        elif len(window) == NSTEP:
            emit(next_state, False)

    log_path = args.output / "episodes.csv"
    new_log = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        if new_log:
            writer.writerow(("episode", "distance_m", "end", "seconds", "steps", "epsilon", "states",
                             "best_m", "wall_time"))
        for episode in range(start + 1, start + args.episodes + 1):
            epsilon = max(args.min_epsilon, args.epsilon * math.exp(-episode / args.decay))

            def policy(state):
                return rng.choice(ACTIONS) if rng.random() < epsilon else greedy(q, state)

            record = episode == 1 or episode % args.record_every == 0
            recorder = Recorder(args.output / "video" / f"ep{episode:05d}.mp4") if record else None
            try:
                result = play(env, policy, episode, "TRAIN", recorder, q, learn, epsilon, best,
                              time_limit=args.time_limit)
            finally:
                if recorder is not None:
                    recorder.close()
            # replay past experience while the game loads the next run: crashes are rare
            # events, so revisiting them many times is how one mistake becomes a lesson
            if memory:
                batch = rng.choices(memory, k=min(len(memory), args.replay))
                for item in batch:
                    update(*item)
            new_best = result["distance"] > best
            best = max(best, result["distance"])
            writer.writerow((episode, result["distance"], result["end"], result["seconds"], result["steps"],
                             round(epsilon, 4), len(q), best, time.strftime("%Y-%m-%d %H:%M:%S")))
            log.flush()
            (args.output / "traces").mkdir(exist_ok=True)
            (args.output / "traces" / f"ep{episode:05d}.json").write_text(json.dumps(result))
            checkpoint(args.output / "latest.json.gz", episode=episode, q=q, best=best,
                       replay=list(memory)[-20000:], reward_version=REWARD_VERSION)
            if new_best:
                checkpoint(args.output / "best.json.gz", episode=episode, q=q, best=best)
            print(f"{episode:>5} | {result['distance']:>5} m | {result['end']:<11} | "
                  f"{result['seconds']:>6.1f}s | explore {epsilon:4.0%} | best {best} m", flush=True)
            if args.eval_every and episode % args.eval_every == 0:
                exam(args, env, q, episode)


def exam(args, env, q, episode):
    """Greedy (no exploration, no learning) runs: the honest measure of what has been learned."""
    distances, ends = [], []
    for k in range(1, args.eval_runs + 1):
        recorder = Recorder(args.output / "video" / f"exam{episode:05d}_{k}.mp4")
        try:
            result = play(env, lambda s: greedy(q, s), episode, "EXAM", recorder, q,
                          best=max(distances, default=0), time_limit=args.exam_limit)
        finally:
            recorder.close()
        distances.append(result["distance"])
        ends.append(result["end"])
    path = args.output / "exams.csv"
    new = not path.exists()
    score = median(distances)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(("episode", "median_m", "max_m", "distances", "ends", "wall_time"))
        writer.writerow((episode, score, max(distances), " ".join(map(str, distances)), ";".join(ends),
                         time.strftime("%Y-%m-%d %H:%M:%S")))
    champion = args.output / "champion.json.gz"
    previous = read_checkpoint(champion)["score"] if champion.exists() else -1
    if score > previous:
        checkpoint(champion, episode=episode, q=q, score=score, distances=distances)
    print(f"EXAM after {episode}: median {score} m, runs {distances} ({', '.join(ends)})"
          f"{'  NEW CHAMPION' if score > previous else ''}", flush=True)


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.policy == "gas":
        q, policy = None, (lambda _s: 1)
    else:
        saved = read_checkpoint(args.checkpoint)
        q = migrate_q(saved["q"], saved.get("state_version"))
        policy = lambda s: greedy(q, s)  # noqa: E731
    env = RealHill(Session())
    results = []
    for i in range(1, args.episodes + 1):
        recorder = Recorder(args.output / f"{args.policy}-{i:03d}.mp4")
        try:
            result = play(env, policy, i, "EVAL " + args.policy.upper(), recorder, q,
                          best=max([r["distance"] for r in results], default=0), time_limit=args.time_limit)
        finally:
            recorder.close()
        results.append(result)
        print(f"{args.policy} {i}: {result['distance']} m ({result['end']}, {result['seconds']}s)", flush=True)
        (args.output / f"{args.policy}.json").write_text(json.dumps(results))
    distances = [r["distance"] for r in results]
    print(f"{args.policy}: median {median(distances)} m, max {max(distances)} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description="RL in the real Hill Climb Racing app on the emulator")
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, default=Path("runs") / "game" / "train")
    parser.add_argument("--init", type=Path, default=Path("runs") / "first" / "best.json.gz")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs") / "game" / "train" / "best.json.gz")
    parser.add_argument("--policy", choices=("gas", "learned"), default="learned")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--epsilon", type=float, default=.15)
    parser.add_argument("--min-epsilon", type=float, default=.02)
    parser.add_argument("--decay", type=float, default=150)
    parser.add_argument("--replay", type=int, default=20000)
    parser.add_argument("--memory", type=int, default=200000)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--exam-limit", type=float, default=1800, help="seconds per exam run")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    {"train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
