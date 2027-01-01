"""Deep Q-Network agent for the real Hill Climb Racing app.

The tabular agent (real.py) splits the world into thousands of discrete bins, so every bin is
visited rarely and learning on a 10 Hz emulator is slow. Here a small neural network reads the
same vision features as continuous numbers and generalises between similar situations, so one
crash teaches the agent about all nearby pitch/speed combinations at once.

Algorithm: Double DQN, 8-step returns, Huber loss, soft target updates, uniform replay.
Rewards and episode ends come from real.RealHill (signed progress, wheelie penalty,
immediate flip termination, stuck/fuel/crash detection).
"""
import argparse
import csv
import json
import math
import random
import time
from collections import Counter, deque
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn

import coach
import notes
import practice
import real
from coach import Coach
from game import Session
from practice import Practice
from real import ACTIONS, NAMES, RealHill, Recorder

STOP_FILE = Path(__file__).resolve().parent / "runs" / "game" / "STOP"
DEAD_RUNS = 3  # consecutive 0 m runs mean the game is frozen; exit so the supervisor reboots it
LOG_HEADER = ("episode", "distance_m", "end", "seconds", "steps", "epsilon", "transitions", "best_m",
              "wall_time", "start_m")

BASE = 12                       # vision features; column BASE holds the track position in metres
DIM = BASE + 1
UNKNOWN = -1.0                  # position of transitions recorded before the track memory existed
MAP_STEP, MAP_CELLS = 10, 2000  # track memory: one learned vector per 10 m, up to 20 km
NSTEP, GAMMA = 8, .975
BATCH, LR, TAU = 128, 5e-4, .005
MAP_LR = 5e-5                   # the memory only moves on consistent evidence, not on a few noisy visits
WARMUP = 5000                   # a fresh Adam takes ~lr-sized steps on every weight; ramp lr up to avoid a policy shock
ROLLBACK_RATIO = .5             # two exams below half the champion's score in a row -> reload the champion
EXPLORE = (.2, .2, .6)          # brake, coast, gas: random actions lean towards driving forward
EXPLORE_TICKS = 6
ELITE_MEMORY, ELITE_BATCH, ELITE_START = 60000, 32, 1000   # self-imitation replay of the best runs
ELITE_FLOOR = 134                  # must at least clear the 128-132 m climb
# Learning from failure: where many recent runs die, explore hard just before that spot
HOT_RECENT, HOT_BIN, HOT_DEATHS, HOT_RATE = 300, 10, 4, .15
HOT_BEFORE, HOT_AFTER, HOT_EPSILON = 30, 10, .12   # .3 over 50 m doubled the deaths at the spot itself
# Anti-flip shield (v12): from 500 Big Finger traces, holding gas at >= 1.2 rad nose-up flipped within
# 2.5 s in 24-37% of cases vs 5-8% when braking, which also lowered the nose fastest. Above this pitch
# gas becomes brake; replay stores the action actually taken so the network learns the correction.
# v12.1: the 1.15 shield released as the nose dipped and the policy re-pressed gas; 600 traces show gas at
# 1.0-1.15 rad with the nose falling flips 15-19% vs 4-5% braking. So trigger at 1.0 and, once triggered,
# hold off the gas (coast) until the nose is back below SHIELD_RELEASE.
SHIELD_PITCH, SHIELD_RELEASE = 1.0, 0.85
# v18.4: the shield now brakes on coast too. 1,500 traces at 1.0-1.4 rad: coasting flipped within 2.5 s
# 6.1% (nose rising) / 10.4% (falling) vs braking 3.1% / 6.9%. Ep 9175 hit the 843 m wall at speed,
# coasted at 1.3 rad and went over.
# Course notes (v13): share of training runs that obey the learned speed caps; the rest keep testing
# fast approaches so a cap that stops paying off is dropped when the notes are rebuilt.
# v13.1: off. 700 runs with caps: median 845 -> 800 m and >900 m share 15% -> 4%; a slow approach saves
# the 800 m crest but then stalls on the 840 m wall ("stuck" at 844 m). Speed is not separable per spot.
GOVERN_SHARE = 0.0


def shield(action, f, latched=False, brake_coast=False):
    """Returns (action, latched)."""
    p = f["pitch"]
    if p >= SHIELD_PITCH:
        return (-1 if brake_coast or action == 1 else action), True
    if latched and p >= SHIELD_RELEASE:
        return (0 if action == 1 else action), True
    return action, False


# v18 keep moving: at the 840 m hill the network sat at 0 m/s on a 20-27 degree slope with all three
# Q-values equal (-1.45..-1.57) and coasted until the 25 s stuck rule ended the run.
# v18.2: pushing the gas while stalled on that slope only stood the truck up into a backflip (video of
# ep 9140: 0 m/s, nose 0.6 -> 1.0 -> over). The runs that did pass (e.g. ep 8380) coasted back into the
# flat dip, took a full-gas run-up from there and let momentum carry them up. So a stalled truck on the
# ground coasts while nose-up on a slope and drives forward once level; if it cannot roll back within
# WEDGED_SECONDS it pushes anyway. The anti-flip shield is applied afterwards; replay stores the action.
# v18.3: gas as soon as the nose was level left only a 1-2 m run-up (ep 9161/9164: 1.4 m/s into the wall,
# then over backwards). Once level it now reverses BACK_SECONDS further into the dip, then charges with
# full gas until the nose reaches the wall (CLIMB_PITCH), a new metre shows, or CHARGE_SECONDS pass.
STALL_SECONDS, WEDGED_SECONDS, RUNUP_PITCH = 1.5, 8.0, 0.3
BACK_SECONDS, CHARGE_SECONDS = 1.5, 6.0
FORWARD_SPEED = 1.5   # m/s; slower than this (or rolling back) without a new HUD metre counts as stalled
# v18.1 climb assist: 892 runs reaching the 840 m hill, scored by the gas share while climbing slowly
# (pitch 0.3-0.95, 0.5-8 m/s): <25% gas passed 11% (68% stuck), 50-75% passed 45%, >75% crashed 52%.
# So on a slow grounded climb hold the gas while the nose is below CLIMB_PITCH; above it the network
# decides and the shield (brake >= 1.0, coast until < 0.85) trims the nose, giving pulsed gas.
CLIMB_PITCH, CLIMB_MIN_PITCH, CLIMB_SPEED = 0.8, 0.3, 6.0
# v18.5 A/B: v18.2 (no back-up) passed the hill 5/13, v18.3 (1.5 s back-up) 3/11, v18.4 (+ shield brakes
# on coast) 2/16 - too few to tell apart. Each training episode now draws both settings at random and
# stores them in its trace ("variant") so `python ab.py` can compare them on hundreds of runs.
VARIANTS = {"back_seconds": (0.0, BACK_SECONDS), "brake_coast": (False, True)}
# v19: back to the best measured setup (v12.1, eps 5925-7260: hill pass 52%, 6.7% of runs past 1000 m).
# Every rule added since lowered the hill pass rate (v13 27%, v14 23%, v16 10%, v18.x 18-24%), so the
# keep-moving rules are off, the shield brakes gas only, and training no longer draws A/B variants.
FORWARD_RULES = False


def draw_variant(rng):
    return {k: rng.choice(v) for k, v in VARIANTS.items()}


class Forward:
    def __init__(self, back_seconds=BACK_SECONDS, climb_pitch=CLIMB_PITCH):
        self.best, self.moved, self.level, self.charge = -1, None, None, None
        self.back_seconds, self.climb_pitch = back_seconds, climb_pitch

    def __call__(self, action, f, now):
        new = self.moved is None or f["distance"] > self.best
        if self.charge is not None:
            if new or f["pitch"] >= self.climb_pitch or now - self.charge > CHARGE_SECONDS:
                self.charge = None
            else:
                return 1 if f["grounded"] else action
        if new or f["speed"] > FORWARD_SPEED:
            self.best, self.moved, self.level = max(self.best, f["distance"]), now, None
            climbing = CLIMB_MIN_PITCH <= f["pitch"] < self.climb_pitch and 0 <= f["speed"] < CLIMB_SPEED
            return 1 if climbing and f["grounded"] else action
        stalled = now - self.moved
        if stalled < STALL_SECONDS or not f["grounded"]:
            return action
        if self.level is None:
            if f["pitch"] >= RUNUP_PITCH and stalled < WEDGED_SECONDS:
                return 0
            self.level = now
        if now - self.level < self.back_seconds:
            return -1
        self.charge, self.level = now, None
        return 1


torch.set_num_threads(2)        # leave the CPU to the emulator


def features(f, prev_action, position=UNKNOWN):
    p = f["pitch"]
    clip = lambda v, lo, hi: max(lo, min(hi, v))  # noqa: E731
    x = [clip(f["speed"], -10, 30) / 15, math.sin(p), math.cos(p), clip(f["spin"], -6, 6) / 3,
         clip(f["grade0"], -1, 1), clip(f["grade5"], -1, 1), f["fuel"], float(f["grounded"]),
         clip(p, -2, 2) / 1.5, 0.0, 0.0, 0.0, position]
    x[9 + ACTIONS.index(prev_action)] = 1.0
    return np.asarray(x, dtype=np.float32)


def network():
    return nn.Sequential(nn.Linear(BASE, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3))


class QNet(nn.Module):
    """Vision MLP plus a track memory, like a driver who remembers the course.

    The memory adds a learned vector (interpolated between 10 m cells) to the first hidden
    layer, so the policy can learn "ease off before the 755 m crest" without changing how it
    drives anywhere else. It starts at zero, so a migrated policy behaves exactly as before,
    and cells beyond the explored track stay zero, leaving new ground to the vision features.
    """

    def __init__(self):
        super().__init__()
        self.body = network()
        self.map = nn.Embedding(MAP_CELLS + 1, 128)
        nn.init.zeros_(self.map.weight)

    def forward(self, x):
        pos = x[:, BASE]
        cell = (pos.clamp(min=0) / MAP_STEP).clamp(max=MAP_CELLS - 1e-3)
        i = cell.floor().long()
        w = (cell - i)[:, None]
        memory = (1 - w) * self.map(i) + w * self.map(i + 1)
        h = self.body[0](x[:, :BASE]) + memory * (pos >= 0).float()[:, None]
        return self.body[1:](h)


def upgrade_state(state):
    """Maps a pre-track-memory checkpoint onto QNet (same policy, empty memory)."""
    if "map.weight" in state:
        return state, False
    new = {f"body.{k}": v for k, v in state.items()}
    new["map.weight"] = torch.zeros(MAP_CELLS + 1, 128)
    return new, True


def hotspots(runs):
    """Death spots of recent full runs: 10 m bins where many runs end and few get past.

    runs: (distance, end) pairs, oldest first. Returns the bin starts in metres.
    """
    recent = runs[-HOT_RECENT:]
    deaths = Counter(d // HOT_BIN for d, end in recent if end != "time limit" and d > 0)
    hot = []
    for b, n in deaths.items():
        reached = sum(d >= b * HOT_BIN for d, _ in recent)
        if n >= HOT_DEATHS and n / reached >= HOT_RATE:
            hot.append(b * HOT_BIN)
    return sorted(hot)


def near_hotspot(position, hot):
    return any(h - HOT_BEFORE <= position <= h + HOT_AFTER for h in hot)


class Replay:
    def __init__(self, capacity):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.s = np.zeros((capacity, DIM), np.float32)
        self.s2 = np.zeros((capacity, DIM), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.g = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.k = np.zeros(capacity, np.float32)

    def add(self, s, a, g, s2, done, k):
        i = self.pos
        self.s[i], self.a[i], self.g[i], self.s2[i], self.done[i], self.k[i] = s, a, g, s2, done, k
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def take(self, start, stop):
        """Copies transitions [start, stop) (no wrap-around) as a dict for another buffer."""
        return {name: getattr(self, name)[start:stop].copy() for name in ("s", "a", "g", "s2", "done", "k")}

    def extend(self, batch):
        for i in range(len(batch["a"])):
            self.add(*(batch[name][i] for name in ("s", "a", "g", "s2", "done", "k")))

    def sample(self, n, rng):
        idx = rng.integers(0, self.size, n)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.g[idx]),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.done[idx]), torch.from_numpy(self.k[idx]))

    def save(self, path):
        np.savez(path, s=self.s[:self.size], s2=self.s2[:self.size], a=self.a[:self.size], g=self.g[:self.size],
                 done=self.done[:self.size], k=self.k[:self.size], pos=self.pos)

    def load(self, path):
        data = np.load(path)
        n = min(len(data["a"]), self.capacity)
        for name in ("s", "s2", "a", "g", "done", "k"):
            values = data[name][:n]
            if name in ("s", "s2") and values.shape[1] == BASE:   # saved before the track memory
                values = np.concatenate([values, np.full((n, 1), UNKNOWN, np.float32)], axis=1)
            getattr(self, name)[:n] = values
        self.size, self.pos = n, int(data["pos"]) % self.capacity


class Agent:
    def __init__(self, output, memory=300000):
        self.output = output
        self.net, self.target = QNet(), QNet()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.body.parameters(), lr=LR)
        self.map_opt = torch.optim.Adam(self.net.map.parameters(), lr=MAP_LR)
        self.replay = Replay(memory)
        self.elite = Replay(ELITE_MEMORY)
        self.recent = deque(maxlen=100)
        self.rng = np.random.default_rng(int(time.time()))
        self.episode, self.best, self.updates = 0, 0, 0
        self.warm = WARMUP
        self.caps = {}          # course notes: learned approach-speed caps, rebuilt at every trainer start

    def fresh_optimizers(self):
        self.opt = torch.optim.Adam(self.net.body.parameters(), lr=LR)
        self.map_opt = torch.optim.Adam(self.net.map.parameters(), lr=MAP_LR)
        self.warm = WARMUP

    def restore(self, path):
        """Self-healing: go back to a known-good policy but keep every experience gathered since."""
        net, _ = upgrade_state(torch.load(path, weights_only=True)["net"])
        self.net.load_state_dict(net)
        self.target.load_state_dict(net)
        self.fresh_optimizers()

    def q(self, x):
        with torch.no_grad():
            return self.net(torch.from_numpy(x)[None])[0].numpy()

    def act(self, x):
        return ACTIONS[int(self.q(x).argmax())]

    def learn(self, n=1):
        if self.replay.size < 2000:
            return None
        loss = None
        for _ in range(n):
            if self.elite.size >= ELITE_START:
                main = self.replay.sample(BATCH - ELITE_BATCH, self.rng)
                good = self.elite.sample(ELITE_BATCH, self.rng)
                s, a, g, s2, done, k = (torch.cat(pair) for pair in zip(main, good))
            else:
                s, a, g, s2, done, k = self.replay.sample(BATCH, self.rng)
            with torch.no_grad():
                best = self.net(s2).argmax(1, keepdim=True)          # Double DQN: online net picks,
                future = self.target(s2).gather(1, best).squeeze(1)  # target net evaluates
                y = g + (GAMMA ** k) * (1 - done) * future
            pred = self.net(s).gather(1, a[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            if self.warm > 0:
                scale = 1 - self.warm / WARMUP
                self.opt.param_groups[0]["lr"], self.map_opt.param_groups[0]["lr"] = LR * scale, MAP_LR * scale
                self.warm -= 1
            self.opt.zero_grad()
            self.map_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10)
            self.opt.step()
            self.map_opt.step()
            with torch.no_grad():
                for p, tp in zip(self.net.parameters(), self.target.parameters()):
                    tp.mul_(1 - TAU).add_(TAU * p)
            self.updates += 1
        return float(loss.detach())

    def elite_threshold(self):
        recent = sorted(self.recent)
        return max(ELITE_FLOOR, recent[int(len(recent) * .8)] if len(recent) >= 20 else 0)

    def remember(self, distance, start, stop):
        """Self-imitation: episodes that beat most recent runs are kept and replayed more often."""
        threshold = self.elite_threshold()
        self.recent.append(distance)
        if distance > threshold and start < stop:
            self.elite.extend(self.replay.take(start, stop))
            return True
        return False

    def save(self, name="latest"):
        temp = self.output / f"{name}.tmp"
        torch.save({"net": self.net.state_dict(), "target": self.target.state_dict(),
                    "opt": self.opt.state_dict(), "map_opt": self.map_opt.state_dict(),
                    "episode": self.episode, "best": self.best,
                    "updates": self.updates, "warm": self.warm, "reward_version": real.REWARD_VERSION}, temp)
        temp.replace(self.output / f"{name}.pt")
        if name == "latest":
            self.replay.save(self.output / "replay.tmp.npz")
            (self.output / "replay.tmp.npz").replace(self.output / "replay.npz")
            self.elite.save(self.output / "elite.tmp.npz")
            (self.output / "elite.tmp.npz").replace(self.output / "elite.npz")

    def load(self, path: Path | None = None, *, resume: bool = True) -> bool:
        path = path or self.output / "latest.pt"
        if not path.exists():
            return False
        data = torch.load(path, weights_only=True)
        if resume and data.get("reward_version") != real.REWARD_VERSION:
            raise ValueError(f"{path}: incompatible reward version; use --warm-start with a new --output folder")
        net, _ = upgrade_state(data["net"])
        self.net.load_state_dict(net)
        self.episode = data["episode"]
        if not resume:
            self.target.load_state_dict(net)
            return True
        self.target.load_state_dict(upgrade_state(data.get("target", data["net"]))[0])
        if "opt" in data:   # body optimizer: the same parameter list before and after the track memory
            try:
                self.opt.load_state_dict(data["opt"])
                self.warm = data.get("warm", 0)
            except ValueError:   # saved while body and memory shared one optimizer
                pass
        if "map_opt" in data:
            self.map_opt.load_state_dict(data["map_opt"])
        self.best, self.updates = data["best"], data.get("updates", 0)
        if path.name == "latest.pt" and (self.output / "replay.npz").exists():
            self.replay.load(self.output / "replay.npz")
            if (self.output / "elite.npz").exists():
                self.elite.load(self.output / "elite.npz")
        return True


def overlay(kind, episode, action, f, qv, best, epsilon, elapsed):
    return [f"{kind} #{episode:<4} {NAMES[action]:<5} t={elapsed:5.1f}s  dist {f['distance']:>5} m  "
            f"best {best:>5} m  explore {epsilon:4.0%}  [DQN]",
            f"speed {f['speed']:5.1f} m/s  pitch {math.degrees(f['pitch']):5.0f}deg  fuel {f['fuel']:4.0%}  "
                        + (f"Q[brake {qv[0]:5.2f} coast {qv[1]:5.2f} gas {qv[2]:5.2f}]" if qv is not None else "rule pilot")]


def play(env, agent, episode, kind, epsilon=0.0, learn=False, recorder=None, time_limit=None, rng=None,
         first=None, on_step=None, hot=(), governed=False, variant=None):
    """first: features of an already-started run (wall practice); on_step(env, f) runs each tick.
    hot: death spots (metres); training explores at HOT_EPSILON just before them.
    governed: apply the course-notes speed caps (agent.caps).
    variant: stall/shield settings under A/B test (see VARIANTS); None uses the defaults."""
    variant = variant or {}
    f = env.reset() if first is None else first
    prev = 0
    x = features(f, prev, env.position)
    window, trace = deque(), []
    remaining = 0
    exploratory_action = 0
    latched = False
    forward = Forward(variant.get("back_seconds", BACK_SECONDS), variant.get("climb_pitch", CLIMB_PITCH)) \
        if variant.get("forward", FORWARD_RULES) else None
    brake_coast = variant.get("brake_coast", False)
    # Keep epsilon as the long-run fraction of exploratory ticks, not the pulse start rate.
    pulse_rate = lambda e: e / (EXPLORE_TICKS * (1 - e) + e)  # noqa: E731
    pulse_start, hot_start = pulse_rate(epsilon), pulse_rate(max(epsilon, HOT_EPSILON))

    def emit(next_x, done):
        s, a, _ = window[0]
        g = sum(GAMMA ** j * r for j, (_, _, r) in enumerate(window))
        agent.replay.add(s, a, g, next_x, float(done), len(window))
        window.popleft()

    while not env.end:
        qv = agent.q(x)
        if not remaining and rng is not None:
            hot_zone = near_hotspot(env.position, hot)
            if rng.random() < (hot_start if hot_zone else pulse_start):
                # near a death spot every pedal is a candidate fix; elsewhere lean towards gas
                exploratory_action = rng.choices(ACTIONS, weights=(1, 1, 1) if hot_zone else EXPLORE)[0]
                remaining = EXPLORE_TICKS
        if remaining:
            action = exploratory_action
            remaining -= 1
        else:
            action = ACTIONS[int(qv.argmax())]
        if governed:
            action = notes.govern(action, f, env.position, agent.caps)
        if forward is not None:
            action = forward(action, f, time.time())
        action, latched = shield(action, f, latched, brake_coast)
        if recorder is not None:
            recorder.write(env.frame, overlay(kind, episode, action, f, qv, max(agent.best, env.peak),
                                              epsilon, time.time() - env.t0))
        f, reward = env.step(action)
        if time_limit and time.time() - env.t0 > time_limit and not env.end:
            env.end = "time limit"
        next_x = features(f, action, env.position)
        if learn:
            window.append((x, ACTIONS.index(action), reward))
            if env.end:
                terminal = env.end != "time limit"
                while window:
                    emit(next_x, terminal)
            elif len(window) == NSTEP:
                emit(next_x, False)
            if env.steps % 2 == 0:
                agent.learn(1)
        trace.append((round(time.time() - env.t0, 2), f["distance"], action, round(f["pitch"], 3),
                      round(f["speed"], 2), round(f["fuel"], 3)))
        if on_step is not None and not env.end:
            on_step(env, f)
        x, prev = next_x, action
        if real.HEARTBEAT is not None and env.steps % 50 == 0:
            real.HEARTBEAT.touch()
    env.session.emu.release()
    return {"episode": episode, "distance": env.peak, "end": env.end, "governed": bool(governed and agent.caps),
            "seconds": round(time.time() - env.t0, 1), "steps": env.steps, "variant": variant, "trace": trace}


def exam(args, env, agent):
    distances, ends = [], []
    coach_ = getattr(agent, "coach", None) or Coach(args.output)
    strategy = coach_.best()
    for k in range(1, args.eval_runs + 1):
        recorder = Recorder(args.output / "video" / f"exam{agent.episode:05d}_{k}.mp4")
        try:
            result = play(env, agent, agent.episode, "EXAM", recorder=recorder, time_limit=args.exam_limit,
                          variant=coach.STRATEGIES[strategy])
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
        writer.writerow((agent.episode, score, max(distances), " ".join(map(str, distances)), ";".join(ends),
                         time.strftime("%Y-%m-%d %H:%M:%S")))
    meta = args.output / "champion.json"
    previous = json.loads(meta.read_text())["score"] if meta.exists() else -1
    if score > previous:
        agent.save("champion")
        meta.write_text(json.dumps({"episode": agent.episode, "score": score, "distances": distances}))
    print(f"EXAM after {agent.episode} ({strategy}): median {score} m, runs {distances} ({', '.join(ends)})"
          f"{'  NEW CHAMPION' if score > previous else ''}", flush=True)
    if should_roll_back(path, args.output / "rollback.json", previous):
        agent.restore(args.output / "champion.pt")
        (args.output / "rollback.json").write_text(json.dumps({"episode": agent.episode, "champion": previous}))
        agent.save()
        print(f"ROLLBACK after {agent.episode}: two exams below {ROLLBACK_RATIO:.0%} of the champion's "
              f"{previous} m; reloaded the champion policy and kept all experience", flush=True)


def should_roll_back(exams_path, marker, champion):
    if champion <= 0:
        return False
    since = json.loads(marker.read_text())["episode"] if marker.exists() else -1
    with exams_path.open(newline="", encoding="utf-8") as file:
        scores = [float(r["median_m"]) for r in csv.DictReader(file) if int(r["episode"]) > since]
    return len(scores) >= 2 and all(s < ROLLBACK_RATIO * champion for s in scores[-2:])


def log_path_for(args):
    return args.output / "episodes.csv"


def seed_elite(agent, log_path):
    """Rebuilds the elite memory from past episodes; episodes.csv records the replay size after each one."""
    if not log_path.exists():
        return
    previous = 0
    with log_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            stop = int(row["transitions"])
            if stop > agent.replay.size or stop < previous:
                break                       # replay wrapped or was reset: the mapping is no longer exact
            agent.remember(int(row["distance_m"]), previous, stop)
            previous = stop


def migrate_log(path):
    """Adds the start_m column (0 = full run from the start line) to logs written before practice."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    if not rows or rows[0] == list(LOG_HEADER):
        return
    if rows[0] != list(LOG_HEADER[:-1]):
        raise SystemExit(f"{path}: unexpected header {rows[0]}")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(LOG_HEADER)
        writer.writerows(row + ["0"] for row in rows[1:])
    temp.replace(path)


def full_run_distances(path):
    return [d for d, _ in full_run_ends(path)]


def full_run_ends(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [(int(r["distance_m"]), r.get("end", "")) for r in csv.DictReader(file)
                if int(r.get("start_m") or 0) == 0]


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "traces").mkdir(exist_ok=True)
    real.HEARTBEAT = args.output / "heartbeat"
    real.HEARTBEAT.touch()
    agent = Agent(args.output, args.memory)
    log_path = log_path_for(args)
    if agent.load():
        print(f"resumed at episode {agent.episode} ({agent.replay.size} transitions)", flush=True)
    elif args.warm_start is not None:
        if log_path.exists():
            raise SystemExit(f"{args.output} already contains training history; choose a fresh --output folder")
        if not agent.load(args.warm_start, resume=False):
            raise SystemExit(f"no warm-start checkpoint at {args.warm_start}")
        agent.save()
        print(f"warm-started from {args.warm_start} at episode {agent.episode}; replay and records reset",
              flush=True)
    if not agent.elite.size:
        seed_elite(agent, log_path)
    print(f"DQN exploration: {EXPLORE_TICKS}-tick pulses starting episode {agent.episode + 1}; "
          f"elite replay {agent.elite.size} transitions", flush=True)
    env = RealHill(Session())
    rng = random.Random(int(time.time()))
    migrate_log(log_path)
    runs = full_run_ends(log_path)
    full_runs = [d for d, _ in runs]
    print(f"death spots (explored at {HOT_EPSILON:.0%} from {HOT_BEFORE} m before): {hotspots(runs)}", flush=True)
    agent.caps = notes.speed_caps(notes.load_runs(args.output), hotspots(runs))
    print("course notes (spot: approach window, max m/s): "
          + (", ".join(f"{w} m: {s}-{e} m <= {c}" for w, (s, e, c) in sorted(agent.caps.items())) or "none"),
          flush=True)
    drill = Practice(args.output) if args.practice else None
    agent.coach = Coach(args.output)
    print(f"coach: wall {agent.coach.wall} m, passes/tries {agent.coach.summary()}", flush=True)
    new_log = not log_path.exists()
    dead = 0
    with log_path.open("a", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        if new_log:
            writer.writerow(LOG_HEADER)
        for _ in range(args.episodes):
            if STOP_FILE.exists():
                print("STOP file found: exiting between episodes", flush=True)
                break
            agent.episode += 1
            episode = agent.episode
            epsilon = max(args.min_epsilon, args.epsilon * math.exp(-episode / args.decay))
            record = episode == 1 or episode % args.record_every == 0
            first, start_m, hook = None, 0, None
            if drill is not None:
                drill.update(full_runs)
                if drill.ready() and rng.random() < practice.SHARE:
                    first = env.reset_from(practice.SNAPSHOT, drill.state["distance"])
                    if first is None:
                        drill.discard()
                    else:
                        drill.used()
                        start_m = drill.state["distance"]
                        epsilon = max(epsilon, practice.EPSILON)
                else:
                    def hook(env, f):
                        if drill.wants_snapshot(env.peak, f) and env.save_snapshot(practice.SNAPSHOT):
                            drill.saved(env.peak)
                            print(f"wall practice: snapshot at {env.peak} m before the {drill.wall} m wall",
                                  flush=True)
            kind = "PRACTICE" if start_m else "TRAIN"
            strategy = agent.coach.pick(rng)
            recorder = Recorder(args.output / "video" / f"ep{episode:05d}.mp4") if record else None
            start = agent.replay.pos
            try:
                result = play(env, agent, episode, kind, epsilon, True, recorder, args.time_limit, rng,
                              first=first, on_step=hook, hot=hotspots(runs),
                              governed=rng.random() < GOVERN_SHARE, variant=coach.STRATEGIES[strategy])
            finally:
                if recorder is not None:
                    recorder.close()
            result["strategy"] = strategy
            outcome = None
            if not start_m:
                full_runs.append(result["distance"])
                runs.append((result["distance"], result["end"]))
                outcome = agent.coach.record(strategy, result["distance"])
            result["start_m"] = start_m
            elite = agent.remember(result["distance"], start, agent.replay.pos)
            loss = agent.learn(args.updates)     # extra replay while the game reloads
            new_best = result["distance"] > agent.best
            agent.best = max(agent.best, result["distance"])
            writer.writerow((episode, result["distance"], result["end"], result["seconds"], result["steps"],
                             round(epsilon, 4), agent.replay.size, agent.best, time.strftime("%Y-%m-%d %H:%M:%S"),
                             start_m))
            log.flush()
            (args.output / "traces" / f"ep{episode:05d}.json").write_text(json.dumps(result))
            agent.save()
            if new_best:
                agent.save("best")
            print(f"{episode:>5} | {result['distance']:>5} m | {result['end']:<11} | {result['seconds']:>6.1f}s | "
                  f"explore {epsilon:4.0%} | best {agent.best} m | loss {loss if loss is None else round(loss, 4)}"
                  f"{' | ELITE' if elite else ''}{f' | PRACTICE from {start_m} m' if start_m else ''}"
                  f" | {strategy}{'' if outcome is None else (' PASSED' if outcome else ' failed')}"
                  f" wall {agent.coach.wall}",
                  flush=True)
            if args.eval_every and episode % args.eval_every == 0:
                exam(args, env, agent)
            dead = dead + 1 if result["distance"] == 0 else 0
            if dead >= DEAD_RUNS:
                raise SystemExit(f"{dead} runs in a row ended at 0 m: the game looks frozen")


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    agent = Agent(args.output, 1)
    if not agent.load(args.checkpoint, resume=False):
        raise SystemExit(f"no checkpoint at {args.checkpoint}")
    env = RealHill(Session())
    results = []
    for i in range(1, args.episodes + 1):
        recorder = Recorder(args.output / f"dqn-{i:03d}.mp4")
        try:
            result = play(env, agent, i, "EVAL DQN", recorder=recorder, time_limit=args.time_limit)
        finally:
            recorder.close()
        results.append(result)
        print(f"dqn {i}: {result['distance']} m ({result['end']}, {result['seconds']}s)", flush=True)
        (args.output / "dqn.json").write_text(json.dumps(results))
    distances = [r["distance"] for r in results]
    print(f"dqn: median {median(distances)} m, max {max(distances)} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Deep Q-Network agent for the real game on the emulator")
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, default=Path("runs") / "game" / "dqn")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs") / "game" / "dqn" / "champion.pt")
    parser.add_argument("--warm-start", type=Path, help="start a fresh training run from a saved policy")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--epsilon", type=float, default=.5)
    parser.add_argument("--min-epsilon", type=float, default=.03)
    parser.add_argument("--decay", type=float, default=80)
    parser.add_argument("--updates", type=int, default=200, help="replay updates between episodes")
    parser.add_argument("--memory", type=int, default=300000)
    parser.add_argument("--record-every", type=int, default=10)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--exam-limit", type=float, default=1800, help="seconds per exam run")
    parser.add_argument("--practice", action="store_true",
                        help="restart some training episodes from a wall snapshot (freezes the game "
                             "under -gpu host on Windows, so it is off by default)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.warm_start is not None and args.command != "train":
        parser.error("--warm-start is only available for train")
    {"train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
