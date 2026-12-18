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
from collections import deque
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn

import practice
import real
from game import Session
from practice import Practice
from real import ACTIONS, NAMES, RealHill, Recorder

STOP_FILE = Path(__file__).resolve().parent / "runs" / "game" / "STOP"
DEAD_RUNS = 3  # consecutive 0 m runs mean the game is frozen; exit so the supervisor reboots it
LOG_HEADER = ("episode", "distance_m", "end", "seconds", "steps", "epsilon", "transitions", "best_m",
              "wall_time", "start_m")

DIM = 12
NSTEP, GAMMA = 8, .975
BATCH, LR, TAU = 128, 5e-4, .005
EXPLORE = (.2, .2, .6)          # brake, coast, gas: random actions lean towards driving forward
EXPLORE_TICKS = 6
ELITE_MEMORY, ELITE_BATCH, ELITE_START = 60000, 32, 1000   # self-imitation replay of the best runs
ELITE_FLOOR = 134                  # must at least clear the 128-132 m climb
torch.set_num_threads(2)        # leave the CPU to the emulator


def features(f, prev_action):
    p = f["pitch"]
    clip = lambda v, lo, hi: max(lo, min(hi, v))  # noqa: E731
    x = [clip(f["speed"], -10, 30) / 15, math.sin(p), math.cos(p), clip(f["spin"], -6, 6) / 3,
         clip(f["grade0"], -1, 1), clip(f["grade5"], -1, 1), f["fuel"], float(f["grounded"]),
         clip(p, -2, 2) / 1.5, 0.0, 0.0, 0.0]
    x[9 + ACTIONS.index(prev_action)] = 1.0
    return np.asarray(x, dtype=np.float32)


def network():
    return nn.Sequential(nn.Linear(DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3))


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
            getattr(self, name)[:n] = data[name][:n]
        self.size, self.pos = n, int(data["pos"]) % self.capacity


class Agent:
    def __init__(self, output, memory=300000):
        self.output = output
        self.net, self.target = network(), network()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        self.replay = Replay(memory)
        self.elite = Replay(ELITE_MEMORY)
        self.recent = deque(maxlen=100)
        self.rng = np.random.default_rng(int(time.time()))
        self.episode, self.best, self.updates = 0, 0, 0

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
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10)
            self.opt.step()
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
                    "opt": self.opt.state_dict(), "episode": self.episode, "best": self.best,
                    "updates": self.updates, "reward_version": real.REWARD_VERSION}, temp)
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
        self.net.load_state_dict(data["net"])
        self.episode = data["episode"]
        if not resume:
            self.target.load_state_dict(data["net"])
            return True
        self.target.load_state_dict(data.get("target", data["net"]))
        if "opt" in data:
            self.opt.load_state_dict(data["opt"])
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
            f"Q[brake {qv[0]:5.2f} coast {qv[1]:5.2f} gas {qv[2]:5.2f}]"]


def play(env, agent, episode, kind, epsilon=0.0, learn=False, recorder=None, time_limit=None, rng=None,
         first=None, on_step=None):
    """first: features of an already-started run (wall practice); on_step(env, f) runs each tick."""
    f = env.reset() if first is None else first
    prev = 0
    x = features(f, prev)
    window, trace = deque(), []
    remaining = 0
    exploratory_action = 0
    # Keep epsilon as the long-run fraction of exploratory ticks, not the pulse start rate.
    pulse_start = epsilon / (EXPLORE_TICKS * (1 - epsilon) + epsilon)

    def emit(next_x, done):
        s, a, _ = window[0]
        g = sum(GAMMA ** j * r for j, (_, _, r) in enumerate(window))
        agent.replay.add(s, a, g, next_x, float(done), len(window))
        window.popleft()

    while not env.end:
        qv = agent.q(x)
        if not remaining and rng is not None and rng.random() < pulse_start:
            exploratory_action = rng.choices(ACTIONS, weights=EXPLORE)[0]
            remaining = EXPLORE_TICKS
        if remaining:
            action = exploratory_action
            remaining -= 1
        else:
            action = ACTIONS[int(qv.argmax())]
        if recorder is not None:
            recorder.write(env.frame, overlay(kind, episode, action, f, qv, max(agent.best, env.peak),
                                              epsilon, time.time() - env.t0))
        f, reward = env.step(action)
        if time_limit and time.time() - env.t0 > time_limit and not env.end:
            env.end = "time limit"
        next_x = features(f, action)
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
    return {"episode": episode, "distance": env.peak, "end": env.end,
            "seconds": round(time.time() - env.t0, 1), "steps": env.steps, "trace": trace}


def exam(args, env, agent):
    distances, ends = [], []
    for k in range(1, args.eval_runs + 1):
        recorder = Recorder(args.output / "video" / f"exam{agent.episode:05d}_{k}.mp4")
        try:
            result = play(env, agent, agent.episode, "EXAM", recorder=recorder, time_limit=args.exam_limit)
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
    print(f"EXAM after {agent.episode}: median {score} m, runs {distances} ({', '.join(ends)})"
          f"{'  NEW CHAMPION' if score > previous else ''}", flush=True)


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
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [int(r["distance_m"]) for r in csv.DictReader(file) if int(r.get("start_m") or 0) == 0]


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
    full_runs = full_run_distances(log_path)
    drill = Practice(args.output) if args.practice else None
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
            recorder = Recorder(args.output / "video" / f"ep{episode:05d}.mp4") if record else None
            start = agent.replay.pos
            try:
                result = play(env, agent, episode, kind, epsilon, True, recorder, args.time_limit, rng,
                              first=first, on_step=hook)
            finally:
                if recorder is not None:
                    recorder.close()
            if not start_m:
                full_runs.append(result["distance"])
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
                  f"{' | ELITE' if elite else ''}{f' | PRACTICE from {start_m} m' if start_m else ''}",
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
