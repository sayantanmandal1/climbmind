import argparse
import csv
import gzip
import json
import math
import random
from pathlib import Path
from statistics import median

DT = 0.1
TARGET = 600
ACTIONS = (-1, 0, 1)
TRAIN_SEEDS = 4096
VALIDATION_SEEDS = tuple(range(10_000, 10_012))
TEST_SEEDS = tuple(range(20_000, 20_024))


def clamp(value, low, high):
    return max(low, min(high, value))


class Hill:
    def __init__(self, seed, target=TARGET):
        rng = random.Random(seed)
        self.target = target
        self.terrain = [(a, w, rng.uniform(-math.pi, math.pi))
                        for a, w in [(5, .074), (2.1, .143), (.8, .229)]]
        self.cans = [rng.randint(52, 65)]
        while self.cans[-1] < target:
            self.cans.append(self.cans[-1] + rng.randint(55, 80))
        self.origin = self.height(0)
        self.x = self.speed = self.vy = self.pitch = self.spin = 0.0
        self.y = self.origin
        self.fuel, self.peak, self.ticks, self.next_can = 1.0, 0.0, 0, 0
        self.grounded = True
        self.end = ""

    def height(self, x):
        return sum(a * math.sin(w * x + phase) for a, w, phase in self.terrain)

    def grade(self, x):
        return (self.height(x + 1.2) - self.height(x - 1.2)) / 2.4

    def observation(self):
        values = (self.speed, self.pitch, self.spin, self.grade(self.x),
                  self.grade(self.x + 5), self.fuel)
        cuts = ((0, 4, 8, 12, 16, 20), (-.8, -.4, -.15, .15, .4, .8),
                (-.8, -.25, .25, .8), (-.48, -.2, .2, .48),
                (-.48, -.2, .2, .48), (.2, .45))
        bins = [sum(v > cut for cut in thresholds) for v, thresholds in zip(values, cuts)]
        return "".join(map(str, (*bins, int(self.grounded))))

    def step(self, action):
        old_x = self.x
        slope = self.grade(self.x)
        if self.grounded:
            motor = 5.3 if action == 1 else (-8.0 if action == -1 else 0)
            self.speed += DT * (motor - 6.7 * slope - .020 * self.speed * abs(self.speed))
        self.speed = clamp(self.speed, -4, 24)
        self.x = max(0, self.x + self.speed * DT)
        ground = self.height(self.x)
        target = math.atan(self.grade(self.x))
        if self.grounded:
            self.vy = self.speed * slope
            self.spin += DT * (17 * (target - self.pitch) - 5.0 * self.spin +
                               (.50 if action == 1 else -.25 if action == -1 else 0))
        else:
            self.spin += DT * (.95 * action - .37 * self.spin)
        self.pitch += DT * self.spin
        self.y += DT * self.vy - 4.9 * DT**2
        self.vy -= 9.8 * DT
        self.grounded = self.y <= ground
        if self.grounded:
            if abs(self.pitch - target) > 1.02:
                self.end = "bad landing"
            self.y = ground
            self.vy = 0
        self.fuel -= DT * (.0055 + .003 * (action == 1))
        if self.next_can < len(self.cans) and old_x < self.cans[self.next_can] <= self.x:
            if self.y - ground < 1.8:
                self.fuel = 1.0
            self.next_can += 1
        self.ticks += 1
        gain = max(0, self.x - self.peak)
        self.peak = max(self.peak, self.x)
        if not self.end:
            if self.fuel <= 0:
                self.end = "out of fuel"
            elif self.peak >= self.target:
                self.end = "target reached"
            elif self.ticks >= max(1400, self.target * 2):
                self.end = "time limit"
        reward = gain * .12 - .035 + (-7 if self.end in {"out of fuel", "bad landing"} else 0)
        return reward


def run(seed, policy, capture=False, learn=None, target=TARGET):
    env = Hill(seed, target)
    frames = []
    while not env.end:
        state = env.observation()
        action = policy(state)
        reward = env.step(action)
        if capture:
            frames.append([round(v, 3) for v in (env.x, env.y, env.pitch, env.fuel, env.speed)] + [action])
        if learn is not None:
            learn(state, action, reward, env.observation(), bool(env.end))
    result = {"seed": seed, "distance": round(env.peak, 2), "end": env.end, "ticks": env.ticks}
    if capture:
        result.update(frames=frames, terrain=[round(env.height(x), 3) for x in range(target + 40)],
                      cans=env.cans)
    return result


def greedy(q, state):
    row = q.get(state)
    return ACTIONS[max((2, 1, 0), key=row.__getitem__)] if row is not None else 1


def assess(policy, seeds):
    results = [run(seed, policy) for seed in seeds]
    return median(r["distance"] for r in results), sum(r["end"] == "target reached" for r in results)


def checkpoint(path, **data):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def read_checkpoint(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def train(args):
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.json.gz"
    best = directory / "best.json.gz"
    if latest.exists() and not args.resume:
        raise SystemExit("Training output already exists. Use --resume or choose a new directory.")
    if args.resume:
        saved = read_checkpoint(latest)
        q, start, best_score = saved["q"], saved["episode"], tuple(saved["best_score"])
    else:
        q, start, best_score = {}, 0, (-1, -1.0)
        baseline = assess(lambda _state: 1, VALIDATION_SEEDS)
        print(f"Validation gas-only: median={baseline[0]} m, target={baseline[1]}/{len(VALIDATION_SEEDS)}", flush=True)

    def learn(state, action, reward, next_state, done):
        row = q.setdefault(state, [0.0, 0.0, 0.0])
        future = 0.0 if done else max(q.get(next_state, (0.0, 0.0, 0.0)))
        i = ACTIONS.index(action)
        row[i] += .16 * (reward + .975 * future - row[i])

    with (directory / "progress.csv").open("a" if args.resume else "w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        if not args.resume:
            writer.writerow(("episode", "epsilon", "validation_median_m", "validation_successes", "states"))
        for episode in range(start + 1, args.episodes + 1):
            rng = random.Random(39173 + episode)
            epsilon = max(.035, .9 * math.exp(-episode / 3800))
            seed = rng.randrange(TRAIN_SEEDS)

            def policy(state):
                return rng.choice(ACTIONS) if rng.random() < epsilon else greedy(q, state)

            run(seed, policy, learn=learn)
            if episode == 1 or episode % args.interval == 0 or episode == args.episodes:
                distance, completed = assess(lambda state: greedy(q, state), VALIDATION_SEEDS)
                score = (completed, distance)
                if score > best_score:
                    best_score = score
                    checkpoint(best, episode=episode, q=q, best_score=best_score)
                checkpoint(latest, episode=episode, q=q, best_score=best_score)
                writer.writerow((episode, round(epsilon, 4), distance, completed, len(q)))
                log.flush()
                print(f"{episode:>7} | explore {epsilon:5.1%} | median {distance:7.2f} m | "
                      f"target {completed}/{len(VALIDATION_SEEDS)} | states {len(q)}", flush=True)


def evaluate(args):
    saved = read_checkpoint(args.output / "best.json.gz")
    q = saved["q"]
    baseline = [run(seed, lambda _state: 1) for seed in TEST_SEEDS]
    learned = [run(seed, lambda state: greedy(q, state)) for seed in TEST_SEEDS]
    for label, results in (("gas-only", baseline), ("learned", learned)):
        print(f"{label}: median={median(r['distance'] for r in results)} m, "
              f"max={max(r['distance'] for r in results)} m, "
              f"target={sum(r['end'] == 'target reached' for r in results)}/{len(results)}")
    demo_seed = TEST_SEEDS[0]
    report = {"episode": saved["episode"], "target": TARGET, "dt": DT,
              "test": {"baseline": baseline, "learned": learned},
              "demo": {"baseline": run(demo_seed, lambda _state: 1, capture=True),
                       "learned": run(demo_seed, lambda state: greedy(q, state), capture=True)}}
    (args.output / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")


def stress(args):
    saved = read_checkpoint(args.output / "best.json.gz")
    q = saved["q"]
    results = [run(seed, lambda state: greedy(q, state), target=args.target)
               for seed in range(30_000, 30_024)]
    passes = sum(r["end"] == "target reached" for r in results)
    print(f"{args.target} m stress test: {passes}/{len(results)} reached target, "
          f"median={median(r['distance'] for r in results):.2f} m, "
          f"max={max(r['distance'] for r in results):.2f} m")
    path = args.output / f"stress-{args.target}.json"
    path.write_text(json.dumps({"episode": saved["episode"], "target": args.target, "results": results}),
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Original uphill simulator; not the Android game.")
    parser.add_argument("command", choices=("train", "evaluate", "stress"))
    parser.add_argument("--output", type=Path, default=Path("runs") / "first")
    parser.add_argument("--episodes", type=int, default=12_000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--target", type=int, default=3000, help="stress test only")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.interval < 1 or not TARGET <= args.target <= 100_000:
        parser.error("--episodes and --interval must be positive and --target must be 600 to 100000")
    {"train": train, "evaluate": evaluate, "stress": stress}[args.command](args)


if __name__ == "__main__":
    main()
