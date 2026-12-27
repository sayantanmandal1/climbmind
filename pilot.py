"""Rule pilot: the human recipe for Hill Climb Racing, with a handful of tunable numbers.

On the ground: hold the gas to climb, ease off when the nose is about to rise too far and brake before a
backflip. In the air: gas tips the nose up and brake tips it down, so steer the nose to match the slope
it will land on. Pitch is predicted LOOK seconds ahead from the measured spin, so the pilot acts before
the truck gets there rather than after.
"""
import argparse
import json
import math
import time
from pathlib import Path
from statistics import median

DEFAULTS = {"look": .3, "flip": 1.0, "ease": .8, "air_band": .25, "air_bias": 0.0}
PROFILE = Path(__file__).parent / "runs" / "game" / "expert_profile.json"


def load_ghost(path=PROFILE):
    """Expert speed per metre (None where unknown), from demo.py."""
    if not path.exists():
        return None
    return [m["speed"] for m in json.loads(path.read_text())["metres"]]


def ghost_speed(ghost, distance, ahead=3):
    """Expert speed just ahead of `distance`; None past the end of the demonstration."""
    if not ghost:
        return None
    i = int(distance) + ahead
    return ghost[i] if 0 <= i < len(ghost) else None


def load_pedals(path=PROFILE):
    """Expert (gas share, brake share) per metre, from demo.py."""
    if not path.exists():
        return None
    return [(m["gas"], m["brake"]) for m in json.loads(path.read_text())["metres"]]


def expert_pedal(pedals, distance, ahead=2):
    """The pedal the expert held just ahead of `distance`: 1 gas, -1 brake, 0 neither; None if unknown."""
    i = int(distance) + ahead
    if not pedals or not 0 <= i < len(pedals):
        return None
    gas, brake = pedals[i]
    if brake >= .5 and brake >= gas:
        return -1
    return 1 if gas >= .5 else 0


def decide(f, p=DEFAULTS, ghost=None, pedals=None):
    ahead = f["pitch"] + p["look"] * f["spin"]
    if f["grounded"] and pedals:
        if ahead >= p["flip"]:
            return -1
        pedal = expert_pedal(pedals, f["distance"], p.get("lead", 2))
        if pedal is None:
            pedal = 1
        return 0 if pedal == 1 and ahead >= p["ease"] else pedal
    if f["grounded"]:
        if ahead >= p["flip"]:
            return -1
        if ahead >= p["ease"]:
            return 0
        target = ghost_speed(ghost, f["distance"])
        if target is not None and f["speed"] > target + p.get("slack", 3.0):
            return 0    # faster than the expert was here: let it roll instead of arriving hot
        return 1
    target = math.atan(f["grade5"]) + p["air_bias"]
    if ahead > target + p["air_band"]:
        return -1
    if ahead < target - p["air_band"]:
        return 1
    return 0


def drive(env, params, time_limit=None, recorder=None, label="PILOT", ghost=None, pedals=None):
    from dqn import overlay
    f = env.reset()
    trace = []
    while not env.end:
        action = decide(f, params, ghost, pedals)
        if recorder is not None:
            recorder.write(env.frame, overlay(label, 0, action, f, None, env.peak, 0.0, time.time() - env.t0))
        f, _ = env.step(action)
        if time_limit and time.time() - env.t0 > time_limit and not env.end:
            env.end = "time limit"
        trace.append((round(time.time() - env.t0, 2), f["distance"], action, round(f["pitch"], 3),
                      round(f["speed"], 2), round(f["fuel"], 3)))
    env.session.emu.release()
    return {"distance": env.peak, "end": env.end, "seconds": round(time.time() - env.t0, 1),
            "params": params, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description="Run the rule pilot on the real game")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("runs") / "game" / "pilot")
    parser.add_argument("--params", type=json.loads, default={}, help='e.g. {"flip": 1.1}')
    parser.add_argument("--time-limit", type=float, default=1800)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--ghost", action="store_true", help="cap ground speed near the expert profile")
    parser.add_argument("--replay", action="store_true", help="on the ground, press the expert's pedal per metre")
    parser.add_argument("--step", type=float, default=None, help="seconds per decision (default real.STEP)")
    args = parser.parse_args()
    import real
    from game import Session
    from real import RealHill, Recorder
    if args.step:
        real.STEP = args.step
    base = {**DEFAULTS, "flip": 1.35, "ease": 1.25} if args.replay else DEFAULTS
    params = {**base, **args.params}
    ghost = load_ghost() if args.ghost else None
    pedals = load_pedals() if args.replay else None
    label = ("REPLAY" if pedals else "GHOST" if ghost else "PILOT") + (f" {1 / args.step:.0f}Hz" if args.step else "")
    args.output.mkdir(parents=True, exist_ok=True)
    env = RealHill(Session())
    distances = []
    for i in range(args.runs):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        recorder = Recorder(args.output / f"pilot-{stamp}.mp4") if args.record else None
        try:
            result = drive(env, params, args.time_limit, recorder, label, ghost, pedals)
        finally:
            if recorder is not None:
                recorder.close()
        (args.output / f"run-{stamp}.json").write_text(json.dumps(result))
        distances.append(result["distance"])
        print(f"{label.lower()} {i + 1}: {result['distance']} m ({result['end']}, {result['seconds']}s) {params}",
              flush=True)
        time.sleep(4)   # let the crash screen appear; an instant restart keeps driving the old run
    print(f"{label.lower()}: median {median(distances)} m, max {max(distances)} m", flush=True)


if __name__ == "__main__":
    main()
