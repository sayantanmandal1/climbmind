"""Unattended, self-healing training supervisor for the real-game agent.

Loop until mastery (or a STOP file appears):
  1. make sure the emulator answers over gRPC (cold-boot it and relaunch the game if not),
  2. run the trainer for a chunk of episodes (it resumes from its last checkpoint),
  3. on any failure: log it, heal the emulator/game, back off, and resume.
Mastery = the last `--mastery` exams in a row where every greedy run survived the full
exam time limit without crashing, stalling or running out of fuel.

SECURITY_NOTE: only local processes (emulator, adb, python) are started; no credentials are
used and the gRPC endpoint is bound to localhost.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import device

ROOT = Path(__file__).resolve().parent
SDK = Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk"
EMULATOR_CMD = [str(SDK / "emulator" / "emulator.exe"), "-avd", "hcr", "-no-audio", "-no-boot-anim",
                "-gpu", "host", "-port", "5580", "-grpc", "8554", "-no-snapshot-save"]


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (ROOT / "runs" / "game" / "supervisor.log").open("a", encoding="utf-8") as file:
        file.write(line + "\n")


LOCK = ROOT / "runs" / "game" / "supervisor.lock"


def acquire_lock(path=LOCK):
    """Returns an open handle holding an exclusive lock, or None if another supervisor holds it.

    Windows drops the lock when the holder dies, so a crashed supervisor never blocks a relaunch.
    """
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        return None
    return handle


def emulator_alive():
    try:
        from emulator import Emulator
        Emulator().frame()
        return True
    except Exception:
        return False


def boot_emulator():
    log("emulator not responding: cold boot")
    try:
        device.adb("emu", "kill", timeout=20)
        time.sleep(10)
    except Exception:
        pass
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(EMULATOR_CMD, creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            if device.shell("getprop sys.boot_completed", timeout=10).strip() == "1":
                break
        except Exception:
            pass
        time.sleep(10)
    else:
        raise RuntimeError("emulator did not boot within 10 minutes")
    time.sleep(20)
    device.launch()
    time.sleep(25)
    log("emulator booted and game launched")


LAG_STALE = 0.02   # healthy emulator repeats <0.5% of frames; a degraded one ~5% (and runs ~25% slower)


def stale_share(trace):
    """Share of ticks whose distance, pitch and speed exactly repeat the previous tick (frozen frames)."""
    rows = [(r[1], r[3], r[4]) for r in trace]
    if len(rows) < 2:
        return 0.0
    return sum(a == b for a, b in zip(rows, rows[1:])) / (len(rows) - 1)


def lagging(output, since):
    """True when most episodes recorded after `since` saw frozen frames, i.e. the emulator has degraded."""
    import json
    import statistics
    shares = []
    for path in (output / "traces").glob("ep*.json"):
        if path.stat().st_mtime >= since:
            try:
                shares.append(stale_share(json.loads(path.read_text())["trace"]))
            except (OSError, ValueError, KeyError, IndexError):
                continue
    return len(shares) >= 5 and statistics.median(shares) > LAG_STALE


def heal():
    if not emulator_alive():
        boot_emulator()
        return
    try:
        if device.not_responding():
            log("game not responding: force-stop and relaunch")
            device.restart_app()
            time.sleep(25)
        elif not device.foreground():
            log("game not in foreground: relaunching")
            device.launch()
            time.sleep(25)
    except Exception as error:
        log(f"adb check failed ({type(error).__name__}); restarting adb server")
        subprocess.run([device.ADB, "kill-server"], capture_output=True, timeout=30)
        subprocess.run([device.ADB, "start-server"], capture_output=True, timeout=60)


def ensure_vehicle():
    """Re-selects the training vehicle if someone picked another one in the garage (never fatal)."""
    from game import Session
    try:
        if Session().select_vehicle():
            log("another vehicle was selected in the garage: switched back to Big Finger")
    except Exception as error:
        log(f"vehicle check skipped: {error!r}")


def upgrade(store):
    """Spends earned coins on car upgrades between training chunks (never fatal)."""
    import json
    from game import Session
    counts = json.loads(store.read_text()) if store.exists() else {"tires": 1}
    try:
        bought = Session().auto_upgrade(counts)
    except Exception as error:
        log(f"upgrade step skipped: {error!r}")
        return
    store.write_text(json.dumps(counts))
    if bought:
        log(f"bought upgrades {bought}; levels now {counts}")


def mastered(output, needed, limit):
    path = output / "exams.csv"
    if not path.exists():
        return False
    rows = list(csv.DictReader(path.open(encoding="utf-8")))[-needed:]
    return len(rows) == needed and all(set(r["ends"].split(";")) == {"time limit"} for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", choices=("tabular", "dqn"), default="tabular")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--warm-start", type=Path, help="start fresh DQN training from a saved policy")
    parser.add_argument("--chunk", type=int, default=25, help="episodes per trainer process")
    parser.add_argument("--mastery", type=int, default=3)
    parser.add_argument("--exam-limit", type=float, default=1800)
    parser.add_argument("--max-hours", type=float, default=0, help="0 = no limit")
    parser.add_argument("--no-upgrades", action="store_true")
    parser.add_argument("--upgrade-every", type=int, default=1,
                        help="chunks between upgrade purchases, so the policy can adapt to each change")
    parser.add_argument("--episode-limit", type=float, default=900, help="seconds per training episode")
    parser.add_argument("--hang-minutes", type=float, default=10)
    args = parser.parse_args()
    if args.upgrade_every < 1:
        parser.error("--upgrade-every must be at least 1")
    if args.warm_start is not None:
        if args.agent != "dqn" or args.output is None:
            parser.error("--warm-start requires --agent dqn and an explicit --output folder")
        if not args.warm_start.is_file():
            parser.error(f"no warm-start checkpoint at {args.warm_start}")
    script = "dqn.py" if args.agent == "dqn" else "real.py"
    args.output = args.output or ROOT / "runs" / "game" / ("dqn" if args.agent == "dqn" else "train")
    stop = ROOT / "runs" / "game" / "STOP"
    lock = acquire_lock()
    if lock is None:
        print("another supervisor is already running: exiting", flush=True)
        return
    started, failures, chunks = time.time(), [], 0
    log(f"supervisor started (pid {os.getpid()}, agent {args.agent})")
    while True:
        if stop.exists():
            log("STOP file found: exiting")
            return
        if mastered(args.output, args.mastery, args.exam_limit):
            log(f"MASTERY: {args.mastery} consecutive exams survived the full time limit")
            return
        if args.max_hours and time.time() - started > args.max_hours * 3600:
            log("time budget reached: exiting")
            return
        try:
            heal()
        except Exception as error:
            log(f"heal failed: {error!r}")
            time.sleep(60)
            continue
        chunks += 1
        ensure_vehicle()
        if not args.no_upgrades and (chunks - 1) % args.upgrade_every == 0:
            upgrade(ROOT / "runs" / "game" / "upgrades.json")
        cmd = [sys.executable, "-u", str(ROOT / script), "train", "--output", str(args.output),
               "--episodes", str(args.chunk), "--exam-limit", str(args.exam_limit),
               "--time-limit", str(args.episode_limit), "--record-every", "10"]
        if args.warm_start is not None and not (args.output / "latest.pt").exists():
            cmd.extend(("--warm-start", str(args.warm_start)))
        t0 = time.time()
        heartbeat = args.output / "heartbeat"
        with (ROOT / "runs" / "game" / "train.log").open("a", encoding="utf-8") as out:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(30)
                beat = heartbeat.stat().st_mtime if heartbeat.exists() else t0
                if time.time() - max(beat, t0) > args.hang_minutes * 60:
                    log(f"trainer silent for {args.hang_minutes} min: killing it")
                    proc.kill()
                    proc.wait(60)
                if stop.exists():
                    log("STOP file found: letting the trainer finish its current episode")
                    try:
                        proc.wait(args.episode_limit + args.exam_limit + 300)
                    except subprocess.TimeoutExpired:
                        log("trainer did not exit in time: killing it")
                        proc.kill()
                        proc.wait(60)
                    return
            code = proc.returncode
        if code == 0:
            log(f"chunk of {args.chunk} episodes finished in {(time.time() - t0) / 60:.1f} min")
            failures.clear()
            if lagging(args.output, t0):
                log("emulator lagging (frozen frames in most episodes): forcing cold boot")
                try:
                    device.adb("emu", "kill", timeout=20)
                except Exception:
                    pass
                time.sleep(15)
            continue
        failures = [t for t in failures if time.time() - t < 1800] + [time.time()]
        log(f"trainer exited with code {code} after {time.time() - t0:.0f}s (failures in 30 min: {len(failures)})")
        if len(failures) >= 3:
            log("repeated failures: forcing emulator cold boot")
            try:
                device.adb("emu", "kill", timeout=20)
            except Exception:
                pass
            time.sleep(15)
            failures.clear()
        time.sleep(min(300, 15 * len(failures)))


if __name__ == "__main__":
    main()
