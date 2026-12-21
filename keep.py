"""Keeps training alive: relaunches the supervisor whenever it is not running.

Run every 10 minutes by the Windows scheduled task "ClimbMind keeper" (see README). It does
nothing while a supervisor holds runs/game/supervisor.lock or while runs/game/STOP exists, so
it never starts a second copy and never overrides a deliberate stop.

SECURITY_NOTE: starts only the local supervisor with fixed arguments; no input is taken from
the network or from other users.
"""
import subprocess
import sys
from pathlib import Path

import supervise

ROOT = Path(__file__).resolve().parent
SUPERVISOR_ARGS = ["supervise.py", "--agent", "dqn", "--output", str(Path("runs") / "game" / "dqn-countryside"),
                   "--warm-start", str(Path("runs") / "game" / "dqn" / "champion.pt")]


def main():
    if (ROOT / "runs" / "game" / "STOP").exists():
        return
    lock = supervise.acquire_lock()
    if lock is None:
        return
    lock.close()
    # console python (not pythonw) so adb/emulator children inherit a hidden console instead of popping windows
    python = Path(sys.executable).with_name("python.exe")
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([str(python), "-u", *SUPERVISOR_ARGS], cwd=ROOT, creationflags=flags,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    supervise.log("keeper: supervisor was not running; relaunched it")


if __name__ == "__main__":
    main()
