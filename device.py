"""Thin ADB wrapper for the Hill Climb Racing emulator: frames, touches, app control."""
import os
import subprocess
import time
from pathlib import Path

import numpy as np

PACKAGE = "com.fingersoft.hillclimb"
SERIAL = os.environ.get("HCR_SERIAL", "emulator-5580")


def adb_path():
    for root in (os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk")):
        if root and (path := Path(root) / "platform-tools" / "adb.exe").is_file():
            return str(path)
    raise SystemExit("adb.exe not found; install Android SDK platform-tools.")


ADB = adb_path()


def adb(*args, timeout=20, text=False):
    return subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, check=True,
                          timeout=timeout, text=text).stdout


def shell(command, timeout=20):
    return adb("shell", command, timeout=timeout, text=True)


def frame():
    """Raw RGBA screencap -> HxWx3 uint8 in landscape orientation as displayed."""
    raw = adb("exec-out", "screencap", timeout=20)
    width, height = np.frombuffer(raw[:8], dtype="<u4")
    header = len(raw) - width * height * 4
    pixels = np.frombuffer(raw[header:], dtype=np.uint8).reshape(height, width, 4)[..., :3]
    return np.ascontiguousarray(pixels)


class Touch:
    """Persistent `adb shell` used to stream touch commands with low latency."""

    def __init__(self):
        self.proc = subprocess.Popen([ADB, "-s", SERIAL, "shell"], stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def down(self, x, y):
        self.send(f"input motionevent DOWN {x} {y}")

    def up(self, x, y):
        self.send(f"input motionevent UP {x} {y}")

    def tap(self, x, y):
        self.send(f"input tap {x} {y}")

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def tap(x, y):
    shell(f"input tap {x} {y}")


def launch():
    shell(f"monkey -p {PACKAGE} -c android.intent.category.LAUNCHER 1")


def foreground():
    out = shell("dumpsys activity activities | grep -m1 -E 'topResumedActivity|mResumedActivity'")
    return PACKAGE in out


def not_responding():
    """True while Android shows the 'Hill Climb Racing isn't responding' dialog."""
    out = shell(f"dumpsys window | grep -c 'Application Not Responding: {PACKAGE}' || true")
    return out.strip() not in ("", "0")


def restart_app():
    """Kills a hung game and starts it again (BACK on the ANR dialog only means 'wait')."""
    shell(f"am force-stop {PACKAGE}")
    time.sleep(2)
    launch()


def save_png(image, path):
    from PIL import Image
    Image.fromarray(image).save(path)


if __name__ == "__main__":
    import sys
    t = time.time()
    img = frame()
    print(img.shape, f"{time.time() - t:.2f}s")
    if len(sys.argv) > 1:
        save_png(img, sys.argv[1])
