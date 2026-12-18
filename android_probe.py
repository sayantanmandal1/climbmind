import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

PACKAGE = "com.fingersoft.hillclimb"


def adb_path(override):
    if override is not None:
        return str(override.resolve(strict=True))
    for root in (os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")):
        if root:
            path = Path(root) / "platform-tools" / "adb.exe"
            if path.is_file():
                return str(path)
    if local := os.environ.get("LOCALAPPDATA"):
        path = Path(local) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
        if path.is_file():
            return str(path)
    if discovered := shutil.which("adb"):
        return discovered
    raise SystemExit("ADB not found. Install Android SDK Platform-Tools or supply --adb.")


def ready_emulators(output):
    return [match[1] for line in output.splitlines()
            if (match := re.fullmatch(r"(emulator-\d+)\s+device(?:\s+.*)?", line))]


def game_resumed(output):
    matches = re.findall(r"(?:topResumedActivity|mResumedActivity)=ActivityRecord\{[^}]*?\bu\d+\s+([^\s/]+)/",
                         output)
    return bool(matches) and set(matches) == {PACKAGE}


def main():
    parser = argparse.ArgumentParser(description="Check Android emulator and capture one calibration frame.")
    parser.add_argument("--adb", type=Path)
    parser.add_argument("--serial", help="Explicit emulator-NNNN serial if multiple emulators are running")
    parser.add_argument("--frame", type=Path, help="Optional new PNG output path")
    args = parser.parse_args()
    adb = adb_path(args.adb)

    def call(*arguments):
        return subprocess.run([adb, *arguments], capture_output=True, check=True, timeout=15).stdout

    try:
        running = ready_emulators(call("devices", "-l").decode())
        serial = args.serial or (running[0] if len(running) == 1 else None)
        if serial not in running:
            raise SystemExit(f"No unambiguous ready Android emulator. Available: {', '.join(running) or 'none'}")
        if call("-s", serial, "shell", "getprop", "sys.boot_completed").strip() != b"1":
            raise SystemExit("Emulator boot is not complete.")
        if not call("-s", serial, "shell", "pm", "path", PACKAGE).startswith(b"package:"):
            raise SystemExit("Original Hill Climb Racing is not installed on this emulator.")
        if not game_resumed(call("-s", serial, "shell", "dumpsys", "activity", "activities").decode()):
            raise SystemExit("Open the game to the Countryside / Jeep screen before calibration.")
        if args.frame is not None:
            png = call("-s", serial, "exec-out", "screencap", "-p")
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise SystemExit("ADB did not return a valid PNG signature.")
            if not game_resumed(call("-s", serial, "shell", "dumpsys", "activity", "activities").decode()):
                raise SystemExit("Foreground activity changed during capture; frame discarded.")
            with args.frame.open("xb") as file:
                file.write(png)
        print(f"{serial}: original Hill Climb Racing detected in the foreground.")
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"ADB failed (exit {error.returncode}). Check emulator connection and package installation.") from error
    except subprocess.TimeoutExpired as error:
        raise SystemExit("ADB timed out. Check that the emulator is responsive.") from error


if __name__ == "__main__":
    main()
