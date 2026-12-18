import argparse
import json
import math
import shutil
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from functools import lru_cache
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from report import load_run

SIZE = (960, 540)
FPS = 24
INK = "#edf4ff"
MUTED = "#bbcee5"
ACCENT = "#6be9b9"


@lru_cache(maxsize=8)
def font(size):
    return ImageFont.load_default(size=size)


def frame(title, caption, elapsed, replay=None, progress=None, target=600, results=None):
    image = Image.new("RGB", SIZE, "#111d30")
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=24, color=INK):
        draw.text((x, y), value, fill=color, font=font(size))

    text(32, 19, title, 34)
    text(34, 65, "HILL LAB  /  ORIGINAL SIMULATOR", 17, ACCENT)
    draw.rounded_rectangle((24, 99, 936, 423), 12, fill="#192d46")
    if replay is not None:
        tick = min(int(elapsed * (len(replay["frames"]) - 1)), len(replay["frames"]) - 1)
        x, y, pitch, fuel, speed, action = replay["frames"][tick]

        def sx(value):
            return 250 + (value - x) * 13

        def sy(value):
            return 330 + (y - value) * 13

        points = [(24, 421)]
        for px in range(24, 938, 4):
            m = max(0, min((px - 250) / 13 + x, len(replay["terrain"]) - 2))
            base = int(m)
            height = replay["terrain"][base] * (1 - (m - base)) + replay["terrain"][base + 1] * (m - base)
            points.append((px, min(421, sy(height))))
        draw.polygon([*points, (936, 421)], fill="#3f7d61")
        for can in replay["cans"]:
            if x < can and 28 < sx(can) < 924 and can < len(replay["terrain"]):
                top = sy(replay["terrain"][can]) - 17
                draw.rectangle((sx(can) - 5, top, sx(can) + 5, top + 14), fill="#ffc76c")

        def rotate(dx, dy):
            return (250 + dx * math.cos(pitch) + dy * math.sin(pitch),
                    320 - dx * math.sin(pitch) + dy * math.cos(pitch))

        draw.polygon([rotate(dx, dy) for dx, dy in [(-23, -20), (23, -20), (23, 0), (-23, 0)]],
                     fill="#ff896e")
        for dx in (-15, 15):
            wx, wy = rotate(dx, 2)
            draw.ellipse((wx - 8, wy - 8, wx + 8, wy + 8), fill="#111d30")
        text(43, 119, f'{x:.0f} m  |  {speed:.1f} m/s  |  Fuel {max(0, fuel):.0%}  |  '
             f'{["BRAKE", "COAST", "GAS"][action + 1]}')
        text(43, 154, f'Test hill {replay["seed"]}  /  Replay time {tick / 10:.1f}s', 18, MUTED)
    elif progress:
        for meters in range(0, target + 1, 150):
            y = 382 - 235 * meters / target
            draw.line((124, y, 892, y), fill="#41556e", width=1)
            text(44, y - 10, f"{meters} m", 17)
        points = [(124 + r["episode"] * 768 / progress[-1]["episode"],
                   382 - 235 * min(target, r["distance"]) / target)
                  for r in progress[:1 + int(elapsed * (len(progress) - 1))]]
        if len(points) > 1:
            draw.line(points, fill=ACCENT, width=4)
        text(123, 390, "Episode 0", 16, MUTED)
        text(760, 390, f'Episode {progress[-1]["episode"]}', 16, MUTED)
    else:
        for index, line in enumerate(results or []):
            text(54, 138 + index * 52, line, 24, ACCENT if index == 0 else INK)
    for index, line in enumerate(textwrap.wrap(caption, width=83)):
        text(34, 443 + index * 25, line, 19, MUTED)
    return image.tobytes()


def main():
    parser = argparse.ArgumentParser(description="Render a narrated simulator experiment as H.264 MP4.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report, progress = load_run(args.directory)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("FFmpeg is required on PATH.")
    if shutil.disk_usage(args.directory).free < 1_000_000_000:
        raise SystemExit("Video export needs at least 1 GB of free space.")
    tests = report["test"]
    base = median(t["distance"] for t in tests["baseline"])
    learned = median(t["distance"] for t in tests["learned"])
    reached = sum(t["end"] == "target reached" for t in tests["learned"])
    total = len(tests["learned"])
    scenes = [
        ("Can a car learn to climb?", "We built an original simulator to answer a simple question: can a car learn to drive farther by trying, failing, and trying again? This is not footage from the Android game.",
         {"results": ["The experiment", "Original simulator  /  One controller, three actions", "Train on one set of hills. Test on a different set."]}),
        ("What does the car see?", "Ten times a second the controller looks at speed, tilt, rotation, the shape of the hill, fuel, and whether the wheels are on the ground. It can choose gas, coast, or brake.",
         {"results": ["Observe, act, repeat", "Observe: speed, tilt, slope, fuel, and contact", "Act: gas, coast, or brake", "Score: distance gained, minus a penalty for failure"]}),
        ("How the car learns", "Moving forward earns points. Crashing or running out of fuel loses points. Q learning updates a table of expected future rewards. Early on, the car explores many random actions. Later, it more often picks the action it expects to work best.",
         {"results": ["Trial and error", "Early training: many random actions", "Later training: favor actions with higher expected reward", "Learning can get worse before it gets better."]}),
        ("Training in fast forward", f"This line shows median distance on twelve validation hills as training progresses. We used those hills to choose checkpoint {report['episode']:,}. We kept a separate set of twenty four hills untouched until the final evaluation.",
         {"progress": progress, "target": report["target"]}),
        ("Baseline: hold the gas", "First we hold the gas on one of the test hills. This control gives us something simple to compare against. We use exactly the same hill for the trained controller.",
         {"replay": report["demo"]["baseline"]}),
        ("Replay: learned controller", "Now watch the learned controller. The label shows which pedal it has chosen. The comparison uses the first test hill, rather than picking the prettiest run.",
         {"replay": report["demo"]["learned"]}),
        ("What did the held-out test show?", f"Across {total} unseen hills, holding the gas reached a median of {base:.0f} meters. The trained controller reached {learned:.0f} meters. It reached the six hundred meter test limit on {reached} of {total} hills. That does not prove an infinite run or tell us how well it will play the real game.",
         {"results": [f"{total} held-out test hills", f"Gas-only median: {base:.1f} m",
                      f"Learned median: {learned:.1f} m", f"Learned reached 600 m: {reached} / {total}"]}),
    ]
    stress_path = args.directory / "stress-10000.json"
    if stress_path.is_file():
        stress = json.loads(stress_path.read_text(encoding="utf-8"))
        if stress["episode"] == report["episode"] and stress["target"] == 10_000:
            successes = sum(r["end"] == "target reached" for r in stress["results"])
            count = len(stress["results"])
            scenes.append(("Can it keep going?", f"We raised the simulator limit to ten kilometers and used a fresh set of hills. Without any additional training, the same controller reached the new limit on {successes} of {count} hills. Next comes adapting the controller and checking it in the actual Android game.",
                           {"results": ["Ten-kilometer stress test", f"Reached target: {successes} / {count}",
                                        "Same checkpoint; no extra training", "Android game test still pending"]}))
    with tempfile.TemporaryDirectory(prefix="hill-video-", dir=args.directory) as work:
        temp = Path(work).resolve()
        videos = []
        for i, (title, caption, options) in enumerate(scenes):
            script, audio, clip = (temp / f"{i:02}.{ext}" for ext in ("txt", "wav", "mp4"))
            script.write_text(caption, encoding="utf-8")
            subprocess.run(["powershell.exe", "-NoProfile", "-File", str(Path(__file__).with_name("narrate.ps1")),
                            "-Script", str(script), "-Audio", str(audio)], check=True)
            with wave.open(str(audio)) as track:
                duration = track.getnframes() / track.getframerate() + .6
            count = math.ceil(duration * FPS)
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0", "-i", str(audio),
                       "-af", "apad", "-t", f"{count / FPS:.6f}", "-c:v", "libx264", "-threads", "4",
                       "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-b:a", "96k", str(clip)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin is not None
                with encoder.stdin as stream:
                    static = not ("replay" in options or "progress" in options)
                    still = frame(title, caption, 0.0, **options) if static else None
                    for j in range(count):
                        stream.write(still if still is not None else frame(title, caption, j / (count - 1), **options))
                if encoder.wait() != 0:
                    raise SystemExit(f"FFmpeg failed to encode chapter {i + 1}.")
            videos.append(clip.name)
            print(f"Rendered chapter {i + 1}/{len(scenes)}: {title}", flush=True)
        chapters = temp / "chapters.txt"
        chapters.write_text("".join(f"file '{name}'\n" for name in videos), encoding="ascii")
        final = temp / "complete.mp4"
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "1",
                        "-i", str(chapters), "-c", "copy", "-movflags", "+faststart", str(final)], check=True)
        final.replace(args.directory / "simulator-explainer.mp4")


if __name__ == "__main__":
    main()
