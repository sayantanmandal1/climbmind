"""Real Hill Climb Racing session control on the Android emulator (screen states + restart).

The session is self-healing: it taps through result cards and menus, dismisses unknown
popups with BACK, and relaunches the app if it ever leaves the foreground.
"""
import time
from pathlib import Path

import numpy as np

import device
from emulator import Emulator

START = (995, 488)    # START on the main/tune menu; also dismisses the run-summary card
PAUSE = (1228, 52)
RESTART = (640, 312)  # RESTART inside the pause dialog
DECLINE = (910, 90)   # X on the "Second Chance" revive-ad popup
EXIT, EXIT_OK = (640, 420), (640, 446)   # pause dialog EXIT, then OK on "exit to menu?"
CONFIRM = (640, 532)  # coin button of the "UPGRADE ?" dialog
TUNE_TAB = (820, 480)
CARDS = {"engine": (310, 250), "suspension": (530, 250), "tires": (746, 250), "4wd": (962, 250)}
PRIORITY = ["tires", "engine", "4wd", "suspension"]
STAGE_TAB = (460, 486)
PREV_CARD, NEXT_CARD = (190, 300), (1090, 300)   # side cards of the STAGE carousel scroll it by one
STAGE_CARD = Path(__file__).with_name("countryside_card.png")   # frame[40:200, 190:440] of the card
CARD_MATCH = 12   # mean abs pixel difference; the closest other stage (Seasons) scores ~33
VEHICLE_TAB = (640, 480)
VEHICLE_CARD = Path(__file__).with_name("bigfinger_card.png")   # frame[40:200, 190:440], Big Finger centred
VEHICLE_MATCH = 12   # Big Finger re-captured scores ~1; Hill Climber ~39, Fast Bike ~42
POPUP_X = (890, 64)


def tune_open(frame):
    """The TUNE tab shows the green UPGRADE ALL button that the STAGE carousel hides."""
    button = frame[32:46, 285:345].mean((0, 1))
    return button[1] > 150 and button[1] - button[0] > 50


_card = None


def _card_strips(region):
    region = region.astype(np.int16)
    return np.concatenate([region[2:20, 40:220].reshape(-1, 3), region[110:158, 10:240].reshape(-1, 3)])


def countryside_card(frame):
    """True when the centred STAGE card is Countryside (title strip + hill picture, not the record)."""
    global _card
    if _card is None:
        from PIL import Image
        _card = _card_strips(np.asarray(Image.open(STAGE_CARD).convert("RGB")))
    return float(np.abs(_card_strips(frame[40:200, 190:440]) - _card).mean()) < CARD_MATCH


_vehicle = None


def training_vehicle_card(frame):
    """True when the centred VEHICLE card is the training vehicle (Big Finger)."""
    global _vehicle
    if _vehicle is None:
        from PIL import Image
        _vehicle = np.asarray(Image.open(VEHICLE_CARD).convert("RGB")).astype(np.int16)
    return float(np.abs(frame[40:200, 190:440].astype(np.int16) - _vehicle).mean()) < VEHICLE_MATCH


def countryside_run(frame):
    """Countryside's start is green grass; other stages and daily events are sand/snow/rock/asphalt.

    Rows 200-310 cover both the Jeep's camera and Big Finger's zoomed-out camera (grass near y 280).
    """
    ground = frame[200:310, 120:520].reshape(-1, 3).astype(np.int16)
    return float(((ground[:, 1] - ground[:, 0] > 25) & (ground[:, 1] - ground[:, 2] > 25)).mean()) > 0.05


def tune_menu(frame):
    """TUNE menu: green START button and no driving HUD."""
    start = frame[225:260, 470:530].mean((0, 1))
    return start[1] > 110 and start[1] - start[0] > 20 and start[1] - start[2] > 35 and not in_run(frame)


def affordable(frame, part):
    """Card prices are white when affordable and grey when not."""
    x = CARDS[part][0] // 2 - 25
    box = frame[72:92, x:x + 60]
    return int((box.min(-1) > 215).sum()) > 25


_reader = None


def coins(frame):
    """Coin balance printed at the top-left of every menu screen (None if unreadable)."""
    global _reader
    if _reader is None:
        from vision import DistanceReader
        _reader = DistanceReader()
    return _reader.number(frame, 3, 25, 28, 110)


def in_run(frame):
    """True while the driving HUD is visible (white pause button + grey brake pedal)."""
    pause = frame[18:34, 604:624].mean()
    brake = frame[285:300, 60:90].mean((0, 1))
    return pause > 170 and brake[0] > 100 and abs(brake[0] - brake[2]) < 45 and not second_chance(frame)


def popup_close(frame):
    """Dialogs such as "UNLOCK <VEHICLE>?" show a large white X at the top right and ignore BACK.

    Leaving the VEHICLE tab with a locked vehicle centred opens the unlock dialog; its buy
    button sits mid-panel, so only ever tap the X (POPUP_X) to dismiss it.
    """
    return int((frame[20:46, 430:462].min(-1) > 225).sum()) > 150


def second_chance(frame):
    """The 'watch a video to revive' popup (blue panel with a white X); we always decline."""
    panel = frame[240:260, 200:440].mean((0, 1))
    close = frame[40:50, 450:460].mean()
    return close > 215 and panel[2] > 110 and panel[0] < 50 and panel[2] - panel[0] > 80


class Session:
    def __init__(self, emulator=None):
        self.emu = emulator or Emulator()

    def frame(self):
        return self.emu.frame()

    def wait_for_run(self, timeout=90):
        """Taps through summary/menu screens until a fresh run is on screen."""
        self.emu.release()
        start = time.time()
        last_tap, recovered = 0.0, 0
        while time.time() - start < timeout:
            frame = self.frame()
            if in_run(frame):
                return frame
            if second_chance(frame):
                self.emu.tap(*DECLINE)
                time.sleep(1.0)
                continue
            if popup_close(frame):
                self.emu.tap(*POPUP_X)
                time.sleep(1.0)
                continue
            waited = time.time() - start
            if waited > 20 * (recovered + 1):
                recovered += 1
                try:
                    if device.not_responding():
                        print("game not responding: restarting it", flush=True)
                        device.restart_app()
                        time.sleep(25)
                    elif not device.foreground():
                        device.launch()
                        time.sleep(8)
                    else:
                        device.shell("input keyevent 4")   # BACK closes ads/offers/dialogs
                except Exception as error:  # adb hiccups must not kill a long training run
                    print("recovery step failed:", type(error).__name__, flush=True)
            if time.time() - last_tap > 1.5:
                self.emu.tap(*START)
                last_tap = time.time()
            time.sleep(0.2)
        raise TimeoutError("game did not return to a run; check the emulator screen")

    def restart(self):
        """Ends the current run immediately through PAUSE -> RESTART (0.7 s instead of ~8 s)."""
        self.emu.release()
        if in_run(self.frame()):
            self.emu.tap(*PAUSE)
            time.sleep(0.8)
            self.emu.tap(*RESTART)
            time.sleep(0.5)
        return self.wait_for_run()

    def to_menu(self, timeout=180):
        """Leaves the current run (PAUSE -> EXIT -> OK) and waits for the TUNE menu."""
        self.emu.release()
        start = time.time()
        while time.time() - start < timeout:
            frame = self.frame()
            if tune_menu(frame):
                return frame
            if in_run(frame):
                self.emu.tap(*PAUSE); time.sleep(1.0)
                self.emu.tap(*EXIT); time.sleep(1.0)
                self.emu.tap(*EXIT_OK); time.sleep(3.0)
            elif second_chance(frame):
                self.emu.tap(*DECLINE); time.sleep(1.0)
            elif popup_close(frame):
                self.emu.tap(*POPUP_X); time.sleep(1.0)
            elif device.not_responding():
                device.restart_app(); time.sleep(25)
            elif not device.foreground():
                device.launch(); time.sleep(25)
            else:
                device.shell("input keyevent 4"); time.sleep(2.0)
        raise TimeoutError("could not reach the tune menu")

    def select_stage(self, attempts=3):
        """Puts Countryside in the centre of the STAGE carousel and starts it.

        Daily events and other unlocked stages share the carousel, and a stray START tap
        there launches whichever card is centred, so every run start is checked against
        `countryside_run` and this method brings the game back to the training map.
        """
        for _ in range(attempts):
            frame = self.to_menu()
            # tune_open() misses a fully upgraded TUNE tab (no UPGRADE ALL button), and the first touch after a
            # key event only moves focus, so tap STAGE until the carousel changes the card area
            for _ in range(3):
                if countryside_card(frame) or not tune_menu(frame):
                    break
                before = frame
                self.emu.tap(*STAGE_TAB); time.sleep(2.5)
                frame = self.frame()
                if np.abs(frame[40:200].astype(np.int16) - before[40:200]).mean() >= 2:
                    break
            if not tune_menu(frame):
                continue
            for step in (PREV_CARD, NEXT_CARD):   # search left to the carousel start, then right
                for _ in range(40):
                    if countryside_card(frame):
                        self.emu.tap(*START)
                        return self.wait_for_run()
                    self.emu.tap(*step); time.sleep(1.2)
                    previous, frame = frame, self.frame()
                    if np.abs(frame[40:200].astype(np.int16) - previous[40:200]).mean() < 2:
                        break   # carousel end reached
        raise RuntimeError("could not find the Countryside stage card")

    def select_vehicle(self):
        """Makes Big Finger the selected vehicle; returns True if the game had another one selected.

        The game drives whatever vehicle was last picked in the garage, so buying or trying
        another vehicle by hand would otherwise feed the Big Finger policy a different car.
        """
        frame = self.to_menu()
        for _ in range(2):   # the first touch after a key event may only move focus; re-tapping is harmless
            self.emu.tap(*VEHICLE_TAB); time.sleep(2.0)
        frame = self.frame()
        if training_vehicle_card(frame):
            return False
        for step in (PREV_CARD, NEXT_CARD):   # search left to the carousel start, then right
            still = 0
            for _ in range(60):
                if training_vehicle_card(frame):
                    return True
                self.emu.tap(*step); time.sleep(1.5)
                previous, frame = frame, self.frame()
                moved = np.abs(frame[40:200].astype(np.int16) - previous[40:200]).mean() >= 2
                still = 0 if moved else still + 1
                if still >= 2:   # two ignored taps in a row: carousel end (a single tap can be dropped)
                    break
        raise RuntimeError("could not find Big Finger in the VEHICLE carousel")

    def auto_upgrade(self, counts, limit=1):
        """Buys up to `limit` affordable upgrades, least-upgraded part first.

        A purchase only counts when the coin balance (top-left HUD) actually drops; otherwise
        the tap opened the coin shop or a MAX card and we back out. `counts` is updated in place.
        """
        bought = []
        for _ in range(limit):
            self.to_menu()
            self.emu.tap(*TUNE_TAB); time.sleep(1.5)
            frame = self.frame()
            if not tune_menu(frame):
                break
            before = coins(frame)
            ready = [p for p in CARDS if affordable(frame, p)]
            if before is None or not ready:
                break
            part = min(ready, key=lambda p: (counts.get(p, 0), PRIORITY.index(p)))
            self.emu.tap(*CARDS[part]); time.sleep(2.0)
            self.emu.tap(*CONFIRM); time.sleep(3.0)
            frame = self.frame()
            after = coins(frame) if tune_menu(frame) else None
            if after is None or after >= before:   # not a real purchase: back out and stop
                device.shell("input keyevent 4"); time.sleep(2.0)
                break
            counts[part] = counts.get(part, 0) + 1
            bought.append(part)
        return bought


if __name__ == "__main__":
    import sys
    from pathlib import Path

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    s = Session()
    s.wait_for_run()
    s.emu.hold("gas")
    t0, frames = time.time(), []
    while True:
        f = s.frame()
        frames.append(f)
        if not in_run(f) and len(frames) > 20 and not any(in_run(x) for x in frames[-8:]):
            break
        time.sleep(0.05)
    s.emu.release()
    np.savez_compressed(out / "run.npz", frames=np.stack(frames))
    print(len(frames), "frames", f"{len(frames) / (time.time() - t0):.1f} fps")
