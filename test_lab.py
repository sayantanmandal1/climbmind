import tempfile
import unittest
from pathlib import Path

from android_probe import game_resumed, ready_emulators
from lab import Hill, checkpoint, greedy, read_checkpoint, run


class HillLabTests(unittest.TestCase):
    def test_android_probe_only_accepts_ready_emulators_with_game_foreground(self):
        devices = "List of devices attached\nemulator-5554 device product:test\nemulator-5556 offline\nABC123 device\n"
        self.assertEqual(ready_emulators(devices), ["emulator-5554"])
        game = "topResumedActivity=ActivityRecord{abcd u0 com.fingersoft.hillclimb/.Game t44}"
        other = "mResumedActivity=ActivityRecord{abcd u0 com.android.settings/.Settings t45}"
        self.assertTrue(game_resumed(game))
        self.assertFalse(game_resumed(game + "\n" + other))
        self.assertFalse(game_resumed(other))

    def test_seed_replays_and_camera_samples_are_reproducible(self):
        baseline = run(20_000, lambda _: 1, capture=True)
        self.assertEqual(baseline, run(20_000, lambda _: 1, capture=True))
        self.assertEqual(baseline["ticks"], len(baseline["frames"]))
        self.assertNotEqual(baseline["terrain"], run(20_001, lambda _: 1, capture=True)["terrain"])

    def test_failed_landing_is_terminal_and_penalized(self):
        hill = Hill(12)
        hill.pitch = 2.0
        self.assertLess(hill.step(0), -6)
        self.assertEqual(hill.end, "bad landing")

    def test_checkpoint_round_trip_preserves_policy(self):
        q = {"1010211": [2.4, -.1, 0.3]}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "policy.json.gz"
            checkpoint(path, q=q, episode=250, best_score=(1, 314.0))
            self.assertEqual(greedy(read_checkpoint(path)["q"], "1010211"), -1)
            self.assertFalse(path.with_suffix(".tmp").exists())
