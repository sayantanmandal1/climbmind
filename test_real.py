import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import real
from real import migrate_q, wrap

try:
    import dqn
except ImportError:  # torch is an optional extra
    dqn = None


class FakeEmu:
    def __init__(self):
        self.pressed = {}

    def hold(self, pedal):
        pass

    def release(self):
        pass

    def refresh(self):
        pass


class FakeEnv:
    """Gas moves forward; gas while pitch > 1 flips the car (the upgraded-Jeep failure mode)."""

    def __init__(self, pitch_after=None):
        self.session = type("S", (), {"emu": FakeEmu()})()
        self.pitch_after = pitch_after

    def reset(self):
        self.t0, self.end, self.steps, self.peak, self.frame = 0.0, "", 0, 0, None
        self.f = {"speed": 0.0, "pitch": 0.0, "spin": 0.0, "grade0": 0.0, "grade5": 0.0,
                  "fuel": 1.0, "grounded": True, "distance": 0}
        return dict(self.f)

    def step(self, action):
        self.steps += 1
        self.f["distance"] += max(action, 0)
        self.peak = max(self.peak, self.f["distance"])
        if self.pitch_after and self.steps >= self.pitch_after:
            self.f["pitch"] = 2.5
            self.end = "crash"
            return dict(self.f), real.FAIL_PENALTY
        if self.steps >= 30:
            self.end = "stuck"
        return dict(self.f), .12 * max(action, 0) - .035


class RealAgentTests(unittest.TestCase):
    @unittest.skipIf(dqn is None, "torch not installed")
    def test_dqn_explores_in_pulses_but_exams_stay_greedy(self):
        rng = Mock()
        rng.random.side_effect = [0.0] + [1.0] * 30
        rng.choices.return_value = [1]
        agent = Mock()
        agent.q.return_value.argmax.return_value = 1  # coast
        training = dqn.play(FakeEnv(), agent, 1, "TRAIN", epsilon=.2, rng=rng)
        actions = [step[2] for step in training["trace"]]
        self.assertEqual(actions, [1] * 6 + [0] * 24)
        rng.choices.assert_called_once()

        exam_run = dqn.play(FakeEnv(), agent, 1, "EXAM")
        self.assertEqual({step[2] for step in exam_run["trace"]}, {0})

    def test_pitch_wrap_and_v2_q_table_migration(self):
        self.assertAlmostEqual(wrap(-6.15), -6.15 + 2 * 3.141592653589793, places=6)
        old = {"2016221": [1.0, 2.0, 3.0], "2616221": [4.0, 5.0, 6.0], "2316221": [0.0, 0.0, 1.0]}
        new = migrate_q(old, None)
        self.assertEqual(set(new), {"2016221", "2116221", "2716221", "2816221", "2416221"})
        self.assertEqual(new["2116221"], [1.0, 2.0, 3.0])
        self.assertIs(migrate_q(new, real.STATE_VERSION), new)

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_dqn_learns_terminal_nstep_returns_and_round_trips(self):
        with tempfile.TemporaryDirectory() as work:
            agent = dqn.Agent(Path(work), memory=5000)
            import random
            rng = random.Random(1)
            for _ in range(200):
                dqn.play(FakeEnv(pitch_after=12), agent, 1, "T", epsilon=1.0, learn=True, rng=rng)
            done = agent.replay.done[:agent.replay.size]
            self.assertGreater(agent.replay.size, 2000)
            self.assertEqual(done.sum(), 200 * dqn.NSTEP)  # every pending n-step return ends at the crash
            self.assertIsNotNone(agent.learn(300))
            agent.episode, agent.best = 7, 42
            agent.save()
            fresh = dqn.Agent(Path(work), memory=5000)
            self.assertTrue(fresh.load())
            self.assertEqual((fresh.episode, fresh.best, fresh.replay.size), (7, 42, agent.replay.size))
            x = dqn.features(FakeEnv().reset(), 1)
            self.assertEqual(list(fresh.q(x)), list(agent.q(x)))

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_elite_replay_keeps_only_runs_past_the_hard_climb_and_is_seeded_from_the_log(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as work:
            agent = dqn.Agent(Path(work), memory=5000)
            for i in range(3000):
                agent.replay.add(np.full(dqn.DIM, i, np.float32), 2, 1.0, np.zeros(dqn.DIM, np.float32), 0.0, 1)
            log = Path(work) / "episodes.csv"
            log.write_text("episode,distance_m,transitions\n1,129,1000\n2,180,1500\n3,85,3000\n")
            dqn.seed_elite(agent, log)
            self.assertEqual(agent.elite.size, 500)                 # only the 180 m run
            self.assertEqual(agent.elite.s[0, 0], 1000)             # exactly that run's transitions
            self.assertIsNotNone(agent.learn(5))
            agent.save()
            fresh = dqn.Agent(Path(work), memory=5000)
            fresh.load()
            self.assertEqual(fresh.elite.size, 500)

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_warm_start_uses_legacy_weights_without_replay_or_records(self):
        with tempfile.TemporaryDirectory() as work:
            source = dqn.Agent(Path(work), memory=4)
            source.episode, source.best = 850, 3944
            x = dqn.features(FakeEnv().reset(), 1)
            source.replay.add(x, 2, 1.0, x, 0.0, 1)
            source.remember(3944, 0, 1)
            source.save()
            path = Path(work) / "latest.pt"
            legacy = dqn.torch.load(path, weights_only=True)
            del legacy["reward_version"]
            dqn.torch.save(legacy, path)

            agent = dqn.Agent(Path(work), memory=4)
            with self.assertRaisesRegex(ValueError, "incompatible reward version"):
                agent.load()
            self.assertTrue(agent.load(path, resume=False))
            self.assertEqual(list(agent.q(x)), list(source.q(x)))
            self.assertEqual(agent.episode, 850)
            self.assertEqual((agent.replay.size, agent.elite.size, agent.best), (0, 0, 0))


class HudDistanceTests(unittest.TestCase):
    def test_repeated_outlier_cannot_override_reachable_peak(self):
        tracker = real.Tracker()
        tracker.update_distance(3944, 1000.0)
        self.assertEqual(tracker.distance, 0)
        tracker.odometer = 394.0
        tracker.update_distance(394, 1058.83)
        for t in (1058.92, 1059.02, 1059.12):
            tracker.update_distance(3944, t)
        self.assertEqual(tracker.distance, 394)
        tracker.update_distance(39, 1059.2)
        self.assertEqual(tracker.distance, 394)
        tracker.update_distance(398, 1059.3)
        self.assertEqual(tracker.distance, 398)

    def test_long_ocr_gap_needs_motion_to_accept_large_progress(self):
        tracker = real.Tracker()
        tracker.update_distance(0, 1000.0)
        tracker.update_distance(100, 1010.0)
        self.assertEqual(tracker.distance, 0)
        tracker.odometer = 94.0
        tracker.update_distance(100, 1010.1)
        self.assertEqual(tracker.distance, 100)

    def test_fills_split_glyph_without_joining_separate_digits(self):
        import numpy as np
        import vision

        frame = np.zeros((360, 640, 3), np.uint8)
        frame[25:43, 182:191] = 255
        frame[25:43, 186] = 0
        frame[31:36, 192] = 255
        frame[25:43, 194:202] = 255
        self.assertEqual([(x, g.shape[1]) for x, g in vision.glyphs(frame)], [(32, 9), (44, 8)])


class OdometryTests(unittest.TestCase):
    def test_road_scroll_measures_forward_and_backward_motion(self):
        import numpy as np
        import vision
        rng = np.random.default_rng(0)
        texture = rng.integers(60, 180, 1200)

        def frame(offset, lift):
            f = np.zeros((360, 640, 3), np.uint8)
            f[:] = (180, 225, 235)                      # sky
            top = 150 + lift
            for x in range(640):
                v = texture[x + offset]
                f[top:top + 12, x] = (v, max(v - 30, 0), max(v - 60, 0))   # brown road band
                f[top + 12:, x] = (80, 110, 20)         # grass
            return f

        base = vision.road_signal(frame(100, 0))
        self.assertEqual(vision.road_scroll(base, vision.road_signal(frame(107, 5))), 7)
        self.assertEqual(vision.road_scroll(base, vision.road_signal(frame(91, -4))), -9)

    def test_rollback_below_peak_costs_progress_and_regaining_it_pays_back(self):
        env = real.RealHill(None)
        env.peak, env.position, env.last_odometer = 0, 0.0, 0.0
        f = {"distance": 130, "odometer": 130.0}
        self.assertEqual(env.progress(f), 3.0)          # HUD jump is clipped per step
        env.peak = 130
        env.position = 130.0
        self.assertAlmostEqual(env.progress({"distance": 130, "odometer": 128.0}), -2.0)
        self.assertAlmostEqual(env.progress({"distance": 130, "odometer": 129.5}), 1.5)
        self.assertAlmostEqual(env.progress({"distance": 130, "odometer": 133.0}), 0.5)  # capped at peak
        self.assertAlmostEqual(env.progress({"distance": 131, "odometer": 134.0}), 1.0)  # new ground from HUD


class CoinReaderTests(unittest.TestCase):
    CALIB = Path(__file__).parent / "runs" / "game" / "calib"

    @unittest.skipUnless((CALIB / "u1.png").exists(), "calibration screenshots missing")
    def test_reads_menu_coin_balance_before_and_after_purchase(self):
        import numpy as np
        from PIL import Image
        import game
        read = lambda n: game.coins(np.asarray(Image.open(self.CALIB / n).convert("RGB")))
        self.assertEqual(read("u1.png"), 5030)
        self.assertEqual(read("u3.png"), 1030)


class StageLockTests(unittest.TestCase):
    def frame_with_card(self, card):
        import numpy as np
        frame = np.full((360, 640, 3), 40, np.uint8)
        frame[40:200, 190:440] = card
        return frame

    def test_recognises_only_the_countryside_card(self):
        import numpy as np
        from PIL import Image
        import game
        card = np.asarray(Image.open(game.STAGE_CARD).convert("RGB"))
        self.assertTrue(game.countryside_card(self.frame_with_card(card)))
        desert = card.copy()
        desert[110:158] = (215, 200, 140)   # same title, sand instead of grass hills
        self.assertFalse(game.countryside_card(self.frame_with_card(desert)))

    def test_run_check_needs_grass_on_the_ground(self):
        import numpy as np
        import game
        frame = np.full((360, 640, 3), (120, 105, 90), np.uint8)   # rock/dirt stage
        self.assertFalse(game.countryside_run(frame))
        frame[200:230] = (90, 170, 40)                              # grass strip
        self.assertTrue(game.countryside_run(frame))

    def test_wrong_stage_is_reselected_before_the_episode(self):
        import numpy as np
        rock = np.full((360, 640, 3), (120, 105, 90), np.uint8)
        grass = rock.copy(); grass[200:240] = (90, 170, 40)
        env = real.RealHill.__new__(real.RealHill)
        env.session = Mock()
        env.session.restart.return_value = rock
        env.session.frame.return_value = grass
        env.session.select_stage.return_value = grass
        env.on_countryside = Mock(side_effect=[False, True])
        env.tracker = Mock()
        env.tracker.reader.read.return_value = 0
        env.reset()
        env.session.select_stage.assert_called_once()


class GracefulStopTests(unittest.TestCase):
    @unittest.skipIf(dqn is None, "torch not installed")
    def test_stop_file_ends_training_between_episodes(self):
        with tempfile.TemporaryDirectory() as work:
            stop = Path(work) / "STOP"
            stop.touch()
            args = Mock(output=Path(work) / "run", memory=10, warm_start=None, practice=True, episodes=5)
            with unittest.mock.patch.object(dqn, "STOP_FILE", stop), \
                    unittest.mock.patch.object(dqn, "RealHill"), unittest.mock.patch.object(dqn, "Session"), \
                    unittest.mock.patch.object(dqn, "play") as play:
                dqn.train(args)
            play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
