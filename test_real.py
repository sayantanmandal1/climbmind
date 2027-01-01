import random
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
        self.position = 0.0
        self.f = {"speed": 0.0, "pitch": 0.0, "spin": 0.0, "grade0": 0.0, "grade5": 0.0,
                  "fuel": 1.0, "grounded": True, "distance": 0}
        return dict(self.f)

    def step(self, action):
        self.steps += 1
        self.f["distance"] += max(action, 0)
        self.position = float(self.f["distance"])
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
        agent = Mock(caps={})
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

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_pre_track_memory_checkpoint_and_replay_keep_the_same_policy(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as work:
            old = dqn.network()
            opt = dqn.torch.optim.Adam(old.parameters())
            old(dqn.torch.zeros(1, dqn.BASE)).sum().backward()
            opt.step()
            path = Path(work) / "latest.pt"
            dqn.torch.save({"net": old.state_dict(), "target": old.state_dict(), "episode": 9, "best": 800,
                            "opt": opt.state_dict(), "reward_version": real.REWARD_VERSION}, path)
            legacy = np.zeros((3, dqn.BASE), np.float32)
            np.savez(Path(work) / "replay.npz", s=legacy, s2=legacy, a=np.zeros(3, np.int64),
                     g=np.zeros(3, np.float32), done=np.zeros(3, np.float32), k=np.ones(3, np.float32), pos=3)
            agent = dqn.Agent(Path(work), memory=10)
            self.assertTrue(agent.load())
            self.assertEqual(len(agent.opt.state), 6)    # the body keeps its Adam statistics
            self.assertEqual(agent.replay.size, 3)
            self.assertTrue((agent.replay.s[:3, dqn.BASE] == dqn.UNKNOWN).all())
            x = dqn.features(FakeEnv().reset(), 1, 755.0)
            with dqn.torch.no_grad():
                expected = old(dqn.torch.from_numpy(x[:dqn.BASE])[None])[0].numpy()
            self.assertTrue(np.allclose(agent.q(x), expected))
            # the memory only changes decisions at the place it was learned
            with dqn.torch.no_grad():
                agent.net.map.weight[75].fill_(1.0)
            self.assertFalse(np.allclose(agent.q(x), expected))
            far = dqn.features(FakeEnv().reset(), 1, 300.0)
            self.assertTrue(np.allclose(agent.q(far), old(dqn.torch.from_numpy(far[:dqn.BASE])[None])[0]
                                        .detach().numpy()))

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_death_spots_are_where_runs_keep_ending_and_get_extra_exploration(self):
        runs = [(357, "crash")] * 20 + [(755, "crash")] * 5 + [(900, "out of fuel")] + [(400, "crash")] * 50
        runs += [(1800, "time limit")] * 10
        self.assertEqual(dqn.hotspots(runs), [350, 400, 750])
        self.assertTrue(dqn.near_hotspot(725, [750]))
        self.assertFalse(dqn.near_hotspot(715, [750]))

        rng = Mock()
        rng.random.return_value = .02          # above the normal pulse rate, below the hot-zone rate
        rng.choices.return_value = [1]
        agent = Mock(caps={})
        agent.q.return_value.argmax.return_value = 1
        run = dqn.play(FakeEnv(), agent, 1, "TRAIN", epsilon=.03, rng=rng, hot=[60])
        self.assertEqual({step[2] for step in run["trace"]}, {0})       # far from the spot: greedy coast
        run = dqn.play(FakeEnv(), agent, 1, "TRAIN", epsilon=.03, rng=rng, hot=[30])
        self.assertIn(1, {step[2] for step in run["trace"]})            # inside the zone: explores
        self.assertEqual(rng.choices.call_args.kwargs["weights"], (1, 1, 1))

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_shield_turns_gas_into_brake_only_when_tipping_backwards(self):
        self.assertEqual(dqn.shield(1, {"pitch": 1.3}), (-1, True))
        self.assertEqual(dqn.shield(1, {"pitch": 0.9}), (1, False))       # normal steep climb keeps the gas
        self.assertEqual(dqn.shield(0, {"pitch": 1.3}), (0, True))        # v19: coasting is left alone (v12.1)
        self.assertEqual(dqn.shield(0, {"pitch": 1.3}, brake_coast=True), (-1, True))

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_forward_rolls_back_off_a_slope_then_takes_a_run_up_from_level_ground(self):
        drive = dqn.Forward()
        wall = {"distance": 843, "speed": 0.0, "grounded": True, "pitch": 0.7}
        self.assertEqual(drive(1, wall, 0.0), 1)                          # just arrived
        self.assertEqual(drive(1, wall, 1.0), 1)                          # not stalled long enough
        self.assertEqual(drive(1, wall, 2.0), 0)                          # nose-up and stalled: roll back
        self.assertEqual(drive(1, {**wall, "speed": -5.0}, 3.0), 0)       # still rolling back
        self.assertEqual(drive(0, {**wall, "pitch": 0.1}, 4.0), -1)       # level: back up further
        self.assertEqual(drive(0, {**wall, "pitch": 0.0, "speed": -3.0}, 5.0), -1)
        self.assertEqual(drive(-1, {**wall, "pitch": 0.0}, 5.6), 1)       # then charge
        self.assertEqual(drive(0, {**wall, "pitch": 0.2, "speed": 9.0}, 6.5), 1)   # keeps charging at speed
        self.assertEqual(drive(0, {**wall, "grounded": False, "pitch": 0.2, "speed": 9.0}, 6.6), 0)
        self.assertEqual(drive(0, {**wall, "pitch": 0.9, "speed": 7.0}, 7.0), 0)   # wall reached: net decides
        wedged = dqn.Forward()
        wedged(0, wall, 0.0)
        self.assertEqual(wedged(0, wall, 9.0), -1)                        # wedged: back up anyway
        self.assertEqual(wedged(0, wall, 10.6), 1)
        self.assertEqual(wedged(0, {**wall, "distance": 844, "pitch": 0.9}, 11.0), 0)  # progress: control back
        self.assertEqual(drive(-1, {**wall, "speed": 8.0}, 20.0), -1)     # moving fast: untouched
        no_backup = dqn.Forward(back_seconds=0.0)
        no_backup(0, wall, 0.0)
        no_backup(0, wall, 2.0)
        self.assertEqual(no_backup(0, {**wall, "pitch": 0.1}, 3.0), 1)    # A/B: charge as soon as level

    def test_ab_report_compares_hill_pass_rates_per_setting(self):
        import ab
        runs = [({"brake_coast": True}, 900), ({"brake_coast": True}, 845), ({"brake_coast": False}, 845),
                ({"brake_coast": False}, 700)]
        rows = ab.summarize(runs, hill=838, past=855)
        self.assertEqual(rows[("brake_coast", True)], {"n": 2, "median": 900, "reached": 2, "passed": 1})
        self.assertEqual(rows[("brake_coast", False)]["reached"], 1)
        self.assertAlmostEqual(ab.p_value(50, 100, 50, 100), 1.0)
        self.assertLess(ab.p_value(60, 100, 20, 100), 0.001)

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_forward_holds_gas_on_a_slow_climb_but_not_when_steep_fast_or_airborne(self):
        drive = dqn.Forward()
        climb = {"distance": 838, "speed": 3.0, "grounded": True, "pitch": 0.5}
        self.assertEqual(drive(0, climb, 0.0), 1)
        self.assertEqual(drive(0, {**climb, "pitch": 0.9}, 0.1), 0)       # steep: network and shield decide
        self.assertEqual(drive(0, {**climb, "speed": 9.0}, 0.2), 0)       # fast enough already
        self.assertEqual(drive(0, {**climb, "grounded": False}, 0.3), 0)
        self.assertEqual(drive(-1, {**climb, "pitch": 0.1}, 0.4), -1)     # flat ground: untouched

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_overlay_renders_for_the_network_and_the_rule_pilot(self):
        f = {"distance": 812, "speed": 9.5, "pitch": 0.3, "fuel": 0.6}
        self.assertIn("Q[brake", dqn.overlay("TRAIN", 7960, 1, f, [0.1, 0.2, 0.3], 1239, .03, 12.0)[1])
        self.assertIn("rule pilot", dqn.overlay("PILOT", 1, -1, f, None, 1239, 0, 12.0)[1])

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_shield_holds_off_gas_until_the_nose_is_back_down(self):
        self.assertEqual(dqn.shield(1, {"pitch": 0.95}, latched=True), (0, True))
        self.assertEqual(dqn.shield(-1, {"pitch": 0.95}, latched=True), (-1, True))
        self.assertEqual(dqn.shield(1, {"pitch": 0.8}, latched=True), (1, False))

    def test_course_notes_cap_only_where_slow_approaches_survive_more(self):
        import notes
        rng = random.Random(1)
        runs = []
        for _ in range(400):
            v = rng.uniform(0, 20)
            prof = [v] * 200                          # 5 m bins: 0-1000 m
            past_800 = rng.random() < (.95 if v <= 8 else .6)
            distance = 900 if past_800 else 805
            runs.append([distance, "crash", prof])
        caps = notes.speed_caps(runs, [500, 800])
        self.assertNotIn(500, caps)
        start, end, cap = caps[800]
        self.assertTrue(760 <= start < end <= 800 and 6 <= cap <= 10)
        self.assertEqual(notes.speed_caps(runs[:30], [800]), {})   # too little evidence

    def test_governor_lifts_the_gas_over_the_cap_and_brakes_well_over_it(self):
        import notes
        caps = {800: (780, 790, 8)}
        self.assertEqual(notes.govern(1, {"speed": 10}, 785, caps), 0)
        self.assertEqual(notes.govern(1, {"speed": 14}, 785, caps), -1)
        self.assertEqual(notes.govern(1, {"speed": 6}, 785, caps), 1)
        self.assertEqual(notes.govern(1, {"speed": 14}, 700, caps), 1)     # outside the window

    def test_collapsed_policy_rolls_back_to_the_champion_once(self):
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            exams, marker = work / "exams.csv", work / "rollback.json"
            exams.write_text("episode,median_m\n100,800\n125,300\n", encoding="utf-8")
            self.assertFalse(dqn.should_roll_back(exams, marker, 808))       # one bad exam can be noise
            with exams.open("a", encoding="utf-8") as file:
                file.write("150,290\n")
            self.assertTrue(dqn.should_roll_back(exams, marker, 808))
            marker.write_text('{"episode": 150}')
            with exams.open("a", encoding="utf-8") as file:
                file.write("175,280\n")
            self.assertFalse(dqn.should_roll_back(exams, marker, 808))       # fresh start after the rollback

            champion = dqn.network()
            dqn.torch.save({"net": champion.state_dict()}, work / "champion.pt")
            agent = dqn.Agent(work, memory=10)
            agent.warm = 0
            agent.restore(work / "champion.pt")
            self.assertTrue(dqn.torch.equal(agent.net.body[0].weight, champion[0].weight))
            self.assertEqual(agent.warm, dqn.WARMUP)
            self.assertEqual(float(agent.net.map.weight.abs().sum()), 0.0)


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

    def test_speed_falls_back_to_the_hud_when_the_road_scroll_misses(self):
        history = [(10.0 + i / 10, 500 + i) for i in range(10)]          # 10 m/s on the HUD
        self.assertAlmostEqual(real.fused_speed(0.0, history, 10.9, 509), 10.0, places=5)
        self.assertEqual(real.fused_speed(12.5, history, 10.9, 509), 12.5)  # a working scroll is kept
        self.assertAlmostEqual(real.fused_speed(26.0, history, 10.9, 509), 10.0, places=5)  # scroll spike
        parked = [(10.0 + i / 10, 500) for i in range(10)]
        self.assertEqual(real.fused_speed(-3.0, parked, 10.9, 500), -3.0)   # rolling back below the peak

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

    def test_vehicle_card_only_matches_big_finger(self):
        import numpy as np
        import game
        from PIL import Image
        card = np.asarray(Image.open(game.VEHICLE_CARD).convert("RGB"))
        self.assertTrue(game.training_vehicle_card(self.frame_with_card(card)))
        bike = card.copy()
        bike[30:150, 40:220] = (40, 40, 45)   # same panel, a different (dark) vehicle in it
        self.assertFalse(game.training_vehicle_card(self.frame_with_card(bike)))

    def test_unlock_popup_is_recognised_by_its_white_x(self):
        import numpy as np
        import game
        frame = np.full((360, 640, 3), (56, 66, 77), np.uint8)
        self.assertFalse(game.popup_close(frame))
        frame[22:44, 434:458] = 255
        self.assertTrue(game.popup_close(frame))

    def test_run_check_needs_grass_on_the_ground(self):
        import numpy as np
        import game
        frame = np.full((360, 640, 3), (120, 105, 90), np.uint8)   # rock/dirt stage
        self.assertFalse(game.countryside_run(frame))
        frame[200:230] = (90, 170, 40)                              # grass strip
        self.assertTrue(game.countryside_run(frame))
        frame[:] = (120, 105, 90)
        frame[280:290] = (90, 170, 40)                              # Big Finger: zoomed-out camera, lower grass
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


class CoachTests(unittest.TestCase):
    def test_thompson_sampling_favours_the_strategy_that_passes_the_wall(self):
        import random
        import coach
        with tempfile.TemporaryDirectory() as work:
            c = coach.Coach(Path(work))
            self.assertIsNone(c.wall)
            self.assertIsNone(c.record("ai", 900))                     # no wall yet: nothing to judge
            c.seed([842, 300, 515, 840, 845] * 10)
            self.assertIn(c.wall, range(835, 843))
            self.assertIsNone(c.record("ai", 515))                     # never reached the wall
            for _ in range(30):
                self.assertFalse(c.record("ai", 845))
                self.assertTrue(c.record("climb80", 900))
            picks = [coach.Coach(Path(work)).pick(random.Random(s)) for s in range(200)]
            self.assertGreater(picks.count("climb80"), 150)
            self.assertEqual(c.best(), "climb80")

    def test_counts_shrink_when_the_wall_moves_on(self):
        import coach
        with tempfile.TemporaryDirectory() as work:
            c = coach.Coach(Path(work))
            c.seed([840] * 40)
            for _ in range(60):
                c.record("climb65", 840)
            self.assertEqual(c.state["stats"]["climb65"], [0, 60])
            n = 0
            while c.wall < 900:
                c.record("climb65", 955)
                n += 1
            self.assertIn(c.wall, range(950, 956))
            passes, tries = c.state["stats"]["climb65"]
            self.assertLess(tries, (60 + n) / 2)            # old evidence shrunk to a head start
            self.assertLess(passes, n / 2)


class WallPracticeTests(unittest.TestCase):
    def test_finds_the_crest_where_most_runs_die_even_across_a_bin_edge(self):
        import practice
        runs = [357, 358, 359, 360, 356] * 8 + [131, 275, 531, 140, 600] * 4
        self.assertIn(practice.find_wall(runs), range(350, 357))
        self.assertIsNone(practice.find_wall(list(range(100, 1000, 15))))  # no repeated death point
        self.assertIsNone(practice.find_wall([357] * 10))                    # too few runs to judge

    def test_snapshot_is_taken_before_the_wall_reused_then_refreshed_and_dropped_when_solved(self):
        import practice
        healthy = {"pitch": .1, "speed": 12, "grounded": True, "fuel": .8}
        with tempfile.TemporaryDirectory() as work:
            drill = practice.Practice(Path(work))
            drill.update([357] * 40)
            self.assertFalse(drill.wants_snapshot(300, healthy))       # too early
            self.assertFalse(drill.wants_snapshot(330, dict(healthy, pitch=1.2)))
            self.assertTrue(drill.wants_snapshot(330, healthy))
            drill.saved(330)
            restarted = practice.Practice(Path(work))                  # survives a trainer restart
            restarted.update([357] * 40)
            self.assertTrue(restarted.ready())
            for _ in range(practice.REFRESH):
                drill.used()
            self.assertFalse(drill.ready())
            self.assertTrue(drill.wants_snapshot(331, healthy))
            drill.saved(331)
            drill.update([357] * 10 + [531] * 40)                       # 357 m is solved
            self.assertFalse(drill.ready())
            self.assertEqual(drill.checkpoint, 501)

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_log_gains_start_column_and_practice_runs_do_not_count_as_full_runs(self):
        with tempfile.TemporaryDirectory() as work:
            log = Path(work) / "episodes.csv"
            log.write_text(",".join(dqn.LOG_HEADER[:-1]) + "\n1,357,crash,40,400,0.03,400,357,t\n")
            dqn.migrate_log(log)
            dqn.migrate_log(log)
            with log.open("a", encoding="utf-8") as file:
                file.write("2,560,crash,30,300,0.1,700,560,t,331\n")
            self.assertEqual(log.read_text().splitlines()[0], ",".join(dqn.LOG_HEADER))
            self.assertEqual(dqn.full_run_distances(log), [357])

    def test_snapshot_pause_does_not_count_towards_the_stuck_timer(self):
        env = real.RealHill.__new__(real.RealHill)
        env.tracker = real.Tracker.__new__(real.Tracker)
        real.Tracker.reset(env.tracker)
        env.tracker.accepted_t = env.tracker.last_t = 100.0
        env.tracker.motion.append((100.0, 5.0))
        env.t0, env.best_time, env.next_tick = 60.0, 95.0, 100.1
        env._shift_clock(33.0)
        self.assertEqual((env.t0, env.best_time, env.next_tick), (93.0, 128.0, 133.1))
        self.assertEqual(env.tracker.motion[0], (133.0, 5.0))
        self.assertEqual(env.tracker.accepted_t, 133.0)

    def test_snapshot_command_reads_the_console_reply_string(self):
        with unittest.mock.patch.object(real.device, "adb", return_value="OK\r\n") as adb:
            real.snapshot_command("save", "wall")
        adb.assert_called_once_with("emu", "avd", "snapshot", "save", "wall", timeout=240, text=True)
        with unittest.mock.patch.object(real.device, "adb", return_value="KO: no such snapshot\r\nOK\r\n"):
            with self.assertRaises(RuntimeError):
                real.snapshot_command("load", "wall")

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

    @unittest.skipIf(dqn is None, "torch not installed")
    def test_trainer_exits_when_runs_keep_ending_at_zero(self):
        with tempfile.TemporaryDirectory() as work:
            args = Mock(output=Path(work) / "run", memory=10, warm_start=None, practice=False, episodes=10,
                        eval_every=0, record_every=1000, updates=0, epsilon=.1, min_epsilon=.03, decay=100,
                        time_limit=None)
            zero = {"distance": 0, "end": "stuck", "seconds": 25.0, "steps": 250}
            with unittest.mock.patch.object(dqn, "STOP_FILE", Path(work) / "STOP"), \
                    unittest.mock.patch.object(dqn, "RealHill"), unittest.mock.patch.object(dqn, "Session"), \
                    unittest.mock.patch.object(dqn, "play", side_effect=lambda *a, **k: dict(zero)) as play:
                with self.assertRaises(SystemExit):
                    dqn.train(args)
            self.assertEqual(play.call_count, dqn.DEAD_RUNS)


class ExpertDemoTests(unittest.TestCase):
    def test_ghost_pilot_rolls_instead_of_arriving_faster_than_the_expert(self):
        import pilot
        ghost = [10.0] * 900
        f = {"pitch": 0.1, "spin": 0.0, "grounded": True, "distance": 830, "speed": 20.0, "grade5": 0.0}
        self.assertEqual(pilot.decide(f, pilot.DEFAULTS, ghost), 0)
        self.assertEqual(pilot.decide({**f, "speed": 11.0}, pilot.DEFAULTS, ghost), 1)
        self.assertEqual(pilot.decide(f, pilot.DEFAULTS, None), 1)              # no profile: plain recipe
        self.assertEqual(pilot.decide({**f, "distance": 5000}, pilot.DEFAULTS, ghost), 1)  # past the demo

    def test_replay_pilot_presses_the_experts_pedal_but_still_refuses_a_backflip(self):
        import pilot
        pedals = [(1.0, 0.0)] * 900
        pedals[842] = (0.3, 0.1)      # expert lets off at the crest
        pedals[852] = (0.4, 0.6)      # and brakes on the way down
        p = {**pilot.DEFAULTS, "flip": 1.35, "ease": 1.25}
        f = {"pitch": 1.1, "spin": 0.0, "grounded": True, "distance": 830, "speed": 12.0, "grade5": 0.0}
        self.assertEqual(pilot.decide(f, p, None, pedals), 1)                       # steep but expert held gas
        self.assertEqual(pilot.decide({**f, "distance": 840}, p, None, pedals), 0)
        self.assertEqual(pilot.decide({**f, "distance": 850, "pitch": 0}, p, None, pedals), -1)
        self.assertEqual(pilot.decide({**f, "pitch": 1.4}, p, None, pedals), -1)  # past the flip limit
    def test_clean_drops_hud_misreads_that_jump_or_count_down(self):
        import demo
        kept = demo.clean([0, .1, .2, .3, .4], [10, 910, 11, 9, 12])
        self.assertEqual(kept, [(0, 10), (.2, 11), (.4, 12)])

    def test_profile_times_the_expert_through_each_metre(self):
        import demo
        rows = [{"t": i / 10, "distance": i, "gas": int(i < 20), "brake": int(i >= 20)} for i in range(40)]
        out = demo.profile(rows, window=2)
        self.assertAlmostEqual(out[10]["speed"], 10.0)
        self.assertEqual((out[5]["gas"], out[5]["brake"]), (1.0, 0.0))
        self.assertEqual((out[35]["gas"], out[35]["brake"]), (0.0, 1.0))

    def test_pressed_pedal_plate_sits_lower(self):
        import demo
        import numpy as np
        frame = np.zeros((demo.H, demo.W, 3), np.uint8)
        x0, x1 = demo.PEDALS["gas"]
        frame[360 + 23:360 + 120, x0:x1] = 180
        self.assertFalse(demo.pedal_down(frame, "gas"))
        frame[360 + 23:360 + 32, x0:x1] = 0
        self.assertTrue(demo.pedal_down(frame, "gas"))


class LagWatchdogTests(unittest.TestCase):
    def write(self, folder, name, trace):
        import json
        (folder / name).write_text(json.dumps({"trace": trace}))

    def test_flags_a_chunk_whose_episodes_repeat_frames(self):
        import supervise
        with tempfile.TemporaryDirectory() as work:
            traces = Path(work) / "traces"
            traces.mkdir()
            smooth = [[i / 10, i, 1, 0.1 * i, 10 + i, 1.0] for i in range(100)]
            frozen = [smooth[i - 1] if i % 10 == 0 and i else row for i, row in enumerate(smooth)]
            for e in range(5):
                self.write(traces, f"ep{e:05d}.json", smooth)
            self.assertFalse(supervise.lagging(Path(work), 0))
            for e in range(5, 11):
                self.write(traces, f"ep{e:05d}.json", frozen)
            self.assertTrue(supervise.lagging(Path(work), 0))

    def test_only_one_supervisor_can_hold_the_lock(self):
        import supervise
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "supervisor.lock"
            first = supervise.acquire_lock(path)
            self.assertIsNotNone(first)
            self.assertIsNone(supervise.acquire_lock(path))
            first.close()
            again = supervise.acquire_lock(path)
            self.assertIsNotNone(again)
            again.close()


class ControlRateTests(unittest.TestCase):
    def tearDown(self):
        real.STEP = 0.1

    def test_frame_counts_keep_their_duration_at_a_faster_rate(self):
        self.assertEqual(real.ticks(real.FLIP_FRAMES), 4)
        real.STEP = 0.04
        self.assertEqual(real.ticks(real.FLIP_FRAMES), 10)   # still 0.4 s upside down
        self.assertEqual(real.ticks(10), 25)                  # pedal refresh still every second
        real.STEP = 1.0
        self.assertEqual(real.ticks(3), 1)


if __name__ == "__main__":
    unittest.main()
