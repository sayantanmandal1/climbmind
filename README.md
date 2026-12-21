# Hill Lab

A reproducible reinforcement-learning experiment in an original uphill-driving simulator. This is the simulator phase, not an Android game bot. The simulated and Android games have different physics, and this policy expects structured observations, not raw screenshots.

## Large training files

Episode videos, replay/elite buffers (`.npz`), calibration recordings and per-episode traces are excluded by `.gitignore` because the trainer rewrites them constantly. A full snapshot is attached to the [artifacts-2026-12-18 release](https://github.com/sayantanmandal1/climbmind/releases/tag/artifacts-2026-12-18); extract it in this directory with `tar -xzf climbmind-training-artifacts.tar.gz`.

## Run on Windows

From this directory, using the configured Python environment:

```powershell
& '.\.venv\Scripts\python.exe' -m unittest -v
& '.\.venv\Scripts\python.exe' '.\lab.py' train --episodes 4500 --interval 250
& '.\.venv\Scripts\python.exe' '.\lab.py' evaluate
& '.\.venv\Scripts\python.exe' '.\lab.py' stress --target 3000
& '.\.venv\Scripts\python.exe' '.\report.py' '.\runs\first'
```

During training, the terminal and `runs\first\progress.csv` show validation results on a fixed set of 12 hills. Resume with, for example, `train --resume --episodes 9000 --interval 250`. The episode total includes previous attempts. The latest policy is saved at each logging interval; the best checkpoint is selected by validation completion count, then median distance. Episodes after the last checkpoint are replayed deterministically on resume.

`evaluation.json` records results from 24 separate test hills for both the gas-only and learned controllers. `stress-3000.json` uses a third, separate set of hills with a longer distance limit. `dashboard.html` is a standalone report with the learning curve and interactive side-by-side-condition replays on the first test hill. A successful finite run is not evidence of infinite play.

## Narrated video

Install the optional video dependency with `& '.\.venv\Scripts\python.exe' -m pip install '.[video]'`. With FFmpeg on PATH, run:

```powershell
& '.\.venv\Scripts\python.exe' '.\video.py' '.\runs\first'
```

This exports a compressed H.264 MP4 with offline Windows synthetic narration, on-screen captions, an animated training curve, and replays of both controllers. It reconstructs the simulator experiment from saved metrics and trajectories; it is not a continuous screen recording.

## Android verification

Use the genuinely installed original Hill Climb Racing on a dedicated Android emulator. Keep the vehicle, stage, and upgrades fixed for measurements and avoid account, store, or leaderboard interactions. The simulator policy is not ready to drive the actual game: the Android phase requires calibrating reliable visual observations, distance scoring, control timing, and restart detection before training or comparing actual-game runs.

After the emulator is booted and the game is open, verify the connection with
`& '.\.venv\Scripts\python.exe' '.\android_probe.py'`. Add `--frame '.\runs\countryside.png'`
to save one calibration frame. This probe does not send game inputs.

The Android DQN learns from the real game through emulator frames. The Jeep (Hill Climber) is
fully upgraded and stalled on the 750 m hill, so from v11 training drives the Big Finger monster
truck (also red, so the vision is unchanged). Resume it with
`& '.\.venv\Scripts\python.exe' '.\supervise.py' --agent dqn --output '.\runs\game\dqn-bigfinger' --warm-start '.\runs\game\bigfinger-seed.pt'`
(the seed is the Jeep champion with its track memory zeroed; the Jeep history stays in `runs\game\dqn-countryside`).
The upgrade step buys the same four TUNE card slots for any car; for Big Finger they are engine, suspension,
roll cage and fuel tank, although `game.CARDS` still uses the Jeep's names
(one car upgrade attempt per chunk; `--upgrade-every N` spaces purchases out, `--no-upgrades` freezes the car). After each chunk the supervisor cold-boots the emulator if most episodes show frozen frames (a degraded emulator runs ~25% slower and wrecks the policy).
Only one supervisor can run at a time (`runs\game\supervisor.lock`). To keep training going
unattended, the scheduled task `ClimbMind keeper` runs `.venv\Scripts\pythonw.exe keep.py` every
10 minutes and relaunches the supervisor if it is not running. Create it with
`schtasks /Create /F /SC MINUTE /MO 10 /TN "ClimbMind keeper" /TR "\"<repo>\.venv\Scripts\pythonw.exe\" \"<repo>\keep.py\""`.
The policy network has a track memory: a learned vector per 10 m of the course, added to the
first hidden layer. It starts at zero, so the policy only changes where experience teaches it to,
for example easing off before a crest it keeps flipping on. Training also finds death spots
(10 m bins where at least 4 of the last 300 full runs died and at least 15% of runs that got
there died) and explores 30% of the time, with all pedals equally likely, from 50 m before each one.
Exams stay greedy.
when no other trainer is using the emulator. To initialize a fresh output directory from the
legacy champion, add `--warm-start '.\runs\game\dqn\champion.pt'`. This keeps the policy and
its exploration schedule, but leaves old replay, scores, and optimizer state behind. Every run
start is checked for Countryside grass; if a daily event or another stage is on screen, the
trainer re-selects the Countryside card in the STAGE carousel (`countryside_card.png`). Runs end
as stuck only after 25 s without a new distance record. The HUD
filter rejects backwards and physically implausible distance readings even if they repeat.
Training uses six-tick exploratory pedal pulses (about
0.6 seconds at 10 Hz); greedy exams still choose an action every tick without exploration.
Wall practice (`practice.py`, opt-in with `dqn.py train --practice`) finds the distance where most
recent full runs die, saves an emulator snapshot about 30 m before it during a healthy run, and
starts half of the training episodes from that snapshot with 10% exploration. The snapshot is
re-taken every 20 uses and dropped once the wall moves. `episodes.csv` records the start distance
in `start_m` (0 = full run); exams always start from 0 m. It is off by default: with the emulator
on `-gpu host`, loading a snapshot left the game display frozen (episodes 1633-1639). The trainer
exits after three 0 m runs in a row so the supervisor cold-boots a frozen emulator. To pause training, create
`runs\game\STOP`: the trainer finishes its current episode before it exits.
Track typical performance and repeated failures separately from the best run:
`& '.\.venv\Scripts\python.exe' '.\status.py' '.\runs\game\dqn-bigfinger' 0`
(`dqn-countryside` for the Jeep history).
The Android exam recordings are in `runs\game\dqn-countryside\video`; the simulator dashboard above
does not report Android results. `runs\game\dqn` after episode 790 and all of
`runs\game\dqn-verified` were played on other stages and are not Countryside results.

The fixed-upgrade baseline contains ten no-exploration runs in
`runs\game\dqn-countryside\baseline`. To compare a later checkpoint, stop the trainer first,
keep the Jeep upgrades unchanged, and run another ten trials into a separate directory:

```powershell
& '.\.venv\Scripts\python.exe' '.\dqn.py' evaluate --checkpoint '.\runs\game\dqn-countryside\champion.pt' --output '.\runs\game\dqn-countryside\champion-check' --episodes 10 --time-limit 120
```
