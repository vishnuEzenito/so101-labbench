# so101-labbench

A configurable MuJoCo simulation of an [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm at a small lab bench:
a four-pocket tube rack, an eight-slot centrifuge rotor, 50 ml tubes, and small objects. It is made for one thing:
**building and testing your own manipulation policy without the real rig.**

![The bench from the scene camera and the front camera; a tube being carried; two tubes loaded in opposing slots](docs/img/bench.jpg)

- **The arm's own units.** Joint readings and targets are the ones a real SO-101 gives through
  [LeRobot](https://github.com/huggingface/lerobot): five joint angles in degrees, gripper in percent. A policy
  written here needs only a thin wrapper to drive the arm.
- **One policy interface**: `reset(context)` and `act(obs) -> action`. Pictures and joint readings in, joint targets out.
- **Physics you can doubt on purpose.** Three modes: the model as shipped, servos and grip as *measured* on a real
  follower, and a per-seed random draw of everything that was not measured (friction, masses, delay, positions).
- **Tasks with a judge**, from "reach a point" to "load two tubes into opposing rotor slots", scored from the
  simulator's true state.
- **A scripted expert** that produces demonstrations, an episode recorder, an evaluator that prints a table, and a
  Gymnasium environment.
- **Everything in one config file**: layout, tubes, objects, arm, cameras, physics, visual variation, task.

It is a simulator and a test harness. It contains no trained policy.

## Install

Python 3.10 or newer. macOS and Linux (on a headless Linux machine set `MUJOCO_GL=egl`).

```bash
git clone <this repository> so101-labbench
```

```bash
cd so101-labbench && pip install -e ".[all]"
```

```bash
so101-labbench check
```

`check` opens the bench in every physics mode, moves the arm, and has the scripted expert load the rotor. It ends
with `CHECK: PASS`. `[all]` adds OpenCV (videos, recordings) and Gymnasium; the core needs only `mujoco`, `numpy`
and `scipy`.

## A first look

```python
from so101_labbench import SimBench

with SimBench(physics="fitted") as bench:
    obs = bench.observe()                 # joints_deg (5), gripper_pct, state (6), hand_xyz, t
    pics = bench.pictures()               # {"scene": 720x1280x3, "wrist": 360x640x3}, RGB uint8

    cap = bench.state()["tubes"]["tube_1"]["cap_xyz"]          # the truth: for scoring and labels
    target, error = bench.joints_for(cap + [0, 0, 0.08], pitch_deg=70, gripper_pct=60)   # inverse kinematics
    bench.goto(target)                    # ramp there at a gentle speed (for scripts)

    for _ in range(30):                   # what a policy does, 30 times a second
        obs = bench.step(target)          # [pan, lift, elbow, wrist_flex, wrist_roll] deg + gripper %
```

More in [`examples/`](examples): a quick start, a policy template, the Gymnasium environment, collecting
demonstrations, and self-labelled data for an alignment policy.

## Write a policy

```python
class MyPolicy:
    def reset(self, context):
        # context: instruction, hz, limits_deg, cameras, state_names
        ...

    def act(self, obs):
        # obs["state"]   float32 (6,): five joint angles in degrees + gripper percent, as the arm reads them
        # obs["pixels"]  {"scene": RGB picture, "wrist": RGB picture}
        # obs["t"]       seconds since the episode began
        return next_target                # (6,): five joint angles in degrees + gripper percent
```

Score it:

```bash
so101-labbench eval -p my_file.py:MyPolicy -c load_rotor --seeds 0-29 -o results/mine.json
```

```text
task load_rotor | policy MyPolicy
physics    success   95 % interval   time when successful
stock       1/1        21-100 %               31.0 s
fitted      1/1        21-100 %               41.3 s
random     30/30       89-100 %               42.4 s
```

or from Python: `evaluate(MyPolicy, "load_rotor", seeds=range(30))`. Add `--video-dir videos/` to get an MP4 per
episode.

**Report all three rows.** Friction and masses in this simulator are not measured. A policy that works in one
physics mode only has not been shown to work. The table above is the scripted expert, which reads the simulator's
true positions: it shows the tasks can be done under every draw, so a failure of your policy is your policy's. Two
more numbers to calibrate against, same task, 30 random draws: with a position error of 6 mm (standard deviation
per axis) added to what the expert reads, it loads the rotor in 21 of 30; with its correction for the arm's sag
switched off, in 11 of 30.

## Tasks

| Task | Done when | Config |
|---|---|---|
| `reach` | the pinch point is within 10 mm of a point | `--set task.name=reach` |
| `pick_tube` | a tube is held 60 mm above where it stood | `pick_tube` |
| `pick_object` | a cube, ball or cylinder is held 40 mm up | `pick_cube` |
| `tube_to_table` | a tube from the rack stands on the table | `--set task.name=tube_to_table` |
| `tube_to_rack` | a loose tube stands in a rack pocket | `tube_to_rack` |
| `load_rotor` | N tubes are seated in the rotor, balanced, or in exactly the slots you name | `load_rotor` |

A task holds its condition for `hold_seconds` before it counts and is cut off at `max_seconds`. "Seated" means the
tube's bottom is within 6 mm of the bore's axis, less than 15 mm above its floor, leaning less than 12° from it.
Slots are numbered 1 to 8 counter-clockwise from above; opposing slots differ by 4. `so101-labbench tasks` lists
every setting. Your own task is one small class: see [`tasks.py`](src/so101_labbench/tasks.py).

## Configure

```bash
so101-labbench configs
```

```bash
so101-labbench config -c load_rotor --set physics.mode=random
```

A config is a TOML (or JSON) file that only needs the lines it changes.
[`default.toml`](src/so101_labbench/configs/default.toml) explains every key.

```toml
[bench]
layout = "flat"                                   # or "default" (a measured bench), or your own layout.json
rack_tubes = ["near_right", "far_left"]
rotor_tubes = [3]                                 # a tube already in slot 3
loose_tubes = [[0.32, -0.01]]
objects = [{kind = "cube", pos = [0.22, -0.02]}]

[arm]
preset = "my_arm.json"                            # so101-labbench arm ~/.cache/.../my_follower.json -o my_arm.json
start = "ready"
max_step_deg = 5.0

[cameras.side]                                    # add a camera
pos = [0.25, -0.6, 0.3]
lookat = [0.25, 0.0, 0.05]
fovy = 50.0
width = 640
height = 480

[observation]
cameras = ["wrist", "side"]

[physics]
mode = "random"

[visual]
randomize = true

[task]
name = "load_rotor"
params = {slots = [2, 6]}
```

Use it by path (`-c my.toml`, `SimBench("my.toml")`) or pass the same things as keywords:
`SimBench(physics="random", seed=3, loose_tubes=[[0.32, -0.01]], task="pick_tube")`.
Details: [docs/configuration.md](docs/configuration.md).

## Physics modes

| Mode | What it is |
|---|---|
| `stock` | The arm model as MuJoCo Menagerie ships it: stiff servos that follow a command almost at once, a gripper that squeezes with full stall torque. The easiest. |
| `fitted` | Servos and gripper set to what was measured on one real follower: the arm lags its command, stands about 1 cm low under gravity at reach, and grips with a fraction of the torque. |
| `random` | A new draw per seed around `fitted`: servo gains, grip torque, friction, tube and rack mass, command delay, and where the rack, rotor and loose things stand (±1 cm, ±3°). |

What was measured and what is a guess, with every range and its source: [docs/physics.md](docs/physics.md) and
[`physics_ranges.json`](src/so101_labbench/assets/physics_ranges.json). Change any range, or pin a value:
`--set 'physics.override={"friction": {"jaw_on_cap": 0.8}}'`.

## Demonstrations

```bash
so101-labbench record -p expert -c load_rotor --mode random -n 50 -o demos/load_rotor
```

Each episode is a folder: `episode.npz` (`t`, `state`, `action`, both `(N, 6)`), one MP4 per camera with one frame
per step, and `meta.json` (instruction, config, the physics draw). The state and action layout is the one LeRobot
uses for an SO-101. `expert` is the scripted expert; it reads the simulator's true positions, so its episodes are
demonstrations, never policy results. `--policy-args '{"aim_noise_mm": 3}'` gives less perfect ones.

## Gymnasium

```python
import gymnasium as gym
import so101_labbench.env

env = gym.make("So101LabBench-v0", config="pick_tube", physics="random")
obs, info = env.reset(seed=3)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Sparse reward (1.0 on success); the task's `progress` from 0 to 1 is in `info` for anyone who wants to shape it.

## Collecting your own labelled data

The simulator knows where everything is, so a policy's training labels can come from it instead of from a person.
For a policy that works from the wrist camera, the pieces are: small objects on a bare table (a 30 mm cube, a 35 mm
ball; the `pick_cube` config), the wrist camera, a timestamp on every observation, fingertip positions and the
gripper's frame (`bench.fingertips()`, `bench.hand_frame()`), the true pose of every object (`bench.state()`),
moving the arm and the objects without physics for fast collection (`bench.snap()`, `bench.place()`), and physics
and visual variation per seed. [`examples/05_align_backoff_data.py`](examples/05_align_backoff_data.py) puts them
together: wrist pictures labelled with the gripper's true offset from a known good pose.

## Units and conventions

- Joint order: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
- Joint angles are LeRobot's degrees: 0 is the middle of the joint's calibrated range. Gripper: 0 closed, 100 open.
- Lengths are metres in the robot's base frame: x forward, y to the robot's left, z up. On the `default` layout the
  table is 15 mm *below* z = 0, because that robot stands on a board (`bench.table_z`).
- `hand_xyz` is the pinch point: where a cap sits between the jaws, about 1 cm back from the fingertips.
- Pictures are RGB, `uint8`, height × width × 3. Depth is metres along the optical axis.
- One `step()` is one control tick: 1/30 s by default.

## What this simulator is not

- **Not validated for contact.** The servo behaviour and the grip strength come from measurements on one arm.
  Friction (jaw on cap, tube on rotor, rack on table), the tubes' and the rack's mass, backlash and stiction do
  not. Whether a tube slides into a bore, or a rack slides on the table, depends on them. That is why `random`
  exists; it does not make the ranges right.
- **Not photographs.** The pictures are rendered. `visual.randomize` moves cameras and light a little; it does not
  close the gap to a real camera. Camera delay and dropped frames are not modelled.
- **One arm, one bench.** `reference` is one follower's joint zeros and limits and `default` is one measured bench.
  Another SO-101 differs by degrees and millimetres; make your own arm file and layout.
- **The folded rest pose is clipped.** The real arm folds a few degrees further than the arm model's joint ranges
  allow, so `start = "parked"` sits slightly above the real rest pose.
- **No result here transfers by itself.** Nothing in this repository has been run on a real arm.

Tested on macOS (Apple silicon) with Python 3.10 + MuJoCo 3.17 and Python 3.12 + MuJoCo 4.2, and on Linux (headless,
`MUJOCO_GL=egl`) with Python 3.10 and 3.12 by the workflow in `.github/`, which runs the self-check and the tests on
every push. The interactive `view` command is untested.

## Licence and credits

Apache-2.0, see [LICENSE](LICENSE). The arm model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`, Apache-2.0); the tube
and rack meshes are converted from NVIDIA's
[Sim-to-Real SO-101 Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) (Apache-2.0). Details in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
