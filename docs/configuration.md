# Configuration

A bench is built from one config: a nested table with the sections below. It can come from

1. the defaults ([`default.toml`](../src/so101_labbench/configs/default.toml), every key explained there),
2. a TOML or JSON file, or the name of a packaged config (`so101-labbench configs`),
3. overrides: `--set section.key=value` on the command line, a dict in Python, or keyword shortcuts of `SimBench`,

merged in that order. An unknown key is an error.

```python
SimBench()                                             # defaults
SimBench("load_rotor")                                 # a packaged config
SimBench("my.toml", physics="random", seed=3)          # your file, with overrides
SimBench(task={"name": "load_rotor", "params": {"slots": [2, 6]}}, cameras={"scene": {"width": 640, "height": 360}})
```

`so101-labbench config -c my.toml` prints the merged result; `so101-labbench info -c my.toml` says what it builds.

## Sections

| Section | What it sets |
|---|---|
| `bench` | the layout, which pockets and slots hold tubes, loose tubes, objects, walls, slot numbers |
| `arm` | the arm file (joint zeros, limits), the start pose, an optional per-tick step cap |
| `control` | control rate |
| `physics` | mode, seed, your own ranges file, pinned values |
| `cameras` | any number of fixed cameras, and the wrist camera's lens and size |
| `observation` | which cameras a policy gets, depth noise |
| `visual` | per-seed variation of cameras, light and surface brightness |
| `task` | which task, its time limit, its settings |
| `video` | an MP4 of every episode |

## Layouts

A layout says where things stand. Two are packaged: `default` (a measured bench: robot on a board, rack on its right,
rotor on its left, two enclosure walls) and `flat` (a bare table at z = 0). Your own is a JSON file:

```json
{
  "rack":  {"corner": [0.18, -0.20], "yaw_deg": 0, "tubes": ["near_right", "far_right", "near_left", "far_left"]},
  "rotor": {"center": [0.27, 0.185], "yaw_deg": -67.5, "tubes": []},
  "loose_tubes": [[0.32, -0.01]],
  "objects": [{"kind": "cube", "pos": [0.22, -0.02], "yaw": 30}],
  "bench": {"table_z": 0.0}
}
```

- `rack.corner` is the rack's near-right corner as the robot sees it with `yaw_deg = 0`: the rack (120 × 120 mm)
  extends forward (+x) and to the left (+y) from it, turned by `yaw_deg` about that corner. Pockets are named the
  same way: `near_right`, `far_right`, `near_left`, `far_left`. Leave `rack` or `rotor` out (or set
  `bench.rack = false` in the config) for a bench without it.
- `rotor.tubes` lists slot numbers 1 to 8. Slot 1 is at the rotor's own zero direction turned by `yaw_deg`; the
  numbers run counter-clockwise seen from above.
- `objects`: `cube` (30 mm), `ball` (35 mm, sitting in a small seat so it does not roll away), `cylinder`
  (30 × 45 mm, upright).
- `bench` may also hold a `platform` under the robot and `walls`; see
  [`default.json`](../src/so101_labbench/assets/layouts/default.json).

The `[bench]` section of a config then changes what stands where without a new layout file: `rack_tubes`,
`rotor_tubes`, `loose_tubes`, `objects`, `rack = false`, `rotor = false`, `tubes = "none"`. A loose thing placed on
top of the rack or the rotor is refused.

Things are named in the order rack, rotor, loose: `tube_1`, `tube_2`, ...; objects `cube_1`, `ball_1`, ...

## Your own arm

`reference` holds one real follower's joint zeros and calibrated limits. To use your arm's limits:

```bash
so101-labbench arm ~/.cache/huggingface/lerobot/calibration/robots/so101_follower/my_follower.json -o my_arm.json
```

then `preset = "my_arm.json"`. A calibration file gives the limits and the gripper's travel; it cannot say where
your joint zeros are relative to the model's, so those are copied from `reference` (edit `offset_deg` in the file if
you have measured yours). `nominal` is the arm model's own zeros and ranges.

## Cameras

```toml
[cameras.side]
pos = [0.25, -0.6, 0.3]
lookat = [0.25, 0.0, 0.05]      # or xyaxes = [...], MuJoCo's camera x and y axes
fovy = 50.0
width = 640
height = 480
```

`bench.picture("side")`, `bench.depth("side")` and `bench.camera_info("side")` (intrinsics and pose) work for any
camera of the config; a policy gets the ones listed in `observation.cameras`. The wrist camera is fixed to the
gripper; its `fovy`, `width` and `height` can be set. Rendering is the slow part of a step: a 1280 × 720 and a
640 × 360 picture cost about 35 ms together on a laptop, the physics about 1 ms. Smaller pictures, or
`--no-pixels` for state-only policies, make evaluation much faster.

## Seeds

`physics.seed` (or `SimBench(seed=)`, `env.reset(seed=)`, `bench.reset(seed=)`) fixes everything that varies: the
physics draw, the visual variation and the depth noise. The same seed and the same actions give the same episode.
