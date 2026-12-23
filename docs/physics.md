# Physics: what is measured and what is a guess

A policy trained or tuned in a simulator leans on that simulator's numbers. Here is where each of them comes from.
The numbers themselves, with a `source` line each, are in
[`physics_ranges.json`](../src/so101_labbench/assets/physics_ranges.json).

## The three modes

| | `stock` | `fitted` | `random` |
|---|---|---|---|
| Arm servos | as shipped: kp 998, follows a command almost at once, no sag | kp 15.4, kv 1.09 (measured) | each joint ±20 % around fitted |
| Gripper | squeezes with the full 2.94 N·m whatever the command | kp 7.5, 0.6 N·m | 0.4 to 1.5 N·m |
| Friction | 1.2 (tube), 0.25 (tube on rotor), 1.0 (rack on table) | as stock | drawn per seed |
| Tube and rack mass | 20 g, 200 g | as stock | × 0.7 to 1.3 |
| Command delay | none | none | 0 to 50 ms |
| Rack, rotor, loose things | where the layout puts them | same | moved up to ±1 cm, ±3° |

`stock` is the default so that the first run is the easy one. Use `fitted` when you want one fixed, more realistic
bench, and `random` with many seeds for anything you intend to trust.

## Measured

**How the arm follows a command.** The commands a 60 Hz teleoperation session *sent* to a real SO-101 follower were
replayed into this model, open loop, and the model's servo gains were fitted to the joint angles the real arm read
back. The real servo behaves like "speed = error / T" with T between 0.13 and 0.26 s, no dead time, and it stands
short of its command under gravity (about 1° at the elbow, up to 3°). With the stock gains the simulated hand was
15 mm rms from the real one over that session; with the fitted gains 6 mm rms, and 8 mm on a second recording that
was not used for the fit. One arm, two recordings.

**How hard the gripper holds**, less directly. The real gripper's load reading while holding a tube cap was 14 to
20 % of full scale. If that reading is the share of the servo's stall torque, the jaw holds with roughly 0.4 to
0.6 N·m. It was not measured in newtons, which is why `random` draws it from a wide range (0.4 to 1.5 N·m).

**Joint zeros and limits** of the `reference` arm: the shoulder-lift and elbow zeros were fitted from a calibration
sweep with a marker on the gripper and a depth camera (corrections of −2.8° and −7.1° against the model's zeros);
the limits are that arm's calibrated ranges.

**The `default` layout**: rack and rotor positions from a depth-camera scan, good to about 1 cm and 3°; the table
height from touching the table with the jaw tip.

## Not measured

Friction between any two things. The mass of a tube and of the rack. Backlash and stiction in the joints (not
modelled at all). The real tube's shape at the bore (the model leaves 2.4 mm of radial clearance). How the real
rotor and rack sit on the table. Camera delay, dropped frames and everything about how the pictures differ from a
real camera's.

Consequences worth knowing:

- Whether a tube released in a bore's mouth slides down to the floor depends on tube-on-rotor friction. In this
  model, with the stock value, it does when its bottom is within about 5 mm of the bore's axis and it leans with
  the bore. Do not take that figure to a real rotor.
- With a weak grip and a slippery table, the rack is dragged along when a tube is pulled from it.
- A slow, weak gripper pushes a free-standing tube over before it pinches it, where the stock gripper snaps shut.

## Changing it

```toml
[physics]
mode = "random"
ranges = "my_ranges.json"                                   # a copy of physics_ranges.json with your numbers
override = {friction = {jaw_on_cap = 0.8}, delay_s = 0.03}   # or pin single values over the draw
```

`bench.physics` is the draw of the current episode as a plain dict (`None` in `stock`); `bench.describe()` prints
it in one line. Put it in your logs: a result without its physics draw cannot be repeated.

If you measure something on a real bench (weigh a tube, do a tilt test for friction, hang a weight from a gripped
tube), narrow the range in the JSON and say so in its `source` line.
