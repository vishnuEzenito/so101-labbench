# Third-party notices

so101-labbench is licensed under the Apache License 2.0 (see `LICENSE`). It includes the following material from
other projects.

## SO-101 arm model

`src/so101_labbench/assets/so101/` (the MJCF files and the meshes in `assets/`)

- From MuJoCo Menagerie, `robotstudio_so101`:
  https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/robotstudio_so101
- Licence: Apache-2.0. The licence file that came with the model is kept beside it
  (`src/so101_labbench/assets/so101/LICENSE`).
- The SO-101 itself is a design by The Robot Studio (https://github.com/TheRobotStudio/SO-ARM100).
- Change made here: in `so101.xml` the wrist_roll joint range and control range are widened to ±2π
  (see `SOURCE.txt` in that folder). `so101.png` is not included.

## Tube and rack meshes

`src/so101_labbench/assets/lab/vial_opaque.obj`, `src/so101_labbench/assets/lab/vial_rack_simple.obj`

- Converted from USD to OBJ from NVIDIA's "Sim-to-Real SO-101 Workshop":
  https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop (`source/sim_to_real_so101/assets/usd/`)
- Licence: Apache-2.0. Copyright 2026 NVIDIA CORPORATION & AFFILIATES.
- Change made here: file format only. The collision shapes used in the simulation are not these meshes; they are
  primitives defined in `layout.py` and `rotor.py`.

## Made for this project

- `src/so101_labbench/assets/lab/centrifuge_rotor_8x50ml.stl`: a mock 8 × 50 ml fixed-angle rotor made for printing,
  designed by this project's authors and released with it under the Apache License 2.0.
- `src/so101_labbench/assets/lab/rotor_numbers.obj`: slot numbers generated for the simulation.
- `src/so101_labbench/assets/arms/reference.json`, `assets/layouts/default.json`, `assets/physics_ranges.json`:
  measurements of one SO-101 follower and one bench.

## Python libraries used (not included)

MuJoCo (Apache-2.0), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), and optionally OpenCV (Apache-2.0) and Gymnasium (MIT).
