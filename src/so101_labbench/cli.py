"""Command line:  so101-labbench <command>     (or: python -m so101_labbench <command>)

  check                       open the bench in every physics mode, move the arm, pick a tube; PASS / FAIL
  info     [-c CONFIG]        what a config builds: layout, physics, cameras, task, joint limits
  config   [-c CONFIG]        print the full config (defaults + your file + --set) as TOML
  render   [-c CONFIG] -o DIR save a picture from every camera
  tasks                       list the tasks
  configs                     list the packaged configs (use one by name: -c load_rotor)
  eval     -p POLICY          run a policy over physics modes and seeds; prints the table, writes JSON
  record   -p POLICY -o DIR   record successful episodes as data
  arm      CALIBRATION.json   make an arm file from a LeRobot calibration file
  view     [-c CONFIG]        open MuJoCo's interactive viewer on the scene (needs a display)

Every command that takes -c also takes --set section.key=value (repeatable), e.g. --set physics.mode=random
POLICY is "expert", "hold", "package.module:Class" or "path/to/file.py:Class"; --policy-args '{"json": 1}'.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _seeds(text):
    out = []
    for part in str(text).split(","):
        if "-" in part.strip().lstrip("-"):
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def check(log=print) -> int:
    """Opens the bench in each physics mode, moves the arm, picks a tube, loads the rotor with the scripted expert."""
    import time
    from .bench import SimBench
    from .evaluate import run_episode
    from .expert import ScriptedExpert
    bad = []

    def ok(cond, text):
        log(("   ok   " if cond else "   FAIL ") + text)
        if not cond:
            bad.append(text)

    for mode, seed in (("stock", 0), ("fitted", 0), ("random", 4)):
        t0 = time.monotonic()
        with SimBench(physics=mode, seed=seed) as b:
            log(f"\n{mode}: opened in {time.monotonic() - t0:.1f} s\n" + b.describe())
            st = b.state()
            ok(len(b.tubes) == 4 and all(v["where"] == "rack" for v in st["tubes"].values()), "four tubes stand in the rack")
            pics = b.pictures()
            ok(pics["scene"].shape == (720, 1280, 3) and pics["wrist"].shape == (360, 640, 3) and pics["scene"].std() > 5, "scene and wrist pictures (RGB)")
            dep = b.depth()
            ok(dep["depth_m"].shape == (720, 1280) and 0.3 < float(np.median(dep["depth_m"][dep["depth_m"] > 0])) < 1.5, "depth picture in metres")
            cap = st["tubes"]["tube_1"]["cap_xyz"]
            tgt, err = b.joints_for(cap + [0, 0, 0.10], pitch_deg=60.0, gripper_pct=60.0)
            ok(err < 0.003, f"IK reaches 10 cm above tube_1's cap (error {err * 1000:.1f} mm)")
            t1 = time.monotonic()
            o = b.goto(tgt, settle_s=1.0)
            off = float(np.linalg.norm(o["hand_xyz"] - (cap + [0, 0, 0.10])))
            limit = 0.004 if mode == "stock" else 0.03       # the measured servo stands short of its target under gravity
            ok(off < limit, f"hand arrives {off * 1000:.1f} mm from the point asked for (limit {limit * 1000:.0f}); {b.t:.1f} s of sim in {time.monotonic() - t1:.1f} s")
            st = b.state()
            ok(all(v["where"] == "rack" and v["moved_mm"] < 3 for v in st["tubes"].values()) and st["rack"]["moved_mm"] < 3, "nothing on the bench was disturbed")
            o2 = b.reset()
            ok(abs(o2["t"]) < 1e-9 and float(np.abs(o2["joints_deg"] - np.array([-5.0, -100.0, 97.0, 77.0, 93.0])).max()) < 4.0, "reset: back at the folded start")
    for mode in ("stock", "fitted"):
        with SimBench(physics=mode, task={"name": "load_rotor", "max_seconds": 90.0}) as b:
            r = run_episode(b, ScriptedExpert(), pixels=False)
            ok(r["success"], f"{mode}: the scripted expert loads two tubes into opposing slots ({r['info'].get('seated_slots')}, {r['seconds']:.0f} s of sim in {r['wall_seconds']:.0f} s)")
    a = [SimBench(physics="random", seed=11) for _ in range(2)]
    try:
        for b in a:
            b.goto(b.joints_for(b.state()["tubes"]["tube_1"]["cap_xyz"] + [0, 0, 0.08], 60.0, 50.0)[0])
        same = np.array_equal(a[0].observe()["joints_deg"], a[1].observe()["joints_deg"]) and np.array_equal(a[0].state()["rack"]["xyz"], a[1].state()["rack"]["xyz"])
        ok(same, "the same seed gives the same bench and the same motion")
    finally:
        for b in a:
            b.close()
    log("\nCHECK: " + ("PASS" if not bad else f"FAIL ({len(bad)}): " + "; ".join(bad)))
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="so101-labbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-c", "--config", default=None, help="a packaged config by name, or a .toml / .json file (default: the built-in defaults)")
        p.add_argument("--set", action="append", default=[], metavar="section.key=value", help="put a value over the config (repeatable)")
        return p

    sub.add_parser("check")
    common(sub.add_parser("info"))
    common(sub.add_parser("config"))
    sub.add_parser("tasks")
    sub.add_parser("configs")
    p = common(sub.add_parser("render"))
    p.add_argument("-o", "--out", default="renders")
    p = common(sub.add_parser("view"))
    for name in ("eval", "record"):
        p = common(sub.add_parser(name))
        p.add_argument("-p", "--policy", required=True)
        p.add_argument("--policy-args", default="{}", help="JSON keyword arguments for the policy")
        p.add_argument("--no-pixels", action="store_true", help="do not render pictures for the policy (state-only policies; much faster)")
        if name == "eval":
            p.add_argument("--modes", default="stock,fitted,random")
            p.add_argument("--seeds", default="0-9", help="seeds of the random mode, e.g. 0-19 or 1,5,9")
            p.add_argument("-o", "--out", default=None, help="write the result as JSON")
            p.add_argument("--video-dir", default=None, help="an MP4 per episode")
        else:
            p.add_argument("-o", "--out", required=True)
            p.add_argument("-n", "--episodes", type=int, default=10)
            p.add_argument("--mode", default=None, help="physics mode put over the config")
            p.add_argument("--first-seed", type=int, default=0)
            p.add_argument("--keep-failures", action="store_true")
    p = sub.add_parser("arm")
    p.add_argument("calibration")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--base", default="reference")
    a = ap.parse_args(argv)

    from .config import dump_toml, load_config
    if a.cmd == "check":
        return check()
    if a.cmd == "tasks":
        from .tasks import TASKS
        for name, cls in sorted(TASKS.items()):
            if name != "none":
                print(f"{name:14s} {(cls.__doc__ or '').strip().splitlines()[0]}\n{'':14s} settings: {cls.defaults()}"
                      + (f"\n{'':14s} bench it needs: {json.dumps(cls.bench_hint)}" if cls.bench_hint else ""))
        return 0
    if a.cmd == "configs":
        from .config import CONFIG_DIR, packaged_configs
        for name in packaged_configs():
            first = (CONFIG_DIR / f"{name}.toml").read_text().splitlines()[0].lstrip("# ")
            print(f"{name:14s} {first}")
        print(f"\nin {CONFIG_DIR}")
        return 0
    if a.cmd == "arm":
        from .arm import arm_from_lerobot_calibration
        text = json.dumps(arm_from_lerobot_calibration(a.calibration, a.base), indent=2)
        if a.out:
            open(a.out, "w").write(text + "\n")
            print(f"wrote {a.out}: use it with  --set arm.preset={a.out}")
        else:
            print(text)
        return 0
    cfg = load_config(a.config, a.set)
    if a.cmd == "config":
        print(dump_toml(cfg))
        return 0
    from .bench import SimBench
    if a.cmd == "info":
        with SimBench(cfg) as b:
            print(b.describe())
            print("joint limits (deg): " + ", ".join(f"{j} {lo:.1f}..{hi:.1f}" for j, (lo, hi) in zip(("pan", "lift", "elbow", "wrist_flex", "wrist_roll"), b.limits_deg)))
            print("cameras: " + ", ".join(f"{n} {c['width']}x{c['height']} fovy {c['fovy']:g}" for n, c in b._cams.items()) + f"; a policy gets {cfg['observation']['cameras']}")
            print(f"task: {b.task.name}" + (f" - \"{b.task.instruction}\" {b.task.params}, {b.task.max_seconds:g} s" if b.task.name != "none" else ""))
        return 0
    if a.cmd == "render":
        from pathlib import Path
        import cv2
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with SimBench(cfg) as b:
            for name in b._cams:
                cv2.imwrite(str(out / f"{name}.jpg"), cv2.cvtColor(b.picture(name), cv2.COLOR_RGB2BGR))
                print(out / f"{name}.jpg")
        return 0
    if a.cmd == "view":
        import mujoco.viewer
        with SimBench(cfg) as b:
            mujoco.viewer.launch(b.model, b.data)
        return 0
    from .policy import load_policy
    make = lambda: load_policy(a.policy, json.loads(a.policy_args))
    if a.cmd == "eval":
        from .evaluate import evaluate
        r = evaluate(make, cfg, modes=[m for m in a.modes.split(",") if m], seeds=_seeds(a.seeds), out=a.out, video_dir=a.video_dir, pixels=not a.no_pixels)
        if a.out:
            print(f"\nwrote {a.out}")
        return 0 if r else 1
    if a.cmd == "record":
        from .record import collect
        kept = collect(make, cfg, a.out, episodes=a.episodes, mode=a.mode, first_seed=a.first_seed, keep_failures=a.keep_failures)
        print(f"\n{len(kept)} episode(s) in {a.out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
