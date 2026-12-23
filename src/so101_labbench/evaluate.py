"""Run a policy on the bench: one episode, a recorded demonstration, or an evaluation over physics modes and seeds.

    from so101_labbench import SimBench, evaluate, run_episode
    from so101_labbench.expert import ScriptedExpert

    result = evaluate(lambda: MyPolicy(), "configs/load_rotor.toml", seeds=range(20), out="results.json")
    print(result["table"])

How to report a result (the rule this module's table follows): give the count in "stock", in "fitted" and over the
"random" seeds, side by side. Friction and masses in this sim are not measured, so a policy that only works in one
mode has not been shown to work.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .bench import SimBench
from .config import load_config
from .policy import context_for, fresh, policy_obs


def wilson(k, n, z=1.96):
    """95 % interval for a success rate of k in n (Wilson score)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run_episode(bench: SimBench, policy, max_seconds=None, record_dir=None, pixels=True, stop_when_done=True) -> dict:
    """One episode of the bench's task from its current (freshly reset) state.
    record_dir: write the episode there as data (see record.py for the format).
    pixels=False: do not render pictures for the policy (state-only policies run about 20 times faster).
    -> {"success", "seconds", "steps", "info" (the task's last facts), "physics", "wall_seconds"}"""
    task = bench.task
    limit = float(max_seconds if max_seconds is not None else task.max_seconds)
    policy.reset(context_for(bench, policy))
    rec = None
    if record_dir is not None:
        from .record import Recorder
        rec = Recorder(bench, record_dir)
    t0, info, steps = time.monotonic(), task.update(bench), 0
    need_pixels = pixels or rec is not None
    while bench.t < limit - 1e-9:
        obs = policy_obs(bench, need_pixels)
        action = np.asarray(policy.act(obs), float).ravel()
        if rec is not None:
            rec.add(obs, action)
        bench.step(action)
        steps += 1
        info = task.update(bench)
        if info["done"] and stop_when_done:
            break
        if getattr(policy, "finished", False) and getattr(policy, "privileged", False) and task.name == "none":
            break
    out = {"success": bool(info["done"]), "seconds": round(bench.t, 3), "steps": steps,
           "info": _plain({k: v for k, v in info.items() if k not in ("done", "timeout")}), "physics": bench.physics or {"mode": "stock"},
           "seed": bench.seed, "wall_seconds": round(time.monotonic() - t0, 2)}
    if getattr(policy, "problems", None):
        out["policy_problems"] = list(policy.problems)
    if rec is not None:
        out["recorded"] = rec.close(out)
    return out


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def evaluate(make_policy, config=None, overrides=None, modes=("stock", "fitted", "random"), seeds=range(10), fixed_seeds=(0,),
             out=None, video_dir=None, pixels=True, log=print) -> dict:
    """Run a policy over physics modes and seeds.
    make_policy   a policy class, a function returning a fresh policy, or one policy object (reused with reset()).
    modes, seeds  "random" runs once per seed; "stock" and "fitted" do not change with the seed, so they run once per
                  entry of fixed_seeds (use more when your policy or visual variation is itself random).
    -> {"episodes": [...], "summary": {mode: {...}}, "table": text, "config": ...}; written to `out` as JSON when given."""
    cfg = load_config(config, overrides)
    rows, summary = [], {}
    for mode in modes:
        todo = list(seeds) if mode == "random" else list(fixed_seeds)
        for seed in todo:
            c = json.loads(json.dumps(cfg))
            c["physics"].update(mode=mode, seed=int(seed))
            if mode == "stock":
                c["physics"]["override"] = {}
            if video_dir is not None:
                c["video"]["path"] = str(Path(video_dir) / f"{mode}_seed{int(seed):03d}.mp4")
            policy = fresh(make_policy)
            with SimBench(c) as bench:
                r = run_episode(bench, policy, pixels=pixels)
            r["mode"] = mode
            rows.append(r)
            if log:
                log(f"{mode:7s} seed {int(seed):3d}: {'SUCCESS' if r['success'] else 'fail   '} {r['seconds']:6.1f} s  "
                    + ", ".join(f"{k} {v}" for k, v in r["info"].items() if k not in ("success",)))
        mine = [r for r in rows if r["mode"] == mode]
        k, n = sum(r["success"] for r in mine), len(mine)
        lo, hi = wilson(k, n)
        ok_t = [r["seconds"] for r in mine if r["success"]]
        summary[mode] = {"episodes": n, "successes": k, "rate": round(k / n, 3) if n else None, "wilson95": [round(lo, 3), round(hi, 3)],
                         "mean_seconds_when_successful": round(float(np.mean(ok_t)), 2) if ok_t else None}
    task = cfg["task"]["name"]
    lines = [f"task {task} | policy {type(policy).__name__}" + (" (PRIVILEGED: reads the simulator's true state)" if getattr(policy, 'privileged', False) else ""),
             f"{'physics':8s} {'success':>9s} {'95 % interval':>15s} {'time when successful':>22s}"]
    for mode, s in summary.items():
        lines.append(f"{mode:8s} {s['successes']:>4d}/{s['episodes']:<4d} {100 * s['wilson95'][0]:6.0f}-{100 * s['wilson95'][1]:.0f} %"
                     + (f" {s['mean_seconds_when_successful']:>18.1f} s" if s["mean_seconds_when_successful"] is not None else f" {'-':>20s}"))
    result = {"task": task, "policy": type(policy).__name__, "privileged": bool(getattr(policy, "privileged", False)),
              "summary": summary, "table": "\n".join(lines), "episodes": rows, "config": cfg}
    if out is not None:
        Path(out).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(out).expanduser().write_text(json.dumps(_plain(result), indent=1))
    if log:
        log("\n" + result["table"])
    return result
