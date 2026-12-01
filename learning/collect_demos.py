"""Collect expert demonstrations in parallel for the base or force task.

From the repository root (needs Drake):
    # Force task: Cameron's ContactInsertionController (anisotropic damping),
    # biased socket estimate, 200 Hz, success = table contact.
    python learning/collect_demos.py --task force --episodes 220 --workers 4 --seed 20000

    # Base task: centered descent with ClassicalInsertionExpert, 50 Hz.
    python learning/collect_demos.py --task base --episodes 200 --workers 4 --seed 0

Each run writes data/<task>_demos/run_<time>_<id>/episode_XXXX.npz (schema 2,
the format learning/build_dataset.py reads) plus run.json with the settings
and per-episode outcomes. All episodes are saved; build_dataset.py keeps the
successful ones. Starts are drawn up front from --seed, so results do not
depend on --workers. Use seeds that differ from the evaluation sets
(evaluation/trials.py) and from the published comparison (9100).

Force episodes also store, per step, the previous command the expert saw
(previous_command_pose, the policy's command_in_tip input), the expert's
internal mode/phase, and the biased estimate (socket_estimate_pose).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.force_task_spec import FORCE_TASK, sample_force_reset

_WORKER = {}


def plan_resets(task, episodes, seed, start_gap_range, lateral_offset_max):
    rng = np.random.default_rng(seed)
    if task == "force":
        return [sample_force_reset(rng) for _ in range(episodes)]
    from controllers.direct_insertion import sample_reset
    resets = []
    for _ in range(episodes):
        reset = sample_reset(rng, start_gap_range, lateral_offset_max)
        reset["rotation_offset"] = (0.0, 0.0, 0.0)
        resets.append(reset)
    return resets


def _init_worker(task, method):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if task == "force":
        from controllers.force_task import ContactInsertionExpert, ForceTaskEnv
        env = ForceTaskEnv(meshcat=None)
        expert = ContactInsertionExpert(env, method)
    else:
        from controllers.direct_insertion import ClassicalInsertionExpert, DirectInsertionEnv
        env = DirectInsertionEnv(meshcat=None)
        expert = ClassicalInsertionExpert(env)
    _WORKER.update(task=task, env=env, expert=expert, method=method)


def _collect_one(index, reset, output, seed):
    from controllers.direct_insertion import run_episode, save_episode
    task, env, expert = _WORKER["task"], _WORKER["env"], _WORKER["expert"]
    started = time.time()
    if task == "force":
        from controllers.force_task import run_force_episode
        summary, fields = run_force_episode(env, expert, reset, record=True)
        steps = len(fields["tip_pose"])
        fields["previous_command_pose"] = expert.log["previous_command_pose"][:steps]
        fields["expert_mode"] = expert.log["expert_mode"][:steps]
        fields["expert_phase"] = expert.log["expert_phase"][:steps]
        fields["socket_estimate_pose"] = env.socket_estimate_pose.GetAsMatrix4()
        summary["recoveries"] = expert.recoveries
        extra = {"task": "force", "controller": "ContactInsertionController",
                 "contact_method": _WORKER["method"],
                 "task_config": env.task_config.to_dict(),
                 "socket_estimate_world": env.socket_estimate_pose.GetAsMatrix4().tolist()}
    else:
        summary, fields = run_episode(env, expert, reset["start_gap"],
                                      tuple(reset["lateral_offset"]), record=True)
        extra = {"task": "base", "controller": "ClassicalInsertionExpert"}
    for key, value in summary.items():
        if isinstance(value, float) and not np.isfinite(value):
            summary[key] = None
    path = Path(output) / f"episode_{index:04d}.npz"
    save_episode(env, fields, summary, path, {
        "seed": seed, "episode_index": index,
        "start_gap": reset["start_gap"],
        "lateral_offset": list(reset["lateral_offset"]),
        "rotation_offset": list(reset.get("rotation_offset", (0.0, 0.0, 0.0))),
        **extra,
    })
    return {"episode": index, **summary, "wall_seconds": round(time.time() - started, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("force", "base"), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", default="anisotropic",
                        help="ContactInsertionController features (force task).")
    parser.add_argument("--start-gap-range", type=float, nargs=2, default=[0.005, 0.020],
                        help="Base task start-gap range, m.")
    parser.add_argument("--lateral-offset-max", type=float, default=0.0,
                        help="Base task lateral start offset, m.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Parent directory (default data/<task>_demos).")
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")
    from evaluation.trials import FORCE_SEEDS
    if args.task == "force" and args.seed in FORCE_SEEDS | {4100, 7100}:
        parser.error("seed is used by an evaluation set or the published "
                     "force-control trials; pick another (e.g. 20000)")

    resets = plan_resets(args.task, args.episodes, args.seed,
                         args.start_gap_range, args.lateral_offset_max)
    parent = args.output or ROOT / "data" / f"{args.task}_demos"
    output = parent / (time.strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    run_info = {
        "task": args.task, "seed": args.seed, "episodes": args.episodes,
        "method": args.method if args.task == "force" else None,
        "task_config": FORCE_TASK.to_dict() if args.task == "force" else {
            "start_gap_range": args.start_gap_range,
            "lateral_offset_max": args.lateral_offset_max},
        "resets": resets, "results": [],
    }
    print(f"Collecting {args.episodes} {args.task} episodes with {args.workers} workers "
          f"into {output}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.task, args.method)) as pool:
        futures = [pool.submit(_collect_one, i, reset, str(output), args.seed)
                   for i, reset in enumerate(resets)]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            run_info["results"].append(row)
            print(f"[{done}/{args.episodes}] episode_{row['episode']:04d}: {row['reason']}, "
                  f"t={row['end_time']:.2f}s, peak={row['peak_force']:.2f} N, "
                  f"wall={row['wall_seconds']:.1f}s", flush=True)
    run_info["results"].sort(key=lambda r: r["episode"])
    successes = sum(r["success"] for r in run_info["results"])
    run_info["successes"] = successes
    run_info["wall_seconds"] = round(time.time() - started, 1)
    (output / "run.json").write_text(json.dumps(run_info, indent=2))
    print(f"Successful: {successes}/{args.episodes} in {run_info['wall_seconds']:.0f} s. "
          f"Saved in {output}")


if __name__ == "__main__":
    main()
