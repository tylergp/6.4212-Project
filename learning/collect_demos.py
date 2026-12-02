"""Collect expert demonstrations in parallel for the base or force task.

From the repository root (needs Drake):
    # Force task: Cameron's ContactInsertionController (anisotropic damping),
    # biased socket estimate, 200 Hz, success = table contact.
    python learning/collect_demos.py --task force --episodes 220 --workers 4 --seed 20000

    # Alignment task: Daniel's ClassicalAlignmentExpert, 200 Hz, hover 10 mm,
    # starts 20-30 mm away and tilted 3-10 deg, estimate biased 0.6-1.0 mm.
    python learning/collect_demos.py --task alignment --episodes 500 --workers 4 --seed 30000

    # Base task: centered descent with ClassicalInsertionExpert, 50 Hz.
    python learning/collect_demos.py --task base --episodes 200 --workers 4 --seed 0

    # Force task with noise injection (DART): the robot executes the expert's
    # command plus small smooth nudges; the label is the expert's command from
    # the state actually reached. Pilot a noise level first (aim for roughly
    # 70-90% expert success), then collect.
    python learning/collect_demos.py --task force --episodes 20 --workers 4 --seed 22100 \
        --noise-mm 0.1 --noise-deg 0.1

    # Force task, DAgger round: a trained policy drives, the expert labels
    # every state it reaches (--beta: fraction of episodes the expert drives).
    python learning/collect_demos.py --task force --episodes 200 --workers 4 --seed 23000 \
        --dagger-policy results/checkpoints/force_flow_v2/policy_selected.pt \
        --temporal-ensemble

Each run writes data/<task>_demos/run_<time>_<id>/episode_XXXX.npz (schema 2,
the format learning/build_dataset.py reads) plus run.json with the settings
and per-episode outcomes. All episodes are saved; build_dataset.py keeps the
successful ones. Starts are drawn up front from --seed, so results do not
depend on --workers. Use seeds that differ from the evaluation sets
(evaluation/trials.py) and from the published comparison (9100).

Force episodes also store, per step, the previous command the expert saw
(previous_command_pose, the policy's command_in_tip input), the expert's
internal mode/phase, and the biased estimate (socket_estimate_pose).

Noise-injected and DAgger episodes are "relabeled": command_pose holds the
expert's command at each visited state (the training label) and
executed_command_pose what the robot actually ran. build_dataset.py keeps
relabeled episodes even when they fail, since every label is still the
expert's answer for a state the policy may reach.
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
from controllers.alignment_task_spec import ALIGNMENT_TASK, sample_alignment_task_reset
from controllers.force_task_spec import FORCE_TASK, sample_force_reset

RELABEL_TASKS = ("force", "alignment")  # tasks with noise injection / DAgger
TASK_CONFIGS = {"force": FORCE_TASK, "alignment": ALIGNMENT_TASK}

_WORKER = {}


def plan_resets(task, episodes, seed, start_gap_range, lateral_offset_max):
    rng = np.random.default_rng(seed)
    if task == "force":
        return [sample_force_reset(rng) for _ in range(episodes)]
    if task == "alignment":
        return [sample_alignment_task_reset(rng) for _ in range(episodes)]
    from controllers.direct_insertion import sample_reset
    resets = []
    for _ in range(episodes):
        reset = sample_reset(rng, start_gap_range, lateral_offset_max)
        reset["rotation_offset"] = (0.0, 0.0, 0.0)
        resets.append(reset)
    return resets


def _init_worker(task, method, noise=None, dagger=None):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    _WORKER.update(noise=noise, dagger=dagger)
    if task in RELABEL_TASKS:
        from controllers.force_task import CommandPerturbation, RelabelingController
        if task == "force":
            from controllers.force_task import ContactInsertionExpert, ForceTaskEnv
            env = ForceTaskEnv(meshcat=None)
            expert = ContactInsertionExpert(env, method)
        else:
            from controllers.alignment_task import AlignmentExpert, AlignmentTaskEnv
            env = AlignmentTaskEnv(meshcat=None)
            expert = AlignmentExpert(env)
        if noise is not None:
            _WORKER["perturbation"] = CommandPerturbation(**noise["params"])
        if dagger is not None:
            from learning.policy_runtime import ChunkedPolicyController
            policy = ChunkedPolicyController(
                dagger["policy"], action_horizon=dagger["action_horizon"],
                device=dagger["device"], seed=dagger["seed"],
                control_dt=env.control_dt, temporal_ensemble=dagger["temporal_ensemble"],
                ensemble_decay=dagger["ensemble_decay"])
            if policy.config.get("task") != task:
                raise ValueError(f"--dagger-policy must be trained on the {task} task")
            expert = RelabelingController(expert, policy, dagger["beta"])
    else:
        from controllers.direct_insertion import ClassicalInsertionExpert, DirectInsertionEnv
        env = DirectInsertionEnv(meshcat=None)
        expert = ClassicalInsertionExpert(env)
    _WORKER.update(task=task, env=env, expert=expert, method=method)


def _collect_one(index, reset, output, seed):
    from controllers.direct_insertion import run_episode, save_episode
    task, env, expert = _WORKER["task"], _WORKER["env"], _WORKER["expert"]
    started = time.time()
    if task in RELABEL_TASKS:
        if task == "force":
            from controllers.force_task import run_force_episode as run_task_episode
        else:
            from controllers.alignment_task import (
                run_alignment_task_episode as run_task_episode,
            )
        episode_rng = np.random.default_rng([seed, index])
        noise, dagger = _WORKER["noise"], _WORKER["dagger"]
        noisy = noise is not None and episode_rng.random() < noise["fraction"]
        base_expert = expert.expert if dagger is not None else expert
        base_expert.perturbation = None
        if noisy:
            _WORKER["perturbation"].reset(episode_rng)
            base_expert.perturbation = _WORKER["perturbation"]
        if dagger is not None:
            expert.rng = episode_rng
            expert.policy.episode = index  # policy sampling seed = seed + index
        summary, fields = run_task_episode(env, expert, reset, record=True)
        steps = len(fields["tip_pose"])
        log = expert.log
        relabeled = noisy or dagger is not None
        if relabeled:
            fields["executed_command_pose"] = fields["command_pose"]
            fields["command_pose"] = log["expert_command_pose"][:steps]
        fields["previous_command_pose"] = log["previous_command_pose"][:steps]
        fields["expert_mode"] = log["expert_mode"][:steps]
        fields["expert_phase"] = log["expert_phase"][:steps]
        fields["socket_estimate_pose"] = env.socket_estimate_pose.GetAsMatrix4()
        summary["recoveries"] = expert.recoveries
        extra = {"task": task,
                 "controller": ("ContactInsertionController" if task == "force"
                                else "ClassicalAlignmentExpert"),
                 "contact_method": _WORKER["method"] if task == "force" else None,
                 "task_config": env.task_config.to_dict(),
                 "socket_estimate_world": env.socket_estimate_pose.GetAsMatrix4().tolist(),
                 "relabeled": relabeled,
                 "label_source": ("expert command at each visited state" if relabeled
                                  else "executed expert command"),
                 "noise": noise["params"] if noisy else None,
                 "dagger": ({**dagger, "expert_drove": bool(expert.use_expert)}
                            if dagger is not None else None)}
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
        "target_offset": list(reset.get("target_offset", (0.0, 0.0))),
        **extra,
    })
    return {"episode": index, **summary, "wall_seconds": round(time.time() - started, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("force", "alignment", "base"), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", default="anisotropic",
                        help="ContactInsertionController features (force task).")
    parser.add_argument("--start-gap-range", type=float, nargs=2, default=[0.005, 0.020],
                        help="Base task start-gap range, m.")
    parser.add_argument("--lateral-offset-max", type=float, default=0.0,
                        help="Base task lateral start offset, m.")
    parser.add_argument("--noise-mm", type=float, default=0.0,
                        help="Force task: std of the injected lateral offset, mm. "
                             "0 disables noise injection.")
    parser.add_argument("--noise-axial-factor", type=float, default=0.0,
                        help="Axial offset std as a fraction of --noise-mm (default 0).")
    parser.add_argument("--noise-deg", type=float, default=0.15,
                        help="Force task: std of the injected tilt offset, degrees.")
    parser.add_argument("--noise-tau", type=float, default=0.3,
                        help="Force task: noise time constant, s.")
    parser.add_argument("--noise-fraction", type=float, default=1.0,
                        help="Fraction of episodes that get noise.")
    parser.add_argument("--dagger-policy", type=Path, default=None,
                        help="Force task: checkpoint that drives while the expert labels.")
    parser.add_argument("--beta", type=float, default=0.0,
                        help="DAgger: fraction of episodes the expert drives instead.")
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="DAgger policy: executed steps per chunk.")
    parser.add_argument("--temporal-ensemble", action="store_true",
                        help="DAgger policy: temporal ensembling.")
    parser.add_argument("--ensemble-decay", type=float, default=0.01)
    parser.add_argument("--device", default=None, help="DAgger policy device.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Parent directory (default data/<task>_demos).")
    args = parser.parse_args()
    if args.task not in RELABEL_TASKS and (args.noise_mm > 0 or args.dagger_policy):
        parser.error("noise injection and DAgger are implemented for the force "
                     "and alignment tasks")
    if args.noise_mm > 0 and args.dagger_policy:
        parser.error("use either --noise-mm or --dagger-policy in one run")
    noise = None
    if args.noise_mm > 0:
        noise = {"fraction": args.noise_fraction, "params": {
            "translation_std": args.noise_mm / 1000.0,
            "rotation_std_deg": args.noise_deg, "tau": args.noise_tau,
            "axial_factor": args.noise_axial_factor}}
    dagger = None
    if args.dagger_policy:
        dagger = {"policy": str(args.dagger_policy), "beta": args.beta,
                  "action_horizon": args.action_horizon,
                  "temporal_ensemble": args.temporal_ensemble,
                  "ensemble_decay": args.ensemble_decay, "device": args.device,
                  "seed": args.seed}
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")
    from evaluation.trials import EVAL_SEEDS
    if args.task in RELABEL_TASKS and args.seed in EVAL_SEEDS | {4100, 7100}:
        parser.error("seed is used by an evaluation set or the published "
                     "force-control trials; pick another (e.g. 20000 or 30000)")

    resets = plan_resets(args.task, args.episodes, args.seed,
                         args.start_gap_range, args.lateral_offset_max)
    parent = args.output or ROOT / "data" / f"{args.task}_demos"
    output = parent / (time.strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    run_info = {
        "task": args.task, "seed": args.seed, "episodes": args.episodes,
        "method": args.method if args.task == "force" else None,
        "task_config": TASK_CONFIGS[args.task].to_dict() if args.task in TASK_CONFIGS else {
            "start_gap_range": args.start_gap_range,
            "lateral_offset_max": args.lateral_offset_max},
        "noise": noise, "dagger": dagger,
        "resets": resets, "results": [],
    }
    mode = ("DAgger" if dagger else "noise-injected" if noise else "expert")
    print(f"Collecting {args.episodes} {mode} {args.task} episodes with {args.workers} "
          f"workers into {output}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.task, args.method, noise, dagger)) as pool:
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
