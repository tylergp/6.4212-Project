"""Run the classical controller and learned policies on identical held-out trials.

From the repository root (needs Drake and PyTorch).

Force task (Cameron's ContactInsertionController vs BC, biased estimate,
200 Hz, success = table contact), 4 parallel workers:
    python evaluation/run_trials.py --task force --workers 4 \
        --trials evaluation/configs/force_in_distribution.json \
                 evaluation/configs/force_out_of_distribution.json \
        --policy flow=results/checkpoints/force_flow_v1/policy_selected.pt \
        --policy mlp=results/checkpoints/force_mlp_v1/policy_selected.pt \
        --policy dp=results/checkpoints/force_dp_v1/policy_selected.pt \
        --output results/eval/force_v1.csv

Alignment task (Daniel's ClassicalAlignmentExpert vs BC, 200 Hz, settle
over the biased estimate at the 10 mm hover height):
    python evaluation/run_trials.py --task alignment --workers 4 \
        --trials evaluation/configs/alignment_in_distribution.json \
                 evaluation/configs/alignment_out_of_distribution.json \
        --policy flow=results/checkpoints/align_flow_v1/policy_selected.pt \
        --output results/eval/alignment_v1.csv

Base task (centered descent):
    python evaluation/run_trials.py --task base \
        --trials evaluation/configs/base_in_distribution.json \
        --policy flow=results/checkpoints/flow_v1/policy_selected.pt \
        --output results/eval/base_v1.csv

The classical controller always runs (method name "classical") unless
--no-classical is given; for the force task it is ContactInsertionController
with --contact-method (default anisotropic). --force-controller adds the
true-socket ForceFeedbackInsertionExpert in the base task's environment, as
before. Each learned policy must have been trained on the same task. Within a
trial the method order is shuffled; policy sampling noise is seeded by
--seed + trial index, so results do not depend on --workers. One CSV row per
(trial, method); analyze with evaluation/analyze.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.trials import load_trials

FIELDS = ["trial_id", "split", "method", "start_gap", "lateral_offset_x",
          "lateral_offset_y", "rotation_offset_x", "rotation_offset_y",
          "success", "reason", "completion_time", "end_time",
          "peak_force", "peak_insertion_force", "final_table_contact_force",
          "final_depth", "final_lateral_error", "recoveries", "steps",
          "target_offset_x", "target_offset_y", "final_alignment_error_mm",
          "final_rotation_error_deg", "wall_seconds"]


def build_setup(task, policy_specs=(), classical=True, contact_method="anisotropic",
                force_controller=False, force_target=3.0, action_horizon=None,
                inference_steps=None, device=None, seed=0, temporal_ensemble=False,
                ensemble_decay=0.01, timeout=None):
    """Environment plus {name: controller} for one task.

    timeout overrides the episode time limit (s) for diagnostics only; the
    comparison with the published controller results uses the task default
    (30 s for the force task).
    """
    controllers = {}
    if task == "alignment":
        from controllers.alignment_task import AlignmentExpert, AlignmentTaskEnv
        env = AlignmentTaskEnv(meshcat=None)
        if classical:
            controllers["classical"] = AlignmentExpert(env)
    elif task == "force":
        from controllers.force_task import ContactInsertionExpert, ForceTaskEnv
        env = ForceTaskEnv(meshcat=None)
        if classical:
            controllers["classical"] = ContactInsertionExpert(env, contact_method)
    else:
        from controllers.direct_insertion import (
            ClassicalInsertionExpert, DirectInsertionEnv, ForceFeedbackInsertionExpert,
        )
        env = DirectInsertionEnv(meshcat=None)
        if force_controller:
            env.control_dt = 0.005
            env.timeout = 25.0
        if classical:
            controllers["classical"] = ClassicalInsertionExpert(env)
        if force_controller:
            controllers["force"] = ForceFeedbackInsertionExpert(env, force_target)
    if timeout is not None:
        env.timeout = float(timeout)
    if policy_specs:
        from learning.policy_runtime import ChunkedPolicyController
        for name, path in policy_specs:
            controller = ChunkedPolicyController(
                path, action_horizon=action_horizon,
                num_inference_steps=inference_steps, device=device,
                seed=seed, control_dt=env.control_dt,
                temporal_ensemble=temporal_ensemble, ensemble_decay=ensemble_decay)
            trained_task = controller.config.get("task", "base")
            if trained_task != task:
                raise ValueError(f"{name} was trained on the {trained_task} task, "
                                 f"not {task}")
            controllers[name] = controller
    return env, controllers


def run_trial(env, controller, trial, task):
    if task == "alignment":
        from controllers.alignment_task import run_alignment_task_episode
        return run_alignment_task_episode(env, controller, trial)
    if task == "force":
        from controllers.force_task import run_force_episode
        return run_force_episode(env, controller, trial)
    from controllers.direct_insertion import run_episode
    return run_episode(env, controller, trial["start_gap"], tuple(trial["lateral_offset"]),
                       rotation_offset=tuple(trial.get("rotation_offset", (0.0, 0.0, 0.0))))


def result_row(trial, name, summary, controller, started):
    def clean(value):
        return None if isinstance(value, float) and not np.isfinite(value) else value
    rotation = trial.get("rotation_offset", (0.0, 0.0, 0.0))
    return {
        "trial_id": trial["trial_id"], "split": trial["split"], "method": str(name),
        "start_gap": trial["start_gap"],
        "lateral_offset_x": trial["lateral_offset"][0],
        "lateral_offset_y": trial["lateral_offset"][1],
        "rotation_offset_x": rotation[0], "rotation_offset_y": rotation[1],
        **{k: clean(summary.get(k)) for k in (
            "success", "reason", "completion_time", "end_time", "peak_force",
            "peak_insertion_force", "final_table_contact_force", "final_depth",
            "final_lateral_error", "steps", "final_alignment_error_mm",
            "final_rotation_error_deg")},
        "target_offset_x": trial.get("target_offset", (0.0, 0.0))[0],
        "target_offset_y": trial.get("target_offset", (0.0, 0.0))[1],
        "recoveries": getattr(controller, "recoveries", None),
        "wall_seconds": round(time.time() - started, 2),
    }


def evaluate_trials(env, controllers, trials, seed=0, verbose=True, task="base",
                    indices=None):
    """Yield one result row per (trial, method).

    The method order within a trial and each policy's sampling noise depend
    only on seed and the trial's index, not on how trials are split up.
    """
    indices = range(len(trials)) if indices is None else indices
    for index, trial in zip(indices, trials):
        order = np.random.default_rng([seed, index]).permutation(list(controllers))
        for name in order:
            controller = controllers[name]
            if hasattr(controller, "episode"):
                controller.episode = index  # sampling seed = seed + trial index
            started = time.time()
            summary, _ = run_trial(env, controller, trial, task)
            row = result_row(trial, name, summary, controller, started)
            if verbose:
                print(f"{trial['trial_id']} {name:>10}: {summary['reason']:<12} "
                      f"t={summary['end_time']:.2f}s "
                      f"Fmax={summary['peak_force']:.2f}N "
                      f"({row['wall_seconds']:.1f}s)", flush=True)
            yield row


_WORKER = {}


def _init_worker(setup_kwargs):
    env, controllers = build_setup(**setup_kwargs)
    _WORKER.update(env=env, controllers=controllers, task=setup_kwargs["task"],
                   seed=setup_kwargs["seed"])


def _run_one(index, trial):
    return list(evaluate_trials(_WORKER["env"], _WORKER["controllers"], [trial],
                                _WORKER["seed"], task=_WORKER["task"], indices=[index]))


def run_all(setup_kwargs, trials, workers=1):
    """Yield rows for all trials, in parallel worker processes when workers > 1."""
    if workers <= 1:
        env, controllers = build_setup(**setup_kwargs)
        yield from evaluate_trials(env, controllers, trials, setup_kwargs["seed"],
                                   task=setup_kwargs["task"])
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(setup_kwargs,)) as pool:
        futures = [pool.submit(_run_one, i, trial) for i, trial in enumerate(trials)]
        for future in as_completed(futures):
            yield from future.result()


def parse_policies(parser, specs):
    policies = []
    for spec in specs:
        name, _, path = spec.partition("=")
        if not path or name in ("classical", "force") or name in dict(policies):
            parser.error(f"bad or duplicate --policy {spec!r}")
        policies.append((name, path))
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("base", "force", "alignment"), default="base")
    parser.add_argument("--trials", nargs="+", type=Path, required=True)
    parser.add_argument("--policy", action="append", default=[],
                        metavar="NAME=CHECKPOINT",
                        help="Learned policy to evaluate; repeat for several.")
    parser.add_argument("--no-classical", action="store_true")
    parser.add_argument("--contact-method", default="anisotropic",
                        help="Force task: ContactInsertionController features.")
    parser.add_argument("--force-controller", action="store_true",
                        help="Base task: also run the true-socket ForceFeedbackInsertionExpert.")
    parser.add_argument("--force-target", type=float, default=3.0)
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="Override the checkpoint's executed steps per chunk.")
    parser.add_argument("--inference-steps", type=int, default=None,
                        help="Override flow/DDIM sampling steps.")
    parser.add_argument("--temporal-ensemble", action="store_true",
                        help="Replan every policy step and average overlapping predictions.")
    parser.add_argument("--ensemble-decay", type=float, default=0.01,
                        help="Temporal ensembling weight exp(-decay * i), i=0 oldest.")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Diagnostic override of the episode time limit, s "
                             "(default: task setting, 30 s for force).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N trials (smoke tests).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    trials = load_trials(args.trials)[:args.limit]
    wrong = {t["trial_id"] for t in trials if t.get("task", "base") != args.task}
    if wrong:
        parser.error(f"{len(wrong)} trials are not {args.task}-task trials")
    policies = parse_policies(parser, args.policy)
    if args.no_classical and not args.force_controller and not policies:
        parser.error("nothing to evaluate")
    setup_kwargs = dict(
        task=args.task, policy_specs=policies, classical=not args.no_classical,
        contact_method=args.contact_method, force_controller=args.force_controller,
        force_target=args.force_target, action_horizon=args.action_horizon,
        inference_steps=args.inference_steps, device=args.device, seed=args.seed,
        temporal_ensemble=args.temporal_ensemble, ensemble_decay=args.ensemble_decay,
        timeout=args.timeout)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.with_suffix(".json")).write_text(json.dumps({
        "task": args.task, "trials": [str(p) for p in args.trials],
        "policies": args.policy, "contact_method": args.contact_method,
        "action_horizon": args.action_horizon,
        "inference_steps": args.inference_steps, "seed": args.seed,
        "temporal_ensemble": args.temporal_ensemble, "timeout": args.timeout,
        "ensemble_decay": args.ensemble_decay,
        "workers": args.workers, "limit": args.limit,
    }, indent=2))
    started = time.time()
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in run_all(setup_kwargs, trials, args.workers):
            writer.writerow(row)
            stream.flush()
    print(f"Wrote {args.output} ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
