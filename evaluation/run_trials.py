"""Run the classical expert and learned policies on identical held-out trials.

From the repository root (needs Drake and PyTorch):
    python evaluation/run_trials.py \
        --trials evaluation/configs/base_in_distribution.json \
                 evaluation/configs/base_out_of_distribution.json \
        --policy flow=results/checkpoints/flow_v1/policy_best.pt \
        --policy mlp=results/checkpoints/mlp_v1/policy_best.pt \
        --output results/eval/base_v1.csv

The classical expert always runs (method name "classical") unless
--no-classical is given. Within each trial the method order is shuffled with
--seed. One CSV row per (trial, method); analyze with evaluation/analyze.py.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.direct_insertion import (
    ClassicalInsertionExpert, ForceFeedbackInsertionExpert, DirectInsertionEnv, run_episode,
)
from evaluation.trials import load_trials

FIELDS = ["trial_id", "split", "method", "start_gap", "lateral_offset_x",
          "lateral_offset_y", "success", "reason", "completion_time", "end_time",
          "peak_force", "final_depth", "final_lateral_error", "steps",
          "wall_seconds"]


def evaluate_trials(env, controllers, trials, seed=0, verbose=True):
    """Yield one result row per (trial, method); method order shuffled per trial."""
    rng = np.random.default_rng(seed)
    for trial in trials:
        for name in rng.permutation(list(controllers)):
            started = time.time()
            summary, _ = run_episode(env, controllers[name], trial["start_gap"],
                                     tuple(trial["lateral_offset"]))
            row = {
                "trial_id": trial["trial_id"], "split": trial["split"],
                "method": str(name), "start_gap": trial["start_gap"],
                "lateral_offset_x": trial["lateral_offset"][0],
                "lateral_offset_y": trial["lateral_offset"][1],
                **{k: summary[k] for k in (
                    "success", "reason", "completion_time", "end_time",
                    "peak_force", "final_depth", "final_lateral_error", "steps")},
                "wall_seconds": round(time.time() - started, 2),
            }
            if verbose:
                print(f"{trial['trial_id']} {name:>10}: {summary['reason']:<12} "
                      f"t={summary['end_time']:.2f}s "
                      f"Fmax={summary['peak_force']:.2f}N", flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", nargs="+", type=Path, required=True)
    parser.add_argument("--policy", action="append", default=[],
                        metavar="NAME=CHECKPOINT",
                        help="Learned policy to evaluate; repeat for several.")
    parser.add_argument("--no-classical", action="store_true")
    parser.add_argument("--force-controller", action="store_true",
                        help="Include the contact-force admittance controller.")
    parser.add_argument("--force-target", type=float, default=3.0)
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="Override the checkpoint's executed steps per chunk.")
    parser.add_argument("--inference-steps", type=int, default=None,
                        help="Override flow/DDIM sampling steps.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N trials (smoke tests).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    env = DirectInsertionEnv(meshcat=None)
    if args.force_controller:
        env.control_dt = 0.005
        env.timeout = 25.0
    controllers = {}
    if not args.no_classical:
        controllers["classical"] = ClassicalInsertionExpert(env)
    if args.force_controller:
        controllers["force"] = ForceFeedbackInsertionExpert(env, args.force_target)
    if args.policy:
        from learning.policy_runtime import ChunkedPolicyController
        for spec in args.policy:
            name, _, path = spec.partition("=")
            if not path or name in controllers:
                parser.error(f"bad or duplicate --policy {spec!r}")
            controllers[name] = ChunkedPolicyController(
                path, action_horizon=args.action_horizon,
                num_inference_steps=args.inference_steps, device=args.device,
                seed=args.seed, control_dt=env.control_dt)
    if not controllers:
        parser.error("nothing to evaluate")

    trials = load_trials(args.trials)[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.with_suffix(".json")).write_text(json.dumps({
        "trials": [str(p) for p in args.trials], "policies": args.policy,
        "action_horizon": args.action_horizon,
        "inference_steps": args.inference_steps, "seed": args.seed,
    }, indent=2))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in evaluate_trials(env, controllers, trials, args.seed):
            writer.writerow(row)
            stream.flush()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
