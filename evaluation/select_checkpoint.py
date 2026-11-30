"""Choose a training run's checkpoint by simulated rollouts, not loss.

Diffusion Policy keeps the checkpoints with the best simulated task score,
because validation loss tracks task success poorly. train_policy.py keeps the
--keep_top_k checkpoints with the lowest validation chunk error in
<run>/candidates/; this script rolls each one out (plus policy_last.pt) on the
validation start set, ranks them, and copies the winner to
<run>/policy_selected.pt. Use policy_selected.pt for the final comparison in
evaluation/run_trials.py.

Uses evaluation/configs/base_validation.json by default. Never select on the
held-out test sets (base_in_distribution / base_out_of_distribution).

From the repository root (needs Drake and PyTorch):
    python evaluation/select_checkpoint.py results/checkpoints/flow_v1

Ranking: higher success rate, then lower mean completion time over successful
trials, then lower mean peak contact force, then lower validation chunk error.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.trials import load_trials

DEFAULT_TRIALS = ROOT / "evaluation/configs/base_validation.json"


def list_candidates(run_dir):
    """Candidate checkpoint paths for a run directory, as {name: path}."""
    run_dir = Path(run_dir)
    found = {p.stem: p for p in sorted((run_dir / "candidates").glob("epoch_*.pt"))}
    last = run_dir / "policy_last.pt"
    epochs = None
    config = run_dir / "config.json"
    if config.exists():
        epochs = json.loads(config.read_text()).get("epochs")
    if last.exists() and not (epochs and f"epoch_{epochs:04d}" in found):
        found["last"] = last
    if not found and (run_dir / "policy_best.pt").exists():
        found["best"] = run_dir / "policy_best.pt"
    return found


def summarize(rows):
    """Per-candidate scores from evaluation rows (method = candidate name)."""
    scores = {}
    for name in sorted({r["method"] for r in rows}):
        mine = [r for r in rows if r["method"] == name]
        ok = [r for r in mine if r["success"]]
        scores[name] = {
            "trials": len(mine),
            "success_rate": len(ok) / len(mine),
            "mean_completion_time": (float(np.mean([r["completion_time"] for r in ok]))
                                     if ok else math.inf),
            "mean_peak_force": float(np.mean([r["peak_force"] for r in mine])),
            "failures": sorted({r["reason"] for r in mine if not r["success"]}),
        }
    return scores


def rank(scores, chunk_errors=None):
    """Candidate names, best first."""
    chunk_errors = chunk_errors or {}
    return sorted(scores, key=lambda n: (
        -scores[n]["success_rate"], scores[n]["mean_completion_time"],
        scores[n]["mean_peak_force"], chunk_errors.get(n, math.inf)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--trials", nargs="+", type=Path, default=[DEFAULT_TRIALS])
    parser.add_argument("--limit", type=int, default=None,
                        help="Only use the first N validation trials (smoke tests).")
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for path in args.trials:
        if "validation" not in Path(path).stem:
            print(f"warning: {path} is not a validation set; selecting on test "
                  "trials biases the final comparison", file=sys.stderr)

    from controllers.direct_insertion import DirectInsertionEnv
    from evaluation.run_trials import FIELDS, evaluate_trials
    from learning.policy_runtime import ChunkedPolicyController

    candidates = list_candidates(args.run_dir)
    if not candidates:
        parser.error(f"no checkpoints found in {args.run_dir}")
    trials = load_trials(args.trials)[:args.limit]
    env = DirectInsertionEnv(meshcat=None)
    rows, chunk_errors = [], {}
    print(f"Evaluating {len(candidates)} checkpoints on {len(trials)} validation trials")
    for name, path in candidates.items():
        controller = ChunkedPolicyController(
            path, action_horizon=args.action_horizon,
            num_inference_steps=args.inference_steps, device=args.device,
            seed=args.seed, control_dt=env.control_dt)
        import torch
        metrics = torch.load(path, map_location="cpu", weights_only=False)["metrics"]
        chunk_errors[name] = metrics.get("val_translation_error_mm", math.inf)
        rows += list(evaluate_trials(env, {name: controller}, trials, args.seed))
        del controller

    with (args.run_dir / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    scores = summarize(rows)
    order = rank(scores, chunk_errors)
    best = order[0]
    shutil.copy2(candidates[best], args.run_dir / "policy_selected.pt")
    report = {
        "selected": best, "selected_path": str(candidates[best]),
        "trials": [str(p) for p in args.trials], "num_trials": len(trials),
        "ranking": [{"name": n, "path": str(candidates[n]),
                     "val_chunk_error_mm": chunk_errors.get(n), **scores[n]}
                    for n in order],
    }
    (args.run_dir / "selection.json").write_text(json.dumps(report, indent=2))
    print("\nrank  checkpoint   success  completion(s)  peak force(N)  chunk err(mm)")
    for i, n in enumerate(order, 1):
        s = scores[n]
        print(f"{i:>4}  {n:<11}  {s['success_rate']:>6.0%}  "
              f"{s['mean_completion_time']:>13.2f}  {s['mean_peak_force']:>13.2f}  "
              f"{chunk_errors.get(n, math.nan):>13.4f}")
    print(f"\nSelected {best} -> {args.run_dir / 'policy_selected.pt'}")


if __name__ == "__main__":
    main()
