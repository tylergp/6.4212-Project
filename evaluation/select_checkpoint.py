"""Choose a training run's checkpoint by simulated rollouts, not loss.

Diffusion Policy keeps the checkpoints with the best simulated task score,
because validation loss tracks task success poorly. train_policy.py keeps the
--keep_top_k checkpoints with the lowest validation chunk error in
<run>/candidates/; this script rolls each one out (plus policy_last.pt) on the
validation start set, ranks them, and copies the winner to
<run>/policy_selected.pt. Use policy_selected.pt for the final comparison in
evaluation/run_trials.py.

Uses evaluation/configs/<task>_validation.json by default, where the task
(base or force) comes from the run's config.json. Never select on the
held-out test sets (*_in_distribution / *_out_of_distribution / force_reference).

From the repository root (needs Drake and PyTorch):
    python evaluation/select_checkpoint.py results/checkpoints/force_flow_v1 --workers 4

Ranking: higher success rate, then lower mean completion time over successful
trials, then lower mean peak contact force (excluding the final bottom impact
when recorded), then lower validation chunk error.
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


def default_trials(task):
    return ROOT / f"evaluation/configs/{task}_validation.json"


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
            "mean_peak_force": float(np.mean([_peak(r) for r in mine])),
            "failures": sorted({r["reason"] for r in mine if not r["success"]}),
        }
    return scores


def _peak(row):
    value = row.get("peak_insertion_force")
    return float(value) if value is not None and np.isfinite(float(value)) \
        else float(row["peak_force"])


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
    parser.add_argument("--trials", nargs="+", type=Path, default=None,
                        help="Default: evaluation/configs/<task>_validation.json.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only use the first N validation trials (smoke tests).")
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Diagnostic override of the episode time limit, s.")
    parser.add_argument("--ensemble-decay", type=float, default=0.01)
    parser.add_argument("--tag", default="",
                        help="Suffix for selection.json/.csv and policy_selected.pt, "
                             "so runs with different settings do not overwrite each other.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config_path = args.run_dir / "config.json"
    task = (json.loads(config_path.read_text()).get("task", "base")
            if config_path.exists() else "base")
    args.trials = args.trials or [default_trials(task)]
    for path in args.trials:
        if "validation" not in Path(path).stem:
            print(f"warning: {path} is not a validation set; selecting on test "
                  "trials biases the final comparison", file=sys.stderr)

    import torch
    from evaluation.run_trials import FIELDS, run_all

    candidates = list_candidates(args.run_dir)
    if not candidates:
        parser.error(f"no checkpoints found in {args.run_dir}")
    trials = load_trials(args.trials)[:args.limit]
    rows, chunk_errors = [], {}
    print(f"Evaluating {len(candidates)} {task}-task checkpoints on {len(trials)} "
          "validation trials")
    suffix = f"_{args.tag}" if args.tag else ""
    csv_path = args.run_dir / f"selection{suffix}.csv"

    def write_rows():
        # Written after every candidate, so a crash keeps finished work. Columns
        # not in FIELDS (e.g. from code edited mid-run) are dropped, not fatal.
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    for name, path in candidates.items():
        metrics = torch.load(path, map_location="cpu", weights_only=False)["metrics"]
        chunk_errors[name] = metrics.get("val_translation_error_mm", math.inf)
        setup = dict(task=task, policy_specs=[(name, str(path))], classical=False,
                     action_horizon=args.action_horizon,
                     inference_steps=args.inference_steps, device=args.device,
                     seed=args.seed, temporal_ensemble=args.temporal_ensemble,
                     ensemble_decay=args.ensemble_decay, timeout=args.timeout)
        rows += list(run_all(setup, trials, args.workers))
        write_rows()

    scores = summarize(rows)
    order = rank(scores, chunk_errors)
    best = order[0]
    selected_path = args.run_dir / f"policy_selected{suffix}.pt"
    shutil.copy2(candidates[best], selected_path)
    report = {
        "task": task, "selected": best, "selected_path": str(candidates[best]),
        "trials": [str(p) for p in args.trials], "num_trials": len(trials),
        "action_horizon": args.action_horizon, "temporal_ensemble": args.temporal_ensemble,
        "ensemble_decay": args.ensemble_decay, "inference_steps": args.inference_steps,
        "timeout": args.timeout,
        "ranking": [{"name": n, "path": str(candidates[n]),
                     "val_chunk_error_mm": chunk_errors.get(n), **scores[n]}
                    for n in order],
    }
    (args.run_dir / f"selection{suffix}.json").write_text(json.dumps(report, indent=2))
    print("\nrank  checkpoint   success  completion(s)  peak force(N)  chunk err(mm)")
    for i, n in enumerate(order, 1):
        sc = scores[n]
        print(f"{i:>4}  {n:<11}  {sc['success_rate']:>6.0%}  "
              f"{sc['mean_completion_time']:>13.2f}  {sc['mean_peak_force']:>13.2f}  "
              f"{chunk_errors.get(n, math.nan):>13.4f}")
    print(f"\nSelected {best} -> {selected_path}")


if __name__ == "__main__":
    main()
