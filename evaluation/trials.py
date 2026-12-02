"""Held-out trial sets: fixed reset configurations shared by every method.

Each trial is {"trial_id", "split", "task", "start_gap", "lateral_offset",
"rotation_offset"}. Running all methods from the same list gives paired
comparisons (docs: BC notes 5.2).

Force task sets use the published comparison's start distribution
(controllers/force_task_spec.py): 1 mm above the entrance, 0.75-2.5 mm radial
offset, 1-5 degree tilt. The out-of-distribution set uses 2.5-3.25 mm and
5-7 degrees (the 3 mm chamfer's 8.5 mm entrance radius captures the 5 mm
pin up to about 3.5 mm). force_reference reproduces the 20 published starts
(seed 9100) for a paired check against results/controller_comparison/.
Demonstrations must use other seeds (learning/collect_demos.py refuses these).

Alignment sets use the alignment task's distribution
(controllers/alignment_task_spec.py): 10 mm hover, 20-30 mm start offset,
3-10 degree tilt, and an estimate biased 0.6-1.0 mm from the true entrance.
The out-of-distribution set starts closer (10-20 mm) and more tilted
(10-15 degrees).

The base-case training distribution is the collector's default: start gap
uniform in [5, 20] mm, centered (no lateral offset). Seeds here differ from
the collection seed so test starts are not training starts.

Regenerate the committed sets, from the repository root:
    python evaluation/trials.py
"""

import argparse
import json
from pathlib import Path

import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from controllers.alignment_task_spec import (  # noqa: E402
    ALIGNMENT_TASK, sample_alignment_task_reset,
)
from controllers.force_task_spec import FORCE_TASK, sample_force_reset  # noqa: E402
CONFIG_DIR = HERE / "configs"

BASE_SETS = {
    # name: (seed, start-gap intervals (m) sampled with equal total probability)
    "base_in_distribution": (1000, [(0.005, 0.020)]),
    # Outside the training range: very close starts and higher starts,
    # within the env's accepted range [1, 30] mm.
    "base_out_of_distribution": (2000, [(0.001, 0.005), (0.020, 0.030)]),
    # For choosing checkpoints and tuning (evaluation/select_checkpoint.py);
    # never use the two test sets above for that.
    "base_validation": (3000, [(0.005, 0.020)]),
}
NUM_TRIALS = {"base_validation": 20, "force_validation": 20, "force_reference": 20,
              "alignment_validation": 20}

FORCE_SETS = {
    # name: (seed, offset range (m), tilt range (deg))
    "force_in_distribution": (5000, FORCE_TASK.offset_range, FORCE_TASK.tilt_range_deg),
    "force_out_of_distribution": (6000, (0.0025, 0.00325), (5.0, 7.0)),
    # For choosing checkpoints and tuning only.
    "force_validation": (7000, FORCE_TASK.offset_range, FORCE_TASK.tilt_range_deg),
    # The published comparison's 20 starts.
    "force_reference": (9100, FORCE_TASK.offset_range, FORCE_TASK.tilt_range_deg),
}
FORCE_SEEDS = {seed for seed, _, _ in FORCE_SETS.values()}

ALIGNMENT_SETS = {
    # name: (seed, start offset (m), tilt (deg))
    "alignment_in_distribution": (5100, ALIGNMENT_TASK.offset_range,
                                  ALIGNMENT_TASK.tilt_range_deg),
    "alignment_out_of_distribution": (6100, (0.010, 0.020), (10.0, 15.0)),
    # For choosing checkpoints and tuning only.
    "alignment_validation": (7200, ALIGNMENT_TASK.offset_range,
                             ALIGNMENT_TASK.tilt_range_deg),
}
ALIGNMENT_SEEDS = {seed for seed, _, _ in ALIGNMENT_SETS.values()}
EVAL_SEEDS = FORCE_SEEDS | ALIGNMENT_SEEDS


def make_alignment_trials(name, seed, offset_range, tilt_range_deg, num_trials=50):
    rng = np.random.default_rng(seed)
    trials = []
    for k in range(num_trials):
        reset = sample_alignment_task_reset(rng, offset_range=offset_range,
                                            tilt_range_deg=tilt_range_deg)
        trials.append({"trial_id": f"{name}_{k:03d}", "split": name, "task": "alignment",
                       **{key: list(v) if isinstance(v, tuple) else v
                          for key, v in reset.items()}})
    return trials


def make_force_trials(name, seed, offset_range, tilt_range_deg, num_trials=50):
    rng = np.random.default_rng(seed)
    trials = []
    for k in range(num_trials):
        reset = sample_force_reset(rng, offset_range=offset_range,
                                   tilt_range_deg=tilt_range_deg)
        trials.append({"trial_id": f"{name}_{k:03d}", "split": name, "task": "force",
                       "start_gap": reset["start_gap"],
                       "lateral_offset": list(reset["lateral_offset"]),
                       "rotation_offset": list(reset["rotation_offset"])})
    return trials


def make_trials(name, seed, intervals, num_trials=50, lateral_offset_max=0.0):
    rng = np.random.default_rng(seed)
    lengths = np.array([b - a for a, b in intervals])
    trials = []
    for k in range(num_trials):
        a, b = intervals[rng.choice(len(intervals), p=lengths / lengths.sum())]
        offset = (0.0, 0.0)
        if lateral_offset_max > 0:
            r = lateral_offset_max * np.sqrt(rng.uniform())
            t = rng.uniform(0, 2 * np.pi)
            offset = (float(r * np.cos(t)), float(r * np.sin(t)))
        trials.append({"trial_id": f"{name}_{k:03d}", "split": name, "task": "base",
                       "start_gap": float(rng.uniform(a, b)),
                       "lateral_offset": list(offset),
                       "rotation_offset": [0.0, 0.0, 0.0]})
    return trials


def load_trials(paths):
    trials = []
    for path in paths:
        for trial in json.loads(Path(path).read_text())["trials"]:
            trial.setdefault("task", "base")
            trial.setdefault("rotation_offset", [0.0, 0.0, 0.0])
            trial.setdefault("target_offset", [0.0, 0.0])
            trials.append(trial)
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-trials", type=int, default=50,
                        help="Trials per test set (the validation set has 20).")
    args = parser.parse_args()
    CONFIG_DIR.mkdir(exist_ok=True)
    for name, (seed, intervals) in BASE_SETS.items():
        trials = make_trials(name, seed, intervals,
                             NUM_TRIALS.get(name, args.num_trials))
        path = CONFIG_DIR / f"{name}.json"
        path.write_text(json.dumps({
            "name": name, "seed": seed, "start_gap_intervals_m": intervals,
            "lateral_offset_max_m": 0.0, "trials": trials,
        }, indent=2))
        print(f"wrote {path} ({len(trials)} trials)")

    for name, (seed, offset_range, tilt_range) in FORCE_SETS.items():
        trials = make_force_trials(name, seed, offset_range, tilt_range,
                                   NUM_TRIALS.get(name, args.num_trials))
        path = CONFIG_DIR / f"{name}.json"
        path.write_text(json.dumps({
            "name": name, "task": "force", "seed": seed,
            "offset_range_m": list(offset_range), "tilt_range_deg": list(tilt_range),
            "start_gap_m": FORCE_TASK.start_gap, "trials": trials,
        }, indent=2))
        print(f"wrote {path} ({len(trials)} trials)")

    for name, (seed, offset_range, tilt_range) in ALIGNMENT_SETS.items():
        trials = make_alignment_trials(name, seed, offset_range, tilt_range,
                                       NUM_TRIALS.get(name, args.num_trials))
        path = CONFIG_DIR / f"{name}.json"
        path.write_text(json.dumps({
            "name": name, "task": "alignment", "seed": seed,
            "offset_range_m": list(offset_range), "tilt_range_deg": list(tilt_range),
            "target_error_range_m": list(ALIGNMENT_TASK.target_error_range),
            "height_m": ALIGNMENT_TASK.height, "trials": trials,
        }, indent=2))
        print(f"wrote {path} ({len(trials)} trials)")

if __name__ == "__main__":
    main()
