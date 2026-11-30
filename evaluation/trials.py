"""Held-out trial sets: fixed reset configurations shared by every method.

Each trial is {"trial_id", "split", "start_gap", "lateral_offset"}. Running all
methods from the same list gives paired comparisons (docs: BC notes 5.2).

The base-case training distribution is the collector's default: start gap
uniform in [5, 20] mm, centered (no lateral offset). Seeds here differ from
the collection seed so test starts are not training starts.

Regenerate the committed sets, from the repository root:
    python evaluation/trials.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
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
NUM_TRIALS = {"base_validation": 20}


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
        trials.append({"trial_id": f"{name}_{k:03d}", "split": name,
                       "start_gap": float(rng.uniform(a, b)),
                       "lateral_offset": list(offset)})
    return trials


def load_trials(paths):
    trials = []
    for path in paths:
        trials += json.loads(Path(path).read_text())["trials"]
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


if __name__ == "__main__":
    main()
