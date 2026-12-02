"""Paired statistics and plots for evaluation/run_trials.py output.

From the repository root:
    python evaluation/analyze.py results/eval/base_v1.csv --baseline classical

For every method versus the baseline, within each split (and all trials):
  * success rates and McNemar's exact test on the discordant pairs
    (two-sided binomial test, n = b + c, p = 1/2);
  * peak contact force over all paired trials, completion time over trials
    both methods completed: mean paired difference, paired t-test, and a
    paired sign-flip permutation test.
Violin plots of completion time and peak force are written next to the CSV.
Uses numpy, scipy and matplotlib only.
"""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import stats


def read_rows(path):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["success"] = r["success"] in ("True", "true", "1")
        for k in ("completion_time", "peak_force", "end_time", "final_depth",
                  "final_lateral_error", "start_gap", "peak_insertion_force",
                  "final_alignment_error_mm", "final_rotation_error_deg"):
            value = r.get(k, "")
            r[k] = float(value) if value not in ("", "nan", None) else float("nan")
    return rows


def mcnemar_exact(a_success, b_success):
    """Two-sided exact McNemar test. Returns (b, c, p) with b = A only, c = B only."""
    a = np.asarray(a_success, bool)
    b = np.asarray(b_success, bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return only_a, only_b, p


def paired_tests(x, y, n_resamples=9999, seed=0):
    """Paired t-test and sign-flip permutation test on d = x - y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    out = {"n": int(len(d)), "mean_diff": float(np.mean(d)) if len(d) else float("nan")}
    if len(d) >= 2 and np.std(d) > 0:
        out["t_pvalue"] = float(stats.ttest_rel(x, y).pvalue)
        perm = stats.permutation_test(
            (d,), lambda s, axis: np.mean(s, axis=axis), permutation_type="samples",
            n_resamples=n_resamples, alternative="two-sided",
            random_state=np.random.default_rng(seed))
        out["perm_pvalue"] = float(perm.pvalue)
    else:
        out["t_pvalue"] = out["perm_pvalue"] = float("nan")
    return out


def compare(rows, method, baseline):
    by_trial = defaultdict(dict)
    for r in rows:
        by_trial[r["trial_id"]][r["method"]] = r
    pairs = [(t[method], t[baseline]) for t in by_trial.values()
             if method in t and baseline in t]
    if not pairs:
        return None
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    only_a, only_b, p_mcnemar = mcnemar_exact([r["success"] for r in a],
                                              [r["success"] for r in b])
    both = [(x, y) for x, y in pairs if x["success"] and y["success"]]
    return {
        "n_pairs": len(pairs),
        f"{method}_success_rate": float(np.mean([r["success"] for r in a])),
        f"{baseline}_success_rate": float(np.mean([r["success"] for r in b])),
        "success_only_method": only_a, "success_only_baseline": only_b,
        "mcnemar_pvalue": p_mcnemar,
        "peak_force_N": paired_tests([r["peak_force"] for r in a],
                                     [r["peak_force"] for r in b]),
        # Excludes the bottom impact that ends a table-contact (force task) trial.
        "peak_insertion_force_N": paired_tests(
            [r["peak_insertion_force"] for r, s in zip(a, b)
             if np.isfinite(r["peak_insertion_force"]) and np.isfinite(s["peak_insertion_force"])],
            [s["peak_insertion_force"] for r, s in zip(a, b)
             if np.isfinite(r["peak_insertion_force"]) and np.isfinite(s["peak_insertion_force"])]),
        "completion_time_s": paired_tests([x["completion_time"] for x, _ in both],
                                          [y["completion_time"] for _, y in both]),
        # Alignment task: final error to the estimated hover target, all pairs.
        **{f"{key}_paired": paired_tests(
            [r[key] for r, s in zip(a, b) if np.isfinite(r[key]) and np.isfinite(s[key])],
            [s[key] for r, s in zip(a, b) if np.isfinite(r[key]) and np.isfinite(s[key])])
           for key in ("final_alignment_error_mm", "final_rotation_error_deg")
           if any(np.isfinite(r[key]) for r in a)},
        "final_lateral_error_mm_mean": float(np.mean(
            [r["final_lateral_error"] for r in a]) * 1000),
    }


def violin(rows, key, path, title, success_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = sorted({r["method"] for r in rows})
    data = [[r[key] for r in rows if r["method"] == m
             and (r["success"] or not success_only) and np.isfinite(r[key])]
            for m in methods]
    keep = [i for i, d in enumerate(data) if len(d) > 0]
    if not keep:
        return
    fig, ax = plt.subplots(figsize=(1.8 + 1.4 * len(keep), 3.2))
    ax.violinplot([data[i] for i in keep], showmedians=True)
    for j, i in enumerate(keep, start=1):
        ax.scatter(np.full(len(data[i]), j) + np.random.default_rng(i).uniform(
            -0.06, 0.06, len(data[i])), data[i], s=6, color="k", alpha=0.5)
    ax.set_xticks(range(1, len(keep) + 1), [methods[i] for i in keep])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--baseline", default="classical")
    args = parser.parse_args()
    rows = read_rows(args.csv)
    methods = sorted({r["method"] for r in rows} - {args.baseline})
    splits = sorted({r["split"] for r in rows})
    report = {}
    for split in splits + ["all"]:
        subset = rows if split == "all" else [r for r in rows if r["split"] == split]
        report[split] = {m: compare(subset, m, args.baseline) for m in methods}
        print(f"\n== {split} ==")
        for m in methods:
            c = report[split][m]
            if c is None:
                continue
            print(f"{m} vs {args.baseline} ({c['n_pairs']} paired trials): "
                  f"success {c[f'{m}_success_rate']:.0%} vs "
                  f"{c[f'{args.baseline}_success_rate']:.0%}, "
                  f"McNemar p={c['mcnemar_pvalue']:.3g}")
            for key in ("completion_time_s", "peak_force_N", "peak_insertion_force_N",
                        "final_alignment_error_mm_paired",
                        "final_rotation_error_deg_paired"):
                if key not in c:
                    continue
                t = c[key]
                print(f"   {key}: mean diff {t['mean_diff']:+.4g} over {t['n']} pairs, "
                      f"paired t p={t['t_pvalue']:.3g}, permutation p={t['perm_pvalue']:.3g}")
        violin(subset, "completion_time", args.csv.with_name(
            f"{args.csv.stem}_{split}_completion_time.png"),
            f"Completion time (s), {split}, successes", success_only=True)
        violin(subset, "peak_force", args.csv.with_name(
            f"{args.csv.stem}_{split}_peak_force.png"), f"Peak contact force (N), {split}")
        violin(subset, "peak_insertion_force", args.csv.with_name(
            f"{args.csv.stem}_{split}_peak_insertion_force.png"),
            f"Peak insertion force, excl. bottom impact (N), {split}")
    out = args.csv.with_name(f"{args.csv.stem}_analysis.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out} and violin plots next to {args.csv.name}")


if __name__ == "__main__":
    main()
