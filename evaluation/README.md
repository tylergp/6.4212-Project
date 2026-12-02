# Evaluation

This folder holds the shared trial runner, held-out reset sets, and metric
analysis. Every method runs from the same reset configurations, so results are
paired comparisons.

Primary metrics: insertion success rate, completion time, peak contact force, and
robustness to start conditions inside and outside the training range.

| File | Purpose |
| --- | --- |
| `trials.py` | generates `configs/*.json`, the fixed held-out trial sets |
| `configs/base_in_distribution.json` | 50 starts, gap uniform in [5, 20] mm (seed 1000) |
| `configs/base_out_of_distribution.json` | 50 starts, gap in [1, 5] ∪ [20, 30] mm (seed 2000) |
| `configs/base_validation.json` | 20 starts, gap uniform in [5, 20] mm (seed 3000), for choosing checkpoints and tuning only |
| `configs/force_in_distribution.json` | 50 force-task starts: 1 mm above, 0.75–2.5 mm offset, 1–5° tilt (seed 5000) |
| `configs/force_out_of_distribution.json` | 50 starts: 2.5–3.25 mm offset, 5–7° tilt (seed 6000) |
| `configs/force_validation.json` | 20 starts from the training distribution (seed 7000), for choosing checkpoints and tuning only |
| `configs/alignment_in_distribution.json` | 50 alignment starts: 10 mm hover, 20–30 mm offset, 3–10° tilt, estimate bias 0.6–1.0 mm (seed 5100) |
| `configs/alignment_out_of_distribution.json` | 50 starts: 10–20 mm offset, 10–15° tilt (seed 6100) |
| `configs/alignment_validation.json` | 20 starts from the alignment training distribution (seed 7200), for checkpoint selection and tuning only |
| `configs/force_reference.json` | the 20 starts of the published controller comparison (seed 9100), for a paired check against `results/controller_comparison/` |
| `select_checkpoint.py` | rolls out a run's candidate checkpoints on the validation starts and writes `policy_selected.pt`, `selection.json` and `selection.csv` |
| `run_trials.py` | runs the classical expert and any number of checkpoints; one CSV row per trial and method |
| `analyze.py` | McNemar's exact test on success, paired t-tests and permutation tests on completion time and peak force, violin plots |

Force task (classical = Cameron's `ContactInsertionController`, `--contact-method anisotropic`):

```bash
for run in force_flow_v1 force_mlp_v1 force_dp_v1; do
    python evaluation/select_checkpoint.py results/checkpoints/$run --workers 4
done
python evaluation/run_trials.py --task force --workers 4 \
    --trials evaluation/configs/force_in_distribution.json \
             evaluation/configs/force_out_of_distribution.json \
             evaluation/configs/force_reference.json \
    --policy flow=results/checkpoints/force_flow_v1/policy_selected.pt \
    --policy mlp=results/checkpoints/force_mlp_v1/policy_selected.pt \
    --policy dp=results/checkpoints/force_dp_v1/policy_selected.pt \
    --output results/eval/force_v1.csv
python evaluation/analyze.py results/eval/force_v1.csv --baseline classical
```

Alignment task (classical = Daniel's `ClassicalAlignmentExpert`; extra columns
`final_alignment_error_mm` and `final_rotation_error_deg`, also compared by
`analyze.py`):

```bash
python evaluation/select_checkpoint.py results/checkpoints/align_flow_v1 --workers 4
python evaluation/run_trials.py --task alignment --workers 4 \
    --trials evaluation/configs/alignment_in_distribution.json \
             evaluation/configs/alignment_out_of_distribution.json \
    --policy flow=results/checkpoints/align_flow_v1/policy_selected.pt \
    --output results/eval/alignment_v1.csv
python evaluation/analyze.py results/eval/alignment_v1.csv
```

Base task:

```bash
for run in flow_v1 mlp_v1 dp_v1; do
    python evaluation/select_checkpoint.py results/checkpoints/$run
done
python evaluation/run_trials.py --task base \
    --trials evaluation/configs/base_in_distribution.json \
             evaluation/configs/base_out_of_distribution.json \
    --policy mlp=results/checkpoints/mlp_v1/policy_selected.pt \
    --policy flow=results/checkpoints/flow_v1/policy_selected.pt \
    --policy dp=results/checkpoints/dp_v1/policy_selected.pt \
    --output results/eval/base_v1.csv
python evaluation/analyze.py results/eval/base_v1.csv --baseline classical
```

`--temporal-ensemble` (with `--ensemble-decay`) executes the average of
overlapping chunk predictions, sampling every policy step.
`select_checkpoint.py --tag <name>` writes `selection_<name>.json` and
`policy_selected_<name>.pt`, so selections with different execution settings
don't overwrite each other.

Results do not depend on `--workers`: each trial's method order and policy
sampling noise are seeded by `--seed` and the trial index. For the force task,
`analyze.py` also compares `peak_insertion_force`, which excludes the final
impact with the table, matching the published comparison. Use `--limit 3` for a quick smoke test. Use `--action-horizon` and `--inference-steps`
to try different execution settings without retraining. Keep these test sets for final
comparisons only; choose checkpoints and settings on the `*_validation.json` sets.
