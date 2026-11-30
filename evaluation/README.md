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
| `select_checkpoint.py` | rolls out a run's candidate checkpoints on the validation starts and writes `policy_selected.pt`, `selection.json` and `selection.csv` |
| `run_trials.py` | runs the classical expert and any number of checkpoints; one CSV row per trial and method |
| `analyze.py` | McNemar's exact test on success, paired t-tests and permutation tests on completion time and peak force, violin plots |

```bash
for run in flow_v1 mlp_v1 dp_v1; do
    python evaluation/select_checkpoint.py results/checkpoints/$run
done
python evaluation/run_trials.py \
    --trials evaluation/configs/base_in_distribution.json \
             evaluation/configs/base_out_of_distribution.json \
    --policy mlp=results/checkpoints/mlp_v1/policy_selected.pt \
    --policy flow=results/checkpoints/flow_v1/policy_selected.pt \
    --policy dp=results/checkpoints/dp_v1/policy_selected.pt \
    --output results/eval/base_v1.csv
python evaluation/analyze.py results/eval/base_v1.csv --baseline classical
```

Use `--limit 3` for a quick smoke test. Use `--action-horizon` and `--inference-steps`
to try different execution settings without retraining. Keep these test sets for final
comparisons only; choose checkpoints and settings on `base_validation.json`.
