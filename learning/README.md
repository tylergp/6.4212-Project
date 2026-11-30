# Learning

This folder covers dataset building, behavior-cloning training, and running
learned policies in Drake. The observation, action and timing conventions are in
[`docs/interfaces.md`](../docs/interfaces.md).

| File | Purpose | Needs |
| --- | --- | --- |
| `pose_utils.py` | rigid transforms, 9-number pose encoding, Gram-Schmidt, interpolation | numpy |
| `features.py` | observation features shared by training and deployment | numpy |
| `build_dataset.py` | episodes → `data/datasets/<name>/dataset.npz` + `manifest.json` | numpy |
| `dataset.py` | downsampling, action-chunk windows, normalization | numpy |
| `models.py` | MLP (MSE), flow matching, and diffusion (DDPM/DDIM) policies; 1D temporal U-Net | torch (+ diffusers for diffusion) |
| `train_policy.py` | training loop, EMA, checkpoints | torch |
| `policy_runtime.py` | receding-horizon controller for the Drake env | numpy, + torch to load checkpoints |
| `cluster/` | ORCD Engaging setup, SLURM job, rsync helpers | |

## Pipeline (base case), from the repository root

```bash
uv sync --group train --group eval --group dev     # once, on your laptop

# 1. Demonstrations: 50 Hz, centered, start gap uniform in [5, 20] mm.
python controllers/direct_insertion.py --save-data --headless --episodes 200 --seed 0

# 2. Consolidate successful episodes, 10% held out by episode for validation.
python learning/build_dataset.py data/direct_insertion/run_<...> --output data/datasets/base_v1

# 3. Train: locally, or on Engaging (cluster/README.md).
python learning/train_policy.py --dataset_path data/datasets/base_v1 \
    --policy_type mlp --epochs 200 --save_dir results/checkpoints/mlp_v1
python learning/train_policy.py --dataset_path data/datasets/base_v1 \
    --policy_type flow_matching --epochs 300 --save_dir results/checkpoints/flow_v1

# 4. Pick each run's checkpoint by rollouts on the validation starts.
python evaluation/select_checkpoint.py results/checkpoints/flow_v1

# 5. Evaluate against the classical expert (evaluation/README.md).
python evaluation/run_trials.py --trials evaluation/configs/base_in_distribution.json \
    --policy flow=results/checkpoints/flow_v1/policy_selected.pt --output results/eval/base_v1.csv
python evaluation/analyze.py results/eval/base_v1.csv
```

Important training options: `--stride` (5 means the 50 Hz recording is used at
10 Hz), `--obs_horizon`, `--pred_horizon` (must be divisible by 4 for the
U-Net), `--action_horizon` (executed steps per chunk, can be overridden at
evaluation), `--obs_keys`, and `--policy_type {mlp, flow_matching, diffusion}`.
Normalization statistics are computed from the training episodes and saved
with every checkpoint (`dataset_stats.json`, and inside `policy_*.pt`). Each
dimension's scale has a floor in physical units (`FEATURE_MIN_SCALE` in
`features.py`, `ACTION_MIN_SCALE` in `dataset.py`): for example 1 N for contact
force and 0.1 mm for action translation. A quantity that never varies in the
demonstrations (the contact wrench is zero in the centered base case) therefore
isn't blown up into a huge input when it does vary at test time.

Checkpoints:

- `val_translation_error_mm` is the mean error, in mm, of the first
  `action_horizon` sampled targets on validation windows. It is comparable
  across policy types; the raw losses are not.
- `policy_best.pt` has the lowest validation chunk error, and
  `candidates/epoch_*.pt` holds the `--keep_top_k` (default 5) lowest.
- `evaluation/select_checkpoint.py <run dir>` rolls each candidate out in Drake
  on `evaluation/configs/base_validation.json` and copies the winner to
  `policy_selected.pt`, as Diffusion Policy selects checkpoints by simulated
  task score. Use `policy_selected.pt` for the final comparison.

## Tests

`python -m pytest tests` checks the pose math, feature and window
construction, dataset building, the evaluation statistics, and that replaying
an episode through `policy_runtime.ChunkExecutor` with oracle actions
reproduces the recorded commands. None of these tests need Drake or PyTorch.

## Not yet covered

Image observations (the vision extension), DAgger, and angular start offsets.
`DirectInsertionEnv.reset` accepts lateral offsets
(`--lateral-offset-max` when collecting), but the base case keeps them at zero.
