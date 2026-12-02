# Learning

This folder covers dataset building, behavior-cloning training, and running
learned policies in Drake. The observation, action and timing conventions are in
[`docs/interfaces.md`](../docs/interfaces.md).

| File | Purpose | Needs |
| --- | --- | --- |
| `pose_utils.py` | rigid transforms, 9-number pose encoding, Gram-Schmidt, interpolation | numpy |
| `features.py` | observation features shared by training and deployment | numpy |
| `collect_demos.py` | parallel expert demonstrations for the `force` or `base` task | Drake |
| `build_dataset.py` | episodes → `data/datasets/<name>/dataset.npz` + `manifest.json` | numpy |
| `dataset.py` | downsampling, action-chunk windows, normalization | numpy |
| `models.py` | MLP (MSE), flow matching, and diffusion (DDPM/DDIM) policies; 1D temporal U-Net | torch (+ diffusers for diffusion) |
| `train_policy.py` | training loop, EMA, checkpoints | torch |
| `policy_runtime.py` | receding-horizon controller for the Drake env | numpy, + torch to load checkpoints |
| `cluster/` | ORCD Engaging setup, SLURM job, rsync helpers | |

## Tasks

| Task | Expert | Recording | Policy (default) | Success |
| --- | --- | --- | --- | --- |
| `force` | Cameron's `ContactInsertionController` (anisotropic damping), told a **biased** socket estimate | 200 Hz | 20 Hz (`--stride 10`), 70k gradient steps, 2-step history; obs `tip_pose_in_estimate`, `command_in_tip`, `tip_velocity`, `contact_wrench` (`contact_wrench_mean` + `--obs_horizon 4` is available but did no better on force_v3) | first table contact (30 s, 30 N abort) |
| `alignment` | Daniel's `ClassicalAlignmentExpert`: from 20–30 mm away and 3–10° tilt to upright over the **estimated** entrance at 10 mm height | 200 Hz | 20 Hz (`--stride 10`), 40k gradient steps; obs `tip_pose_in_estimate`, `command_in_tip`, `tip_velocity` | settled within 0.05 mm / 0.25° of the hover target for 0.2 s (15 s limit) |
| `base` | `ClassicalInsertionExpert`, centered | 50 Hz | 10 Hz (`--stride 5`), 300 epochs; obs `tip_pose_in_socket`, `tip_velocity`, `contact_wrench` | settled at depth |

The force task is defined once in `controllers/force_task.py` (settings in
`controllers/force_task_spec.py`), matching the published comparison in
`results/controller_comparison/`. The learned policy sees only the biased
estimate, as the classical controller does. `train_policy.py` reads the task
from the dataset's `manifest.json` and picks these defaults.

## Pipeline, from the repository root

```bash
uv sync --group train --group eval --group dev     # once, on your laptop

# 1. Demonstrations (all episodes saved; ~6 s of wall time per force episode per worker).
python learning/collect_demos.py --task force --episodes 220 --workers 4 --seed 20000

# 2. Consolidate successful episodes, 10% held out by episode for validation.
python learning/build_dataset.py data/force_demos/run_<...> --output data/datasets/force_v1

# 3. Train: on Engaging (cluster/README.md), or locally:
python learning/train_policy.py --dataset_path data/datasets/force_v1 \
    --policy_type flow_matching --save_dir results/checkpoints/force_flow_v1

# 4. Pick each run's checkpoint by rollouts on the validation starts.
python evaluation/select_checkpoint.py results/checkpoints/force_flow_v1 --workers 4

# 5. Evaluate against the classical controller (evaluation/README.md).
python evaluation/run_trials.py --task force --workers 4 \
    --trials evaluation/configs/force_in_distribution.json \
    --policy flow=results/checkpoints/force_flow_v1/policy_selected.pt \
    --output results/eval/force_v1.csv
python evaluation/analyze.py results/eval/force_v1.csv
```

For the base task, use `--task base` in steps 1 and 5 and the `base_*` trial sets.

### Alignment

The alignment task (`controllers/alignment_task.py`, settings in
`alignment_task_spec.py`) is the first phase of Daniel's
`controllers/overall_controller.py`, at the same 200 Hz, 20 mm/s and 15 s
limits, so an alignment policy can later be chained with the force-insertion
policy. Its estimated entrance carries a 0.6–1.0 mm radial bias, the error the
insertion phase must absorb; both the classical controller and the policy aim
at the estimate.

```bash
python learning/collect_demos.py --task alignment --episodes 500 --workers 4 --seed 30000
python learning/build_dataset.py data/alignment_demos/run_* --output data/datasets/align_v1
python learning/train_policy.py --dataset_path data/datasets/align_v1 \
    --policy_type flow_matching --save_dir results/checkpoints/align_flow_v1
python evaluation/select_checkpoint.py results/checkpoints/align_flow_v1 --workers 4
python evaluation/run_trials.py --task alignment --workers 4 \
    --trials evaluation/configs/alignment_in_distribution.json \
    --policy flow=results/checkpoints/align_flow_v1/policy_selected.pt \
    --output results/eval/alignment_v1.csv
```

Noise injection and DAgger (`--noise-mm`, `--dagger-policy`) also work with
`--task alignment`. The alignment success test requires the peg to be nearly
at rest, so noise-injected alignment episodes rarely count as successes, but
their labels are still kept.

## Closing the gap to the classical controller

Plain behavior cloning reproduces the expert's targets closely (about 0.03 mm
chunk error) but fails in closed loop. The policy drifts into states, such as
jams and harder contact, that the expert never demonstrated: compounding error.
Three tools address this:

- **Temporal ensembling** (`--temporal-ensemble` in `run_trials.py`,
  `select_checkpoint.py` and DAgger collection) samples a chunk every policy
  step and executes the weighted average of all predictions for that step.
  This gives the reaction time of replanning every step without the stalls
  seen at `--action-horizon 1`.
- **Noise injection (DART)**: `collect_demos.py --noise-mm 0.1 --noise-deg 0.1`
  nudges the executed commands with small, smooth, bounded random increments
  (lateral and tilt; no axial noise by default). The expert labels each state
  the robot actually reaches. Pilot about 20 episodes first and pick a level
  where the expert still succeeds roughly 70–90% of the time.
- **DAgger**: `collect_demos.py --dagger-policy <checkpoint>` lets a trained
  policy drive while Cameron's controller labels every state it reaches
  (`--beta` lets the expert drive a fraction of episodes). Rebuild the dataset
  from all runs (expert, noise and DAgger) and retrain; repeat 2–3 rounds.

Noise-injected and DAgger episodes are kept by `build_dataset.py` even when they
fail, because each label is still the expert's command for a visited state.
For force data, `train_policy.py` sets the number of epochs to give
`--target_steps` (70k) gradient steps, so the cost stays about the same as the
dataset grows.

Important training options: `--stride` (policy rate = recording rate / stride), `--obs_horizon`, `--pred_horizon` (must be divisible by 4 for the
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
  `candidates/epoch_*.pt` holds the `--keep_top_k` lowest (default 5; the
  Engaging job uses 3 to limit download size).
- `evaluation/select_checkpoint.py <run dir>` rolls each candidate out in Drake
  on `evaluation/configs/<task>_validation.json` and copies the winner to
  `policy_selected.pt`, as Diffusion Policy selects checkpoints by simulated
  task score. Use `policy_selected.pt` for the final comparison.

## Tests

`python -m pytest tests` checks the pose math, feature and window
construction, dataset building, the evaluation statistics, and that replaying
an episode through `policy_runtime.ChunkExecutor` with oracle actions
reproduces the recorded commands. None of these tests need Drake or PyTorch.

## Not yet covered

Image observations (the vision extension) and the alignment phase.
The plan for alignment is a second, chained policy trained with the same tools
on Daniel's `controllers/alignment.py` episodes (which already save
`command_pose` and an estimated `socket_pose`).
