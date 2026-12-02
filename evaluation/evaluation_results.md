# Evaluation results: behavior cloning vs. classical controllers

Status snapshot as of 2026-12-02. This file collects every result produced so far for the three tasks. Use it as a progress check, not as final numbers:

- Some rows come from checkpoint selection on the 20-start validation sets.
- Some come from `run_trials` on the 50-start in/out-of-distribution sets.
- Some come from success rates during demonstration collection.
- Timeouts differ between runs. They are ignored here for now and listed only for reference.

**Legend**

- **X**: result not produced yet.
- **n/a**: metric doesn't apply.
- Success is shown as successes/trials.
- **Mean time** averages successful trials only.
- **Mean peak force** is the per-trial peak insertion force, averaged over all trials.

**Trial sets**

| Task | Validation | In-distribution (ID) | Out-of-distribution (OOD) | Reference |
|---|---|---|---|---|
| Base | `base_validation`: 20 trials, seed 3000 | `base_in_distribution`: 50 trials, seed 1000 | `base_out_of_distribution`: 50 trials, seed 2000 | — |
| Force | `force_validation`: 20 trials, seed 7000 | `force_in_distribution`: 50 trials, seed 5000 | `force_out_of_distribution`: 50 trials, seed 6000 | `force_reference`: 20 trials, seed 9100 (Cameron's starts) |
| Alignment | `alignment_validation`: 20 trials, seed 7200 | `alignment_in_distribution`: 50 trials, seed 5100 | `alignment_out_of_distribution`: 50 trials, seed 6100 | — |

---

## 1. Base case: direct insertion

### 1a. Best policy runs

| Policy | Checkpoint | Training data | Training length | Validation (20) | ID (50) | OOD (50) | Mean time ID / OOD (s) |
|---|---|---|---|---|---|---|---|
| Flow matching | `flow_v1_1000/policy_best.pt` | `base_v1`: 200 demos | 1000 epochs | X | 47/50 (94%) | 49/50 (98%) | 6.30 / 7.43 |
| Diffusion (DP) | X | X | X | X | X | X | X |
| MLP | X | X | X | X | X | X | X |

**Specs and reasoning.** Flow matching was trained first, as the end-to-end check of the pipeline.

- **Data:** 200 clean demonstrations from the centered classical expert with start offsets. They were recorded at 50 Hz and downsampled with stride 5, giving a 10 Hz policy.
- **Policy:** 2-step observation history; predicts 16 future steps and executes 8. Inputs are the tip pose in the socket frame, tip velocity and the contact wrench.
- **Why 1000 epochs:** the 300-epoch default (`flow_v1`) reached only 33/50 ID and 41/50 OOD, and every failure was a timeout. Training for 1000 epochs cut the timeouts from 26 to 4.
- **Checkpoint:** the lowest validation loss. This run predates rollout-based selection.
- **Not done yet:** DP and MLP were never trained on the base case. The recollected `base_v2` dataset (200 demos from the current expert) has no policies yet.

### 1b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Mean time ID / OOD (s) | Demo collection | Source |
|---|---|---|---|---|---|---|
| Classical (centered expert) | X | 50/50 (100%) | 50/50 (100%) | 6.53 / 7.66 | 200/200 (100%) | `results/eval/flow_v1_1000.csv`, `data/base_demos/run_*` |
| Flow matching | X | 47/50 (94%) | 49/50 (98%) | 6.30 / 7.43 | n/a | `results/eval/flow_v1_1000.csv` |
| Diffusion (DP) | X | X | X | X | n/a | — |
| MLP | X | X | X | X | n/a | — |

The base task records 0 N peak force in every run, so force is left out of this table.

---

## 2. Force control: contact insertion (Cameron's `ContactInsertionController`, anisotropic damping)

### 2a. Best policy runs

All rows are on `force_validation` (20 starts).

| Policy | Checkpoint | Training data | Training length | Inputs / history | Execution | Validation success | Mean time (s) | Mean peak force (N) | Failure modes | Timeout used |
|---|---|---|---|---|---|---|---|---|---|---|
| Flow matching | `force_flow_v3_rawwrench`, epoch 34 | `force_v3`: 1067 episodes | 70k gradient steps (37 epochs) | raw wrench, 2-step history | temporal ensembling | 12/20 (60%) | 27.92 | 16.23 | force aborts, timeouts | 60 s |
| Diffusion (DP) | `force_dp_v1`, epoch 140 | `force_v1`: 204 demos | 150 epochs | raw wrench, 2-step history | execute 2 of 16 steps, no ensembling | 11/20 (55%) | 26.38 | 24.71 | 8 force aborts, 1 timeout | 30 s |
| MLP | `force_mlp_v3`, epoch 34 | `force_v3`: 1067 episodes | 70k gradient steps (37 epochs) | smoothed wrench, 4-step history | temporal ensembling | 10/20 (50%) | 27.48 | 14.15 | timeouts | 60 s |

**Specs and reasoning.**

- **Recording:** all force data is recorded at 200 Hz and downsampled with stride 10, giving a 20 Hz policy.
- **`force_v3` contents (1067 episodes):**
  - 567 clean demonstrations (seeds 20000 and 21000);
  - 300 runs with injected noise (DART-style; 0.075 mm / 0.075°);
  - 200 DAgger runs driven by `force_flow_v2`.

  The noise and DAgger runs carry the controller's labels at the states the policy actually visits.
- **Why each piece was added:**
  - Noise injection and DAgger target the compounding errors that sank v1.
  - Temporal ensembling smooths the switches between predicted action chunks.
  - Training uses a fixed budget of 70k gradient steps, because more epochs did not help.
  - v3 tried a smoothed wrench with a 4-step history to fight stalls. The ablation with the raw wrench and a 2-step history scored best, and those are now the `force_v4` defaults.
- **DP's best is still the v1 checkpoint**, run while testing how many predicted steps to execute (K = 2). It already uses the v4 inputs. With temporal ensembling, `force_dp_v3` scored 10/20 (45 s timeout).

### 2b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Reference (20) | Mean time (s) | Mean peak force (N) | Demo collection (clean runs) | Source |
|---|---|---|---|---|---|---|---|---|
| Classical (anisotropic) | 19/20 (95%) | X | X | 20/20 (100%)\* | 26.29 | 17.36 (max 30.17) | 567/620 (91%) | `results/eval/val_classical.csv`, `results/controller_comparison/`, `data/force_demos/run_*` |
| Flow matching | 12/20 (60%) | X | X | X | 27.92 | 16.23 | n/a | `force_flow_v3_rawwrench/selection_ens.json` |
| Diffusion (DP) | 11/20 (55%) | X | X | X | 26.38 | 24.71 (max 56.33) | n/a | `results/eval/val_dp_K2.csv` |
| MLP | 10/20 (50%) | X | X | X | 27.48 | 14.15 | n/a | `force_mlp_v3/selection_ens.json` |

\* From Cameron's controller comparison (anisotropic damping: 26.11 s mean solve time, 25.28 N max peak). That run used his own evaluation script, not our force task with its offset socket estimate. Running `force_reference` through `run_trials` is still X.

---

## 3. Alignment (Daniel's `AlignmentEnv`)

### 3a. Best policy runs

All rows are on `alignment_validation` (20 starts).

| Policy | Checkpoint | Training data | Training length | Validation success | Mean time (s) |
|---|---|---|---|---|---|
| Flow matching | `align_flow_v1`, epoch 465 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 20/20 (100%) | 5.10 |
| Diffusion (DP) | `align_dp_v1`, epoch 477 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 20/20 (100%) | 2.18 |
| MLP | `align_mlp_v1`, epoch 477 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 20/20 (100%) | 2.16 |

**Specs and reasoning.**

- **Data:** 500 clean demonstrations from Daniel's alignment controller (seed 30000; 450 train / 50 validation). Stride 10 gives a 20 Hz policy.
- **Policy inputs:** 2-step history of the tip pose relative to the offset socket estimate, the commanded pose in the tip frame, and tip velocity. There is no wrench input because the approach is in free space. No temporal ensembling.
- **Why a smaller budget:** 40k gradient steps (vs. 70k for force), because the motion is short and has no contact. Noise injection and DAgger were skipped because plain behavior cloning already reached 100%.
- **To check:** flow matching takes more than twice as long as DP and MLP.

### 3b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Mean time (s) | Final alignment / rotation error | Demo collection | Source |
|---|---|---|---|---|---|---|---|
| Classical (alignment controller) | X | X | X | ≈2.4† | X | 500/500 (100%) | `data/alignment_demos/run_*`, `align_v1` manifest |
| Flow matching | 20/20 (100%) | X | X | 5.10 | X | n/a | `align_flow_v1/selection.json` |
| Diffusion (DP) | 20/20 (100%) | X | X | 2.18 | X | n/a | `align_dp_v1/selection.json` |
| MLP | 20/20 (100%) | X | X | 2.16 | X | n/a | `align_mlp_v1/selection.json` |

† Average recorded demonstration length (238,569 steps over 500 episodes at 200 Hz). It is not a timed trial.

`results/eval/alignment_v1.csv` (DP only, ID and OOD) contains only the header row, so that run never finished.

---

## Still to produce (the X's)

**Base**

- Train DP and MLP, and decide between `base_v1` and `base_v2`.
- Run `base_validation` for all three policies and the classical controller.

**Force**

- Run `run_trials` on `force_in_distribution`, `force_out_of_distribution` and `force_reference` for the classical controller and all three v4 policies. The `force_v4` pipeline is already set up for this.
- Re-run selection at the same timeout for every policy. Flow and MLP were selected at 60 s and `force_dp_v3` at 45 s; the ablation scores 55% at 30 s.

**Alignment**

- Run `run_trials` on alignment ID/OOD for all three policies plus the classical controller (the first attempt is empty).
- Run the classical controller on `alignment_validation`.
- Report the final alignment and rotation errors.

**Cleanup**

- `results/eval/val_flow_K1.csv` actually evaluated the DP v1 checkpoint (see its `.json`) and has only 16 of 20 rows. Rename it or rerun it.
