# Evaluation results: behavior cloning vs. classical controllers

Status snapshot as of 2026-12-03.

- Every comparison table (1b, 2b, 3b) comes from `run_trials`. The classical controller and the learned policies run on the same starts, using each task's default timeout: 30 s for base and force, 15 s for alignment.
- The "best policy runs" tables (1a, 2a, 3a) come from rollout-based checkpoint selection on the 20-start validation set of each task, at the same default timeouts.

**Legend**

- **X**: result not produced yet.
- **n/a**: metric doesn't apply.
- **Success** is successes/trials.
- **Mean time** averages successful trials only.
- **Mean peak force** is the per-trial peak insertion force, averaged over all trials.
- **McNemar p**: an exact paired test of each policy's successes against the classical controller's on the same starts. A small value means the success rates differ.

**Trial sets**

| Task | Validation | In-distribution (ID) | Out-of-distribution (OOD) | Reference |
|---|---|---|---|---|
| Base | `base_validation`: 20 trials, seed 3000 | `base_in_distribution`: 50 trials, seed 1000 | `base_out_of_distribution`: 50 trials, seed 2000 | — |
| Force | `force_validation`: 20 trials, seed 7000 | `force_in_distribution`: 50 trials, seed 5000 | `force_out_of_distribution`: 50 trials, seed 6000 (2.5–3.25 mm, 5–7°) | `force_reference`: 20 trials, seed 9100 (Cameron's starts) |
| Alignment | `alignment_validation`: 20 trials, seed 7200 | `alignment_in_distribution`: 50 trials, seed 5100 | `alignment_out_of_distribution`: 50 trials, seed 6100 (10–20 mm, 10–15°) | — |

---

## 1. Base case: direct insertion (current 40 mm socket)

### 1a. Best policy runs

| Policy | Checkpoint | Training data | Training length | Train time (L40S) | Validation (20) | ID (50) | OOD (50) | Mean time ID / OOD (s) |
|---|---|---|---|---|---|---|---|---|
| Flow matching | `base_flow_v2`, epoch 532 | `base_v2`: 200 demos | 48k gradient steps (579 epochs) | 21 min | 20/20 (100%) | 44/50 (88%) | 44/50 (88%) | 11.33 / 12.44 |
| Diffusion (DP) | `base_dp_v2`, epoch 570 | `base_v2`: 200 demos | 48k gradient steps (579 epochs) | 21 min | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 11.28 / 12.42 |
| MLP | `base_mlp_v2`, epoch 532 | `base_v2`: 200 demos | 48k gradient steps (579 epochs) | 1.2 min | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 11.70 / 12.69 |
| *Flow matching, small U-Net (ablation)* | `base_flow_v2_small`, epoch 532 | `base_v2`: 200 demos | 48k gradient steps (579 epochs) | 11 min | 17/20 (85%) | 44/50 (88%) | 43/50 (86%) | 11.84 / 12.42 |

**Specs and reasoning.**

- **Data:** 200 clean demonstrations from the centered classical expert on the current socket (40 mm deep, entrance at z = 40 mm). They were recorded at 50 Hz and downsampled with stride 5, giving a 10 Hz policy.
- **Policy:** 2-step observation history; predicts 16 steps and executes 8. Inputs are the tip pose in the socket frame, tip velocity and the contact wrench.
- **Training budget:** a fixed 48k gradient steps, the same as the old `flow_v1_1000` run that reached 94–98%. This replaced 1000 epochs and cut flow matching and diffusion training from about 38 minutes to 21.
- **Small U-Net ablation:** a half-width network (128/256/512 channels) trained in 11 minutes but lost a few more trials.
- **Failures:** every policy failure was a timeout.
- **Superseded runs:**
  - Policies trained on `base_v1` (`flow_v1`, `flow_v1_1000`, `base_dp_v1`, `base_mlp_v1`) were trained on the old 20 mm socket. They descend 15 mm and stop, so on the current geometry they score 0%.
  - The earlier 47/50 and 49/50 `flow_v1_1000` results were measured on the old geometry.

### 1b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Mean time ID / OOD (s) | McNemar p, ID / OOD | Demo collection |
|---|---|---|---|---|---|---|
| Classical (centered expert) | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 11.53 / 12.66 | — | 200/200 (100%) |
| Flow matching | 20/20 (100%) | 44/50 (88%) | 44/50 (88%) | 11.33 / 12.44 | 0.031 / 0.031 | n/a |
| Diffusion (DP) | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 11.28 / 12.42 | 1.0 / 1.0 | n/a |
| MLP | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 11.70 / 12.69 | 1.0 / 1.0 | n/a |
| *Flow matching, small U-Net* | 17/20 (85%) | 44/50 (88%) | 43/50 (86%) | 11.84 / 12.42 | 0.031 / 0.016 | n/a |

Sources: `results/eval/base_v2_{val,id,ood}.csv` and the matching `_analysis.json` files; demonstrations from `data/base_demos/run_*` (seed 0).

**What this shows**

- **DP and MLP** match the classical expert on every set. DP is about 0.25 s faster (paired permutation test, p < 0.001) and MLP about 0.2 s slower.
- **Flow matching** times out on 6 of 50 starts in both the ID and OOD sets. It still passed all 20 validation starts, so selection on 20 starts didn't catch this.
- **Contact force** is negligible for every method: mean peak force under 0.7 N, with one flow-matching validation trial at 13 N. It is left out of these tables.

---

## 2. Force control: contact insertion (Cameron's `ContactInsertionController`, anisotropic damping)

### 2a. Best policy runs

All rows are on `force_validation` (20 starts), using v4 policies.

| Policy | Checkpoint | Training data | Training length | Train time (L40S) | Validation success | Mean time (s) | Mean peak force (N) | Failure modes |
|---|---|---|---|---|---|---|---|---|
| Flow matching | `force_flow_v4`, epoch 31 | `force_v4`: 1267 episodes | 70k gradient steps (31 epochs) | 31 min | 14/20 (70%) | 26.89 | 12.13 | timeouts |
| Diffusion (DP) | `force_dp_v4`, epoch 31 | `force_v4`: 1267 episodes | 70k gradient steps (31 epochs) | 31 min | 15/20 (75%) | 26.72 | 18.39 | timeouts |
| MLP | `force_mlp_v4`, epoch 30 | `force_v4`: 1267 episodes | 70k gradient steps (31 epochs) | 1.7 min | 8/20 (40%) | 27.01 | 16.89 | timeouts |

All three use the raw contact wrench, a 2-step history and temporal ensembling. Running them through `run_trials` on the same validation starts gave identical counts (14, 15 and 8).

**Specs and reasoning.**

- **Recording:** all force data is recorded at 200 Hz and downsampled with stride 10, giving a 20 Hz policy.
- **`force_v4` contents (1267 episodes):**
  - 567 clean demonstrations (seeds 20000 and 21000);
  - 300 runs with injected noise (DART-style; 0.075 mm / 0.075°);
  - 400 DAgger runs: 200 driven by `force_flow_v2` (seed 23000) and 200 by the v3 raw-wrench ablation with ensembling (seed 24000).

  All 700 noise and DAgger episodes carry the controller's labels at the states actually visited, and the 253 failed ones are kept.
- **Inputs:** v4 adopts the raw wrench and 2-step history from the v3 ablation, which had beaten v3's smoothed wrench with a 4-step history.
- **Result:** flow matching and DP improved by 2–3 trials over v3. MLP dropped from 10/20 (v3, selected with a 60 s timeout) to 8/20.

**Force iterations on `force_validation` (20 starts)**

| Version | Data | Flow matching | DP | MLP | Notes |
|---|---|---|---|---|---|
| v1 | `force_v1`: 204 clean demos | 8/20 (10/20 executing 4 steps, 6/20 executing 1) | 10/20 (11/20 executing 2 steps) | not trained | no ensembling, 150 epochs |
| v2 | `force_v2`: 867 (adds noise injection) | 7/20 | not selected | not selected | ensembling, 70k steps |
| v3 | `force_v3`: 1067 (adds DAgger) | 10/20 | 10/20 (45 s timeout) | 10/20 (60 s timeout) | smoothed wrench, 4-step history |
| v3 ablation | `force_v3` | 12/20 (60 s timeout; 11/20 at 30 s) | — | — | raw wrench, 2-step history |
| **v4** | `force_v4`: 1267 (adds a second DAgger round) | **14/20** | **15/20** | 8/20 | raw wrench, 2-step history, 30 s |

### 2b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Reference (20) | Mean time ID (s) | Mean peak force ID (N) | McNemar p, ID / OOD / ref | Demo collection (clean runs) |
|---|---|---|---|---|---|---|---|---|
| Classical (anisotropic) | 19/20 (95%) | 43/50 (86%) | 33/50 (66%) | 19/20 (95%) | 26.29 | 20.15 | — | 567/620 (91%) |
| Flow matching | 14/20 (70%) | 28/50 (56%) | 1/50 (2%) | 15/20 (75%) | 27.33 | 16.49 | 0.003 / < 1e-9 / 0.22 | n/a |
| Diffusion (DP) | 15/20 (75%) | 29/50 (58%) | 1/50 (2%) | 13/20 (65%) | 26.90 | 18.43 | 0.003 / < 1e-9 / 0.031 | n/a |
| MLP | 8/20 (40%) | 28/50 (56%) | 0/50 (0%) | 14/20 (70%) | 27.08 | 15.58 | < 0.001 / < 1e-9 / 0.063 | n/a |

Sources: `results/eval/force_v4_{val,id,ood,ref}.csv` and the matching `_analysis.json` files; demonstrations from `data/force_demos/run_*`.

Cameron's controller comparison (`results/controller_comparison/`) recorded 20/20 on the reference starts. That run used his own script. Ours gives the controller the same offset socket estimate as the policies.

**What this shows**

- **In distribution:** the policies trail the classical controller by about 30 points (56–58% vs 86%; McNemar p ≈ 0.003). On the reference starts, flow matching (15/20) is not significantly different from it.
- **Out of distribution:** all three policies collapse to 0–2%, while the classical controller still reaches 66%. These starts have larger offsets and tilts than anything in training (training covers 0.75–2.5 mm and 1–5°; OOD is 2.5–3.25 mm and 5–7°). Failures are timeouts (stalls) plus force aborts.
- **Speed and force:** policies take 0.6–1.2 s longer on successful trials (p < 0.002). Flow matching and MLP press 3.7–4.6 N less hard at peak (p < 0.05), while DP's difference (−1.7 N) is not significant.

---

## 3. Alignment (Daniel's `AlignmentEnv`)

### 3a. Best policy runs

All rows are on `alignment_validation` (20 starts).

| Policy | Checkpoint | Training data | Training length | Train time (L40S) | Validation success | Mean time (s) |
|---|---|---|---|---|---|---|
| Flow matching | `align_flow_v1`, epoch 465 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 17 min | 20/20 (100%) | 5.10 |
| Diffusion (DP) | `align_dp_v1`, epoch 477 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 17 min | 20/20 (100%) | 2.18 |
| MLP | `align_mlp_v1`, epoch 477 | `align_v1`: 500 demos | 40k gradient steps (477 epochs) | 1 min | 20/20 (100%) | 2.16 |

**Specs and reasoning.**

- **Data:** 500 clean demonstrations from Daniel's alignment controller (seed 30000; 450 train / 50 validation). Stride 10 gives a 20 Hz policy.
- **Policy inputs:** 2-step history of the tip pose relative to the offset socket estimate, the commanded pose in the tip frame, and tip velocity. There is no wrench input because the approach is in free space. No temporal ensembling.
- **Why a smaller budget:** 40k gradient steps (vs. 70k for force), because the motion is short and has no contact. Noise injection and DAgger were skipped because plain behavior cloning already reached 100%.

### 3b. Comparison with the classical controller

| Controller | Validation (20) | ID (50) | OOD (50) | Mean time ID / OOD (s) | Final alignment error ID / OOD (mm) | Final rotation error ID / OOD (°) | McNemar p, OOD | Demo collection |
|---|---|---|---|---|---|---|---|---|
| Classical (alignment controller) | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 2.24 / 1.68 | 0.024 / 0.024 | 0.124 / 0.124 | — | 500/500 (100%) |
| Flow matching | 19/20 (95%) | 50/50 (100%) | 43/50 (86%) | 5.46 / 6.79 | 0.027 / 0.030 | 0.118 / 0.143 | 0.016 | n/a |
| Diffusion (DP) | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 2.20 / 4.69 | 0.024 / 0.037 | 0.123 / 0.150 | 1.0 | n/a |
| MLP | 20/20 (100%) | 50/50 (100%) | 50/50 (100%) | 2.23 / 2.51 | 0.019 / 0.027 | 0.017 / 0.042 | 1.0 | n/a |

Sources: `results/eval/alignment_v1_{val,id,ood}.csv` and the matching `_analysis.json` files. Errors are averaged over successful trials. ID McNemar p is 1.0 for all three policies.

**What this shows**

- **In distribution:** all three policies match the classical controller's success rate. DP and MLP also match its time and accuracy. MLP ends with a smaller rotation error than the controller itself.
- **Out of distribution:** the starts are closer but more tilted (10–15°).
  - Flow matching times out on 7 of 50 starts.
  - DP succeeds everywhere but takes almost three times as long as the classical controller (4.7 s vs 1.7 s).
  - MLP stays close to the controller (2.5 s).
- **Flow matching** is about 3 s slower than the classical controller in every set (p < 0.001).

---

## Status

No X's remain. Every table is filled from `run_trials` and selection results at the default timeouts.

**Still open (improvements, not missing results)**

- **Force, out-of-distribution:** policies reach 0–2% where the classical controller reaches 66%. Options:
  - widen the training start distribution (offsets up to about 3.25 mm, tilts up to about 7°) and collect matching DAgger data; or
  - add a compliance layer under the policy.
- **Force, in-distribution:** a 30-point gap to the classical controller, mostly stalls that end in timeouts.
- **Base, flow matching:** 6 timeouts per 50 starts while DP and MLP are perfect. Possibly more validation starts or ensembling would help.
- **Alignment, flow matching:** slow, with 7 OOD timeouts.

**Housekeeping**

- **Superseded results in `results/eval/`:**
  - `flow_v1*.csv` was measured on the old socket;
  - `val_classical.csv` and the `val_*_K*.csv` files are earlier force experiments, now in the iteration table;
  - `alignment_v1.csv` is the empty first attempt.
- **Fixed:** `val_flow_K1` was re-run with the correct flow-matching checkpoint (6/20).
