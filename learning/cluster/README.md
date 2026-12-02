# Training on MIT ORCD Engaging

Training needs only PyTorch, so Engaging gets the `train` dependency group,
not Drake. Collect demonstrations and run evaluations on your laptop.

## One-time setup

1. Fill in the `TODO` values in `config.sh`: your username, your scratch directory, and
   (in `train_bc.slurm`) a GPU partition you can use. To find them on a login node:
   `ls -d /orcd/scratch/*/*/$USER /orcd/scratch/$USER 2>/dev/null` and
   `sinfo -o "%P %G %l" | grep -i gpu`. Check ORCD's documentation for which partitions
   your account can use.
2. On Engaging, clone the repository into scratch, then set up the environment:

   ```bash
   cd <scratch directory>
   git clone <repository URL> 6.4212-Project
   cd 6.4212-Project
   bash learning/cluster/setup_engaging.sh
   ```

   This installs uv if needed, a Python 3.13 environment in `.venv`, and
   `torch`/`diffusers`/`numpy` (`uv sync --only-group train`). uv's caches and
   Pythons go in scratch so they don't fill your home quota.

## Each training round

From your laptop, at the repository root:

```bash
# 1. Build the dataset locally (see learning/README.md), then copy it up.
bash learning/cluster/sync.sh push-data data/datasets/force_v1
```

On Engaging, in the checkout (`git pull` first if the code changed):

```bash
sbatch --export=ALL,DATASET_NAME=force_v1,POLICY_TYPE=flow_matching,RUN_NAME=force_flow_v1 learning/cluster/train_bc.slurm
sbatch --export=ALL,DATASET_NAME=force_v1,POLICY_TYPE=mlp,RUN_NAME=force_mlp_v1 learning/cluster/train_bc.slurm
sbatch --export=ALL,DATASET_NAME=force_v1,POLICY_TYPE=diffusion,RUN_NAME=force_dp_v1 learning/cluster/train_bc.slurm
squeue -u $USER          # monitor; logs go to the #SBATCH -o path
```

The policy rate, epochs and observation features default by the dataset's task
(force and alignment: 20 Hz; force 70k gradient steps, alignment 40k). For
alignment, use e.g. `DATASET_NAME=align_v1,RUN_NAME=align_flow_v1`. The script also reads `DATASET` (full path),
`STRIDE`, `EPOCHS`, `OBS_HORIZON`, `PRED_HORIZON`, `ACTION_HORIZON`,
`BATCH_SIZE`, `KEEP_TOP_K` (default 3), `SEED`, and `EXTRA_ARGS` (passed
straight to `train_policy.py`, e.g. `EXTRA_ARGS="--down_dims 128 256 512"`).

Back on your laptop:

```bash
bash learning/cluster/sync.sh list-runs
bash learning/cluster/sync.sh pull-run force_flow_v1   # -> results/checkpoints/force_flow_v1/
```

Each run directory includes `candidates/` with up to `KEEP_TOP_K` extra
checkpoints (about 260 MB each with the default U-Net). Then choose a
checkpoint with `evaluation/select_checkpoint.py` and evaluate in Drake with
`evaluation/run_trials.py` (see `evaluation/README.md`). Both run on your
laptop: Engaging's glibc (2.28) is older than Drake's Linux wheels require
(2.34).

The state-based policy is small: a few hundred epochs on about 200 demonstrations
also train on a laptop CPU or Apple GPU (`--device mps`). Engaging is mainly useful for
running many configurations in parallel and for the image-based extension.

## Simulation jobs on Engaging (selection, evaluation, DAgger collection)

Drake's Linux wheels need glibc 2.34, and Engaging has 2.28. Simulation jobs
therefore run inside an Apptainer image (Debian 12, `drake_sim.def`), with the
project installed by uv from the same `uv.lock` into `.venv-sim`. The Drake
physics runs on CPU workers (one process each). The policy runs on one L40S,
shared by the workers.

One-time setup, on a login node in the checkout, after `setup_engaging.sh`:

```bash
bash learning/cluster/setup_sim_engaging.sh
```

It builds the image (a few minutes), installs the environment, and prints
`pydrake OK; force task env built; ...`. If it reports that Apptainer is
missing, check `module avail apptainer`.

If the image build stops with `mksquashfs ... FATAL ERROR: Failed to create
thread`, the login node's per-user thread limit was hit while packing the
image. The script limits mksquashfs to 4 threads (`SQUASH_PROCS=2 bash ...`
for fewer) and otherwise falls back to an unpacked sandbox directory
(`containers/drake_sim_sandbox`), which the jobs use automatically. To start
over, delete `containers/drake_sim.sif` and `containers/drake_sim_sandbox`.

All three jobs take their settings as environment variables. Pass them with
`env VAR=... sbatch ...`, which also works for values containing spaces.
`TIMEOUT` overrides the episode time limit, in seconds; it is for
diagnostics only.

```bash
# Checkpoint selection -> selection_<TAG>.json/.csv and policy_selected_<TAG>.pt in the run directory
env RUN_NAME=force_flow_v4 ENSEMBLE=1 TAG=ens sbatch learning/cluster/select_checkpoint.slurm

# Paired evaluation + analysis -> $ENGAGING_SCRATCH/bc_eval/<OUT_NAME>*
env TASK=force OUT_NAME=force_v4 ENSEMBLE=1 \
    TRIALS="force_in_distribution force_out_of_distribution force_reference" \
    POLICIES="flow=force_flow_v4/policy_selected_ens.pt dp=force_dp_v4/policy_selected_ens.pt" \
    sbatch learning/cluster/run_trials.slurm

# DAgger (or plain) collection -> $ENGAGING_SCRATCH/bc_demos/<task>_demos/run_*
env TASK=force EPISODES=200 SEED=24000 ENSEMBLE=1 \
    DAGGER_POLICY=force_flow_v3/policy_selected_ens.pt sbatch learning/cluster/collect_demos.slurm
```

Policy paths are relative to `$ENGAGING_RUNS` (`bc_runs/`). Back on the laptop:

```bash
bash learning/cluster/sync.sh pull-run force_flow_v4     # run dir, incl. selection files
bash learning/cluster/sync.sh pull-eval force_v4         # CSV, JSON, analysis, plots -> results/eval/
bash learning/cluster/sync.sh pull-demos force           # Engaging-collected runs -> data/force_demos/
```
