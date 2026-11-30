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
bash learning/cluster/sync.sh push-data data/datasets/base_v1
```

On Engaging, in the checkout (`git pull` first if the code changed):

```bash
sbatch learning/cluster/train_bc.slurm                                    # flow matching
sbatch --export=ALL,POLICY_TYPE=mlp,RUN_NAME=mlp_v1 learning/cluster/train_bc.slurm
sbatch --export=ALL,POLICY_TYPE=diffusion,RUN_NAME=dp_v1 learning/cluster/train_bc.slurm
squeue -u $USER          # monitor; logs are in logs/train_<jobid>.out
```

The script reads these environment variables: `DATASET`, `POLICY_TYPE`, `RUN_NAME`, `STRIDE`,
`OBS_HORIZON`, `PRED_HORIZON`, `ACTION_HORIZON`, `BATCH_SIZE`, `EPOCHS`, `SEED`, and
`EXTRA_ARGS` (passed straight to `train_policy.py`, e.g.
`EXTRA_ARGS="--down_dims 128 256 512"`).

Back on your laptop:

```bash
bash learning/cluster/sync.sh pull-run mlp_v1     # -> results/checkpoints/mlp_v1/
```

Each run directory includes `candidates/`, up to 5 extra checkpoints (about
250 MB each with the default U-Net). Then choose a checkpoint with
`evaluation/select_checkpoint.py` and evaluate in Drake with
`evaluation/run_trials.py` (see `evaluation/README.md`). Selection runs on your
laptop because it needs Drake.

The state-based policy is small: a few hundred epochs on about 200 demonstrations
also train on a laptop CPU or Apple GPU (`--device mps`). Engaging is mainly useful for
running many configurations in parallel and for the image-based extension.
