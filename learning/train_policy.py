"""Train a behavior-cloning policy on a dataset built by build_dataset.py.

Runs anywhere PyTorch is installed (laptop CPU/MPS, or a GPU node on ORCD
Engaging; see learning/cluster/). It does not import Drake.

Example, from the repository root:
    python learning/train_policy.py --dataset_path data/datasets/force_v1 \
        --policy_type flow_matching --save_dir results/checkpoints/force_flow_v1

--obs_keys, --stride and --epochs default by the dataset's task (manifest.json):
    base   50 Hz recording, stride 5 (10 Hz policy), 300 epochs,
           obs tip_pose_in_socket + tip_velocity + contact_wrench
    force  200 Hz recording, stride 10 (20 Hz policy), as many epochs as give
           --target_steps (default 70k) gradient steps, obs tip_pose_in_estimate
           + command_in_tip + tip_velocity + contact_wrench (biased estimate
           only), obs_horizon 2
    alignment  200 Hz recording, stride 10 (20 Hz policy), --target_steps 40k,
           obs tip_pose_in_estimate + command_in_tip + tip_velocity

Writes to --save_dir:
    policy_best.pt        EMA weights with the lowest validation chunk error
    policy_last.pt        EMA weights after the final epoch
    candidates/epoch_*.pt the --keep_top_k checkpoints with the lowest
                          validation chunk error, for rollout-based selection
                          with evaluation/select_checkpoint.py (as Diffusion
                          Policy selects checkpoints by simulated task score)
    config.json           all arguments plus dataset facts (control_dt, dims)
    dataset_stats.json    normalization statistics (also stored in the .pt)
    train_log.csv         per-epoch training loss and periodic validation metrics
Each .pt file is self-contained for learning/policy_runtime.py.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learning.dataset import ACTION_DIM, Normalizer, load_dataset, make_windows
from learning.features import (
    FEATURES, TASK_OBS_KEYS, feature_dim, feature_min_scale, feature_names,
)

TASK_DEFAULTS = {
    # epochs, or target_steps: epochs = ceil(target_steps / batches per epoch),
    # so the training budget stays ~constant as the dataset grows.
    # obs_horizon: observation history in policy steps. (force_v3 ablation: a
    # 4-step history with the averaged wrench did no better than 2 steps.)
    "base": {"stride": 5, "epochs": 300, "obs_horizon": 2},
    "force": {"stride": 10, "target_steps": 70000, "obs_horizon": 2},
    "alignment": {"stride": 10, "target_steps": 40000, "obs_horizon": 2},
    "alignment_insertion": {"stride": 10, "target_steps": 70000, "obs_horizon": 2},
}
from learning.models import POLICY_TYPES, BCPolicy


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--save_dir", type=Path, required=True)
    p.add_argument("--policy_type", choices=POLICY_TYPES, default="flow_matching")
    p.add_argument("--obs_keys", nargs="+", default=None, choices=sorted(FEATURES),
                   help="Observation features (default: by the dataset's task).")
    p.add_argument("--stride", type=int, default=None,
                   help="Downsampling of the recording (default: base 5 -> 10 Hz "
                        "from 50 Hz; force 10 -> 20 Hz from 200 Hz).")
    p.add_argument("--obs_horizon", type=int, default=None,
                   help="Observation history in policy steps (default 2).")
    p.add_argument("--pred_horizon", type=int, default=16)
    p.add_argument("--action_horizon", type=int, default=8,
                   help="Steps executed before replanning (stored for deployment).")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=None,
                   help="Default: base 300; force from --target_steps.")
    p.add_argument("--target_steps", type=int, default=None,
                   help="Gradient-step budget used when --epochs is not given "
                        "(default: force 70000).")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--down_dims", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--mlp_hidden", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--flow_steps", type=int, default=10)
    p.add_argument("--diffusion_train_steps", type=int, default=100)
    p.add_argument("--diffusion_inference_steps", type=int, default=16)
    p.add_argument("--val_every", type=int, default=None,
                   help="Epochs between validations (default: ~15 per run).")
    p.add_argument("--keep_top_k", type=int, default=5,
                   help="Candidate checkpoints kept for rollout selection (0: none).")
    p.add_argument("--val_samples", type=int, default=1024,
                   help="Validation windows used for the sampled-chunk error.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    p.add_argument("--wandb_project", default=None,
                   help="Log to Weights & Biases if set (requires wandb).")
    args = p.parse_args(argv)
    if not 1 <= args.action_horizon <= args.pred_horizon:
        p.error("action_horizon must be between 1 and pred_horizon")
    return args


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_policy(config):
    return BCPolicy(
        config["policy_type"], config["obs_dim"], config["action_dim"],
        config["obs_horizon"], config["pred_horizon"],
        down_dims=config["down_dims"], mlp_hidden=config["mlp_hidden"],
        flow_steps=config["flow_steps"],
        diffusion_train_steps=config["diffusion_train_steps"],
        diffusion_inference_steps=config["diffusion_inference_steps"],
    )


@torch.no_grad()
def validate(policy, normalizer, nobs_val, act_val, config, device, seed):
    """Denoising/regression loss plus the error of sampled chunks in SI units."""
    policy.eval()
    # Fixed noise for comparable validation, without disturbing training's RNG.
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        return _validate(policy, normalizer, nobs_val, act_val, config, device, seed)


def _validate(policy, normalizer, nobs_val, act_val, config, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    nobs = torch.as_tensor(nobs_val, dtype=torch.float32, device=device)
    nact = torch.as_tensor(normalizer.normalize(act_val, "action"),
                           dtype=torch.float32, device=device)
    losses = []
    for start in range(0, len(nobs), 512):
        losses.append(policy.compute_loss(nobs[start:start + 512],
                                          nact[start:start + 512]).item())
    samples = []
    for start in range(0, len(nobs), 512):
        samples.append(policy.sample(nobs[start:start + 512], generator).cpu().numpy())
    pred = normalizer.unnormalize(np.concatenate(samples), "action")
    K = config["action_horizon"]
    translation_error = np.linalg.norm(pred[:, :K, :3] - act_val[:, :K, :3], axis=-1)
    rot_error = np.linalg.norm(pred[:, :K, 3:] - act_val[:, :K, 3:], axis=-1)
    return {
        "val_loss": float(np.mean(losses)),
        "val_translation_error_mm": float(translation_error.mean() * 1000.0),
        "val_translation_error_max_mm": float(translation_error.max() * 1000.0),
        "val_rot6d_error": float(rot_error.mean()),
    }


def save_checkpoint(path, ema_policy, normalizer, config, epoch, metrics):
    torch.save({
        "model_state": ema_policy.state_dict(),
        "normalizer": normalizer.to_dict(),
        "config": config,
        "epoch": epoch,
        "metrics": metrics,
    }, path)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if args.device else default_device()
    args.save_dir.mkdir(parents=True, exist_ok=True)

    arrays, manifest = load_dataset(args.dataset_path)
    task = manifest.get("task", "base")
    if task not in TASK_DEFAULTS and (args.obs_keys is None or args.stride is None):
        raise SystemExit(f"Unknown task {task!r}: pass --obs_keys and --stride explicitly.")
    defaults = TASK_DEFAULTS.get(task, {})
    if args.obs_keys is None:
        args.obs_keys = list(TASK_OBS_KEYS[task])
    if args.stride is None:
        args.stride = defaults["stride"]
    if args.obs_horizon is None:
        args.obs_horizon = defaults.get("obs_horizon", 2)
    if args.target_steps is None:
        args.target_steps = defaults.get("target_steps")
    window_kwargs = dict(obs_keys=tuple(args.obs_keys), obs_horizon=args.obs_horizon,
                         pred_horizon=args.pred_horizon, stride=args.stride)
    obs_tr, act_tr = make_windows(arrays, split="train", **window_kwargs)
    try:
        obs_va, act_va = make_windows(arrays, split="val", **window_kwargs)
    except RuntimeError:
        print("No validation episodes; validating on training windows.")
        obs_va, act_va = obs_tr, act_tr
    batches_per_epoch = max(1, len(obs_tr) // args.batch_size)
    if args.epochs is None:
        args.epochs = (math.ceil(args.target_steps / batches_per_epoch)
                       if args.target_steps else defaults.get("epochs", 300))
    if args.val_every is None:
        args.val_every = max(1, args.epochs // 15)
    rng = np.random.default_rng(args.seed)
    if len(obs_va) > args.val_samples:
        keep = rng.choice(len(obs_va), args.val_samples, replace=False)
        obs_va, act_va = obs_va[keep], act_va[keep]

    normalizer = Normalizer.fit(obs_tr, act_tr,
                                obs_min_scale=feature_min_scale(args.obs_keys))
    control_dt = manifest.get("control_dt", 0.02)
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "obs_keys": list(args.obs_keys),
        "obs_feature_names": feature_names(args.obs_keys),
        "obs_dim": feature_dim(args.obs_keys),
        "action_dim": ACTION_DIM,
        "action_representation": "G_t X_cmd,t+j as [p(3), R[:,0](3), R[:,1](3)]",
        "task": task,
        "task_config": manifest.get("task_config"),
        "control_dt": control_dt,
        "policy_dt": control_dt * args.stride,
        "num_train_windows": int(len(obs_tr)),
        "num_val_windows": int(len(obs_va)),
        "dataset_manifest": {k: manifest.get(k) for k in
                             ("num_episodes", "num_steps", "num_val_episodes",
                              "split_seed", "schema_version", "seeds",
                              "controller", "contact_method")},
    }
    (args.save_dir / "config.json").write_text(json.dumps(config, indent=2))
    (args.save_dir / "dataset_stats.json").write_text(
        json.dumps(normalizer.to_dict(), indent=2))

    nobs_tr = torch.as_tensor(normalizer.normalize(obs_tr, "obs"), dtype=torch.float32)
    nact_tr = torch.as_tensor(normalizer.normalize(act_tr, "action"), dtype=torch.float32)
    nobs_va = normalizer.normalize(obs_va, "obs")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(nobs_tr, nact_tr), batch_size=args.batch_size,
        shuffle=True, drop_last=len(nobs_tr) > args.batch_size,
        generator=torch.Generator().manual_seed(args.seed),
    )

    policy = build_policy(config).to(device)
    ema = AveragedModel(policy, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay),
                        use_buffers=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loader))

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    num_params = sum(p.numel() for p in policy.parameters())
    print(f"task={task} obs={','.join(args.obs_keys)} stride={args.stride} "
          f"obs_horizon={args.obs_horizon} epochs={args.epochs}", flush=True)
    print(f"device={device} policy={args.policy_type} params={num_params / 1e6:.2f}M "
          f"train_windows={len(obs_tr)} val_windows={len(obs_va)} "
          f"policy_dt={config['policy_dt']:.3f}s")

    wandb_run = None
    if args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, config=config,
                               dir=str(args.save_dir))

    log_path = args.save_dir / "train_log.csv"
    fieldnames = ["epoch", "train_loss", "lr", "seconds", "val_loss",
                  "val_translation_error_mm", "val_translation_error_max_mm",
                  "val_rot6d_error"]
    best = math.inf
    candidates = []  # (chunk error, epoch, path), best first
    candidate_dir = args.save_dir / "candidates"
    if args.keep_top_k > 0:
        candidate_dir.mkdir(exist_ok=True)
        for stale in candidate_dir.glob("epoch_*.pt"):
            stale.unlink()
    start_time = time.time()
    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            policy.train()
            losses = []
            for nobs, nact in loader:
                nobs, nact = nobs.to(device), nact.to(device)
                loss = policy.compute_loss(nobs, nact)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                ema.update_parameters(policy)
                losses.append(loss.item())
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "lr": scheduler.get_last_lr()[0],
                   "seconds": round(time.time() - start_time, 1)}
            if epoch % args.val_every == 0 or epoch == args.epochs:
                metrics = validate(ema.module, normalizer, nobs_va, act_va,
                                   config, device, args.seed)
                row.update(metrics)
                error = metrics["val_translation_error_mm"]
                if error < best:
                    best = error
                    save_checkpoint(args.save_dir / "policy_best.pt", ema.module,
                                    normalizer, config, epoch, metrics)
                if args.keep_top_k > 0 and (len(candidates) < args.keep_top_k
                                            or error < candidates[-1][0]):
                    path = candidate_dir / f"epoch_{epoch:04d}.pt"
                    save_checkpoint(path, ema.module, normalizer, config, epoch, metrics)
                    candidates.append((error, epoch, path))
                    candidates.sort(key=lambda c: (c[0], c[1]))
                    while len(candidates) > args.keep_top_k:
                        candidates.pop()[2].unlink()
                print(f"epoch {epoch}: loss={row['train_loss']:.5f} "
                      f"val_loss={metrics['val_loss']:.5f} "
                      f"chunk_err={metrics['val_translation_error_mm']:.4f} mm "
                      f"(best {best:.4f})", flush=True)
            writer.writerow(row)
            log_file.flush()
            if wandb_run is not None:
                wandb_run.log(row)
    save_checkpoint(args.save_dir / "policy_last.pt", ema.module, normalizer,
                    config, args.epochs, row)
    if wandb_run is not None:
        wandb_run.finish()
    print(f"Done. Best validation chunk error {best:.4f} mm; "
          f"checkpoints in {args.save_dir}")


if __name__ == "__main__":
    main()
