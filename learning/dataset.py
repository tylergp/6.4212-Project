"""Action-chunk training windows (numpy only; no Drake, no torch).

Timing convention (see docs/interfaces.md). The recording runs at control_dt
(50 Hz). Row k holds the measurement at time k*dt and the commanded pose
command_pose[k] applied during [k*dt, (k+1)*dt]. With stride s the policy runs
at s*dt, and coarse step i uses
    observation  o_i  = features at fine index i*s
    measured     G_i  = tip_pose at fine index i*s
    action       a_i  = command_pose at fine index (i+1)*s - 1,
the target the expert reached for by the end of the coarse step. A window at
coarse step i contains
    obs     o_{i-Ho+1}, ..., o_i                  (Ho = obs_horizon)
    actions G_i^-1 a_i, ..., G_i^-1 a_{i+H-1}     (H = pred_horizon)
with every target expressed relative to the single measured frame G_i and
encoded as [translation, first two rotation columns]. Windows are padded by
repeating the first observation and the last command of the episode.
"""

import json
from pathlib import Path

import numpy as np

from learning.features import DEFAULT_OBS_KEYS, compute_features
from learning.pose_utils import pose_to_vec9, relative

ACTION_DIM = 9


# Normalization floors for the 9-number action [p (3), R[:,0] (3), R[:,1] (3)]:
# 0.1 mm of translation and 1e-3 per rotation-matrix entry. Sampling noise of
# 0.01 in normalized units then costs at most ~1 micrometer on a dimension the
# demonstrations never move (e.g. lateral motion in the centered base case).
ACTION_MIN_SCALE = np.array([1e-4] * 3 + [1e-3] * 6)


class Normalizer:
    """Per-dimension affine map of the training range onto [-1, 1].

    scale = max((max - min) / 2, min_scale), center = (max + min) / 2, and
    normalized = (x - center) / scale. min_scale is a per-dimension floor in
    physical units (FEATURE_MIN_SCALE in features.py, ACTION_MIN_SCALE here).
    Dimensions whose training range is narrower than the floor map into a
    sub-interval of [-1, 1] rather than being stretched to fill it, which is
    what Diffusion Policy's LinearNormalizer does with its range_eps, but with
    floors chosen per physical quantity instead of one global epsilon.
    """

    def __init__(self, stats):
        self.stats = {}
        for key, value in stats.items():
            lo = np.asarray(value["min"], dtype=float)
            hi = np.asarray(value["max"], dtype=float)
            floor = np.broadcast_to(
                np.asarray(value.get("min_scale", 0.0), dtype=float), lo.shape).copy()
            self.stats[key] = {"min": lo, "max": hi, "min_scale": floor}

    @classmethod
    def fit(cls, obs, actions, obs_min_scale=0.0, action_min_scale=ACTION_MIN_SCALE):
        """obs (..., D_obs), actions (..., D_act): statistics over all leading axes."""
        def mm(x, floor):
            x = np.asarray(x, dtype=float).reshape(-1, np.shape(x)[-1])
            return {"min": x.min(axis=0), "max": x.max(axis=0), "min_scale": floor}
        return cls({"obs": mm(obs, obs_min_scale),
                    "action": mm(actions, action_min_scale)})

    def center_scale(self, key):
        s = self.stats[key]
        center = (s["max"] + s["min"]) / 2.0
        scale = np.maximum((s["max"] - s["min"]) / 2.0, s["min_scale"])
        # Guard against a zero floor on a constant dimension.
        return center, np.where(scale > 0.0, scale, 1.0)

    def normalize(self, x, key):
        center, scale = self.center_scale(key)
        return (np.asarray(x, dtype=float) - center) / scale

    def unnormalize(self, x, key):
        center, scale = self.center_scale(key)
        return np.asarray(x, dtype=float) * scale + center

    def to_dict(self):
        return {k: {name: v[name].tolist() for name in ("min", "max", "min_scale")}
                for k, v in self.stats.items()}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        legacy_floor = d.pop("min_scale", None)  # checkpoints before per-dim floors
        stats = {}
        for key, value in d.items():
            value = dict(value)
            if "min_scale" not in value and legacy_floor is not None:
                value["min_scale"] = legacy_floor
            stats[key] = value
        return cls(stats)


def load_dataset(path):
    """Load dataset.npz (a file or the directory containing it) as a dict.

    Per-episode poses (socket_pose_episode, socket_estimate_pose_episode) are
    expanded to per-step arrays. Older datasets without a socket estimate or
    previous command get socket_estimate_pose = socket_pose and
    previous_command_pose derived from command_pose.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "dataset.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    lengths = np.diff(np.concatenate([[0], arrays["episode_ends"]]))
    for key in ("socket_pose", "socket_estimate_pose"):
        episode_key = f"{key}_episode"
        if episode_key in arrays:
            arrays[key] = np.repeat(arrays.pop(episode_key), lengths, axis=0)
    if "socket_estimate_pose" not in arrays:
        arrays["socket_estimate_pose"] = arrays["socket_pose"]
    if "previous_command_pose" not in arrays:
        arrays["previous_command_pose"] = derive_previous_commands(
            arrays["command_pose"], arrays["tip_pose"], arrays["episode_ends"])
    return arrays, manifest


def derive_previous_commands(command_pose, tip_pose, episode_ends):
    """Command in force at each step: the prior step's command (first: start pose)."""
    previous = np.empty_like(command_pose)
    previous[1:] = command_pose[:-1]
    starts = np.concatenate([[0], episode_ends[:-1]]).astype(int)
    previous[starts] = tip_pose[starts]
    return previous


def episode_slices(episode_ends):
    starts = np.concatenate([[0], episode_ends[:-1]])
    return [slice(int(a), int(b)) for a, b in zip(starts, episode_ends)]


def trailing_mean(values, window):
    """Mean of the last `window` rows ending at each row (fewer at the start)."""
    values = np.asarray(values, dtype=float)
    csum = np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)])
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - window)
    counts = (end - start).reshape((-1,) + (1,) * (values.ndim - 1))
    return (csum[end] - csum[start]) / counts


def episode_windows(record, obs_keys, obs_horizon, pred_horizon, stride):
    """All windows of one episode. Returns obs (N, Ho, D), actions (N, H, 9)."""
    T = len(record["tip_pose"])
    if "contact_wrench_mean" in obs_keys:
        # Averaged over the stride control steps ending at each observation,
        # exactly as policy_runtime.ChunkExecutor does at run time.
        record = dict(record)
        record["contact_wrench_mean"] = trailing_mean(record["contact_wrench"], stride)
    coarse = np.arange(0, T, stride)
    n = len(coarse)
    features = compute_features({k: v[coarse] for k, v in record.items()}, obs_keys)
    measured = record["tip_pose"][coarse]
    command_index = np.minimum(coarse + stride - 1, T - 1)
    commands = record["command_pose"][command_index]

    i = np.arange(n)
    obs_index = np.clip(i[:, None] + np.arange(-obs_horizon + 1, 1)[None], 0, n - 1)
    act_index = np.clip(i[:, None] + np.arange(pred_horizon)[None], 0, n - 1)
    obs = features[obs_index]
    relative_targets = relative(measured[:, None], commands[act_index])
    actions = pose_to_vec9(relative_targets)
    return obs, actions


def make_windows(arrays, obs_keys=DEFAULT_OBS_KEYS, obs_horizon=2,
                 pred_horizon=16, stride=1, split="train"):
    """Windows from all train (or val) episodes of a loaded dataset."""
    if split not in ("train", "val", "all"):
        raise ValueError("split must be train, val or all")
    val_mask = arrays.get("val_episode_mask")
    per_step = [k for k in ("tip_pose", "command_pose", "socket_pose",
                            "socket_estimate_pose", "previous_command_pose",
                            "tip_velocity", "contact_wrench", "joint_positions",
                            "joint_velocities") if k in arrays]
    all_obs, all_actions = [], []
    for e, sl in enumerate(episode_slices(arrays["episode_ends"])):
        is_val = bool(val_mask[e]) if val_mask is not None else False
        if (split == "train" and is_val) or (split == "val" and not is_val):
            continue
        record = {k: arrays[k][sl] for k in per_step}
        obs, actions = episode_windows(record, obs_keys, obs_horizon,
                                       pred_horizon, stride)
        all_obs.append(obs)
        all_actions.append(actions)
    if not all_obs:
        raise RuntimeError(f"no episodes in split {split!r}")
    return np.concatenate(all_obs), np.concatenate(all_actions)
