"""Observation features shared by dataset building, training and deployment.

Both learning/dataset.py (from recorded episodes) and learning/policy_runtime.py
(from DirectInsertionEnv.observe()) call compute_features, so the policy sees
exactly the same numbers at training and at run time.

A record is a dict of numpy arrays with a common leading time axis (T, ...),
using the key names of the recorded .npz files / env.observe():
    tip_pose (T,4,4), socket_pose (T,4,4), socket_estimate_pose (T,4,4),
    previous_command_pose (T,4,4), tip_velocity (T,6), contact_wrench (T,6),
    joint_positions (T,7), joint_velocities (T,7).
previous_command_pose is the command in force when the observation is taken
(env.observe()["command_pose"]); it is not the action label.

contact_wrench_mean is the contact wrench averaged over the control steps of
the current policy step: the `stride` most recent samples, ending at the
observation. learning/dataset.py computes it from the recording before
downsampling, and policy_runtime.ChunkExecutor from the samples it has seen,
with the same window. In contact the raw 200 Hz wrench chatters, so a single
sample every 50 ms is mostly noise; the classical controller itself low-passes
the wrench (10 ms) at 200 Hz.
"""

import numpy as np

from learning.pose_utils import pose_to_vec9, relative


def _tip_pose_in_socket(r):
    # S_X_T: tip pose relative to the socket entrance (uses privileged socket pose).
    return pose_to_vec9(relative(r["socket_pose"], r["tip_pose"]))


def _tip_pose_in_estimate(r):
    # S^_X_T: tip pose relative to the estimated socket entrance the controller is given.
    return pose_to_vec9(relative(r["socket_estimate_pose"], r["tip_pose"]))


def _command_in_tip(r):
    # T_X_C: the command in force relative to the measured tip. For an
    # admittance controller this offset is its stored reference (how hard it
    # is pushing), state the expert acts on.
    return pose_to_vec9(relative(r["tip_pose"], r["previous_command_pose"]))


FEATURES = {
    # name: (dimension, function of record)
    "tip_pose_in_socket": (9, _tip_pose_in_socket),
    "tip_pose_in_estimate": (9, _tip_pose_in_estimate),
    "command_in_tip": (9, _command_in_tip),
    "tip_pose_world": (9, lambda r: pose_to_vec9(r["tip_pose"])),
    "socket_pose_world": (9, lambda r: pose_to_vec9(r["socket_pose"])),
    "tip_velocity": (6, lambda r: np.asarray(r["tip_velocity"], dtype=float)),
    "contact_wrench": (6, lambda r: np.asarray(r["contact_wrench"], dtype=float)),
    "contact_wrench_mean": (6, lambda r: np.asarray(r["contact_wrench_mean"], dtype=float)),
    "joint_positions": (7, lambda r: np.asarray(r["joint_positions"], dtype=float)),
    "joint_velocities": (7, lambda r: np.asarray(r["joint_velocities"], dtype=float)),
}

# Smallest half-range used to normalize each feature dimension, in physical
# units (see learning/dataset.py, Normalizer). A dimension that barely varies
# in the demonstrations (e.g. the contact wrench, identically zero in the
# centered base case, or micrometer lateral jitter) is scaled by this floor
# instead of its tiny range, so unseen values at test time (a 25 N contact)
# stay moderate after normalization instead of exploding.
_POSE_FLOOR = [1e-3] * 3 + [1e-2] * 6          # m, rotation-matrix entries
FEATURE_MIN_SCALE = {
    "tip_pose_in_socket": _POSE_FLOOR,
    "tip_pose_in_estimate": _POSE_FLOOR,
    "command_in_tip": [1e-4] * 3 + [1e-3] * 6,  # sub-millimeter command offsets
    "tip_pose_world": _POSE_FLOOR,
    "socket_pose_world": _POSE_FLOOR,
    "tip_velocity": [1e-2] * 3 + [1e-3] * 3,    # rad/s, m/s
    "contact_wrench": [1e-2] * 3 + [1.0] * 3,   # N m, N
    "contact_wrench_mean": [1e-2] * 3 + [1.0] * 3,
    "joint_positions": [1e-2] * 7,              # rad
    "joint_velocities": [1e-2] * 7,             # rad/s
}

# State-based default: privileged socket-relative tip pose, tip twist, and
# contact wrench (the simulated force/torque signal).
DEFAULT_OBS_KEYS = ("tip_pose_in_socket", "tip_velocity", "contact_wrench")

# Default observation per task (train_policy.py picks by the dataset's task).
# Force task: the biased socket estimate the classical controller also gets
# (never the true socket pose), the command offset, tip twist and wrench.
TASK_OBS_KEYS = {
    "base": DEFAULT_OBS_KEYS,
    # Force: raw contact wrench. The step-averaged variant (contact_wrench_mean
    # with a 4-step history) was tried on force_v3 and did no better on
    # validation (50% vs 55% at 30 s, 20 starts), so the simpler input is the
    # default; pass --obs_keys ... contact_wrench_mean --obs_horizon 4 to use it.
    "force": ("tip_pose_in_estimate", "command_in_tip", "tip_velocity", "contact_wrench"),
    # Alignment (free space, no contact): pose relative to the estimate, the
    # command in force, and the tip twist.
    "alignment": ("tip_pose_in_estimate", "command_in_tip", "tip_velocity"),
    # controllers/overall_controller.py episodes (alignment + insertion, 200 Hz):
    # same estimate-only inputs, so the true socket pose is never a default input.
    "alignment_insertion": ("tip_pose_in_estimate", "command_in_tip", "tip_velocity",
                            "contact_wrench"),
}


def feature_dim(keys):
    return sum(FEATURES[k][0] for k in keys)


def feature_names(keys):
    names = []
    for key in keys:
        names += [f"{key}[{i}]" for i in range(FEATURES[key][0])]
    return names


def feature_min_scale(keys):
    """Per-dimension normalization floors for the selected features, (D,)."""
    return np.concatenate([np.asarray(FEATURE_MIN_SCALE[k], dtype=float) for k in keys])


def compute_features(record, keys=DEFAULT_OBS_KEYS):
    """(T, D) float array of the selected features, concatenated in order."""
    unknown = [k for k in keys if k not in FEATURES]
    if unknown:
        raise KeyError(f"unknown observation features {unknown}; "
                       f"choose from {sorted(FEATURES)}")
    parts = []
    for key in keys:
        dim, fn = FEATURES[key]
        value = np.asarray(fn(record), dtype=float)
        if value.shape[-1] != dim:
            raise ValueError(f"feature {key} has width {value.shape[-1]}, expected {dim}")
        parts.append(value.reshape(-1, dim))
    return np.concatenate(parts, axis=-1)


def single_step_record(obs):
    """Wrap one env.observe() dict as a T=1 record (same keys as the dataset)."""
    keys = ("tip_pose", "socket_pose", "tip_velocity", "contact_wrench",
            "contact_wrench_mean", "joint_positions", "joint_velocities")
    record = {k: np.asarray(obs[k], dtype=float)[None] for k in keys if k in obs}
    estimate = obs.get("socket_estimate_pose", obs.get("socket_pose"))
    if estimate is not None:
        record["socket_estimate_pose"] = np.asarray(estimate, dtype=float)[None]
    if "command_pose" in obs:
        # At observation time, command_pose is the command currently in force.
        record["previous_command_pose"] = np.asarray(obs["command_pose"], dtype=float)[None]
    return record
