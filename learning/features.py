"""Observation features shared by dataset building, training and deployment.

Both learning/dataset.py (from recorded episodes) and learning/policy_runtime.py
(from DirectInsertionEnv.observe()) call compute_features, so the policy sees
exactly the same numbers at training and at run time.

A record is a dict of numpy arrays with a common leading time axis (T, ...),
using the key names of the recorded .npz files / env.observe():
    tip_pose (T,4,4), socket_pose (T,4,4), tip_velocity (T,6),
    contact_wrench (T,6), joint_positions (T,7), joint_velocities (T,7).
"""

import numpy as np

from learning.pose_utils import pose_to_vec9, relative


def _tip_pose_in_socket(r):
    # S_X_T: tip pose relative to the socket entrance (uses privileged socket pose).
    return pose_to_vec9(relative(r["socket_pose"], r["tip_pose"]))


FEATURES = {
    # name: (dimension, function of record)
    "tip_pose_in_socket": (9, _tip_pose_in_socket),
    "tip_pose_world": (9, lambda r: pose_to_vec9(r["tip_pose"])),
    "socket_pose_world": (9, lambda r: pose_to_vec9(r["socket_pose"])),
    "tip_velocity": (6, lambda r: np.asarray(r["tip_velocity"], dtype=float)),
    "contact_wrench": (6, lambda r: np.asarray(r["contact_wrench"], dtype=float)),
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
    "tip_pose_world": _POSE_FLOOR,
    "socket_pose_world": _POSE_FLOOR,
    "tip_velocity": [1e-2] * 3 + [1e-3] * 3,    # rad/s, m/s
    "contact_wrench": [1e-2] * 3 + [1.0] * 3,   # N m, N
    "joint_positions": [1e-2] * 7,              # rad
    "joint_velocities": [1e-2] * 7,             # rad/s
}

# State-based default: privileged socket-relative tip pose, tip twist, and
# contact wrench (the simulated force/torque signal).
DEFAULT_OBS_KEYS = ("tip_pose_in_socket", "tip_velocity", "contact_wrench")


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
    """Wrap one env.observe() dict as a T=1 record."""
    keys = ("tip_pose", "socket_pose", "tip_velocity", "contact_wrench",
            "joint_positions", "joint_velocities")
    return {k: np.asarray(obs[k], dtype=float)[None] for k in keys if k in obs}
