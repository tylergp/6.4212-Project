"""Rigid-transform helpers in plain numpy (no Drake, no torch).

Poses are 4x4 homogeneous matrices, possibly batched as (..., 4, 4), using
Drake's monogram convention: X_AB maps coordinates in B to coordinates in A.

The learning action for one step is a 9-vector [p (3), r1 (3), r2 (3)]: the
translation and the first two columns of the rotation matrix (the continuous
"6D" rotation representation of Zhou et al.; see the BC notes, section 4.3).
"""

import numpy as np

EPS = 1e-9


def make_pose(R, p):
    """Assemble (..., 4, 4) poses from rotations (..., 3, 3) and positions (..., 3)."""
    R = np.asarray(R, dtype=float)
    p = np.asarray(p, dtype=float)
    shape = np.broadcast_shapes(R.shape[:-2], p.shape[:-1])
    X = np.zeros(shape + (4, 4))
    X[..., :3, :3] = R
    X[..., :3, 3] = p
    X[..., 3, 3] = 1.0
    return X


def invert(X):
    """Inverse of (..., 4, 4) rigid transforms."""
    X = np.asarray(X, dtype=float)
    R_T = np.swapaxes(X[..., :3, :3], -1, -2)
    p = X[..., :3, 3]
    return make_pose(R_T, -np.einsum("...ij,...j->...i", R_T, p))


def compose(X_AB, X_BC):
    """X_AC = X_AB @ X_BC, batched."""
    return np.asarray(X_AB, dtype=float) @ np.asarray(X_BC, dtype=float)


def relative(X_WA, X_WB):
    """A_X_B = (W_X_A)^-1 W_X_B, batched."""
    return compose(invert(X_WA), X_WB)


def rot6d_from_matrix(R):
    """First two columns of (..., 3, 3) rotations, flattened to (..., 6)."""
    R = np.asarray(R, dtype=float)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def matrix_from_rot6d(x):
    """Gram-Schmidt: map arbitrary (..., 6) vectors to valid rotations (..., 3, 3).

    r1 = u/|u|, w = v - (r1.v) r1, r2 = w/|w|, r3 = r1 x r2.
    """
    x = np.asarray(x, dtype=float)
    u, v = x[..., :3], x[..., 3:6]
    r1 = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), EPS)
    w = v - np.sum(r1 * v, axis=-1, keepdims=True) * r1
    r2 = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), EPS)
    r3 = np.cross(r1, r2)
    return np.stack([r1, r2, r3], axis=-1)


def pose_to_vec9(X):
    """(..., 4, 4) poses -> (..., 9) [translation, rot6d]."""
    X = np.asarray(X, dtype=float)
    return np.concatenate([X[..., :3, 3], rot6d_from_matrix(X[..., :3, :3])], axis=-1)


def vec9_to_pose(v):
    """(..., 9) [translation, rot6d] -> (..., 4, 4) valid rigid transforms."""
    v = np.asarray(v, dtype=float)
    return make_pose(matrix_from_rot6d(v[..., 3:9]), v[..., :3])


def so3_log(R):
    """Rotation vector (axis * angle) of a single 3x3 rotation."""
    R = np.asarray(R, dtype=float)
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    if angle < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - angle < 1e-5:
        # Near pi: take the axis from the symmetric part.
        B = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(B), 0.0, None))
        k = int(np.argmax(axis))
        axis = B[k] / max(axis[k], EPS)
        return angle * axis / np.linalg.norm(axis)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return angle * w / (2.0 * np.sin(angle))


def so3_exp(w):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    w = np.asarray(w, dtype=float)
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def interpolate_pose(X_start, X_end, alpha):
    """Linear translation and geodesic rotation interpolation, alpha in [0, 1]."""
    X_start = np.asarray(X_start, dtype=float)
    X_end = np.asarray(X_end, dtype=float)
    R0, R1 = X_start[:3, :3], X_end[:3, :3]
    R = R0 @ so3_exp(alpha * so3_log(R0.T @ R1))
    p = (1.0 - alpha) * X_start[:3, 3] + alpha * X_end[:3, 3]
    return make_pose(R, p)


def average_poses(poses, weights):
    """Weighted mean of (N, 4, 4) poses: mean translation, chordal-mean rotation.

    The rotation is the weighted sum of rotation matrices projected back onto
    SO(3) (nearest rotation by SVD); for nearby rotations this matches the
    geodesic mean to second order.
    """
    poses = np.asarray(poses, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    p = np.einsum("n,ni->i", w, poses[:, :3, 3])
    M = np.einsum("n,nij->ij", w, poses[:, :3, :3])
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return make_pose(U @ D @ Vt, p)
