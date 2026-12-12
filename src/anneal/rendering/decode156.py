"""Decode physical handhead156 actions into head poses and camera-frame hand joints.

Channel layout (physical, metres; rot6d stores the first two COLUMNS of the matrix):
  [0:9)     camera9 relative pose delta: translation 3 + rot6d 6; row k maps frame k -> k+1
  [9:18)    right wrist absolute pose in frame k+1 camera coords (pos3 + rot6d)
  [18:33)   right fingertips XYZ (joints 4,8,12,16,20), wrist-local
  [33:42)   left wrist absolute pose (pos3 + rot6d)
  [42:57)   left fingertips XYZ, wrist-local
  [57:102)  right remaining joints XYZ (1,2,3,5,...,19), wrist-local
  [102:147) left remaining joints XYZ, wrist-local
  [147:156) head anchor: inv(T0) . T_{k+1} of the OWNING WINDOW (never integrated here;
            the head trajectory is integrated from the [0:9) deltas)

The two rot6d decoders are NOT interchangeable: for a non-orthogonal network
prediction Gram-Schmidt (normalise column 0, orthogonalise column 1) and SVD
projection give different rotations, and chained over 240 steps the difference
becomes trajectory drift. Camera channels MUST use Gram-Schmidt; wrist channels
MUST use SVD projection.
"""
from __future__ import annotations

import numpy as np

ACTION_DIM = 156
CAMERA9 = slice(0, 9)
HEAD_ANCHOR = slice(147, 156)
WRIST = {"right": slice(9, 18), "left": slice(33, 42)}
TIPS = {"right": slice(18, 33), "left": slice(42, 57)}
REMAINING = {"right": slice(57, 102), "left": slice(102, 147)}
SIDE_ORDER = ("right", "left")
# joints 1..20 in wrist0-thumb1_4-index5_8-middle9_12-ring13_16-little17_20 order;
# position j-1 inside the canonical 20-block.
FINGERTIP_LOCAL_POSITIONS = (3, 7, 11, 15, 19)
REMAINING_LOCAL_POSITIONS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18)
JOINT_CONVENTION = "wrist0-thumb1_4-index5_8-middle9_12-ring13_16-little17_20"


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """[N,6] (two matrix columns) -> [N,3,3] proper rotations (SVD projected, det +1).

    WRIST decode only; camera channels use rot6d_to_matrix_camera (Gram-Schmidt) instead.
    """
    values = np.asarray(rot6d, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError(f"rot6d must be [N,6], got {values.shape}")
    col0, col1 = values[:, :3], values[:, 3:]
    stacked = np.stack([col0, col1, np.cross(col0, col1)], axis=-1)  # columns
    u, _, vt = np.linalg.svd(stacked)
    projected = u @ vt
    flipped = np.linalg.det(projected) < 0
    if np.any(flipped):
        u[flipped, :, -1] *= -1.0
        projected[flipped] = u[flipped] @ vt[flipped]
    return projected


def check_action(action: np.ndarray, n_steps: int) -> np.ndarray:
    values = np.asarray(action, dtype=np.float64)
    if values.ndim != 2 or values.shape != (n_steps, ACTION_DIM):
        raise ValueError(f"action must be [{n_steps},{ACTION_DIM}], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("action contains NaN/Inf")
    return values


def _pose9_to_se3(pose9: np.ndarray) -> np.ndarray:
    """[N,9] (t3 + rot6d) -> [N,4,4]."""
    pose = np.broadcast_to(np.eye(4), (len(pose9), 4, 4)).copy()
    pose[:, :3, :3] = rot6d_to_matrix(pose9[:, 3:9])
    pose[:, :3, 3] = pose9[:, :3]
    return pose


def rot6d_to_matrix_camera(rot6d: np.ndarray) -> np.ndarray:
    """[N,6] (two matrix columns) -> [N,3,3] by Gram-Schmidt: normalise column 0,
    orthogonalise column 1 against it, third column = cross product.

    Used for all camera9 channels (head trajectory); network-predicted rot6d is not
    orthogonal and Gram-Schmidt matches the calibrated camera9 delta convention.
    """
    values = np.asarray(rot6d, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError(f"rot6d must be [N,6], got {values.shape}")
    x, y = values[:, :3], values[:, 3:6]
    nx = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(nx < 1e-10):
        raise ValueError("degenerate camera rotation")
    x = x / nx
    y = y - np.sum(x * y, axis=1, keepdims=True) * x
    ny = np.linalg.norm(y, axis=1, keepdims=True)
    if np.any(ny < 1e-10):
        raise ValueError("degenerate camera rotation")
    y = y / ny
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def _camera9_to_se3(camera9: np.ndarray) -> np.ndarray:
    """[N,9] (t3 + rot6d) -> [N,4,4] SE3 deltas, Gram-Schmidt rotation."""
    rows = np.asarray(camera9, dtype=np.float64).reshape(-1, 9)
    out = np.tile(np.eye(4), (len(rows), 1, 1))
    out[:, :3, :3] = rot6d_to_matrix_camera(rows[:, 3:9])
    out[:, :3, 3] = rows[:, :3]
    return out


def _integrate_deltas(deltas: np.ndarray) -> np.ndarray:
    """Chain per-step SE3 deltas, frame 0 = identity (plain chaining,
    no per-step re-projection; the Gram-Schmidt deltas are already proper rotations)."""
    poses = np.tile(np.eye(4), (len(deltas) + 1, 1, 1))
    for i in range(len(deltas)):
        poses[i + 1] = poses[i] @ deltas[i]
    return poses


def integrate_camera9(camera9: np.ndarray) -> np.ndarray:
    """Per-step camera9 deltas (m,9) -> per-frame c2w (m+1,4,4), frame 0 = identity."""
    return _integrate_deltas(_camera9_to_se3(camera9))


def integrate_hybrid(x0_camera9: np.ndarray, sample_camera9: np.ndarray) -> np.ndarray:
    """Hybrid head trajectory: x0 translations + sample rotations, integrated from deltas."""
    x0 = np.asarray(x0_camera9, dtype=np.float64).reshape(-1, 9)
    sample = np.asarray(sample_camera9, dtype=np.float64).reshape(-1, 9)
    if len(x0) != len(sample):
        raise ValueError("x0 and sample camera9 row counts differ")
    deltas = np.tile(np.eye(4), (len(x0), 1, 1))
    deltas[:, :3, :3] = rot6d_to_matrix_camera(sample[:, 3:9])
    deltas[:, :3, 3] = x0[:, :3]
    return _integrate_deltas(deltas)


def sample_rotations(sample_camera9: np.ndarray) -> np.ndarray:
    """Per-frame sample rotation [m+1,3,3] (frame 0 = identity), from sample camera9 deltas."""
    sample = np.asarray(sample_camera9, dtype=np.float64).reshape(-1, 9)
    deltas = rot6d_to_matrix_camera(sample[:, 3:9])
    rots = np.tile(np.eye(3), (len(deltas) + 1, 1, 1))
    for i in range(len(deltas)):
        rots[i + 1] = rots[i] @ deltas[i]
    return rots


def decode_hands(action: np.ndarray) -> np.ndarray:
    """Physical action (m,156) -> camera-frame joints (m,2,21,3), side order right,left.

    joints[t, s, 0] = wrist position in frame t+1 camera coords; joints 1..20 follow
    JOINT_CONVENTION, reconstructed as p_wrist + R_wrist . local20.
    """
    values = check_action(action, len(action))
    m = len(values)
    joints = np.empty((m, 2, 21, 3))
    for s, side in enumerate(SIDE_ORDER):
        wrist = _pose9_to_se3(values[:, WRIST[side]])
        local = np.empty((m, 20, 3))
        local[:, FINGERTIP_LOCAL_POSITIONS, :] = values[:, TIPS[side]].reshape(m, 5, 3)
        local[:, REMAINING_LOCAL_POSITIONS, :] = values[:, REMAINING[side]].reshape(m, 15, 3)
        points = np.einsum("tij,tnj->tni", wrist[:, :3, :3], local) + wrist[:, None, :3, 3]
        joints[:, s, 0] = wrist[:, :3, 3]
        joints[:, s, 1:] = points
    return joints
