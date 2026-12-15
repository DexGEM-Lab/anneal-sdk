#!/usr/bin/env python3
"""Render the annotation overlay video from annotation JSON and the source video.

The default three-pane layout shows the hand overlay, the side-rear follow view
and a static measured camera/hand view (body_pane.py); --layout two-pane keeps the first two.

Annotation v3 and Cosmos e2e JSON are supported. Hands with finite beta use
operator-supplied licensed MANO assets; hands without beta show their actual 21-joint skeleton.
No model assets are needed for skeleton-only inputs. Source projection requires
calibration; world skeletons and the camera trajectory do not.

Usage:
    python render_ego_json_overlay.py annotation.json --video source.mp4 -o overlay.mp4
    python render_ego_json_overlay.py annotation.json --video https://example.com/source.mp4 -o overlay.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - optional but recommended dependency
    Image = ImageDraw = ImageFont = None

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
# Exact official website Gallery palette (RGB -> OpenCV BGR).
# Left hand #38BDF8 -> (248, 189, 56); Right hand #F59E0B -> (11, 158, 245).
HAND_COLORS = ((248, 189, 56), (11, 158, 245))
HALO_COLOR = (30, 15, 8)                       # Gallery rgba(8, 15, 30) halo (BGR)
KEYPOINT_COLOR = (255, 255, 255)               # Crisp white joint dots
SKIN_COLOR = (248, 189, 56)                    # Legacy symbol alias (left hand color)
CAMERA_COLOR = (255, 217, 199)                 # Gallery #C7D9FF frustum front/struts (BGR)
CAMERA_REAR_COLOR = (194, 153, 125)            # Gallery #7D99C2 softer frustum rear (BGR)
CAMERA_FACE_COLOR = (138, 90, 56)              # Gallery #385A8A translucent frustum tint (BGR)
CAMERA_OPTICAL_COLOR = (255, 236, 226)         # Gallery #E2ECFF optical center dot (BGR)
SHADOW_COLOR = (8, 5, 3)                       # Soft dark-slate floor contact shadow (BGR)
TRAIL_COLOR = (255, 170, 132)                  # Gallery #84AAFF trajectory path (BGR)
# Observer geometry relative to the smoothed horizontal heading: behind it,
# swung to one side by _EYE_AZIMUTH, raised _EYE_ELEVATION above the
# horizontal plane through the anchor (both in degrees, measured against the
# estimated world-up, never against the ego camera's own axes).
_EYE_AZIMUTH = 35.0
_EYE_ELEVATION = 32.0
# Standoff band and the 5 cm / 15 deg deadbands that turn head jitter into
# exactly zero observer motion.
_EYE_DISTANCE_RANGE = (0.7, 1.6)
_ANCHOR_DEADBAND_M = 0.05
_HEADING_DEADBAND_DEG = 15.0
_OBSERVER_MAX_SPEED = 0.6
# Assumed head pitch (deg, forward-down) when the clip's yaw spread cannot
# pin world-up: a typical measured value for head-mounted tabletop recordings.
_FALLBACK_HEAD_PITCH_DEG = 22.0
_FLOOR_DROP_M = 0.75
GRID_COLOR = (139, 101, 75)                    # Gallery #4B658B floor grid lines (BGR)
GRID_CENTER_COLOR = (173, 133, 105)            # Gallery #6985AD center grid axes (BGR)
# Gallery dark slate-blue spatial viewport (#18263C top -> #141F32 mid -> #0E1626 bottom).
BG = (50, 31, 20)                              # #141F32 (BGR)
_SPATIAL_BG_CORNERS = np.asarray((
    ((60, 38, 24), (58, 37, 23)),              # top: #18263C
    ((38, 22, 14), (36, 21, 14)),              # bottom: #0E1626
), dtype=np.float64)
DIVIDER_COLOR = (74, 50, 37)                   # #25324A crisp pane/band border (BGR)
BAND_BG_COLOR = (33, 20, 13)                   # #0D1421 caption & pill surface (BGR)
ACTIVITY_PILL_BG = (194, 95, 30)               # #1E5FC2 Gallery primary blue pill (BGR)
TEXT_PRIMARY = (250, 242, 237)                 # #EDF2FA crisp ink (BGR)
TEXT_BODY = (243, 228, 219)                    # #DBE4F3 body text (BGR)
TEXT_MUTED = (182, 155, 139)                   # #8B9BB6 subtle metadata (BGR)
PROGRESS_TRACK = (53, 34, 24)                  # #182235 timeline track (BGR)
PROGRESS_FILL = (247, 142, 79)                 # #4F8EF7 timeline progress (BGR)
# Gallery dark-theme segmented timeline palette (AnnotationViewer.module.css [data-theme='dark']).
TIMELINE_DIVIDER_COLOR = (64, 41, 28)          # #1C2940 subtle inner band divider (BGR)
SEG_SUBTASK_BG = (96, 58, 36)                  # rgba(79, 142, 247, 0.22) over #182235 (BGR)
SEG_SUBTASK_FG = (245, 213, 194)               # #C2D5F5 inactive subtask/activity text (BGR)
SEG_SUBTASK_ACTIVE_BG = (194, 95, 30)          # #1E5FC2 active subtask/activity fill (BGR)
SEG_SUBTASK_ACTIVE_BORDER = (247, 142, 79)     # #4F8EF7 active subtask/activity border (BGR)
SEG_LEFT_BG = (92, 65, 30)                     # rgba(56, 189, 248, 0.20) over #182235 (BGR)
SEG_LEFT_FG = (247, 219, 154)                  # #9ADBF7 inactive left text (BGR)
SEG_LEFT_ACTIVE_BG = (141, 104, 38)            # rgba(56, 189, 248, 0.45) over #182235 (BGR)
SEG_LEFT_ACTIVE_BORDER = (210, 159, 49)        # #38BDF898 active left border (BGR)
SEG_RIGHT_BG = (45, 59, 68)                    # rgba(245, 158, 11, 0.20) over #182235 (BGR)
SEG_RIGHT_FG = (132, 206, 246)                 # #F6CE84 inactive right text (BGR)
SEG_RIGHT_ACTIVE_BG = (34, 90, 123)            # rgba(245, 158, 11, 0.45) over #182235 (BGR)
SEG_RIGHT_ACTIVE_BORDER = (38, 135, 185)       # #E5A22B94 active right border (BGR)
SEG_ACTIVE_FG = (255, 255, 255)                # #FFFFFF active segment text (BGR)
PLAYHEAD_COLOR = (247, 142, 79)                # #4F8EF7 Gallery playhead needle (BGR)
PLAYHEAD_CORE = (250, 242, 237)                # #EDF2FA crisp playhead center highlight (BGR)
AXIS_COLORS = {(0, 5): (50, 70, 235), (0, 6): (50, 220, 90), (0, 7): (235, 100, 55)}
OUTLINE = HALO_COLOR
PALM_RING = (0, 1, 5, 9, 13, 17)

# Compact Gallery camera frustum geometry (~0.75x scale, metres, camera RDF frame).
_FRUSTUM_CORNERS = np.asarray((
    (-0.020, -0.015, 0.020), (0.020, -0.015, 0.020),
    (0.020, 0.015, 0.020), (-0.020, 0.015, 0.020),
    (-0.065, -0.048, 0.112), (0.065, -0.048, 0.112),
    (0.065, 0.048, 0.112), (-0.065, 0.048, 0.112),
), dtype=np.float64)
_FRUSTUM_REAR_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
_FRUSTUM_FRONT_EDGES = ((4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_FRUSTUM_EDGES = _FRUSTUM_REAR_EDGES + _FRUSTUM_FRONT_EDGES
_FRUSTUM_FACES = np.asarray((
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
    (0, 3, 2), (0, 2, 1),
), dtype=np.int32)
_FRUSTUM_SUBDIVS = 10
_FONT_CACHE: dict[tuple[int, bool, bool], object] = {}
_LR_PATTERN = re.compile(r"^L:\s*(.+?)(?:,\s*|\s+\|\s+|\s*;\s*)R:\s*(.+)$")
_L_ONLY_PATTERN = re.compile(r"^L:\s*(.+)$")
_R_ONLY_PATTERN = re.compile(r"^R:\s*(.+)$")

# MANO's 16 kinematic joints mapped to the JSON/OpenPose-style 21-joint order.
MANO16_TO_JSON21 = np.asarray((0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3), dtype=np.int64)
MANO_PARENTS = np.asarray((-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14), dtype=np.int64)
# Distal MANO joint -> (tip vertex, JSON tip joint).
DISTAL_TIPS = {3: (320, 8), 6: (443, 12), 9: (672, 20), 12: (555, 16), 15: (744, 4)}
FINGER_CHAINS = ((1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15))
PALM_MCP = np.asarray((1, 4, 7, 10, 13), dtype=np.int64)
# Parent of every JSON21 joint (wrist 0, then four joints per finger).
JSON21_PARENTS = np.asarray((-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19), dtype=np.int64)
SHAPE_BOUND = 3.0            # |beta| limit: PCA standard deviations of the hand shape space
SHAPE_PRIOR_MM2 = 1.0        # penalty per beta^2, in mm^2 of bone-length residual
SHAPE_MIN_FRAMES = 3         # fewer finite hand frames fall back to the mean shape


def _normalize(value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-10:
        return np.asarray(fallback, dtype=np.float64)
    return vector / norm


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Smallest 3D rotation that sends source direction to target direction."""
    a = _normalize(source, np.asarray([1.0, 0.0, 0.0]))
    b = _normalize(target, a)
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if sine < 1e-10:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)
        axis_seed = np.asarray([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.asarray([0.0, 1.0, 0.0])
        axis = _normalize(np.cross(a, axis_seed), np.asarray([0.0, 0.0, 1.0]))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    vx = np.asarray(((0.0, -cross[2], cross[1]), (cross[2], 0.0, -cross[0]), (-cross[1], cross[0], 0.0)))
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - cosine) / (sine * sine))


def _palm_rotation(rest_joints: np.ndarray, target_joints: np.ndarray) -> np.ndarray:
    rest = rest_joints[PALM_MCP] - rest_joints[0]
    target16 = target_joints[MANO16_TO_JSON21]
    target = target16[PALM_MCP] - target16[0]
    rest = np.asarray([_normalize(row, row) for row in rest])
    target = np.asarray([_normalize(row, row) for row in target])
    covariance = rest.T @ target
    u, _, vt = np.linalg.svd(covariance)
    q = u @ vt  # row-vector map: rest @ q ~= target
    if np.linalg.det(q) < 0.0:
        u[:, -1] *= -1.0
        q = u @ vt
    return q.T  # column-vector map


class _LegacyArrayStub:
    """Local placeholder for legacy chumpy wrappers in the hand pickles."""


class _CscMatrixStub:
    """numpy-only stand-in for the scipy ``csc_matrix`` stored in the hand pickles.

    The render extra ships numpy and OpenCV only. The standard hand assets keep
    ``J_regressor`` as a compressed-sparse-column matrix, so unpickling it with
    the real class would make scipy a hidden hard dependency of ``--mano-dir``.
    This stub accepts the pickled state and rebuilds the same dense array.
    """

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})

    def toarray(self) -> np.ndarray:
        shape = tuple(int(v) for v in (self.__dict__.get("_shape") or self.__dict__["shape"]))
        data = np.asarray(self.__dict__["data"], dtype=np.float64)
        indices = np.asarray(self.__dict__["indices"], dtype=np.int64)
        indptr = np.asarray(self.__dict__["indptr"], dtype=np.int64)
        dense = np.zeros(shape, dtype=np.float64)
        for column in range(shape[1]):
            start, end = indptr[column], indptr[column + 1]
            dense[indices[start:end], column] = data[start:end]
        return dense


class _HandModelUnpickler(pickle.Unpickler):
    """Load only the numpy/scipy globals needed by the standard hand assets."""

    _ALLOWED = {
        ("__builtin__", "set"),
        ("builtins", "set"),
        ("chumpy.ch", "Ch"),
        ("chumpy.reordering", "Select"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.random", "RandomState"),
        ("numpy.random", "MT19937"),
        ("scipy.sparse", "csc_matrix"),
        ("scipy.sparse.csc", "csc_matrix"),
        ("scipy.sparse._csc", "csc_matrix"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"unsupported pickle global in hand asset: {module}.{name}")
        if (module, name) in (("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")):
            return _LegacyArrayStub
        if module.startswith("scipy.sparse"):
            return _CscMatrixStub
        return super().find_class(module, name)


def _rest_joints21_linear(model: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Rest-pose JSON21 joints as base + dirs @ beta (metres).

    The 16 kinematic joints come from the regressor; the five tips are the
    vertices ``reconstruct`` also uses, so the fitted lengths are exactly the
    ones the posed surface will span.
    """
    template, shapedirs, regressor = model["v_template"], model["shapedirs"], model["J_regressor"]
    base = np.zeros((21, 3), dtype=np.float64)
    dirs = np.zeros((21, 3, shapedirs.shape[2]), dtype=np.float64)
    base[MANO16_TO_JSON21] = regressor @ template
    dirs[MANO16_TO_JSON21] = np.einsum("jv,vck->jck", regressor, shapedirs)
    for tip_vertex, tip_joint in DISTAL_TIPS.values():
        base[tip_joint] = template[tip_vertex]
        dirs[tip_joint] = shapedirs[tip_vertex]
    return base, dirs


def _bone_lengths21(joints: np.ndarray) -> np.ndarray:
    """Lengths of the 20 JSON21 bones (child joints 1..20), last axis of ``joints``."""
    joints = np.asarray(joints, dtype=np.float64)
    children = np.arange(1, 21)
    return np.linalg.norm(joints[..., children, :] - joints[..., JSON21_PARENTS[children], :], axis=-1)


def fit_shape_to_bone_lengths(model: dict[str, np.ndarray], target_lengths: np.ndarray,
                              prior: float = SHAPE_PRIOR_MM2, bound: float = SHAPE_BOUND,
                              iterations: int = 40) -> np.ndarray:
    """Least-squares beta whose rest-pose bone lengths match ``target_lengths`` (metres).

    Bone lengths are the pose-invariant part of a joint prediction, so this is
    the shape fit available when a result carries joints but no shape. Twenty
    lengths constrain ten components only weakly in the high-index directions:
    without the prior those run to the bound to remove sub-0.1 mm residual, so
    the Gauss-Newton solve is damped by ``prior`` mm^2 per beta^2 and projected
    onto |beta| <= bound.
    """
    base, dirs = _rest_joints21_linear(model)
    children = np.arange(1, 21)
    parents = JSON21_PARENTS[children]
    bone_base = (base[children] - base[parents]) * 1000.0
    bone_dirs = (dirs[children] - dirs[parents]) * 1000.0
    target = np.asarray(target_lengths, dtype=np.float64).reshape(20) * 1000.0
    count = bone_dirs.shape[2]
    beta = np.zeros(count, dtype=np.float64)
    for _ in range(iterations):
        bones = bone_base + bone_dirs @ beta
        lengths = np.maximum(np.linalg.norm(bones, axis=1), 1e-9)
        jacobian = np.einsum("bc,bck->bk", bones, bone_dirs) / lengths[:, None]
        hessian = jacobian.T @ jacobian + prior * np.eye(count)
        gradient = jacobian.T @ (lengths - target) + prior * beta
        updated = np.clip(beta - np.linalg.solve(hessian, gradient), -bound, bound)
        converged = np.max(np.abs(updated - beta)) < 1e-9
        beta = updated
        if converged:
            break
    return beta


def _load_standard_hand_model(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise SystemExit(f"missing bundled hand-model asset: {path}")
    with path.open("rb") as stream:
        raw = _HandModelUnpickler(stream, encoding="latin1").load()
    wrapped = raw["shapedirs"]
    shapedirs = np.asarray(wrapped.a.x, dtype=np.float64).reshape(-1)[wrapped.idxs].reshape(wrapped.preferred_shape)
    regressor = raw["J_regressor"]
    if hasattr(regressor, "toarray"):
        regressor = regressor.toarray()
    return {
        "v_template": np.asarray(raw["v_template"], dtype=np.float64),
        "shapedirs": shapedirs,
        "J_regressor": np.asarray(regressor, dtype=np.float64),
        "weights": np.asarray(raw["weights"], dtype=np.float64),
        "faces": np.asarray(raw["f"], dtype=np.int32),
    }


class HandSurfaceAssets:
    """Runtime standard-hand assets matching the RRD renderer's loader."""

    def __init__(self, asset_dir: Path):
        standard = (asset_dir / "HAND_LEFT.pkl", asset_dir / "HAND_RIGHT.pkl")
        legacy = (asset_dir / "MANO_LEFT.pkl", asset_dir / "MANO_RIGHT.pkl", asset_dir / "mano_runtime.npz")
        if all(path.is_file() for path in standard):
            self.models = {
                "left": _load_standard_hand_model(standard[0]),
                "right": _load_standard_hand_model(standard[1]),
            }
        elif all(path.is_file() for path in legacy):
            archive = np.load(legacy[2])
            self.models = {
                side: {
                    "v_template": np.asarray(archive[f"{side}_v_template"], dtype=np.float64),
                    "shapedirs": np.asarray(archive[f"{side}_shapedirs"], dtype=np.float64),
                    "J_regressor": np.asarray(archive[f"{side}_J_regressor"], dtype=np.float64),
                    "weights": np.asarray(archive[f"{side}_weights"], dtype=np.float64),
                    "faces": np.asarray(archive[f"{side}_f"], dtype=np.int32),
                }
                for side in ("left", "right")
            }
        else:
            raise SystemExit(f"missing standard hand assets in {asset_dir}: expected HAND_LEFT.pkl and HAND_RIGHT.pkl")
        self._shape_cache: dict[tuple[str, tuple[float, ...]], tuple[np.ndarray, np.ndarray]] = {}

    def shaped(self, side: str, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64).reshape(10)
        key = (side, tuple(float(v) for v in np.round(beta, 8)))
        cached = self._shape_cache.get(key)
        if cached is not None:
            return cached
        model = self.models[side]
        vertices = model["v_template"] + np.tensordot(model["shapedirs"], beta, axes=([2], [0]))
        joints = model["J_regressor"] @ vertices
        result = (np.asarray(vertices, dtype=np.float64), np.asarray(joints, dtype=np.float64))
        self._shape_cache[key] = result
        return result

    def reconstruct(self, side: str, beta: np.ndarray, target21: np.ndarray) -> np.ndarray | None:
        target21 = np.asarray(target21, dtype=np.float64)
        if target21.shape != (21, 3) or not np.isfinite(target21).all():
            return None
        vertices, rest_joints = self.shaped(side, beta)
        target16 = target21[MANO16_TO_JSON21]
        rotations = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], 16, axis=0)
        rotations[0] = _palm_rotation(rest_joints, target21)
        for chain in FINGER_CHAINS:
            for joint in chain:
                parent = int(MANO_PARENTS[joint])
                if joint in DISTAL_TIPS:
                    tip_vertex, target_tip = DISTAL_TIPS[joint]
                    rest_out = vertices[tip_vertex] - rest_joints[joint]
                    target_out = target21[target_tip] - target16[joint]
                else:
                    child = joint + 1
                    rest_out = rest_joints[child] - rest_joints[joint]
                    target_out = target16[child] - target16[joint]
                predicted = rotations[parent] @ rest_out
                rotations[joint] = _rotation_between(predicted, target_out) @ rotations[parent]
        weights = self.models[side]["weights"]
        deformed = np.zeros_like(vertices)
        for joint in range(16):
            posed = (vertices - rest_joints[joint]) @ rotations[joint].T + target16[joint]
            deformed += weights[:, joint:joint + 1] * posed
        if not np.isfinite(deformed).all():
            return None
        return deformed

    def faces(self, side: str) -> np.ndarray:
        return self.models[side]["faces"]

    @staticmethod
    def present(asset_dir: Path) -> bool:
        standard = (asset_dir / "HAND_LEFT.pkl", asset_dir / "HAND_RIGHT.pkl")
        legacy = (asset_dir / "MANO_LEFT.pkl", asset_dir / "MANO_RIGHT.pkl", asset_dir / "mano_runtime.npz")
        return all(path.is_file() for path in standard) or all(path.is_file() for path in legacy)

    def fit_shape(self, side: str, joints: np.ndarray) -> np.ndarray:
        """One clip-wide beta for ``joints`` [T,21,3] (any rigid frame; NaN rows ignored).

        The median bone length over the finite frames is matched; with fewer
        than SHAPE_MIN_FRAMES such frames the mean shape (beta = 0) is used.
        """
        joints = np.asarray(joints, dtype=np.float64).reshape(-1, 21, 3)
        finite = np.isfinite(joints).all(axis=(1, 2))
        if finite.sum() < SHAPE_MIN_FRAMES:
            return np.zeros(self.models[side]["shapedirs"].shape[2], dtype=np.float64)
        lengths = np.median(_bone_lengths21(joints[finite]), axis=0)
        return fit_shape_to_bone_lengths(self.models[side], lengths)


def _camera_coordinates(points_world: np.ndarray, pose: np.ndarray) -> np.ndarray:
    rotation = np.asarray(pose[:3, :3], dtype=np.float64)
    center = np.asarray(pose[:3, 3], dtype=np.float64)
    return (rotation.T @ (np.asarray(points_world, dtype=np.float64) - center).T).T


def _project_camera(points_camera: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    depth = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (depth > 1e-6)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    if valid.any():
        homogeneous = (np.asarray(intrinsic, dtype=np.float64) @ points[valid].T).T
        pixels[valid] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels, depth, valid


def _anchored_affine(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit target = (source-source_wrist) @ A + target_wrist, anchoring wrist exactly."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    if valid.sum() < 5 or not valid[0]:
        return None
    x = source[valid] - source[0]
    y = target[valid] - target[0]
    try:
        matrix, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 2 or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 20.0:
        return None
    return matrix, target[0]


def _apply_anchored_affine(points: np.ndarray, source_wrist: np.ndarray, fit: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    matrix, target_wrist = fit
    return (np.asarray(points, dtype=np.float64) - source_wrist) @ matrix + target_wrist


def _view_coordinates(points: np.ndarray, view: dict[str, np.ndarray | float]) -> np.ndarray:
    rel = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(view["eye"], dtype=np.float64).reshape(1, 3)
    return np.column_stack((
        rel @ np.asarray(view["right"], dtype=np.float64),
        rel @ np.asarray(view["up"], dtype=np.float64),
        rel @ np.asarray(view["forward"], dtype=np.float64),
    ))


def _project_view(points: np.ndarray, view: dict[str, np.ndarray | float], dims: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    width, height = dims
    xyz = _view_coordinates(points, view)
    depth = xyz[:, 2]
    valid = np.isfinite(xyz).all(axis=1) & (depth > 1e-5)
    pixels = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    focal = float(view["focal"])
    if valid.any():
        pixels[valid, 0] = float(view["cx"]) + focal * xyz[valid, 0] / depth[valid]
        pixels[valid, 1] = float(view["cy"]) - focal * xyz[valid, 1] / depth[valid]
    return pixels, depth, valid, xyz


def _shade_mesh_triangles(xyz: np.ndarray, selected: np.ndarray, color: tuple[int, int, int],
                          y_up: bool = True) -> np.ndarray:
    """Gallery-aligned HemisphereLight(0xd9eeff, 0x263348) + DirectionalLight shading.

    Uses a single batched ``np.clip`` call across all triangles.
    """
    normals = np.cross(xyz[selected[:, 1]] - xyz[selected[:, 0]], xyz[selected[:, 2]] - xyz[selected[:, 0]])
    normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    n = normals / np.maximum(normal_norm, 1e-8)
    # Orient double-sided normals toward the viewer (-z in view/camera coordinates).
    n = np.where(n[:, 2:3] > 0.0, -n, n)
    ny = n[:, 1:2] if y_up else -n[:, 1:2]
    hemi = 0.5 * (ny + 1.0)
    sky_bgr = np.asarray((1.00, 0.96, 0.90), dtype=np.float64)
    ground_bgr = np.asarray((0.46, 0.36, 0.30), dtype=np.float64)
    hemi_light = (1.0 - hemi) * ground_bgr + hemi * sky_bgr

    key_dir = np.asarray((0.32, 0.55, -0.77), dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.asarray((-0.45, -0.18, -0.87), dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)
    n_up = np.column_stack((n[:, 0], ny[:, 0], n[:, 2]))
    ndotl = np.maximum(n_up @ key_dir, 0.0)[:, None]
    ndotl2 = np.maximum(n_up @ fill_dir, 0.0)[:, None]

    half_vec = key_dir + np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    half_vec /= np.linalg.norm(half_vec)
    spec = (np.maximum(n_up @ half_vec, 0.0) ** 12)[:, None] * 0.14

    base = np.asarray(color, dtype=np.float64).reshape(1, 3)
    lit = base * (0.44 * hemi_light + 0.56 * ndotl + 0.14 * ndotl2) + spec * np.asarray((255.0, 245.0, 235.0))
    return np.clip(lit, 0.0, 255.0).astype(np.int32)


def _scale_bgr(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(255, round(color[0] * factor)))),
        int(max(0, min(255, round(color[1] * factor)))),
        int(max(0, min(255, round(color[2] * factor)))),
    )


def _blend_convex_poly_roi(canvas: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    """Blend a single convex polygon onto ``canvas`` using only its tight bounding-box ROI."""
    h, w = canvas.shape[:2]
    x0 = max(0, int(pts[:, 0].min()) - 1)
    y0 = max(0, int(pts[:, 1].min()) - 1)
    x1 = min(w, int(pts[:, 0].max()) + 2)
    y1 = min(h, int(pts[:, 1].max()) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    layer = roi.copy()
    local_pts = pts - np.asarray((x0, y0), dtype=np.int32)
    cv2.fillConvexPoly(layer, local_pts, color, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, roi)


def _flush_scene_queue(canvas: np.ndarray, queue: list[tuple[float, int, str, tuple]],
                       depth_range: tuple[float, float] | None = None) -> None:
    """Rasterize all 3D primitives in unified back-to-front view-space Z order."""
    if not queue:
        return
    queue.sort(key=lambda item: (-item[0], item[1]))
    z_lo, z_span = (0.0, 0.0)
    if depth_range is not None:
        z_lo = float(depth_range[0])
        z_span = max(0.0, float(depth_range[1]) - z_lo)
    for z_val, _, kind, payload in queue:
        if kind == "tri":
            pts, color, alpha = payload
            if alpha >= 0.999:
                cv2.fillConvexPoly(canvas, pts, color, cv2.LINE_AA)
            else:
                _blend_convex_poly_roi(canvas, pts, color, alpha)
        elif kind == "line":
            pa, pb, color, thickness, cue = payload
            if cue and z_span > 1e-4:
                t = max(0.0, min(1.0, (z_val - z_lo) / z_span))
                color = _scale_bgr(color, 1.04 - 0.18 * t)
            cv2.line(canvas, pa, pb, color, thickness, cv2.LINE_AA)
        elif kind == "dot":
            center, radius, color = payload
            cv2.circle(canvas, center, radius, color, -1, cv2.LINE_AA)


def _draw_floor_shadows(canvas: np.ndarray, floor: dict[str, np.ndarray], view: dict[str, np.ndarray | float],
                        targets: list[tuple[np.ndarray, float, tuple[int, int, int]]]) -> None:
    """Project subtle perspective-correct contact shadows, floor rings, and faint plumb lines."""
    origin = np.asarray(floor["origin"], dtype=np.float64)
    up = np.asarray(floor["up"], dtype=np.float64)
    h1 = np.asarray(floor["h1"], dtype=np.float64)
    h2 = np.asarray(floor["h2"], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    dims = (canvas.shape[1], canvas.shape[0])
    ring_layer = canvas.copy()
    line_layer = canvas.copy()
    has_rings = False
    has_lines = False
    for world_pt, radius, tint_bgr in targets:
        if world_pt is None or not np.isfinite(world_pt).all():
            continue
        height_above = float(np.dot(world_pt - origin, up))
        if not np.isfinite(height_above):
            continue
        shadow_center = world_pt - up * height_above
        ring = shadow_center + radius * (cos_a * h1 + sin_a * h2)
        pixels, _, valid, _ = _project_view(ring, view, dims)
        if valid.all():
            pts = np.rint(pixels).astype(np.int32)
            _blend_convex_poly_roi(canvas, pts, SHADOW_COLOR, 0.40)
            cv2.polylines(ring_layer, [pts], True, tint_bgr, 1, cv2.LINE_AA)
            has_rings = True
        drop_px, _, drop_ok, _ = _project_view(np.vstack((shadow_center, world_pt)), view, dims)
        if drop_ok.all():
            p0 = tuple(np.rint(drop_px[0]).astype(int))
            p1 = tuple(np.rint(drop_px[1]).astype(int))
            cv2.line(line_layer, p0, p1, tint_bgr, 1, cv2.LINE_AA)
            has_lines = True
    if has_rings:
        cv2.addWeighted(ring_layer, 0.28, canvas, 0.72, 0.0, canvas)
    if has_lines:
        cv2.addWeighted(line_layer, 0.16, canvas, 0.84, 0.0, canvas)


def _draw_mesh_pixels(canvas: np.ndarray, pixels: np.ndarray, view_xyz: np.ndarray, faces: np.ndarray,
                      color: tuple[int, int, int], alpha: float = 0.55, edges: bool = False,
                      y_up: bool = True, queue: list[tuple[float, int, str, tuple]] | None = None) -> int:
    """Draw a depth-ordered shaded mesh body using Gallery hemisphere + key lighting.

    ``alpha=1`` gives an opaque surface without copying the canvas when ``edges=False``.
    When ``queue`` is provided, triangles are appended to the unified Z-depth queue
    for interleaved occlusion against other 3D objects.
    """
    height, width = canvas.shape[:2]
    pixels = np.asarray(pixels, dtype=np.float64)
    xyz = np.asarray(view_xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    finite_vertices = np.isfinite(pixels).all(axis=1) & np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-5)
    face_valid = finite_vertices[faces].all(axis=1)
    selected = faces[face_valid]
    if not len(selected):
        return 0
    tri_px = pixels[selected]
    inside = (
        (tri_px[:, :, 0].max(axis=1) >= -width)
        & (tri_px[:, :, 0].min(axis=1) <= width * 2)
        & (tri_px[:, :, 1].max(axis=1) >= -height)
        & (tri_px[:, :, 1].min(axis=1) <= height * 2)
    )
    selected = selected[inside]
    if not len(selected):
        return 0
    triangle_depth = xyz[selected, 2].mean(axis=1)
    order = np.argsort(triangle_depth)[::-1]
    selected = selected[order]
    triangle_depth = triangle_depth[order]
    triangles = np.rint(pixels[selected]).astype(np.int32)
    colors = _shade_mesh_triangles(xyz, selected, color, y_up=y_up)
    if queue is not None:
        drawn = 0
        for depth, triangle, shaded in zip(triangle_depth, triangles, colors):
            if abs(float(cv2.contourArea(triangle))) < 0.15:
                continue
            queue.append((float(depth), 0, "tri", (triangle, (int(shaded[0]), int(shaded[1]), int(shaded[2])), float(alpha))))
            drawn += 1
        return drawn
    opaque = alpha >= 0.999
    mesh_layer = canvas if opaque else canvas.copy()
    edge_layer = canvas.copy() if edges else None
    drawn = 0
    for triangle, shaded in zip(triangles, colors):
        area = abs(float(cv2.contourArea(triangle)))
        if area < 0.15:
            continue
        cv2.fillConvexPoly(mesh_layer, triangle, (int(shaded[0]), int(shaded[1]), int(shaded[2])), cv2.LINE_AA)
        if edges:
            cv2.polylines(edge_layer, [triangle], True, HALO_COLOR, 1, cv2.LINE_AA)
        drawn += 1
    if drawn:
        if not opaque:
            cv2.addWeighted(mesh_layer, alpha, canvas, 1.0 - alpha, 0.0, canvas)
        if edges:
            cv2.addWeighted(edge_layer, 0.75, canvas, 0.25, 0.0, canvas)
    return drawn


def _draw_source_skeleton(canvas: np.ndarray, joints_px: np.ndarray, color: tuple[int, int, int],
                          *, draw_palm: bool = False) -> None:
    """Draw Gallery 21-joint hand skeleton in 3 clean passes (optional palm fill -> halos -> bones -> white dots)."""
    height, width = canvas.shape[:2]
    if draw_palm:
        palm = joints_px[list(PALM_RING)]
        if np.isfinite(palm).all():
            in_bounds = (
                (palm[:, 0] >= -80) & (palm[:, 0] <= width + 80)
                & (palm[:, 1] >= -80) & (palm[:, 1] <= height + 80)
            )
            if in_bounds.all():
                palm_pts = np.rint(palm).astype(np.int32)
                hull = cv2.convexHull(palm_pts).reshape(-1, 2)
                if len(hull) >= 3 and abs(float(cv2.contourArea(hull))) >= 1.0:
                    _blend_convex_poly_roi(canvas, hull, color, 0.28)
    unit = max(1.2, min(width, height) / 520.0)
    halo_w = max(3, int(round(unit * 3.4)))
    bone_w = max(2, int(round(unit * 1.8)))
    dot_halo = max(3, int(round(unit * 2.1)))
    dot_core = max(2, int(round(unit * 1.25)))
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for a, b in HAND_EDGES:
        pa, pb = joints_px[a], joints_px[b]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        xa, ya = int(round(float(pa[0]))), int(round(float(pa[1])))
        xb, yb = int(round(float(pb[0]))), int(round(float(pb[1])))
        if -80 <= xa <= width + 80 and -80 <= xb <= width + 80 and -80 <= ya <= height + 80 and -80 <= yb <= height + 80:
            segments.append(((xa, ya), (xb, yb)))
    pts: list[tuple[int, int]] = []
    for point in joints_px:
        if not np.isfinite(point).all():
            continue
        x, y = int(round(float(point[0]))), int(round(float(point[1])))
        if 0 <= x < width and 0 <= y < height:
            pts.append((x, y))
    for pa, pb in segments:
        cv2.line(canvas, pa, pb, HALO_COLOR, halo_w, cv2.LINE_AA)
    for pa, pb in segments:
        cv2.line(canvas, pa, pb, color, bone_w, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, dot_halo, HALO_COLOR, -1, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, dot_core, KEYPOINT_COLOR, -1, cv2.LINE_AA)


def _draw_view_line(canvas: np.ndarray, world_points: np.ndarray, view: dict[str, np.ndarray | float],
                    color: tuple[int, int, int], thickness: int = 2,
                    queue: list[tuple[float, int, str, tuple]] | None = None,
                    depth_cue: bool = False) -> None:
    pixels, depth, valid, _ = _project_view(world_points, view, (canvas.shape[1], canvas.shape[0]))
    for index in range(len(pixels) - 1):
        if not (valid[index] and valid[index + 1]):
            continue
        a = tuple(np.rint(pixels[index]).astype(int))
        b = tuple(np.rint(pixels[index + 1]).astype(int))
        if queue is not None:
            z_mid = 0.5 * (float(depth[index]) + float(depth[index + 1]))
            queue.append((z_mid, 1, "line", (a, b, color, thickness, depth_cue)))
        else:
            cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)


def _draw_world_skeleton(canvas: np.ndarray, joints_world: np.ndarray, view: dict[str, np.ndarray | float],
                         color: tuple[int, int, int], *, draw_palm: bool = False,
                         queue: list[tuple[float, int, str, tuple]] | None = None) -> None:
    """Draw Gallery 21-joint 3D hand skeleton in 3 clean passes (halos -> bones -> white dots).

    When ``queue`` is supplied, primitives use a small surface bias (``-0.020..-0.024m``)
    so each hand's skeleton sits cleanly over its own MANO mesh while still being
    occluded by any object genuinely closer to the observer.
    """
    pixels, depth, valid, _ = _project_view(joints_world, view, (canvas.shape[1], canvas.shape[0]))
    bone_w = 3 if draw_palm else 2
    halo_w = bone_w + 2
    if queue is not None:
        if draw_palm and all(valid[idx] for idx in PALM_RING):
            palm_pts = np.rint(pixels[list(PALM_RING)]).astype(np.int32)
            palm_z = float(depth[list(PALM_RING)].mean()) + 0.004
            queue.append((palm_z, 0, "tri", (palm_pts, color, 0.36)))
        for a, b in HAND_EDGES:
            if not (valid[a] and valid[b]):
                continue
            pa = tuple(np.rint(pixels[a]).astype(int))
            pb = tuple(np.rint(pixels[b]).astype(int))
            z_mid = 0.5 * (float(depth[a]) + float(depth[b]))
            queue.append((z_mid - 0.020, 1, "line", (pa, pb, HALO_COLOR, halo_w, False)))
            queue.append((z_mid - 0.022, 3, "line", (pa, pb, color, bone_w, False)))
        for idx in range(len(pixels)):
            if not valid[idx]:
                continue
            pt = tuple(np.rint(pixels[idx]).astype(int))
            zj = float(depth[idx])
            queue.append((zj - 0.0205, 2, "dot", (pt, 3, HALO_COLOR)))
            queue.append((zj - 0.0225, 4, "dot", (pt, 2, color)))
            queue.append((zj - 0.0240, 5, "dot", (pt, 1, KEYPOINT_COLOR)))
        return

    if draw_palm and all(valid[idx] for idx in PALM_RING):
        poly = np.rint(pixels[list(PALM_RING)]).astype(np.int32)
        _blend_convex_poly_roi(canvas, poly, color, 0.36)
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for a, b in HAND_EDGES:
        if valid[a] and valid[b]:
            segments.append((tuple(np.rint(pixels[a]).astype(int)), tuple(np.rint(pixels[b]).astype(int))))
    pts = [tuple(np.rint(pixels[idx]).astype(int)) for idx in range(len(pixels)) if valid[idx]]
    for pa, pb in segments:
        cv2.line(canvas, pa, pb, HALO_COLOR, halo_w, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 3, HALO_COLOR, -1, cv2.LINE_AA)
    for pa, pb in segments:
        cv2.line(canvas, pa, pb, color, bone_w, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 2, color, -1, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 1, KEYPOINT_COLOR, -1, cv2.LINE_AA)


def _camera_frustum_hull() -> np.ndarray:
    """Camera origin + compact Gallery frustum corners in camera RDF coordinates."""
    return np.vstack((np.zeros((1, 3), dtype=np.float64), _FRUSTUM_CORNERS))


def _draw_camera_frustum(canvas: np.ndarray, pose: np.ndarray, view: dict[str, np.ndarray | float],
                         queue: list[tuple[float, int, str, tuple]] | None = None) -> None:
    """Draw Gallery camera frustum with translucent faces, subdivided depth-sorted edges, and optical dot."""
    rotation = np.asarray(pose[:3, :3], dtype=np.float64)
    center = np.asarray(pose[:3, 3], dtype=np.float64)
    corners_world = (rotation @ _FRUSTUM_CORNERS.T).T + center
    dims = (canvas.shape[1], canvas.shape[0])
    target_queue = queue if queue is not None else []
    pixels, depth, valid, xyz = _project_view(corners_world, view, dims)

    # Translucent #385A8A side & rear frustum faces (front lens aperture remains open).
    for tri_idx in _FRUSTUM_FACES:
        if not valid[tri_idx].all():
            continue
        pts = np.rint(pixels[tri_idx]).astype(np.int32)
        if abs(float(cv2.contourArea(pts))) < 0.15:
            continue
        n = np.cross(xyz[tri_idx[1]] - xyz[tri_idx[0]], xyz[tri_idx[2]] - xyz[tri_idx[0]])
        n_norm = float(np.linalg.norm(n))
        facing = abs(float(n[2])) / max(n_norm, 1e-8)
        face_col = _scale_bgr(CAMERA_FACE_COLOR, 0.78 + 0.36 * facing)
        z_tri = float(depth[tri_idx].mean())
        target_queue.append((z_tri, 0, "tri", (pts, face_col, 0.16)))

    # Subdivided edges (10 segments/edge) so closer hands cleanly clip occluded edge portions.
    front_th = 2 if dims[0] >= 420 else 1
    ts = np.linspace(0.0, 1.0, _FRUSTUM_SUBDIVS + 1)[:, None]
    for edges_group, edge_col, edge_th in (
        (_FRUSTUM_REAR_EDGES, CAMERA_REAR_COLOR, 1),
        (_FRUSTUM_FRONT_EDGES, CAMERA_COLOR, front_th),
    ):
        for a, b in edges_group:
            seg_world = corners_world[a] * (1.0 - ts) + corners_world[b] * ts
            seg_px, seg_z, seg_ok, _ = _project_view(seg_world, view, dims)
            for k in range(_FRUSTUM_SUBDIVS):
                if not (seg_ok[k] and seg_ok[k + 1]):
                    continue
                pa = tuple(np.rint(seg_px[k]).astype(int))
                pb = tuple(np.rint(seg_px[k + 1]).astype(int))
                z_mid = 0.5 * (float(seg_z[k]) + float(seg_z[k + 1])) - 0.002
                target_queue.append((z_mid, 2, "line", (pa, pb, edge_col, edge_th, True)))

    # Crisp optical center dot at camera origin + short forward gaze tick.
    gaze_pts = np.vstack((center, center + rotation[:, 2] * 0.036))
    g_px, g_z, g_ok, _ = _project_view(gaze_pts, view, dims)
    if g_ok[0]:
        c_pt = tuple(np.rint(g_px[0]).astype(int))
        target_queue.append((float(g_z[0]) - 0.003, 3, "dot", (c_pt, 3, CAMERA_OPTICAL_COLOR)))
        if g_ok[1]:
            g_pt = tuple(np.rint(g_px[1]).astype(int))
            target_queue.append((0.5 * (float(g_z[0]) + float(g_z[1])) - 0.0025, 2, "line", (c_pt, g_pt, CAMERA_COLOR, 1, False)))

    if queue is None:
        _flush_scene_queue(canvas, target_queue)


def _build_cinema_camera(s: float = 0.07) -> tuple[np.ndarray, np.ndarray]:
    """Return the detailed RDF cinema-camera mesh used by the RRD spatial view."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_box(cx: float, cy: float, cz: float, w: float, h: float, d: float) -> None:
        base = len(verts)
        for dx, dy, dz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            verts.append([cx + dx * w / 2, cy + dy * h / 2, cz + dz * d / 2])
        for face in ((0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
                     (0, 4, 5), (0, 5, 1), (2, 6, 7), (2, 7, 3),
                     (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)):
            faces.append([base + index for index in face])

    def add_cylinder(cx: float, cy: float, cz: float, radius: float, length: float,
                     n: int = 16, axis: str = "z") -> None:
        base = len(verts)
        for index in range(n):
            angle = 2 * np.pi * index / n
            if axis == "z":
                verts.extend(([cx + radius * np.cos(angle), cy + radius * np.sin(angle), cz],
                              [cx + radius * np.cos(angle), cy + radius * np.sin(angle), cz + length]))
            else:
                verts.extend(([cx + radius * np.cos(angle), cy, cz + radius * np.sin(angle)],
                              [cx + radius * np.cos(angle), cy + length, cz + radius * np.sin(angle)]))
        for index in range(n):
            nxt = (index + 1) % n
            faces.extend(([base + 2 * index, base + 2 * nxt, base + 2 * nxt + 1],
                          [base + 2 * index, base + 2 * nxt + 1, base + 2 * index + 1]))

    add_box(0, 0, 0, s * 1.4, s * 0.9, s * 0.8)
    add_box(0, -s * 0.55, -s * 0.1, s * 0.8, s * 0.15, s * 0.5)
    add_box(-s * 0.35, -s * 0.48, -s * 0.1, s * 0.08, s * 0.12, s * 0.3)
    add_box(s * 0.35, -s * 0.48, -s * 0.1, s * 0.08, s * 0.12, s * 0.3)
    add_cylinder(0, 0, s * 0.4, s * 0.45, s * 0.35, n=20)
    add_cylinder(0, 0, s * 0.4 + s * 0.35, s * 0.48, s * 0.06, n=20)
    add_box(0, -s * 0.15, -s * 0.5, s * 0.5, s * 0.35, s * 0.2)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _camera_marker_points(pose: np.ndarray, scale: float = 0.032) -> tuple[np.ndarray, list[tuple[int, int]]]:
    center = np.asarray(pose[:3, 3], dtype=np.float64)
    rotation = np.asarray(pose[:3, :3], dtype=np.float64)
    x_axis, down_axis, forward = rotation[:, 0], rotation[:, 1], rotation[:, 2]
    front = center + forward * scale
    half_w, half_h = scale * 0.60, scale * 0.42
    corners = np.asarray((
        front + x_axis * half_w + down_axis * half_h,
        front - x_axis * half_w + down_axis * half_h,
        front - x_axis * half_w - down_axis * half_h,
        front + x_axis * half_w - down_axis * half_h,
    ))
    points = np.vstack((center, corners, center + x_axis * scale, center + down_axis * scale, center + forward * scale * 1.35))
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1), (0, 5), (0, 6), (0, 7)]
    return points, edges


def _draw_camera_marker(canvas: np.ndarray, pose: np.ndarray, view: dict[str, np.ndarray | float]) -> None:
    points, edges = _camera_marker_points(pose)
    pixels, _, valid, _ = _project_view(points, view, (canvas.shape[1], canvas.shape[0]))
    for a, b in edges:
        if not (valid[a] and valid[b]):
            continue
        color = AXIS_COLORS.get((a, b), CAMERA_COLOR)
        pa, pb = tuple(np.rint(pixels[a]).astype(int)), tuple(np.rint(pixels[b]).astype(int))
        # Keep the camera marker subordinate to the dark body, while making
        # the three short RGB direction arrows legible at the camera origin.
        width = 3 if (a, b) in AXIS_COLORS else 2
        cv2.arrowedLine(canvas, pa, pb, color, width, cv2.LINE_AA, tipLength=0.28)


def _trajectory_upto(centers: np.ndarray, frame_index: int) -> np.ndarray:
    """Camera path from the clip start up to and including the current frame.

    The RRD spatial view logs the trail as a static strip of every valid pose,
    but a per-frame raster must accumulate: drawing the whole clip at frame 0
    would show the camera walking along a path it has not taken yet, and would
    also make the final-frame picture of a short clip identical to its opening
    frame. Points after `frame_index` are dropped, not skipped, so the polyline
    still terminates exactly at the current camera body.
    """
    end = int(np.clip(frame_index + 1, 0, len(centers)))
    past = np.asarray(centers[:end], dtype=np.float64)
    return past[np.isfinite(past).all(axis=1)]


def _look_at_view(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> dict[str, np.ndarray]:
    """Build an orthonormal right-handed basis that looks from `eye` at `target`.

    `up_hint` is projected onto the plane perpendicular to the view direction, so
    the basis stays orthonormal and (right, up, forward) is a genuine camera
    frame rather than a permuted copy of the source camera axes. A view that is
    not rigid -- axes permuted, or the eye moved along a non-forward axis while
    the basis is held fixed -- is an oblique projection: it shears the scene and
    can invert the on-screen left/right order of the subjects, which is exactly
    how a left hand ends up drawn to the right of a right hand.
    """
    forward = _normalize(np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64), np.asarray([0.0, 0.0, 1.0]))
    hint = np.asarray(up_hint, dtype=np.float64)
    hint = hint - forward * float(np.dot(hint, forward))
    if float(np.linalg.norm(hint)) < 1e-6:
        fallback = np.asarray([0.0, 0.0, 1.0]) if abs(float(forward[2])) < 0.9 else np.asarray([1.0, 0.0, 0.0])
        hint = fallback - forward * float(np.dot(fallback, forward))
    up = _normalize(hint, np.asarray([0.0, 0.0, 1.0]))
    # right = cross(forward, up) is the screen-right axis for this renderer: the
    # projector maps +x to `right` and flips the `up` component into pixel-y
    # (camera convention, y down). With up = -down_cam that yields camera +x at
    # the camera origin, so the world pane agrees with the video pane instead of
    # being mirrored left/right. The reverse order, cross(up, forward), produces
    # camera -x and inverts every left/right relationship on screen.
    right = _normalize(np.cross(forward, up), np.asarray([1.0, 0.0, 0.0]))
    up = _normalize(np.cross(right, forward), up)
    return {"right": right, "up": up, "forward": forward}


def _clip_scene_points(poses: np.ndarray, pose_valid: np.ndarray, joints: list[np.ndarray],
                       cam_verts: np.ndarray) -> np.ndarray:
    """Every world point the fixed observer must keep in frame, for the whole clip.

    Union of the camera-body hull of each valid pose and all finite hand joints.
    Computed once so the observer can be placed from the full traverse instead
    of re-aiming per frame.
    """
    chunks: list[np.ndarray] = []
    for index in np.flatnonzero(pose_valid):
        pose = np.asarray(poses[index], dtype=np.float64)
        if not np.isfinite(pose).all():
            continue
        chunks.append((pose[:3, :3] @ cam_verts.T).T + pose[:3, 3])
    for side in range(len(joints)):
        rows = np.asarray(joints[side], dtype=np.float64).reshape(-1, 21, 3)
        chunks.append(rows[np.isfinite(rows).all(axis=(1, 2))].reshape(-1, 3))
    chunks = [chunk for chunk in chunks if len(chunk)]
    return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float64)


def _frame_extent(points: np.ndarray,
                  view: dict[str, np.ndarray | float]) -> tuple[float, float, float, float] | None:
    """Projected bounds of `points` in normalised pinhole coordinates."""
    if not len(points):
        return None
    xyz = _view_coordinates(points, view)
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-5)
    if not valid.any():
        return None
    nx = xyz[valid, 0] / xyz[valid, 2]
    ny = xyz[valid, 1] / xyz[valid, 2]
    return float(nx.min()), float(nx.max()), float(ny.min()), float(ny.max())


def _fit_focal(points: np.ndarray, view: dict[str, np.ndarray | float],
               width: int, height: int, margin: float,
               cx0: float | None = None, cy0: float | None = None) -> float:
    """Largest focal length that keeps every point `margin` px inside the pane.

    The principal point (cx0, cy0) is NOT the pane centre -- the spatial view
    sits slightly low (cy = 0.54h) so the floor grid reads -- and the scene is
    not centred on it either when the observer lags a moving camera. Each
    point therefore gets its own budget: the pixel distance from the principal
    point to the edge on its side, divided by its normalised coordinate.
    """
    extent = _frame_extent(points, view)
    if extent is None:
        return float(min(width, height))
    x_min, x_max, y_min, y_max = extent
    cx0 = width * 0.5 if cx0 is None else float(cx0)
    cy0 = height * 0.54 if cy0 is None else float(cy0)
    budgets = [float(min(width, height))]
    for coordinate, room in ((x_max, width - margin - cx0), (-x_min, cx0 - margin),
                             (-y_min, height - margin - cy0), (y_max, cy0 - margin)):
        # Pixel-y is flipped: a positive normalised y goes UP the pane, toward
        # the top edge whose room is cy0 - margin.
        if coordinate > 1e-9:
            budgets.append(max(room, 1.0) / coordinate)
    return float(min(budgets))


def _gaussian_smooth(values: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along axis 0 with edge-value padding.

    Offline rendering has the whole clip, so a symmetric kernel is used: no lag,
    no overshoot, and a clip shorter than the kernel collapses to a near-constant
    track, which is what a static scene should produce.
    """
    values = np.asarray(values, dtype=np.float64)
    if sigma_frames <= 0.0 or len(values) < 2:
        return values.copy()
    radius = max(1, int(math.ceil(3.0 * sigma_frames)))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_frames) ** 2)
    taps /= taps.sum()
    flat = values.reshape(len(values), -1)
    padded = np.pad(flat, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(flat)
    for column in range(flat.shape[1]):
        out[:, column] = np.convolve(padded[:, column], taps, mode="valid")
    return out.reshape(values.shape)


def _rolling_extreme(values: np.ndarray, radius: int, maximum: bool) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    radius = max(0, int(radius))
    padded = np.pad(values, (radius, radius), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    return windows.max(axis=1) if maximum else windows.min(axis=1)


def _deadband_follow(values: np.ndarray, deadband: float) -> np.ndarray:
    """Backlash follower: the output only moves once the input has left a ball
    of radius `deadband` around it, and then only by the overshoot.

    Jitter whose amplitude stays inside the band therefore produces exactly
    zero output motion, while a sustained move is followed at the input's own
    velocity, lagging by one band radius.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    if not len(values):
        return out
    current = values[0].copy()
    for index, value in enumerate(values):
        delta = value - current
        distance = float(np.linalg.norm(delta))
        if distance > deadband:
            current = value - delta * (deadband / distance)
        out[index] = current
    return out


def _slew_limit(values: np.ndarray, max_step: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    if not len(values):
        return out
    current = values[0].copy()
    for index, value in enumerate(values):
        delta = value - current
        distance = float(np.linalg.norm(delta))
        if distance > max_step:
            delta *= max_step / distance
        current = current + delta
        out[index] = current
    return out


def _fill_invalid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Hold the nearest valid sample across invalid frames (axis 0)."""
    values = np.asarray(values, dtype=np.float64).copy()
    valid = np.asarray(valid, dtype=bool)
    if valid.all():
        return values
    if not valid.any():
        return np.zeros_like(values)
    indices = np.arange(len(values))
    good = indices[valid]
    nearest = good[np.clip(np.searchsorted(good, indices), 0, len(good) - 1)]
    previous = good[np.clip(np.searchsorted(good, indices, side="right") - 1, 0, len(good) - 1)]
    pick = np.where(np.abs(nearest - indices) <= np.abs(indices - previous), nearest, previous)
    return values[pick]


def _estimate_world_up(poses: np.ndarray, pose_valid: np.ndarray,
                       world_up: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, object]]:
    """World-up (gravity) direction in the product world frame.

    The product world is the first camera frame and carries no gravity. A
    head-mounted camera keeps its right axis (+x) close to horizontal, so
    world-up is the direction most orthogonal to every right axis in the clip:
    the smallest-eigenvalue eigenvector of sum(r r^T). That is well-conditioned
    only when the heading varies; with little yaw the two smallest eigenvalues
    are close and the up vector is ambiguous within the plane perpendicular to
    the mean right axis. The fallback then takes the camera's -down axis in
    that plane and tilts it by the assumed head pitch so that the camera looks
    forward-down at a work surface.
    """
    rotations = np.asarray(poses, dtype=np.float64)[np.asarray(pose_valid, dtype=bool)][:, :3, :3]
    rotations = rotations[np.isfinite(rotations).all(axis=(1, 2))]
    if not len(rotations):
        rotations = np.eye(3, dtype=np.float64)[None]
    rights = rotations[:, :, 0]
    downs = rotations[:, :, 1]
    forwards = rotations[:, :, 2]
    mean_right = _normalize(rights.mean(axis=0), np.asarray([1.0, 0.0, 0.0]))
    mean_down = _normalize(downs.mean(axis=0), np.asarray([0.0, 1.0, 0.0]))
    mean_forward = _normalize(forwards.mean(axis=0), np.asarray([0.0, 0.0, 1.0]))
    if world_up is not None:
        up = _normalize(world_up, np.asarray([0.0, -1.0, 0.0]))
        return up, {"branch": "given", "eigen_ratio": float("nan"), "eigenvalues": [float("nan")] * 3}

    scatter = rights.T @ rights
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    # The ratio floor is relative to the largest eigenvalue (~ frame count):
    # a single pose or a perfectly rigid clip has two eigenvalues at round-off,
    # and their quotient is noise, not conditioning.
    smallest = max(float(eigenvalues[0]), 1e-4 * max(float(eigenvalues[2]), 1e-12))
    ratio = float(eigenvalues[1]) / smallest
    spread = float(eigenvalues[1]) / max(float(eigenvalues[2]), 1e-12)
    # Trust the smallest eigenvector only when:
    # 1. lambda_1 / max(lambda_0, 1e-4 * lambda_2) >= 4.0 (yaw spread exceeds roll residual);
    # 2. lambda_1 / lambda_2 >= 0.015 (minimum rotational excitation; rejects near-stationary
    #    clips where tiny roll wobble inflates `ratio`);
    # 3. signed head pitch in [-75 deg, +15 deg] (OpenCV RDF: looking down gives negative
    #    dot(up, mean_forward); rejects optical-axis collapse pointing up at the ceiling);
    # 4. horizontal heading yaw circular variance around `candidate` >= 0.012 (distinguishes
    #    real heading yaw from roll around the optical axis).
    candidate = _normalize(eigenvectors[:, 0], -mean_down)
    if float(np.dot(candidate, mean_down)) > 0.0:
        candidate = -candidate
    forward_up_dot = max(-1.0, min(1.0, float(np.dot(candidate, mean_forward))))
    signed_up_pitch = math.degrees(math.asin(forward_up_dot))
    horiz = forwards - np.outer(forwards @ candidate, candidate)
    horiz_norms = np.linalg.norm(horiz, axis=1)
    valid_horiz = horiz_norms > 1e-3
    if bool(np.any(valid_horiz)):
        unit_horiz = horiz[valid_horiz] / horiz_norms[valid_horiz, None]
        yaw_variance = float(1.0 - np.linalg.norm(unit_horiz.mean(axis=0)))
    else:
        yaw_variance = 0.0
    if (
        ratio >= 4.0
        and spread >= 0.015
        and -75.0 <= signed_up_pitch <= 15.0
        and yaw_variance >= 0.012
    ):
        up = candidate
        branch = "eigen"
    else:
        base = -mean_down - mean_right * float(np.dot(-mean_down, mean_right))
        base = _normalize(base, -mean_down)
        pitch = math.radians(_FALLBACK_HEAD_PITCH_DEG)
        candidates = []
        for sign in (1.0, -1.0):
            rotated = base * math.cos(sign * pitch) + np.cross(mean_right, base) * math.sin(sign * pitch) \
                + mean_right * float(np.dot(mean_right, base)) * (1.0 - math.cos(sign * pitch))
            candidates.append(_normalize(rotated, base))
        # Forward-down: the camera forward has a negative component along up.
        up = min(candidates, key=lambda candidate: float(np.dot(candidate, mean_forward)))
        branch = "fallback"
    return up, {
        "branch": branch,
        "eigen_ratio": ratio,
        "eigen_spread": spread,
        "signed_up_pitch_deg": signed_up_pitch,
        "yaw_variance": yaw_variance,
        "eigenvalues": [float(v) for v in eigenvalues],
    }


def _horizontal_basis(up: np.ndarray, forward_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two horizontal unit axes (h1 along the hint's horizontal part, h2 = up x h1)."""
    h1 = np.asarray(forward_hint, dtype=np.float64) - up * float(np.dot(forward_hint, up))
    if float(np.linalg.norm(h1)) < 1e-6:
        seed = np.asarray([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.9 else np.asarray([0.0, 0.0, 1.0])
        h1 = seed - up * float(np.dot(seed, up))
    h1 = _normalize(h1, np.asarray([0.0, 0.0, 1.0]))
    h2 = _normalize(np.cross(up, h1), np.asarray([1.0, 0.0, 0.0]))
    return h1, h2


def _rotate_about(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _normalize(axis, np.asarray([0.0, 0.0, 1.0]))
    return (vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle)
            + axis * float(np.dot(axis, vector)) * (1.0 - math.cos(angle)))


def _floor_plane(points: np.ndarray, up: np.ndarray, forward_hint: np.ndarray) -> dict[str, np.ndarray]:
    """Level floor: perpendicular to `up`, _FLOOR_DROP_M below the lowest scene point."""
    h1, h2 = _horizontal_basis(up, forward_hint)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        points = np.zeros((1, 3), dtype=np.float64)
    heights = points @ up
    centre = np.median(points, axis=0)
    origin = centre - up * float(np.dot(centre, up)) + up * (float(heights.min()) - _FLOOR_DROP_M)
    return {"origin": origin, "h1": h1, "h2": h2, "up": np.asarray(up, dtype=np.float64)}


def _follow_view_track(poses: np.ndarray, pose_valid: np.ndarray, joints: list[np.ndarray],
                       cam_verts: np.ndarray, width: int, height: int, fps: float = 30.0,
                       world_up: np.ndarray | None = None,
                       margin: float = 0.06) -> tuple[list[dict[str, np.ndarray | float] | None], dict[str, object]]:
    """One observer view per frame that follows the camera and hands slowly.

    Everything is solved offline from the whole clip:
    - world-up comes from _estimate_world_up and is the up hint of EVERY frame,
      so the observer never rolls with the ego camera and the floor stays level;
    - the look-at target is the camera-weighted centroid of camera centre and
      hand joints, Gaussian-smoothed (sigma 1.5 s), passed through a 5 cm
      backlash so jitter yields no motion, slew-limited and re-smoothed;
    - the heading is the camera forward projected on the horizontal plane,
      unwrapped, smoothed with sigma 3 s and a 15 deg backlash; the eye sits
      behind that heading, _EYE_AZIMUTH to the side that keeps the hands in
      their video-pane left/right order, _EYE_ELEVATION above horizontal;
    - the standoff follows the smoothed scene extent within the fixed band and
      the focal is only shortened (smoothly) when the scene would leave the
      frame at the nominal field of view.
    Returns per-frame views (None where the pose is invalid) and a report dict.
    """
    poses = np.asarray(poses, dtype=np.float64)
    pose_valid = np.asarray(pose_valid, dtype=bool) & np.isfinite(poses).all(axis=(1, 2))
    count = len(poses)
    fps = float(fps) if np.isfinite(fps) and fps > 0 else 30.0
    up, gravity = _estimate_world_up(poses, pose_valid, world_up)

    centres = poses[:, :3, 3]
    forwards = poses[:, :3, 2]
    hand_means = np.full((count, len(joints), 3), np.nan, dtype=np.float64)
    hand_valid = np.zeros((count, len(joints)), dtype=bool)
    for side in range(len(joints)):
        rows = np.asarray(joints[side], dtype=np.float64).reshape(count, -1, 3)
        hand_valid[:, side] = np.isfinite(rows).all(axis=(1, 2))
        hand_means[hand_valid[:, side], side] = rows[hand_valid[:, side]].mean(axis=1)

    # Anchor: camera weight 2, each hand weight 1. A hand that drops out of
    # the annotation keeps its last camera-relative offset instead of leaving
    # the centroid, so visibility flicker cannot yank the observer.
    anchor = np.zeros((count, 3), dtype=np.float64)
    offsets = np.zeros((count, len(joints), 3), dtype=np.float64)
    for side in range(len(joints)):
        seen = hand_valid[:, side] & pose_valid
        if not seen.any():
            continue
        offsets[seen, side] = hand_means[seen, side] - centres[seen]
        offsets[:, side] = _fill_invalid(offsets[:, side], seen)
    hands_present = [side for side in range(len(joints)) if (hand_valid[:, side] & pose_valid).any()]
    for index in range(count):
        if not pose_valid[index]:
            continue
        weighted = [(2.0, centres[index])] + [(1.0, centres[index] + offsets[index, side]) for side in hands_present]
        total = sum(weight for weight, _ in weighted)
        anchor[index] = sum(weight * point for weight, point in weighted) / total
    anchor = _fill_invalid(anchor, pose_valid)
    target = _gaussian_smooth(anchor, 1.5 * fps)
    target = _deadband_follow(target, _ANCHOR_DEADBAND_M)
    target = _slew_limit(target, _OBSERVER_MAX_SPEED / fps)
    target = _gaussian_smooth(target, 0.5 * fps)

    # Heading: horizontal camera forward, unwrapped, heavily smoothed.
    h1, h2 = _horizontal_basis(up, _normalize(forwards[pose_valid].mean(axis=0) if pose_valid.any()
                                              else np.asarray([0.0, 0.0, 1.0]), np.asarray([0.0, 0.0, 1.0])))
    forward_filled = _fill_invalid(forwards, pose_valid)
    heading = np.unwrap(np.arctan2(forward_filled @ h2, forward_filled @ h1))
    heading = _gaussian_smooth(heading, 3.0 * fps)
    heading = _deadband_follow(heading[:, None], math.radians(_HEADING_DEADBAND_DEG))[:, 0]
    heading = _gaussian_smooth(heading, 0.5 * fps)

    # Scene extent around the SMOOTHED target (the point the observer looks
    # at), max over +-1.5 s, then smoothed. Measuring it around the raw anchor
    # would ignore the lag of the target behind a walking camera, leaving the
    # focal guard to zoom out hard instead of the standoff growing gently.
    extent = np.zeros(count, dtype=np.float64)
    scene_per_frame: list[np.ndarray] = []
    for index in range(count):
        chunk: list[np.ndarray] = []
        if pose_valid[index]:
            chunk.append((poses[index, :3, :3] @ cam_verts.T).T + centres[index])
            for side in range(len(joints)):
                if hand_valid[index, side]:
                    chunk.append(np.asarray(joints[side][index], dtype=np.float64).reshape(-1, 3))
        points = np.vstack(chunk) if chunk else np.zeros((0, 3), dtype=np.float64)
        scene_per_frame.append(points)
        if len(points):
            extent[index] = float(np.linalg.norm(points - target[index], axis=1).max())
    extent = _fill_invalid(extent, pose_valid)
    extent = _rolling_extreme(extent, int(round(1.5 * fps)), maximum=True)
    extent = _gaussian_smooth(extent, 1.0 * fps)
    # Nominal field of view: focal = short side, so half the usable frame
    # (minus margin) spans 0.5 - margin in normalised coordinates.
    # The extent is a bounding radius; the scene is mostly elongated along the
    # view axis (hands in front of the camera), so 0.75 of the sphere-fit
    # distance frames it with room to spare. The focal guard below widens the
    # field of view smoothly on the rare frames where that is too tight.
    focal_nominal = float(min(width, height))
    usable = 0.5 - margin
    distance = np.clip(0.75 * extent / usable, *_EYE_DISTANCE_RANGE)
    distance = _gaussian_smooth(distance, 1.0 * fps)

    elevation = math.radians(_EYE_ELEVATION)

    def eye_for(index: int, azimuth_sign: float) -> np.ndarray:
        back = -(h1 * math.cos(heading[index]) + h2 * math.sin(heading[index]))
        side_dir = _rotate_about(back, up, azimuth_sign * math.radians(_EYE_AZIMUTH))
        return target[index] + distance[index] * (side_dir * math.cos(elevation) + up * math.sin(elevation))

    def views_for(azimuth_sign: float) -> list[dict[str, np.ndarray | float] | None]:
        result: list[dict[str, np.ndarray | float] | None] = []
        for index in range(count):
            if not pose_valid[index]:
                result.append(None)
                continue
            eye = eye_for(index, azimuth_sign)
            basis = _look_at_view(eye, target[index], up)
            result.append({"eye": eye, "right": basis["right"], "up": basis["up"], "forward": basis["forward"],
                           "focal": focal_nominal, "cx": width * 0.5, "cy": height * 0.54})
        return result

    # Side choice: the observer swings to whichever side keeps the anatomical
    # left hand to the screen-left of the right hand by the widest margin, i.e.
    # the hands neither mirror nor occlude each other. Camera-left (-x) is the
    # established default and wins ties. One side for the whole clip.
    def separation(views: list[dict[str, np.ndarray | float] | None]) -> float:
        gaps: list[float] = []
        for index in range(count):
            view = views[index]
            if view is None or len(joints) < 2 or not hand_valid[index].all():
                continue
            pixels, _, valid, _ = _project_view(hand_means[index], view, (width, height))
            if valid.all():
                gaps.append(float(pixels[1, 0] - pixels[0, 0]))
        return float(np.mean(gaps)) if gaps else 0.0

    candidates = {-1.0: views_for(-1.0), 1.0: views_for(1.0)}
    scores = {sign: separation(views) for sign, views in candidates.items()}
    side = -1.0 if scores[-1.0] >= scores[1.0] - 1e-9 else 1.0
    views = candidates[side]

    # Framing guard: if the nominal focal would clip the scene at some frame,
    # shorten the focal there (rolling-min over +-1.5 s, then smoothed) so the
    # widening is gradual rather than a zoom snap.
    px_margin = margin * min(width, height)
    required = np.full(count, focal_nominal, dtype=np.float64)
    for index in range(count):
        view = views[index]
        if view is None or not len(scene_per_frame[index]):
            continue
        required[index] = min(focal_nominal, _fit_focal(scene_per_frame[index], view, width, height, px_margin,
                                                       width * 0.5, height * 0.54))
    required = _fill_invalid(required, pose_valid)
    focal = _rolling_extreme(required, int(round(1.5 * fps)), maximum=False)
    focal = _gaussian_smooth(focal, 0.5 * fps)
    focal = np.minimum(focal, required)
    for index in range(count):
        if views[index] is not None:
            views[index]["focal"] = float(focal[index])

    scene_points = np.vstack([points for points in scene_per_frame if len(points)]) if any(
        len(points) for points in scene_per_frame) else np.zeros((0, 3), dtype=np.float64)
    report = {
        "up": up,
        "gravity": gravity,
        "floor": _floor_plane(scene_points, up, h1),
        "side": side,
        "anchor": anchor,
        "target": target,
        "heading": heading,
        "distance": distance,
        "focal": focal,
        "eye": np.asarray([view["eye"] if view is not None else np.full(3, np.nan) for view in views]),
    }
    return views, report


def _single_pose_view(pose: np.ndarray, frame_joints: list[np.ndarray], cam_verts: np.ndarray,
                      width: int, height: int) -> tuple[dict[str, np.ndarray | float], dict[str, object]]:
    """Follow view for a one-frame clip (stills and tests)."""
    joints = [np.asarray(hand, dtype=np.float64).reshape(1, -1, 3) for hand in frame_joints]
    views, report = _follow_view_track(np.asarray(pose, dtype=np.float64)[None], np.asarray([True]),
                                       joints, cam_verts, width, height)
    return views[0], report


def _spatial_background(width: int, height: int) -> np.ndarray:
    """Build the Gallery dark slate-blue spatial-view background (#18263C -> #0E1626, BGR)."""
    x = np.linspace(0.0, 1.0, max(width, 1), dtype=np.float64)[None, :, None]
    y = np.linspace(0.0, 1.0, max(height, 1), dtype=np.float64)[:, None, None]
    top = (1.0 - x) * _SPATIAL_BG_CORNERS[0, 0] + x * _SPATIAL_BG_CORNERS[0, 1]
    bottom = (1.0 - x) * _SPATIAL_BG_CORNERS[1, 0] + x * _SPATIAL_BG_CORNERS[1, 1]
    return np.rint((1.0 - y) * top + y * bottom).astype(np.uint8)


def _draw_floor_grid(canvas: np.ndarray, floor: dict[str, np.ndarray],
                     view: dict[str, np.ndarray | float]) -> None:
    """Rasterize the subtle Gallery GridHelper horizontal floor grid on the level floor plane.

    The grid lives on the plane perpendicular to the estimated world-up,
    _FLOOR_DROP_M below the lowest camera/hand point, aligned to the clip's mean
    heading, blended softly (~24% opacity) against the #141F32 dark slate background.
    """
    origin = np.asarray(floor["origin"], dtype=np.float64)
    h1 = np.asarray(floor["h1"], dtype=np.float64)
    h2 = np.asarray(floor["h2"], dtype=np.float64)
    half = 2.0
    offsets = np.linspace(-half, half, 17)
    layer = canvas.copy()
    drawn = False
    for idx, offset in enumerate(offsets):
        is_center = idx == len(offsets) // 2
        color = GRID_CENTER_COLOR if is_center else GRID_COLOR
        for points in (
            np.asarray((origin + h1 * offset - h2 * half, origin + h1 * offset + h2 * half)),
            np.asarray((origin + h2 * offset - h1 * half, origin + h2 * offset + h1 * half)),
        ):
            pixels, _, valid, _ = _project_view(points, view, (canvas.shape[1], canvas.shape[0]))
            if not valid.all():
                continue
            a = tuple(np.rint(pixels[0]).astype(int))
            b = tuple(np.rint(pixels[1]).astype(int))
            cv2.line(layer, a, b, color, 1, cv2.LINE_AA)
            drawn = True
    if drawn:
        cv2.addWeighted(layer, 0.24, canvas, 0.76, 0.0, canvas)


def _resize_to_contain(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_h, source_w = frame.shape[:2]
    scale = min(width / max(source_w, 1), height / max(source_h, 1))
    resized_w, resized_h = max(1, int(round(source_w * scale))), max(1, int(round(source_h * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), BAND_BG_COLOR, dtype=np.uint8)
    x0, y0 = (width - resized_w) // 2, (height - resized_h) // 2
    canvas[y0:y0 + resized_h, x0:x0 + resized_w] = resized
    return canvas


def _text_font(size: int, bold: bool = False, cjk: bool = False):
    """Locate and cache a crisp sans-serif TrueType/OpenType font for PIL text rendering."""
    if ImageFont is None:
        return None
    key = (int(size), bool(bold), bool(cjk))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    if cjk:
        if bold:
            candidates = (
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path.home() / ".fonts" / "NotoSansCJKsc-Regular.ttf",
                Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
            )
        else:
            candidates = (
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.otf"),
                Path.home() / ".fonts" / "NotoSansCJKsc-Regular.ttf",
                Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
            )
    elif bold:
        candidates = (
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/Library/Fonts/Arial Bold.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
        )
    else:
        candidates = (
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/Library/Fonts/Arial.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
        )
    font = None
    for candidate in candidates:
        if candidate.is_file():
            try:
                font = ImageFont.truetype(str(candidate), size=int(size))
                break
            except OSError:
                continue
    _FONT_CACHE[key] = font
    return font


def _needs_cjk(text: str) -> bool:
    return any(ord(ch) > 0x2E80 for ch in text)


def _draw_rounded_rect(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                       radius: int, color: tuple[int, int, int], thickness: int = -1) -> None:
    r = max(0, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    if r <= 1:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
        return
    if thickness < 0:
        cv2.rectangle(canvas, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(canvas, (x0, y0 + r), (x1, y1 - r), color, -1)
        cv2.circle(canvas, (x0 + r, y0 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x1 - r, y0 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x0 + r, y1 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x1 - r, y1 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(canvas, (x0 + r, y0), (x1 - r, y0), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x0 + r, y1), (x1 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x0, y0 + r), (x0, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1, y0 + r), (x1, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(color[2]), int(color[1]), int(color[0]))


def _format_clock(seconds: float) -> str:
    t = max(0.0, float(seconds) if np.isfinite(seconds) else 0.0)
    mins = int(t // 60)
    secs = int(t % 60)
    tenths = int(math.floor(t * 10.0)) % 10
    return f"{mins:02d}:{secs:02d}.{tenths}"


def _put_text_mixed(canvas: np.ndarray, text: str, origin: tuple[int, int], size: int,
                    color: tuple[int, int, int], thickness: int = 2) -> None:
    """Draw anti-aliased text via PIL when available, with OpenCV fallback."""
    if Image is None or ImageDraw is None:
        ascii_text = text.replace("·", "|").replace("…", "...")
        cv2.putText(canvas, ascii_text, origin, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, HALO_COLOR, thickness + 3, cv2.LINE_AA)
        cv2.putText(canvas, ascii_text, origin, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, color, thickness, cv2.LINE_AA)
        return
    font = _text_font(size)
    if font is None:
        ascii_text = text.replace("·", "|").replace("…", "...")
        cv2.putText(canvas, ascii_text, origin, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, HALO_COLOR, thickness + 3, cv2.LINE_AA)
        cv2.putText(canvas, ascii_text, origin, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, color, thickness, cv2.LINE_AA)
        return
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    x, y = origin
    draw.text((x, y), text, font=font, fill=_bgr_to_rgb(color), stroke_width=max(1, thickness - 1), stroke_fill=_bgr_to_rgb(HALO_COLOR))
    canvas[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _wrap_text(text: str, font: int, scale: float, thickness: int, max_width: int) -> list[str]:
    words = str(text or "").split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if current and width > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _parse_lr_line(line: str) -> tuple[str | None, str | None]:
    """Parse ``L: ..., R: ...`` style AR atomic labels into (left_text, right_text)."""
    text = line.strip()
    match = _LR_PATTERN.match(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    match = _L_ONLY_PATTERN.match(text)
    if match:
        return match.group(1).strip(), None
    match = _R_ONLY_PATTERN.match(text)
    if match:
        return None, match.group(1).strip()
    return None, None


def _ascii_safe(text: str) -> str:
    """Replace common typography symbols with ASCII equivalents for cv2.putText."""
    return (
        str(text or "")
        .replace("\u00b7", "|")
        .replace("\u2026", "...")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2022", "*")
    )


def _truncate_pil(text: str, font, max_width: int) -> str:
    """Truncate ``text`` with an ellipsis so its rendered PIL width fits ``max_width``."""
    raw = str(text or "")
    if not raw or max_width <= 0:
        return ""
    bb = font.getbbox(raw)
    if int(bb[2] - bb[0]) <= max_width:
        return raw
    ellipsis = "\u2026"
    eb = font.getbbox(ellipsis)
    if int(eb[2] - eb[0]) > max_width:
        return ""
    lo, hi = 0, len(raw)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = raw[:mid].rstrip() + ellipsis
        cb = font.getbbox(candidate)
        if int(cb[2] - cb[0]) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return ""
    return raw[:lo].rstrip() + ellipsis


def _truncate_cv(text: str, scale: float, thickness: int, max_width: int) -> str:
    """Truncate ASCII-sanitized ``text`` with ``...`` so OpenCV text fits ``max_width``."""
    raw = _ascii_safe(text)
    if not raw or max_width <= 0:
        return ""
    if cv2.getTextSize(raw, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= max_width:
        return raw
    ellipsis = "..."
    if cv2.getTextSize(ellipsis, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width:
        return ""
    lo, hi = 0, len(raw)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = raw[:mid].rstrip() + ellipsis
        if cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return ""
    return raw[:lo].rstrip() + ellipsis


def _build_timeline_tracks(
    label_segments: list | None,
    activities_items: list | None,
) -> tuple[list[dict[str, object]], list | None]:
    """Build Gallery 3-track timeline specs and carry-over-resolved label segments."""
    labels_mod = _labels_module()
    parsed = labels_mod.parse_bilateral_tracks(label_segments) if label_segments else None
    resolved_segments = parsed["resolved"] if parsed is not None else label_segments
    tracks: list[dict[str, object]] = []
    if activities_items:
        tracks.append({
            "id": "activity",
            "label": "Activity",
            "tone": "subtask",
            "dot": None,
            "segments": [(float(s), float(e), str(lbl)) for s, e, lbl, _, _ in activities_items],
        })
    if parsed is not None:
        if parsed["is_bilateral"]:
            if parsed["left"]:
                tracks.append({
                    "id": "left",
                    "label": "Left",
                    "tone": "left",
                    "dot": "left",
                    "segments": list(parsed["left"]),
                })
            if parsed["right"]:
                tracks.append({
                    "id": "right",
                    "label": "Right",
                    "tone": "right",
                    "dot": "right",
                    "segments": list(parsed["right"]),
                })
            if parsed["subtask"] and not activities_items:
                tracks.insert(0, {
                    "id": "subtask",
                    "label": "Subtask",
                    "tone": "subtask",
                    "dot": None,
                    "segments": list(parsed["subtask"]),
                })
        elif parsed["subtask"]:
            tracks.append({
                "id": "subtask",
                "label": "Subtask",
                "tone": "subtask",
                "dot": None,
                "segments": list(parsed["subtask"]),
            })
    return tracks, resolved_segments


def _format_ruler_sec(seconds: float) -> str:
    rounded = round(float(seconds), 1)
    if abs(rounded - round(rounded)) < 1e-6:
        return f"{int(round(rounded))}s"
    return f"{rounded:.1f}s"


def _draw_subtitle(canvas: np.ndarray, structured: str, narrative: str, frame_index: int, frame_count: int,
                   band_height: int, label_lines: list[str] | None = None, label_notice: str | None = None,
                   activity_lines: list[str] | None = None) -> None:
    """Draw the Gallery dark slate caption & timeline band at the bottom of the frame.

    Labels live strictly inside this band; the video and 3D panes are never covered.
    ``label_notice`` marks absent/unlabeled input explicitly without fabricating text.
    """
    del structured
    height, width = canvas.shape[:2]
    y0 = height - band_height
    if band_height <= 0 or y0 < 0:
        return

    # Gallery dark slate surface #0D1421 with 1px #25324A top border.
    band = canvas[y0:height, 0:width]
    band[:] = BAND_BG_COLOR
    band[0:1, :] = DIVIDER_COLOR

    ui_scale = min(1.0, max(0.58, width / 1280.0))
    pad_x = max(14, int(round(24 * ui_scale)))
    track_h = max(3, int(round(4 * ui_scale)))
    track_y1 = band_height - max(10, int(round(12 * ui_scale)))
    track_y0 = max(4, track_y1 - track_h)
    caption_bottom = min(track_y0 - max(12, int(round(16 * ui_scale))), 86 if band_height >= 190 else 82)
    timecode_reserve = int(round(320 * ui_scale)) if width >= 900 else 0

    # Bottom 4px sleek timeline progress bar (#182235 track + #4F8EF7 fill).
    # Replaced by the 3-track segmented timeline when labels or activities are supplied.
    track_x0 = pad_x
    track_x1 = max(track_x0 + 20, width - pad_x)
    _draw_rounded_rect(band, track_x0, track_y0, track_x1, track_y1, track_h // 2, PROGRESS_TRACK, -1)
    progress = float(np.clip(frame_index / max(1, frame_count - 1), 0.0, 1.0)) if frame_count > 1 else 1.0
    fill_w = int(round((track_x1 - track_x0) * progress))
    if fill_w >= 2:
        _draw_rounded_rect(band, track_x0, track_y0, track_x0 + fill_w, track_y1, track_h // 2, PROGRESS_FILL, -1)

    has_any_text = bool(activity_lines or label_notice is not None or label_lines or (narrative and narrative.strip()))
    if not has_any_text:
        return

    act_font_sz = max(13, int(round(19 * ui_scale)))
    pill_font_sz = max(10, int(round(12 * ui_scale)))
    body_font_sz = max(12, int(round(17 * ui_scale)))
    pil_act = _text_font(act_font_sz, bold=True)
    pil_pill = _text_font(pill_font_sz, bold=True)
    pil_body = _text_font(body_font_sz, bold=False)
    pil_body_bold = _text_font(body_font_sz, bold=True)
    use_pil = Image is not None and ImageDraw is not None and pil_act is not None and pil_body is not None and pil_pill is not None

    if use_pil:
        pil_img = Image.fromarray(cv2.cvtColor(band, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        aa_dots: list[tuple[int, int, int, tuple[int, int, int]]] = []
        cur_y = max(10, int(round((14 if activity_lines else 18) * ui_scale)))

        if activity_lines:
            # Row 1: sleek #1E5FC2 rounded pill "ACTIVITY" + crisp bold #EDF2FA text.
            raw_act = " ".join(line.strip() for line in activity_lines if line.strip())
            if raw_act.lower().startswith("activity:"):
                raw_act = raw_act[9:].strip()
            pill_label = "ACTIVITY"
            pb = pil_pill.getbbox(pill_label)
            pw = int(pb[2] - pb[0])
            ph = int(pb[3] - pb[1])
            pill_pad_x = max(7, int(round(10 * ui_scale)))
            pill_pad_y = max(4, int(round(5 * ui_scale)))
            pill_h = ph + 2 * pill_pad_y
            pill_w = pw + 2 * pill_pad_x
            if cur_y + pill_h <= caption_bottom:
                draw.rounded_rectangle(
                    (pad_x, cur_y, pad_x + pill_w, cur_y + pill_h),
                    radius=max(4, int(round(6 * ui_scale))),
                    fill=_bgr_to_rgb(ACTIVITY_PILL_BG),
                )
                draw.text(
                    (pad_x + pill_pad_x - pb[0], cur_y + pill_pad_y - pb[1]),
                    pill_label,
                    font=pil_pill,
                    fill=(255, 255, 255),
                )
                act_font = _text_font(act_font_sz, bold=True, cjk=_needs_cjk(raw_act)) or pil_act
                tx = pad_x + pill_w + max(10, int(round(12 * ui_scale)))
                max_act_w = max(40, width - pad_x - timecode_reserve - tx)
                act_draw = _truncate_pil(raw_act, act_font, max_act_w)
                ab = act_font.getbbox(act_draw or "A")
                ah = int(ab[3] - ab[1])
                ty = cur_y + (pill_h - ah) // 2 - ab[1]
                draw.text((tx, ty), act_draw, font=act_font, fill=_bgr_to_rgb(TEXT_PRIMARY))
                cur_y += max(pill_h, ah) + max(9, int(round(11 * ui_scale)))

        if label_notice is not None:
            if cur_y + body_font_sz <= caption_bottom:
                nb = pil_body.getbbox(label_notice)
                draw.text((pad_x, cur_y - nb[1]), label_notice, font=pil_body, fill=_bgr_to_rgb(HAND_COLORS[1]))
                cur_y += max(body_font_sz, int(nb[3] - nb[1])) + max(6, int(round(8 * ui_scale)))
        elif label_lines:
            line_gap = max(6, int(round(8 * ui_scale)))
            dot_r = max(4, int(round(4.5 * ui_scale)))
            for line in label_lines:
                if cur_y + body_font_sz > caption_bottom:
                    break
                left_txt, right_txt = _parse_lr_line(line)
                if left_txt is not None or right_txt is not None:
                    x_pos = pad_x
                    parts: list[tuple[str, str, tuple[int, int, int]]] = []
                    if left_txt is not None:
                        parts.append(("L", left_txt, HAND_COLORS[0]))
                    if right_txt is not None:
                        parts.append(("R", right_txt, HAND_COLORS[1]))
                    row_h = body_font_sz + 6
                    item_gap = max(22, int(round(32 * ui_scale)))
                    row_avail_w = max(80, width - 2 * pad_x - (timecode_reserve if not activity_lines else 0))
                    per_slot_max = (row_avail_w - item_gap) // 2 if len(parts) == 2 else row_avail_w
                    for idx_p, (tag, txt, hand_bgr) in enumerate(parts):
                        tb = pil_body_bold.getbbox(tag)
                        tw_tag = int(tb[2] - tb[0])
                        th_tag = int(tb[3] - tb[1])
                        tag_pill_h = max(th_tag + 8, dot_r * 2 + 8)
                        tag_pill_w = dot_r * 2 + tw_tag + 18
                        tint = (
                            int(BAND_BG_COLOR[2] * 0.80 + hand_bgr[2] * 0.20),
                            int(BAND_BG_COLOR[1] * 0.80 + hand_bgr[1] * 0.20),
                            int(BAND_BG_COLOR[0] * 0.80 + hand_bgr[0] * 0.20),
                        )
                        draw.rounded_rectangle(
                            (x_pos, cur_y, x_pos + tag_pill_w, cur_y + tag_pill_h),
                            radius=max(4, int(round(5 * ui_scale))),
                            fill=tint,
                        )
                        cy_dot = cur_y + tag_pill_h // 2
                        cx_dot = x_pos + 7 + dot_r
                        aa_dots.append((cx_dot, cy_dot, dot_r, hand_bgr))
                        draw.text(
                            (cx_dot + dot_r + 5 - tb[0], cur_y + (tag_pill_h - th_tag) // 2 - tb[1]),
                            tag,
                            font=pil_body_bold,
                            fill=_bgr_to_rgb(hand_bgr),
                        )
                        x_pos += tag_pill_w + max(8, int(round(10 * ui_scale)))
                        val_font = _text_font(body_font_sz, bold=False, cjk=_needs_cjk(txt)) or pil_body
                        max_val_w = max(40, width - pad_x - x_pos)
                        if len(parts) == 2 and idx_p == 0:
                            max_val_w = min(max_val_w, max(60, per_slot_max - tag_pill_w - 10))
                        val_draw = _truncate_pil(txt, val_font, max_val_w)
                        vb = val_font.getbbox(val_draw or "A")
                        vh = int(vb[3] - vb[1])
                        vw = int(vb[2] - vb[0])
                        val_color = TEXT_MUTED if txt.strip() in ("=", "no visible action") else TEXT_BODY
                        draw.text(
                            (x_pos - vb[0], cur_y + (tag_pill_h - vh) // 2 - vb[1]),
                            val_draw,
                            font=val_font,
                            fill=_bgr_to_rgb(val_color),
                        )
                        x_pos += vw + item_gap
                        row_h = max(row_h, tag_pill_h)
                    cur_y += row_h + line_gap
                else:
                    l_font = _text_font(body_font_sz, bold=False, cjk=_needs_cjk(line)) or pil_body
                    max_line_w = max(60, width - 2 * pad_x - (timecode_reserve if not activity_lines and cur_y < 40 else 0))
                    line_draw = _truncate_pil(line, l_font, max_line_w)
                    lb = l_font.getbbox(line_draw or "A")
                    lh = int(lb[3] - lb[1])
                    draw.text((pad_x - lb[0], cur_y - lb[1]), line_draw, font=l_font, fill=_bgr_to_rgb(TEXT_BODY))
                    cur_y += max(body_font_sz, lh) + line_gap

        if narrative and narrative.strip():
            nar_lines = _wrap_text(narrative, cv2.FONT_HERSHEY_SIMPLEX, 0.56 * ui_scale, 1, width - 2 * pad_x)
            for line in nar_lines[:2]:
                if cur_y + body_font_sz > caption_bottom:
                    break
                nf = _text_font(body_font_sz, bold=False, cjk=_needs_cjk(line)) or pil_body
                nb = nf.getbbox(line)
                draw.text((pad_x - nb[0], cur_y - nb[1]), line, font=nf, fill=_bgr_to_rgb(TEXT_BODY))
                cur_y += max(body_font_sz, int(nb[3] - nb[1])) + max(5, int(round(7 * ui_scale)))

        band[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        for cx_d, cy_d, rad_d, col_d in aa_dots:
            cv2.circle(band, (cx_d, cy_d), rad_d, col_d, -1, cv2.LINE_AA)
        return

    # OpenCV fallback when Pillow is not installed (strictly ASCII-safe).
    cur_y = max(12, int(round((16 if activity_lines else 20) * ui_scale)))
    if activity_lines:
        raw_act = " ".join(line.strip() for line in activity_lines if line.strip())
        if raw_act.lower().startswith("activity:"):
            raw_act = raw_act[9:].strip()
        pill_label = "ACTIVITY"
        p_scale = 0.42 * ui_scale
        (pw, ph), _ = cv2.getTextSize(pill_label, cv2.FONT_HERSHEY_SIMPLEX, p_scale, 1)
        pill_w = pw + 16
        pill_h = ph + 10
        if cur_y + pill_h <= caption_bottom:
            _draw_rounded_rect(band, pad_x, cur_y, pad_x + pill_w, cur_y + pill_h, 5, ACTIVITY_PILL_BG, -1)
            cv2.putText(band, pill_label, (pad_x + 8, cur_y + ph + 5), cv2.FONT_HERSHEY_SIMPLEX,
                        p_scale, (255, 255, 255), 1, cv2.LINE_AA)
            act_scale = 0.60 * ui_scale
            act_thick = max(1, int(round(1.8 * ui_scale)))
            tx = pad_x + pill_w + 12
            act_draw = _truncate_cv(raw_act, act_scale, act_thick, max(40, width - pad_x - timecode_reserve - tx))
            cv2.putText(band, act_draw, (tx, cur_y + ph + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        act_scale, TEXT_PRIMARY, act_thick, cv2.LINE_AA)
            cur_y += pill_h + max(10, int(round(12 * ui_scale)))
    if label_notice is not None:
        if cur_y + 18 <= caption_bottom:
            cv2.putText(band, _ascii_safe(label_notice), (pad_x, cur_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.54 * ui_scale, HAND_COLORS[1], 1, cv2.LINE_AA)
            cur_y += 24
    elif label_lines:
        dot_r = max(4, int(round(4.5 * ui_scale)))
        body_scale = 0.54 * ui_scale
        tag_thick = max(1, int(round(1.5 * ui_scale)))
        for line in label_lines:
            if cur_y + 18 > caption_bottom:
                break
            left_txt, right_txt = _parse_lr_line(line)
            if left_txt is not None or right_txt is not None:
                x_pos = pad_x
                parts = []
                if left_txt is not None:
                    parts.append(("L", left_txt, HAND_COLORS[0]))
                if right_txt is not None:
                    parts.append(("R", right_txt, HAND_COLORS[1]))
                row_avail = max(80, width - 2 * pad_x - (timecode_reserve if not activity_lines else 0))
                per_slot = (row_avail - 28) // 2 if len(parts) == 2 else row_avail
                for idx_p, (tag, txt, col) in enumerate(parts):
                    cv2.circle(band, (x_pos + dot_r, cur_y + 10), dot_r, col, -1, cv2.LINE_AA)
                    x_pos += dot_r * 2 + 6
                    cv2.putText(band, tag, (x_pos, cur_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                                body_scale, col, tag_thick, cv2.LINE_AA)
                    (tw_t, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, body_scale, tag_thick)
                    x_pos += tw_t + 8
                    max_v = max(40, width - pad_x - x_pos)
                    if len(parts) == 2 and idx_p == 0:
                        max_v = min(max_v, max(60, per_slot - 40))
                    val_draw = _truncate_cv(txt, body_scale, 1, max_v)
                    val_col = TEXT_MUTED if txt.strip() in ("=", "no visible action") else TEXT_BODY
                    cv2.putText(band, val_draw, (x_pos, cur_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                                body_scale, val_col, 1, cv2.LINE_AA)
                    (tw_v, _), _ = cv2.getTextSize(val_draw, cv2.FONT_HERSHEY_SIMPLEX, body_scale, 1)
                    x_pos += tw_v + 26
                cur_y += 24
            else:
                max_l = max(60, width - 2 * pad_x - (timecode_reserve if not activity_lines and cur_y < 40 else 0))
                line_draw = _truncate_cv(line, body_scale, 1, max_l)
                cv2.putText(band, line_draw, (pad_x, cur_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                            body_scale, TEXT_BODY, 1, cv2.LINE_AA)
                cur_y += 24
    if narrative and narrative.strip():
        lines = _wrap_text(_ascii_safe(narrative), cv2.FONT_HERSHEY_SIMPLEX, 0.54 * ui_scale, 1, width - 2 * pad_x)
        for line in lines[:2]:
            if cur_y + 18 > caption_bottom:
                break
            cv2.putText(band, line, (pad_x, cur_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.54 * ui_scale, TEXT_BODY, 1, cv2.LINE_AA)
            cur_y += 22


def _segment_palette(tone: str, active: bool) -> tuple[tuple[int, int, int], tuple[int, int, int] | None, tuple[int, int, int]]:
    """Return ``(fill_bgr, border_bgr, text_bgr)`` matching Gallery dark-theme timeline tokens."""
    if tone == "left":
        return (
            (SEG_LEFT_ACTIVE_BG, SEG_LEFT_ACTIVE_BORDER, SEG_ACTIVE_FG)
            if active
            else (SEG_LEFT_BG, None, SEG_LEFT_FG)
        )
    if tone == "right":
        return (
            (SEG_RIGHT_ACTIVE_BG, SEG_RIGHT_ACTIVE_BORDER, SEG_ACTIVE_FG)
            if active
            else (SEG_RIGHT_BG, None, SEG_RIGHT_FG)
        )
    return (
        (SEG_SUBTASK_ACTIVE_BG, SEG_SUBTASK_ACTIVE_BORDER, SEG_ACTIVE_FG)
        if active
        else (SEG_SUBTASK_BG, None, SEG_SUBTASK_FG)
    )


def _draw_band_timeline(
    canvas: np.ndarray,
    band_height: int,
    tracks: list[dict[str, object]],
    time_sec: float,
    timeline_duration: float,
    frame_index: int,
    frame_count: int,
    total_sec: float,
    *,
    active_activity_label: str | None = None,
) -> None:
    """Draw Gallery's 3-track segmented timeline with playhead, ruler, and timecode in the bottom band."""
    height, width = canvas.shape[:2]
    y0 = height - band_height
    if not tracks or band_height < 130 or width < 260 or y0 < 0:
        return

    band = canvas[y0:height, 0:width]
    ui_scale = min(1.0, max(0.58, width / 1280.0))
    pad_x = max(14, int(round(24 * ui_scale)))
    tl_y0 = 90 if band_height >= 190 else 86
    if tl_y0 >= band_height - 24:
        return

    # Clear the bottom half of the band (replacing the single 4px progress bar) and draw inner hairline.
    band[tl_y0:band_height, :] = BAND_BG_COLOR
    band[tl_y0:tl_y0 + 1, pad_x:max(pad_x + 1, width - pad_x)] = TIMELINE_DIVIDER_COLOR

    # Compute vertical layout for 1..3 slim rounded track rails + ruler row below.
    n_tracks = len(tracks)
    ruler_h = max(14, int(round(17 * ui_scale)))
    bot_margin = max(6, int(round(8 * ui_scale)))
    top_pad = max(5, int(round(6 * ui_scale)))
    avail_h = max(18, band_height - (tl_y0 + top_pad) - ruler_h - bot_margin)
    if n_tracks >= 3:
        track_gap = 5 if band_height >= 190 else 3
        track_h = max(12, min(22, (avail_h - track_gap * (n_tracks - 1)) // n_tracks))
    elif n_tracks == 2:
        track_gap = 6 if band_height >= 190 else 4
        track_h = max(14, min(24, (avail_h - track_gap) // 2))
    else:
        track_gap = 0
        track_h = max(16, min(26, avail_h))
    stack_h = n_tracks * track_h + max(0, n_tracks - 1) * track_gap
    tracks_top = tl_y0 + top_pad + max(0, (avail_h - stack_h) // 2)
    tracks_bot = tracks_top + stack_h

    # Horizontal geometry: left label column (~82px at 1080p) + full-width segmented rail.
    label_col_w = max(64, int(round(82 * ui_scale)))
    label_gap = max(8, int(round(12 * ui_scale)))
    rail_x0 = pad_x + label_col_w + label_gap
    rail_x1 = max(rail_x0 + 40, width - pad_x)
    rail_w = rail_x1 - rail_x0
    dur = max(float(timeline_duration), 1e-3)
    t_clamped = max(0.0, min(float(time_sec), dur))
    meta_text = f"{_format_clock(time_sec)} / {_format_clock(total_sec)}  ·  frame {frame_index + 1} / {frame_count}"
    place_timecode_top = width >= 900

    # Time ticks matching Gallery AnnotationViewer.
    if dur <= 4.0:
        tick_step = 1.0
    elif dur <= 20.0:
        tick_step = 2.0
    elif dur <= 60.0:
        tick_step = 5.0
    elif dur <= 120.0:
        tick_step = 10.0
    else:
        tick_step = 30.0
    ticks: list[float] = [0.0]
    t_cursor = tick_step
    while t_cursor < dur - 0.45 * tick_step:
        ticks.append(t_cursor)
        t_cursor += tick_step
    if dur > 0.25:
        ticks.append(dur)

    dot_r = max(3, int(round(3.5 * ui_scale)))
    seg_pad = max(4, int(round(7 * ui_scale)))
    lbl_font_sz = max(10, int(round(12 * ui_scale)))
    seg_font_sz = max(10, int(round(12 * ui_scale)))
    ruler_font_sz = max(9, int(round(11 * ui_scale)))
    meta_font_sz = max(11, int(round(13 * ui_scale)))

    pil_lbl = _text_font(lbl_font_sz, bold=True)
    pil_seg = _text_font(seg_font_sz, bold=False)
    pil_seg_bold = _text_font(seg_font_sz, bold=True)
    pil_ruler = _text_font(ruler_font_sz, bold=False)
    pil_meta = _text_font(meta_font_sz, bold=False)
    use_pil = (
        Image is not None
        and ImageDraw is not None
        and pil_lbl is not None
        and pil_seg is not None
        and pil_ruler is not None
        and pil_meta is not None
    )

    aa_dots: list[tuple[int, int, int, tuple[int, int, int]]] = []
    if use_pil:
        pil_img = Image.fromarray(cv2.cvtColor(band, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # Right-aligned timecode: top-right on Row 1 when wide (>=900px), else bottom-right on ruler.
        meta_bb = pil_meta.getbbox(meta_text)
        meta_tw = int(meta_bb[2] - meta_bb[0])
        meta_th = int(meta_bb[3] - meta_bb[1])
        ruler_right_limit = rail_x1
        if place_timecode_top:
            mx = max(pad_x, width - pad_x - meta_tw)
            my = max(10, int(round(14 * ui_scale))) + max(0, (24 - meta_th) // 2)
            draw.text((mx - meta_bb[0], my - meta_bb[1]), meta_text, font=pil_meta, fill=_bgr_to_rgb(TEXT_MUTED))
        else:
            mx = max(pad_x, width - pad_x - meta_tw)
            my = min(band_height - meta_th - 3, tracks_bot + 3)
            draw.text((mx - meta_bb[0], my - meta_bb[1]), meta_text, font=pil_meta, fill=_bgr_to_rgb(TEXT_MUTED))
            ruler_right_limit = mx - 12

        for idx, track in enumerate(tracks):
            ty0 = tracks_top + idx * (track_h + track_gap)
            ty1 = ty0 + track_h
            tone = str(track["tone"])
            dot_bgr = HAND_COLORS[0] if tone == "left" else (HAND_COLORS[1] if tone == "right" else PROGRESS_FILL)
            cy_mid = (ty0 + ty1) // 2
            aa_dots.append((pad_x + dot_r, cy_mid, dot_r, dot_bgr))

            lbl_text = str(track["label"])
            lb = pil_lbl.getbbox(lbl_text)
            lh = int(lb[3] - lb[1])
            draw.text(
                (pad_x + dot_r * 2 + 7 - lb[0], ty0 + (track_h - lh) // 2 - lb[1]),
                lbl_text,
                font=pil_lbl,
                fill=_bgr_to_rgb(TEXT_MUTED),
            )

            # Full-width #182235 track rail.
            draw.rounded_rectangle(
                (rail_x0, ty0, rail_x1, ty1),
                radius=max(3, min(5, track_h // 4)),
                fill=_bgr_to_rgb(PROGRESS_TRACK),
            )

            track_id = str(track["id"])
            for seg_start, seg_end, seg_text in track["segments"]:
                s_clamp = max(0.0, min(float(seg_start), dur))
                e_clamp = max(s_clamp, min(float(seg_end), dur))
                if e_clamp <= s_clamp:
                    continue
                sx0 = rail_x0 + int(round(rail_w * (s_clamp / dur)))
                sx1 = rail_x0 + int(round(rail_w * (e_clamp / dur)))
                if sx1 < rail_x1 and (sx1 - sx0) >= 6:
                    draw_x1 = sx1 - 2
                else:
                    draw_x1 = min(rail_x1, max(sx0 + 2, sx1))
                in_interval = float(seg_start) <= time_sec < float(seg_end)
                if track_id == "activity" and active_activity_label is not None and in_interval:
                    is_active = (str(seg_text) == active_activity_label)
                else:
                    is_active = in_interval
                fill_bgr, border_bgr, fg_bgr = _segment_palette(tone, is_active)
                seg_rad = max(2, min(4, track_h // 5))
                draw.rounded_rectangle(
                    (sx0, ty0, draw_x1, ty1),
                    radius=seg_rad,
                    fill=_bgr_to_rgb(fill_bgr),
                    outline=_bgr_to_rgb(border_bgr) if border_bgr is not None else None,
                    width=1 if border_bgr is not None else 0,
                )
                seg_w = draw_x1 - sx0
                if seg_w >= 26 and track_h >= 13:
                    sf_base = (pil_seg_bold if (is_active and pil_seg_bold is not None) else pil_seg)
                    sf = _text_font(seg_font_sz, bold=is_active, cjk=_needs_cjk(str(seg_text))) or sf_base
                    shown = _truncate_pil(str(seg_text), sf, seg_w - 2 * seg_pad)
                    if shown:
                        sb = sf.getbbox(shown)
                        sh = int(sb[3] - sb[1])
                        draw.text(
                            (sx0 + seg_pad - sb[0], ty0 + (track_h - sh) // 2 - sb[1]),
                            shown,
                            font=sf,
                            fill=_bgr_to_rgb(fg_bgr),
                        )

        # Subtle ruler ticks below the bottom track.
        ruler_y = tracks_bot + max(3, int(round(4 * ui_scale)))
        last_tick_right = -1000
        for t_idx, tick in enumerate(ticks):
            t_label = _format_ruler_sec(tick)
            tb = pil_ruler.getbbox(t_label)
            tw = int(tb[2] - tb[0])
            th = int(tb[3] - tb[1])
            if ruler_y + th > band_height - 1:
                break
            tx_center = rail_x0 + int(round(rail_w * (tick / dur)))
            if t_idx == 0:
                tx = rail_x0
            elif t_idx == len(ticks) - 1:
                tx = rail_x1 - tw
            else:
                tx = tx_center - tw // 2
            if tx < last_tick_right + 10 or tx + tw > ruler_right_limit:
                continue
            draw.text((tx - tb[0], ruler_y - tb[1]), t_label, font=pil_ruler, fill=_bgr_to_rgb(TEXT_MUTED))
            last_tick_right = tx + tw

        band[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    else:
        # OpenCV-only fallback (strictly ASCII-safe).
        ascii_meta = _ascii_safe(meta_text)
        meta_scale = 0.42 * ui_scale
        (meta_tw, meta_th), _ = cv2.getTextSize(ascii_meta, cv2.FONT_HERSHEY_SIMPLEX, meta_scale, 1)
        ruler_right_limit = rail_x1
        if place_timecode_top:
            mx = max(pad_x, width - pad_x - meta_tw)
            my = max(14, int(round(20 * ui_scale))) + meta_th // 2
            cv2.putText(band, ascii_meta, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, meta_scale, TEXT_MUTED, 1, cv2.LINE_AA)
        else:
            mx = max(pad_x, width - pad_x - meta_tw)
            my = min(band_height - 4, tracks_bot + meta_th + 4)
            cv2.putText(band, ascii_meta, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, meta_scale, TEXT_MUTED, 1, cv2.LINE_AA)
            ruler_right_limit = mx - 12

        lbl_scale = 0.39 * ui_scale
        seg_scale = 0.38 * ui_scale
        ruler_scale = 0.34 * ui_scale
        for idx, track in enumerate(tracks):
            ty0 = tracks_top + idx * (track_h + track_gap)
            ty1 = ty0 + track_h
            tone = str(track["tone"])
            dot_bgr = HAND_COLORS[0] if tone == "left" else (HAND_COLORS[1] if tone == "right" else PROGRESS_FILL)
            cy_mid = (ty0 + ty1) // 2
            aa_dots.append((pad_x + dot_r, cy_mid, dot_r, dot_bgr))

            lbl_text = _ascii_safe(str(track["label"]))
            (_, lh), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, 1)
            cv2.putText(
                band, lbl_text, (pad_x + dot_r * 2 + 7, ty0 + (track_h + lh) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, TEXT_MUTED, 1, cv2.LINE_AA,
            )

            _draw_rounded_rect(band, rail_x0, ty0, rail_x1, ty1, max(2, min(4, track_h // 4)), PROGRESS_TRACK, -1)

            track_id = str(track["id"])
            for seg_start, seg_end, seg_text in track["segments"]:
                s_clamp = max(0.0, min(float(seg_start), dur))
                e_clamp = max(s_clamp, min(float(seg_end), dur))
                if e_clamp <= s_clamp:
                    continue
                sx0 = rail_x0 + int(round(rail_w * (s_clamp / dur)))
                sx1 = rail_x0 + int(round(rail_w * (e_clamp / dur)))
                draw_x1 = (sx1 - 2) if (sx1 < rail_x1 and (sx1 - sx0) >= 6) else min(rail_x1, max(sx0 + 2, sx1))
                in_interval = float(seg_start) <= time_sec < float(seg_end)
                if track_id == "activity" and active_activity_label is not None and in_interval:
                    is_active = (str(seg_text) == active_activity_label)
                else:
                    is_active = in_interval
                fill_bgr, border_bgr, fg_bgr = _segment_palette(tone, is_active)
                seg_rad = max(2, min(3, track_h // 5))
                _draw_rounded_rect(band, sx0, ty0, draw_x1, ty1, seg_rad, fill_bgr, -1)
                if border_bgr is not None:
                    _draw_rounded_rect(band, sx0, ty0, draw_x1, ty1, seg_rad, border_bgr, 1)
                seg_w = draw_x1 - sx0
                if seg_w >= 26 and track_h >= 13:
                    shown = _truncate_cv(str(seg_text), seg_scale, 1, seg_w - 2 * seg_pad)
                    if shown:
                        (_, sh), _ = cv2.getTextSize(shown, cv2.FONT_HERSHEY_SIMPLEX, seg_scale, 1)
                        cv2.putText(
                            band, shown, (sx0 + seg_pad, ty0 + (track_h + sh) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, seg_scale, fg_bgr, 1, cv2.LINE_AA,
                        )

        ruler_y_base = min(band_height - 4, tracks_bot + 13)
        last_tick_right = -1000
        for t_idx, tick in enumerate(ticks):
            t_label = _format_ruler_sec(tick)
            (tw, _), _ = cv2.getTextSize(t_label, cv2.FONT_HERSHEY_SIMPLEX, ruler_scale, 1)
            tx_center = rail_x0 + int(round(rail_w * (tick / dur)))
            tx = rail_x0 if t_idx == 0 else (rail_x1 - tw if t_idx == len(ticks) - 1 else tx_center - tw // 2)
            if tx < last_tick_right + 10 or tx + tw > ruler_right_limit:
                continue
            cv2.putText(band, t_label, (tx, ruler_y_base), cv2.FONT_HERSHEY_SIMPLEX, ruler_scale, TEXT_MUTED, 1, cv2.LINE_AA)
            last_tick_right = tx + tw

    # Anti-aliased track label dots.
    for cx_d, cy_d, rad_d, col_d in aa_dots:
        cv2.circle(band, (cx_d, cy_d), rad_d, col_d, -1, cv2.LINE_AA)

    # Crisp vertical playhead needle spanning all active track rails.
    px = int(np.clip(rail_x0 + int(round(rail_w * (t_clamped / dur))), rail_x0, rail_x1))
    py0 = max(tl_y0 + 2, tracks_top - 2)
    py1 = min(band_height - 2, tracks_bot + 2)
    # Subtle dark edge contrast for readability over bright active bars.
    if px - 2 >= rail_x0:
        cv2.line(band, (px - 2, py0), (px - 2, py1), BAND_BG_COLOR, 1)
    if px + 2 <= rail_x1:
        cv2.line(band, (px + 2, py0), (px + 2, py1), BAND_BG_COLOR, 1)
    cv2.line(band, (px, py0), (px, py1), PLAYHEAD_COLOR, 3)
    cv2.line(band, (px, py0), (px, py1), PLAYHEAD_CORE, 1)
    # Small top playhead cap marker (Gallery .playhead > span).
    cap_y0 = max(tl_y0 + 1, tracks_top - 5)
    cap_y1 = max(cap_y0 + 2, tracks_top - 1)
    cv2.rectangle(band, (max(rail_x0, px - 3), cap_y0), (min(rail_x1, px + 3), cap_y1), PLAYHEAD_COLOR, -1)


def _draw_band_timecode(canvas: np.ndarray, band_height: int, time_sec: float, total_sec: float,
                        frame_index: int, frame_count: int) -> None:
    """Draw right-aligned ``mm:ss.t / mm:ss.t · frame N / M`` strictly above the progress bar."""
    height, width = canvas.shape[:2]
    y0 = height - band_height
    if band_height < 90 or width < 260 or y0 < 0:
        return
    ui_scale = min(1.0, max(0.58, width / 1280.0))
    pad_x = max(14, int(round(24 * ui_scale)))
    track_h = max(3, int(round(4 * ui_scale)))
    track_y0 = band_height - max(10, int(round(12 * ui_scale))) - track_h
    meta_text = f"{_format_clock(time_sec)} / {_format_clock(total_sec)}  ·  frame {frame_index + 1} / {frame_count}"
    font_sz = max(11, int(round(13 * ui_scale)))
    font = _text_font(font_sz, bold=False)
    band = canvas[y0:height, 0:width]
    if Image is not None and ImageDraw is not None and font is not None:
        bb = font.getbbox(meta_text)
        tw = int(bb[2] - bb[0])
        th = int(bb[3] - bb[1])
        x = max(pad_x, width - pad_x - tw)
        y = track_y0 - th - max(6, int(round(8 * ui_scale)))
        # Keep strictly below top 64px of band so gap-frame top-band checks stay unaffected.
        if y < 64:
            return
        roi_x0 = max(0, x - 4)
        roi_y0 = max(62, y - 4)
        roi_x1 = min(width, x + tw + 4)
        roi_y1 = min(band_height, y + th + 4)
        roi = band[roi_y0:roi_y1, roi_x0:roi_x1]
        if roi.size == 0:
            return
        pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        draw.text((x - roi_x0 - bb[0], y - roi_y0 - bb[1]), meta_text, font=font, fill=_bgr_to_rgb(TEXT_MUTED))
        roi[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return
    ascii_meta = _ascii_safe(meta_text)
    cv_scale = 0.42 * ui_scale
    (tw, th), _ = cv2.getTextSize(ascii_meta, cv2.FONT_HERSHEY_SIMPLEX, cv_scale, 1)
    y = track_y0 - max(6, int(round(8 * ui_scale)))
    if y - th < 64:
        return
    cv2.putText(band, ascii_meta, (max(pad_x, width - pad_x - tw), y),
                cv2.FONT_HERSHEY_SIMPLEX, cv_scale, TEXT_MUTED, 1, cv2.LINE_AA)


def _label_lines_for_frame(segments: list, time_seconds: float, prefix: str, max_width: int) -> list[str]:
    """Wrapped AR label lines active at a presentation time (half-open), capped at two."""
    lines: list[str] = []
    for start, end, text in segments:
        if start <= time_seconds < end:
            lines.extend(_wrap_text(prefix + text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1, max_width))
    if len(lines) > 2:
        lines = lines[:2]
        lines[-1] = lines[-1].rstrip(" .") + "..."
    return lines


def _active_segment_indices(segments: list, time_seconds: float) -> list[int]:
    """Return 0-based indices of label segments active at ``time_seconds``."""
    return [idx for idx, (start, end, _) in enumerate(segments) if start <= time_seconds < end]


def _activity_lines_for_frame(
    activities: list,
    time_seconds: float,
    max_width: int,
    active_segment_indices: list[int] | None = None,
) -> list[str] | None:
    """Wrapped Activity header lines active at ``time_seconds``, capped at two."""
    label = _labels_module().active_activity(
        activities, time_seconds, active_segment_indices=active_segment_indices
    )
    if label is None:
        return None
    lines = _wrap_text(f"Activity: {label}", cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2, max_width)
    if len(lines) > 2:
        lines = lines[:2]
        lines[-1] = lines[-1].rstrip(" .") + "..."
    return lines or None


def _subtitle_for_frame(rows: list[dict], frame_index: int, cursor: int, *, cosmos: bool = False) -> tuple[str, str, int]:
    if cosmos:
        return "", "", cursor
    frame_number = frame_index + 1
    while cursor < len(rows) and frame_number > int(rows[cursor]["起始帧"][1]):
        cursor += 1
    if cursor >= len(rows):
        return "", "", cursor
    row = rows[cursor]
    start, end = (int(value) for value in row["起始帧"])
    if not (start <= frame_number <= end):
        return "", "", cursor

    narrative = str(row.get("总体描述") or "").strip()
    return "", narrative, cursor


def _labels_module():
    """The sibling labels module, both as a package import and as a script."""
    if __package__:
        from . import labels
        return labels
    try:
        import labels
        return labels
    except ModuleNotFoundError as exc:
        if exc.name != "labels":
            raise
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("labels", Path(__file__).with_name("labels.py"))
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _load_labels(path: Path):
    """Load and validate a frozen label sidecar or raw ar-wgo.json list; hard errors, never repairs."""
    labels = _labels_module()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read labels sidecar {path}: {exc}") from exc
    try:
        if isinstance(document, list):
            return labels.validate_raw_wgo(document)
        if isinstance(document, dict) and document.get("schema") == labels.SEMANTICS_V2_SCHEMA:
            return labels.validate_semantics_v2(document)
        return labels.validate_sidecar(document)
    except ValueError as exc:
        raise SystemExit(f"labels sidecar is invalid: {exc}") from exc


def _load_activities(path: Path):
    """Load and validate an ``anneal.ar.activities.v1`` file; hard errors on explicit invalid input."""
    labels = _labels_module()
    try:
        return labels.load_activities(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"activities file is invalid: {exc}") from exc


class _LabelClock:
    """Map decoded frames to label seconds from container presentation times.

    policy ``pts`` uses each frame's presentation time directly (zeroed at the
    first rendered frame of the whole video); ``cfr_verified`` proves every
    consecutive delta equals the first within 1.5 ms and then maps by frame
    index. Both hard-fail when PTS is missing or non-monotonic: there is no
    silent fallback that could mislabel frames under a trusted identity.
    """

    def __init__(self, policy: str):
        if policy not in ("pts", "cfr_verified"):
            raise ValueError("timing policy must be pts or cfr_verified")
        self.policy = policy
        self.first = None
        self.last = None
        self.delta = None
        self.index = -1

    def tick(self, capture, frame_index: int) -> float:
        # Frame 0 legitimately has PTS 0; a backend without PTS support reports
        # 0 for every frame and is caught by the monotonicity check below.
        raw = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if self.last is not None and raw <= self.last + 1e-6:
            raise SystemExit(f"container does not provide usable monotonic frame PTS at frame "
                             f"{frame_index + 1}; label mapping requires monotonic frame PTS")
        self.index += 1
        if self.first is None:
            self.first = raw
        elif self.policy == "cfr_verified":
            delta = raw - self.last
            if self.delta is None:
                self.delta = delta
            elif abs(delta - self.delta) > 0.0015:
                raise SystemExit(f"video is not constant-frame-rate at frame {frame_index + 1}; "
                                 "timing_policy=cfr_verified does not apply")
        self.last = raw
        if self.policy == "cfr_verified" and self.delta is not None:
            return self.index * self.delta
        return raw - self.first


def _load_document(path: Path, camera_path: Path | None = None,
                   fit_shape=None) -> tuple[dict, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Load a DAG or Cosmos document; ``fit_shape(side, joints)`` adds Cosmos shapes when given."""
    document = json.loads(path.read_text(encoding="utf-8"))
    schema = document.get("schema")
    if schema in (
        "cosmos-e2e-result/v1",
        "cosmos-e2e-result/v2",
        "cosmos-handhead-window/v1",
        "anneal.motion.v2",
    ):
        if __package__:
            from .cosmos_e2e import (
                AnnealMotionV2Document,
                CosmosE2EDocument,
                CosmosE2EHeadDocument,
                CosmosHandHeadWindowDocument,
            )
        else:
            try:
                from cosmos_e2e import (
                    AnnealMotionV2Document,
                    CosmosE2EDocument,
                    CosmosE2EHeadDocument,
                    CosmosHandHeadWindowDocument,
                )
            except ModuleNotFoundError as exc:
                if exc.name != "cosmos_e2e":
                    raise
                # importlib file loading does not put this directory on sys.path.
                from importlib.util import module_from_spec, spec_from_file_location
                spec = spec_from_file_location("cosmos_e2e", Path(__file__).with_name("cosmos_e2e.py"))
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                AnnealMotionV2Document = module.AnnealMotionV2Document
                CosmosE2EDocument = module.CosmosE2EDocument
                CosmosE2EHeadDocument = module.CosmosE2EHeadDocument
                CosmosHandHeadWindowDocument = module.CosmosHandHeadWindowDocument
        camera = json.loads(camera_path.read_text(encoding="utf-8")) if camera_path is not None else None
        converters = {
            "cosmos-e2e-result/v1": CosmosE2EDocument,
            "cosmos-e2e-result/v2": CosmosE2EHeadDocument,
            "cosmos-handhead-window/v1": CosmosHandHeadWindowDocument,
            "anneal.motion.v2": AnnealMotionV2Document,
        }
        document = converters[schema].convert(document, camera, fit_shape=fit_shape)
    elif camera_path is not None:
        raise SystemExit("--camera is only supported for Cosmos e2e JSON")
    metadata = document["Metadata"]
    frames = document["逐帧轨迹"]
    frame_count = int(metadata["帧数"])
    if len(frames) != frame_count:
        raise SystemExit(f"逐帧轨迹 length {len(frames)} != Metadata.帧数 {frame_count}")
    intrinsic = np.asarray(metadata["相机内参"], dtype=np.float64) if metadata["相机内参"] is not None else np.full((3, 3), np.nan)
    poses = np.full((frame_count, 4, 4), np.nan, dtype=np.float64)
    joints = [np.full((frame_count, 21, 3), np.nan), np.full((frame_count, 21, 3), np.nan)]
    joints_px = [np.full((frame_count, 21, 2), np.nan), np.full((frame_count, 21, 2), np.nan)]
    betas = [np.full((frame_count, 10), np.nan), np.full((frame_count, 10), np.nan)]
    valids = [np.zeros(frame_count, dtype=bool), np.zeros(frame_count, dtype=bool)]
    pose_valid = np.zeros(frame_count, dtype=bool)
    for index, entry in enumerate(frames):
        frame = entry[f"帧{index + 1}"]
        pose = frame["相机世界位姿"]
        if pose is not None:
            poses[index] = np.asarray(pose, dtype=np.float64)
            pose_valid[index] = np.isfinite(poses[index]).all()
        for side, key, flag in ((0, "手0", "左手是否存在"), (1, "手1", "右手是否存在")):
            valids[side][index] = bool(frame[flag])
            hand = frame[key]
            if hand is None:
                continue
            if hand.get("手部21点坐标") is not None:
                joints[side][index] = np.asarray(hand["手部21点坐标"], dtype=np.float64)
            if hand.get("手部21点投影坐标") is not None:
                joints_px[side][index] = np.asarray(hand["手部21点投影坐标"], dtype=np.float64)
            if hand.get("beta参数") is not None:
                betas[side][index] = np.asarray(hand["beta参数"], dtype=np.float64)
    return document, intrinsic, poses, joints, joints_px, betas, pose_valid


def _has_beta(beta: object) -> bool:
    value = np.asarray(beta, dtype=np.float64)
    return value.shape == (10,) and bool(np.isfinite(value).all())


def _load_assets_if_needed(asset_dir: Path, joints: list[np.ndarray], betas: list[np.ndarray]) -> HandSurfaceAssets | None:
    for side in range(2):
        hand_valid = np.isfinite(joints[side]).all(axis=(1, 2))
        beta_valid = np.isfinite(betas[side]).all(axis=1)
        if np.any(hand_valid & beta_valid):
            return HandSurfaceAssets(asset_dir)
    return None


def _is_cosmos(document: dict) -> bool:
    return document["Metadata"].get("source_schema") in (
        "cosmos-e2e-result/v1",
        "cosmos-e2e-result/v2",
        "cosmos-handhead-window/v1",
        "anneal.motion.v2",
    )


def _output_fps(document: dict, requested: float | None, legacy_fps: float | None = None) -> float:
    if _is_cosmos(document):
        fps = float(document["Metadata"]["fps"])
        if requested is not None and not math.isclose(float(requested), fps, rel_tol=0.0, abs_tol=1e-6):
            raise SystemExit(f"--fps must equal Cosmos metadata fps ({fps:g})")
    else:
        if requested is None and legacy_fps is None:
            raise SystemExit("--fps is required for legacy DAG JSON")
        fps = float(requested if requested is not None else legacy_fps)
    if not np.isfinite(fps) or fps <= 0:
        raise SystemExit("--fps must be finite and positive")
    return fps


_TIMELINE_PROBE_LIMIT = 16 * 1024 * 1024
_TIMELINE_PROBE_TIMEOUT_SEC = 30.0
_CFR_GRID_TOL_SEC = 0.002
_CFR_DELTA_SPREAD_TOL_SEC = 0.002


def _run_bounded_ffprobe(command: list[str], limit: int = _TIMELINE_PROBE_LIMIT,
                         timeout: float = _TIMELINE_PROBE_TIMEOUT_SEC) -> dict | None:
    """Run ffprobe with strict stdout/stderr byte caps and wall-clock timeout."""
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    buf = bytearray()
    overflow = False

    def _drain() -> None:
        nonlocal overflow
        assert proc.stdout is not None
        try:
            while True:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                if len(buf) + len(chunk) > limit:
                    overflow = True
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    break
                buf.extend(chunk)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    timed_out = False
    returncode = None
    try:
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        reader.join(timeout=2.0)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if timed_out or overflow or returncode != 0:
        return None
    try:
        parsed = json.loads(bytes(buf).decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _probe_video_timeline(video_path: Path, capture) -> dict[str, object]:
    """Inspect real container/frame timestamps to detect VFR and truncated streams."""
    cv_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None and video_path.is_file():
        data = _run_bounded_ffprobe([
            ffprobe,
            "-v", "error",
            "-protocol_whitelist", "file,pipe",
            "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate,duration,nb_frames:packet=pts_time,duration_time",
            "-of", "json",
            str(video_path.resolve()),
        ])
        if data is not None:
            streams = data.get("streams")
            packets = data.get("packets")
            stream = streams[0] if isinstance(streams, list) and streams and isinstance(streams[0], dict) else {}
            header_nb: int | None = None
            raw_nb = stream.get("nb_frames")
            if isinstance(raw_nb, int) and raw_nb > 0:
                header_nb = raw_nb
            elif isinstance(raw_nb, str) and raw_nb.strip().isdigit() and int(raw_nb.strip()) > 0:
                header_nb = int(raw_nb.strip())
            stream_duration: float | None = None
            raw_dur = stream.get("duration")
            try:
                if raw_dur is not None and raw_dur != "N/A":
                    val = float(raw_dur)
                    if math.isfinite(val) and val > 0:
                        stream_duration = val
            except (TypeError, ValueError):
                pass
            if isinstance(packets, list) and packets:
                pts_pairs: list[tuple[float, float | None]] = []
                for pkt in packets:
                    if not isinstance(pkt, dict):
                        continue
                    raw_pts = pkt.get("pts_time")
                    if raw_pts is None or raw_pts == "N/A":
                        continue
                    try:
                        pt = float(raw_pts)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(pt):
                        continue
                    pkt_dur: float | None = None
                    raw_pdur = pkt.get("duration_time")
                    if raw_pdur is not None and raw_pdur != "N/A":
                        try:
                            pd = float(raw_pdur)
                            if math.isfinite(pd) and pd > 0:
                                pkt_dur = pd
                        except (TypeError, ValueError):
                            pass
                    pts_pairs.append((pt, pkt_dur))
                if pts_pairs and len(pts_pairs) == len(packets):
                    pts_pairs.sort(key=lambda item: item[0])
                    origin = pts_pairs[0][0]
                    pts_times = [pt - origin for pt, _ in pts_pairs]
                    last_dur = pts_pairs[-1][1]
                    deltas = [b - a for a, b in zip(pts_times, pts_times[1:])]
                    is_cfr: bool | None = None
                    if deltas:
                        is_cfr = all(d > 1e-6 for d in deltas) and (max(deltas) - min(deltas) <= _CFR_DELTA_SPREAD_TOL_SEC)
                    duration_sec = stream_duration
                    if duration_sec is None:
                        if last_dur is not None:
                            duration_sec = pts_times[-1] + last_dur
                        elif deltas:
                            pos_deltas = [d for d in deltas if d > 0]
                            if pos_deltas:
                                duration_sec = pts_times[-1] + float(np.median(pos_deltas))
                    expected_frames = max(cv_count, header_nb or 0, len(pts_times))
                    truncated = (
                        (header_nb is not None and len(pts_times) < header_nb)
                        or (cv_count > 0 and len(pts_times) < cv_count)
                    )
                    return {
                        "pts_times": pts_times,
                        "duration_sec": duration_sec,
                        "expected_frames": expected_frames,
                        "actual_frames": len(pts_times),
                        "truncated": truncated,
                        "is_cfr": is_cfr,
                    }
                expected_frames = max(cv_count, header_nb or 0, len(packets))
                truncated = (
                    (header_nb is not None and len(packets) < header_nb)
                    or (cv_count > 0 and len(packets) < cv_count)
                )
                if truncated:
                    return {
                        "pts_times": None,
                        "duration_sec": stream_duration,
                        "expected_frames": expected_frames,
                        "actual_frames": len(packets),
                        "truncated": True,
                        "is_cfr": None,
                    }

    # Fallback without ffprobe: scan timestamps via a separate VideoCapture pass.
    if video_path.is_file():
        scan = cv2.VideoCapture(str(video_path))
        try:
            if scan.isOpened():
                raw_times: list[float] = []
                grabbed = 0
                while grabbed < 40000 and scan.grab():
                    grabbed += 1
                    raw_times.append(float(scan.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
                truncated = cv_count > 0 and grabbed < cv_count
                expected_frames = max(cv_count, grabbed)
                if len(raw_times) >= 2 and all(math.isfinite(t) for t in raw_times):
                    deltas = [b - a for a, b in zip(raw_times, raw_times[1:])]
                    if all(d > 1e-6 for d in deltas):
                        origin = raw_times[0]
                        pts_times = [t - origin for t in raw_times]
                        is_cfr = (max(deltas) - min(deltas)) <= _CFR_DELTA_SPREAD_TOL_SEC
                        duration_sec = pts_times[-1] + float(np.median(deltas))
                        return {
                            "pts_times": pts_times,
                            "duration_sec": duration_sec,
                            "expected_frames": expected_frames,
                            "actual_frames": grabbed,
                            "truncated": truncated,
                            "is_cfr": is_cfr,
                        }
                return {
                    "pts_times": None,
                    "duration_sec": None,
                    "expected_frames": expected_frames,
                    "actual_frames": grabbed,
                    "truncated": truncated,
                    "is_cfr": None,
                }
        finally:
            scan.release()
    return {
        "pts_times": None,
        "duration_sec": None,
        "expected_frames": max(0, cv_count),
        "actual_frames": max(0, cv_count),
        "truncated": False,
        "is_cfr": None,
    }


class _MonotonicFrameClock:
    """Strictly monotonic frame timestamp tracker (seconds from first frame).

    Prefers probed container PTS when available; otherwise reads
    ``CAP_PROP_POS_MSEC`` and falls back to nominal stepping without ever
    allowing timestamps to move backward relative to a prior frame.
    """

    def __init__(self, nominal_fps: float, probed_pts: list[float] | None = None):
        self.nominal_step = 1.0 / max(float(nominal_fps), 1e-6)
        self.probed_pts = probed_pts
        self.pts_first: float | None = None
        self.last_t: float | None = None
        self.pts_usable = True

    def tick(self, capture, frame_index: int) -> float:
        if self.probed_pts is not None and 0 <= frame_index < len(self.probed_pts):
            candidate = float(self.probed_pts[frame_index])
            if np.isfinite(candidate):
                if self.last_t is None:
                    self.last_t = max(0.0, candidate)
                    return self.last_t
                if candidate > self.last_t + 1e-9:
                    self.last_t = candidate
                    return self.last_t
        raw_pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if self.last_t is None:
            if np.isfinite(raw_pts) and raw_pts >= -1e-6:
                self.pts_first = raw_pts
            else:
                self.pts_usable = False
            self.last_t = 0.0
            return 0.0
        if self.pts_usable and self.pts_first is not None and np.isfinite(raw_pts):
            rel = raw_pts - self.pts_first
            if rel > self.last_t + 1e-6:
                self.last_t = rel
                return rel
            self.pts_usable = False
        nominal = frame_index * self.nominal_step
        next_t = max(self.last_t + self.nominal_step, nominal)
        self.last_t = next_t
        return next_t


def _validate_source_video(document: dict, capture, *, strict_video_fps: bool = False,
                           video_path: Path | None = None) -> dict[str, object]:
    """Validate source video against Cosmos metadata; allow timestamp alignment for arbitrary-FPS/VFR video."""
    metadata = document["Metadata"]
    anno_count = int(metadata["帧数"])
    if not _is_cosmos(document):
        return {
            "timestamp_aligned": False,
            "is_vfr": False,
            "video_fps": None,
            "video_count": anno_count,
            "expected_source_frames": anno_count,
            "probed_pts": None,
        }
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    expected_fps = float(metadata["fps"])
    expected_size = metadata.get("source_size_wh")
    actual_size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    if expected_size is not None and actual_size != list(expected_size):
        raise SystemExit(
            f"Cosmos processed video dimensions {actual_size} != calibration/input size {expected_size}; no implicit resizing"
        )

    timeline = _probe_video_timeline(video_path, capture) if video_path is not None else None
    if timeline is not None and timeline["truncated"]:
        raise RuntimeError(
            f"truncated or corrupt source video: container expects {timeline['expected_frames']} frames "
            f"but stream ended after {timeline['actual_frames']} frames"
        )

    pts_times = timeline["pts_times"] if timeline is not None else None
    is_cfr = timeline["is_cfr"] if timeline is not None else None
    probed_duration = timeline["duration_sec"] if timeline is not None else None
    expected_source_frames = (
        int(timeline["expected_frames"])
        if (timeline is not None and int(timeline["expected_frames"]) > 0)
        else count
    )

    same_fps = np.isfinite(fps) and math.isclose(fps, expected_fps, rel_tol=0.0, abs_tol=0.01)
    has_verified_timeline = pts_times is not None and len(pts_times) >= 2 and is_cfr is not None
    if has_verified_timeline:
        deltas = [b - a for a, b in zip(pts_times, pts_times[1:])]
        expected_step = 1.0 / expected_fps
        step_consistent = all(
            d > 1e-6 and abs(d - expected_step) <= _CFR_DELTA_SPREAD_TOL_SEC
            for d in deltas
        )
        on_expected_cfr_grid = (
            is_cfr is True
            and step_consistent
            and len(pts_times) == anno_count
            and all(abs(t - idx / expected_fps) <= _CFR_GRID_TOL_SEC for idx, t in enumerate(pts_times))
        )
    elif strict_video_fps:
        raise ValueError(
            f"Cosmos requires a verified constant-frame-rate {expected_fps:g}fps per-frame PTS timeline "
            "under --strict-video-fps; could not verify frame timestamps"
        )
    else:
        on_expected_cfr_grid = same_fps and count == anno_count

    if on_expected_cfr_grid and count == anno_count:
        return {
            "timestamp_aligned": False,
            "is_vfr": False,
            "video_fps": expected_fps,
            "video_count": anno_count,
            "expected_source_frames": anno_count,
            "probed_pts": pts_times,
        }

    is_vfr = is_cfr is False
    if strict_video_fps:
        if is_vfr:
            raise ValueError(
                f"Cosmos requires constant-frame-rate {expected_fps:g}fps video; "
                "detected variable-frame-rate (VFR) timestamps"
            )
        if same_fps and count != anno_count:
            raise ValueError(f"Cosmos processed video frame count {count} != {anno_count} (including I0)")
        raise ValueError(
            f"Cosmos requires the processed {expected_fps:g}fps CFR video, got {fps:g}fps "
            f"(frame timestamps do not match {expected_fps:g}fps CFR grid)"
        )

    if same_fps and not is_vfr and count != anno_count:
        raise SystemExit(f"Cosmos processed video frame count {count} != {anno_count} (including I0)")

    if probed_duration is not None and np.isfinite(probed_duration) and float(probed_duration) > 0:
        video_duration = float(probed_duration)
        effective_fps = (expected_source_frames / video_duration) if expected_source_frames >= 2 else fps
    else:
        if not np.isfinite(fps) or fps <= 0 or count < 2:
            raise SystemExit(
                f"Cosmos requires a valid source video frame rate and frame count, got {count} frames @ {fps:g}fps"
            )
        video_duration = count / fps
        effective_fps = fps

    if not np.isfinite(effective_fps) or effective_fps <= 0 or expected_source_frames < 2:
        raise SystemExit(
            f"Cosmos requires a valid source video frame rate and frame count, "
            f"got {expected_source_frames} frames @ {effective_fps:g}fps"
        )

    expected_duration = anno_count / expected_fps
    duration_tol = min(0.25, max(0.08, 0.35 * expected_duration))
    if abs(video_duration - expected_duration) > duration_tol:
        raise SystemExit(
            f"Cosmos video duration {video_duration:.3f}s ({expected_source_frames} frames @ {effective_fps:g}fps) "
            f"disagrees with {anno_count}-frame {expected_fps:g}fps result duration {expected_duration:.3f}s "
            f"(tolerance {duration_tol:.2f}s)"
        )

    if is_vfr:
        rounded = round(effective_fps)
        output_fps = (
            float(rounded)
            if (15 <= rounded <= 120 and abs(effective_fps - rounded) <= 0.25)
            else max(expected_fps, float(effective_fps))
        )
        output_count = max(1, int(round(video_duration * output_fps)))
        return {
            "timestamp_aligned": True,
            "is_vfr": True,
            "video_fps": output_fps,
            "video_count": output_count,
            "expected_source_frames": expected_source_frames,
            "probed_pts": pts_times,
        }

    output_fps = float(fps) if (np.isfinite(fps) and fps > 0) else float(effective_fps)
    return {
        "timestamp_aligned": True,
        "is_vfr": False,
        "video_fps": output_fps,
        "video_count": expected_source_frames,
        "expected_source_frames": expected_source_frames,
        "probed_pts": pts_times,
    }


def _source_skeleton_pixels(joints_world: np.ndarray, direct_pixels: np.ndarray, pose: np.ndarray,
                            intrinsic: np.ndarray, pose_valid: bool) -> np.ndarray:
    pixels = np.asarray(direct_pixels, dtype=np.float64).copy()
    if pose_valid:
        camera = _camera_coordinates(joints_world, pose)
        front = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 1e-6)
        if not np.isfinite(pixels).all() and np.isfinite(intrinsic).all():
            pixels, _, _ = _project_camera(camera, intrinsic)
        pixels[~front] = np.nan
    return pixels


def _draw_projection_notice(canvas: np.ndarray, intrinsic: np.ndarray) -> None:
    if np.isfinite(intrinsic).all():
        return
    # Draw on the final overlay pane, never on the source before its hand crop.
    # Width-fit the two lines so the notice also survives smaller output sizes.
    height, width = canvas.shape[:2]
    if width < 12 or height < 24:
        return
    lines = ("source projection unavailable:", "no camera calibration")
    margin = min(16, max(4, width // 40))
    scale = min(0.55, (width - 2 * margin) / max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][0] for line in lines))
    thickness = 1 if scale < 0.5 else 2
    metrics = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness) for line in lines]
    line_height = max(size[1] + baseline for size, baseline in metrics) + 6
    top = min(80, max(4, height - 2 * line_height - 4))
    for index, (line, (size, _)) in enumerate(zip(lines, metrics)):
        cv2.putText(canvas, line, (margin, top + size[1] + index * line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 215, 255), thickness, cv2.LINE_AA)


def _render_source_hand(source: np.ndarray, side: int, joints_world: np.ndarray, direct_pixels: np.ndarray,
                        beta: np.ndarray, pose: np.ndarray, intrinsic: np.ndarray, pose_valid: bool,
                        assets: HandSurfaceAssets | None) -> tuple[np.ndarray | None, int]:
    if not np.isfinite(joints_world).all():
        return None, 0
    side_name = "left" if side == 0 else "right"
    mesh = assets.reconstruct(side_name, beta, joints_world) if assets is not None and _has_beta(beta) else None
    drawn = 0
    if mesh is not None and pose_valid and np.isfinite(intrinsic).all():
        mesh_camera = _camera_coordinates(mesh, pose)
        mesh_pixels, _, _ = _project_camera(mesh_camera, intrinsic)
        projected_joints, _, _ = _project_camera(_camera_coordinates(joints_world, pose), intrinsic)
        if np.isfinite(direct_pixels).all():
            fit = _anchored_affine(projected_joints, direct_pixels)
            if fit is not None:
                mesh_pixels = _apply_anchored_affine(mesh_pixels, projected_joints[0], fit)
                warped_joints = _apply_anchored_affine(projected_joints, projected_joints[0], fit)
                joint_residual = direct_pixels[MANO16_TO_JSON21] - warped_joints[MANO16_TO_JSON21]
                mesh_pixels += assets.models[side_name]["weights"] @ joint_residual
        drawn = _draw_mesh_pixels(
            source, mesh_pixels, mesh_camera, assets.faces(side_name),
            HAND_COLORS[side], alpha=0.45, edges=False, y_up=False,
        )
    skeleton_pixels = _source_skeleton_pixels(joints_world, direct_pixels, pose, intrinsic, pose_valid)
    _draw_source_skeleton(source, skeleton_pixels, HAND_COLORS[side], draw_palm=(drawn == 0))
    return mesh, drawn


def _render_world(size: tuple[int, int], pose: np.ndarray, centers: np.ndarray, frame_index: int,
                  frame_joints: list[np.ndarray], meshes: list[np.ndarray | None], assets: HandSurfaceAssets | None,
                  frame_betas: list[np.ndarray] | None = None, intrinsic: np.ndarray | None = None,
                  source_size: tuple[int, int] | None = None,
                  view: dict[str, np.ndarray | float] | None = None,
                  floor: dict[str, np.ndarray] | None = None,
                  background: np.ndarray | None = None) -> np.ndarray:
    del frame_betas, intrinsic, source_size
    width, height = size
    canvas = _spatial_background(width, height) if background is None else background.copy()
    frustum_hull = _camera_frustum_hull()
    if view is None or floor is None:
        # Single-frame callers (tests, stills) solve the view from this one
        # pose; the render loop passes the clip-wide smoothed track instead.
        single_view, report = _single_pose_view(pose, frame_joints, frustum_hull, width, height)
        view = single_view if view is None else view
        floor = report["floor"] if floor is None else floor
    _draw_floor_grid(canvas, floor, view)

    # Subtle perspective-projected floor drop shadows, tinted rings, and faint plumb lines
    # ground camera (higher, behind) and hands (lower, forward) unmistakably in 3D.
    shadow_targets: list[tuple[np.ndarray, float, tuple[int, int, int]]] = [
        (np.asarray(pose[:3, 3], dtype=np.float64), 0.068, TRAIL_COLOR)
    ]
    for side in range(2):
        joints_world = frame_joints[side]
        if np.asarray(joints_world).shape == (21, 3) and np.isfinite(joints_world).all():
            palm_center = np.asarray(joints_world, dtype=np.float64)[list(PALM_RING)].mean(axis=0)
            shadow_targets.append((palm_center, 0.058, HAND_COLORS[side]))
    _draw_floor_shadows(canvas, floor, view, shadow_targets)

    # Unified back-to-front Z-depth painter queue across ALL 3D primitives:
    # trajectory trail, translucent camera frustum faces + subdivided edges,
    # both hands' shaded MANO triangles, and 21-joint skeletons.
    queue: list[tuple[float, int, str, tuple]] = []

    trajectory = _trajectory_upto(centers, frame_index)
    if len(trajectory) >= 2:
        trail_th = 3 if width >= 500 else 2
        _draw_view_line(canvas, trajectory, view, TRAIL_COLOR, trail_th, queue=queue, depth_cue=True)
    _draw_camera_frustum(canvas, pose, view, queue=queue)

    for side in range(2):
        joints_world = frame_joints[side]
        if np.asarray(joints_world).shape != (21, 3) or not np.isfinite(joints_world).all():
            continue
        mesh = meshes[side]
        if mesh is not None and assets is not None:
            pixels, _, _, xyz = _project_view(mesh, view, (width, height))
            _draw_mesh_pixels(
                canvas, pixels, xyz, assets.faces("left" if side == 0 else "right"),
                HAND_COLORS[side], alpha=1.0, edges=False, y_up=True, queue=queue,
            )
            _draw_world_skeleton(canvas, joints_world, view, HAND_COLORS[side], draw_palm=False, queue=queue)
        else:
            _draw_world_skeleton(canvas, joints_world, view, HAND_COLORS[side], draw_palm=True, queue=queue)

    depth_range = None
    if queue:
        zs = [entry[0] for entry in queue]
        depth_range = (min(zs), max(zs))
    _flush_scene_queue(canvas, queue, depth_range=depth_range)
    return canvas


# Three-pane layout: overlay | 3D trajectory | 3D upper body at 1920 px
# as 760 / 580 / 580 columns over one full-width caption & timeline strip.
_THREE_PANE_COLUMNS = (760, 580, 580)
_THREE_PANE_TITLES = ("Video · Hand Overlay", "3D Trajectory", "3D Upper Body")
_THREE_PANE_REF = (1920, 914)


def _caption_band(output_height: int) -> int:
    return min(230, max(165, int(round(output_height * 0.189))))


def _three_pane_layout(width: int, height: int) -> dict[str, object]:
    """Pane rectangles (x, y, w, h): equal height, the columns fill the width."""
    band = _caption_band(height)
    pane_height = height - band
    total = float(sum(_THREE_PANE_COLUMNS))
    first = int(round(width * _THREE_PANE_COLUMNS[0] / total))
    second = int(round((width - first) * _THREE_PANE_COLUMNS[1] / (total - _THREE_PANE_COLUMNS[0])))
    widths = (first, second, width - first - second)
    xs = (0, first, first + second)
    return {"band": band, "pane_height": pane_height,
            "panes": [(x, 0, w, pane_height) for x, w in zip(xs, widths)]}


def _body_pane_module():
    """The sibling body_pane module, both as a package import and as a script."""
    if __package__:
        from . import body_pane
        return body_pane
    try:
        import body_pane
    except ModuleNotFoundError as exc:
        if exc.name != "body_pane":
            raise
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("body_pane", Path(__file__).with_name("body_pane.py"))
        body_pane = module_from_spec(spec)
        spec.loader.exec_module(body_pane)
    return body_pane


def _overlay_crop(joints_px: list[np.ndarray], source_size: tuple[int, int], pane_size: tuple[int, int],
                  start: int, stop: int) -> tuple[int, int, int, int]:
    """Static source window (x, y, w, h) with the pane's aspect, centred on the hands.

    The largest window of the pane's aspect that fits the source, positioned once for
    the clip at the middle of the annotated hand pixel range (frame centre without
    hand pixels), so the overlay fills its pane without letterboxing or panning.
    """
    source_w, source_h = source_size
    aspect = pane_size[0] / max(pane_size[1], 1)
    if source_w / max(source_h, 1) > aspect:
        crop_h, crop_w = source_h, min(source_w, max(1, int(round(source_h * aspect))))
    else:
        crop_w, crop_h = source_w, min(source_h, max(1, int(round(source_w / aspect))))
    pixels = np.concatenate([np.asarray(side[start:stop], dtype=np.float64).reshape(-1, 2) for side in joints_px])
    pixels = pixels[np.isfinite(pixels).all(axis=1)]
    inside = pixels[(pixels[:, 0] >= 0) & (pixels[:, 0] < source_w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < source_h)]
    if len(inside):
        centre = 0.5 * (inside.min(axis=0) + inside.max(axis=0))
    else:
        centre = np.asarray((source_w * 0.5, source_h * 0.5))
    x = int(np.clip(round(centre[0] - crop_w / 2), 0, source_w - crop_w))
    y = int(np.clip(round(centre[1] - crop_h / 2), 0, source_h - crop_h))
    return x, y, crop_w, crop_h


def _draw_pane_title(canvas: np.ndarray, x: int, text: str, scale: float, *, show_hand_legend: bool = False) -> None:
    """Draw Gallery translucent dark pill header (#0D1421 @ 78%, 1px #25324A border)."""
    height, width = canvas.shape[:2]
    s = max(0.45, float(scale))
    margin_x = max(8, int(round(14 * s)))
    margin_y = max(8, int(round(14 * s)))
    pad_x = max(8, int(round(12 * s)))
    pad_y = max(5, int(round(7 * s)))
    radius = max(4, int(round(7 * s)))
    font_size = max(11, int(round(15 * s)))
    legend_size = max(10, int(round(13 * s)))
    dot_r = max(3, int(round(4 * s)))

    pil_font = _text_font(font_size, bold=True)
    pil_legend = _text_font(legend_size, bold=True)
    if Image is not None and ImageDraw is not None and pil_font is not None and pil_legend is not None:
        tb = pil_font.getbbox(text)
        tw = max(1, int(tb[2] - tb[0]))
        th = max(1, int(tb[3] - tb[1]))
        legend_extra = 0
        if show_hand_legend:
            lb_l = pil_legend.getbbox("L")
            lb_r = pil_legend.getbbox("R")
            lw_l = int(lb_l[2] - lb_l[0])
            lw_r = int(lb_r[2] - lb_r[0])
            sep_gap = max(8, int(round(12 * s)))
            item_gap = max(6, int(round(10 * s)))
            legend_extra = sep_gap + 1 + sep_gap + (dot_r * 2 + 4 + lw_l) + item_gap + (dot_r * 2 + 4 + lw_r)
        pill_w = tw + legend_extra + 2 * pad_x
        pill_h = max(th, dot_r * 2 + 2) + 2 * pad_y
        x0 = max(0, x + margin_x)
        y0 = max(0, margin_y)
        x1 = min(width, x0 + pill_w)
        y1 = min(height, y0 + pill_h)
        roi = canvas[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[1] < 4 or roi.shape[0] < 4:
            return
        layer = roi.copy()
        _draw_rounded_rect(layer, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, radius, BAND_BG_COLOR, -1)
        cv2.addWeighted(layer, 0.78, roi, 0.22, 0.0, roi)
        _draw_rounded_rect(roi, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, radius, DIVIDER_COLOR, 1)
        pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        ty = (roi.shape[0] - th) // 2 - tb[1]
        draw.text((pad_x - tb[0], ty), text, font=pil_font, fill=_bgr_to_rgb(TEXT_PRIMARY))
        legend_dots: list[tuple[int, int, tuple[int, int, int]]] = []
        if show_hand_legend and roi.shape[1] >= pad_x + tw + legend_extra:
            cx = pad_x + tw + sep_gap
            draw.line((cx, pad_y, cx, roi.shape[0] - pad_y), fill=_bgr_to_rgb(DIVIDER_COLOR), width=1)
            cx += 1 + sep_gap
            cy_mid = roi.shape[0] // 2
            for tag, lb, col in (("L", lb_l, HAND_COLORS[0]), ("R", lb_r, HAND_COLORS[1])):
                legend_dots.append((cx + dot_r, cy_mid, col))
                cx += dot_r * 2 + 4
                lh = int(lb[3] - lb[1])
                draw.text((cx - lb[0], (roi.shape[0] - lh) // 2 - lb[1]), tag, font=pil_legend, fill=_bgr_to_rgb(col))
                cx += int(lb[2] - lb[0]) + item_gap
        roi[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        for dx, dy, col in legend_dots:
            cv2.circle(roi, (dx, dy), dot_r, col, -1, cv2.LINE_AA)
        return

    # OpenCV fallback when Pillow is unavailable.
    ascii_text = text.replace("·", "|")
    cv_scale = max(0.38, 0.50 * s)
    cv_thick = max(1, int(round(1.3 * s)))
    (tw, th), _ = cv2.getTextSize(ascii_text, cv2.FONT_HERSHEY_SIMPLEX, cv_scale, cv_thick)
    legend_extra = max(48, int(round(68 * s))) if show_hand_legend else 0
    pill_w = tw + legend_extra + 2 * pad_x
    pill_h = th + 2 * pad_y
    x0 = max(0, x + margin_x)
    y0 = max(0, margin_y)
    x1 = min(width, x0 + pill_w)
    y1 = min(height, y0 + pill_h)
    roi = canvas[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[1] < 4 or roi.shape[0] < 4:
        return
    layer = roi.copy()
    _draw_rounded_rect(layer, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, radius, BAND_BG_COLOR, -1)
    cv2.addWeighted(layer, 0.78, roi, 0.22, 0.0, roi)
    _draw_rounded_rect(roi, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, radius, DIVIDER_COLOR, 1)
    cv2.putText(roi, ascii_text, (pad_x, pad_y + th), cv2.FONT_HERSHEY_SIMPLEX, cv_scale, TEXT_PRIMARY, cv_thick, cv2.LINE_AA)
    if show_hand_legend and roi.shape[1] >= pad_x + tw + legend_extra:
        cx = pad_x + tw + max(8, int(round(10 * s)))
        cy_mid = roi.shape[0] // 2
        for tag, col in (("L", HAND_COLORS[0]), ("R", HAND_COLORS[1])):
            cv2.circle(roi, (cx + dot_r, cy_mid), dot_r, col, -1, cv2.LINE_AA)
            cx += dot_r * 2 + 4
            cv2.putText(roi, tag, (cx, pad_y + th), cv2.FONT_HERSHEY_SIMPLEX, cv_scale * 0.9, col, cv_thick, cv2.LINE_AA)
            cx += max(14, int(round(18 * s)))


def _download_video_address(address: str) -> tuple[Path, Path | None]:
    parsed = urlparse(address)
    if parsed.scheme not in ("http", "https"):
        return Path(address).expanduser(), None

    temp_dir = Path(tempfile.mkdtemp(prefix="ego-render-video-"))
    suffix = Path(parsed.path).suffix or ".mp4"
    destination = temp_dir / f"source{suffix}"
    request = Request(address, headers={"User-Agent": "ego-json-renderer/1.0"})
    received = 0
    limit = 8 * 1024 * 1024 * 1024
    try:
        with urlopen(request, timeout=60) as response, destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > limit:
                    raise RuntimeError("remote video exceeds the 8 GiB limit")
                output.write(chunk)
        if received == 0:
            raise RuntimeError("remote video download is empty")
        return destination, temp_dir
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotation_json", type=Path, help="v3 annotation or Cosmos e2e JSON")
    parser.add_argument("--camera", type=Path, default=None, help="Cosmos calibration JSON for the exact processed video")
    parser.add_argument("--video", required=True, help="source video (Cosmos: exact processed input): path or HTTP(S) URL")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output MP4")
    parser.add_argument("--mano-dir", type=Path, default=Path(__file__).resolve().parent / "mano", help="operator-supplied licensed hand-model asset directory")
    parser.add_argument("--fps", type=float, default=None, help="output FPS; required for DAG, must equal metadata for Cosmos")
    parser.add_argument("--width", type=int, default=None, help="output width; defaults to source width")
    parser.add_argument("--height", type=int, default=None, help="output height; defaults to source height")
    parser.add_argument("--start-frame", type=int, default=1, help="first 1-based frame to render")
    parser.add_argument("--max-frames", type=int, default=None, help="optional number of frames to render")
    parser.add_argument("--labels", type=Path, default=None,
                        help="AR label sidecar (ego-anno-ar-labels/v1) to draw time-synced in the caption band")
    parser.add_argument("--activities", type=Path, default=None,
                        help="optional AR activities JSON (anneal.ar.activities.v1); auto-discovered from sibling ar-activities.json when omitted")
    parser.add_argument("--timing-policy", choices=("pts", "cfr_verified"), default="pts",
                        help="label time mapping: container frame PTS (default) or verified-CFR index mapping")
    parser.add_argument("--world-up", type=str, default=None,
                        help="optional gravity up vector 'x,y,z' in the result's world frame; estimated when omitted")
    parser.add_argument("--layout", choices=("three-pane", "two-pane"), default="three-pane",
                        help="three-pane (default, 1920x1080): overlay | follow view | measured camera/hands; "
                             "two-pane: overlay | follow view at the source size")
    parser.add_argument("--strict-video-fps", action="store_true",
                        help="require exact 1:1 processed 15fps video match (used for saved e2e bundles)")
    args = parser.parse_args()
    three_pane = args.layout == "three-pane"
    world_up = None
    if args.world_up is not None:
        try:
            world_up = np.asarray([float(value) for value in args.world_up.split(",")], dtype=np.float64)
        except ValueError:
            raise SystemExit("--world-up must be three comma-separated numbers")
        if world_up.shape != (3,) or not np.isfinite(world_up).all() or np.linalg.norm(world_up) < 1e-9:
            raise SystemExit("--world-up must be a finite non-zero 'x,y,z' vector")

    # Cosmos results carry joints but no shape: with hand assets on hand the
    # converter fits one beta per side from the clip, otherwise it stays None
    # and both panes draw the measured skeletons.
    assets = HandSurfaceAssets(args.mano_dir) if HandSurfaceAssets.present(args.mano_dir) else None
    document, intrinsic, poses, joints, joints_px, betas, pose_valid = _load_document(
        args.annotation_json, args.camera, fit_shape=assets.fit_shape if assets is not None else None)
    frame_count = int(document["Metadata"]["帧数"])
    subtitles = document.get("字幕", [])
    sidecar = _load_labels(args.labels) if args.labels is not None else None
    activities_items = None
    if args.activities is not None:
        activities_items = _load_activities(args.activities)
    elif args.labels is not None:
        sibling_activities = _labels_module().discover_sibling_activities(args.labels)
        if sibling_activities is not None:
            activities_items = _load_activities(sibling_activities)
    label_prefix = ""
    if sidecar is None:
        label_segments = None
        label_notice = "AR labels: not provided"
    else:
        label_segments = sidecar["segments"]
        label_notice = None if label_segments else "AR labels: no labeled intervals"
    timeline_tracks, resolved_label_segments = _build_timeline_tracks(label_segments, activities_items)
    if assets is None:
        assets = _load_assets_if_needed(args.mano_dir, joints, betas)

    try:
        video_path, downloaded_video_dir = _download_video_address(args.video)
    except Exception as exc:
        raise SystemExit(f"cannot download video: {exc}") from exc
    if not video_path.is_file():
        if downloaded_video_dir is not None:
            shutil.rmtree(downloaded_video_dir, ignore_errors=True)
        raise SystemExit(f"video does not exist: {video_path}")

    capture = None
    writer = None
    temp_output: Path | None = None
    source_width = source_height = None
    anno_fps = _output_fps(document, args.fps)
    try:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise SystemExit(f"cannot open video: {video_path}")
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_info = _validate_source_video(
            document, capture, strict_video_fps=args.strict_video_fps, video_path=video_path
        )
        timestamp_aligned = bool(video_info["timestamp_aligned"])
        is_vfr = bool(video_info["is_vfr"])
        probed_pts = video_info["probed_pts"]
        expected_source_frames = int(video_info["expected_source_frames"])
        output_fps = float(video_info["video_fps"]) if timestamp_aligned else anno_fps
        total_frames = int(video_info["video_count"]) if timestamp_aligned else frame_count

        needs_label_time = label_segments is not None or bool(activities_items)
        if is_vfr and needs_label_time and args.timing_policy == "cfr_verified":
            raise SystemExit(
                "video is not constant-frame-rate; timing_policy=cfr_verified does not apply"
            )

        if three_pane:
            output_width = int(args.width or 1920)
            output_height = int(args.height or 1080)
        else:
            output_width = int(args.width or source_width or 1920)
            output_height = int(args.height or source_height or 1080)
        output_width -= output_width % 2
        output_height -= output_height % 2
        band_height = _caption_band(output_height)
        pane_height = output_height - band_height
        pane_width = output_width // 2
        if three_pane:
            layout = _three_pane_layout(output_width, output_height)
            overlay_rect, world_rect, body_rect = layout["panes"]
            world_size = (world_rect[2], pane_height)
            title_scale = min(pane_height / _THREE_PANE_REF[1], output_width / _THREE_PANE_REF[0])
        else:
            world_size = (pane_width, pane_height)

        start = max(0, int(args.start_frame) - 1)
        stop = total_frames if args.max_frames is None else min(total_frames, start + max(0, int(args.max_frames)))
        if start >= stop:
            raise SystemExit("empty render range")
        if capture is not None and not timestamp_aligned:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp_fd, temp_output_str = tempfile.mkstemp(
            prefix=".ego-render-",
            suffix=args.output.suffix or ".mp4",
            dir=str(args.output.parent),
        )
        os.close(temp_fd)
        temp_output = Path(temp_output_str)
        writer = cv2.VideoWriter(str(temp_output), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (output_width, output_height))
        if not writer.isOpened():
            raise SystemExit(f"cannot open writer: {args.output}")

        centers = np.where(pose_valid[:, None], poses[:, :3, 3], np.nan)
        # The observer track is solved offline from every valid camera pose and
        # every hand joint (sampled at anno_fps), so per-frame rendering only looks its view up.
        world_cam_verts = _camera_frustum_hull()
        views, track = _follow_view_track(poses, pose_valid, joints, world_cam_verts, world_size[0], world_size[1],
                                          fps=anno_fps, world_up=world_up)
        if three_pane:
            # Same up vector as the follow view: both 3D panes stand on one gravity.
            body_pane = _body_pane_module().BodyPane(poses, pose_valid, joints, track["up"], anno_fps,
                                                     (body_rect[2], pane_height))
            crop_start, crop_stop = (0, frame_count) if timestamp_aligned else (start, stop)
            crop = _overlay_crop(joints_px, (source_width, source_height), (overlay_rect[2], pane_height),
                                 crop_start, crop_stop)
        world_background = _spatial_background(*world_size)
        gravity = track["gravity"]
        print("world-up: branch={} eigen_ratio={:.2f} up=[{:.4f}, {:.4f}, {:.4f}] observer_side={}".format(
            gravity["branch"], float(gravity["eigen_ratio"]), *[float(v) for v in track["up"]],
            "camera-left" if track["side"] < 0 else "camera-right"))
        cursor = 0
        while cursor < len(subtitles) and int(subtitles[cursor]["起始帧"][1]) < start + 1:
            cursor += 1
        # Labels and timestamp-aligned videos index by the full video's presentation
        # timeline: decoding starts at frame 0 even for a subrange render.
        if (needs_label_time or timestamp_aligned) and start > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        clock = _LabelClock(args.timing_policy) if (needs_label_time and not is_vfr) else None
        source_mesh_faces = 0
        world_mesh_faces = 0
        rendered = 0
        total_duration_sec = max(0.0, float(total_frames - 1) / max(output_fps, 1e-6))
        max_track_end = max(
            (float(seg[1]) for trk in timeline_tracks for seg in trk["segments"]),
            default=0.0,
        )
        timeline_duration_sec = max(float(total_frames) / max(output_fps, 1e-6), max_track_end, 1e-3)

        def _render_and_write(source_frame: np.ndarray, anno_index: int, out_frame_index: int,
                              label_lines: list[str] | None,
                              activity_lines: list[str] | None = None,
                              current_time_sec: float | None = None,
                              active_act_label: str | None = None) -> None:
            nonlocal source_mesh_faces, world_mesh_faces, cursor, rendered
            frame_joints: list[np.ndarray] = [joints[0][anno_index], joints[1][anno_index]]
            meshes: list[np.ndarray | None] = [None, None]
            for side in range(2):
                meshes[side], drawn = _render_source_hand(
                    source_frame, side, frame_joints[side], joints_px[side][anno_index],
                    betas[side][anno_index], poses[anno_index], intrinsic, bool(pose_valid[anno_index]), assets,
                )
                source_mesh_faces += drawn

            if pose_valid[anno_index]:
                world = _render_world(world_size, poses[anno_index], centers, anno_index, frame_joints, meshes, assets,
                                      [betas[0][anno_index], betas[1][anno_index]], intrinsic,
                                      (source_width, source_height), view=views[anno_index],
                                      floor=track["floor"], background=world_background)
                for side, side_name in ((0, "left"), (1, "right")):
                    if meshes[side] is not None:
                        world_mesh_faces += len(assets.faces(side_name))
            else:
                world = world_background.copy()
                cv2.putText(world, "camera pose unavailable", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, HAND_COLORS[1], 2, cv2.LINE_AA)

            structured, narrative, cursor = _subtitle_for_frame(
                subtitles, anno_index, cursor, cosmos=_is_cosmos(document)
            )
            canvas = np.full((output_height, output_width, 3), BAND_BG_COLOR, dtype=np.uint8)
            if three_pane:
                x, y, w, h = crop
                canvas[:pane_height, :overlay_rect[2]] = cv2.resize(
                    source_frame[y:y + h, x:x + w], (overlay_rect[2], pane_height), interpolation=cv2.INTER_AREA)
                canvas[:pane_height, world_rect[0]:world_rect[0] + world_rect[2]] = world
                faces = [assets.faces(name) if meshes[side] is not None else None
                         for side, name in ((0, "left"), (1, "right"))]
                canvas[:pane_height, body_rect[0]:body_rect[0] + body_rect[2]] = body_pane.render(
                    anno_index, frame_joints, meshes, faces)
                # Crisp 1px #25324A vertical dividers between the 3 panes.
                for rect in (world_rect, body_rect):
                    canvas[:pane_height, rect[0]:rect[0] + 1] = DIVIDER_COLOR
                for pane_idx, (rect, title) in enumerate(zip(layout["panes"], _THREE_PANE_TITLES)):
                    _draw_pane_title(canvas, rect[0], title, title_scale, show_hand_legend=(pane_idx == 0))
            else:
                canvas[:pane_height, :pane_width] = _resize_to_contain(source_frame, pane_width, pane_height)
                canvas[:pane_height, pane_width:pane_width * 2] = world
                canvas[:pane_height, pane_width:pane_width + 1] = DIVIDER_COLOR
                two_scale = min(pane_height / _THREE_PANE_REF[1], output_width / _THREE_PANE_REF[0])
                _draw_pane_title(canvas, 0, _THREE_PANE_TITLES[0], two_scale, show_hand_legend=True)
                _draw_pane_title(canvas, pane_width, _THREE_PANE_TITLES[1], two_scale, show_hand_legend=False)
            _draw_projection_notice(canvas[:pane_height, :overlay_rect[2] if three_pane else pane_width], intrinsic)
            if activity_lines:
                _draw_subtitle(canvas, structured, narrative, out_frame_index, total_frames, band_height,
                               label_lines=label_lines, label_notice=label_notice,
                               activity_lines=activity_lines)
            else:
                _draw_subtitle(canvas, structured, narrative, out_frame_index, total_frames, band_height,
                               label_lines=label_lines, label_notice=label_notice)
            display_time_sec = (
                float(current_time_sec)
                if current_time_sec is not None
                else out_frame_index / max(output_fps, 1e-6)
            )
            if timeline_tracks:
                _draw_band_timeline(
                    canvas, band_height, timeline_tracks,
                    display_time_sec, timeline_duration_sec,
                    out_frame_index, total_frames, total_duration_sec,
                    active_activity_label=active_act_label,
                )
            else:
                _draw_band_timecode(
                    canvas, band_height, display_time_sec,
                    total_duration_sec, out_frame_index, total_frames,
                )
            writer.write(canvas)
            rendered += 1

        if timestamp_aligned and is_vfr:
            # Resample variable-frame-rate input onto a constant CFR output timeline
            # t_out = out_idx / output_fps so video motion, 15 Hz pose overlay, and
            # ar-wgo.json real-second captions stay 100% locked to playback time.
            src_clock = _MonotonicFrameClock(output_fps, probed_pts=probed_pts)
            decoded_src = 0

            def _read_next_src():
                nonlocal decoded_src
                ok_src, frm = capture.read()
                if not ok_src:
                    if expected_source_frames > 0 and decoded_src < expected_source_frames:
                        raise RuntimeError(
                            f"truncated or corrupt source video: decoded {decoded_src} of "
                            f"{expected_source_frames} expected frames"
                        )
                    return None
                t_val = src_clock.tick(capture, decoded_src)
                decoded_src += 1
                return t_val, frm

            curr = _read_next_src()
            if curr is None:
                raise RuntimeError("truncated or corrupt source video: decoded 0 frames")
            nxt = _read_next_src()
            for out_idx in range(start, stop):
                t_out = out_idx / output_fps
                while nxt is not None and abs(nxt[0] - t_out) <= abs(curr[0] - t_out):
                    curr = nxt
                    nxt = _read_next_src()
                anno_index = min(frame_count - 1, max(0, int(round(t_out * anno_fps))))
                label_lines = (
                    _label_lines_for_frame(resolved_label_segments, t_out, label_prefix, output_width - 36)
                    if resolved_label_segments is not None
                    else None
                )
                active_seg_indices = (
                    _active_segment_indices(label_segments, t_out)
                    if label_segments is not None
                    else None
                )
                active_act_label = (
                    _labels_module().active_activity(
                        activities_items, t_out, active_segment_indices=active_seg_indices,
                    )
                    if activities_items
                    else None
                )
                activity_lines = (
                    _activity_lines_for_frame(
                        activities_items, t_out, output_width - 36,
                        active_segment_indices=active_seg_indices,
                    )
                    if activities_items
                    else None
                )
                _render_and_write(
                    curr[1].copy(), anno_index, out_idx, label_lines, activity_lines,
                    current_time_sec=t_out, active_act_label=active_act_label,
                )
            if stop == total_frames:
                while nxt is not None:
                    nxt = _read_next_src()
                if expected_source_frames > 0 and decoded_src < expected_source_frames:
                    raise RuntimeError(
                        f"truncated or corrupt source video: decoded {decoded_src} of "
                        f"{expected_source_frames} expected frames"
                    )
        else:
            frame_clock = _MonotonicFrameClock(output_fps, probed_pts=probed_pts) if timestamp_aligned else None
            for frame_index in range(0 if (clock is not None or timestamp_aligned) else start, stop):
                ok, source = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"truncated or corrupt source video: decoded {frame_index} of {stop} expected frames"
                    )
                if timestamp_aligned:
                    assert frame_clock is not None
                    t_sec = frame_clock.tick(capture, frame_index)
                    anno_index = min(frame_count - 1, max(0, int(round(t_sec * anno_fps))))
                else:
                    anno_index = frame_index
                if clock is not None:
                    label_time = clock.tick(capture, frame_index)
                    if frame_index < start:
                        continue
                    label_lines = (
                        _label_lines_for_frame(resolved_label_segments, label_time, label_prefix, output_width - 36)
                        if resolved_label_segments is not None
                        else None
                    )
                    active_seg_indices = (
                        _active_segment_indices(label_segments, label_time)
                        if label_segments is not None
                        else None
                    )
                    active_act_label = (
                        _labels_module().active_activity(
                            activities_items, label_time, active_segment_indices=active_seg_indices,
                        )
                        if activities_items
                        else None
                    )
                    activity_lines = (
                        _activity_lines_for_frame(
                            activities_items, label_time, output_width - 36,
                            active_segment_indices=active_seg_indices,
                        )
                        if activities_items
                        else None
                    )
                    frame_time_sec = label_time
                else:
                    if frame_index < start:
                        continue
                    label_lines = None
                    activity_lines = None
                    active_act_label = None
                    frame_time_sec = frame_index / max(output_fps, 1e-6)
                _render_and_write(
                    source, anno_index, frame_index, label_lines, activity_lines,
                    current_time_sec=frame_time_sec, active_act_label=active_act_label,
                )

        expected_rendered = stop - start
        if rendered != expected_rendered:
            raise RuntimeError(
                f"incomplete render: wrote {rendered} of {expected_rendered} expected frames"
            )
        real_writer = type(writer).__module__.startswith("cv2")
        writer.release()
        writer = None
        if temp_output.is_file() and temp_output.stat().st_size > 0:
            os.replace(str(temp_output), str(args.output))
            temp_output = None
        elif real_writer:
            raise RuntimeError("renderer produced an empty output MP4")
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if temp_output is not None and temp_output.exists():
            try:
                temp_output.unlink()
            except OSError:
                pass
        if downloaded_video_dir is not None:
            shutil.rmtree(downloaded_video_dir, ignore_errors=True)

    print(f"wrote {args.output} ({rendered} frames, source frames {start + 1}-{start + rendered}, {output_width}x{output_height} @ {output_fps:g}fps)")
    print(f"mesh triangles drawn: source={source_mesh_faces}, world_candidates={world_mesh_faces}")
    if sidecar is not None:
        print(json.dumps({"labeling_sha256": sidecar["content_sha256"],
                          "render_recipe_version": _labels_module().RENDER_RECIPE_VERSION}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
