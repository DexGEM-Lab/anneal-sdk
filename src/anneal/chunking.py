"""Long-video (>16s / >241-frame) chunk planning, IMU window slicing, and trajectory stitching.

Pure Python 3.8+ stdlib only (no numpy). Supports configurable overlap
``1..31`` frames (default ``31``) while guaranteeing every emitted chunk meets
the server admission window ``31..241`` frames at 15 fps CFR.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
import re
import statistics
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .imu import build_imu_npz_bytes, parse_imu_npz
from .transport import ClientError

DEFAULT_MIN_FRAMES = 31
DEFAULT_MAX_FRAMES = 241
DEFAULT_OVERLAP_FRAMES = 31
MIN_OVERLAP_FRAMES = 1
MAX_OVERLAP_FRAMES = 31
SEAM_WARMUP_DISCARD_FRAMES = 15
DEFAULT_WGO_MIN_SEGMENT_SEC = 0.17
DEFAULT_WGO_MAX_SEGMENTS = 4096
IMU_MIN_CHUNK_SECONDS = 4.0
IMU_MIN_CHUNK_FRAMES = 61  # >= 4.0s at 15 fps (60 intervals + 1 frame)
DEFAULT_IMU_PAD_SECONDS = 0.150
DEFAULT_FRAME_JITTER_TOL_SECONDS = 0.015
_SLICE_EPS = 1e-9

_WGO_LR_RE = re.compile(r"^L:\s*(.+?)(?:,\s*|\s+\|\s+|\s*;\s*)R:\s*(.+)$", re.IGNORECASE)
_WGO_RL_RE = re.compile(r"^R:\s*(.+?)(?:,\s*|\s+\|\s+|\s*;\s*)L:\s*(.+)$", re.IGNORECASE)
_WGO_L_ONLY_RE = re.compile(r"^L:\s*(.+)$", re.IGNORECASE)
_WGO_R_ONLY_RE = re.compile(r"^R:\s*(.+)$", re.IGNORECASE)
_WGO_B_ONLY_RE = re.compile(r"^B:\s*(.+)$", re.IGNORECASE)


class ChunkingError(ClientError, ValueError):
    """Raised when chunk planning, IMU slicing, or trajectory stitching fails."""

    def __init__(self, message: str, *, code: str = "invalid_chunk_config") -> None:
        ClientError.__init__(self, message, code=code)


@dataclass(frozen=True)
class ChunkWindow:
    index: int
    start_frame: int
    end_frame: int
    overlap_with_prev: int = 0

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class ChunkResult:
    window: ChunkWindow
    frames: Sequence[Any]
    meta: Optional[Dict[str, Any]] = None


def plan_video_chunks(
    total_frames: int,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    min_frames: int = DEFAULT_MIN_FRAMES,
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
    has_imu: bool = False,
) -> List[ChunkWindow]:
    """Partition ``total_frames`` into overlapping windows within ``[min_frames, max_frames]``.

    Rules:
    - ``1 <= overlap_frames <= 31`` and ``31 <= min_frames <= max_frames <= 241``.
    - For ``total_frames <= max_frames``: single chunk ``[0, total_frames)``
      (including ``31 <= total_frames < 61`` with ``has_imu=True`` so single-window
      submissions pass through cleanly without crashing and receive a clear server
      ``422 imu_coverage_insufficient`` if IMU fusion requires ``>= 4.0s``).
    - For ``total_frames > max_frames``: step ``max_frames - overlap_frames``; let
      ``effective_min_frames = max(min_frames, IMU_MIN_CHUNK_FRAMES)`` when
      ``has_imu=True`` (ensuring ``>= 61`` frames / ``>= 4.0s`` at 15 fps for IMU
      fusion calibration), else ``min_frames``. If the final tail chunk would have
      ``< effective_min_frames`` frames, right-align its ``start_frame`` to
      ``max(0, total_frames - effective_min_frames)`` so every chunk strictly
      satisfies ``effective_min_frames <= frame_count <= max_frames`` and
      consecutive chunks overlap by at least ``overlap_frames`` frames.
    """
    if isinstance(total_frames, bool) or not isinstance(total_frames, int):
        raise ChunkingError("total_frames must be an integer")
    if isinstance(min_frames, bool) or not isinstance(min_frames, int):
        raise ChunkingError("min_frames must be an integer")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int):
        raise ChunkingError("max_frames must be an integer")
    if isinstance(overlap_frames, bool) or not isinstance(overlap_frames, int):
        raise ChunkingError("overlap_frames must be an integer")
    if not isinstance(has_imu, bool):
        raise ChunkingError("has_imu must be a boolean")

    if not (MIN_OVERLAP_FRAMES <= overlap_frames <= MAX_OVERLAP_FRAMES):
        raise ChunkingError(
            f"overlap_frames ({overlap_frames}) must be within "
            f"[{MIN_OVERLAP_FRAMES}, {MAX_OVERLAP_FRAMES}]"
        )
    if not (DEFAULT_MIN_FRAMES <= min_frames <= max_frames <= DEFAULT_MAX_FRAMES):
        raise ChunkingError(
            f"window bounds must satisfy {DEFAULT_MIN_FRAMES} <= min_frames ({min_frames}) "
            f"<= max_frames ({max_frames}) <= {DEFAULT_MAX_FRAMES}"
        )
    if has_imu and max_frames < IMU_MIN_CHUNK_FRAMES:
        raise ChunkingError(
            f"max_frames ({max_frames}) must be >= {IMU_MIN_CHUNK_FRAMES} when has_imu=True"
        )
    if overlap_frames >= max_frames:
        raise ChunkingError(
            f"overlap_frames ({overlap_frames}) must be strictly less than max_frames ({max_frames})"
        )
    if total_frames < min_frames:
        raise ChunkingError(
            f"total_frames ({total_frames}) is below minimum admitted window ({min_frames} frames)"
        )

    if total_frames <= max_frames:
        return [ChunkWindow(index=0, start_frame=0, end_frame=total_frames, overlap_with_prev=0)]

    effective_min_frames = max(min_frames, IMU_MIN_CHUNK_FRAMES) if has_imu else min_frames
    step = max_frames - overlap_frames
    windows: List[ChunkWindow] = []
    start = 0
    idx = 0
    while start < total_frames:
        end = min(start + max_frames, total_frames)
        if end == total_frames and (end - start) < effective_min_frames:
            start = max(0, total_frames - effective_min_frames)
        overlap_prev = 0 if not windows else (windows[-1].end_frame - start)
        windows.append(
            ChunkWindow(
                index=idx,
                start_frame=start,
                end_frame=end,
                overlap_with_prev=overlap_prev,
            )
        )
        if end >= total_frames:
            break
        start += step
        idx += 1

    return windows


def _slice_imu_channel_with_bracketing(
    rows: List[Tuple[float, float, float, float]],
    *,
    anchor_start: float,
    anchor_end: float,
    pad_seconds: float,
) -> List[Tuple[float, float, float, float]]:
    """Slice ``(t, x, y, z)`` rows across ``[anchor_start - pad, anchor_end + pad]``.

    Always includes up to one bracketing sample immediately before ``anchor_start``
    and immediately after ``anchor_end`` when needed so strict temporal coverage
    over ``[anchor_start, anchor_end]`` holds even with ``pad_seconds=0`` or
    boundary camera timestamp jitter.
    """
    times = [row[0] for row in rows]
    win_lo = float(anchor_start) - float(pad_seconds) - _SLICE_EPS
    win_hi = float(anchor_end) + float(pad_seconds) + _SLICE_EPS
    lo = bisect_left(times, win_lo)
    hi = bisect_right(times, win_hi)
    if lo > 0 and (lo >= hi or times[lo] > anchor_start):
        lo -= 1
    if hi < len(rows) and (lo >= hi or times[hi - 1] < anchor_end):
        hi += 1
    return rows[lo:hi]


def slice_imu_npz_window(
    imu_bytes: bytes,
    *,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    fps: float = 15.0,
    pad_seconds: float = DEFAULT_IMU_PAD_SECONDS,
    jitter_tol_seconds: Optional[float] = None,
) -> bytes:
    """Slice a ``wsyz-imu-npz/v1`` archive into a valid sub-window ``.npz``.

    When ``start_frame`` and ``end_frame`` are supplied and ``t.npy`` is
    frame-indexed at ``fps``, slices ``t[start_frame:end_frame]`` directly by
    frame index so sub-millisecond camera timestamp jitter never drops boundary
    frames. Otherwise slices ``t`` by signed timestamp with a jitter-safe
    tolerance. In both modes, ``gyro`` and ``acc`` are anchored to the actual
    sliced video timestamps ``[t_sliced[0], t_sliced[-1]]`` with ``pad_seconds``
    lead/tail plus bracketing samples, preserving negative timestamps and
    ``calib_info``.
    """
    if (
        isinstance(pad_seconds, bool)
        or not isinstance(pad_seconds, (int, float))
        or not math.isfinite(pad_seconds)
        or pad_seconds < 0.0
    ):
        raise ChunkingError("pad_seconds must be a finite non-negative number")
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not math.isfinite(fps)
        or fps <= 0.0
    ):
        raise ChunkingError("fps must be a finite positive number")
    if jitter_tol_seconds is not None and (
        isinstance(jitter_tol_seconds, bool)
        or not isinstance(jitter_tol_seconds, (int, float))
        or not math.isfinite(jitter_tol_seconds)
        or jitter_tol_seconds < 0.0
    ):
        raise ChunkingError("jitter_tol_seconds must be a finite non-negative number")

    has_frames = start_frame is not None or end_frame is not None
    if has_frames:
        if (
            start_frame is None
            or end_frame is None
            or isinstance(start_frame, bool)
            or not isinstance(start_frame, int)
            or isinstance(end_frame, bool)
            or not isinstance(end_frame, int)
            or start_frame < 0
            or end_frame - start_frame < 2
        ):
            raise ChunkingError(
                "start_frame and end_frame must be non-negative ints with end_frame - start_frame >= 2"
            )

    has_times = t_start is not None or t_end is not None
    if has_times:
        if (
            t_start is None
            or t_end is None
            or isinstance(t_start, bool)
            or not isinstance(t_start, (int, float))
            or isinstance(t_end, bool)
            or not isinstance(t_end, (int, float))
            or not math.isfinite(t_start)
            or not math.isfinite(t_end)
            or t_end <= t_start
        ):
            raise ChunkingError("t_start and t_end must be finite numbers with t_start < t_end")

    if not has_frames and not has_times:
        raise ChunkingError("slice_imu_npz_window requires (t_start, t_end) or (start_frame, end_frame)")

    parsed = parse_imu_npz(imu_bytes)
    t_all: List[float] = parsed["t"]
    gyro_all: List[Tuple[float, float, float, float]] = parsed["gyro"]
    acc_all: List[Tuple[float, float, float, float]] = parsed["acc"]
    calib_text: str = parsed["calib_info_text"]

    t_dts = [t_all[i + 1] - t_all[i] for i in range(len(t_all) - 1)]
    median_t_dt = float(statistics.median(t_dts))
    expected_dt = 1.0 / float(fps)

    # Prefer exact frame-index slicing when t.npy is frame-indexed at the target fps.
    if (
        start_frame is not None
        and end_frame is not None
        and len(t_all) >= end_frame
        and abs(median_t_dt - expected_dt) <= 0.25 * expected_dt
    ):
        t_sliced = list(t_all[start_frame:end_frame])
    else:
        if t_start is not None and t_end is not None:
            eff_t_start = float(t_start)
            eff_t_end = float(t_end)
        else:
            assert start_frame is not None and end_frame is not None
            eff_t_start = t_all[0] + start_frame * expected_dt
            eff_t_end = t_all[0] + (end_frame - 1) * expected_dt
        tol = (
            float(jitter_tol_seconds)
            if jitter_tol_seconds is not None
            else min(DEFAULT_FRAME_JITTER_TOL_SECONDS, 0.25 * median_t_dt)
        )
        t_sliced = [ti for ti in t_all if (eff_t_start - tol) <= ti <= (eff_t_end + tol)]

    if len(t_sliced) < 2:
        raise ChunkingError(
            f"IMU window contains fewer than 2 video timestamps (found {len(t_sliced)})"
        )

    anchor_start = t_sliced[0]
    anchor_end = t_sliced[-1]
    gyro_sliced = _slice_imu_channel_with_bracketing(
        gyro_all,
        anchor_start=anchor_start,
        anchor_end=anchor_end,
        pad_seconds=float(pad_seconds),
    )
    acc_sliced = _slice_imu_channel_with_bracketing(
        acc_all,
        anchor_start=anchor_start,
        anchor_end=anchor_end,
        pad_seconds=float(pad_seconds),
    )

    if len(gyro_sliced) < 2 or len(acc_sliced) < 2:
        raise ChunkingError(
            f"IMU window [{anchor_start - pad_seconds:.6f}, {anchor_end + pad_seconds:.6f}] "
            f"has too few samples (gyro={len(gyro_sliced)}, acc={len(acc_sliced)})"
        )
    if (
        gyro_sliced[0][0] > anchor_start + 1e-6
        or gyro_sliced[-1][0] < anchor_end - 1e-6
        or acc_sliced[0][0] > anchor_start + 1e-6
        or acc_sliced[-1][0] < anchor_end - 1e-6
    ):
        raise ChunkingError(
            f"Sliced IMU samples do not cover video timestamps [{anchor_start:.6f}, {anchor_end:.6f}]"
        )

    # Preserve non-frame-indexed string metadata (e.g. source.npy, name.npy), omit raw/gt arrays.
    preserved_extras = {
        k: v
        for k, v in (parsed.get("extra_members") or {}).items()
        if k in ("source.npy", "name.npy")
    }
    return build_imu_npz_bytes(
        t=t_sliced,
        gyro=gyro_sliced,
        acc=acc_sliced,
        calib_info=calib_text,
        extra_members=preserved_extras or None,
    )


# ---------------------------------------------------------------------------
# Pure-stdlib SE(3) / SO(3) math for overlap trajectory alignment & blending
# ---------------------------------------------------------------------------

def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _is_se3_matrix(value: Any) -> bool:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or any(not isinstance(row, (list, tuple)) or len(row) != 4 for row in value)
    ):
        return False
    if any(not _is_finite_num(x) for row in value for x in row):
        return False
    bottom = [float(x) for x in value[3]]
    if any(abs(a - b) > 1e-4 for a, b in zip(bottom, (0.0, 0.0, 0.0, 1.0))):
        return False
    r = [[float(value[i][j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                return False
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    return abs(det - 1.0) <= 1e-3


def _mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_T(a: List[List[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _mat4_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def _se3_inv(t: List[List[float]]) -> List[List[float]]:
    rt = _mat3_T([[t[i][j] for j in range(3)] for i in range(3)])
    p = [t[0][3], t[1][3], t[2][3]]
    inv_p = [-sum(rt[i][k] * p[k] for k in range(3)) for i in range(3)]
    return [
        [rt[0][0], rt[0][1], rt[0][2], inv_p[0]],
        [rt[1][0], rt[1][1], rt[1][2], inv_p[1]],
        [rt[2][0], rt[2][1], rt[2][2], inv_p[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _so3_log(r: List[List[float]]) -> Tuple[float, float, float]:
    trace = r[0][0] + r[1][1] + r[2][2]
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = math.acos(cos_theta)
    if theta < 1e-9:
        return (
            0.5 * (r[2][1] - r[1][2]),
            0.5 * (r[0][2] - r[2][0]),
            0.5 * (r[1][0] - r[0][1]),
        )
    if math.pi - theta < 1e-6:
        # Handle near-pi rotations cleanly via diagonal elements.
        rx = math.sqrt(max(0.0, (r[0][0] + 1.0) * 0.5))
        ry = math.sqrt(max(0.0, (r[1][1] + 1.0) * 0.5))
        rz = math.sqrt(max(0.0, (r[2][2] + 1.0) * 0.5))
        if r[2][1] - r[1][2] < 0:
            rx = -rx
        if r[0][2] - r[2][0] < 0:
            ry = -ry
        if r[1][0] - r[0][1] < 0:
            rz = -rz
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        if norm < 1e-12:
            return (theta, 0.0, 0.0)
        return (theta * rx / norm, theta * ry / norm, theta * rz / norm)
    factor = theta / (2.0 * math.sin(theta))
    return (
        factor * (r[2][1] - r[1][2]),
        factor * (r[0][2] - r[2][0]),
        factor * (r[1][0] - r[0][1]),
    )


def _so3_exp(w: Tuple[float, float, float]) -> List[List[float]]:
    wx, wy, wz = w
    theta = math.sqrt(wx * wx + wy * wy + wz * wz)
    if theta < 1e-12:
        return [
            [1.0, -wz, wy],
            [wz, 1.0, -wx],
            [-wy, wx, 1.0],
        ]
    kx, ky, kz = wx / theta, wy / theta, wz / theta
    s = math.sin(theta)
    c = 1.0 - math.cos(theta)
    k = [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]]
    k2 = _mat3_mul(k, k)
    return [
        [(1.0 if i == j else 0.0) + s * k[i][j] + c * k2[i][j] for j in range(3)]
        for i in range(3)
    ]


def _blend_se3(a: List[List[float]], b: List[List[float]], alpha: float) -> List[List[float]]:
    ra = [[float(a[i][j]) for j in range(3)] for i in range(3)]
    rb = [[float(b[i][j]) for j in range(3)] for i in range(3)]
    r_rel = _mat3_mul(_mat3_T(ra), rb)
    w = _so3_log(r_rel)
    r_blend = _mat3_mul(ra, _so3_exp((w[0] * alpha, w[1] * alpha, w[2] * alpha)))
    t_blend = [(1.0 - alpha) * float(a[i][3]) + alpha * float(b[i][3]) for i in range(3)]
    return [
        [r_blend[0][0], r_blend[0][1], r_blend[0][2], t_blend[0]],
        [r_blend[1][0], r_blend[1][1], r_blend[1][2], t_blend[1]],
        [r_blend[2][0], r_blend[2][1], r_blend[2][2], t_blend[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _blend_values(prev: Any, curr: Any, alpha: float) -> Any:
    if _is_se3_matrix(prev) and _is_se3_matrix(curr):
        return _blend_se3(
            [[float(x) for x in row] for row in prev],
            [[float(x) for x in row] for row in curr],
            alpha,
        )
    if _is_finite_num(prev) and _is_finite_num(curr):
        return (1.0 - alpha) * float(prev) + alpha * float(curr)
    if (
        isinstance(prev, list)
        and isinstance(curr, list)
        and len(prev) == len(curr)
    ):
        return [_blend_values(p, c, alpha) for p, c in zip(prev, curr)]
    if isinstance(prev, dict) and isinstance(curr, dict):
        merged: Dict[str, Any] = {}
        for key in prev:
            if key in curr:
                merged[key] = _blend_values(prev[key], curr[key], alpha)
            else:
                merged[key] = prev[key]
        for key in curr:
            if key not in merged:
                merged[key] = curr[key]
        return merged
    return curr if alpha >= 0.5 else prev


def _apply_se3_align_to_frame(frame: Any, align: List[List[float]], pose_key: Optional[str]) -> Any:
    if pose_key is None:
        if _is_se3_matrix(frame):
            return _mat4_mul(align, [[float(x) for x in row] for row in frame])
        return frame
    if isinstance(frame, dict) and pose_key in frame and _is_se3_matrix(frame[pose_key]):
        updated = dict(frame)
        updated[pose_key] = _mat4_mul(align, [[float(x) for x in row] for row in frame[pose_key]])
        return updated
    return frame


def _detect_pose_key(sample_a: Any, sample_b: Any) -> Tuple[bool, Optional[str]]:
    if _is_se3_matrix(sample_a) and _is_se3_matrix(sample_b):
        return True, None
    if isinstance(sample_a, dict) and isinstance(sample_b, dict):
        for candidate in ("c2w", "pose", "head_pose", "T_world_camera"):
            if (
                candidate in sample_a
                and candidate in sample_b
                and _is_se3_matrix(sample_a[candidate])
                and _is_se3_matrix(sample_b[candidate])
            ):
                return True, candidate
    return False, None


def _compute_seam_cut_offset(overlap_len: int) -> int:
    """Return offset into the incoming chunk where seam anchoring/transition starts.

    Aligns with ``backend/app/long_video/windows.py``: when ``overlap_len >= 16``
    (including the default 31-frame overlap), skips at least the unstable first
    15 warm-up frames of the incoming window (``max(15, overlap_len // 2)``) and
    anchors/cuts at that offset. For smaller explicit overlaps (``1..15``), uses
    ``overlap_len // 2``.
    """
    if overlap_len > SEAM_WARMUP_DISCARD_FRAMES:
        return min(overlap_len - 1, max(SEAM_WARMUP_DISCARD_FRAMES, overlap_len // 2))
    return overlap_len // 2


def stitch_chunk_frame_series(chunks: Sequence[ChunkResult]) -> Dict[str, Any]:
    """Stitch per-frame predictions across overlapping chunks with zero duplicate frames.

    Aligns with ``backend/app/long_video/windows.py`` seam rules: for overlaps
    of 16+ frames (including the default 31-frame overlap), discards the
    incoming window's unstable warm-up prefix ``incoming[:cut_offset]`` where
    ``cut_offset = max(15, overlap_len // 2)``, computes the rigid SE(3) anchor
    alignment ``T_align = T_prev[cut] @ inv(T_curr[cut_offset])`` at the seam
    cut (never ``incoming[0]``), and transitions smoothly across
    ``[cut, prev_end)`` using SO(3) geodesic interpolation. Numeric
    vectors/scalars crossfade across ``[cut, prev_end)`` while keeping the
    previous chunk intact on ``[start, cut)``.
    """
    if not chunks:
        raise ChunkingError("chunks must be non-empty")

    ordered = sorted(chunks, key=lambda c: c.window.start_frame)
    if ordered[0].window.start_frame != 0:
        raise ChunkingError(
            f"first chunk must start at frame 0, got {ordered[0].window.start_frame}"
        )

    for chunk in ordered:
        if len(chunk.frames) != chunk.window.frame_count:
            raise ChunkingError(
                f"chunk {chunk.window.index} frame count ({len(chunk.frames)}) does not match "
                f"window [{chunk.window.start_frame}, {chunk.window.end_frame})"
            )

    stitched: List[Any] = list(ordered[0].frames)
    overlaps: List[int] = []
    seam_cuts: List[int] = []

    for chunk in ordered[1:]:
        prev_end = len(stitched)
        start = chunk.window.start_frame
        if start > prev_end:
            raise ChunkingError(
                f"gap between chunks: previous ended at {prev_end}, next starts at {start}"
            )
        overlap_len = prev_end - start
        if overlap_len < 1:
            raise ChunkingError(
                f"consecutive chunks must overlap by at least 1 frame (got {overlap_len})"
            )
        overlaps.append(overlap_len)

        cut_offset = _compute_seam_cut_offset(overlap_len)
        cut_global = start + cut_offset
        seam_cuts.append(cut_global)

        incoming = list(chunk.frames)
        # Anchor-align incoming SE(3) poses at the seam cut (skipping incoming[:15]
        # warm-up frames whenever overlap >= 16) rather than at incoming[0].
        has_se3, pose_key = _detect_pose_key(stitched[cut_global], incoming[cut_offset])
        if has_se3:
            prev_anchor = (
                stitched[cut_global] if pose_key is None else stitched[cut_global][pose_key]
            )
            curr_anchor = (
                incoming[cut_offset] if pose_key is None else incoming[cut_offset][pose_key]
            )
            prev_m = [[float(x) for x in row] for row in prev_anchor]
            curr_m = [[float(x) for x in row] for row in curr_anchor]
            align = _mat4_mul(prev_m, _se3_inv(curr_m))
            incoming = [_apply_se3_align_to_frame(item, align, pose_key) for item in incoming]

        # Keep stitched[start:cut_global] untouched (discard incoming[:cut_offset]),
        # and crossfade only across the post-cut overlap tail [cut_global, prev_end).
        blend_len = overlap_len - cut_offset
        for step_idx, offset in enumerate(range(cut_offset, overlap_len)):
            alpha = float(step_idx + 1) / float(blend_len + 1)
            global_idx = start + offset
            stitched[global_idx] = _blend_values(stitched[global_idx], incoming[offset], alpha)

        # Append the non-overlapping tail frames.
        stitched.extend(incoming[overlap_len:])

    total_frames = ordered[-1].window.end_frame
    if len(stitched) != total_frames:
        raise ChunkingError(
            f"stitched frame count ({len(stitched)}) != expected total_frames ({total_frames})"
        )

    return {
        "total_frames": total_frames,
        "chunk_count": len(ordered),
        "overlaps": overlaps,
        "cuts": seam_cuts,
        "frames": stitched,
    }


def _clean_wgo_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").strip().split())


def _normalize_wgo_key(text: str) -> str:
    return _clean_wgo_text(text).lower()


def _parse_wgo_segment_list(
    raw_segments: Sequence[Mapping[str, Any]],
) -> List[Tuple[float, float, str]]:
    parsed: List[Tuple[float, float, str]] = []
    for item in raw_segments:
        if not isinstance(item, Mapping):
            continue
        raw_s = item.get("start_sec")
        raw_e = item.get("end_sec")
        raw_t = item.get("subtask")
        if (
            not _is_finite_num(raw_s)
            or not _is_finite_num(raw_e)
            or not isinstance(raw_t, str)
        ):
            continue
        s = float(raw_s)
        e = float(raw_e)
        text = _clean_wgo_text(raw_t)
        if not text or e <= s:
            continue
        parsed.append((s, e, text))
    parsed.sort(key=lambda seg: (seg[0], seg[1], seg[2]))
    return parsed


def _expand_wgo_triples(
    segments: Sequence[Tuple[float, float, str]],
) -> List[Tuple[float, float, str]]:
    """Expand ``=`` carry-over shorthand across sorted ``(start, end, subtask)`` triples."""
    expanded: List[Tuple[float, float, str]] = []
    last_left: Optional[str] = None
    last_right: Optional[str] = None
    last_both: Optional[str] = None
    last_any: Optional[str] = None

    for start_sec, end_sec, raw_text in segments:
        text = _clean_wgo_text(raw_text)
        if not text:
            continue

        if text == "=":
            resolved = last_any if last_any is not None else "="
            if resolved != "=":
                last_any = resolved
            expanded.append((start_sec, end_sec, resolved))
            continue

        m_lr = _WGO_LR_RE.match(text)
        m_rl = _WGO_RL_RE.match(text) if m_lr is None else None
        if m_lr is not None or m_rl is not None:
            if m_lr is not None:
                left_raw = m_lr.group(1).strip()
                right_raw = m_lr.group(2).strip()
            else:
                assert m_rl is not None
                right_raw = m_rl.group(1).strip()
                left_raw = m_rl.group(2).strip()

            if left_raw == "=" and last_left is not None:
                left_val = last_left
            else:
                left_val = left_raw
                if left_raw != "=":
                    last_left = left_raw

            if right_raw == "=" and last_right is not None:
                right_val = last_right
            else:
                right_val = right_raw
                if right_raw != "=":
                    last_right = right_raw

            resolved = f"L: {left_val}, R: {right_val}"
            if left_val != "=" and right_val != "=":
                last_any = resolved
            expanded.append((start_sec, end_sec, resolved))
            continue

        m_l = _WGO_L_ONLY_RE.match(text)
        if m_l is not None:
            left_raw = m_l.group(1).strip()
            if left_raw == "=" and last_left is not None:
                left_val = last_left
            else:
                left_val = left_raw
                if left_raw != "=":
                    last_left = left_raw
            resolved = f"L: {left_val}"
            if left_val != "=":
                last_any = resolved
            expanded.append((start_sec, end_sec, resolved))
            continue

        m_r = _WGO_R_ONLY_RE.match(text)
        if m_r is not None:
            right_raw = m_r.group(1).strip()
            if right_raw == "=" and last_right is not None:
                right_val = last_right
            else:
                right_val = right_raw
                if right_raw != "=":
                    last_right = right_raw
            resolved = f"R: {right_val}"
            if right_val != "=":
                last_any = resolved
            expanded.append((start_sec, end_sec, resolved))
            continue

        m_b = _WGO_B_ONLY_RE.match(text)
        if m_b is not None:
            both_raw = m_b.group(1).strip()
            if both_raw == "=" and last_both is not None:
                both_val = last_both
            else:
                both_val = both_raw
                if both_raw != "=":
                    last_both = both_raw
            resolved = f"B: {both_val}"
            if both_val != "=":
                last_any = resolved
            expanded.append((start_sec, end_sec, resolved))
            continue

        last_any = text
        expanded.append((start_sec, end_sec, text))

    return expanded


def expand_wgo_carry_over(
    segments: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Expand ``=`` carry-over shorthand in an ``ar-wgo.json`` segment list.

    Resolves ``L: =``, ``R: =``, ``B: =``, and bare ``=`` against the most
    recent non-``=`` action on the corresponding track while leaving any
    leading unresolved ``=`` intact.
    """
    parsed = _parse_wgo_segment_list(segments)
    expanded = _expand_wgo_triples(parsed)
    return [
        {"start_sec": s, "end_sec": e, "subtask": text}
        for s, e, text in expanded
    ]


def stitch_chunk_ar_wgo(
    windows: Sequence[ChunkWindow],
    per_window_wgo: Sequence[Sequence[Mapping[str, Any]]],
    *,
    fps: float = 15.0,
    min_segment_duration: float = DEFAULT_WGO_MIN_SEGMENT_SEC,
    max_segments: int = DEFAULT_WGO_MAX_SEGMENTS,
) -> List[Dict[str, Any]]:
    """Stitch per-chunk ``ar-wgo.json`` segment lists across overlapping windows.

    1. Expands ``=`` carry-over shorthand **within each window first** so
       discarding the overlap prefix never breaks ``=`` chains.
    2. Offsets each window to the global timeline and clips at the overlap seam
       midpoint ``cut = start + _compute_seam_cut_offset(overlap)`` (aligned
       with :func:`stitch_chunk_frame_series`).
    3. Runs a cross-seam ``=`` resolution pass for any window starting with a
       dangling ``=``, then merges adjacent normalized-identical segments
       across the seam and removes micro-slivers.
    4. Emits strict monotonic non-overlapping ``{start_sec, end_sec, subtask}``
       records compatible with ``ego_anno.rendering.labels.validate_raw_wgo``.
    """
    if not windows:
        raise ChunkingError("windows must be non-empty")
    if len(windows) != len(per_window_wgo):
        raise ChunkingError(
            f"per_window_wgo count ({len(per_window_wgo)}) != windows count ({len(windows)})"
        )
    if not _is_finite_num(fps) or float(fps) <= 0.0:
        raise ChunkingError("fps must be a finite positive number")
    if not _is_finite_num(min_segment_duration) or float(min_segment_duration) < 0.0:
        raise ChunkingError("min_segment_duration must be a finite non-negative number")
    if isinstance(max_segments, bool) or not isinstance(max_segments, int) or max_segments < 1:
        raise ChunkingError("max_segments must be a positive integer")

    fps_f = float(fps)
    min_dur = float(min_segment_duration)

    paired = sorted(
        zip(windows, per_window_wgo),
        key=lambda item: item[0].start_frame,
    )
    ordered_windows = [pair[0] for pair in paired]
    ordered_raw = [pair[1] for pair in paired]

    if ordered_windows[0].start_frame != 0:
        raise ChunkingError(
            f"first window must start at frame 0, got {ordered_windows[0].start_frame}"
        )

    total_frames = ordered_windows[-1].end_frame
    max_end_sec = math.floor((total_frames / fps_f) * 1e6) / 1e6

    # Validate overlaps and compute global seam cut timestamps.
    cut_secs: List[float] = []
    for k in range(len(ordered_windows) - 1):
        w_prev = ordered_windows[k]
        w_next = ordered_windows[k + 1]
        if w_next.start_frame > w_prev.end_frame:
            raise ChunkingError(
                f"gap between windows: previous ended at {w_prev.end_frame}, "
                f"next starts at {w_next.start_frame}"
            )
        overlap_len = w_prev.end_frame - w_next.start_frame
        if overlap_len < 1:
            raise ChunkingError(
                f"consecutive windows must overlap by at least 1 frame (got {overlap_len})"
            )
        cut_frame = w_next.start_frame + _compute_seam_cut_offset(overlap_len)
        cut_sec = max(0.0, min(max_end_sec, cut_frame / fps_f))
        if cut_secs and cut_sec < cut_secs[-1]:
            cut_sec = cut_secs[-1]
        cut_secs.append(cut_sec)

    # 1 & 2. Expand '=' within each window first, shift to global timeline, clip at seam cuts.
    assembled: List[Tuple[float, float, str]] = []
    for k, (win, raw_segs) in enumerate(zip(ordered_windows, ordered_raw)):
        local_parsed = _parse_wgo_segment_list(raw_segs)
        local_expanded = _expand_wgo_triples(local_parsed)

        offset_sec = win.start_frame / fps_f
        win_hi_sec = min(max_end_sec, win.end_frame / fps_f)
        lo_sec = 0.0 if k == 0 else cut_secs[k - 1]
        hi_sec = max_end_sec if k == len(ordered_windows) - 1 else cut_secs[k]

        for s_loc, e_loc, text in local_expanded:
            g_s = max(offset_sec, min(win_hi_sec, offset_sec + s_loc))
            g_e = max(offset_sec, min(win_hi_sec, offset_sec + e_loc))
            c_s = max(lo_sec, g_s)
            c_e = min(hi_sec, g_e)
            if c_e - c_s > 1e-6:
                assembled.append((c_s, c_e, text))

    # 3. Cross-seam '=' carry-over fallback for any window that opened with '='.
    resolved = _expand_wgo_triples(assembled)

    # 4. Merge adjacent normalized-identical segments (before sliver drop so straddling
    #    segments keep their full span) while enforcing monotonic non-overlap.
    merged: List[Tuple[float, float, str]] = []
    for s_val, e_val, text in resolved:
        s_clamped = max(0.0, min(max_end_sec, float(s_val)))
        e_clamped = max(0.0, min(max_end_sec, float(e_val)))
        if e_clamped <= s_clamped + 1e-6:
            continue
        if merged:
            ps, pe, ptext = merged[-1]
            if s_clamped < pe:
                s_clamped = pe
            if e_clamped <= s_clamped + 1e-6:
                continue
            if _normalize_wgo_key(ptext) == _normalize_wgo_key(text) and (s_clamped - pe) <= 0.25:
                merged[-1] = (ps, max(pe, e_clamped), ptext)
                continue
        merged.append((s_clamped, e_clamped, text))

    # 5. Drop remaining micro-slivers, apply max_segments cap, and floor-round to microseconds.
    filtered: List[Tuple[float, float, str]] = [
        (s, e, t)
        for s, e, t in merged
        if (e - s) >= min_dur - 1e-6
    ]
    if len(filtered) > max_segments:
        filtered = filtered[:max_segments]

    result: List[Dict[str, Any]] = []
    prev_end = 0.0
    for s, e, text in filtered:
        s_out = max(prev_end, math.floor(s * 1e6) / 1e6)
        e_out = min(max_end_sec, math.floor(e * 1e6) / 1e6)
        if e_out <= s_out or (e_out - s_out) < min_dur - 1e-6:
            continue
        result.append(
            {
                "start_sec": s_out,
                "end_sec": e_out,
                "subtask": text,
            }
        )
        prev_end = e_out
    return result


def slice_video_chunk_ffmpeg(
    ffmpeg: str,
    src: Path,
    dst: Path,
    *,
    start_frame: int,
    frame_count: int,
    fps: int = 15,
    bake_rotation: bool = True,
) -> None:
    """Extract an exact ``fps`` CFR frame window ``[start_frame, start_frame + frame_count)``.

    Applies ``setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=near`` BEFORE
    ``select=between(n,...)`` so ``select`` always indexes ``fps``-grid frames,
    never raw source frames on non-15fps or VFR inputs.
    """
    end_frame = start_frame + frame_count
    vf = (
        f"setpts=PTS-STARTPTS,"
        f"fps={fps}:start_time=0:round=near,"
        f"select=between(n\\,{start_frame}\\,{end_frame - 1}),"
        f"setpts=(N/{fps}/TB)"
    )
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-protocol_whitelist",
        "file,pipe",
    ]
    if not bake_rotation:
        cmd.append("-noautorotate")
    cmd.extend(
        [
            "-i",
            str(src.resolve()),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-r",
            str(fps),
            "-video_track_timescale",
            "15360",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
        ]
    )
    if bake_rotation:
        cmd.extend(["-metadata:s:v:0", "rotate="])
    cmd.append(str(dst.resolve()))
    completed = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise ChunkingError(
            f"ffmpeg chunk slice [{start_frame}, {end_frame}) failed: {detail or completed.returncode}"
        )
