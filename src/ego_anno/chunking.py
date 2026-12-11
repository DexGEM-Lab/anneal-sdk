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
import statistics
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .imu import build_imu_npz_bytes, parse_imu_npz
from .transport import ClientError

DEFAULT_MIN_FRAMES = 31
DEFAULT_MAX_FRAMES = 241
DEFAULT_OVERLAP_FRAMES = 31
MIN_OVERLAP_FRAMES = 1
MAX_OVERLAP_FRAMES = 31
IMU_MIN_CHUNK_SECONDS = 4.0
IMU_MIN_CHUNK_FRAMES = 61  # >= 4.0s at 15 fps (60 intervals + 1 frame)
DEFAULT_IMU_PAD_SECONDS = 0.150
DEFAULT_FRAME_JITTER_TOL_SECONDS = 0.015
_SLICE_EPS = 1e-9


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


def stitch_chunk_frame_series(chunks: Sequence[ChunkResult]) -> Dict[str, Any]:
    """Stitch per-frame predictions across overlapping chunks with zero duplicate frames.

    When frame entries are 4x4 SE(3) pose matrices (or dicts containing ``c2w`` /
    ``pose`` / ``head_pose``), computes the rigid SE(3) boundary anchor alignment
    ``T_align = T_prev @ inv(T_curr)`` before blending across the overlap window
    using SO(3) geodesic interpolation. Numeric vectors/scalars are crossfaded
    smoothly across the overlap window.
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

        incoming = list(chunk.frames)
        # Anchor-align incoming SE(3) poses at the first overlap frame when applicable.
        has_se3, pose_key = _detect_pose_key(stitched[start], incoming[0])
        if has_se3:
            prev_anchor = stitched[start] if pose_key is None else stitched[start][pose_key]
            curr_anchor = incoming[0] if pose_key is None else incoming[0][pose_key]
            prev_m = [[float(x) for x in row] for row in prev_anchor]
            curr_m = [[float(x) for x in row] for row in curr_anchor]
            align = _mat4_mul(prev_m, _se3_inv(curr_m))
            incoming = [_apply_se3_align_to_frame(item, align, pose_key) for item in incoming]

        # Crossfade the overlap zone [start, prev_end) without duplicating frames.
        for offset in range(overlap_len):
            alpha = float(offset + 1) / float(overlap_len + 1)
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
        "frames": stitched,
    }


def slice_video_chunk_ffmpeg(
    ffmpeg: str,
    src: Path,
    dst: Path,
    *,
    start_frame: int,
    frame_count: int,
    fps: int = 15,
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
        "-noautorotate",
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
        str(dst.resolve()),
    ]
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
