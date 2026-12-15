"""Client-side 15 fps CFR video normalization using stdlib + system ffmpeg/ffprobe.

Preserves a zero-reencode fast path for videos already on the exact 15 fps CFR
grid (31..241 frames), automatically transcodes 5..120 fps or VFR clips to
15 fps CFR H.264 MP4 before upload, and falls back gracefully when ffmpeg or
ffprobe is absent from PATH.

When ``save_dir`` is specified, transcoding always runs inside a private
per-call temporary directory first, validates candidate outputs against all
input paths, and publishes atomically without overwriting existing files
(failing closed if a destination already exists or loses a concurrent race).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional, TextIO

from .transport import MAX_OBJECT_BYTES, ClientError

TARGET_FPS = 15
MIN_FRAMES = 31
MAX_FRAMES = 241
UNSUPPORTED_ROTATION_ERROR_CODE = "unsupported_video_rotation"
MIN_SOURCE_FPS = 5.0
MAX_SOURCE_FPS = 120.0
FAST_PATH_FPS_TOL = 1e-3
FAST_PATH_CANDIDATE_FPS_TOL = 0.5
FAST_PATH_MAX_DURATION_SEC = 16.5
FAST_PATH_MULTIPART_HEADROOM_BYTES = 64 * 1024
FAST_PATH_MAX_UPLOAD_BYTES = MAX_OBJECT_BYTES - FAST_PATH_MULTIPART_HEADROOM_BYTES
STEREO_DURATION_TOL_SEC = 0.05
STEREO_START_TIME_TOL = Fraction(5, 1000)
STEREO_START_TIME_TOL_SEC = float(STEREO_START_TIME_TOL)
# 31 frames at 15 fps is 2.0667s; 241 frames is 16.0667s. Use a 2 ms epsilon
# (>= Matroska/WebM 1 ms container timebase rounding, where 241 frames @ 15 fps
# reports 16.067000s) so valid 31f/241f clips pass upfront while out-of-range
# clips (e.g. 2.03s / 16.10s) still fail fast before transcoding; post-transcode
# verification always enforces exact decoded frame count within [31, 241].
DURATION_BOUND_EPSILON_SEC = 2e-3
MIN_SOURCE_DURATION_SEC = MIN_FRAMES / TARGET_FPS - DURATION_BOUND_EPSILON_SEC
MAX_SOURCE_DURATION_SEC = MAX_FRAMES / TARGET_FPS + DURATION_BOUND_EPSILON_SEC
PRE_TRANSCODE_MIN_DURATION_SEC = MIN_SOURCE_DURATION_SEC
PRE_TRANSCODE_MAX_DURATION_SEC = MAX_SOURCE_DURATION_SEC
STREAM_PROBE_LIMIT = 64 * 1024
FRAME_PROBE_LIMIT = 128 * 1024
STDERR_CAPTURE_LIMIT = 32 * 1024
HELP_CAPTURE_LIMIT = 512 * 1024
PROBE_TIMEOUT_SEC = 30.0
TRANSCODE_TIMEOUT_SEC = 300.0
_STEREO_MATCH_KEYS = (
    "frame_count",
    "fps",
    "width",
    "height",
    "time_base",
    "source_start_pts",
    "relative_pts",
    "container_duration_seconds",
)
_CFR_FLAG_CACHE: dict[str, list[str]] = {}


class MediaNormalizationError(ClientError):
    """Raised when a video cannot be validated or normalized to 15 fps CFR."""

    def __init__(self, message: str, *, code: Optional[str] = None):
        super().__init__(message, code=code)


@dataclass(frozen=True)
class StreamInfo:
    path: Path
    width: int
    height: int
    avg_fps: Optional[float]
    r_fps: Optional[float]
    effective_fps: Optional[float]
    duration_sec: Optional[float]
    nb_frames: Optional[int]
    size_bytes: int
    start_time_sec: Optional[float] = None
    rotation: int = 0
    start_time_frac: Optional[Fraction] = None


@dataclass(frozen=True)
class NormalizedView:
    role: str
    source_path: Path
    output_path: Path
    reencoded: bool
    source_fps: float
    frame_count: int
    width: int
    height: int
    source_bytes: int
    output_bytes: int


@dataclass
class NormalizationResult:
    left: Path
    right: Optional[Path]
    reencoded: bool
    temp_dir: Optional[Path]
    views: list[NormalizedView]
    skipped_reason: Optional[str] = None

    def cleanup(self) -> None:
        if self.temp_dir is not None and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = None

    def __enter__(self) -> NormalizationResult:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


def find_ffmpeg_tools() -> tuple[Optional[str], Optional[str]]:
    """Return ``(ffmpeg_path, ffprobe_path)`` discovered on PATH."""
    return shutil.which("ffmpeg"), shutil.which("ffprobe")


def _parse_fraction(raw: Any) -> Optional[Fraction]:
    if not isinstance(raw, str) or not raw or raw in ("0/0", "N/A"):
        return None
    try:
        value = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None
    if value <= 0:
        return None
    return value


def _parse_signed_fraction(raw: Any) -> Optional[Fraction]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, int):
        return Fraction(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return Fraction(str(raw))
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text in ("0/0", "N/A"):
            return None
        try:
            return Fraction(text)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _parse_finite_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_positive_float(raw: Any) -> Optional[float]:
    value = _parse_finite_float(raw)
    if value is None or value <= 0:
        return None
    return value


def _parse_int(raw: Any) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text and (text.isdigit() or (text[0] == "-" and text[1:].isdigit())):
            try:
                return int(text)
            except ValueError:
                return None
    return None


def _parse_positive_int(raw: Any) -> Optional[int]:
    value = _parse_int(raw)
    return value if (value is not None and value > 0) else None


def _parse_rotation_degrees(raw: Any) -> Optional[int]:
    deg = _parse_finite_float(raw)
    if deg is None:
        return None
    return int(round(deg)) % 360


def _parse_rotation(stream: dict[str, Any]) -> int:
    """Extract normalized clockwise display rotation degrees from ffprobe stream.

    Checks Display Matrix ``side_data_list[*].rotation`` first, and falls back to
    ``tags.rotate`` whenever side data is absent or zero so a ``0`` side-data entry
    cannot mask a conflicting non-zero ``tags.rotate`` header.
    """
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if isinstance(entry, dict) and entry.get("rotation") is not None:
                parsed = _parse_rotation_degrees(entry.get("rotation"))
                if parsed is not None and parsed != 0:
                    return parsed
    tags = stream.get("tags")
    if isinstance(tags, dict) and tags.get("rotate") is not None:
        parsed = _parse_rotation_degrees(tags.get("rotate"))
        if parsed is not None and parsed != 0:
            return parsed
    return 0


def display_dimensions(width: int, height: int, rotation: int) -> tuple[int, int]:
    """Return upright display ``(width, height)`` after applying clockwise display rotation."""
    norm = int(rotation) % 360
    if norm in (90, 270):
        return int(height), int(width)
    return int(width), int(height)


def validate_video_rotation_policy(
    left_rotation: int,
    *,
    right_rotation: Optional[int] = None,
    has_calibration: bool = False,
    has_imu: bool = False,
) -> int:
    """Enforce Anneal Option A display-rotation policy and return normalized degrees."""
    left_deg = int(left_rotation) % 360
    if left_deg % 90 != 0:
        raise MediaNormalizationError(
            f"Video has unsupported display rotation metadata ({left_deg} deg). "
            "Only 0/90/180/270 deg display rotation is supported.",
            code=UNSUPPORTED_ROTATION_ERROR_CODE,
        )
    right_deg: Optional[int] = None
    if right_rotation is not None:
        right_deg = int(right_rotation) % 360
        if right_deg % 90 != 0:
            raise MediaNormalizationError(
                f"Video has unsupported display rotation metadata ({right_deg} deg). "
                "Only 0/90/180/270 deg display rotation is supported.",
                code=UNSUPPORTED_ROTATION_ERROR_CODE,
            )
        if right_deg != left_deg:
            raise MediaNormalizationError(
                f"stereo_media_mismatch: left (rotation={left_deg} deg) and "
                f"right (rotation={right_deg} deg) video display rotation metadata do not match.",
                code="stereo_media_mismatch",
            )
    if (left_deg != 0 or (right_deg is not None and right_deg != 0)) and (
        has_calibration or has_imu
    ):
        deg = left_deg if left_deg != 0 else int(right_deg or 0)
        raise MediaNormalizationError(
            f"Video has non-zero display rotation metadata ({deg} deg) with camera calibration "
            "or IMU attached. Bake the video to 0 deg upright and transform camera intrinsics "
            "(width, height, fx, fy, cx, cy) and IMU extrinsics to the upright pixel frame "
            "before submitting.",
            code=UNSUPPORTED_ROTATION_ERROR_CODE,
        )
    return left_deg


def _drain_pipe(
    pipe: Any,
    limit: int,
    state: dict[str, Any],
    *,
    keep_tail: bool = False,
    on_overflow: Optional[Callable[[], None]] = None,
) -> None:
    buf = bytearray()
    overflow = False
    try:
        while True:
            chunk = pipe.read(8192)
            if not chunk:
                break
            if keep_tail:
                if limit > 0:
                    if len(chunk) >= limit:
                        buf[:] = chunk[-limit:]
                        overflow = True
                    else:
                        buf.extend(chunk)
                        if len(buf) > limit:
                            del buf[:-limit]
                            overflow = True
                else:
                    overflow = True
            elif not overflow:
                remaining = limit - len(buf)
                if len(chunk) <= remaining:
                    buf.extend(chunk)
                else:
                    if remaining > 0:
                        buf.extend(chunk[:remaining])
                    overflow = True
                    if on_overflow is not None:
                        on_overflow()
                        break
    except (OSError, ValueError):
        pass
    finally:
        state["data"] = bytes(buf)
        state["overflow"] = overflow


def _run_bounded_command(
    command: list[str],
    *,
    stdout_limit: int,
    stderr_limit: int = STDERR_CAPTURE_LIMIT,
    timeout: float = PROBE_TIMEOUT_SEC,
    kill_on_stdout_overflow: bool = True,
    keep_stderr_tail: bool = True,
) -> tuple[Optional[int], bytes, bytes, bool, bool]:
    """Run a subprocess with strict wall-clock timeout and bounded stdout/stderr.

    Drains both pipes concurrently on daemon threads so a noisy child can never
    deadlock on a full OS pipe buffer or allocate unbounded memory, while the
    main thread strictly enforces ``timeout`` via ``proc.wait(timeout=...)``.

    Returns ``(returncode, stdout_bytes, stderr_bytes, timed_out, stdout_overflow)``.
    Raises ``OSError`` if the executable cannot be spawned.
    """
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if stdout_limit > 0 else subprocess.DEVNULL,
        stderr=subprocess.PIPE if stderr_limit > 0 else subprocess.DEVNULL,
    )

    stdout_state: dict[str, Any] = {"data": b"", "overflow": False}
    stderr_state: dict[str, Any] = {"data": b"", "overflow": False}
    threads: list[threading.Thread] = []

    def _kill_proc() -> None:
        try:
            proc.kill()
        except OSError:
            pass

    if proc.stdout is not None:
        t_out = threading.Thread(
            target=_drain_pipe,
            args=(proc.stdout, stdout_limit, stdout_state),
            kwargs={
                "keep_tail": False,
                "on_overflow": _kill_proc if kill_on_stdout_overflow else None,
            },
            daemon=True,
        )
        t_out.start()
        threads.append(t_out)

    if proc.stderr is not None:
        t_err = threading.Thread(
            target=_drain_pipe,
            args=(proc.stderr, stderr_limit, stderr_state),
            kwargs={"keep_tail": keep_stderr_tail, "on_overflow": None},
            daemon=True,
        )
        t_err.start()
        threads.append(t_err)

    timed_out = False
    returncode: Optional[int] = None
    deadline = time.monotonic() + timeout
    try:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            returncode = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_proc()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        _kill_proc()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if proc.poll() is None:
            _kill_proc()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        for t in threads:
            t.join(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    return (
        returncode,
        stdout_state["data"],
        stderr_state["data"],
        timed_out,
        bool(stdout_state["overflow"]),
    )


def _run_bounded_json_probe(
    command: list[str],
    limit: int,
    *,
    timeout: float = PROBE_TIMEOUT_SEC,
    capture_stderr: bool = False,
) -> tuple[Optional[dict[str, Any]], str]:
    """Run ffprobe with a strict stdout/stderr cap and wall-clock timeout."""
    try:
        returncode, raw, stderr_raw, timed_out, overflow = _run_bounded_command(
            command,
            stdout_limit=limit,
            stderr_limit=4096 if capture_stderr else 0,
            timeout=timeout,
            kill_on_stdout_overflow=True,
            keep_stderr_tail=True,
        )
    except OSError as exc:
        return None, str(exc)

    if overflow:
        return None, "probe_metadata_too_large"
    if timed_out:
        return None, "probe_timed_out"
    if returncode != 0:
        stderr_text = stderr_raw.decode("utf-8", errors="replace").strip() if capture_stderr else ""
        return None, stderr_text or f"ffprobe exited with code {returncode}"

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None, "probe_json_invalid"
    if not isinstance(parsed, dict):
        return None, "probe_json_invalid"
    return parsed, ""


def probe_stream(path: Path, ffprobe: str) -> StreamInfo:
    """Lightweight container/stream probe without decoding individual frames."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise MediaNormalizationError(
            f"video_normalization_failed: video file does not exist: {path}",
            code="video_normalization_failed",
        )
    command = [
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,start_time,start_pts,time_base,duration_ts:"
        "stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of",
        "json",
        str(resolved),
    ]
    data, error = _run_bounded_json_probe(command, STREAM_PROBE_LIMIT, capture_stderr=True)
    if data is None:
        raise MediaNormalizationError(
            f"video_normalization_failed: could not probe video {path.name}: {error}",
            code="video_normalization_failed",
        )
    streams = data.get("streams")
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        raise MediaNormalizationError(
            f"video_normalization_failed: no readable video stream found in {path.name}.",
            code="video_normalization_failed",
        )
    stream = streams[0]
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}

    width = _parse_positive_int(stream.get("width"))
    height = _parse_positive_int(stream.get("height"))
    if width is None or height is None:
        raise MediaNormalizationError(
            f"video_normalization_failed: invalid video dimensions in {path.name}.",
            code="video_normalization_failed",
        )

    avg_frac = _parse_fraction(stream.get("avg_frame_rate"))
    r_frac = _parse_fraction(stream.get("r_frame_rate"))
    avg_fps = float(avg_frac) if avg_frac is not None else None
    r_fps = float(r_frac) if r_frac is not None else None
    nb_frames = _parse_positive_int(stream.get("nb_frames"))

    tick = _parse_fraction(stream.get("time_base"))
    duration_sec = _parse_positive_float(stream.get("duration"))
    if duration_sec is None:
        duration_ts = _parse_positive_int(stream.get("duration_ts"))
        if tick is not None and duration_ts is not None:
            duration_sec = float(Fraction(duration_ts) * tick)
    if duration_sec is None:
        duration_sec = _parse_positive_float(fmt.get("duration"))

    start_time_frac: Optional[Fraction] = None
    start_pts = _parse_int(stream.get("start_pts"))
    if tick is not None and start_pts is not None:
        start_time_frac = Fraction(start_pts) * tick
    if start_time_frac is None:
        start_time_frac = _parse_signed_fraction(stream.get("start_time"))
    start_time_sec = float(start_time_frac) if start_time_frac is not None else None

    rotation = _parse_rotation(stream)

    effective_fps: Optional[float] = avg_fps
    if (
        effective_fps is None
        and duration_sec is not None
        and MIN_SOURCE_DURATION_SEC <= duration_sec <= MAX_SOURCE_DURATION_SEC
    ):
        effective_fps = _probe_measured_fps(resolved, ffprobe, duration_sec)
    if effective_fps is not None and (not math.isfinite(effective_fps) or effective_fps <= 0):
        effective_fps = None

    return StreamInfo(
        path=path,
        width=width,
        height=height,
        avg_fps=avg_fps,
        r_fps=r_fps,
        effective_fps=effective_fps,
        duration_sec=duration_sec,
        nb_frames=nb_frames,
        size_bytes=resolved.stat().st_size,
        start_time_sec=start_time_sec,
        rotation=rotation,
        start_time_frac=start_time_frac,
    )


def count_video_frames(path: Path, ffprobe: str) -> Optional[int]:
    """Return exact decoded video frame count via ``ffprobe -count_frames``."""
    resolved = path.resolve()
    command = [
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "json",
        str(resolved),
    ]
    data, _ = _run_bounded_json_probe(command, STREAM_PROBE_LIMIT, capture_stderr=False)
    if data is None:
        return None
    streams = data.get("streams")
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    return _parse_positive_int(streams[0].get("nb_read_frames"))


def _probe_measured_fps(
    path: Path,
    ffprobe: str,
    duration_sec: Optional[float],
) -> Optional[float]:
    """Measure source FPS via actual decoded frame count when avg_frame_rate is absent."""
    if duration_sec is None or not math.isfinite(duration_sec) or duration_sec <= 0:
        return None
    nb_read_frames = count_video_frames(path, ffprobe)
    if nb_read_frames is None:
        return None
    fps = nb_read_frames / duration_sec
    return fps if (math.isfinite(fps) and fps > 0) else None


def _probe_first_frame_start_time(path: Path, ffprobe: str) -> Optional[Fraction]:
    """Decode only the first frame's PTS when stream headers omit start_time."""
    resolved = path.resolve()
    command = [
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "v:0",
        "-read_intervals",
        "%+#1",
        "-show_entries",
        "stream=time_base:frame=best_effort_timestamp_time,best_effort_timestamp",
        "-of",
        "json",
        str(resolved),
    ]
    data, _ = _run_bounded_json_probe(command, STREAM_PROBE_LIMIT, capture_stderr=False)
    if data is None:
        return None
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames or not isinstance(frames[0], dict):
        return None
    frame0 = frames[0]
    streams = data.get("streams")
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        tick = _parse_fraction(streams[0].get("time_base"))
        pts = _parse_int(frame0.get("best_effort_timestamp"))
        if tick is not None and pts is not None:
            return Fraction(pts) * tick
    return _parse_signed_fraction(frame0.get("best_effort_timestamp_time"))


def _looks_15fps_media_candidate(info: StreamInfo) -> bool:
    """Return True whenever a clip's FPS, duration, and 0-deg rotation match a 15 fps fast-path candidate."""
    if info.rotation != 0:
        return False
    candidate_fps = info.avg_fps if info.avg_fps is not None else info.effective_fps
    if candidate_fps is None:
        return False
    return (
        abs(candidate_fps - TARGET_FPS) <= FAST_PATH_CANDIDATE_FPS_TOL
        and (info.duration_sec is None or info.duration_sec <= FAST_PATH_MAX_DURATION_SEC)
    )


def _looks_15fps_fast_candidate(info: StreamInfo) -> bool:
    """Return True whenever a clip could satisfy server media_preflight at 15 fps CFR
    without exceeding the single-PUT 64 MiB upload limit.

    Matches cosmos-dgl ``media_preflight.py``: do not reject candidates because
    ``r_frame_rate`` or container ``nb_frames`` header tags differ from 15/1;
    let the bounded decoded-frame probe decide authoritatively, while routing
    oversized (> 64 MiB) 15 fps inputs through CRF 18 re-encoding.
    """
    return (
        _looks_15fps_media_candidate(info)
        and info.size_bytes <= FAST_PATH_MAX_UPLOAD_BYTES
    )


def _probe_strict_cfr_15(path: Path, ffprobe: str) -> Optional[dict[str, Any]]:
    """Bounded decoded-frame check matching server media_preflight invariants."""
    resolved = path.resolve()
    command = [
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_streams",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,time_base,duration_ts:"
        "stream_tags=rotate:stream_side_data=rotation:"
        "frame=best_effort_timestamp,width,height",
        "-of",
        "json",
        str(resolved),
    ]
    data, _ = _run_bounded_json_probe(command, FRAME_PROBE_LIMIT, capture_stderr=False)
    if data is None:
        return None
    streams = data.get("streams")
    frames = data.get("frames")
    if (
        not isinstance(streams, list)
        or len(streams) != 1
        or not isinstance(streams[0], dict)
        or not isinstance(frames, list)
        or not frames
    ):
        return None
    stream = streams[0]
    try:
        fps_frac = Fraction(stream["avg_frame_rate"])
        tick = Fraction(stream["time_base"])
        pts = [int(frame["best_effort_timestamp"]) for frame in frames]
        dimensions = [[int(frame["width"]), int(frame["height"])] for frame in frames]
        duration_ts = stream.get("duration_ts")
        container_duration = (
            float(Fraction(int(duration_ts)) * tick) if duration_ts is not None else None
        )
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    if (
        fps_frac <= 0
        or tick <= 0
        or dimensions[0][0] <= 0
        or dimensions[0][1] <= 0
        or any(size != dimensions[0] for size in dimensions)
    ):
        return None

    n = len(frames)
    fps = float(fps_frac)
    relative_pts = [p - pts[0] for p in pts]
    reason: Optional[str] = None
    if not (MIN_FRAMES <= n <= MAX_FRAMES):
        reason = "unsupported_video_frame_count"
    elif abs(fps - TARGET_FPS) > FAST_PATH_FPS_TOL:
        reason = "unsupported_video_fps"
    elif container_duration is None or abs(container_duration - n / TARGET_FPS) >= float(tick):
        reason = "video_duration_not_on_native_frame_slots"
    elif not all(b > a for a, b in zip(relative_pts, relative_pts[1:])):
        reason = "video_pts_not_increasing"
    else:
        tolerance = float(tick) - min(1e-9, float(tick) * 1e-6)
        if not all(
            abs(float(p * tick) - index / TARGET_FPS) < tolerance
            for index, p in enumerate(relative_pts)
        ):
            reason = "video_not_on_native_cfr_grid"

    return {
        "frame_count": n,
        "fps": fps,
        "width": dimensions[0][0],
        "height": dimensions[0][1],
        "rotation": _parse_rotation(stream),
        "time_base": str(tick),
        "source_start_pts": pts[0],
        "relative_pts": relative_pts,
        "container_duration_seconds": container_duration,
        "valid_preflight": reason is None,
        "reason": reason,
    }


def _stereo_strict_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in _STEREO_MATCH_KEYS)


def _cfr_mode_flag(ffmpeg: str) -> list[str]:
    """Detect whether ffmpeg expects ``-fps_mode cfr`` (FFmpeg 5.1+) or ``-vsync cfr``."""
    cached = _CFR_FLAG_CACHE.get(ffmpeg)
    if cached is not None:
        return list(cached)
    flag = ["-fps_mode", "cfr"]
    try:
        _, stdout_bytes, stderr_bytes, timed_out, _ = _run_bounded_command(
            [ffmpeg, "-hide_banner", "-h", "long"],
            stdout_limit=HELP_CAPTURE_LIMIT,
            stderr_limit=STDERR_CAPTURE_LIMIT,
            timeout=10.0,
            kill_on_stdout_overflow=False,
            keep_stderr_tail=True,
        )
        if not timed_out:
            combined = (stdout_bytes + stderr_bytes).decode("utf-8", errors="replace")
            if "-fps_mode" not in combined:
                flag = ["-vsync", "cfr"]
    except OSError:
        flag = ["-fps_mode", "cfr"]
    _CFR_FLAG_CACHE[ffmpeg] = flag
    return list(flag)


def _build_transcode_command(
    ffmpeg: str,
    src: Path,
    dst: Path,
    *,
    threads: int,
    cfr_flag: list[str],
    bake_rotation: bool = True,
) -> list[str]:
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-protocol_whitelist",
        "file,pipe",
    ]
    if not bake_rotation:
        cmd.append("-noautorotate")
    cmd.extend(
        [
            "-threads",
            str(threads),
            "-i",
            str(src.resolve()),
            "-map",
            "0:v:0",
            "-filter_threads",
            str(threads),
            "-vf",
            "setpts=PTS-STARTPTS,fps=15:start_time=0:round=near",
            *cfr_flag,
            "-video_track_timescale",
            "15360",
            "-c:v",
            "libx264",
            "-threads",
            str(threads),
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
    return cmd


def _transcode_to_15fps_cfr(
    src: Path,
    dst: Path,
    ffmpeg: str,
    *,
    threads: int,
    bake_rotation: bool = True,
) -> None:
    cfr_flag = _cfr_mode_flag(ffmpeg)
    for attempt in range(2):
        if attempt > 0 and dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        command = _build_transcode_command(
            ffmpeg, src, dst, threads=threads, cfr_flag=cfr_flag, bake_rotation=bake_rotation
        )
        try:
            returncode, _, stderr_bytes, timed_out, _ = _run_bounded_command(
                command,
                stdout_limit=0,
                stderr_limit=STDERR_CAPTURE_LIMIT,
                timeout=TRANSCODE_TIMEOUT_SEC,
                kill_on_stdout_overflow=False,
                keep_stderr_tail=True,
            )
        except OSError as exc:
            raise MediaNormalizationError(
                f"video_normalization_failed: failed to execute ffmpeg: {exc}",
                code="video_normalization_failed",
            ) from None
        if timed_out:
            raise MediaNormalizationError(
                f"video_normalization_failed: ffmpeg timed out while normalizing {src.name}.",
                code="video_normalization_failed",
            )
        if returncode == 0:
            break
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        if attempt == 0 and cfr_flag[0] == "-fps_mode" and "Unrecognized option 'fps_mode'" in stderr_text:
            cfr_flag = ["-vsync", "cfr"]
            _CFR_FLAG_CACHE[ffmpeg] = list(cfr_flag)
            continue
        if attempt == 0 and cfr_flag[0] == "-vsync" and "Unrecognized option 'vsync'" in stderr_text:
            cfr_flag = ["-fps_mode", "cfr"]
            _CFR_FLAG_CACHE[ffmpeg] = list(cfr_flag)
            continue
        detail = stderr_text.splitlines()[-1] if stderr_text else f"exit code {returncode}"
        raise MediaNormalizationError(
            f"video_normalization_failed: ffmpeg failed normalizing {src.name}: {detail}",
            code="video_normalization_failed",
        )
    if not dst.is_file() or dst.stat().st_size == 0:
        raise MediaNormalizationError(
            f"video_normalization_failed: ffmpeg produced an empty file for {src.name}.",
            code="video_normalization_failed",
        )


def normalize_long_video_to_15fps_cfr(
    src: Path,
    dst: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
    info: Optional[StreamInfo] = None,
    threads: Optional[int] = None,
    has_calibration: bool = False,
    has_imu: bool = False,
) -> int:
    """Normalize an arbitrarily long clip (>16s) once to 15 fps CFR and return exact frame count."""
    stream_info = info if info is not None else probe_stream(src, ffprobe)
    validate_video_rotation_policy(
        stream_info.rotation,
        has_calibration=has_calibration,
        has_imu=has_imu,
    )
    if stream_info.width % 2 != 0 or stream_info.height % 2 != 0:
        raise MediaNormalizationError(
            f"video_normalization_failed: {stream_info.path.name} has odd dimensions "
            f"({stream_info.width}x{stream_info.height}); even width and height are required "
            "for H.264 yuv420p normalization.",
            code="video_normalization_failed",
        )
    if stream_info.effective_fps is not None and not (
        MIN_SOURCE_FPS <= stream_info.effective_fps <= MAX_SOURCE_FPS
    ):
        raise MediaNormalizationError(
            f"unsupported_source_fps: {stream_info.path.name} has frame rate "
            f"{stream_info.effective_fps:.2f} fps; supported source frame rate range is 5–120 fps.",
            code="unsupported_source_fps",
        )
    worker_threads = threads if threads is not None else min(4, os.cpu_count() or 1)
    _transcode_to_15fps_cfr(src, dst, ffmpeg, threads=worker_threads, bake_rotation=True)
    norm_info = probe_stream(dst, ffprobe)
    if norm_info.rotation != 0:
        raise MediaNormalizationError(
            f"video_normalization_failed: normalized video {dst.name} retained non-zero "
            f"display rotation metadata ({norm_info.rotation} deg).",
            code="video_normalization_failed",
        )
    if norm_info.nb_frames is not None and norm_info.nb_frames > 0:
        return norm_info.nb_frames
    counted = count_video_frames(dst, ffprobe)
    if counted is not None and counted > 0:
        return counted
    if norm_info.duration_sec is not None and norm_info.duration_sec > 0:
        return int(round(norm_info.duration_sec * TARGET_FPS))
    raise MediaNormalizationError(
        f"video_normalization_failed: could not determine 15 fps frame count for {dst.name}.",
        code="video_normalization_failed",
    )


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MiB"
    if size >= 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size} B"


def _validate_view_for_transcode(
    info: StreamInfo,
    err: TextIO,
    *,
    ffprobe: Optional[str] = None,
) -> None:
    if info.width % 2 != 0 or info.height % 2 != 0:
        raise MediaNormalizationError(
            f"video_normalization_failed: {info.path.name} has odd dimensions "
            f"({info.width}x{info.height}); even width and height are required for "
            "H.264 yuv420p normalization (Anneal preserves calibration geometry and "
            "never silently crops or scales).",
            code="video_normalization_failed",
        )
    if info.effective_fps is not None and not (MIN_SOURCE_FPS <= info.effective_fps <= MAX_SOURCE_FPS):
        raise MediaNormalizationError(
            f"unsupported_source_fps: {info.path.name} has frame rate {info.effective_fps:.2f} fps; "
            "supported source frame rate range is 5–120 fps.",
            code="unsupported_source_fps",
        )
    if info.duration_sec is None or info.duration_sec <= 0:
        raise MediaNormalizationError(
            f"video_normalization_failed: could not determine duration of {info.path.name}.",
            code="video_normalization_failed",
        )
    if not (MIN_SOURCE_DURATION_SEC <= info.duration_sec <= MAX_SOURCE_DURATION_SEC):
        # For near-boundary ~15 fps containers whose coarse timebase/muxer duration
        # slightly overshoots the nominal bound (e.g. Matroska/WebM), verify exact
        # decoded frame count via ffprobe before rejecting.
        exact_frames_ok = False
        near_margin = 1.0 / TARGET_FPS
        if (
            ffprobe is not None
            and info.effective_fps is not None
            and abs(info.effective_fps - TARGET_FPS) <= FAST_PATH_CANDIDATE_FPS_TOL
            and (MIN_FRAMES / TARGET_FPS - near_margin)
            <= info.duration_sec
            <= (MAX_FRAMES / TARGET_FPS + near_margin)
        ):
            counted = count_video_frames(info.path, ffprobe)
            if counted is not None and MIN_FRAMES <= counted <= MAX_FRAMES:
                exact_frames_ok = True
        if not exact_frames_ok:
            est = int(round(info.duration_sec * TARGET_FPS))
            raise MediaNormalizationError(
                f"unsupported_video_frame_count: {info.path.name} duration ({info.duration_sec:.2f}s) "
                f"would yield ~{est} frames at 15 fps, outside the supported {MIN_FRAMES}–{MAX_FRAMES} "
                "frame range (~2.07–16.07s). Trim or re-record within range (Anneal never silently truncates).",
                code="unsupported_video_frame_count",
            )
    if info.effective_fps is None:
        raise MediaNormalizationError(
            f"video_normalization_failed: could not determine frame rate for {info.path.name}.",
            code="video_normalization_failed",
        )
    if info.effective_fps < TARGET_FPS:
        print(
            f"warning: {info.path.name} is {info.effective_fps:.2f} fps (< 15 fps); "
            "automatic normalization to 15 fps CFR will duplicate frames.",
            file=err,
            flush=True,
        )


def _output_name(role: str, source: Path) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in source.stem) or role
    return f"{role}_{stem}_15fps.mp4"


def _validate_save_destinations(destinations: list[Path], inputs: list[Path]) -> None:
    """Refuse any destination that collides with ANY input path or already exists."""
    resolved_inputs = [src.resolve() for src in inputs]
    for dst in destinations:
        dst_resolved = dst.resolve()
        for src_resolved in resolved_inputs:
            if dst_resolved == src_resolved or (
                dst_resolved.exists() and src_resolved.exists() and dst_resolved.samefile(src_resolved)
            ):
                raise MediaNormalizationError(
                    f"video_normalization_failed: normalized output path {dst} would overwrite "
                    f"source file {src_resolved}.",
                    code="video_normalization_failed",
                )
        if dst_resolved.exists():
            raise MediaNormalizationError(
                f"video_normalization_failed: normalized destination already exists in "
                f"--save-normalized-dir: {dst_resolved} (refusing to overwrite existing file).",
                code="video_normalization_failed",
            )


def _publish_atomic_no_overwrite(staged: Path, dest: Path) -> None:
    """Atomically publish ``staged`` to ``dest`` without clobbering any existing file."""
    def _already_exists_error() -> MediaNormalizationError:
        return MediaNormalizationError(
            f"video_normalization_failed: normalized destination already exists in "
            f"--save-normalized-dir: {dest} (refusing to overwrite existing file).",
            code="video_normalization_failed",
        )

    def _copy_o_excl(src_path: Path) -> None:
        try:
            fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            raise _already_exists_error() from None
        try:
            with os.fdopen(fd, "wb") as out_f, src_path.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
        except BaseException:
            try:
                dest.unlink()
            except OSError:
                pass
            raise

    try:
        os.link(str(staged), str(dest))
    except FileExistsError:
        raise _already_exists_error() from None
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            # Cross-device fallback: copy into a private temp file inside dest.parent
            # first so an interrupted copy never exposes a partial file at dest, then
            # publish atomically via os.link + temp unlink.
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=".ego-anno-pub-",
                suffix=dest.suffix or ".mp4",
                dir=str(dest.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(tmp_fd, "wb") as out_f, staged.open("rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
                try:
                    os.link(str(tmp_path), str(dest))
                except FileExistsError:
                    raise _already_exists_error() from None
                except OSError as link_exc:
                    if link_exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
                        raise MediaNormalizationError(
                            f"video_normalization_failed: could not publish normalized video to {dest}: {link_exc}",
                            code="video_normalization_failed",
                        ) from None
                    _copy_o_excl(tmp_path)
            finally:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        elif exc.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
            _copy_o_excl(staged)
        else:
            raise MediaNormalizationError(
                f"video_normalization_failed: could not publish normalized video to {dest}: {exc}",
                code="video_normalization_failed",
            ) from None
    try:
        staged.unlink()
    except OSError:
        pass


def normalize_for_submit(
    left: str | os.PathLike[str],
    right: Optional[str | os.PathLike[str]] = None,
    *,
    input_mode: str = "stereo",
    save_dir: Optional[str | os.PathLike[str]] = None,
    stderr: Optional[TextIO] = None,
    extra_payload_bytes: int = 0,
    has_calibration: bool = False,
    has_imu: bool = False,
) -> NormalizationResult:
    """Validate and normalize input video(s) to 15 fps CFR before upload.

    - Fast path: already-valid 15 fps CFR inputs (31..241 frames on the exact
      container grid, matching left/right for stereo, and total upload bytes
      fitting within the 64 MiB single-PUT limit) return untouched with
      ``reencoded=False`` and zero transcoding.
    - Auto-normalize path: 5..120 fps CFR/VFR inputs within duration bounds (or
      oversized > 64 MiB 15 fps CFR inputs) are transcoded in a private
      per-call temporary directory to 15 fps CFR H.264 MP4 (CRF 18, stereo
      left/right in parallel) and verified on the strict 15 fps CFR grid. When
      ``save_dir`` is set, verified outputs are published atomically without
      overwriting any existing or source file (failing closed on collision).
    - Graceful fallback: if ``ffmpeg`` or ``ffprobe`` is not on PATH, emits a
      one-line stderr notice and returns the original path(s) unchanged.
    """
    err = stderr if stderr is not None else sys.stderr
    left_path = Path(left)
    right_path = Path(right) if (input_mode == "stereo" and right is not None) else None

    ffmpeg, ffprobe = find_ffmpeg_tools()
    if ffmpeg is None or ffprobe is None:
        print(
            "notice: ffmpeg/ffprobe not found on PATH; skipping automatic 15 fps normalization "
            "and uploading original video bytes.",
            file=err,
            flush=True,
        )
        return NormalizationResult(
            left=left_path,
            right=right_path,
            reencoded=False,
            temp_dir=None,
            views=[],
            skipped_reason="ffmpeg_unavailable",
        )

    left_info = probe_stream(left_path, ffprobe)
    right_info = probe_stream(right_path, ffprobe) if right_path is not None else None

    # Stereo dimension and rotation policy checks apply before fast-path or transcoding.
    if right_info is not None:
        if (left_info.width, left_info.height) != (right_info.width, right_info.height):
            raise MediaNormalizationError(
                f"stereo_media_mismatch: left ({left_info.width}x{left_info.height}) and "
                f"right ({right_info.width}x{right_info.height}) video resolutions do not match.",
                code="stereo_media_mismatch",
            )
    validate_video_rotation_policy(
        left_info.rotation,
        right_rotation=(right_info.rotation if right_info is not None else None),
        has_calibration=(has_calibration or input_mode == "stereo"),
        has_imu=has_imu,
    )

    # Zero-reencode fast path (preserves byte-identical 15 fps CFR inputs within 64 MiB).
    extra_bytes = max(0, int(extra_payload_bytes))
    fast_path_budget = MAX_OBJECT_BYTES - FAST_PATH_MULTIPART_HEADROOM_BYTES - extra_bytes
    total_fast_bytes = left_info.size_bytes + (right_info.size_bytes if right_info is not None else 0)
    fast_path_size_ok = total_fast_bytes <= fast_path_budget

    left_strict: Optional[dict[str, Any]] = None
    right_strict: Optional[dict[str, Any]] = None
    if right_info is None:
        if _looks_15fps_media_candidate(left_info):
            if not fast_path_size_ok:
                print(
                    f"notice: {left_path.name} ({_format_bytes(left_info.size_bytes)}) exceeds "
                    f"the {_format_bytes(MAX_OBJECT_BYTES)} upload limit; re-encoding at CRF 18.",
                    file=err,
                    flush=True,
                )
            elif _looks_15fps_fast_candidate(left_info):
                left_strict = _probe_strict_cfr_15(left_path, ffprobe)
                if left_strict is not None and left_strict["valid_preflight"]:
                    return NormalizationResult(
                        left=left_path,
                        right=None,
                        reencoded=False,
                        temp_dir=None,
                        views=[
                            NormalizedView(
                                role="left",
                                source_path=left_path,
                                output_path=left_path,
                                reencoded=False,
                                source_fps=left_strict["fps"],
                                frame_count=left_strict["frame_count"],
                                width=left_strict["width"],
                                height=left_strict["height"],
                                source_bytes=left_info.size_bytes,
                                output_bytes=left_info.size_bytes,
                            )
                        ],
                    )
    else:
        if _looks_15fps_media_candidate(left_info) and _looks_15fps_media_candidate(right_info):
            if not fast_path_size_ok:
                print(
                    f"notice: stereo 15 fps CFR inputs ({_format_bytes(total_fast_bytes)} combined) "
                    f"exceed the {_format_bytes(MAX_OBJECT_BYTES)} upload limit; re-encoding at CRF 18.",
                    file=err,
                    flush=True,
                )
            elif _looks_15fps_fast_candidate(left_info) and _looks_15fps_fast_candidate(right_info):
                left_strict = _probe_strict_cfr_15(left_path, ffprobe)
                right_strict = _probe_strict_cfr_15(right_path, ffprobe)
                if (
                    left_strict is not None
                    and right_strict is not None
                    and left_strict["valid_preflight"]
                    and right_strict["valid_preflight"]
                    and _stereo_strict_match(left_strict, right_strict)
                ):
                    return NormalizationResult(
                        left=left_path,
                        right=right_path,
                        reencoded=False,
                        temp_dir=None,
                        views=[
                            NormalizedView(
                                role="left",
                                source_path=left_path,
                                output_path=left_path,
                                reencoded=False,
                                source_fps=left_strict["fps"],
                                frame_count=left_strict["frame_count"],
                                width=left_strict["width"],
                                height=left_strict["height"],
                                source_bytes=left_info.size_bytes,
                                output_bytes=left_info.size_bytes,
                            ),
                            NormalizedView(
                                role="right",
                                source_path=right_path,
                                output_path=right_path,
                                reencoded=False,
                                source_fps=right_strict["fps"],
                                frame_count=right_strict["frame_count"],
                                width=right_strict["width"],
                                height=right_strict["height"],
                                source_bytes=right_info.size_bytes,
                                output_bytes=right_info.size_bytes,
                            ),
                        ],
                    )

    # Upfront bounds validation before spawning ffmpeg.
    _validate_view_for_transcode(left_info, err, ffprobe=ffprobe)
    if right_info is not None and right_path is not None:
        _validate_view_for_transcode(right_info, err, ffprobe=ffprobe)
        # Never let independent setpts=PTS-STARTPTS mask a relative L/R start-time offset.
        left_start = (
            left_info.start_time_frac
            if left_info.start_time_frac is not None
            else (
                _parse_signed_fraction(left_info.start_time_sec)
                if left_info.start_time_sec is not None
                else _probe_first_frame_start_time(left_path, ffprobe)
            )
        )
        right_start = (
            right_info.start_time_frac
            if right_info.start_time_frac is not None
            else (
                _parse_signed_fraction(right_info.start_time_sec)
                if right_info.start_time_sec is not None
                else _probe_first_frame_start_time(right_path, ffprobe)
            )
        )
        if left_start is None or right_start is None:
            raise MediaNormalizationError(
                "stereo_media_mismatch: could not determine video stream start time for both stereo views.",
                code="stereo_media_mismatch",
            )
        offset = abs(left_start - right_start)
        if offset > STEREO_START_TIME_TOL:
            raise MediaNormalizationError(
                f"stereo_media_mismatch: left (start_time={float(left_start):.4f}s) and "
                f"right (start_time={float(right_start):.4f}s) start times differ by {float(offset):.4f}s "
                f"(>{STEREO_START_TIME_TOL_SEC:.3f}s); misaligned stereo captures cannot be "
                "silently aligned.",
                code="stereo_media_mismatch",
            )

        assert left_info.duration_sec is not None and right_info.duration_sec is not None
        if abs(left_info.duration_sec - right_info.duration_sec) > STEREO_DURATION_TOL_SEC:
            raise MediaNormalizationError(
                f"stereo_media_mismatch: left ({left_info.duration_sec:.3f}s) and "
                f"right ({right_info.duration_sec:.3f}s) durations differ by more than "
                f"{STEREO_DURATION_TOL_SEC:.2f}s.",
                code="stereo_media_mismatch",
            )

    save_out_dir: Optional[Path] = None
    final_left_dest: Optional[Path] = None
    final_right_dest: Optional[Path] = None
    if save_dir is not None:
        save_out_dir = Path(save_dir).expanduser().resolve()
        save_out_dir.mkdir(parents=True, exist_ok=True)
        final_left_dest = save_out_dir / _output_name("left", left_path)
        final_right_dest = (
            (save_out_dir / _output_name("right", right_path)) if right_path is not None else None
        )
        all_inputs = [left_path] + ([right_path] if right_path is not None else [])
        all_dests = [final_left_dest] + ([final_right_dest] if final_right_dest is not None else [])
        _validate_save_destinations(all_dests, all_inputs)
        # Always transcode into a private per-call staging directory on the same filesystem.
        staging_dir = Path(tempfile.mkdtemp(prefix=".ego-anno-norm-", dir=str(save_out_dir)))
        keep_temp_dir: Optional[Path] = None
    else:
        staging_dir = Path(tempfile.mkdtemp(prefix="ego-anno-norm-"))
        keep_temp_dir = staging_dir

    staged_left = staging_dir / _output_name("left", left_path)
    staged_right = (staging_dir / _output_name("right", right_path)) if right_path is not None else None
    published_files: list[Path] = []
    succeeded = False
    try:
        if right_path is not None and staged_right is not None:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_left = pool.submit(_transcode_to_15fps_cfr, left_path, staged_left, ffmpeg, threads=2)
                fut_right = pool.submit(_transcode_to_15fps_cfr, right_path, staged_right, ffmpeg, threads=2)
                fut_left.result()
                fut_right.result()
        else:
            threads = min(4, os.cpu_count() or 1)
            _transcode_to_15fps_cfr(left_path, staged_left, ffmpeg, threads=threads)

        verified_left = _probe_strict_cfr_15(staged_left, ffprobe)
        if verified_left is None:
            raise MediaNormalizationError(
                "video_normalization_failed: normalized left video could not be verified.",
                code="video_normalization_failed",
            )
        expected_left_wh = display_dimensions(left_info.width, left_info.height, left_info.rotation)
        if (verified_left["width"], verified_left["height"]) != expected_left_wh:
            raise MediaNormalizationError(
                f"video_normalization_failed: normalized left dimensions "
                f"({verified_left['width']}x{verified_left['height']}) differ from expected upright "
                f"dimensions ({expected_left_wh[0]}x{expected_left_wh[1]}); refusing geometry-altering transcode.",
                code="video_normalization_failed",
            )
        if int(verified_left.get("rotation") or 0) != 0:
            raise MediaNormalizationError(
                f"video_normalization_failed: normalized left video retained non-zero display "
                f"rotation ({verified_left.get('rotation')} deg).",
                code="video_normalization_failed",
            )
        if not (MIN_FRAMES <= verified_left["frame_count"] <= MAX_FRAMES):
            raise MediaNormalizationError(
                f"unsupported_video_frame_count: normalized video has {verified_left['frame_count']} "
                f"frames at 15 fps, outside the supported {MIN_FRAMES}–{MAX_FRAMES} frame range (~2.07–16.07s).",
                code="unsupported_video_frame_count",
            )
        if not verified_left["valid_preflight"]:
            raise MediaNormalizationError(
                f"video_normalization_failed: normalized left video failed 15 fps CFR verification "
                f"({verified_left['reason']}).",
                code="video_normalization_failed",
            )

        verified_right: Optional[dict[str, Any]] = None
        if right_path is not None and staged_right is not None and right_info is not None:
            verified_right = _probe_strict_cfr_15(staged_right, ffprobe)
            if verified_right is None:
                raise MediaNormalizationError(
                    "video_normalization_failed: normalized right video could not be verified.",
                    code="video_normalization_failed",
                )
            expected_right_wh = display_dimensions(
                right_info.width, right_info.height, right_info.rotation
            )
            if (verified_right["width"], verified_right["height"]) != expected_right_wh:
                raise MediaNormalizationError(
                    f"video_normalization_failed: normalized right dimensions "
                    f"({verified_right['width']}x{verified_right['height']}) differ from expected upright "
                    f"dimensions ({expected_right_wh[0]}x{expected_right_wh[1]}); refusing geometry-altering transcode.",
                    code="video_normalization_failed",
                )
            if int(verified_right.get("rotation") or 0) != 0:
                raise MediaNormalizationError(
                    f"video_normalization_failed: normalized right video retained non-zero display "
                    f"rotation ({verified_right.get('rotation')} deg).",
                    code="video_normalization_failed",
                )
            if not (MIN_FRAMES <= verified_right["frame_count"] <= MAX_FRAMES):
                raise MediaNormalizationError(
                    f"unsupported_video_frame_count: normalized right video has "
                    f"{verified_right['frame_count']} frames at 15 fps, outside the supported "
                    f"{MIN_FRAMES}–{MAX_FRAMES} frame range (~2.07–16.07s).",
                    code="unsupported_video_frame_count",
                )
            if not verified_right["valid_preflight"]:
                raise MediaNormalizationError(
                    f"video_normalization_failed: normalized right video failed 15 fps CFR verification "
                    f"({verified_right['reason']}).",
                    code="video_normalization_failed",
                )
            if not _stereo_strict_match(verified_left, verified_right):
                raise MediaNormalizationError(
                    f"stereo_media_mismatch: normalized left ({verified_left['frame_count']} frames) "
                    f"and right ({verified_right['frame_count']} frames) views do not match on the 15 fps CFR grid.",
                    code="stereo_media_mismatch",
                )

        if save_out_dir is not None:
            assert final_left_dest is not None
            _publish_atomic_no_overwrite(staged_left, final_left_dest)
            published_files.append(final_left_dest)
            left_out = final_left_dest
            if staged_right is not None:
                assert final_right_dest is not None
                _publish_atomic_no_overwrite(staged_right, final_right_dest)
                published_files.append(final_right_dest)
                right_out: Optional[Path] = final_right_dest
            else:
                right_out = None
        else:
            left_out = staged_left
            right_out = staged_right

        assert left_info.effective_fps is not None
        views = [
            NormalizedView(
                role="left",
                source_path=left_path,
                output_path=left_out,
                reencoded=True,
                source_fps=left_info.effective_fps,
                frame_count=verified_left["frame_count"],
                width=verified_left["width"],
                height=verified_left["height"],
                source_bytes=left_info.size_bytes,
                output_bytes=left_out.stat().st_size,
            )
        ]
        if right_path is not None and right_out is not None and right_info is not None and verified_right is not None:
            assert right_info.effective_fps is not None
            views.append(
                NormalizedView(
                    role="right",
                    source_path=right_path,
                    output_path=right_out,
                    reencoded=True,
                    source_fps=right_info.effective_fps,
                    frame_count=verified_right["frame_count"],
                    width=verified_right["width"],
                    height=verified_right["height"],
                    source_bytes=right_info.size_bytes,
                    output_bytes=right_out.stat().st_size,
                )
            )

        for view in views:
            print(
                f"normalized {view.source_path.name}: {view.source_fps:.2f} fps -> 15 fps CFR "
                f"({view.frame_count} frames, {_format_bytes(view.source_bytes)} -> {_format_bytes(view.output_bytes)})",
                file=err,
                flush=True,
            )

        result = NormalizationResult(
            left=left_out,
            right=right_out,
            reencoded=True,
            temp_dir=keep_temp_dir,
            views=views,
        )
        succeeded = True
        return result
    except BaseException:
        for path_to_unlink in published_files:
            try:
                if path_to_unlink.exists():
                    path_to_unlink.unlink()
            except OSError:
                pass
        raise
    finally:
        # Always remove private staging dir when saving into save_dir, or on any failure/BaseException.
        if save_out_dir is not None or not succeeded:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
