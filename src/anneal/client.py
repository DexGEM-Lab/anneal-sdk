"""Account-credit E2E annotation: Web admission, direct COS bytes, Web results."""
from collections.abc import Mapping
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import sys
import tempfile
import time
from urllib.parse import quote, urlsplit
import uuid

from .chunking import (
    DEFAULT_MAX_FRAMES,
    DEFAULT_MIN_FRAMES,
    DEFAULT_OVERLAP_FRAMES,
    plan_video_chunks,
    slice_imu_npz_window,
    slice_video_chunk_ffmpeg,
)
from .imu import IMU_NPZ_SCHEMA, load_and_validate_imu
from .media import (
    find_ffmpeg_tools,
    normalize_for_submit,
    normalize_long_video_to_15fps_cfr,
    probe_stream,
    validate_video_rotation_policy,
)
from .meta_validation import validate_submission_metadata
from .transport import (
    CHUNK_SIZE, SERVICE_URL, ClientError, Multipart, RetryableError,
    check_response, connect, cos_connect, cos_put, headers, lease_response,
    read_json, redirect_connect, service_address, with_retries,
)
from .v2 import V2Client, _validate_redirect_url, is_v2_job_ready

_NATIVE_SEED = 951267612
_SAFE_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")
_SAFE_ARTIFACT_PATH = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,126})?"
)
_SHA = re.compile(r"[a-f0-9]{64}")
_FORBIDDEN_PARAMS = {"scheduler", "steps", "num_inference_steps", "guidance",
                     "guidance_scale", "flow_shift", "readout", "prompt"}
_V2_OUTPUT_ENDPOINTS = {
    "motion": "/outputs/motion",
    "motion.json": "/outputs/motion",
    "outputs/motion": "/outputs/motion",
    "motion.npz": "/outputs/motion?format=npz",
    "semantics": "/outputs/semantics",
    "semantics.json": "/outputs/semantics",
    "outputs/semantics": "/outputs/semantics",
    "receipt": "/outputs/receipt",
    "receipt.json": "/outputs/receipt",
    "outputs/receipt": "/outputs/receipt",
    "e2e-receipt.json": "/outputs/receipt",
}


class EgoAnnoClient:
    """One service for every active account/WebKey with annotation credits.

    The E2E input is mono or synchronized stereo, 31..241 real frames at
    15 fps. The server validates actual media and charges one AR+DM job. No
    FFmpeg, model package, private key directory or video dependency is needed
    to submit; inputs are never resampled, paired artificially, or truncated.
    """
    def __init__(self, api_key=None, service_url=SERVICE_URL, ca_file=None):
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("ANNEAL_API_KEY") or os.environ.get("EGO_ANNO_API_KEY") or "")
        )
        if not isinstance(self.api_key, str) or not self.api_key:
            raise ClientError("API key is required (set ANNEAL_API_KEY or pass api_key)")
        if any(ord(char) < 33 or ord(char) > 126 for char in self.api_key):
            raise ClientError("API key contains an invalid character")
        service_address(service_url)
        self.service_url = service_url.rstrip("/")
        self.ca_file = ca_file
        self.last_submission = None
        self.last_meta_warnings = []

    def _connect(self):
        return connect(self.service_url, self.ca_file)

    @property
    def v2(self):
        """Return a contract-first API v2 client sharing this client's credentials and endpoint."""
        return V2Client(self.api_key, url=self.service_url, ca=self.ca_file)

    def submit_v2(
        self,
        video_path,
        *,
        right_path=None,
        calibration_path=None,
        imu_path=None,
        include_world_joints=False,
        metadata=None,
        webhook_id=None,
        idempotency_key=None,
        wait=False,
        poll_interval=5.0,
    ):
        """Submit video(s) via Anneal Public API v2 (transparent short/long video)."""
        return self.v2.submit(
            video_path,
            right_path=right_path,
            calibration_path=calibration_path,
            imu_path=imu_path,
            include_world_joints=include_world_joints,
            metadata=metadata,
            webhook_id=webhook_id,
            idempotency_key=idempotency_key,
            wait=wait,
            poll_interval=poll_interval,
        )

    def capabilities(self):
        """Return server capabilities (API v2 first, with 404 fallback to legacy v1)."""
        try:
            return self._json("/api/v2/capabilities")
        except ClientError as exc:
            if exc.status != 404:
                raise
            return self._json("/api/v1/annotation-jobs/capabilities")

    def preflight_metadata(
        self,
        *,
        input_mode="stereo",
        calibration=None,
        intrinsics=None,
        imu=None,
        source_fps=None,
        duration_seconds=None,
        strict=False,
    ):
        """Run local metadata completeness preflight and return structured result."""
        return validate_submission_metadata(
            input_mode=input_mode,
            calibration=calibration,
            intrinsics=intrinsics,
            imu=imu,
            source_fps=source_fps,
            duration_seconds=duration_seconds,
            strict=strict,
        )

    def submit_mono(self, video, idempotency_key=None, wait=False, camera=None, *,
                    params=None, intrinsics=None, imu=None, duration_seconds=None, task_id=None,
                    normalize_fps=True, save_normalized_dir=None, strict_meta=False,
                    auto_chunk=False, chunk_overlap_frames=DEFAULT_OVERLAP_FRAMES):
        """Submit a single view; optional intrinsics/params and optional IMU."""
        return self.submit_e2e(input_mode="mono", left=video, camera=camera, params=params,
                               intrinsics=intrinsics, imu=imu, idempotency_key=idempotency_key,
                               wait=wait, duration_seconds=duration_seconds, task_id=task_id,
                               normalize_fps=normalize_fps, save_normalized_dir=save_normalized_dir,
                               strict_meta=strict_meta, auto_chunk=auto_chunk,
                               chunk_overlap_frames=chunk_overlap_frames)

    def submit_e2e(self, video=None, prompt=None, camera=None, idempotency_key=None,
                   wait=False, save_inputs=None, imu=None, *, left=None, right=None,
                   calibration=None, params=None, intrinsics=None, duration_seconds=None,
                   task_id=None, input_mode="stereo", normalize_fps=True,
                   save_normalized_dir=None, strict_meta=False, auto_chunk=False,
                   chunk_overlap_frames=DEFAULT_OVERLAP_FRAMES):
        """Submit one combined AR+DM E2E job (or chunked jobs when ``auto_chunk=True``).

        ``params`` is an optional JSON file path or mapping; file bytes are
        preserved. For mono submissions, ``intrinsics`` may be supplied instead
        of hand-writing ``params`` (accepting ``{fx,fy,cx,cy,image_size}`` or
        ``{K/source_K, image_size/source_size_wh}``). Optional ``imu`` accepts a
        local ``wsyz-imu-npz/v1`` ``.npz`` or ``anneal-imu/v1`` ``.json`` path,
        validated locally before leasing and uploaded as an opaque multipart part.
        When ``strict_meta=True``, metadata warnings are promoted to errors.
        When ``auto_chunk=True``, clips longer than 241 frames are split into
        overlapping 31..241-frame windows with ``chunk_overlap_frames`` (1..31,
        default 31); when ``imu`` is attached, tail windows are right-aligned to
        at least 61 frames (>= 4.0s at 15 fps) so every chunk meets IMU fusion
        calibration coverage.
        """
        if input_mode not in ("stereo", "mono"):
            raise ClientError("input_mode must be stereo or mono")
        if any(value is not None for value in (video, prompt, camera, save_inputs)):
            raise ClientError("legacy video/prompt/camera/save_inputs options are not supported; use left and params")
        if left is None or (input_mode == "stereo" and (right is None or calibration is None)):
            raise ClientError("mono requires left; stereo requires left, right and calibration")
        if not normalize_fps and save_normalized_dir is not None:
            raise ClientError("save_normalized_dir cannot be combined with normalize_fps=False")
        if auto_chunk:
            # Validate chunk overlap bounds immediately before any I/O.
            plan_video_chunks(DEFAULT_MAX_FRAMES, overlap_frames=chunk_overlap_frames)
        if intrinsics is not None:
            if input_mode != "mono":
                raise ClientError("intrinsics applies only to input_mode='mono'; stereo uses calibration")
            if params is not None:
                raise ClientError("provide either intrinsics or params, not both")
            params = {
                "input_mode": "mono",
                "seed": _NATIVE_SEED,
                "input_intrinsics": load_intrinsics(intrinsics),
            }
        validated_imu = load_and_validate_imu(imu) if imu is not None else None
        effective_intrinsics = _extract_effective_intrinsics(intrinsics, params)
        # Run local metadata preflight before leasing; strict_meta validates calibration
        # strictly and promotes warnings to hard errors.
        preflight = validate_submission_metadata(
            input_mode=input_mode,
            calibration=calibration,
            intrinsics=effective_intrinsics,
            imu_summary=validated_imu.summary if validated_imu is not None else None,
            duration_seconds=duration_seconds,
            strict=strict_meta,
            check_calibration=bool(strict_meta),
        )
        self.last_meta_warnings = list(preflight.warnings)
        for warning in preflight.warnings:
            print(
                "Warning [{}] ({}): {}".format(
                    warning["code"], warning["field"], warning["message"]
                ),
                file=sys.stderr,
                flush=True,
            )
        if auto_chunk:
            chunked = self._maybe_submit_chunked(
                left=left,
                right=right,
                calibration=calibration,
                params=params,
                intrinsics=None,
                validated_imu=validated_imu,
                idempotency_key=idempotency_key,
                wait=wait,
                task_id=task_id,
                input_mode=input_mode,
                normalize_fps=normalize_fps,
                overlap_frames=chunk_overlap_frames,
                strict_meta=strict_meta,
            )
            if chunked is not None:
                return chunked
        idem = parse_key(idempotency_key) or str(uuid.uuid4())
        task = task_id if task_id is not None else "upload-" + uuid.UUID(idem).hex
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,117}", task):
            raise ClientError("task_id must be 1..118 safe letters, digits, dot, underscore or hyphen")
        metadata = {"boundary": "ego-anno-" + uuid.UUID(idem).hex}
        if duration_seconds is not None:
            if (type(duration_seconds) not in (int, float) or not math.isfinite(duration_seconds)
                    or duration_seconds <= 0):
                raise ClientError("duration_seconds must be finite positive quote metadata")
            metadata["duration_seconds"] = duration_seconds
        if validated_imu is not None:
            metadata["imu_format"] = validated_imu.schema
            metadata["imu_bytes"] = validated_imu.size_bytes
            metadata["imu_sha256"] = validated_imu.sha256
        params_json = load_params(params, input_mode)
        has_calibration = (
            input_mode == "stereo"
            or effective_intrinsics is not None
            or calibration is not None
        )
        has_imu = validated_imu is not None
        with contextlib.ExitStack() as stack:
            if normalize_fps:
                extra_payload_bytes = len(params_json)
                if validated_imu is not None:
                    extra_payload_bytes += int(validated_imu.size_bytes)
                if input_mode == "stereo" and calibration is not None:
                    try:
                        extra_payload_bytes += os.path.getsize(calibration)
                    except OSError:
                        pass
                normalized = stack.enter_context(
                    normalize_for_submit(
                        left,
                        right if input_mode == "stereo" else None,
                        input_mode=input_mode,
                        save_dir=save_normalized_dir,
                        extra_payload_bytes=extra_payload_bytes,
                        has_calibration=has_calibration,
                        has_imu=has_imu,
                    )
                )
                left_upload = normalized.left
                right_upload = normalized.right
            else:
                left_upload = left
                right_upload = right
            files = [("left", left_upload, "application/octet-stream")]
            if input_mode == "mono":
                metadata["input_mode"] = "mono"
            else:
                files.extend([("right", right_upload, "application/octet-stream"),
                              ("calibration", calibration, "application/json")])
            if validated_imu is not None:
                files.append(
                    ("imu", validated_imu.path, validated_imu.content_type, validated_imu.filename)
                )
            body = Multipart([("params", params_json)], files, boundary=metadata["boundary"])
            stack.callback(body.close)
            # Only non-secret replay identity is printed/persisted by the SDK.
            self.last_submission = {"upload_id": idem, "sha256": body.sha256}
            print("Idempotency-Key: " + idem, flush=True)
            def lease():
                conn = self._connect()
                try:
                    extra = dict(body.content_headers)
                    extra.update({"X-Idempotency-Key": idem, "X-Task-Id": task,
                                  "X-Upload-Filename": task + ".multipart",
                                  "X-Content-Sha256": body.sha256,
                                  "X-Upload-Params": json.dumps(metadata, separators=(",", ":")),
                                  "Expect": "100-continue"})
                    headers(conn, "PUT", "/uploads", self.api_key, extra)
                    # Deliberately NO body.send(conn) to the Web service.
                    location, upload_id = lease_response(conn)
                    if upload_id != idem:
                        raise ClientError("upload lease identity does not match the idempotency key")
                    return location
                finally:
                    conn.close()
            try:
                location = with_retries(lease)
            except ClientError as exc:
                if exc.status != 409 or exc.code != "upload_already_completed":
                    raise
            else:
                cos_put(location, body)
            # Retrying this step reuses the SAME upload and SHA, never a second
            # submit operation, fallback endpoint, task, or credit reservation.
            result = self.finalize_upload(idem, body.sha256)
        job_id = result.get("annotation_job_id")
        if not isinstance(job_id, str):
            raise ClientError("upload finalized but job identity is pending; retry finalize_upload with the same upload_id and sha256, not a new submission")
        try:
            job_id = str(uuid.UUID(job_id))
        except ValueError:
            raise ClientError("finalize returned an invalid Web annotation job UUID") from None
        path = job_path(job_id)
        for name, expected in (("status_url", path), ("result_url", path + "/result")):
            supplied = result.get(name)
            if supplied is not None and self._control_path(supplied) != expected:
                raise ClientError("finalize returned an unexpected " + name)
        print("annotation_job_id: " + job_id, flush=True)
        if wait:
            self.wait(job_id)
        return job_id

    def _maybe_submit_chunked(
        self,
        *,
        left,
        right,
        calibration,
        params,
        intrinsics,
        validated_imu,
        idempotency_key,
        wait,
        task_id,
        input_mode,
        normalize_fps,
        overlap_frames,
        strict_meta,
    ):
        """Split >241-frame clips into overlapping chunks when ``auto_chunk=True``."""
        from pathlib import Path

        ffmpeg, ffprobe = find_ffmpeg_tools()
        if not ffmpeg or not ffprobe:
            raise ClientError(
                "auto_chunk=True requires both ffmpeg and ffprobe on PATH",
                code="ffmpeg_unavailable",
            )
        left_path = Path(left)
        if not left_path.is_file():
            raise ClientError(
                f"auto_chunk=True cannot find left video file: {left_path}",
                code="video_not_found",
            )
        right_path = Path(right) if (input_mode == "stereo" and right is not None) else None
        if right_path is not None and not right_path.is_file():
            raise ClientError(
                f"auto_chunk=True cannot find right video file: {right_path}",
                code="video_not_found",
            )

        left_info = probe_stream(left_path, ffprobe)
        if (
            left_info.duration_sec is None
            or not math.isfinite(left_info.duration_sec)
            or left_info.duration_sec <= 0
        ):
            raise ClientError(
                f"auto_chunk=True could not probe video duration for {left_path.name}",
                code="video_probe_failed",
            )
        right_info = probe_stream(right_path, ffprobe) if right_path is not None else None
        if right_info is not None and (
            right_info.duration_sec is None
            or not math.isfinite(right_info.duration_sec)
            or right_info.duration_sec <= 0
        ):
            raise ClientError(
                f"auto_chunk=True could not probe video duration for {right_path.name}",
                code="video_probe_failed",
            )

        has_calibration = (
            input_mode == "stereo"
            or calibration is not None
            or _extract_effective_intrinsics(intrinsics, params) is not None
        )
        has_imu = validated_imu is not None

        if right_info is not None:
            if (left_info.width, left_info.height) != (right_info.width, right_info.height):
                raise ClientError(
                    f"stereo_media_mismatch: left ({left_info.width}x{left_info.height}) and "
                    f"right ({right_info.width}x{right_info.height}) video resolutions do not match.",
                    code="stereo_media_mismatch",
                )
        validate_video_rotation_policy(
            left_info.rotation,
            right_rotation=(right_info.rotation if right_info is not None else None),
            has_calibration=has_calibration,
            has_imu=has_imu,
        )

        estimated_frames = int(round(left_info.duration_sec * 15.0))
        if estimated_frames <= DEFAULT_MAX_FRAMES:
            return None

        if not normalize_fps:
            for view_info in ([left_info, right_info] if right_info is not None else [left_info]):
                avg_fps = (
                    view_info.avg_fps
                    if view_info.avg_fps is not None
                    else view_info.effective_fps
                )
                if avg_fps is None or abs(avg_fps - 15.0) > 0.1:
                    raise ClientError(
                        f"auto_chunk=True with normalize_fps=False requires 15 fps CFR input "
                        f"(got {avg_fps} fps for {view_info.path.name}); omit --no-normalize-fps "
                        "or pre-normalize to 15 fps CFR.",
                        code="unsupported_video_fps",
                    )
                if view_info.r_fps is not None and abs(view_info.r_fps - avg_fps) > 0.1:
                    raise ClientError(
                        f"auto_chunk=True with normalize_fps=False requires 15 fps CFR input "
                        f"(detected variable frame rate avg={avg_fps:.3f}, r={view_info.r_fps:.3f} "
                        f"for {view_info.path.name}); omit --no-normalize-fps or pre-normalize "
                        "to 15 fps CFR.",
                        code="unsupported_video_fps",
                    )

        base_uuid = uuid.UUID(parse_key(idempotency_key) or str(uuid.uuid4()))
        imu_raw = validated_imu.path.read_bytes() if (
            validated_imu is not None and validated_imu.schema == IMU_NPZ_SCHEMA
        ) else None
        imu_t0 = (
            float(validated_imu.summary["t_start"])
            if validated_imu is not None and validated_imu.schema == IMU_NPZ_SCHEMA
            else 0.0
        )
        job_ids = []
        with tempfile.TemporaryDirectory(prefix="ego-anno-chunks-") as tmp_dir:
            tmp = Path(tmp_dir)
            if normalize_fps:
                norm_left = tmp / "normalized_15fps_left.mp4"
                total_frames = normalize_long_video_to_15fps_cfr(
                    left_path,
                    norm_left,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    info=left_info,
                    has_calibration=has_calibration,
                    has_imu=has_imu,
                )
                chunk_src_left = norm_left
                chunk_src_right = None
                if right_path is not None and right_info is not None:
                    norm_right = tmp / "normalized_15fps_right.mp4"
                    right_frames = normalize_long_video_to_15fps_cfr(
                        right_path,
                        norm_right,
                        ffmpeg=ffmpeg,
                        ffprobe=ffprobe,
                        info=right_info,
                        has_calibration=has_calibration,
                        has_imu=has_imu,
                    )
                    if right_frames != total_frames:
                        raise ClientError(
                            f"stereo_media_mismatch: normalized left ({total_frames} frames) and "
                            f"right ({right_frames} frames) views do not match.",
                            code="stereo_media_mismatch",
                        )
                    chunk_src_right = norm_right
                if total_frames <= DEFAULT_MAX_FRAMES:
                    return self.submit_e2e(
                        input_mode=input_mode,
                        left=chunk_src_left,
                        right=chunk_src_right,
                        calibration=calibration,
                        params=params,
                        intrinsics=intrinsics,
                        imu=validated_imu.path if validated_imu is not None else None,
                        idempotency_key=idempotency_key,
                        wait=wait,
                        task_id=task_id,
                        normalize_fps=False,
                        strict_meta=strict_meta,
                        auto_chunk=False,
                    )
            else:
                chunk_src_left = left_path
                chunk_src_right = right_path
                if (
                    left_info.nb_frames is not None
                    and abs(left_info.nb_frames - estimated_frames) <= 2
                ):
                    total_frames = left_info.nb_frames
                else:
                    total_frames = estimated_frames

            windows = plan_video_chunks(
                total_frames,
                max_frames=DEFAULT_MAX_FRAMES,
                min_frames=DEFAULT_MIN_FRAMES,
                overlap_frames=overlap_frames,
                has_imu=validated_imu is not None,
            )
            for win in windows:
                chunk_left = tmp / f"chunk_{win.index:03d}_left.mp4"
                slice_video_chunk_ffmpeg(
                    ffmpeg, chunk_src_left, chunk_left,
                    start_frame=win.start_frame, frame_count=win.frame_count,
                )
                chunk_right = None
                if input_mode == "stereo" and chunk_src_right is not None:
                    chunk_right = tmp / f"chunk_{win.index:03d}_right.mp4"
                    slice_video_chunk_ffmpeg(
                        ffmpeg, chunk_src_right, chunk_right,
                        start_frame=win.start_frame, frame_count=win.frame_count,
                    )
                chunk_imu = None
                if imu_raw is not None:
                    t_start = imu_t0 + win.start_frame / 15.0
                    t_end = imu_t0 + (win.end_frame - 1) / 15.0
                    sliced_bytes = slice_imu_npz_window(
                        imu_raw,
                        t_start=t_start,
                        t_end=t_end,
                        start_frame=win.start_frame,
                        end_frame=win.end_frame,
                    )
                    chunk_imu = tmp / f"chunk_{win.index:03d}_imu.npz"
                    chunk_imu.write_bytes(sliced_bytes)
                elif validated_imu is not None:
                    chunk_imu = validated_imu.path
                chunk_idem = str(uuid.uuid5(base_uuid, f"chunk-{win.index}"))
                chunk_task = (
                    f"{task_id}-c{win.index:03d}" if task_id is not None else None
                )
                jid = self.submit_e2e(
                    input_mode=input_mode,
                    left=chunk_left,
                    right=chunk_right,
                    calibration=calibration,
                    params=params,
                    intrinsics=intrinsics,
                    imu=chunk_imu,
                    idempotency_key=chunk_idem,
                    wait=wait,
                    task_id=chunk_task,
                    normalize_fps=False,
                    strict_meta=strict_meta,
                    auto_chunk=False,
                )
                job_ids.append(jid)
        return job_ids

    def submit_stereo(self, left, right, calibration, method=None, idempotency_key=None,
                      wait=False, *, params=None, imu=None, duration_seconds=None, task_id=None,
                      normalize_fps=True, save_normalized_dir=None, strict_meta=False,
                      auto_chunk=False, chunk_overlap_frames=DEFAULT_OVERLAP_FRAMES):
        """Compatibility convenience name; always uses the same E2E AR+DM path."""
        if method is not None:
            raise ClientError("method overrides are not supported; the E2E scientific profile is server-owned")
        return self.submit_e2e(left=left, right=right, calibration=calibration,
                               idempotency_key=idempotency_key, wait=wait, params=params, imu=imu,
                               duration_seconds=duration_seconds, task_id=task_id,
                               normalize_fps=normalize_fps, save_normalized_dir=save_normalized_dir,
                               strict_meta=strict_meta, auto_chunk=auto_chunk,
                               chunk_overlap_frames=chunk_overlap_frames)

    def _control_path(self, value):
        if not isinstance(value, str) or any(ord(c) < 33 or ord(c) > 126 for c in value):
            raise ClientError("invalid control URL")
        parsed = urlsplit(value)
        if parsed.fragment or parsed.username or parsed.password:
            raise ClientError("invalid control URL")
        if parsed.scheme or parsed.netloc:
            port = 443 if parsed.port is None else parsed.port
            if parsed.scheme != "https" or (parsed.hostname, port) != service_address(self.service_url):
                raise ClientError("refusing a cross-origin control URL")
        if not parsed.path.startswith("/") or parsed.path.startswith("//"):
            raise ClientError("invalid control URL")
        return parsed.path + ("?" + parsed.query if parsed.query else "")

    def _json(self, path, method="GET", payload=None, expected=(200,)):
        path = self._control_path(path)
        body = None if payload is None else json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        def attempt():
            conn = self._connect()
            try:
                extra = {} if body is None else {"Content-Type": "application/json", "Content-Length": len(body)}
                if method == "POST" and body is None:
                    extra["Content-Length"] = "0"
                headers(conn, method, path, self.api_key, extra)
                if body is not None:
                    conn.send(body)
                response = conn.getresponse()
                if response.status not in expected:
                    check_response(response, expected[0])
                return read_json(response)
            finally:
                conn.close()
        return with_retries(attempt)

    def finalize_upload(self, upload_id, sha256):
        """Replay only finalization after an ambiguous outcome; never resubmit."""
        upload_id = parse_key(upload_id)
        if not upload_id or not isinstance(sha256, str) or not _SHA.fullmatch(sha256):
            raise ClientError("finalization requires the original upload UUID and body SHA256")
        result = self._json("/uploads/" + upload_id + "/finalize", "POST", {"sha256": sha256})
        if result.get("sha256") != sha256:
            raise ClientError("finalize returned an unexpected input SHA256")
        # Retain only documented public fields, never arbitrary provider data.
        self.last_submission = {name: result[name] for name in
                                ("annotation_job_id", "status_url", "result_url", "asset_id", "task_id",
                                 "state", "sha256", "idempotent_replay", "status", "stages",
                                 "reserved_seconds", "charged_seconds", "settlement_status") if name in result}
        self.last_submission["upload_id"] = upload_id
        return self.last_submission.copy()

    def upload_status(self, upload_id):
        """Read the owner-bound task outcome without triggering a new submit."""
        return self._json(upload_path(upload_id) + "/task")

    def status(self, job_id):
        """Return real job status, preferring API v2 with 404 fallback to legacy v1."""
        try:
            return self._json(v2_job_path(job_id))
        except ClientError as exc:
            if exc.status != 404:
                raise
            return self._json(job_path(job_id))

    def wait(self, job_id, interval=10):
        """Wait for the job to reach a terminal ready state (supports API v2 and legacy v1)."""
        if (
            isinstance(interval, bool)
            or type(interval) not in (int, float)
            or not math.isfinite(interval)
            or interval <= 0
        ):
            raise ClientError("poll interval must be finite and positive")
        while True:
            data = self.status(job_id)
            print(json.dumps(data), flush=True)
            state = data.get("status")
            if state in ("failed", "uncertain", "cancelled", "canceled"):
                failure_code = data.get("failure_code")
                if failure_code is None and isinstance(data.get("error"), dict):
                    failure_code = data["error"].get("code")
                raise ClientError(
                    "job ended with status={} failure_code={}".format(state, failure_code),
                    code=failure_code if isinstance(failure_code, str) else None,
                )
            if _is_v2_job_status(data):
                if v2_job_ready(data):
                    return data
            elif state == "succeeded" and data.get("result_available") is True:
                if stages_ready(data):
                    return data
            # UNKNOWN or an unfamiliar pending state is still this same job;
            # no submission or render fallback is ever invoked by polling.
            time.sleep(interval)

    def download(self, job_id, destination="annotation.json"):
        """Atomically download the annotation receipt/result (API v2 first, legacy v1 404 fallback)."""
        try:
            self._download(
                v2_job_path(job_id) + "/outputs/receipt",
                destination,
                allow_v2_redirect=True,
            )
        except ClientError as exc:
            if exc.status != 404:
                raise
            self._download(job_path(job_id) + "/result", destination)

    def download_all(self, job_id, directory):
        """Download receipt and all available artifacts for ``job_id`` into ``directory``."""
        os.makedirs(directory, exist_ok=True)
        downloaded = {}
        listing = self.results(job_id)
        listed_names = {item["name"] for item in listing["files"]}
        if not listing["files"]:
            status_doc = self.status(job_id)
            if _is_v2_job_status(status_doc):
                raise ClientError(
                    "job outputs are not ready yet (status={})".format(status_doc.get("status")),
                    code="outputs_not_ready",
                )
        if "receipt.json" not in listed_names:
            receipt_dest = os.path.join(directory, "e2e-receipt.json")
            self.download(job_id, receipt_dest)
            downloaded["e2e-receipt.json"] = receipt_dest
        for item in listing["files"]:
            name = item["name"]
            dest = os.path.join(directory, name)
            self.download_artifact(
                job_id, name, dest,
                sha256=item.get("sha256"), expected_bytes=item.get("bytes"),
            )
            downloaded[name] = dest
        return downloaded

    def results(self, job_id, after=""):
        """List available outputs/artifacts for ``job_id`` (API v2 first, legacy v1 404 fallback)."""
        if not isinstance(after, str) or len(after) > 4096:
            raise ClientError("invalid result-page cursor")
        if after:
            path = upload_path(job_id) + "/results?after=" + quote(after, safe="")
            result = self._json(path)
        else:
            try:
                result = self._json(v2_job_path(job_id))
            except ClientError as exc:
                if exc.status != 404:
                    raise
                try:
                    result = self._json(job_path(job_id) + "/artifacts")
                except ClientError as legacy_exc:
                    if legacy_exc.status != 404:
                        raise
                    result = self._json(upload_path(job_id) + "/results")
            if _is_v2_job_status(result):
                return {"files": _v2_outputs_to_files(result), "next": ""}
        files, next_page = result.get("files"), result.get("next", "")
        if not isinstance(files, list) or len(files) > 10000:
            raise ClientError("invalid native result index")
        for item in files:
            if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                    or not _SAFE_FILE.fullmatch(item["name"]) or type(item.get("bytes")) is not int
                    or item["bytes"] < 0
                    or (item.get("path") is not None
                        and (not isinstance(item["path"], str)
                             or not _SAFE_ARTIFACT_PATH.fullmatch(item["path"])))
                    or (item.get("sha256") is not None
                        and (not isinstance(item["sha256"], str)
                             or not _SHA.fullmatch(item["sha256"])))):
                raise ClientError("invalid native result index")
        if (not isinstance(next_page, str) or len(next_page) > 4096 or "://" in next_page
                or any(ord(c) < 32 or ord(c) > 126 for c in next_page)):
            raise ClientError("invalid native result cursor")
        return {"files": [{key: item[key] for key in ("name", "path", "bytes", "sha256") if key in item}
                          for item in files], "next": next_page}

    def download_artifact(self, job_id, name, destination, *, sha256=None, expected_bytes=None):
        """Download one output/artifact via a fresh 307 COS grant, preserving destination on failure.

        For API v2 output names (``motion.json``, ``motion.npz``, ``semantics.json``,
        ``receipt.json`` and their ``outputs/*`` aliases), queries
        ``/api/v2/jobs/{job_id}/outputs/*`` first with 404 fallback to legacy v1
        ``/api/v1/annotation-jobs/{job_id}/artifacts/{name}`` and
        ``/uploads/{id}/results/{name}``. Optional index metadata must match the
        grant. No key, cookie, custom Web CA, or headers cross origins.
        """
        if not isinstance(name, str) or not _SAFE_ARTIFACT_PATH.fullmatch(name):
            raise ClientError("invalid native artifact name")
        if sha256 is not None and (not isinstance(sha256, str) or not _SHA.fullmatch(sha256)):
            raise ClientError("invalid expected artifact SHA256")
        if expected_bytes is not None and (type(expected_bytes) is not int or expected_bytes < 0):
            raise ClientError("invalid expected artifact byte count")
        v2_suffix = _V2_OUTPUT_ENDPOINTS.get(name)
        if v2_suffix is not None:
            try:
                self._download(
                    v2_job_path(job_id) + v2_suffix,
                    destination,
                    expected_sha=sha256,
                    expected_bytes=expected_bytes,
                    allow_v2_redirect=True,
                )
                return
            except ClientError as exc:
                if exc.status != 404:
                    raise
        try:
            self._download(job_path(job_id) + "/artifacts/" + name, destination,
                           native=True, expected_sha=sha256, expected_bytes=expected_bytes)
        except ClientError as exc:
            if exc.status != 404:
                raise
            self._download(upload_path(job_id) + "/results/" + name, destination,
                           native=True, expected_sha=sha256, expected_bytes=expected_bytes)

    def request_render(self, job_id):
        """Deprecated: server-side rendering is retired; use browser preview or local ``anneal render``."""
        return self._json(job_path(job_id) + "/render", "POST", expected=(200, 202))

    def download_rendered(self, job_id, destination="annotation.mp4", render_identity=None):
        """Deprecated: server-side rendering is retired; use browser preview or local ``anneal render``."""
        path = job_path(job_id) + "/rendered"
        if render_identity is not None:
            if not isinstance(render_identity, str) or not _SHA.fullmatch(render_identity):
                raise ValueError("render_identity must be 64 lowercase hex characters")
            path += "?render_identity=" + render_identity
        self._download(
            path,
            destination,
            pending_message="Server rendering is pending; server-side rendering is retired (use local `anneal render`).",
        )

    def _download(
        self,
        path,
        destination,
        native=False,
        expected_sha=None,
        expected_bytes=None,
        pending_message=None,
        allow_v2_redirect=False,
    ):
        def attempt():
            conn = self._connect()
            storage = None
            try:
                headers(conn, "GET", path, self.api_key)
                response = conn.getresponse()
                if response.status == 202 and pending_message:
                    raise ClientError(pending_message)
                sha, size = expected_sha, expected_bytes
                if response.status == 307 or (
                    allow_v2_redirect and response.status in (302, 303, 307, 308)
                ):
                    location = response.getheader("Location")
                    grant_sha = response.getheader("X-Content-Sha256")
                    grant_size = response.getheader("X-Content-Bytes")
                    if grant_sha is not None or grant_size is not None or not allow_v2_redirect:
                        if grant_sha is None or not _SHA.fullmatch(grant_sha):
                            raise ClientError("native download grant is missing a valid SHA256")
                        if (grant_size is None or not grant_size.isascii() or not grant_size.isdigit()
                                or len(grant_size) > 20):
                            raise ClientError("native download grant is missing a valid byte count")
                        grant_size = int(grant_size)
                        if (sha is not None and sha != grant_sha) or (size is not None and size != grant_size):
                            raise ClientError("native result grant does not match the expected artifact")
                        sha, size = grant_sha, grant_size
                        storage, target = cos_connect(location, "GET")
                    else:
                        if not location:
                            raise ClientError(
                                "download redirect is missing Location header",
                                status=response.status,
                            )
                        storage, target = _open_v2_redirect_connection(location)
                    headers(storage, "GET", target, None)
                    response = storage.getresponse()
                    if response.status != 200:
                        cls = RetryableError if response.status == 429 or 500 <= response.status <= 599 else ClientError
                        raise cls("COS GET failed with HTTP {} (redirects are not followed)".format(response.status))
                else:
                    check_response(response, 200)
                    if native:
                        raise ClientError("native artifact endpoint did not return the required 307 grant")
                write_download(response, destination, size, sha)
            finally:
                conn.close()
                if storage is not None:
                    storage.close()
        with_retries(attempt)
        print("Downloaded {}".format(destination))


def _extract_effective_intrinsics(intrinsics, params):
    """Resolve mono intrinsics from explicit ``intrinsics`` or ``params['input_intrinsics']``."""
    if intrinsics is not None:
        return intrinsics
    if params is None:
        return None
    if isinstance(params, Mapping):
        return params.get("input_intrinsics")
    if isinstance(params, (str, os.PathLike)):
        try:
            with open(params, "rb") as source:
                raw = source.read(1024 * 1024 + 1)
            if len(raw) <= 1024 * 1024:
                doc = json.loads(raw.decode("utf-8"))
                if isinstance(doc, dict):
                    return doc.get("input_intrinsics")
        except (OSError, UnicodeError, ValueError, RecursionError):
            return None
    return None


def load_intrinsics(intrinsics):
    """Parse mono camera intrinsics from a JSON path or mapping into input_intrinsics.

    Accepts either direct pinhole fields ``{fx, fy, cx, cy, image_size}`` or a
    3x3 matrix ``{K|source_K, image_size|image_size_wh|source_size_wh}``.
    """
    if isinstance(intrinsics, (str, os.PathLike)):
        with open(intrinsics, "rb") as source:
            raw = source.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ClientError("intrinsics JSON exceeds 1 MiB")
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError, RecursionError):
            raise ClientError("intrinsics must contain a valid UTF-8 JSON object") from None
    elif isinstance(intrinsics, Mapping):
        document = dict(intrinsics)
    else:
        raise ClientError("intrinsics must be a JSON file path or dict")
    if not isinstance(document, dict):
        raise ClientError("intrinsics must be a JSON object")
    if "model" in document and document["model"] != "pinhole":
        raise ClientError("intrinsics model must be 'pinhole'")

    size = None
    for key in ("image_size", "source_size_wh", "image_size_wh"):
        if key in document:
            size = document[key]
            break
    if (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)):
        raise ClientError("intrinsics image_size (or source_size_wh) must be two positive integers [width, height]")
    width, height = size

    matrix = document.get("K") if "K" in document else document.get("source_K")
    if matrix is not None:
        if (not isinstance(matrix, list) or len(matrix) != 3
                or any(not isinstance(row, list) or len(row) != 3 for row in matrix)):
            raise ClientError("intrinsics K/source_K must be a 3x3 matrix")
        for r in range(3):
            for c in range(3):
                val = matrix[r][c]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ClientError("intrinsics K/source_K values must be finite numbers")
        if (not math.isclose(matrix[0][1], 0.0, abs_tol=1e-9)
                or not math.isclose(matrix[1][0], 0.0, abs_tol=1e-9)
                or not math.isclose(matrix[2][0], 0.0, abs_tol=1e-9)
                or not math.isclose(matrix[2][1], 0.0, abs_tol=1e-9)
                or not math.isclose(matrix[2][2], 1.0, abs_tol=1e-9)):
            raise ClientError("intrinsics K/source_K must be a zero-skew pinhole matrix")
        fx, fy, cx, cy = float(matrix[0][0]), float(matrix[1][1]), float(matrix[0][2]), float(matrix[1][2])
    else:
        values = {}
        for field in ("fx", "fy", "cx", "cy"):
            val = document.get(field)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ClientError("intrinsics must supply finite numeric fx, fy, cx, cy (or 3x3 K/source_K)")
            values[field] = float(val)
        fx, fy, cx, cy = values["fx"], values["fy"], values["cx"], values["cy"]
    if fx <= 0 or fy <= 0:
        raise ClientError("intrinsics focal lengths fx and fy must be positive")
    if not (0 < cx < width and 0 < cy < height):
        raise ClientError("intrinsics principal point (cx, cy) must lie strictly inside image_size")
    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "model": "pinhole",
        "image_size": [width, height],
    }


def load_params(params, input_mode="stereo"):
    """Preserve file bytes while applying the native profile's pure invariants."""
    if input_mode not in ("stereo", "mono"):
        raise ClientError("input_mode must be stereo or mono")
    if params is None:
        return json.dumps({"input_mode": input_mode, "seed": _NATIVE_SEED}, separators=(",", ":"))
    if isinstance(params, (str, os.PathLike)):
        with open(params, "rb") as source:
            raw = source.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ClientError("params JSON exceeds 1 MiB")
        try:
            text = raw.decode("utf-8")
        except UnicodeError:
            raise ClientError("params must contain a finite UTF-8 JSON object") from None
    else:
        try:
            text = json.dumps(params, allow_nan=False, separators=(",", ":"))
        except (ValueError, TypeError):
            raise ClientError("params must contain a finite JSON object") from None
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result
    try:
        document = json.loads(text, object_pairs_hook=unique)
        if not isinstance(document, dict):
            raise ValueError()
        json.dumps(document, allow_nan=False)
    except (ValueError, RecursionError):
        raise ClientError("params must contain a finite JSON object without duplicate fields") from None
    if len(text.encode("utf-8")) > 1024 * 1024:
        raise ClientError("params JSON exceeds 1 MiB")
    if "seed" in document and (type(document["seed"]) is not int or document["seed"] != _NATIVE_SEED):
        raise ClientError("params seed must match the fixed E2E profile (951267612)")
    if ((input_mode == "mono" and "input_mode" not in document) or
            any(name in document and document[name] != input_mode for name in ("input_mode", "mode"))):
        raise ClientError("params input_mode must be " + input_mode)
    if set(document) & _FORBIDDEN_PARAMS:
        raise ClientError("params numerical/prompt overrides are forbidden by the E2E profile")
    return text


def parse_key(idempotency_key):
    """Normalize an optional idempotency UUID (also used as the upload ID)."""
    return str(uuid.UUID(idempotency_key)) if idempotency_key else None


def job_path(job_id):
    return "/api/v1/annotation-jobs/" + str(uuid.UUID(job_id))


def v2_job_path(job_id):
    return "/api/v2/jobs/" + str(uuid.UUID(job_id))


def _is_v2_job_status(data):
    return isinstance(data, dict) and (
        data.get("schema") == "anneal.job.v2"
        or (isinstance(data.get("progress"), dict) and isinstance(data.get("billing"), dict))
    )


def v2_job_ready(data):
    """Return True when an API v2 job status is succeeded, completed, settled, and outputs-ready."""
    return _is_v2_job_status(data) and is_v2_job_ready(data)


def _v2_outputs_to_files(data):
    outputs = data.get("outputs")
    if outputs is None:
        return []
    if not isinstance(outputs, dict):
        raise ClientError("invalid v2 job outputs")
    files = []
    for key, name, rel_path in (
        ("motion_url", "motion.json", "outputs/motion"),
        ("semantics_url", "semantics.json", "outputs/semantics"),
        ("receipt_url", "receipt.json", "outputs/receipt"),
    ):
        url = outputs.get(key)
        if url is None:
            continue
        if not isinstance(url, str) or not url:
            raise ClientError("invalid v2 job outputs")
        files.append({"name": name, "path": rel_path})
    return files


def _open_v2_redirect_connection(location):
    return redirect_connect(_validate_redirect_url(location))


def upload_path(upload_id):
    value = parse_key(upload_id)
    if not value:
        raise ClientError("upload UUID is required")
    return "/uploads/" + value


def stages_ready(data):
    stages = data.get("stages")
    if stages is not None:
        if not isinstance(stages, dict):
            raise ClientError("invalid E2E stages in job status")
        return all(stages.get(name) == "succeeded" for name in ("ar", "dm"))
    joint = data.get("joint")
    if isinstance(joint, dict):
        return joint.get("dm_status") == "succeeded" and joint.get("ar_state") == "succeeded"
    # Historical jobs retain the original succeeded/result_available contract.
    return True


def write_download(response, destination, expected_bytes=None, expected_sha=None):
    declared = response.getheader("Content-Length")
    if declared is not None:
        if not declared.isascii() or not declared.isdigit() or len(declared) > 20:
            raise ClientError("download has an invalid Content-Length")
        declared = int(declared)
        if expected_bytes is not None and declared != expected_bytes:
            raise ClientError("download Content-Length does not match the artifact grant")
        expected_bytes = declared
    fd, temporary = tempfile.mkstemp(prefix=".ego-anno-", dir=os.path.dirname(os.path.abspath(destination)))
    sha, total = hashlib.sha256(), 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if expected_bytes is not None and total > expected_bytes:
                    raise ClientError("download exceeded its declared byte count")
                out.write(chunk)
                sha.update(chunk)
        if expected_bytes is not None and total != expected_bytes:
            raise http.client.IncompleteRead(b"", expected_bytes - total)
        if expected_sha is not None and sha.hexdigest() != expected_sha:
            raise ClientError("download SHA256 does not match the expected artifact")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)



# Canonical Anneal aliases (D0 package rename; EgoAnnoClient kept for backward compatibility).
AnnealClient = EgoAnnoClient
Client = EgoAnnoClient
