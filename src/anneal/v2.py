"""Stdlib-only client for Anneal Public API v2 (frozen RFC v3 contract)."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import mimetypes
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .transport import (
    SERVICE_URL,
    ClientError,
    RetryableError,
    check_response,
    connect,
    headers,
)

TERMINAL_V2_STATUSES = frozenset({"succeeded", "failed", "canceled"})
_REDIRECT_STATUSES = frozenset({302, 303, 307, 308})
_MAX_DOWNLOAD_REDIRECTS = 2
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _validate_redirect_url(location: str) -> urllib.parse.SplitResult:
    """Validate a download redirect target: HTTPS (or loopback HTTP for tests), no credentials."""
    if not isinstance(location, str) or not location or any(
        ord(c) < 33 or ord(c) > 126 for c in location
    ):
        raise ClientError("Refusing invalid redirect Location while downloading output")
    try:
        parsed = urllib.parse.urlsplit(location)
        port = parsed.port
    except ValueError:
        raise ClientError("Refusing invalid redirect Location while downloading output") from None
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if parsed.username is not None or parsed.password is not None:
        raise ClientError("Refusing redirect URL containing embedded credentials")
    if not host or not parsed.path.startswith("/"):
        raise ClientError("Refusing malformed redirect URL while downloading output")
    if port is not None and port <= 0:
        raise ClientError("Refusing malformed redirect URL port while downloading output")
    if scheme == "https":
        return parsed
    if scheme == "http" and host in _LOOPBACK_HOSTS:
        return parsed
    raise ClientError("Refusing non-HTTPS redirect URL while downloading output")


def _guess_content_type(path: Path, role: str) -> str:
    if role == "calibration":
        return "application/json"
    if role == "imu":
        return "application/json" if path.suffix.lower() == ".json" else "application/octet-stream"
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "video/mp4"


def _parse_json_body(raw: bytes, *, context: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ClientError(f"{context}: invalid JSON response ({exc})") from None


def is_v2_job_ready(job: Any) -> bool:
    """Return True when a v2 job status is succeeded, completed, settled, and outputs-ready."""
    if not isinstance(job, dict) or job.get("status") != "succeeded":
        return False
    progress = job.get("progress")
    if progress is not None:
        if not isinstance(progress, dict) or progress.get("stage") != "completed":
            return False
    billing = job.get("billing")
    if billing is not None:
        if not isinstance(billing, dict) or billing.get("status") not in ("settled", "demo_free"):
            return False
    outputs = job.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, dict):
            return False
        if not (
            isinstance(outputs.get("motion_url"), str)
            and outputs["motion_url"]
            and isinstance(outputs.get("semantics_url"), str)
            and outputs["semantics_url"]
            and isinstance(outputs.get("receipt_url"), str)
            and outputs["receipt_url"]
        ):
            return False
    return True


class V2Client:
    """Contract-first client for ``/api/v2/*`` endpoints."""

    def __init__(
        self,
        api_key: str,
        *,
        url: str = SERVICE_URL,
        ca: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ClientError("timeout must be a positive finite number")
        self.api_key = api_key
        self.url = url.rstrip("/")
        self.ca = ca
        self.timeout = float(timeout)

    def _open_connection(self, origin: str, *, use_custom_ca: bool = True) -> http.client.HTTPConnection:
        parsed = urllib.parse.urlsplit(origin)
        if parsed.scheme.lower() == "http" and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS:
            conn = http.client.HTTPConnection(
                parsed.hostname or "127.0.0.1",
                parsed.port or 80,
                timeout=self.timeout,
            )
            conn.connect()
            return conn
        return connect(
            origin,
            ca_file=self.ca if use_custom_ca else None,
            timeout=self.timeout,
        )

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        expected: tuple[int, ...] = (200,),
        authenticated: bool = True,
        target_url: str | None = None,
        use_custom_ca: bool = True,
    ) -> tuple[int, bytes, dict[str, str]]:
        origin = self.url
        req_path = path
        if target_url is not None:
            parsed = urllib.parse.urlsplit(target_url)
            if parsed.scheme and parsed.netloc:
                origin = f"{parsed.scheme}://{parsed.netloc}"
                req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            else:
                req_path = target_url
        conn = self._open_connection(origin, use_custom_ca=use_custom_ca)
        try:
            req_headers: dict[str, str] = {}
            if content_type is not None:
                req_headers["Content-Type"] = content_type
            if body is not None:
                req_headers["Content-Length"] = str(len(body))
            if extra_headers:
                req_headers.update(extra_headers)
            headers(
                conn,
                method,
                req_path,
                self.api_key if authenticated else None,
                extra=req_headers,
            )
            if body is not None:
                conn.send(body)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status == 429:
                raw = resp.read()
                retry_after = resp_headers.get("retry-after", "5")
                raise RetryableError(
                    f"HTTP 429 rate limited (Retry-After: {retry_after}s): {raw.decode('utf-8', 'replace')[:300]}",
                    status=429,
                    code="rate_limited",
                )
            if resp.status not in expected:
                check_response(resp, expected[0])
            raw = resp.read()
            return resp.status, raw, resp_headers
        finally:
            conn.close()

    def _download_with_redirect(self, path: str, *, context: str) -> bytes:
        """GET a V2 output path, following up to 2 object-storage redirects without Authorization."""
        status, raw, resp_headers = self._request_raw(
            "GET",
            path,
            expected=(200, 302, 303, 307, 308),
            authenticated=True,
            use_custom_ca=True,
        )
        redirects = 0
        while status in _REDIRECT_STATUSES:
            redirects += 1
            if redirects > _MAX_DOWNLOAD_REDIRECTS:
                raise ClientError(f"{context}: exceeded maximum redirect count ({_MAX_DOWNLOAD_REDIRECTS})")
            location = resp_headers.get("location")
            if not location:
                raise ClientError(f"{context}: HTTP {status} redirect missing Location header", status=status)
            _validate_redirect_url(location)
            status, raw, resp_headers = self._request_raw(
                "GET",
                location,
                expected=(200, 302, 303, 307, 308),
                authenticated=False,
                target_url=location,
                use_custom_ca=False,
            )
        return raw

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        expected: tuple[int, ...] = (200,),
        authenticated: bool = True,
    ) -> Any:
        body = (
            json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if payload is not None
            else None
        )
        _, raw, _ = self._request_raw(
            method,
            path,
            body=body,
            content_type="application/json" if body is not None else None,
            extra_headers=extra_headers,
            expected=expected,
            authenticated=authenticated,
        )
        return _parse_json_body(raw, context=f"{method} {path}")

    def capabilities(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/v2/capabilities", authenticated=False)

    def create_upload(
        self,
        camera_mode: str,
        files: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/api/v2/uploads",
            payload={"camera_mode": camera_mode, "files": files},
            expected=(201,),
        )

    def upload_file(
        self,
        put_url: str,
        data: bytes,
        *,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        parsed_target = urllib.parse.urlsplit(put_url)
        parsed_origin = urllib.parse.urlsplit(self.url)
        same_origin = (
            not parsed_target.netloc
            or parsed_target.netloc.lower() == parsed_origin.netloc.lower()
        )
        _, raw, _ = self._request_raw(
            "PUT",
            put_url,
            body=data,
            content_type=content_type,
            extra_headers=extra_headers,
            expected=(200, 201, 204),
            authenticated=same_origin,
            target_url=put_url,
            use_custom_ca=same_origin,
        )
        if not raw:
            return {"status": "uploaded", "size_bytes": len(data)}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {"status": "uploaded", "size_bytes": len(data)}

    def complete_upload(
        self,
        upload_id: str,
        *,
        etags: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload = {"etags": etags} if etags else {}
        return self._request_json(
            "POST",
            f"/api/v2/uploads/{upload_id}/complete",
            payload=payload,
            expected=(200,),
        )

    def create_job(
        self,
        upload_id: str,
        *,
        include_world_joints: bool = False,
        metadata: dict[str, Any] | None = None,
        webhook_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "upload_id": upload_id,
            "outputs": {"include_world_joints": bool(include_world_joints)},
        }
        if metadata is not None:
            payload["metadata"] = metadata
        if webhook_id is not None:
            payload["webhook_id"] = webhook_id
        extra = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request_json(
            "POST",
            "/api/v2/jobs",
            payload=payload,
            extra_headers=extra,
            expected=(202, 200),
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/api/v2/jobs/{job_id}", expected=(200,))

    def list_jobs(
        self,
        *,
        limit: int = 20,
        cursor: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"limit": str(limit)}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        qs = urllib.parse.urlencode(params)
        return self._request_json("GET", f"/api/v2/jobs?{qs}", expected=(200,))

    def batch_status(self, job_ids: list[str]) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/api/v2/jobs/batch-status",
            payload={"job_ids": list(job_ids)},
            expected=(200,),
        )

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("POST", f"/api/v2/jobs/{job_id}/cancel", expected=(200,))

    def wait_job(
        self,
        job_id: str,
        *,
        interval: float = 5.0,
        timeout: float = 3600.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            job = self.get_job(job_id)
            status = job.get("status")
            if status in ("failed", "canceled"):
                return job
            if is_v2_job_ready(job):
                return job
            if time.monotonic() >= deadline:
                raise ClientError(f"Timed out waiting for job {job_id} (last status: {status})")
            time.sleep(max(0.2, interval))

    def download_motion(
        self,
        job_id: str,
        *,
        output_format: str = "json",
        include_world_joints: bool | None = None,
    ) -> dict[str, Any] | bytes:
        params: dict[str, str] = {"format": output_format}
        if include_world_joints is not None:
            params["include_world_joints"] = "true" if include_world_joints else "false"
        qs = urllib.parse.urlencode(params)
        raw = self._download_with_redirect(
            f"/api/v2/jobs/{job_id}/outputs/motion?{qs}",
            context="download_motion",
        )
        if output_format == "npz":
            return raw
        return _parse_json_body(raw, context="download_motion")

    def download_semantics(self, job_id: str) -> dict[str, Any]:
        raw = self._download_with_redirect(
            f"/api/v2/jobs/{job_id}/outputs/semantics",
            context="download_semantics",
        )
        return _parse_json_body(raw, context="download_semantics")

    def download_receipt(self, job_id: str) -> dict[str, Any]:
        raw = self._download_with_redirect(
            f"/api/v2/jobs/{job_id}/outputs/receipt",
            context="download_receipt",
        )
        return _parse_json_body(raw, context="download_receipt")

    def create_batch(
        self,
        items: list[dict[str, Any]],
        *,
        metadata: dict[str, Any] | None = None,
        webhook_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"items": items}
        if metadata is not None:
            payload["metadata"] = metadata
        if webhook_id is not None:
            payload["webhook_id"] = webhook_id
        return self._request_json("POST", "/api/v2/batches", payload=payload, expected=(202, 200))

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/api/v2/batches/{batch_id}", expected=(200,))

    def create_webhook(self, url: str, events: list[str]) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/api/v2/webhooks",
            payload={"url": url, "events": events},
            expected=(201,),
        )

    def list_webhooks(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/v2/webhooks", expected=(200,))

    def delete_webhook(self, webhook_id: str) -> None:
        self._request_raw("DELETE", f"/api/v2/webhooks/{webhook_id}", expected=(204,))

    def submit(
        self,
        video_path: str | Path,
        *,
        right_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        imu_path: str | Path | None = None,
        include_world_joints: bool = False,
        metadata: dict[str, Any] | None = None,
        webhook_id: str | None = None,
        idempotency_key: str | None = None,
        wait: bool = False,
        poll_interval: float = 5.0,
    ) -> dict[str, Any]:
        """High-level v2 submit: upload source file(s), finalize lease, create job, optionally wait."""
        left_p = Path(video_path)
        camera_mode = "stereo" if right_path is not None else "monocular"
        # Optional local rotation fast-fail when calibration/stereo/IMU is attached and ffprobe is on PATH.
        has_calibration = calibration_path is not None or camera_mode == "stereo"
        has_imu = imu_path is not None
        if has_calibration or has_imu:
            from .media import (
                MediaNormalizationError,
                find_ffmpeg_tools,
                probe_stream,
                validate_video_rotation_policy,
            )

            _, ffprobe_bin = find_ffmpeg_tools()
            if ffprobe_bin is not None:
                try:
                    left_info = probe_stream(left_p, ffprobe_bin)
                    right_info = (
                        probe_stream(Path(right_path), ffprobe_bin)
                        if right_path is not None
                        else None
                    )
                except MediaNormalizationError:
                    left_info = None
                    right_info = None
                if left_info is not None:
                    validate_video_rotation_policy(
                        left_info.rotation,
                        right_rotation=(right_info.rotation if right_info is not None else None),
                        has_calibration=has_calibration,
                        has_imu=has_imu,
                    )
        file_entries: list[tuple[str, Path, bytes, str]] = []
        role_paths: list[tuple[str, Path | None]] = [
            ("video_left", left_p),
            ("video_right", Path(right_path) if right_path is not None else None),
            ("calibration", Path(calibration_path) if calibration_path is not None else None),
            ("imu", Path(imu_path) if imu_path is not None else None),
        ]
        specs: list[dict[str, Any]] = []
        for role, path_obj in role_paths:
            if path_obj is None:
                continue
            if role == "calibration" and camera_mode == "monocular":
                from .client import load_intrinsics

                normalized_intr = load_intrinsics(path_obj)
                data = json.dumps(
                    normalized_intr, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
            else:
                data = path_obj.read_bytes()
            ctype = _guess_content_type(path_obj, role)
            file_entries.append((role, path_obj, data, ctype))
            specs.append(
                {
                    "role": role,
                    "filename": path_obj.name,
                    "content_type": ctype,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )

        lease = self.create_upload(camera_mode, specs)
        targets_by_role = {t["role"]: t for t in lease["targets"]}
        for role, _, data, ctype in file_entries:
            target = targets_by_role[role]
            self.upload_file(
                target["url"],
                data,
                content_type=ctype,
                extra_headers=target.get("headers"),
            )
        self.complete_upload(lease["upload_id"])
        job = self.create_job(
            lease["upload_id"],
            include_world_joints=include_world_joints,
            metadata=metadata,
            webhook_id=webhook_id,
            idempotency_key=idempotency_key,
        )
        if wait:
            return self.wait_job(job["job_id"], interval=poll_interval)
        return job
