"""Account-credit E2E annotation: Web admission, direct COS bytes, Web results."""
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import tempfile
import time
from urllib.parse import quote, urlsplit
import uuid

from .media import normalize_for_submit
from .transport import (
    CHUNK_SIZE, SERVICE_URL, ClientError, Multipart, RetryableError,
    check_response, connect, cos_connect, cos_put, headers, lease_response,
    read_json, service_address, with_retries,
)

_NATIVE_SEED = 951267612
_SAFE_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")
_SAFE_ARTIFACT_PATH = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,126}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,126})?"
)
_SHA = re.compile(r"[a-f0-9]{64}")
_FORBIDDEN_PARAMS = {"scheduler", "steps", "num_inference_steps", "guidance",
                     "guidance_scale", "flow_shift", "readout", "prompt"}


class EgoAnnoClient:
    """One service for every active account/WebKey with annotation credits.

    The E2E input is mono or synchronized stereo, 31..241 real frames at
    15 fps. The server validates actual media and charges one AR+DM job. No
    FFmpeg, model package, private key directory or video dependency is needed
    to submit; inputs are never resampled, paired artificially, or truncated.
    """
    def __init__(self, api_key=None, service_url=SERVICE_URL, ca_file=None):
        self.api_key = api_key if api_key is not None else os.environ.get("EGO_ANNO_API_KEY", "")
        if not isinstance(self.api_key, str) or not self.api_key:
            raise ClientError("API key is required (set EGO_ANNO_API_KEY or pass api_key)")
        if any(ord(char) < 33 or ord(char) > 126 for char in self.api_key):
            raise ClientError("API key contains an invalid character")
        service_address(service_url)
        self.service_url = service_url.rstrip("/")
        self.ca_file = ca_file
        self.last_submission = None

    def _connect(self):
        return connect(self.service_url, self.ca_file)

    def submit_mono(self, video, idempotency_key=None, wait=False, camera=None, *,
                    params=None, intrinsics=None, duration_seconds=None, task_id=None,
                    normalize_fps=True, save_normalized_dir=None):
        """Submit a single view; optional intrinsics or params supplies input_intrinsics."""
        return self.submit_e2e(input_mode="mono", left=video, camera=camera, params=params,
                               intrinsics=intrinsics, idempotency_key=idempotency_key, wait=wait,
                               duration_seconds=duration_seconds, task_id=task_id,
                               normalize_fps=normalize_fps, save_normalized_dir=save_normalized_dir)

    def submit_e2e(self, video=None, prompt=None, camera=None, idempotency_key=None,
                   wait=False, save_inputs=None, imu=None, *, left=None, right=None,
                   calibration=None, params=None, intrinsics=None, duration_seconds=None,
                   task_id=None, input_mode="stereo", normalize_fps=True,
                   save_normalized_dir=None):
        """Submit one combined AR+DM E2E job; return its Web annotation UUID.

        ``params`` is an optional JSON file path or mapping; file bytes are
        preserved. For mono submissions, ``intrinsics`` may be supplied instead
        of hand-writing ``params`` (accepting ``{fx,fy,cx,cy,image_size}`` or
        ``{K/source_K, image_size/source_size_wh}``). Native numerical settings
        cannot be overridden. Optional ``duration_seconds`` is quote metadata,
        never billing authority. When ``normalize_fps`` is True (default), inputs
        already on the exact 15 fps CFR grid upload byte-identically without
        re-encoding, while 5..120 fps / VFR inputs are normalized to 15 fps CFR
        via system ffmpeg/ffprobe (falling back gracefully when absent). Reuse
        ``idempotency_key`` and identical inputs/options after an interruption,
        including a finalize timeout; never invent a new key.
        """
        if input_mode not in ("stereo", "mono"):
            raise ClientError("input_mode must be stereo or mono")
        if any(value is not None for value in (video, prompt, camera, imu, save_inputs)):
            raise ClientError("legacy video/prompt/camera/IMU/save_inputs options are not supported; use left and params")
        if left is None or (input_mode == "stereo" and (right is None or calibration is None)):
            raise ClientError("mono requires left; stereo requires left, right and calibration")
        if not normalize_fps and save_normalized_dir is not None:
            raise ClientError("save_normalized_dir cannot be combined with normalize_fps=False")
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
        params_json = load_params(params, input_mode)
        with contextlib.ExitStack() as stack:
            if normalize_fps:
                normalized = stack.enter_context(
                    normalize_for_submit(
                        left,
                        right if input_mode == "stereo" else None,
                        input_mode=input_mode,
                        save_dir=save_normalized_dir,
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

    def submit_stereo(self, left, right, calibration, method=None, idempotency_key=None,
                      wait=False, *, params=None, duration_seconds=None, task_id=None,
                      normalize_fps=True, save_normalized_dir=None):
        """Compatibility convenience name; always uses the same E2E AR+DM path."""
        if method is not None:
            raise ClientError("method overrides are not supported; the E2E scientific profile is server-owned")
        return self.submit_e2e(left=left, right=right, calibration=calibration,
                               idempotency_key=idempotency_key, wait=wait, params=params,
                               duration_seconds=duration_seconds, task_id=task_id,
                               normalize_fps=normalize_fps, save_normalized_dir=save_normalized_dir)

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
        """Return the real Web status, including AR/DM stages, without synthesis."""
        return self._json(job_path(job_id))

    def wait(self, job_id, interval=10):
        """Wait for the combined job/result, not DM-only or rendering readiness."""
        if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
            raise ClientError("poll interval must be finite and positive")
        while True:
            data = self.status(job_id)
            print(json.dumps(data), flush=True)
            state = data.get("status")
            if state in ("failed", "uncertain", "cancelled"):
                raise ClientError("job ended with status={} failure_code={}".format(state, data.get("failure_code")))
            if state == "succeeded" and data.get("result_available") is True:
                if stages_ready(data):
                    return data
            # UNKNOWN or an unfamiliar pending state is still this same job;
            # no submission or render fallback is ever invoked by polling.
            time.sleep(interval)

    def download(self, job_id, destination="annotation.json"):
        """Atomically download the existing Web annotation result document."""
        self._download(job_path(job_id) + "/result", destination)

    def download_all(self, job_id, directory):
        """Download e2e-receipt.json and all available AR/DM artifacts into ``directory``."""
        os.makedirs(directory, exist_ok=True)
        downloaded = {}
        receipt_dest = os.path.join(directory, "e2e-receipt.json")
        self.download(job_id, receipt_dest)
        downloaded["e2e-receipt.json"] = receipt_dest
        listing = self.results(job_id)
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
        """List real native artifacts for ``job_id`` (with legacy ``upload_id`` fallback)."""
        if not isinstance(after, str) or len(after) > 4096:
            raise ClientError("invalid result-page cursor")
        if after:
            path = upload_path(job_id) + "/results?after=" + quote(after, safe="")
            result = self._json(path)
        else:
            try:
                result = self._json(job_path(job_id) + "/artifacts")
            except ClientError as exc:
                if exc.status != 404:
                    raise
                result = self._json(upload_path(job_id) + "/results")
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
        """Download one native result via a fresh 307 COS grant, verify bytes/SHA.

        Accepts ``job_id`` (calling ``/api/v1/annotation-jobs/{job_id}/artifacts/{name}``)
        and falls back gracefully to legacy ``/uploads/{id}/results/{name}`` on 404.
        Accepts both flat aliases (``dm-native-result.json``, ``ar-wgo.json``) and
        receipt paths (``dm/native-result.json``, ``ar/wgo.json``).
        Optional index metadata must match the grant. SHA256 is mandatory on
        this direct-storage path; a missing/mismatched hash preserves the old
        destination. No key, cookie, custom Web CA, or headers cross origins.
        """
        if not isinstance(name, str) or not _SAFE_ARTIFACT_PATH.fullmatch(name):
            raise ClientError("invalid native artifact name")
        if sha256 is not None and (not isinstance(sha256, str) or not _SHA.fullmatch(sha256)):
            raise ClientError("invalid expected artifact SHA256")
        if expected_bytes is not None and (type(expected_bytes) is not int or expected_bytes < 0):
            raise ClientError("invalid expected artifact byte count")
        try:
            self._download(job_path(job_id) + "/artifacts/" + name, destination,
                           native=True, expected_sha=sha256, expected_bytes=expected_bytes)
        except ClientError as exc:
            if exc.status != 404:
                raise
            self._download(upload_path(job_id) + "/results/" + name, destination,
                           native=True, expected_sha=sha256, expected_bytes=expected_bytes)

    def request_render(self, job_id):
        """Request real rendering of an existing result; never annotation."""
        return self._json(job_path(job_id) + "/render", "POST", expected=(200, 202))

    def download_rendered(self, job_id, destination="annotation.mp4", render_identity=None):
        path = job_path(job_id) + "/rendered"
        if render_identity is not None:
            if not isinstance(render_identity, str) or not _SHA.fullmatch(render_identity):
                raise ValueError("render_identity must be 64 lowercase hex characters")
            path += "?render_identity=" + render_identity
        self._download(path, destination,
                       pending_message="Server rendering is pending; check status and retry download-rendered when ready.")

    def _download(self, path, destination, native=False, expected_sha=None, expected_bytes=None, pending_message=None):
        def attempt():
            conn = self._connect()
            storage = None
            try:
                headers(conn, "GET", path, self.api_key)
                response = conn.getresponse()
                if response.status == 202 and pending_message:
                    raise ClientError(pending_message)
                sha, size = expected_sha, expected_bytes
                if response.status == 307:
                    location = response.getheader("Location")
                    grant_sha = response.getheader("X-Content-Sha256")
                    grant_size = response.getheader("X-Content-Bytes")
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
    elif isinstance(intrinsics, dict):
        document = intrinsics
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
