"""Verified HTTPS, bounded multipart snapshots, and credential-free COS transport."""
import base64
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile
import time
from urllib.parse import parse_qs, urlsplit
import uuid

SERVICE_URL = "https://anneal.dex-gem.com"
CHUNK_SIZE = 1024 * 1024
MAX_ATTEMPTS = 10
MAX_OBJECT_BYTES = 64 * 1024 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_HEAD_BYTES = 64 * 1024
_COS_HOST = re.compile(r"[a-z0-9-]+\.cos\.ap-beijing\.myqcloud\.com")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,127}")


class ClientError(Exception):
    def __init__(self, message, status=None, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


class PinError(ClientError):
    """Legacy exception name retained for import compatibility; TLS now uses CAs."""


class RetryableError(ClientError):
    pass


def service_address(url):
    try:
        parsed = urlsplit(url)
        valid = (parsed.scheme == "https" and parsed.hostname and not parsed.username
                 and not parsed.password and parsed.path in ("", "/")
                 and not parsed.query and not parsed.fragment
                 and not any(ord(c) < 33 or ord(c) > 126 for c in url))
        port = 443 if parsed.port is None else parsed.port
        valid = valid and port > 0
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise ClientError("service_url must be an HTTPS origin without credentials, path, or query")
    return parsed.hostname, port


def connect(service_url=SERVICE_URL, ca_file=None, timeout=120):
    """Verify hostname and chain before sending any key or request bytes.

    An explicit CA file applies only to the Web service, never to COS. There
    is deliberately no insecure-TLS, certificate-pin, or legacy-IP fallback.
    """
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ClientError("timeout must be a positive finite number")
    host, port = service_address(service_url)
    context = ssl.create_default_context(cafile=ca_file)
    conn = http.client.HTTPSConnection(host, port, context=context, timeout=timeout)
    try:
        conn.connect()
        return conn
    except BaseException:
        conn.close()
        raise


def headers(conn, method, path, key, extra=None):
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise ClientError("control request must use a same-origin path")
    conn.putrequest(method, path, skip_accept_encoding=True)
    if key is not None:
        conn.putheader("Authorization", "Bearer " + key)
    for name, value in (extra or {}).items():
        conn.putheader(name, str(value))
    conn.endheaders()


def read_json(response):
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ClientError("control response exceeds 1 MiB")
    try:
        result = json.loads(body)
    except (ValueError, UnicodeError, RecursionError):
        raise ClientError("control response is not a JSON object") from None
    if not isinstance(result, dict):
        raise ClientError("control response is not a JSON object")
    return result


def check_response(response, expected):
    if response.status == expected:
        return
    # Never reflect arbitrary upstream text (which can contain a key or signed
    # URL). The control plane's fixed public error codes are enough to act on.
    try:
        error = read_json(response).get("error")
        code = error.get("code") if isinstance(error, dict) else error
        if not isinstance(code, str) or not _CODE.fullmatch(code):
            code = "request_failed"
    except ClientError:
        code = "request_failed"
    # Disabled capability is a deployment decision, not transient congestion.
    render_disabled_codes = (
        "annotation_render_unavailable",
        "render_disabled",
        "server_rendering_disabled",
    )
    permanent_admission = response.status == 503 and code in (
        "annotation_disabled",
        "annotation_e2e_disabled",
        *render_disabled_codes,
    )
    retryable = response.status == 429 or 500 <= response.status <= 599
    cls = RetryableError if retryable and not permanent_admission else ClientError
    message = "HTTP {}: {}".format(response.status, code)
    if code in render_disabled_codes:
        message += " (server-side rendering is retired; use browser preview or local `anneal render`)"
    raise cls(message, response.status, code)


def with_retries(operation):
    for attempt in range(MAX_ATTEMPTS):
        try:
            return operation()
        except ssl.SSLError:
            raise ClientError("TLS certificate or handshake verification failed") from None
        except RetryableError as exc:
            message = str(exc)
        except (OSError, http.client.HTTPException):
            message = "network request interrupted"
        if attempt == MAX_ATTEMPTS - 1:
            raise ClientError("{} (retry limit reached; reuse the same idempotency key)".format(message)) from None
        delay = min(2 ** attempt, 60)
        print("{}; retrying in {}s".format(message, delay), file=sys.stderr)
        time.sleep(delay)


def filename_header(path):
    name = Path(path).name
    if not name or any(c in name for c in '\r\n"\\'):
        raise ClientError("unsupported characters in filename")
    return name


class Multipart:
    """Snapshot once to a private bounded temporary file; replay exact bytes.

    Only one chunk is read at a time. Hashes describe the actual complete MIME
    object, not filenames, path strings, or separately re-read source files.
    A caller-supplied deterministic boundary preserves cross-process retries.
    """
    def __init__(self, fields, files, boundary=None):
        self.boundary = boundary or ("ego-anno-" + uuid.uuid4().hex)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,70}", self.boundary):
            raise ClientError("invalid multipart boundary")
        self.length = 0
        self._body = tempfile.TemporaryFile(mode="w+b", prefix="ego-anno-upload-")
        md5 = hashlib.md5()
        sha = hashlib.sha256()

        def write(data):
            if self.length + len(data) > MAX_OBJECT_BYTES:
                raise ClientError("multipart upload exceeds the 64 MiB single-PUT limit")
            self._body.write(data)
            md5.update(data)
            sha.update(data)
            self.length += len(data)

        def head(name, filename=None, content_type=None):
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise ClientError("invalid multipart field name")
            disposition = 'Content-Disposition: form-data; name="{}"'.format(name)
            if filename is not None:
                disposition += '; filename="{}"'.format(filename)
            lines = ["--" + self.boundary, disposition]
            if content_type:
                if content_type not in ("application/json", "application/octet-stream", "video/mp4"):
                    raise ClientError("unsupported multipart content type")
                lines.append("Content-Type: " + content_type)
            return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")

        try:
            # Files use inert names, independent of the user's path or basename.
            # Enforce at most one `imu` part per package so the 32 MiB decompressed
            # IMU cap bounds the entire upload against multi-part zip amplification.
            imu_parts = 0
            for entry in files:
                if len(entry) == 4:
                    name, path, content_type, part_filename = entry
                    if not isinstance(part_filename, str) or not re.fullmatch(
                        r"[A-Za-z0-9._-]{1,64}", part_filename
                    ):
                        raise ClientError("invalid multipart part filename")
                else:
                    name, path, content_type = entry
                    part_filename = name + ".bin"
                if name == "imu":
                    imu_parts += 1
                    if imu_parts > 1:
                        raise ClientError("at most one imu part is allowed per multipart upload")
                with open(path, "rb") as handle:
                    before = os.fstat(handle.fileno())
                    if before.st_size > MAX_OBJECT_BYTES - self.length:
                        raise ClientError("multipart upload exceeds the 64 MiB single-PUT limit")
                    write(head(name, part_filename, content_type))
                    remaining = before.st_size
                    while remaining:
                        chunk = handle.read(min(CHUNK_SIZE, remaining))
                        if not chunk:
                            raise ClientError("input file changed while preparing upload")
                        write(chunk)
                        remaining -= len(chunk)
                    after = os.fstat(handle.fileno())
                    if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                            != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                        raise ClientError("input file changed while preparing upload")
                write(b"\r\n")
            for name, value in fields:
                write(head(name, content_type="application/json" if name == "params" else None))
                write(value.encode("utf-8"))
                write(b"\r\n")
            write(("--" + self.boundary + "--\r\n").encode("ascii"))
            self.md5 = base64.b64encode(md5.digest()).decode("ascii")
            self.sha256 = sha.hexdigest()
            self._body.flush()
        except BaseException:
            self.close()
            raise

    @property
    def content_headers(self):
        return {"Content-Type": "multipart/form-data; boundary=" + self.boundary,
                "Content-Length": str(self.length), "Content-MD5": self.md5}

    def close(self):
        self._body.close()

    def send(self, conn):
        self._body.seek(0)
        while True:
            chunk = self._body.read(CHUNK_SIZE)
            if not chunk:
                break
            conn.send(chunk)


def lease_response(conn):
    """Read the FIRST response head: never send even a byte on 100 Continue.

    HTTPResponse.begin() skips informational responses, so this one operation
    reads a bounded head directly from the already CA-verified connection.
    """
    reader = conn.sock.makefile("rb")
    try:
        line = reader.readline(MAX_HEAD_BYTES + 1)
        total = len(line)
        if not line:
            raise http.client.RemoteDisconnected("upload lease connection ended")
        if total > MAX_HEAD_BYTES:
            raise ClientError("upload lease response headers exceed 64 KiB")
        try:
            version, status, _ = line.decode("latin-1").rstrip("\r\n").split(" ", 2)
            if version not in ("HTTP/1.0", "HTTP/1.1") or len(status) != 3 or not status.isdigit():
                raise ValueError
        except ValueError:
            raise ClientError("invalid upload lease response") from None
        values = {}
        while True:
            line = reader.readline(MAX_HEAD_BYTES + 1)
            total += len(line)
            if total > MAX_HEAD_BYTES:
                raise ClientError("upload lease response headers exceed 64 KiB")
            if not line:
                raise http.client.RemoteDisconnected("upload lease connection ended")
            if line in (b"\r\n", b"\n"):
                break
            name, sep, value = line.decode("latin-1").partition(":")
            name, value = name.lower().strip(), value.strip()
            if not sep or not re.fullmatch(r"[a-z0-9-]+", name) or name in values:
                raise ClientError("invalid or duplicate upload lease header")
            values[name] = value
        status = int(status)
        if status != 307:
            if status == 100:
                raise ClientError("service sent 100 Continue; refusing to send the body to it")
            # The controller uses a fixed-length bounded JSON error body. Do
            # not wait for an EOF on a keep-alive socket or expose its text.
            length = values.get("content-length", "0")
            raw = b""
            if (length.isascii() and length.isdigit() and len(length) <= 7
                    and int(length) <= MAX_RESPONSE_BYTES):
                raw = reader.read(int(length))
            class ErrorResponse:
                def read(self, n):
                    return raw[:n]
            response = ErrorResponse()
            response.status = status
            check_response(response, 307)
        location = values.get("location")
        if not location:
            raise ClientError("307 upload lease is missing Location")
        return location, values.get("x-upload-id")
    finally:
        reader.close()


def cos_address(url, method):
    """Only public-CA COS Beijing grants with known signed headers may leave."""
    try:
        parsed = urlsplit(url)
        valid = (parsed.scheme == "https" and parsed.hostname
                 and _COS_HOST.fullmatch(parsed.hostname) and not parsed.username
                 and not parsed.password and parsed.port in (None, 443)
                 and not parsed.fragment and parsed.path.startswith("/")
                 and not any(ord(c) < 33 or ord(c) > 126 for c in url))
        query = parse_qs(parsed.query, keep_blank_values=True)
        signed = query.get("q-header-list", [])
        allowed = {"host"}
        if method == "PUT":
            allowed.update(name.lower() for name in ("Content-Type", "Content-Length", "Content-MD5"))
        if len(signed) > 1 or any(name not in allowed for value in signed for name in value.lower().split(";") if name):
            valid = False
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise ClientError("refusing an unexpected object-storage address or signed header")
    return parsed


def cos_connect(url, method):
    parsed = cos_address(url, method)
    # Never inherit Web service custom CAs, sessions, cookies, or credentials.
    conn = http.client.HTTPSConnection(parsed.hostname, 443,
                                       context=ssl.create_default_context(), timeout=120)
    try:
        conn.connect()
        return conn, parsed.path + ("?" + parsed.query if parsed.query else "")
    except BaseException:
        conn.close()
        raise


def redirect_connect(parsed, timeout=120):
    """Open a credential-free, system-CA connection for a validated v2 output redirect.

    Lives in ``transport`` so ``SDKWireAudit`` observes every v2 redirect byte and header.
    """
    host = parsed.hostname
    target = parsed.path + ("?" + parsed.query if parsed.query else "")
    if (parsed.scheme or "").lower() == "http":
        conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
    else:
        conn = http.client.HTTPSConnection(
            host,
            parsed.port or 443,
            context=ssl.create_default_context(),
            timeout=timeout,
        )
    try:
        conn.connect()
        return conn, target
    except BaseException:
        conn.close()
        raise


def cos_put(location, body):
    def attempt():
        conn, target = cos_connect(location, "PUT")
        try:
            headers(conn, "PUT", target, None, body.content_headers)
            body.send(conn)
            response = conn.getresponse()
            if response.status != 200:
                # COS bodies and signed URLs are never included in an error.
                cls = RetryableError if response.status == 429 or 500 <= response.status <= 599 else ClientError
                raise cls("COS PUT failed with HTTP {} (redirects are not followed)".format(response.status))
            response.read(MAX_RESPONSE_BYTES)
        finally:
            conn.close()
    with_retries(attempt)
