"""Offline wire tests for the public WebKey -> COS -> Web E2E SDK."""
import base64
import hashlib
import io
import json
from pathlib import Path
import ssl
import subprocess
import sys
import tomllib
from unittest import mock

import pytest

import ego_anno
from ego_anno import cli, client, transport

JOB = "876c2588-abf5-4cb5-bca7-3da815d0c3b2"
IDEM = "11111111-2222-4333-8444-555555555555"
WEB_KEY = "synthetic-web-key-not-for-COS"
COS_HOST = "example-123.cos.ap-beijing.myqcloud.com"
SIGNED_URL = "https://" + COS_HOST + "/input?q-signature=synthetic&q-header-list=host%3Bcontent-type%3Bcontent-length%3Bcontent-md5"
DOWNLOAD_URL = "https://" + COS_HOST + "/native?q-signature=synthetic&q-header-list=host"


class Response:
    def __init__(self, status, body=b"", length=None, headers=None):
        self.status = status
        self.raw = body
        self.body = io.BytesIO(body)
        self.values = {name.lower(): value for name, value in (headers or {}).items()}
        if length is not None:
            self.values["content-length"] = str(length)

    def read(self, n=-1):
        return self.body.read(n)

    def getheader(self, name):
        return self.values.get(name.lower())


class Connection:
    def __init__(self, response=None):
        self.response = response
        self.sock = self
        self.writes = []
        self.closed = False
        self.connected = False

    def connect(self):
        self.connected = True

    def makefile(self, mode):
        assert mode == "rb"
        response = self.response
        fields = dict(response.values)
        fields.setdefault("content-length", str(len(response.raw)))
        head = "HTTP/1.1 {} Status\r\n".format(response.status)
        head += "".join("{}: {}\r\n".format(k, v) for k, v in fields.items())
        return io.BytesIO(head.encode() + b"\r\n" + response.raw)

    def putrequest(self, method, path, skip_accept_encoding=False):
        assert skip_accept_encoding, "automatic non-allowlisted request headers must be disabled"
        self.writes.append(("request", method, path))

    def putheader(self, name, value):
        self.writes.append(("header", name, value))

    def endheaders(self):
        self.writes.append(("end",))

    def send(self, data):
        self.writes.append(("send", data))

    def getresponse(self):
        if isinstance(self.response, Exception):
            raise self.response
        if callable(self.response):
            return self.response(self)
        return self.response

    def close(self):
        self.closed = True


def wire(conn):
    return b"".join(w[1] for w in conn.writes if w[0] == "send")


def fields(conn):
    return {row[1].lower(): row[2] for row in conn.writes if row[0] == "header"}


def lease(status=307, **headers):
    return Response(status, headers={"Location": SIGNED_URL, "X-Upload-Id": IDEM, **headers})


def finalized(sha, **extra):
    return Response(200, json.dumps({
        "annotation_job_id": JOB, "status_url": client.job_path(JOB),
        "result_url": client.job_path(JOB) + "/result", "sha256": sha,
        "state": "completed", "task_callback": {"status": "UNKNOWN"}, **extra,
    }).encode())


@pytest.fixture
def videos(tmp_path):
    paths = [tmp_path / name for name in ('left "inert".mp4', "right.mp4", "calibration.json")]
    for path, data in zip(paths, (b"real-left-bytes\x00\xff", b"real-right-bytes", b'{"K_left":[1,2,3]}')):
        path.write_bytes(data)
    return paths


@pytest.fixture
def network(monkeypatch):
    """Route real SDK connection construction by hostname, with no sockets."""
    queues = {"anneal.dex-gem.com": [], COS_HOST: []}
    opened = []
    def factory(host, port, *, context, timeout):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        assert queues.get(host), "unexpected connection to " + host
        conn = Connection(queues[host].pop(0))
        opened.append((host, conn, context))
        return conn
    monkeypatch.setattr(transport.http.client, "HTTPSConnection", factory)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    return queues, opened


def submit(api, videos, **kwargs):
    kwargs.setdefault("normalize_fps", False)
    return api.submit_e2e(left=videos[0], right=videos[1], calibration=videos[2],
                          idempotency_key=IDEM, **kwargs)


def body_for(videos, params=None):
    return transport.Multipart([("params", client.load_params(params))],
        [("left", videos[0], "application/octet-stream"),
         ("right", videos[1], "application/octet-stream"),
         ("calibration", videos[2], "application/json")], boundary="ego-anno-" + IDEM.replace("-", ""))


def test_single_e2e_direct_bytes_and_exact_finalize_contract(videos, network, capsys):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    queues["anneal.dex-gem.com"] = [lease(), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    assert submit(api, videos, duration_seconds=2.1) == JOB
    control, cos, final = [conn for _, conn, _ in opened]
    assert control.writes[0] == ("request", "PUT", "/uploads")
    assert not wire(control), "Web must never receive video or MIME bytes"
    assert fields(control)["authorization"] == "Bearer " + WEB_KEY
    assert fields(control)["expect"] == "100-continue"
    assert fields(control)["x-upload-filename"].endswith(".multipart")
    assert fields(control)["x-upload-params"] == json.dumps(
        {"boundary": "ego-anno-" + IDEM.replace("-", ""), "duration_seconds": 2.1}, separators=(",", ":"))
    data = wire(cos)
    assert hashlib.sha256(data).hexdigest() == sha == fields(control)["x-content-sha256"]
    assert base64.b64encode(hashlib.md5(data).digest()).decode() == fields(cos)["content-md5"]
    assert int(fields(cos)["content-length"]) == len(data)
    assert fields(cos) == {key: fields(control)[key] for key in ("content-type", "content-length", "content-md5")}
    from email.parser import BytesParser
    from email.policy import default
    mime = BytesParser(policy=default).parsebytes(
        ("Content-Type: " + fields(cos)["content-type"] + "\r\n\r\n").encode() + data)
    parts = list(mime.iter_parts())
    assert [p.get_param("name", header="content-disposition") for p in parts] == ["left", "right", "calibration", "params"]
    assert [p.get_payload(decode=True) for p in parts[:3]] == [p.read_bytes() for p in videos]
    assert json.loads(parts[3].get_payload(decode=True)) == {"input_mode": "stereo", "seed": 951267612}
    assert final.writes[0] == ("request", "POST", "/uploads/" + IDEM + "/finalize")
    assert json.loads(wire(final)) == {"sha256": sha}
    assert api.last_submission["upload_id"] == IDEM
    assert WEB_KEY not in repr(api.last_submission)
    assert "task_callback" not in api.last_submission
    assert all(conn.closed for _, conn, _ in opened)
    output = capsys.readouterr()
    assert WEB_KEY not in output.out + output.err
    assert SIGNED_URL not in output.out + output.err


@pytest.mark.parametrize("custom", [False, True])
def test_submit_mono_direct_bytes(videos, network, custom, tmp_path):
    queues, opened = network
    params = None
    text = '{"input_mode":"mono","seed":951267612}'
    if custom:
        text = ' {"input_mode":"mono","input_intrinsics":{"fx":240,"fy":240,"cx":160,"cy":120,"model":"pinhole","image_size":[320,240]}}\n'
        params = tmp_path / "params.json"
        params.write_text(text)
    boundary = "ego-anno-" + IDEM.replace("-", "")
    expected = transport.Multipart([("params", text)], [("left", videos[0], "application/octet-stream")], boundary=boundary)
    queues["anneal.dex-gem.com"] = [lease(), finalized(expected.sha256)]
    expected.close()
    queues[COS_HOST] = [Response(200)]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    assert api.submit_mono(videos[0], params=params, idempotency_key=IDEM, normalize_fps=False) == JOB
    control, cos, final = [c for _, c, _ in opened]
    assert json.loads(fields(control)["x-upload-params"]) == {"input_mode": "mono", "boundary": boundary}
    assert not wire(control) and hashlib.sha256(wire(cos)).hexdigest() == json.loads(wire(final))["sha256"]


def test_mono_unavailable_does_not_retry_or_fall_back(videos, network):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [Response(422, b'{"error":"input_mode_unavailable"}')]
    with pytest.raises(ego_anno.ClientError, match="HTTP 422: input_mode_unavailable"):
        ego_anno.EgoAnnoClient(WEB_KEY).submit_mono(videos[0], normalize_fps=False)
    assert len(opened) == 1 and not wire(opened[0][1])


def test_submit_stereo_is_only_an_e2e_alias(videos):
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    with mock.patch.object(api, "submit_e2e", return_value=JOB) as call:
        assert api.submit_stereo(*videos, idempotency_key=IDEM) == JOB
        assert call.call_args.kwargs["left"] == videos[0]
    with pytest.raises(ego_anno.ClientError, match="method overrides"):
        api.submit_stereo(*videos, method="baseline")


@pytest.mark.parametrize("transient_status", [502, 503])
def test_retry_each_step_preserves_identity_body_and_never_restarts_finalize(videos, network, capsys, transient_status):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    error = b'{"error":"busy"}'
    queues["anneal.dex-gem.com"] = [Response(429, error), Response(transient_status, error), lease(),
        OSError(WEB_KEY + SIGNED_URL), finalized(sha)]
    queues[COS_HOST] = [Response(503, WEB_KEY.encode()), Response(200)]
    assert submit(ego_anno.EgoAnnoClient(WEB_KEY), videos) == JOB
    controls = [c for h, c, _ in opened if h != COS_HOST]
    cos = [c for h, c, _ in opened if h == COS_HOST]
    assert [fields(c)["x-idempotency-key"] for c in controls[:3]] == [IDEM] * 3
    assert [c.writes[0][1] for c in controls] == ["PUT"] * 3 + ["POST"] * 2
    assert all(not wire(c) for c in controls[:3])
    assert wire(cos[0]) == wire(cos[1])
    assert wire(controls[-1]) == wire(controls[-2])
    assert all("authorization" not in fields(c) and "cookie" not in fields(c) for c in cos)
    output = capsys.readouterr()
    assert WEB_KEY not in output.out + output.err
    assert SIGNED_URL not in output.out + output.err


@pytest.mark.parametrize("code", ["annotation_disabled", "annotation_e2e_disabled"])
@pytest.mark.parametrize("nested_error", [False, True])
def test_disabled_admission_fails_immediately_without_retry_or_body(code, nested_error, videos, network, capsys):
    queues, opened = network
    error = {"code": code, "message": WEB_KEY + SIGNED_URL} if nested_error else code
    queues["anneal.dex-gem.com"] = [Response(503, json.dumps({"error": error}).encode())]
    with mock.patch.object(transport.time, "sleep") as sleep:
        with pytest.raises(ego_anno.ClientError, match="HTTP 503: " + code) as failure:
            submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert type(failure.value) is ego_anno.ClientError
    assert failure.value.status == 503 and failure.value.code == code
    sleep.assert_not_called()
    assert len(opened) == 1 and not wire(opened[0][1])
    assert fields(opened[0][1])["x-idempotency-key"] == IDEM
    output = capsys.readouterr()
    assert "retrying" not in output.err
    assert WEB_KEY not in str(failure.value) + output.out + output.err
    assert SIGNED_URL not in str(failure.value) + output.out + output.err


def test_cross_process_replay_uses_identical_mime_and_completed_upload_only_finalizes(videos, network):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    for _ in range(2):
        queues["anneal.dex-gem.com"] += [lease(), finalized(sha)]
        queues[COS_HOST] += [Response(200)]
        assert submit(ego_anno.EgoAnnoClient(WEB_KEY), videos) == JOB
    cos = [c for h, c, _ in opened if h == COS_HOST]
    assert wire(cos[0]) == wire(cos[1])
    queues["anneal.dex-gem.com"] = [Response(409, b'{"error":"upload_already_completed"}'), finalized(sha)]
    assert submit(ego_anno.EgoAnnoClient(WEB_KEY), videos) == JOB
    assert len([c for h, c, _ in opened if h == COS_HOST]) == 2


@pytest.mark.parametrize("status", [100, 200, 202, 301, 302, 303, 308])
def test_only_exact_307_upload_lease_is_accepted(status, videos, network):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [lease(status)]
    with pytest.raises(ego_anno.ClientError):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 1 and not wire(opened[0][1])


@pytest.mark.parametrize("status", [303, 307, 308])
def test_cos_redirect_never_followed_and_no_finalize(status, videos, network, capsys):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [lease()]
    queues[COS_HOST] = [Response(status, WEB_KEY.encode(), headers={"Location": "https://evil.invalid/?key=" + WEB_KEY})]
    with pytest.raises(ego_anno.ClientError, match="redirects are not followed"):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 2
    assert set(fields(opened[1][1])) == {"content-type", "content-length", "content-md5"}
    output = capsys.readouterr()
    assert WEB_KEY not in output.out + output.err


@pytest.mark.parametrize("url", [
    "http://" + COS_HOST + "/x", "https://evil.invalid/x", "https://" + COS_HOST + ".evil.invalid/x",
    "https://user@" + COS_HOST + "/x", "https://" + COS_HOST + ":444/x", "https://" + COS_HOST + "/x#secret",
    "https://" + COS_HOST + "/x?q-header-list=authorization", "https://" + COS_HOST + "/x?q-header-list=cookie",
    "https://" + COS_HOST + "/x?q-header-list=x-api-key", "https://" + COS_HOST + "/x?q-header-list=x-unknown",
    "https://" + COS_HOST + "/x?q-header-list=host&q-header-list=content-md5",
])
def test_storage_address_and_unknown_signed_headers_fail_closed(url, videos, network):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [lease(Location=url)]
    with pytest.raises(ego_anno.ClientError, match="unexpected object-storage"):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 1


def test_get_signed_headers_cannot_smuggle_auth_or_content_headers():
    with pytest.raises(ego_anno.ClientError):
        transport.cos_address("https://" + COS_HOST + "/x\r\nInjected:yes", "PUT")
    for name in ("Authorization", "Cookie", "content-type", "x-unknown"):
        with pytest.raises(ego_anno.ClientError):
            transport.cos_address(DOWNLOAD_URL + ";" + name, "GET")


@pytest.mark.parametrize("status,body", [(401, b'{"error":{"code":"invalid_api_key","message":"secret"}}'),
    (409, b'{"error":"insufficient_annotation_credits"}'), (422, b'{"error":"invalid_input"}')])
def test_admission_failure_no_retries_no_v2_fallback(status, body, videos, network):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [Response(status, body)]
    with pytest.raises(ego_anno.ClientError, match="HTTP " + str(status)):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 1 and not wire(opened[0][1])


def test_unknown_finalize_is_not_auto_resubmitted_and_can_only_be_replayed(videos, network):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    pending = {"state": "completed", "sha256": sha, "task_callback": {"status": "UNKNOWN"}}
    queues["anneal.dex-gem.com"] = [lease(), Response(200, json.dumps(pending).encode()), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    with pytest.raises(ego_anno.ClientError, match="identity is pending"):
        submit(api, videos)
    assert len(opened) == 3
    assert api.last_submission["upload_id"] == IDEM
    assert api.finalize_upload(IDEM, sha)["annotation_job_id"] == JOB
    assert len(opened) == 4 and opened[-1][1].writes[0][1] == "POST"


def test_finalize_error_does_not_repeat_lease_or_task(videos, network):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [lease(), Response(422, b'{"error":"receipt_invalid"}')]
    queues[COS_HOST] = [Response(200)]
    with pytest.raises(ego_anno.ClientError, match="receipt_invalid"):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 3


@pytest.mark.parametrize("kwargs", [
    {"video": "mono.mp4"}, {"left": "mono.mp4"},
    {"input_mode": "unknown", "left": "l"}, {"input_mode": "mono"},
    {"input_mode": "mono", "left": "l", "params": {}},
    {"input_mode": "mono", "left": "l", "params": {"input_mode": "stereo"}},
    {"input_mode": "mono", "left": "l", "params": {"input_mode": "mono", "mode": "stereo"}},
    {"input_mode": "mono", "left": "l", "params": {"input_mode": "mono", "steps": 3}},
    {"input_mode": "mono", "left": "l", "params": {"input_mode": "mono", "seed": 17}},
    {"left": "l", "right": "r", "calibration": "c", "prompt": "fake"},
    {"left": "l", "right": "r", "calibration": "c", "imu": "imu.json"},
])
def test_unsupported_profile_options_rejected_before_io(kwargs):
    with mock.patch.object(client, "connect") as connection:
        with pytest.raises(ego_anno.ClientError):
            ego_anno.EgoAnnoClient(WEB_KEY).submit_e2e(**kwargs)
        with pytest.raises(ego_anno.ClientError):
            ego_anno.EgoAnnoClient(WEB_KEY).submit_e2e("mono.mp4", "task prompt", "camera.json")
        connection.assert_not_called()


def test_snapshot_is_bounded_hashed_and_independent_of_later_source_changes(videos):
    videos[0].write_bytes(b"x" * (3 * transport.CHUNK_SIZE + 19))
    body = body_for(videos)
    try:
        first = Connection()
        body.send(first)
        videos[0].write_bytes(b"changed")
        second = Connection()
        body.send(second)
        assert wire(first) == wire(second)
        assert max(len(w[1]) for w in first.writes if w[0] == "send") <= transport.CHUNK_SIZE
        assert len(wire(first)) == body.length
        assert hashlib.sha256(wire(first)).hexdigest() == body.sha256
    finally:
        body.close()
    assert body._body.closed


def test_size_limit_includes_mime_overhead_and_temp_cleanup(videos, monkeypatch):
    with mock.patch.object(transport.tempfile, "TemporaryFile", wraps=transport.tempfile.TemporaryFile) as temporary:
        monkeypatch.setattr(transport, "MAX_OBJECT_BYTES", sum(p.stat().st_size for p in videos))
        with pytest.raises(ego_anno.ClientError, match="64 MiB"):
            body_for(videos)
    # A sparse >64MiB file is rejected before a body is read or a network opens.
    with videos[0].open("wb") as handle:
        handle.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ego_anno.ClientError, match="64 MiB"):
        body_for(videos)
    assert temporary.call_count == 1


@pytest.mark.parametrize("document", [{"seed": 17}, {"seed": True}, {"mode": "mono"}, {"steps": 1},
    {"guidance": 1.0}, {"prompt": None}, {"flow_shift": 10}, {"readout": "native"}])
def test_native_numerical_params_cannot_be_overridden(document):
    with pytest.raises(ego_anno.ClientError):
        client.load_params(document)


def test_params_file_bytes_and_scientific_profile_preserved(videos, tmp_path):
    raw = b' { "seed":951267612, "input_mode":"stereo" } \n'
    params = tmp_path / "params.json"
    params.write_bytes(raw)
    body = body_for(videos, params)
    try:
        conn = Connection()
        body.send(conn)
        assert raw in wire(conn)
    finally:
        body.close()
    for invalid in (b'{"seed":1,"seed":951267612}', b'{"x":NaN}', b'{"x":1e999}', b'[]'):
        params.write_bytes(invalid)
        with pytest.raises(ego_anno.ClientError):
            client.load_params(params)


def test_domain_system_ca_default_and_explicit_web_ca_never_applies_to_cos(videos, network, monkeypatch):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    contexts = []
    real_context = ssl.create_default_context
    def context(*, cafile=None):
        contexts.append(cafile)
        return real_context()
    monkeypatch.setattr(transport.ssl, "create_default_context", context)
    queues["anneal.dex-gem.com"] = [lease(), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    assert submit(ego_anno.EgoAnnoClient(WEB_KEY, ca_file="explicit-test-ca.pem"), videos) == JOB
    assert contexts == ["explicit-test-ca.pem", None, "explicit-test-ca.pem"]
    assert all(ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED for _, _, ctx in opened)


def test_certificate_failure_sends_nothing_and_is_not_retried(monkeypatch):
    conn = Connection()
    conn.connect = mock.Mock(side_effect=ssl.SSLCertVerificationError("untrusted"))
    create = mock.Mock(return_value=conn)
    monkeypatch.setattr(transport.http.client, "HTTPSConnection", create)
    with pytest.raises(ego_anno.ClientError, match="TLS certificate"):
        ego_anno.EgoAnnoClient(WEB_KEY).status(JOB)
    assert create.call_count == 1 and conn.writes == [] and conn.closed


@pytest.mark.parametrize("url", ["http://bad.invalid", "https://user:secret@bad.invalid", "https://bad.invalid/path", "https://bad.invalid/?token=secret", "https://bad.invalid:0"])
def test_invalid_service_origin_rejected(url):
    with pytest.raises(ego_anno.ClientError):
        ego_anno.EgoAnnoClient(WEB_KEY, service_url=url)


def test_env_key_and_no_private_kit_or_old_ip_pin_defaults(monkeypatch):
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)
    monkeypatch.setenv("EGO_ANNO_API_HOST", "42.194.202.230")
    monkeypatch.setenv("EGO_ANNO_PIN_SHA256", "0" * 64)
    assert ego_anno.EgoAnnoClient().service_url == "https://anneal.dex-gem.com"
    for value in ("bad\r\nkey", "a b"):
        with pytest.raises(ego_anno.ClientError):
            ego_anno.EgoAnnoClient(value)


def test_wait_requires_both_real_stages_and_preserves_unknown_pending(monkeypatch):
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    statuses = [
        {"status": "unknown", "result_available": False},
        {"status": "succeeded", "result_available": True, "stages": {"dm": "succeeded", "ar": "running"}},
        {"status": "succeeded", "result_available": True, "stages": {"dm": "succeeded", "ar": "succeeded"}},
    ]
    last = statuses[-1]
    monkeypatch.setattr(api, "status", mock.Mock(side_effect=statuses))
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    assert api.wait(JOB, 0.1) == last
    assert api.status.call_count == 3
    for interval in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ego_anno.ClientError):
            api.wait(JOB, interval)
    for state in ("failed", "uncertain", "cancelled"):
        monkeypatch.setattr(api, "status", lambda job: {"status": state, "failure_code": "processing_failed"})
        with pytest.raises(ego_anno.ClientError, match="status=" + state):
            api.wait(JOB, 1)
    assert not client.stages_ready({"joint": {"dm_status": "succeeded", "ar_state": "pending"}})


def test_status_and_native_index_are_owner_webkey_bound(network):
    queues, opened = network
    doc = {"status": "queued", "stages": {"ar": "queued", "dm": "queued"}}
    listing = {"files": [{"name": "ar-wgo-real.json", "bytes": 17, "sha256": "a" * 64},
                          {"name": "dm-native-real.json", "bytes": 21, "sha256": "b" * 64}], "next": "next+page"}
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(doc).encode()), Response(200, json.dumps(listing).encode())]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    assert api.status(JOB) == doc
    assert api.results(IDEM, after="previous+page") == listing
    assert opened[0][1].writes[0] == ("request", "GET", client.job_path(JOB))
    assert opened[1][1].writes[0] == ("request", "GET", "/uploads/" + IDEM + "/results?after=previous%2Bpage")
    assert all(fields(c)["authorization"] == "Bearer " + WEB_KEY for _, c, _ in opened)


def test_native_download_307_has_no_cross_origin_credentials_and_checks_hash(network, tmp_path):
    queues, opened = network
    data = b"actual native AR + DM artifact bytes"
    sha = hashlib.sha256(data).hexdigest()
    queues["anneal.dex-gem.com"] = [Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(data)),
        "X-Content-Sha256": sha, "Authorization": "DO-NOT-FORWARD", "Set-Cookie": "private=session"})]
    queues[COS_HOST] = [Response(200, data, length=len(data))]
    destination = tmp_path / "native.json"
    ego_anno.EgoAnnoClient(WEB_KEY).download_artifact(IDEM, "ar-wgo-real.json", destination, sha256=sha, expected_bytes=len(data))
    assert destination.read_bytes() == data
    web, cos = [c for _, c, _ in opened]
    assert fields(web)["authorization"] == "Bearer " + WEB_KEY
    assert fields(cos) == {}
    assert WEB_KEY.encode() not in wire(cos)


@pytest.mark.parametrize("problem", ["hash", "size", "missing_sha", "redirect", "unknown_headers", "wronghost"])
def test_native_download_failure_preserves_existing_file(network, tmp_path, problem):
    queues, opened = network
    data = b"native bytes"
    sha = hashlib.sha256(data).hexdigest()
    grant = {"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(data)), "X-Content-Sha256": sha}
    response = Response(200, data, length=len(data))
    if problem == "hash":
        grant["X-Content-Sha256"] = "0" * 64
    elif problem == "size":
        grant["X-Content-Bytes"] = "999"
    elif problem == "missing_sha":
        del grant["X-Content-Sha256"]
    elif problem == "redirect":
        response = Response(308, headers={"Location": "https://evil.invalid"})
    elif problem == "unknown_headers":
        grant["Location"] += ";Authorization"
    elif problem == "wronghost":
        grant["Location"] = "https://evil.invalid/x"
    queues["anneal.dex-gem.com"] = [Response(307, headers=grant)]
    queues[COS_HOST] = [response]
    destination = tmp_path / "existing.json"
    destination.write_bytes(b"old")
    with pytest.raises(ego_anno.ClientError):
        ego_anno.EgoAnnoClient(WEB_KEY).download_artifact(IDEM, "real.json", destination)
    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]


def test_web_result_and_render_compatibility_are_atomic_and_do_not_submit(network, tmp_path):
    queues, opened = network
    queues["anneal.dex-gem.com"] = [Response(200, b'{"stages":["ar","dm"]}', length=22),
        Response(202, b'{"status":"rendering"}'), Response(202, b'{"status":"rendering"}'),
        Response(200, b"mp4 bytes", length=9)]
    # Use the actual JSON byte count, not a synthetic success-by-short-read.
    queues["anneal.dex-gem.com"][0].values["content-length"] = str(len(queues["anneal.dex-gem.com"][0].raw))
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    result = tmp_path / "result.json"
    api.download(JOB, result)
    assert json.loads(result.read_bytes()) == {"stages": ["ar", "dm"]}
    assert api.request_render(JOB) == {"status": "rendering"}
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"old media")
    with pytest.raises(ego_anno.ClientError, match="rendering is pending"):
        api.download_rendered(JOB, output)
    assert output.read_bytes() == b"old media"
    api.download_rendered(JOB, output, render_identity="a" * 64)
    assert output.read_bytes() == b"mp4 bytes"
    assert all("annotations" not in c.writes[0][2] for _, c, _ in opened)


def test_cross_origin_status_url_is_rejected_without_forwarding_key(videos, network):
    queues, opened = network
    body = body_for(videos)
    sha = body.sha256
    body.close()
    queues["anneal.dex-gem.com"] = [lease(), finalized(sha, status_url="https://evil.invalid/status")]
    queues[COS_HOST] = [Response(200)]
    with pytest.raises(ego_anno.ClientError, match="cross-origin"):
        submit(ego_anno.EgoAnnoClient(WEB_KEY), videos)
    assert len(opened) == 3


def test_cli_default_e2e_and_no_dag_choice_or_argv_key(monkeypatch, capsys):
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        assert cli.main(["submit", "--left", "left.mp4", "--right", "right.mp4", "--calibration", "calibration.json"]) == 0
        constructor.assert_called_once_with(WEB_KEY, service_url="https://anneal.dex-gem.com", ca_file=None)
        call = constructor.return_value.submit_e2e.call_args.kwargs
        assert call["left"] == "left.mp4" and call["right"] == "right.mp4"
        for extra in ([], ["--right", "ignored", "--calibration", "ignored"]):
            assert cli.main(["submit", "--input-mode", "mono", "--left", "l"] + extra) == 0
            args = constructor.return_value.submit_e2e.call_args.kwargs
            assert args["input_mode"] == "mono" and args["left"] == "l"
            assert args.get("right") is None and args.get("calibration") is None
        for extra in (["--right", "r"], ["--calibration", "c"]):
            with pytest.raises(SystemExit) as error:
                cli.main(["submit", "--left", "l"] + extra)
            assert error.value.code == 2
    base = ["submit", "--left", "l", "--right", "r", "--calibration", "c"]
    for extra in (["--pipeline", "dag"], ["--api-key", WEB_KEY], ["--prompt", "fake"]):
        with pytest.raises(SystemExit) as error:
            cli.main(base + extra)
        assert error.value.code == 2
    assert "dag" not in cli.__doc__.lower()
    output = capsys.readouterr()
    assert WEB_KEY not in output.out + output.err


def test_stdlib_only_isolated_import_and_module_entrypoint():
    src = str(Path(__file__).parents[1] / "src")
    command = [sys.executable, "-I", "-S", "-c", "import sys;sys.path.insert(0,sys.argv[1]);"
               "import ego_anno;from ego_anno.cli import main;"
               "assert not any(m in sys.modules for m in ('app','fastapi','numpy','torch','cv2'));"
               "raise SystemExit(main(['--help']))", src]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "usage: anneal" in result.stdout


def test_anneal_brand_cli_prog_and_env_key_precedence(monkeypatch, capsys):
    # 1. --version reports prog="anneal"
    with pytest.raises(SystemExit) as ver_exc:
        cli.main(["--version"])
    assert ver_exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"anneal {ego_anno.__version__}"

    # 2. Missing env keys raises error mentioning ANNEAL_API_KEY
    monkeypatch.delenv("ANNEAL_API_KEY", raising=False)
    monkeypatch.delenv("EGO_ANNO_API_KEY", raising=False)
    with pytest.raises(ego_anno.ClientError, match="ANNEAL_API_KEY"):
        ego_anno.EgoAnnoClient()

    # 3. Primary ANNEAL_API_KEY works for both client and CLI
    monkeypatch.setenv("ANNEAL_API_KEY", "anneal-primary-key")
    assert ego_anno.EgoAnnoClient().api_key == "anneal-primary-key"
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        constructor.return_value.status.return_value = {"status": "queued"}
        assert cli.main(["status", JOB]) == 0
        constructor.assert_called_once_with(
            "anneal-primary-key", service_url="https://anneal.dex-gem.com", ca_file=None
        )

    # 4. ANNEAL_API_KEY takes precedence over legacy EGO_ANNO_API_KEY when both are set
    monkeypatch.setenv("EGO_ANNO_API_KEY", "legacy-fallback-key")
    assert ego_anno.EgoAnnoClient().api_key == "anneal-primary-key"
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        constructor.return_value.status.return_value = {"status": "queued"}
        assert cli.main(["status", JOB]) == 0
        constructor.assert_called_once_with(
            "anneal-primary-key", service_url="https://anneal.dex-gem.com", ca_file=None
        )

    # 5. Legacy EGO_ANNO_API_KEY fallback still works when ANNEAL_API_KEY is unset
    monkeypatch.delenv("ANNEAL_API_KEY", raising=False)
    assert ego_anno.EgoAnnoClient().api_key == "legacy-fallback-key"
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        constructor.return_value.status.return_value = {"status": "queued"}
        assert cli.main(["status", JOB]) == 0
        constructor.assert_called_once_with(
            "legacy-fallback-key", service_url="https://anneal.dex-gem.com", ca_file=None
        )

    # 6. --api-key rejection message mentions ANNEAL_API_KEY
    with pytest.raises(SystemExit) as arg_exc:
        cli.main(["status", JOB, "--api-key", "secret"])
    assert arg_exc.value.code == 2
    assert "ANNEAL_API_KEY" in capsys.readouterr().err
    metadata = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert metadata["project"]["scripts"]["ego-anno"] == "ego_anno.cli:main"
    assert metadata["project"]["scripts"]["anneal"] == "ego_anno.cli:main"
    assert metadata["project"]["dependencies"] == []
    assert metadata["project"]["version"] == ego_anno.__version__ == "0.9.2"


def test_cli_help_omits_retired_server_render_subcommands(capsys):
    with pytest.raises(SystemExit) as help_exc:
        cli.main(["--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "request-render" not in help_text
    assert "download-rendered" not in help_text
    assert "render" in help_text
    for retired in (["request-render", JOB], ["download-rendered", JOB]):
        with pytest.raises(SystemExit) as err:
            cli.main(retired)
        assert err.value.code == 2


@pytest.mark.parametrize(
    "code",
    ["annotation_render_unavailable", "render_disabled", "server_rendering_disabled"],
)
def test_download_rendered_503_render_unavailable_fails_fast_without_retry(code, network, tmp_path, capsys):
    queues, opened = network
    error_body = json.dumps({"error": {"code": code, "message": WEB_KEY + SIGNED_URL}}).encode()
    queues["anneal.dex-gem.com"] = [Response(503, error_body)]
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"existing")
    with mock.patch.object(transport.time, "sleep") as sleep:
        with pytest.raises(ego_anno.ClientError, match="anneal render") as failure:
            ego_anno.EgoAnnoClient(WEB_KEY).download_rendered(JOB, output)
    assert type(failure.value) is ego_anno.ClientError
    assert failure.value.status == 503 and failure.value.code == code
    assert "HTTP 503: " + code in str(failure.value)
    sleep.assert_not_called()
    assert len(opened) == 1
    assert output.read_bytes() == b"existing"
    captured = capsys.readouterr()
    assert "retrying" not in captured.err
    assert WEB_KEY not in str(failure.value) + captured.out + captured.err
    assert SIGNED_URL not in str(failure.value) + captured.out + captured.err


def test_rendering_surface_notice_omits_retired_server_render_commands(capsys):
    from ego_anno.rendering import _surface_notice

    _surface_notice(None)
    notice = capsys.readouterr().out
    assert "request-render" not in notice
    assert "download-rendered" not in notice
    assert "--mano-dir" in notice
