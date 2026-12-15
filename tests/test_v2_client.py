"""Tests for Anneal API v2 SDK client, CLI subcommands, and v2 rendering label adapters."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import anneal
import pytest
from anneal.rendering import labels as render_labels
from anneal.transport import ClientError
from anneal.v2 import V2Client


class _FakeResponse:
    def __init__(self, status: int, body: bytes, hdrs: list[tuple[str, str]] | None = None) -> None:
        self.status = status
        self._body = body
        self._headers = hdrs or []

    def getheaders(self) -> list[tuple[str, str]]:
        return self._headers

    def read(self, _amt: int | None = None) -> bytes:
        return self._body


class _FakeConnection:
    def __init__(self, routes: dict[tuple[str, str], _FakeResponse], calls: list[tuple[str, str, bytes | None]]) -> None:
        self._routes = routes
        self._calls = calls
        self._method = ""
        self._path = ""
        self._body: bytes | None = None

    def putrequest(self, method: str, path: str, **_kwargs: object) -> None:
        self._method = method
        self._path = path
        self._body = None

    def putheader(self, _name: str, _value: str) -> None:
        pass

    def endheaders(self) -> None:
        pass

    def send(self, data: bytes) -> None:
        self._body = data

    def getresponse(self) -> _FakeResponse:
        self._calls.append((self._method, self._path, self._body))
        return self._routes[(self._method, self._path)]

    def close(self) -> None:
        pass


def test_v2_client_submit_wait_cancel_and_downloads(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"FAKE_MP4_DATA")

    routes = {
        ("POST", "/api/v2/uploads"): _FakeResponse(
            201,
            json.dumps(
                {
                    "upload_id": "up_123",
                    "status": "pending",
                    "expires_at": "2026-12-12T12:00:00Z",
                    "targets": [
                        {
                            "role": "video_left",
                            "method": "PUT",
                            "url": "https://anneal.dex-gem.com/api/v2/uploads/up_123/files/video_left/content",
                            "headers": {"Content-Type": "video/mp4"},
                            "expires_at": "2026-12-12T12:00:00Z",
                        }
                    ],
                }
            ).encode(),
        ),
        ("PUT", "/api/v2/uploads/up_123/files/video_left/content"): _FakeResponse(
            200, json.dumps({"role": "video_left", "size_bytes": 13}).encode()
        ),
        ("POST", "/api/v2/uploads/up_123/complete"): _FakeResponse(
            200,
            json.dumps(
                {
                    "upload_id": "up_123",
                    "status": "completed",
                    "camera_mode": "monocular",
                    "verified_files": [{"role": "video_left", "size_bytes": 13}],
                }
            ).encode(),
        ),
        ("POST", "/api/v2/jobs"): _FakeResponse(
            202, json.dumps({"schema": "anneal.job.v2", "job_id": "job_1", "status": "queued"}).encode()
        ),
        ("GET", "/api/v2/jobs/job_1"): _FakeResponse(
            200, json.dumps({"schema": "anneal.job.v2", "job_id": "job_1", "status": "succeeded"}).encode()
        ),
        ("GET", "/api/v2/jobs/job_1/outputs/motion?format=json&include_world_joints=true"): _FakeResponse(
            200, json.dumps({"schema": "anneal.motion.v2", "num_frames": 2}).encode()
        ),
        ("GET", "/api/v2/jobs/job_1/outputs/motion?format=npz"): _FakeResponse(200, b"PK\x03\x04NPZ"),
        ("GET", "/api/v2/jobs/job_1/outputs/semantics"): _FakeResponse(
            200, json.dumps({"schema": "anneal.semantics.v2", "activities": [], "atomic_actions": []}).encode()
        ),
        ("GET", "/api/v2/jobs/job_1/outputs/receipt"): _FakeResponse(
            200, json.dumps({"schema": "anneal.receipt.v2", "job_id": "job_1", "status": "succeeded"}).encode()
        ),
        ("POST", "/api/v2/jobs/job_1/cancel"): _FakeResponse(
            200, json.dumps({"schema": "anneal.job.v2", "job_id": "job_1", "status": "canceled"}).encode()
        ),
    }
    calls: list[tuple[str, str, bytes | None]] = []

    def _fake_connect(
        _origin: str, ca_file: str | None = None, timeout: float = 120.0
    ) -> _FakeConnection:
        assert timeout == 120.0
        return _FakeConnection(routes, calls)

    client = anneal.Client("test-key-12345")
    assert isinstance(client.v2, V2Client)
    with mock.patch("anneal.v2.connect", side_effect=_fake_connect):
        job = client.submit_v2(video, include_world_joints=True, wait=True, poll_interval=0.01)
        assert job["status"] == "succeeded"
        motion_json = client.v2.download_motion("job_1", output_format="json", include_world_joints=True)
        assert isinstance(motion_json, dict) and motion_json["schema"] == "anneal.motion.v2"
        motion_npz = client.v2.download_motion("job_1", output_format="npz")
        assert isinstance(motion_npz, bytes) and motion_npz.startswith(b"PK")
        sem = client.v2.download_semantics("job_1")
        assert sem["schema"] == "anneal.semantics.v2"
        rcpt = client.v2.download_receipt("job_1")
        assert rcpt["schema"] == "anneal.receipt.v2"
        canceled = client.v2.cancel_job("job_1")
        assert canceled["status"] == "canceled"


def test_validate_semantics_v2_and_load_activities(tmp_path: Path) -> None:
    sem_v2 = {
        "schema": "anneal.semantics.v2",
        "timeline_origin": "source_video_start",
        "interval_convention": "half_open",
        "duration_sec": 4.0,
        "activities": [
            {
                "id": "act_1",
                "start_sec": 0.0,
                "end_sec": 4.0,
                "label": "Make tea",
                "atomic_action_ids": ["atom_1"],
            }
        ],
        "atomic_actions": [
            {
                "id": "atom_1",
                "activity_id": "act_1",
                "start_sec": 0.0,
                "end_sec": 4.0,
                "left_hand": "Hold cup",
                "right_hand": "Pour water",
                "bimanual": None,
                "summary": "Hold cup and pour water",
            }
        ],
    }
    sidecar = render_labels.validate_semantics_v2(sem_v2)
    assert sidecar["segments"] == [(0.0, 4.0, "L: Hold cup, R: Pour water")]
    sem_path = tmp_path / "semantics.json"
    sem_path.write_text(json.dumps(sem_v2), encoding="utf-8")
    acts = render_labels.load_activities(sem_path)
    assert acts == [(0.0, 4.0, "Make tea", None, None)]


def test_v2_submit_normalizes_mono_source_k_and_rejects_bad_intrinsics(tmp_path):
    import pytest
    from anneal.client import ClientError

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"FAKEVIDEO")
    calib = tmp_path / "calib_source_k.json"
    calib.write_text(
        json.dumps(
            {
                "source_K": [[689.1, 0.0, 799.4], [0.0, 689.1, 600.6], [0.0, 0.0, 1.0]],
                "source_size_wh": [1600, 1200],
            }
        ),
        encoding="utf-8",
    )
    uploaded = {}
    client = V2Client(api_key="ego_live_test_key_00000000000000000000000000000000")

    def fake_create_upload(camera_mode, files):
        assert camera_mode == "monocular"
        return {
            "upload_id": "up-1",
            "targets": [
                {"role": f["role"], "url": f"https://example.test/{f['role']}", "headers": {}}
                for f in files
            ],
        }

    def fake_upload_file(url, data, *, content_type, extra_headers=None):
        uploaded[url.rsplit("/", 1)[-1]] = data

    client.create_upload = fake_create_upload
    client.upload_file = fake_upload_file
    client.complete_upload = lambda uid: {"upload_id": uid, "status": "completed"}
    client.create_job = lambda uid, **kw: {"job_id": "job-1", "status": "queued"}

    res = client.submit(video, calibration_path=calib)
    assert res["job_id"] == "job-1"
    sent_calib = json.loads(uploaded["calibration"].decode("utf-8"))
    assert sent_calib == {
        "model": "pinhole",
        "fx": 689.1,
        "fy": 689.1,
        "cx": 799.4,
        "cy": 600.6,
        "image_size": [1600, 1200],
    }

    bad_calib = tmp_path / "bad_calib.json"
    bad_calib.write_text(json.dumps({"fx": -5.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "image_size": [640, 480]}), encoding="utf-8")
    with pytest.raises(ClientError):
        client.submit(video, calibration_path=bad_calib)


class _RecordingConnection:
    def __init__(
        self,
        origin: str,
        ca_file: str | None,
        routes: dict[tuple[str, str, str], _FakeResponse],
        recorded: list[dict[str, object]],
    ) -> None:
        self._origin = origin
        self._ca_file = ca_file
        self._routes = routes
        self._recorded = recorded
        self._method = ""
        self._path = ""
        self._headers: dict[str, str] = {}

    def putrequest(self, method: str, path: str, **_kwargs: object) -> None:
        self._method = method
        self._path = path
        self._headers = {}

    def putheader(self, name: str, value: str) -> None:
        self._headers[name.lower()] = value

    def endheaders(self) -> None:
        pass

    def send(self, _data: bytes) -> None:
        pass

    def getresponse(self) -> _FakeResponse:
        self._recorded.append(
            {
                "origin": self._origin,
                "ca_file": self._ca_file,
                "method": self._method,
                "path": self._path,
                "headers": dict(self._headers),
            }
        )
        return self._routes[(self._origin, self._method, self._path)]

    def close(self) -> None:
        pass


def test_v2_downloads_follow_307_redirects_without_forwarding_authorization() -> None:
    import pytest
    from anneal.transport import ClientError

    api_origin = "https://anneal.dex-gem.com"
    cos_origin = "https://anneal-bucket.cos.ap-beijing.myqcloud.com"
    motion_doc = {"schema": "anneal.motion.v2", "num_frames": 2}
    sem_doc = {"schema": "anneal.semantics.v2", "activities": [], "atomic_actions": []}
    rcpt_doc = {"schema": "anneal.receipt.v2", "job_id": "job_307", "status": "succeeded"}
    npz_bytes = b"PK\x03\x04MOTION_NPZ_PAYLOAD"

    routes = {
        (api_origin, "GET", "/api/v2/jobs/job_307/outputs/motion?format=json"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/api-v2/motion.json?sig=1")]
        ),
        (cos_origin, "GET", "/api-v2/motion.json?sig=1"): _FakeResponse(
            200, json.dumps(motion_doc).encode()
        ),
        (api_origin, "GET", "/api/v2/jobs/job_307/outputs/motion?format=npz"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/api-v2/motion.npz?sig=2")]
        ),
        (cos_origin, "GET", "/api-v2/motion.npz?sig=2"): _FakeResponse(200, npz_bytes),
        (api_origin, "GET", "/api/v2/jobs/job_307/outputs/semantics"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/api-v2/semantics.json?sig=3")]
        ),
        (cos_origin, "GET", "/api-v2/semantics.json?sig=3"): _FakeResponse(
            200, json.dumps(sem_doc).encode()
        ),
        (api_origin, "GET", "/api/v2/jobs/job_307/outputs/receipt"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/api-v2/receipt.json?sig=4")]
        ),
        (cos_origin, "GET", "/api-v2/receipt.json?sig=4"): _FakeResponse(
            200, json.dumps(rcpt_doc).encode()
        ),
        (api_origin, "GET", "/api/v2/jobs/job_http/outputs/semantics"): _FakeResponse(
            307, b"", [("Location", "http://evil.example.com/payload.json")]
        ),
        (api_origin, "GET", "/api/v2/jobs/job_creds/outputs/semantics"): _FakeResponse(
            307, b"", [("Location", "https://user:secret@cos.example.com/payload.json")]
        ),
        (api_origin, "GET", "/api/v2/jobs/job_loop/outputs/semantics"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/hop1")]
        ),
        (cos_origin, "GET", "/hop1"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/hop2")]
        ),
        (cos_origin, "GET", "/hop2"): _FakeResponse(
            307, b"", [("Location", f"{cos_origin}/hop3")]
        ),
    }
    recorded: list[dict[str, object]] = []

    def _fake_connect(
        origin: str, ca_file: str | None = None, timeout: float = 120.0
    ) -> _RecordingConnection:
        assert timeout == 120.0
        return _RecordingConnection(origin, ca_file, routes, recorded)

    client = V2Client("secret-api-key", url=api_origin, ca="/tmp/custom-ca.pem")
    with mock.patch("anneal.v2.connect", side_effect=_fake_connect):
        assert client.download_motion("job_307", output_format="json") == motion_doc
        assert client.download_motion("job_307", output_format="npz") == npz_bytes
        assert client.download_semantics("job_307") == sem_doc
        assert client.download_receipt("job_307") == rcpt_doc

        # Verify Authorization and custom CA are sent ONLY to the API origin, NEVER to COS.
        api_calls = [c for c in recorded if c["origin"] == api_origin]
        cos_calls = [c for c in recorded if c["origin"] == cos_origin]
        assert len(api_calls) == 4
        assert len(cos_calls) == 4
        for call in api_calls:
            assert call["headers"]["authorization"] == "Bearer secret-api-key"  # type: ignore[index]
            assert call["ca_file"] == "/tmp/custom-ca.pem"
        for call in cos_calls:
            assert "authorization" not in call["headers"]  # type: ignore[operator]
            assert call["ca_file"] is None

        # Insecure external HTTP redirect, credentialed URL, and >2 redirect hops must all fail closed.
        with pytest.raises(ClientError, match="non-HTTPS"):
            client.download_semantics("job_http")
        with pytest.raises(ClientError, match="credentials"):
            client.download_semantics("job_creds")
        with pytest.raises(ClientError, match="maximum redirect"):
            client.download_semantics("job_loop")


def test_v2_client_https_connection_forwards_custom_timeout() -> None:
    """Custom V2Client(timeout=...) must reach http.client.HTTPSConnection on HTTPS origins."""
    from anneal import transport

    captured: list[dict[str, object]] = []

    class _SpyHTTPSConnection:
        def __init__(self, host: str, port: int, *, context: object, timeout: float) -> None:
            self.closed = False
            captured.append({"host": host, "port": port, "context": context, "timeout": timeout})

        def connect(self) -> None:
            captured[-1]["connected"] = True

        def close(self) -> None:
            self.closed = True

    client = V2Client(
        "secret-api-key",
        url="https://anneal.example.com",
        ca="/tmp/custom-ca.pem",
        timeout=600.0,
    )
    with (
        mock.patch("anneal.transport.ssl.create_default_context", return_value="ctx") as mock_ctx,
        mock.patch("anneal.transport.http.client.HTTPSConnection", side_effect=_SpyHTTPSConnection),
    ):
        # API origin uses custom CA and forwards timeout=600.0
        conn_api = client._open_connection("https://anneal.example.com", use_custom_ca=True)
        assert isinstance(conn_api, _SpyHTTPSConnection)
        assert captured[-1]["host"] == "anneal.example.com"
        assert captured[-1]["port"] == 443
        assert captured[-1]["timeout"] == 600.0
        assert captured[-1]["connected"] is True
        mock_ctx.assert_called_with(cafile="/tmp/custom-ca.pem")

        # External COS origin omits custom CA but still forwards timeout=600.0
        conn_cos = client._open_connection(
            "https://bucket.cos.ap-beijing.myqcloud.com",
            use_custom_ca=False,
        )
        assert isinstance(conn_cos, _SpyHTTPSConnection)
        assert captured[-1]["host"] == "bucket.cos.ap-beijing.myqcloud.com"
        assert captured[-1]["timeout"] == 600.0
        mock_ctx.assert_called_with(cafile=None)

        # Direct transport.connect() keeps default timeout=120 when omitted
        conn_default = transport.connect("https://anneal.example.com")
        assert isinstance(conn_default, _SpyHTTPSConnection)
        assert captured[-1]["timeout"] == 120


@pytest.mark.parametrize("bad_timeout", [0, -10, False, True, float("nan"), float("inf")])
def test_v2_client_and_connect_reject_invalid_timeout(bad_timeout: object) -> None:
    from anneal import transport

    with pytest.raises(ClientError, match="timeout"):
        V2Client("secret-api-key", timeout=bad_timeout)  # type: ignore[arg-type]
    with pytest.raises(ClientError, match="timeout"):
        transport.connect("https://anneal.example.com", timeout=bad_timeout)  # type: ignore[arg-type]


def test_v2_wait_job_polls_until_completed_settled_and_outputs_ready(monkeypatch) -> None:
    from anneal import v2 as v2_mod

    snapshots = [
        {
            "schema": "anneal.job.v2",
            "job_id": "job_wait",
            "status": "succeeded",
            "progress": {"stage": "finalizing", "percent": 95},
            "billing": {"status": "reserved"},
            "outputs": {
                "motion_url": "/api/v2/jobs/job_wait/outputs/motion",
                "semantics_url": "/api/v2/jobs/job_wait/outputs/semantics",
                "receipt_url": "/api/v2/jobs/job_wait/outputs/receipt",
            },
        },
        {
            "schema": "anneal.job.v2",
            "job_id": "job_wait",
            "status": "succeeded",
            "progress": {"stage": "completed", "percent": 100},
            "billing": {"status": "reserved"},
            "outputs": {
                "motion_url": "/api/v2/jobs/job_wait/outputs/motion",
                "semantics_url": "/api/v2/jobs/job_wait/outputs/semantics",
                "receipt_url": "/api/v2/jobs/job_wait/outputs/receipt",
            },
        },
        {
            "schema": "anneal.job.v2",
            "job_id": "job_wait",
            "status": "succeeded",
            "progress": {"stage": "completed", "percent": 100},
            "billing": {"status": "settled"},
            "outputs": {
                "motion_url": None,
                "semantics_url": "/api/v2/jobs/job_wait/outputs/semantics",
                "receipt_url": "/api/v2/jobs/job_wait/outputs/receipt",
            },
        },
        {
            "schema": "anneal.job.v2",
            "job_id": "job_wait",
            "status": "succeeded",
            "progress": {"stage": "completed", "percent": 100},
            "billing": {"status": "settled"},
            "outputs": {
                "motion_url": "/api/v2/jobs/job_wait/outputs/motion",
                "semantics_url": "/api/v2/jobs/job_wait/outputs/semantics",
                "receipt_url": "/api/v2/jobs/job_wait/outputs/receipt",
            },
        },
    ]
    client = V2Client("secret-api-key")
    monkeypatch.setattr(client, "get_job", mock.Mock(side_effect=snapshots))
    monkeypatch.setattr(v2_mod.time, "sleep", lambda _s: None)
    result = client.wait_job("job_wait", interval=0.01, timeout=10.0)
    assert result == snapshots[-1]
    assert client.get_job.call_count == len(snapshots)

    # Demo free jobs also finish once completed and outputs-ready
    demo_doc = dict(snapshots[-1], billing={"status": "demo_free"})
    monkeypatch.setattr(client, "get_job", mock.Mock(return_value=demo_doc))
    assert client.wait_job("job_wait", interval=0.01, timeout=10.0) == demo_doc
