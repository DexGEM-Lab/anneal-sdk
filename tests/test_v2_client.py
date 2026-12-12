"""Tests for Anneal API v2 SDK client, CLI subcommands, and v2 rendering label adapters."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import anneal
from anneal.rendering import labels as render_labels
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

    def _fake_connect(_origin: str, ca_file: str | None = None) -> _FakeConnection:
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
