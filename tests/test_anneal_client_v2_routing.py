"""Tests for AnnealClient V2-first job status/wait/results/download routing (anneal-sdk#5)."""

from __future__ import annotations

from test_ego_anno import network  # noqa: F401 — pytest fixture registration

import hashlib
import json
from pathlib import Path
from unittest import mock

import pytest

import anneal
from anneal import ClientError, cli, client as client_mod
from test_ego_anno import COS_HOST, JOB, Response, WEB_KEY, fields, wire


def _v2_job_doc(
    *,
    status: str = "succeeded",
    stage: str = "completed",
    billing_status: str = "settled",
    outputs: dict[str, str | None] | None = None,
    error: dict[str, object] | None = None,
) -> dict[str, object]:
    if outputs is None:
        if status == "succeeded":
            outputs = {
                "motion_url": f"/api/v2/jobs/{JOB}/outputs/motion",
                "semantics_url": f"/api/v2/jobs/{JOB}/outputs/semantics",
                "receipt_url": f"/api/v2/jobs/{JOB}/outputs/receipt",
            }
        elif status in ("failed", "canceled"):
            outputs = {
                "motion_url": None,
                "semantics_url": None,
                "receipt_url": f"/api/v2/jobs/{JOB}/outputs/receipt",
            }
        else:
            outputs = {
                "motion_url": None,
                "semantics_url": None,
                "receipt_url": None,
            }
    return {
        "schema": "anneal.job.v2",
        "job_id": JOB,
        "status": status,
        "camera_mode": "monocular",
        "created_at": "2026-12-15T12:00:00Z",
        "updated_at": "2026-12-15T12:00:10Z",
        "metadata": {},
        "progress": {"stage": stage, "percent": 100 if status == "succeeded" else 50},
        "billing": {
            "status": billing_status,
            "estimated_billable_sec": 2.0,
            "settled_billable_sec": 2.0 if billing_status == "settled" else 0.0,
            "refunded_sec": 2.0 if billing_status == "refunded" else 0.0,
        },
        "outputs": outputs,
        "error": error,
    }


def test_status_queries_v2_first_and_falls_back_to_v1_only_on_404(network):  # noqa: F811
    queues, opened = network
    v2_doc = _v2_job_doc(status="running", stage="processing", billing_status="reserved")
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(v2_doc).encode())]
    api = anneal.AnnealClient(WEB_KEY)
    assert api.status(JOB) == v2_doc
    assert len(opened) == 1
    assert opened[0][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}")

    # 404 on v2 falls back cleanly to legacy v1
    v1_doc = {"status": "succeeded", "result_available": True, "stages": {"ar": "succeeded", "dm": "succeeded"}}
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(v1_doc).encode()),
    ]
    assert api.status(JOB) == v1_doc
    assert opened[1][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}")
    assert opened[2][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{JOB}")

    # Non-404 (401) must NOT fall back to v1
    queues["anneal.dex-gem.com"] = [Response(401, b'{"error":{"code":"unauthorized"}}')]
    with pytest.raises(ClientError) as exc_info:
        api.status(JOB)
    assert exc_info.value.status == 401
    assert len(opened) == 4


def test_wait_polls_v2_until_completed_and_settled(network, monkeypatch):  # noqa: F811
    queues, opened = network
    snapshots = [
        _v2_job_doc(status="queued", stage="queued", billing_status="reserved"),
        _v2_job_doc(status="preprocessing", stage="preprocessing", billing_status="reserved"),
        _v2_job_doc(status="running", stage="processing", billing_status="reserved"),
        # Succeeded status while still finalizing / unsettled must keep polling
        _v2_job_doc(status="succeeded", stage="finalizing", billing_status="reserved"),
        _v2_job_doc(status="succeeded", stage="completed", billing_status="reserved"),
        _v2_job_doc(
            status="succeeded",
            stage="completed",
            billing_status="settled",
            outputs={"motion_url": None, "semantics_url": None, "receipt_url": f"/api/v2/jobs/{JOB}/outputs/receipt"},
        ),
        _v2_job_doc(status="succeeded", stage="completed", billing_status="settled"),
    ]
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(doc).encode()) for doc in snapshots]
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)
    api = anneal.AnnealClient(WEB_KEY)
    final = api.wait(JOB, interval=0.1)
    assert final == snapshots[-1]
    assert len(opened) == len(snapshots)
    assert all(conn.writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}") for _, conn, _ in opened)


def test_wait_accepts_v2_demo_free_and_rejects_bool_interval(monkeypatch):
    api = anneal.AnnealClient(WEB_KEY)
    demo_done = _v2_job_doc(status="succeeded", stage="completed", billing_status="demo_free")
    monkeypatch.setattr(api, "status", mock.Mock(return_value=demo_done))
    assert api.wait(JOB, interval=0.1) == demo_done

    for bad_interval in (True, False, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ClientError):
            api.wait(JOB, interval=bad_interval)


@pytest.mark.parametrize(
    ("terminal_status", "error_obj", "expected_code"),
    [
        (
            "failed",
            {"code": "unsupported_video_rotation", "message": "Rotate video upright first.", "retryable": False},
            "unsupported_video_rotation",
        ),
        ("canceled", None, None),
    ],
)
def test_wait_raises_client_error_on_v2_failed_and_canceled(
    network, terminal_status, error_obj, expected_code  # noqa: F811
):
    queues, _ = network
    doc = _v2_job_doc(
        status=terminal_status,
        stage=terminal_status,
        billing_status="refunded",
        error=error_obj,
    )
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(doc).encode())]
    api = anneal.AnnealClient(WEB_KEY)
    with pytest.raises(ClientError, match=f"status={terminal_status}") as exc_info:
        api.wait(JOB, interval=0.1)
    assert exc_info.value.code == expected_code
    if expected_code:
        assert expected_code in str(exc_info.value)


def test_v2_results_download_and_download_all_follow_unsigned_307_without_auth_leak(
    network, tmp_path: Path  # noqa: F811
):
    queues, opened = network
    v2_doc = _v2_job_doc(status="succeeded", stage="completed", billing_status="settled")
    motion_bytes = b'{"schema":"anneal.motion.v2","num_frames":31}'
    semantics_bytes = b'{"schema":"anneal.semantics.v2","activities":[]}'
    receipt_bytes = b'{"schema":"anneal.receipt.v2","status":"succeeded"}'
    cos_motion = f"https://{COS_HOST}/api-v2/{JOB}/motion.json?X-Amz-Signature=abc"
    cos_semantics = f"https://{COS_HOST}/api-v2/{JOB}/semantics.json?X-Amz-Signature=def"
    cos_receipt = f"https://{COS_HOST}/api-v2/{JOB}/receipt.json?X-Amz-Signature=ghi"

    api = anneal.AnnealClient(WEB_KEY)

    # 1. results() lists V2 outputs directly from GET /api/v2/jobs/{id}
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(v2_doc).encode())]
    listing = api.results(JOB)
    assert listing == {
        "files": [
            {"name": "motion.json", "path": "outputs/motion"},
            {"name": "semantics.json", "path": "outputs/semantics"},
            {"name": "receipt.json", "path": "outputs/receipt"},
        ],
        "next": "",
    }

    # 2. download() fetches /outputs/receipt over 307 COS redirect (no X-Content-Sha256 header)
    queues["anneal.dex-gem.com"] = [Response(307, headers={"Location": cos_receipt})]
    queues[COS_HOST] = [Response(200, receipt_bytes, length=len(receipt_bytes))]
    rcpt_file = tmp_path / "receipt_single.json"
    api.download(JOB, rcpt_file)
    assert rcpt_file.read_bytes() == receipt_bytes

    # 3. download_all() fetches motion.json, semantics.json, receipt.json once (no duplicate e2e-receipt.json)
    queues["anneal.dex-gem.com"] = [
        Response(200, json.dumps(v2_doc).encode()),
        Response(307, headers={"Location": cos_motion}),
        Response(307, headers={"Location": cos_semantics}),
        Response(307, headers={"Location": cos_receipt}),
    ]
    queues[COS_HOST] = [
        Response(200, motion_bytes, length=len(motion_bytes)),
        Response(200, semantics_bytes, length=len(semantics_bytes)),
        Response(200, receipt_bytes, length=len(receipt_bytes)),
    ]
    bundle_dir = tmp_path / "v2_bundle"
    files = api.download_all(JOB, str(bundle_dir))
    assert set(files) == {"motion.json", "semantics.json", "receipt.json"}
    assert (bundle_dir / "motion.json").read_bytes() == motion_bytes
    assert (bundle_dir / "semantics.json").read_bytes() == semantics_bytes
    assert (bundle_dir / "receipt.json").read_bytes() == receipt_bytes

    # Verify Authorization never leaves to COS across all redirect downloads
    cos_conns = [conn for host, conn, _ in opened if host == COS_HOST]
    assert len(cos_conns) == 4
    for conn in cos_conns:
        assert fields(conn) == {}
        assert WEB_KEY.encode() not in wire(conn)


def test_v2_download_artifact_supports_npz_optional_sha_and_rejects_unsafe_redirect(
    network, tmp_path: Path  # noqa: F811
):
    queues, opened = network
    npz_bytes = b"PK\x03\x04NPZ_DATA"
    npz_sha = hashlib.sha256(npz_bytes).hexdigest()
    cos_npz = f"https://{COS_HOST}/api-v2/{JOB}/motion.npz?X-Amz-Signature=xyz"

    api = anneal.AnnealClient(WEB_KEY)
    queues["anneal.dex-gem.com"] = [Response(307, headers={"Location": cos_npz})]
    queues[COS_HOST] = [Response(200, npz_bytes, length=len(npz_bytes))]
    npz_dest = tmp_path / "motion.npz"
    api.download_artifact(JOB, "motion.npz", npz_dest, sha256=npz_sha, expected_bytes=len(npz_bytes))
    assert npz_dest.read_bytes() == npz_bytes
    assert opened[0][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}/outputs/motion?format=npz")

    # Unsafe non-HTTPS redirect is rejected without modifying existing destination file
    existing = tmp_path / "keep.json"
    existing.write_bytes(b"existing-content")
    queues["anneal.dex-gem.com"] = [Response(307, headers={"Location": "http://evil.invalid/leak"})]
    with pytest.raises(ClientError, match="non-HTTPS"):
        api.download(JOB, existing)
    assert existing.read_bytes() == b"existing-content"

    # Embedded credentials in redirect URL rejected
    queues["anneal.dex-gem.com"] = [Response(307, headers={"Location": "https://user:pass@evil.invalid/leak"})]
    with pytest.raises(ClientError, match="credentials"):
        api.download(JOB, existing)
    assert existing.read_bytes() == b"existing-content"


def test_v2_download_falls_back_to_v1_result_on_404(network, tmp_path: Path):  # noqa: F811
    queues, opened = network
    legacy_receipt = b'{"schema":"cosmos-kit-e2e-receipt/v1","status":"succeeded"}'
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, legacy_receipt, length=len(legacy_receipt)),
    ]
    dest = tmp_path / "legacy_receipt.json"
    anneal.AnnealClient(WEB_KEY).download(JOB, dest)
    assert dest.read_bytes() == legacy_receipt
    assert opened[0][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}/outputs/receipt")
    assert opened[1][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{JOB}/result")


def test_v2_failed_job_download_all_fetches_receipt_only(network, tmp_path: Path):  # noqa: F811
    queues, _ = network
    failed_doc = _v2_job_doc(
        status="failed",
        stage="failed",
        billing_status="refunded",
        error={"code": "unsupported_video_rotation", "message": "Rotate first.", "retryable": False},
    )
    receipt_bytes = b'{"schema":"anneal.receipt.v2","status":"failed"}'
    cos_receipt = f"https://{COS_HOST}/api-v2/{JOB}/receipt.json?X-Amz-Signature=fail"
    queues["anneal.dex-gem.com"] = [
        Response(200, json.dumps(failed_doc).encode()),
        Response(307, headers={"Location": cos_receipt}),
    ]
    queues[COS_HOST] = [Response(200, receipt_bytes, length=len(receipt_bytes))]
    out_dir = tmp_path / "failed_bundle"
    files = anneal.AnnealClient(WEB_KEY).download_all(JOB, str(out_dir))
    assert set(files) == {"receipt.json"}
    assert (out_dir / "receipt.json").read_bytes() == receipt_bytes


def test_v2_in_progress_job_download_all_raises_outputs_not_ready(network, tmp_path: Path):  # noqa: F811
    queues, _ = network
    running_doc = _v2_job_doc(status="running", stage="processing", billing_status="reserved")
    queues["anneal.dex-gem.com"] = [
        Response(200, json.dumps(running_doc).encode()),
        Response(200, json.dumps(running_doc).encode()),
    ]
    out_dir = tmp_path / "running_bundle"
    with pytest.raises(ClientError, match="outputs are not ready") as exc_info:
        anneal.AnnealClient(WEB_KEY).download_all(JOB, str(out_dir))
    assert exc_info.value.code == "outputs_not_ready"
    assert list(out_dir.iterdir()) == []


def test_capabilities_prefers_v2_with_v1_404_fallback(network):  # noqa: F811
    queues, opened = network
    v2_caps = {"api_version": "v2", "limits": {"max_duration_sec": 600}}
    queues["anneal.dex-gem.com"] = [Response(200, json.dumps(v2_caps).encode())]
    api = anneal.AnnealClient(WEB_KEY)
    assert api.capabilities() == v2_caps
    assert opened[0][1].writes[0] == ("request", "GET", "/api/v2/capabilities")

    v1_caps = {"window": {"max_frames": 241}}
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(v1_caps).encode()),
    ]
    assert api.capabilities() == v1_caps
    assert opened[1][1].writes[0] == ("request", "GET", "/api/v2/capabilities")
    assert opened[2][1].writes[0] == ("request", "GET", "/api/v1/annotation-jobs/capabilities")


def test_cli_top_level_status_and_wait_work_on_v2_jobs(network, monkeypatch, capsys):  # noqa: F811
    queues, _ = network
    monkeypatch.setenv("ANNEAL_API_KEY", WEB_KEY)
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)
    v2_done = _v2_job_doc(status="succeeded", stage="completed", billing_status="settled")
    queues["anneal.dex-gem.com"] = [
        Response(200, json.dumps(v2_done).encode()),
        Response(200, json.dumps(v2_done).encode()),
    ]
    assert cli.main(["status", JOB]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "anneal.job.v2"
    assert cli.main(["wait", JOB, "--interval", "0.1"]) == 0
    assert json.loads(capsys.readouterr().out)["billing"]["status"] == "settled"
