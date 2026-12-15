"""Tests for SDK v0.7.0 CLI ergonomics, unified job_id artifacts, intrinsics helper, and README CLI parity."""
from test_ego_anno import network  # noqa: F401 — pytest fixture registration

import hashlib
import json
from pathlib import Path
import re
import shlex
from unittest import mock
import uuid

import pytest

import ego_anno
from ego_anno import cli
from ego_anno.client import load_intrinsics

from test_ego_anno import COS_HOST, DOWNLOAD_URL, IDEM, JOB, Response, WEB_KEY, fields, videos  # noqa: F401

README_PATH = Path(__file__).resolve().parents[1] / "README.md"


def test_load_intrinsics_accepts_direct_matrix_and_camera_json_formats(tmp_path):
    direct = {"fx": 689.1, "fy": 689.2, "cx": 799.5, "cy": 600.5, "image_size": [1600, 1200]}
    matrix_k = {"K": [[689.1, 0.0, 799.5], [0.0, 689.2, 600.5], [0.0, 0.0, 1.0]], "image_size": [1600, 1200]}
    camera_json = {"source_K": [[689.1, 0.0, 799.5], [0.0, 689.2, 600.5], [0.0, 0.0, 1.0]], "source_size_wh": [1600, 1200]}
    expected = {"fx": 689.1, "fy": 689.2, "cx": 799.5, "cy": 600.5, "model": "pinhole", "image_size": [1600, 1200]}

    for idx, payload in enumerate((direct, matrix_k, camera_json)):
        path = tmp_path / f"intr_{idx}.json"
        path.write_text(json.dumps(payload))
        assert load_intrinsics(path) == expected
        assert load_intrinsics(payload) == expected

    # Reject bad skew, negative focal length, out-of-bounds principal point, bad model
    for bad in (
        {"fx": -1, "fy": 100, "cx": 50, "cy": 50, "image_size": [100, 100]},
        {"fx": 100, "fy": 100, "cx": 120, "cy": 50, "image_size": [100, 100]},
        {"K": [[100, 1, 50], [0, 100, 50], [0, 0, 1]], "image_size": [100, 100]},
        {"fx": 100, "fy": 100, "cx": 50, "cy": 50, "image_size": [100, 100], "model": "fisheye"},
    ):
        with pytest.raises(ego_anno.ClientError):
            load_intrinsics(bad)


def test_results_and_download_artifact_prefer_job_id_artifacts_with_404_fallback(network, tmp_path):  # noqa: F811 — imported pytest fixture
    queues, opened = network
    listing = {
        "job_id": JOB,
        "upload_id": IDEM,
        "files": [
            {"name": "dm-native-result.json", "path": "dm/native-result.json", "bytes": 12, "sha256": "a" * 64},
            {"name": "ar-wgo.json", "path": "ar/wgo.json", "bytes": 8, "sha256": "b" * 64},
        ],
    }
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(listing).encode()),
    ]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    out = api.results(JOB)
    assert out == {"files": listing["files"], "next": ""}
    assert opened[0][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{JOB}")
    assert opened[1][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{JOB}/artifacts")

    # 404 fallback to legacy /uploads/{upload_id}/results
    legacy = {"files": [{"name": "dm-native-result.json", "bytes": 12, "sha256": "a" * 64}], "next": ""}
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(legacy).encode()),
    ]
    assert api.results(IDEM) == legacy
    assert opened[2][1].writes[0] == ("request", "GET", f"/api/v2/jobs/{IDEM}")
    assert opened[3][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{IDEM}/artifacts")
    assert opened[4][1].writes[0] == ("request", "GET", f"/uploads/{IDEM}/results")

    # Slash artifact path accepted via /artifacts/dm/native-result.json
    payload = b'{"ok":true}'
    sha = hashlib.sha256(payload).hexdigest()
    queues["anneal.dex-gem.com"] = [
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(payload)), "X-Content-Sha256": sha}),
    ]
    queues[COS_HOST] = [Response(200, payload, length=len(payload))]
    dest = tmp_path / "dm.json"
    api.download_artifact(JOB, "dm/native-result.json", dest)
    assert dest.read_bytes() == payload
    assert opened[5][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{JOB}/artifacts/dm/native-result.json")

    # 404 fallback on download_artifact when passing legacy upload_id
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(payload)), "X-Content-Sha256": sha}),
    ]
    queues[COS_HOST] = [Response(200, payload, length=len(payload))]
    dest2 = tmp_path / "dm2.json"
    api.download_artifact(IDEM, "dm-native-result.json", dest2)
    assert dest2.read_bytes() == payload
    assert opened[7][1].writes[0] == ("request", "GET", f"/api/v1/annotation-jobs/{IDEM}/artifacts/dm-native-result.json")
    assert opened[8][1].writes[0] == ("request", "GET", f"/uploads/{IDEM}/results/dm-native-result.json")


def test_download_all_fetches_receipt_and_all_listed_artifacts(network, tmp_path):  # noqa: F811 — imported pytest fixture
    queues, _ = network
    receipt = b'{"schema":"cosmos-kit-e2e-receipt/v1","status":"succeeded"}'
    dm = b'{"schema":"cosmos-handhead-window/v1"}'
    ar = b'[{"start_sec":0,"end_sec":1,"subtask":"fold"}]'
    receipt_sha = hashlib.sha256(receipt).hexdigest()
    dm_sha = hashlib.sha256(dm).hexdigest()
    ar_sha = hashlib.sha256(ar).hexdigest()
    listing = {
        "job_id": JOB,
        "upload_id": IDEM,
        "files": [
            {"name": "dm-native-result.json", "path": "dm/native-result.json", "bytes": len(dm), "sha256": dm_sha},
            {"name": "ar-wgo.json", "path": "ar/wgo.json", "bytes": len(ar), "sha256": ar_sha},
        ],
    }
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(listing).encode()),
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(receipt)), "X-Content-Sha256": receipt_sha}),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(dm)), "X-Content-Sha256": dm_sha}),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(ar)), "X-Content-Sha256": ar_sha}),
    ]
    queues[COS_HOST] = [
        Response(200, receipt, length=len(receipt)),
        Response(200, dm, length=len(dm)),
        Response(200, ar, length=len(ar)),
    ]
    out_dir = tmp_path / "bundle"
    files = ego_anno.EgoAnnoClient(WEB_KEY).download_all(JOB, str(out_dir))
    assert set(files) == {"e2e-receipt.json", "dm-native-result.json", "ar-wgo.json"}
    assert (out_dir / "e2e-receipt.json").read_bytes() == receipt
    assert (out_dir / "dm-native-result.json").read_bytes() == dm
    assert (out_dir / "ar-wgo.json").read_bytes() == ar


def test_download_all_includes_optional_ar_activities_when_listed(network, tmp_path):  # noqa: F811 — imported pytest fixture
    queues, opened = network
    receipt = b'{"schema":"cosmos-kit-e2e-receipt/v1","status":"succeeded"}'
    dm = b'{"schema":"cosmos-handhead-window/v1"}'
    ar = b'[{"start_sec":0,"end_sec":1,"subtask":"fold"}]'
    act = b'{"schema":"anneal.ar.activities.v1","grammar":"hier_linear_v1","activities":[{"label":"fold cloth","start_sec":0.0,"end_sec":1.0,"segment_start":0,"segment_end":0}],"raw_text":""}'
    receipt_sha = hashlib.sha256(receipt).hexdigest()
    dm_sha = hashlib.sha256(dm).hexdigest()
    ar_sha = hashlib.sha256(ar).hexdigest()
    act_sha = hashlib.sha256(act).hexdigest()
    listing = {
        "job_id": JOB,
        "upload_id": IDEM,
        "files": [
            {"name": "dm-native-result.json", "path": "dm/native-result.json", "bytes": len(dm), "sha256": dm_sha},
            {"name": "ar-wgo.json", "path": "ar/wgo.json", "bytes": len(ar), "sha256": ar_sha},
            {"name": "ar-activities.json", "path": "ar/activities.json", "bytes": len(act), "sha256": act_sha},
        ],
    }
    queues["anneal.dex-gem.com"] = [
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(200, json.dumps(listing).encode()),
        Response(404, b'{"error":{"code":"not_found"}}'),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(receipt)), "X-Content-Sha256": receipt_sha}),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(dm)), "X-Content-Sha256": dm_sha}),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(ar)), "X-Content-Sha256": ar_sha}),
        Response(307, headers={"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(act)), "X-Content-Sha256": act_sha}),
    ]
    queues[COS_HOST] = [
        Response(200, receipt, length=len(receipt)),
        Response(200, dm, length=len(dm)),
        Response(200, ar, length=len(ar)),
        Response(200, act, length=len(act)),
    ]
    out_dir = tmp_path / "bundle_act"
    files = ego_anno.EgoAnnoClient(WEB_KEY).download_all(JOB, str(out_dir))
    assert set(files) == {"e2e-receipt.json", "dm-native-result.json", "ar-wgo.json", "ar-activities.json"}
    assert (out_dir / "ar-activities.json").read_bytes() == act
    api_requests = [conn.writes[0] for host, conn, _ in opened if host == "anneal.dex-gem.com"]
    assert ("request", "GET", f"/api/v1/annotation-jobs/{JOB}/artifacts/ar-activities.json") in api_requests


def test_cli_intrinsics_and_download_all_wiring(monkeypatch):
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        assert cli.main(["submit", "--input-mode", "mono", "--left", "clip.mp4", "--intrinsics", "intr.json"]) == 0
        assert constructor.return_value.submit_e2e.call_args.kwargs["intrinsics"] == "intr.json"

        assert cli.main(["download", JOB, "--all", "-o", "./out_dir"]) == 0
        constructor.return_value.download_all.assert_called_once_with(JOB, "./out_dir")

    # --intrinsics forbidden on stereo or together with --params
    for bad in (
        ["submit", "--left", "l", "--right", "r", "--calibration", "c", "--intrinsics", "intr.json"],
        ["submit", "--input-mode", "mono", "--left", "l", "--params", "p.json", "--intrinsics", "intr.json"],
    ):
        with pytest.raises(SystemExit) as err:
            cli.main(bad)
        assert err.value.code == 2


def test_every_cli_example_in_readme_parses_cleanly(monkeypatch):
    """Argparse smoke test: every ego-anno / anneal command in packages/client/README.md must parse cleanly."""
    text = README_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL)
    commands = []
    for block in blocks:
        joined = block.replace("\\\n", " ")
        for raw_line in joined.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = shlex.split(line)
            if tokens and tokens[0] in ("ego-anno", "anneal"):
                commands.append(tokens)
    assert len(commands) >= 12, f"expected >= 12 CLI examples in README.md, found {len(commands)}"

    env_subs = {
        "$JOB_ID": str(uuid.uuid4()),
        "$UPLOAD_ID": str(uuid.uuid4()),
        "$BODY_SHA256": "a" * 64,
    }
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)

    with mock.patch.object(cli, "EgoAnnoClient") as constructor, \
         mock.patch("ego_anno.rendering.render_result", return_value=Path("out.mp4")), \
         mock.patch("ego_anno.rendering.render_video_result", return_value=Path("out.mp4")):
        inst = constructor.return_value
        inst.status.return_value = {"status": "succeeded"}
        inst.results.return_value = {"files": [], "next": ""}
        inst.upload_status.return_value = {"status": "succeeded"}
        inst.finalize_upload.return_value = {"annotation_job_id": env_subs["$JOB_ID"]}
        inst.v2.submit.return_value = {"job_id": env_subs["$JOB_ID"], "status": "succeeded"}
        inst.v2.get_job.return_value = {"job_id": env_subs["$JOB_ID"], "status": "succeeded"}
        inst.v2.wait_job.return_value = {"job_id": env_subs["$JOB_ID"], "status": "succeeded"}
        inst.v2.cancel_job.return_value = {"job_id": env_subs["$JOB_ID"], "status": "canceled"}
        inst.v2.download_motion.return_value = {"schema": "anneal.motion.v2"}
        inst.v2.download_semantics.return_value = {"schema": "anneal.semantics.v2"}
        inst.v2.download_receipt.return_value = {"schema": "anneal.receipt.v2"}
        for tokens in commands:
            argv = [env_subs.get(tok, tok) for tok in tokens[1:]]
            if argv in (["--help"], ["--version"], ["-V"]):
                with pytest.raises(SystemExit) as exc:
                    cli.main(argv)
                assert exc.value.code == 0, f"README command failed --help/--version: {tokens}"
            else:
                code = cli.main(argv)
                assert code == 0, f"README command failed to parse/dispatch: {tokens}"



def test_readme_documents_pure_v2_v110_contract_without_legacy_terms():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "Anneal client 1.1.1" in readme
    assert "anneal-1.1.1-py3-none-any.whl" in readme
    assert "/api/v2/skill.md" in readme
    assert "/api/v2/openapi.json" in readme
    assert "307 Temporary Redirect" in readme
    assert "v1.0.x" in readme
    assert "pip install --upgrade" in readme
    for forbidden in (
        "16s",
        "16.067",
        "240",
        "241",
        "--auto-chunk",
        "ego-anno",
        "cos-redirect-v1",
        "/v1/openapi.json",
        "/api/v1/annotation-jobs",
    ):
        assert forbidden not in readme, f"Forbidden legacy token in README.md: {forbidden!r}"
    assert re.search(r"\b(?:ar|dm)\b", readme, re.IGNORECASE) is None
