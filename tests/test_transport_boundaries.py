"""Fail-closed and recovery boundaries independent of live infrastructure."""
from test_ego_anno import network  # noqa: F401 — pytest fixture registration

import hashlib
import io
from unittest import mock

import pytest

from ego_anno import ClientError, EgoAnnoClient
from ego_anno import client, transport
from test_ego_anno import (Connection, Response, JOB, IDEM, WEB_KEY, COS_HOST,
                          DOWNLOAD_URL)


def test_control_json_is_bounded_and_malformed_shapes_fail():
    for raw in (b"[]", b"null", b"not json", b"[" * 5000):
        with pytest.raises(ClientError, match="JSON object"):
            transport.read_json(Response(200, raw))
    with mock.patch.object(transport, "MAX_RESPONSE_BYTES", 8):
        with pytest.raises(ClientError, match="exceeds"):
            transport.read_json(Response(200, b'{"too":"long"}'))


def test_lease_response_duplicate_location_or_overlong_head_is_rejected():
    for head in (b"HTTP/1.1 307 Redirect\r\nLocation: first\r\nLocation: second\r\n\r\n",
                 b"HTTP/1.1 307 " + b"x" * transport.MAX_HEAD_BYTES + b"\r\n"):
        conn = Connection()
        conn.makefile = lambda mode: io.BytesIO(head)
        with pytest.raises(ClientError):
            transport.lease_response(conn)
        assert not conn.writes


def test_interrupted_empty_lease_response_is_retryable_not_body_fallback():
    conn = Connection()
    conn.makefile = lambda mode: io.BytesIO(b"")
    import http.client
    with pytest.raises(http.client.RemoteDisconnected):
        transport.lease_response(conn)
    assert not conn.writes


def test_retry_limit_stays_bounded_and_error_text_is_not_reflected(monkeypatch, capsys):
    monkeypatch.setattr(transport, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    operation = mock.Mock(side_effect=OSError(WEB_KEY + DOWNLOAD_URL))
    with pytest.raises(ClientError, match="retry limit reached"):
        transport.with_retries(operation)
    assert operation.call_count == 3
    output = capsys.readouterr()
    assert WEB_KEY not in output.out + output.err and DOWNLOAD_URL not in output.out + output.err


def test_web_result_307_retries_truncation_with_fresh_owner_grant_atomically(network, tmp_path):  # noqa: F811 — imported pytest fixture
    queues, opened = network
    data = b"verified combined receipt"
    sha = hashlib.sha256(data).hexdigest()
    grant = {"Location": DOWNLOAD_URL, "X-Content-Bytes": str(len(data)), "X-Content-Sha256": sha}
    queues["anneal.dex-gem.com"] = [Response(307, headers=grant), Response(307, headers=grant)]
    queues[COS_HOST] = [Response(200, data[:3], length=len(data)), Response(200, data, length=len(data))]
    destination = tmp_path / "receipt.json"
    destination.write_bytes(b"old")
    replace = client.os.replace
    def atomic(source, target):
        assert destination.read_bytes() == b"old"
        replace(source, target)
    with mock.patch.object(client.os, "replace", side_effect=atomic):
        EgoAnnoClient(WEB_KEY).download(JOB, destination)
    assert destination.read_bytes() == data
    assert list(tmp_path.iterdir()) == [destination]
    assert len(opened) == 4
    assert opened[0][1].writes[0] == ("request", "GET", "/api/v1/annotation-jobs/" + JOB + "/result")
    assert all(not any(w[:2] == ("header", "Authorization") for w in c.writes)
               for host, c, _ in opened if host == COS_HOST)


def test_native_index_rejects_unsafe_files_and_url_cursors():
    api = EgoAnnoClient(WEB_KEY)
    for document in ({"files": [{"name": "../escape", "bytes": 2}]},
                     {"files": [{"name": "safe.json", "bytes": -1}]},
                     {"files": [], "next": "https://other.invalid/cursor"}):
        with mock.patch.object(api, "_json", return_value=document):
            with pytest.raises(ClientError):
                api.results(IDEM)


def test_public_native_artifact_requires_307_not_body_proxy(network, tmp_path):  # noqa: F811 — imported pytest fixture
    queues, opened = network
    queues["anneal.dex-gem.com"] = [Response(200, b"unexpected proxy bytes")]
    output = tmp_path / "old.json"
    output.write_bytes(b"old")
    with pytest.raises(ClientError, match="required 307"):
        EgoAnnoClient(WEB_KEY).download_artifact(IDEM, "native.json", output)
    assert output.read_bytes() == b"old" and len(opened) == 1
