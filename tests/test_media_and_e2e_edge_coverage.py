"""Offline media boundaries: all process entry points are replaced per test."""
import io
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import pytest

from ego_anno import e2e, media
from ego_anno.transport import ClientError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external process")
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(media.shutil, "which", lambda name: None)


@pytest.mark.parametrize("raw,expected", [(None, None), (True, None), (1, Fraction(1)),
    (-2.5, Fraction(-5, 2)), (" -3/2 ", Fraction(-3, 2)), ("N/A", None),
    ("0/0", None), (float("inf"), None), ({}, None), ("bad", None), (Fraction(2), Fraction(2))])
def test_signed_fraction(raw, expected):
    assert media._parse_signed_fraction(raw) == expected


@pytest.mark.parametrize("raw", [None, True, {}, "bad", "nan", "inf"])
def test_invalid_numeric_metadata(raw):
    assert media._parse_finite_float(raw) is None
    assert media._parse_positive_float(raw) is None
    assert media._parse_int(raw) is None
    assert media._parse_positive_int(raw) is None


@pytest.mark.parametrize("raw,expected", [("30000/1001", Fraction(30000, 1001)),
    ("0/0", None), ("-1", None), ("", None), (3, None), ("bad", None)])
def test_fps_fraction(raw, expected):
    assert media._parse_fraction(raw) == expected


@pytest.mark.parametrize("tail,limit,expected", [(False, 3, b"abc"), (True, 3, b"def"), (True, 0, b"")])
def test_pipe_capture_caps(tail, limit, expected):
    state, killed = {}, []
    media._drain_pipe(io.BytesIO(b"abcdef"), limit, state, keep_tail=tail,
                      on_overflow=lambda: killed.append(True))
    assert state == {"data": expected, "overflow": True}
    assert bool(killed) is (not tail)


@pytest.mark.parametrize("timeout", [False, True])
def test_bounded_process_timeout_and_diagnostics(monkeypatch, timeout):
    class Process:
        stdout = io.BytesIO(b"123456")
        stderr = io.BytesIO(b"old diagnostic:END")
        killed = False
        waits = 0

        def kill(self):
            self.killed = True

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1 and test_timeout:
                raise subprocess.TimeoutExpired("fake", timeout)
            return 0

        def poll(self):
            return 0
    test_timeout = timeout
    process = Process()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: process)
    code, out, err, expired, overflow = media._run_bounded_command(
        ["fake"], stdout_limit=3, stderr_limit=3, timeout=0.01)
    assert (out, err, expired, overflow) == (b"123", b"END", timeout, True)
    assert code is (None if timeout else 0)
    assert process.killed


@pytest.mark.parametrize("result,error", [((0, b"{}", b"", False, False), ""),
    ((0, b"[]", b"", False, False), "probe_json_invalid"),
    ((0, b"\xff", b"", False, False), "probe_json_invalid"),
    ((1, b"", b"bad", False, False), "bad"),
    ((1, b"", b"", False, False), "ffprobe exited with code 1"),
    ((None, b"", b"", True, False), "probe_timed_out"),
    ((0, b"", b"", False, True), "probe_metadata_too_large")])
def test_probe_error_envelopes(monkeypatch, result, error):
    monkeypatch.setattr(media, "_run_bounded_command", lambda *a, **k: result)
    parsed, reason = media._run_bounded_json_probe(["fake"], 10, capture_stderr=True)
    assert reason == error
    assert parsed == ({} if not error else None)


@pytest.mark.parametrize("rotation", [90, -90, 180])
def test_stream_metadata_fallbacks(monkeypatch, tmp_path, rotation):
    path = tmp_path / "odd.mp4"
    path.write_bytes(b"fake")
    data = {"streams": [{"width": 641, "height": 481, "avg_frame_rate": "15/1",
        "time_base": "1/1000", "duration_ts": "3000", "start_pts": "-100",
        "side_data_list": [{"rotation": rotation}], "tags": {"rotate": 42}}]}
    monkeypatch.setattr(media, "_run_bounded_json_probe", lambda *a, **k: (data, ""))
    info = media.probe_stream(path, "fake")
    assert (info.width, info.height, info.duration_sec) == (641, 481, 3)
    assert info.start_time_frac == Fraction(-1, 10)
    assert info.rotation == rotation % 360
    assert info.effective_fps == 15


def test_stream_rotation_zero_side_data_does_not_mask_tags_rotate(monkeypatch, tmp_path):
    """Cross-repo alignment (cosmos-dgl#160): side_data rotation=0 must not mask non-zero tags.rotate."""
    path = tmp_path / "conflict.mp4"
    path.write_bytes(b"fake")
    data = {"streams": [{"width": 640, "height": 480, "avg_frame_rate": "15/1",
        "time_base": "1/1000", "duration_ts": "3000", "start_pts": "0",
        "side_data_list": [{"rotation": 0}], "tags": {"rotate": 90}}]}
    monkeypatch.setattr(media, "_run_bounded_json_probe", lambda *a, **k: (data, ""))
    info = media.probe_stream(path, "fake")
    assert info.rotation == 90

    data_zero = {"streams": [{"width": 640, "height": 480, "avg_frame_rate": "15/1",
        "time_base": "1/1000", "duration_ts": "3000", "start_pts": "0",
        "side_data_list": [{"rotation": 0}], "tags": {"rotate": 0}}]}
    monkeypatch.setattr(media, "_run_bounded_json_probe", lambda *a, **k: (data_zero, ""))
    assert media.probe_stream(path, "fake").rotation == 0


@pytest.mark.parametrize("key", media._STEREO_MATCH_KEYS)
def test_stereo_desync_each_contract_field(key):
    left = dict.fromkeys(media._STEREO_MATCH_KEYS, 1)
    assert media._stereo_strict_match(left, left.copy())
    right = {**left, key: 2}
    assert not media._stereo_strict_match(left, right)


@pytest.mark.parametrize("stdout,expected", [(b"-fps_mode mode\n", ["-fps_mode", "passthrough"]),
    (b"-vsync mode\n", ["-vsync", "passthrough"]), (b"nothing", None)])
def test_e2e_capability_fallback(monkeypatch, stdout, expected):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=stdout, stderr=b"", returncode=0))
    if expected is None:
        with pytest.raises(ClientError, match="neither"):
            e2e.passthrough_args("fake")
    else:
        assert e2e.passthrough_args("fake") == expected


@pytest.mark.parametrize("data,message", [({}, "no video"), ({"streams": [{}]}, "video size"),
    ({"streams": [{"width": 640, "height": 800, "tags": {"rotate": 42}}]}, "rotation")])
def test_e2e_bad_probe(monkeypatch, data, message):
    monkeypatch.setattr(e2e, "_probe_json", lambda *a: data)
    with pytest.raises(ClientError, match=message):
        e2e.probe_source("fake", "video")


@pytest.mark.parametrize("frames,message", [([], "no decodable"), ([{}], "without timestamps"),
    ([{"best_effort_timestamp_time": "1"}] * 2, "non-increasing")])
def test_e2e_timestamp_errors(monkeypatch, frames, message):
    monkeypatch.setattr(e2e, "_probe_json", lambda *a: {"frames": frames})
    with pytest.raises(ClientError, match=message):
        e2e.probe_timestamps("fake", "video")


def test_e2e_rotation_geometry_and_selection(monkeypatch):
    monkeypatch.setattr(e2e, "_probe_json", lambda *a: {"streams": [{"width": 801,
        "height": 641, "avg_frame_rate": "0/0", "r_frame_rate": "30/1",
        "side_data_list": [{"rotation": -90}]}], "format": {"duration": "3"}})
    assert e2e.probe_source("fake", "video") == e2e.Source(641, 801, 30, 3)
    geometry = e2e.output_geometry(641, 801)
    assert geometry == e2e.Geometry(640, 800, False)
    assert "crop=640:800:0:0" in e2e.video_filter([0, 2, 4], 641, 801, geometry)
    assert e2e.nearest_indices([0, 2 / 15], 3) == [0, 0, 1]
    with pytest.raises(ClientError, match="empty"):
        e2e.video_filter([], 641, 801, geometry)


@pytest.mark.parametrize("output,code,message", [(b"bad", 0, "unparseable"),
    (b"{}", 1, "ffprobe failed")])
def test_e2e_probe_failure(monkeypatch, output, code, message):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=output, stderr=b"x" * 5000, returncode=code))
    with pytest.raises(ClientError, match=message) as caught:
        e2e._probe_json("fake", [])
    assert len(str(caught.value)) < 2100


def test_missing_tools_and_spawn_errors(monkeypatch):
    assert media.find_ffmpeg_tools() == (None, None)
    with pytest.raises(ClientError, match="not found"):
        e2e.require_tools()
    def missing(*a, **k):
        raise OSError("missing executable")
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(ClientError, match="cannot run"):
        e2e._probe_json("fake", [])
    with pytest.raises(ClientError, match="cannot inspect"):
        e2e.passthrough_args("fake")
    monkeypatch.setattr(media, "_run_bounded_command", missing)
    assert media._run_bounded_json_probe(["fake"], 10) == (None, "missing executable")


@pytest.mark.parametrize("initial,replacement", [("-fps_mode", "-vsync"), ("-vsync", "-fps_mode")])
def test_transcode_retries_only_unsupported_option(monkeypatch, tmp_path, initial, replacement):
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    output.write_bytes(b"partial")
    monkeypatch.setattr(media, "_CFR_FLAG_CACHE", {})
    monkeypatch.setattr(media, "_cfr_mode_flag", lambda name: [initial, "cfr"])
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1:
            return 1, b"", f"Unrecognized option '{initial[1:]}'".encode(), False, False
        assert not output.exists()
        output.write_bytes(b"encoded")
        return 0, b"", b"", False, False
    monkeypatch.setattr(media, "_run_bounded_command", run)
    media._transcode_to_15fps_cfr(source, output, "fake", threads=2)
    assert initial in commands[0]
    assert replacement in commands[1]
    assert media._CFR_FLAG_CACHE["fake"] == [replacement, "cfr"]
    assert output.read_bytes() == b"encoded"


@pytest.mark.parametrize("result,message", [((0, b"", b"", True, False), "timed out"),
    ((1, b"", b"first\nlast diagnostic", False, False), "last diagnostic"),
    ((0, b"", b"", False, False), "empty file")])
def test_transcode_failure_envelopes(monkeypatch, tmp_path, result, message):
    monkeypatch.setattr(media, "_cfr_mode_flag", lambda name: ["-fps_mode", "cfr"])
    monkeypatch.setattr(media, "_run_bounded_command", lambda *a, **k: result)
    with pytest.raises(media.MediaNormalizationError, match=message) as caught:
        media._transcode_to_15fps_cfr(tmp_path / "in", tmp_path / "out", "fake", threads=1)
    assert caught.value.code == "video_normalization_failed"


def test_e2e_preprocess_orchestrates_exact_selection(monkeypatch, tmp_path):
    source = tmp_path / "input.mov"
    source.write_bytes(b"video")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(e2e, "require_tools", lambda: ("probe", "encode"))
    monkeypatch.setattr(e2e, "probe_source", lambda *a: e2e.Source(641, 801, 15, None))
    monkeypatch.setattr(e2e, "probe_timestamps", lambda *a: [i / 15 for i in range(31)])
    calls = []
    monkeypatch.setattr(e2e, "transcode", lambda *args: calls.append(args))
    monkeypatch.setattr(e2e, "verify_output", lambda *args: calls.append(args))
    prepared = e2e.preprocess(source, work)
    assert (prepared.num_frames, prepared.width, prepared.height, prepared.camera) == (31, 640, 800, None)
    assert calls[0][3] == list(range(31))
    assert calls[1][2] == 31
    assert prepared.path.endswith("input.mp4")


@pytest.mark.parametrize("payload", [[], {"source_size_wh": [True, 640], "source_K": []},
    {"source_size_wh": [640, 640], "source_K": [[1, 0, 0], [0, float("inf"), 0], [0, 0, 1]]}])
def test_camera_payload_rejection(payload):
    with pytest.raises(ClientError, match="camera"):
        e2e.load_camera(payload)
