"""Tests for SDK v0.8.0 arbitrary-FPS normalization, --version, and timestamp-aligned local render."""
from __future__ import annotations

import errno
from fractions import Fraction
from test_ego_anno import network  # noqa: F401 — pytest fixture registration

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from unittest import mock

import pytest

import ego_anno
from ego_anno import MediaNormalizationError, cli, media
from ego_anno.transport import Multipart

from test_ego_anno import (  # noqa: F401
    COS_HOST,
    IDEM,
    JOB,
    WEB_KEY,
    Response,
    finalized,
    lease,
    
    wire,
)

HAS_FFMPEG_TOOLS = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG_TOOLS, reason="ffmpeg and ffprobe required on PATH")


def _make_cfr_mp4(path: Path, *, fps: str, duration: float, size: str = "160x120", color: str = "navy",
                  timescale: int | None = None) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    cmd = [
        ffmpeg, "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={size}:r={fps}",
        "-t", f"{duration:.6f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
    ]
    if timescale is not None:
        cmd.extend(["-video_track_timescale", str(timescale)])
    cmd.extend(["-movflags", "+faststart", "-an", str(path)])
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert completed.returncode == 0, completed.stderr
    return path


def _make_vfr_mp4(path: Path, *, size: str = "160x120") -> Path:
    """Create a real VFR MP4 (~3.0s) by shifting timestamps non-uniformly."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    cfr_flag = media._cfr_mode_flag(ffmpeg)
    vfr_flag = ["-fps_mode", "vfr"] if cfr_flag[0] == "-fps_mode" else ["-vsync", "vfr"]
    # Alternate 20fps and 40fps pacing over 3 seconds using setpts expression -> true VFR
    cmd = [
        ffmpeg, "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", f"color=c=teal:s={size}:r=30",
        "-t", "3.0",
        "-vf", "setpts='if(lt(mod(N,2),1),PTS,PTS+0.015/TB)'",
        *vfr_flag,
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-an", str(path),
    ]
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert completed.returncode == 0, completed.stderr
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_version_flags(capsys):
    for flag in ("--version", "-V"):
        with pytest.raises(SystemExit) as exc:
            cli.main([flag])
        assert exc.value.code == 0
        out = capsys.readouterr().out.strip()
        assert out == f"anneal {ego_anno.__version__}" == "anneal 1.1.1"


def test_cli_normalize_flags_and_mutual_exclusion(monkeypatch):
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        assert cli.main(["submit", "--input-mode", "mono", "--left", "clip.mp4"]) == 0
        kwargs = constructor.return_value.submit_e2e.call_args.kwargs
        assert kwargs["normalize_fps"] is True
        assert kwargs["save_normalized_dir"] is None

        assert cli.main(["submit", "--input-mode", "mono", "--left", "clip.mp4", "--no-normalize-fps"]) == 0
        kwargs = constructor.return_value.submit_e2e.call_args.kwargs
        assert kwargs["normalize_fps"] is False
        assert kwargs["save_normalized_dir"] is None

        assert cli.main([
            "submit", "--input-mode", "mono", "--left", "clip.mp4", "--save-normalized-dir", "./norm_out"
        ]) == 0
        kwargs = constructor.return_value.submit_e2e.call_args.kwargs
        assert kwargs["normalize_fps"] is True
        assert kwargs["save_normalized_dir"] == "./norm_out"

    with pytest.raises(SystemExit) as exc:
        cli.main([
            "submit", "--input-mode", "mono", "--left", "clip.mp4",
            "--no-normalize-fps", "--save-normalized-dir", "./norm_out",
        ])
    assert exc.value.code == 2


def test_missing_ffmpeg_graceful_fallback(tmp_path, monkeypatch):
    clip = tmp_path / "raw.mp4"
    clip.write_bytes(b"original-raw-bytes")
    monkeypatch.setattr(media, "find_ffmpeg_tools", lambda: (None, None))
    err = io.StringIO()
    res = media.normalize_for_submit(clip, input_mode="mono", stderr=err)
    assert res.left == clip
    assert res.right is None
    assert res.reencoded is False
    assert res.skipped_reason == "ffmpeg_unavailable"
    assert "ffmpeg/ffprobe not found" in err.getvalue()
    assert clip.read_bytes() == b"original-raw-bytes"


@requires_ffmpeg
def test_corrupt_file_rejected_when_normalize_enabled(tmp_path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"definitely-not-a-valid-mp4-container")
    with pytest.raises(MediaNormalizationError) as exc:
        media.normalize_for_submit(bad, input_mode="mono")
    assert exc.value.code == "video_normalization_failed"


@requires_ffmpeg
def test_15fps_cfr_fast_path_zero_reencode_byte_identical(tmp_path):
    clip = _make_cfr_mp4(tmp_path / "native15.mp4", fps="15", duration=3.0, timescale=15360)
    before_sha = _sha256(clip)
    err = io.StringIO()
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must not transcode 15fps CFR")):
        res = media.normalize_for_submit(clip, input_mode="mono", stderr=err)
    assert res.reencoded is False
    assert res.temp_dir is None
    assert res.left == clip
    assert _sha256(res.left) == before_sha
    assert res.views[0].frame_count == 45
    assert err.getvalue() == ""

    # Stereo fast path: identical 15fps CFR pair -> zero re-encoding
    clip_r = tmp_path / "native15_right.mp4"
    shutil.copyfile(clip, clip_r)
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must not transcode stereo 15fps")):
        res_stereo = media.normalize_for_submit(clip, clip_r, input_mode="stereo", stderr=err)
    assert res_stereo.reencoded is False
    assert res_stereo.left == clip and res_stereo.right == clip_r
    assert _sha256(res_stereo.left) == before_sha and _sha256(res_stereo.right) == before_sha


@requires_ffmpeg
@pytest.mark.parametrize("fps_expr", ["30", "60", "24", "30000/1001"])
def test_arbitrary_fps_auto_normalizes_to_strict_15fps_cfr(tmp_path, fps_expr):
    src = _make_cfr_mp4(tmp_path / f"clip_{fps_expr.replace('/', '_')}.mp4", fps=fps_expr, duration=3.0)
    err = io.StringIO()
    with media.normalize_for_submit(src, input_mode="mono", stderr=err) as res:
        assert res.reencoded is True
        assert res.temp_dir is not None and res.temp_dir.is_dir()
        assert res.left != src and res.left.is_file()
        strict = media._probe_strict_cfr_15(res.left, shutil.which("ffprobe"))
        assert strict is not None and strict["valid_preflight"] is True
        assert strict["frame_count"] == 45
        assert "-> 15 fps CFR" in err.getvalue()
        temp_dir = res.temp_dir
    assert not temp_dir.exists()


@requires_ffmpeg
def test_low_fps_upsample_emits_warning_and_normalizes(tmp_path):
    src = _make_cfr_mp4(tmp_path / "clip_10fps.mp4", fps="10", duration=3.0)
    err = io.StringIO()
    with media.normalize_for_submit(src, input_mode="mono", stderr=err) as res:
        assert res.reencoded is True
        strict = media._probe_strict_cfr_15(res.left, shutil.which("ffprobe"))
        assert strict is not None and strict["valid_preflight"] is True
        assert 44 <= strict["frame_count"] <= 46
        stderr_out = err.getvalue()
        assert "duplicate frames" in stderr_out
        assert "-> 15 fps CFR" in stderr_out


@requires_ffmpeg
def test_vfr_auto_normalizes_to_strict_15fps_cfr(tmp_path):
    src = _make_vfr_mp4(tmp_path / "vfr_clip.mp4")
    err = io.StringIO()
    with media.normalize_for_submit(src, input_mode="mono", stderr=err) as res:
        assert res.reencoded is True
        strict = media._probe_strict_cfr_15(res.left, shutil.which("ffprobe"))
        assert strict is not None and strict["valid_preflight"] is True
        assert 31 <= strict["frame_count"] <= 241


@requires_ffmpeg
def test_stereo_parallel_normalization_and_mismatch_rejection(tmp_path):
    left = _make_cfr_mp4(tmp_path / "left_30.mp4", fps="30", duration=3.0, color="blue")
    right = _make_cfr_mp4(tmp_path / "right_30.mp4", fps="30", duration=3.0, color="green")
    err = io.StringIO()
    with media.normalize_for_submit(left, right, input_mode="stereo", stderr=err) as res:
        assert res.reencoded is True
        assert res.left.is_file() and res.right is not None and res.right.is_file()
        assert res.views[0].frame_count == res.views[1].frame_count == 45
        ffprobe = shutil.which("ffprobe")
        sl = media._probe_strict_cfr_15(res.left, ffprobe)
        sr = media._probe_strict_cfr_15(res.right, ffprobe)
        assert sl is not None and sr is not None
        assert sl["valid_preflight"] and sr["valid_preflight"]
        assert media._stereo_strict_match(sl, sr)

    # Resolution mismatch rejected upfront before transcode
    bad_res = _make_cfr_mp4(tmp_path / "right_320.mp4", fps="30", duration=3.0, size="320x240")
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError) as exc:
            media.normalize_for_submit(left, bad_res, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"

    # Duration mismatch > 0.05s rejected upfront before transcode
    bad_dur = _make_cfr_mp4(tmp_path / "right_4s.mp4", fps="30", duration=4.0)
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError) as exc:
            media.normalize_for_submit(left, bad_dur, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"


@requires_ffmpeg
@pytest.mark.parametrize("bad_fps", ["2", "240"])
def test_extreme_fps_rejected_before_show_frames_or_transcode(tmp_path, bad_fps):
    src = _make_cfr_mp4(tmp_path / f"clip_{bad_fps}fps.mp4", fps=bad_fps, duration=3.0)
    with mock.patch.object(media, "_probe_strict_cfr_15", side_effect=AssertionError("must not run -show_frames")), \
         mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must not transcode")):
        with pytest.raises(MediaNormalizationError) as exc:
            media.normalize_for_submit(src, input_mode="mono")
    assert exc.value.code == "unsupported_source_fps"
    assert "unsupported_source_fps" in str(exc.value)
    assert "5–120 fps" in str(exc.value)


@requires_ffmpeg
@pytest.mark.parametrize("duration", [1.0, 17.5])
def test_duration_out_of_range_rejected_without_truncation(tmp_path, duration):
    src = _make_cfr_mp4(tmp_path / f"clip_{duration}s.mp4", fps="30", duration=duration)
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError) as exc:
            media.normalize_for_submit(src, input_mode="mono")
    assert exc.value.code == "unsupported_video_frame_count"
    assert "never silently truncates" in str(exc.value)


@requires_ffmpeg
def test_submit_mono_no_normalize_and_save_normalized_dir(tmp_path, network):  # noqa: F811 — imported pytest fixture
    queues, opened = network
    src = _make_cfr_mp4(tmp_path / "clip_30fps.mp4", fps="30", duration=3.0)
    src_bytes = src.read_bytes()

    # 1) normalize_fps=False uploads exact original 30fps bytes
    boundary = "ego-anno-" + IDEM.replace("-", "")
    expected_raw = Multipart(
        [("params", '{"input_mode":"mono","seed":951267612}')],
        [("left", src, "application/octet-stream")],
        boundary=boundary,
    )
    raw_sha = expected_raw.sha256
    expected_raw.close()
    queues["anneal.dex-gem.com"] = [lease(), finalized(raw_sha)]
    queues[COS_HOST] = [Response(200)]
    api = ego_anno.EgoAnnoClient(WEB_KEY)
    assert api.submit_mono(src, idempotency_key=IDEM, normalize_fps=False) == JOB
    cos_payload = wire(opened[1][1])
    assert src_bytes in cos_payload

    # 2) save_normalized_dir keeps normalized 15fps CFR MP4 and uploads normalized bytes
    saved_dir = tmp_path / "saved_norm"
    queues["anneal.dex-gem.com"] = [lease(), Response(200, b"{}")]
    queues[COS_HOST] = [Response(200)]
    # Dynamically echo back the submitted SHA from finalize request
    def _echo_finalize(conn):
        req_body = json.loads(wire(conn))
        return finalized(req_body["sha256"])
    queues["anneal.dex-gem.com"][1] = _echo_finalize
    assert api.submit_mono(src, idempotency_key=IDEM, save_normalized_dir=saved_dir) == JOB
    saved_files = list(saved_dir.glob("*.mp4"))
    assert len(saved_files) == 1
    strict = media._probe_strict_cfr_15(saved_files[0], shutil.which("ffprobe"))
    assert strict is not None and strict["valid_preflight"] is True
    assert strict["frame_count"] == 45
    cos_norm_payload = wire([c for h, c, _ in opened if h == COS_HOST][-1])
    assert saved_files[0].read_bytes() in cos_norm_payload


@requires_ffmpeg
@pytest.mark.parametrize("video_fps,camera_known", [(30, True), (60, False)])
def test_render_timestamp_aligned_arbitrary_fps_and_mismatch_rejection(tmp_path, video_fps, camera_known):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from ego_anno.rendering import render_video_result
    from test_native_window_rendering import _window_doc

    # 3.0s clip -> 45 frames at 15fps; 90 frames at 30fps or 180 frames at 60fps
    n_15 = 45
    video_path = _make_cfr_mp4(tmp_path / f"orig_{video_fps}fps.mp4", fps=str(video_fps), duration=3.0, size="320x240")
    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_window_doc(num_frames=n_15, camera_known=camera_known, receipt_num_frames=241)))
    labels_path = tmp_path / "ar-wgo.json"
    labels_path.write_text(json.dumps([
        {"start_sec": 0.0, "end_sec": 1.5, "subtask": "Reach for object."},
        {"start_sec": 1.5, "end_sec": 3.0, "subtask": "Lift object."},
    ]))

    out_path = tmp_path / f"rendered_{video_fps}fps.mp4"
    produced = render_video_result(
        result_path, video_path, out_path, width=640, height=360, labels=labels_path
    )
    assert produced == out_path.resolve()
    assert out_path.is_file() and out_path.stat().st_size > 1000

    cap = cv2.VideoCapture(str(out_path))
    try:
        assert cap.isOpened()
        out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_fps = float(cap.get(cv2.CAP_PROP_FPS))
        assert abs(out_fps - video_fps) <= 0.1
        assert abs(out_frames - 3 * video_fps) <= 1
    finally:
        cap.release()

    # Wrong resolution must still be rejected when camera_known=True
    if camera_known:
        bad_size = _make_cfr_mp4(tmp_path / "wrong_res.mp4", fps="30", duration=3.0, size="640x480")
        with pytest.raises(ego_anno.ClientError, match="no implicit resizing"):
            render_video_result(result_path, bad_size, tmp_path / "fail_res.mp4", width=640, height=360)

    # Genuinely mismatched duration (6.0s vs 3.0s) must still be rejected
    bad_dur = _make_cfr_mp4(tmp_path / "wrong_dur.mp4", fps="30", duration=6.0, size="320x240")
    with pytest.raises(ego_anno.ClientError, match="duration"):
        render_video_result(result_path, bad_dur, tmp_path / "fail_dur.mp4", width=640, height=360)


# --- Comprehensive regression tests for review findings #1..#6 ---


@requires_ffmpeg
def test_save_normalized_dir_rejects_cross_eye_input_overwrite(tmp_path):
    """Blocking #1: stereo save_dir check must validate against BOTH left and right inputs."""
    save_dir = tmp_path / "norm"
    save_dir.mkdir()
    left = _make_cfr_mp4(tmp_path / "clip.mp4", fps="30", duration=3.0, color="blue")
    # Put right eye inside save_dir with the exact filename left would publish to!
    right = _make_cfr_mp4(save_dir / "left_clip_15fps.mp4", fps="30", duration=3.0, color="green")
    right_sha_before = _sha256(right)

    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail before transcode")):
        with pytest.raises(MediaNormalizationError, match="overwrite source file") as exc:
            media.normalize_for_submit(left, right, input_mode="stereo", save_dir=save_dir)
    assert exc.value.code == "video_normalization_failed"
    assert _sha256(right) == right_sha_before


@requires_ffmpeg
def test_save_normalized_dir_fails_closed_on_existing_and_rolls_back_stereo(tmp_path):
    """Blocking #1: pre-existing files never clobbered; stereo publish rolls back on late collision."""
    save_dir = tmp_path / "norm"
    save_dir.mkdir()
    left = _make_cfr_mp4(tmp_path / "left_a.mp4", fps="30", duration=3.0, color="blue")
    existing = save_dir / "left_left_a_15fps.mp4"
    existing.write_bytes(b"precious-existing-bytes")

    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError, match="already exists") as exc:
            media.normalize_for_submit(left, input_mode="mono", save_dir=save_dir)
    assert exc.value.code == "video_normalization_failed"
    assert existing.read_bytes() == b"precious-existing-bytes"
    assert not list(save_dir.glob(".ego-anno-norm-*"))

    # Late race on stereo right destination: left must be rolled back cleanly
    save_dir2 = tmp_path / "norm_stereo_race"
    save_dir2.mkdir()
    right = _make_cfr_mp4(tmp_path / "right_a.mp4", fps="30", duration=3.0, color="green")
    race_right = save_dir2 / "right_right_a_15fps.mp4"
    real_publish = media._publish_atomic_no_overwrite
    calls = {"n": 0}

    def _racy_publish(staged: Path, dest: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            # Another process created right_dest right before our second link!
            race_right.write_bytes(b"winner-right-bytes")
        real_publish(staged, dest)

    with mock.patch.object(media, "_publish_atomic_no_overwrite", side_effect=_racy_publish):
        with pytest.raises(MediaNormalizationError, match="already exists"):
            media.normalize_for_submit(left, right, input_mode="stereo", save_dir=save_dir2)
    assert not (save_dir2 / "left_left_a_15fps.mp4").exists(), "left publish must be rolled back"
    assert race_right.read_bytes() == b"winner-right-bytes"
    assert not list(save_dir2.glob(".ego-anno-norm-*"))


@requires_ffmpeg
def test_save_normalized_dir_concurrent_race_no_clobber(tmp_path):
    """Blocking #1: concurrent submits to the same save_dir cannot clobber each other."""
    save_dir = tmp_path / "shared_norm"
    save_dir.mkdir()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    clip_a = _make_cfr_mp4(dir_a / "same.mp4", fps="30", duration=3.0, color="red")
    clip_b = _make_cfr_mp4(dir_b / "same.mp4", fps="30", duration=3.0, color="blue")

    barrier = threading.Barrier(2)
    real_publish = media._publish_atomic_no_overwrite

    def _sync_publish(staged: Path, dest: Path) -> None:
        barrier.wait(timeout=15)
        real_publish(staged, dest)

    outcomes: list[tuple[str, object]] = []
    lock = threading.Lock()

    def _worker(src: Path) -> None:
        try:
            res = media.normalize_for_submit(src, input_mode="mono", save_dir=save_dir, stderr=io.StringIO())
            with lock:
                outcomes.append(("ok", res))
        except MediaNormalizationError as exc:
            with lock:
                outcomes.append(("err", exc))

    with mock.patch.object(media, "_publish_atomic_no_overwrite", side_effect=_sync_publish):
        t1 = threading.Thread(target=_worker, args=(clip_a,))
        t2 = threading.Thread(target=_worker, args=(clip_b,))
        t1.start()
        t2.start()
        t1.join(timeout=60)
        t2.join(timeout=60)

    assert len(outcomes) == 2
    oks = [val for kind, val in outcomes if kind == "ok"]
    errs = [val for kind, val in outcomes if kind == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert "already exists" in str(errs[0])
    winner = oks[0]
    strict = media._probe_strict_cfr_15(winner.left, shutil.which("ffprobe"))
    assert strict is not None and strict["valid_preflight"] is True
    assert not list(save_dir.glob(".ego-anno-norm-*"))


def test_transcode_command_includes_security_and_geometry_flags(tmp_path):
    """Blocking #2 & #4 + Polish: verify security/geometry flags and decode/filter/encode thread caps."""
    src = tmp_path / "-leading-dash.mp4"
    dst = tmp_path / "out.mp4"
    cmd = media._build_transcode_command("/usr/bin/ffmpeg", src, dst, threads=2, cfr_flag=["-fps_mode", "cfr"])
    idx_i = cmd.index("-i")
    assert "-protocol_whitelist" in cmd[:idx_i]
    assert cmd[cmd.index("-protocol_whitelist") + 1] == "file,pipe"
    assert "-noautorotate" not in cmd[:idx_i]
    assert "-metadata:s:v:0" in cmd[idx_i:]
    assert cmd[cmd.index("-metadata:s:v:0") + 1] == "rotate="
    assert "-n" in cmd[:idx_i]
    assert "-y" not in cmd
    assert cmd[idx_i + 1] == str(src.resolve())
    assert cmd[idx_i + 1].startswith("/") or ":" in cmd[idx_i + 1]
    assert "-map" in cmd[idx_i:]
    assert cmd[cmd.index("-map") + 1] == "0:v:0"
    # Threads capped for decode (before -i), filter graph (-filter_threads), and libx264 encode (after -i)
    pre_i = cmd[:idx_i]
    post_i = cmd[idx_i:]
    assert "-threads" in pre_i and pre_i[pre_i.index("-threads") + 1] == "2"
    assert "-filter_threads" in post_i and post_i[post_i.index("-filter_threads") + 1] == "2"
    assert "-threads" in post_i and post_i[post_i.index("-threads") + 1] == "2"
    # Opt-out bake_rotation=False preserves -noautorotate without rotate= strip
    cmd_no_bake = media._build_transcode_command(
        "/usr/bin/ffmpeg", src, dst, threads=2, cfr_flag=["-fps_mode", "cfr"], bake_rotation=False
    )
    assert "-noautorotate" in cmd_no_bake[:cmd_no_bake.index("-i")]
    assert "-metadata:s:v:0" not in cmd_no_bake


@requires_ffmpeg
def test_multi_video_stream_transcodes_v0_only(tmp_path):
    """Blocking #2: multi-video-stream container must transcode exact v:0 stream."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    v0 = _make_cfr_mp4(tmp_path / "v0.mp4", fps="30", duration=3.0, size="160x120", color="navy")
    v1 = _make_cfr_mp4(tmp_path / "v1.mp4", fps="30", duration=3.0, size="320x240", color="green")
    multi = tmp_path / "multi_stream.mp4"
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-i", str(v0), "-i", str(v1),
            "-map", "0:v:0", "-map", "1:v:0", "-c", "copy",
            str(multi),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    with media.normalize_for_submit(multi, input_mode="mono", stderr=io.StringIO()) as res:
        assert res.reencoded is True
        assert res.views[0].width == 160 and res.views[0].height == 120


@requires_ffmpeg
def test_display_rotation_baked_upright_uncalibrated_and_calibrated_or_mismatch_rejected(tmp_path):
    """Option A: uncalibrated mono bakes upright to 0 deg; stereo mismatch/calibrated rotated rejected."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    base = _make_cfr_mp4(tmp_path / "base_30.mp4", fps="30", duration=3.0, size="160x120", color="blue")
    rot90 = tmp_path / "rot90_30.mp4"
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-display_rotation:v:0", "90",
            "-i", str(base), "-c", "copy", str(rot90),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    info = media.probe_stream(rot90, shutil.which("ffprobe"))
    assert (info.width, info.height) == (160, 120)
    assert info.rotation == 90

    # Uncalibrated mono bakes upright (160x120 rot90 -> 120x160 rot0) and clears metadata
    with media.normalize_for_submit(rot90, input_mode="mono", stderr=io.StringIO()) as res:
        assert res.reencoded is True
        assert (res.views[0].width, res.views[0].height) == (120, 160)
        strict = media._probe_strict_cfr_15(res.left, shutil.which("ffprobe"))
        assert strict is not None and strict["valid_preflight"] is True
        assert (strict["width"], strict["height"]) == (120, 160)
        assert strict["rotation"] == 0

    # Calibrated mono or IMU with non-zero rotation must fail upfront with unsupported_video_rotation
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError) as exc_cal:
            media.normalize_for_submit(rot90, input_mode="mono", has_calibration=True)
    assert exc_cal.value.code == "unsupported_video_rotation"

    # Stereo with mismatched display rotation metadata (90 vs 0) must fail upfront
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError, match="rotation") as exc:
            media.normalize_for_submit(rot90, base, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"

    # Stereo with matching non-zero rotation (90 vs 90) must fail upfront with unsupported_video_rotation
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail upfront")):
        with pytest.raises(MediaNormalizationError) as exc_st:
            media.normalize_for_submit(rot90, rot90, input_mode="stereo")
    assert exc_st.value.code == "unsupported_video_rotation"


@requires_ffmpeg
def test_odd_dimensions_rejected_upfront_before_ffmpeg(tmp_path):
    """Blocking #2: odd width/height rejected cleanly before libx264 yuv420p fails cryptically."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    odd_clip = tmp_path / "odd_161x120.mp4"
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=161x120:r=30,format=yuv444p",
            "-t", "3.0", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv444p",
            "-an", str(odd_clip),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    info = media.probe_stream(odd_clip, shutil.which("ffprobe"))
    assert (info.width, info.height) == (161, 120)
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must reject upfront")):
        with pytest.raises(MediaNormalizationError, match="even width and height.*yuv420p") as exc:
            media.normalize_for_submit(odd_clip, input_mode="mono")
    assert exc.value.code == "video_normalization_failed"


@requires_ffmpeg
def test_stereo_start_time_offset_rejected_and_shared_offset_accepted(tmp_path):
    """Blocking #3: reject relative L/R start-time offset > 5ms; allow shared non-zero offset."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None

    def _make_offset_clip(dst: Path, offset_sec: float, color: str) -> Path:
        completed = subprocess.run(
            [
                ffmpeg, "-v", "error", "-nostdin", "-y",
                "-f", "lavfi", "-i", f"color=c={color}:s=160x120:r=30",
                "-t", "3.0", "-output_ts_offset", f"{offset_sec:.6f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-an", str(dst),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert completed.returncode == 0, completed.stderr
        return dst

    left_0 = _make_offset_clip(tmp_path / "l0.mp4", 0.0, "blue")
    right_05 = _make_offset_clip(tmp_path / "r05.mp4", 0.5, "green")
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must reject upfront")):
        with pytest.raises(MediaNormalizationError, match="start times differ") as exc:
            media.normalize_for_submit(left_0, right_05, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"

    # Shared non-zero start offset (both start at 2.500s) must normalize cleanly & align to 0
    left_25 = _make_offset_clip(tmp_path / "l25.mp4", 2.5, "blue")
    right_25 = _make_offset_clip(tmp_path / "r25.mp4", 2.5, "green")
    with media.normalize_for_submit(left_25, right_25, input_mode="stereo", stderr=io.StringIO()) as res:
        assert res.reencoded is True
        ffprobe = shutil.which("ffprobe")
        sl = media._probe_strict_cfr_15(res.left, ffprobe)
        sr = media._probe_strict_cfr_15(res.right, ffprobe)
        assert sl is not None and sr is not None
        assert sl["valid_preflight"] and sr["valid_preflight"]
        assert media._stereo_strict_match(sl, sr)


def test_bounded_command_enforces_wall_clock_timeout_and_bounded_stderr():
    """Blocking #4: timeout kills hung child; huge stderr never deadlocks or OOMs; stdout cap kills."""
    # 1) Hung child is killed promptly on timeout (does not block in stdout.read)
    t0 = time.monotonic()
    rc, _, _, timed_out, overflow = media._run_bounded_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout_limit=64 * 1024,
        stderr_limit=4096,
        timeout=0.25,
    )
    elapsed = time.monotonic() - t0
    assert timed_out is True
    assert overflow is False
    assert elapsed < 3.0

    # 2) Huge stderr (> 512 KiB) never deadlocks pipe buffer and stays bounded to stderr_limit
    rc, stdout_b, stderr_b, timed_out, overflow = media._run_bounded_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('E' * 600000 + '\\nFINAL_TAIL\\n'); sys.stdout.write('ok')"],
        stdout_limit=64 * 1024,
        stderr_limit=4096,
        timeout=10.0,
        keep_stderr_tail=True,
    )
    assert rc == 0 and timed_out is False and overflow is False
    assert stdout_b == b"ok"
    assert len(stderr_b) <= 4096
    assert b"FINAL_TAIL" in stderr_b

    # 3) Oversized stdout triggers immediate kill and overflow flag
    _, stdout_b, _, timed_out, overflow = media._run_bounded_command(
        [sys.executable, "-c", "import sys; sys.stdout.write('A' * 300000)"],
        stdout_limit=1024,
        stderr_limit=0,
        timeout=10.0,
        kill_on_stdout_overflow=True,
    )
    assert overflow is True
    assert len(stdout_b) <= 1024


@requires_ffmpeg
def test_leading_dash_filename_normalizes_cleanly(tmp_path, monkeypatch):
    """Blocking #4: relative filename starting with '-' must never be parsed as CLI flag."""
    clip = _make_cfr_mp4(tmp_path / "-clip.mp4", fps="30", duration=3.0)
    monkeypatch.chdir(tmp_path)
    with media.normalize_for_submit(Path("-clip.mp4"), input_mode="mono", stderr=io.StringIO()) as res:
        assert res.reencoded is True
        strict = media._probe_strict_cfr_15(res.left, shutil.which("ffprobe"))
        assert strict is not None and strict["valid_preflight"] is True
        assert strict["frame_count"] == 45
    assert clip.is_file()


@requires_ffmpeg
def test_base_exception_cleans_up_temp_dir_in_media_and_client(tmp_path, monkeypatch):
    """Blocking #4: KeyboardInterrupt during progress print or client upload cleans temp dir."""
    clip = _make_cfr_mp4(tmp_path / "clip_30.mp4", fps="30", duration=3.0)
    created_dirs: list[Path] = []
    real_mkdtemp = media.tempfile.mkdtemp

    def _track_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        created_dirs.append(Path(d))
        return d

    class _InterruptStream(io.StringIO):
        def write(self, s: str) -> int:
            raise KeyboardInterrupt("simulated ctrl-c on stderr progress write")

    monkeypatch.setattr(media.tempfile, "mkdtemp", _track_mkdtemp)
    with pytest.raises(KeyboardInterrupt):
        media.normalize_for_submit(clip, input_mode="mono", stderr=_InterruptStream())
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists(), "temp_dir leaked on KeyboardInterrupt in media.py"

    # Also verify client.py ExitStack cleans up temp_dir even when body.close() raises or KeyboardInterrupt hits
    created_dirs.clear()
    api = ego_anno.EgoAnnoClient(WEB_KEY)

    class _ExplodingMultipart(Multipart):
        def close(self):
            super().close()
            raise OSError("simulated close error")

    with mock.patch("ego_anno.client.Multipart", _ExplodingMultipart), \
         mock.patch("ego_anno.client.with_retries", side_effect=KeyboardInterrupt("ctrl-c")):
        with pytest.raises((KeyboardInterrupt, OSError)):
            api.submit_mono(clip, idempotency_key=IDEM)
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists(), "temp_dir leaked in client.py ExitStack"


@requires_ffmpeg
def test_15fps_fast_path_not_blocked_by_r_frame_rate_or_nb_frames_header(tmp_path):
    """Blocking #5: compliant 15fps CFR clip with mismatched r_frame_rate/nb_frames takes fast path."""
    clip = _make_cfr_mp4(tmp_path / "native15.mp4", fps="15", duration=3.0, timescale=15360)
    before_sha = _sha256(clip)
    real_probe_stream = media.probe_stream

    def _skewed_header_probe(path: Path, ffprobe: str) -> media.StreamInfo:
        info = real_probe_stream(path, ffprobe)
        # Simulate container where r_frame_rate=30/1 and nb_frames=999 while avg_fps=15 and real frames are 15fps CFR
        return media.StreamInfo(
            path=info.path,
            width=info.width,
            height=info.height,
            avg_fps=15.0,
            r_fps=30.0,
            effective_fps=15.0,
            duration_sec=3.0,
            nb_frames=999,
            size_bytes=info.size_bytes,
            start_time_sec=info.start_time_sec,
            rotation=info.rotation,
        )

    with mock.patch.object(media, "probe_stream", side_effect=_skewed_header_probe), \
         mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must take 0ms fast path")):
        res = media.normalize_for_submit(clip, input_mode="mono", stderr=io.StringIO())
    assert res.reencoded is False
    assert res.left == clip
    assert _sha256(res.left) == before_sha
    assert res.views[0].frame_count == 45


def _two_zone_window_doc(num_frames: int = 45, switch_frame: int = 23) -> dict:
    """Cosmos window doc whose green left hand jumps from TOP-LEFT (frames < switch) to BOTTOM-RIGHT."""
    np = pytest.importorskip("numpy")
    from ego_anno.rendering import decode156

    action = np.zeros((num_frames - 1, 156), dtype=np.float64)
    # Identity camera rotation (rot6d columns [1,0,0], [0,1,0]) with tiny forward drift
    action[:, 3:6] = np.array([1.0, 0.0, 0.0])
    action[:, 6:9] = np.array([0.0, 1.0, 0.0])
    # Intrinsics: fx=200, fy=200, cx=160, cy=120, image_size=[320, 240]
    # At Z=1.0m: X=-0.45 -> u=70 (left), Y=-0.30 -> v=60 (top)
    #            X=+0.45 -> u=250 (right), Y=+0.30 -> v=180 (bottom)
    lw = decode156.WRIST["left"]
    lt = decode156.TIPS["left"]
    lr = decode156.REMAINING["left"]
    rw = decode156.WRIST["right"]
    for k in range(num_frames - 1):
        frame_idx = k + 1  # action row k pairs RGB frame k+1
        if frame_idx < switch_frame:
            wrist_pos = np.array([-0.45, -0.30, 1.0])
        else:
            wrist_pos = np.array([0.45, 0.30, 1.0])
        action[k, lw.start:lw.start + 3] = wrist_pos
        action[k, lw.start + 3:lw.start + 6] = np.array([1.0, 0.0, 0.0])
        action[k, lw.start + 6:lw.start + 9] = np.array([0.0, 1.0, 0.0])
        # Spread fingers cleanly in a +/- 0.14m fan around wrist so the skeleton spans ~30-50px
        action[k, lt] = np.array([
            -0.12, -0.06, 0.0,
            -0.06, -0.14, 0.0,
            0.00, -0.15, 0.0,
            0.07, -0.13, 0.0,
            0.13, -0.07, 0.0,
        ])
        action[k, lr] = np.tile(np.array([0.04, -0.05, 0.0]), 15)
        # Keep right hand far behind camera (Z=-5) so only green left hand projects onto source pane
        action[k, rw.start:rw.start + 3] = np.array([0.0, 0.0, -5.0])
        action[k, rw.start + 3:rw.start + 6] = np.array([1.0, 0.0, 0.0])
        action[k, rw.start + 6:rw.start + 9] = np.array([0.0, 1.0, 0.0])
    return {
        "schema": "cosmos-handhead-window/v1",
        "fps": 15,
        "num_frames": num_frames,
        "num_actions": num_frames - 1,
        "action": action.tolist(),
        "frame_alignment": "row k pairs RGB frame k+1 (I_k -> I_{k+1}); frame 0 has no hand output",
        "receipt": {
            "num_frames": num_frames,
            "camera": {
                "camera_known": True,
                "depth_mode": "physical",
                "alpha": 1.0,
                "source_size_wh": [320, 240],
                "source_K": [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]],
            },
        },
    }


def _green_hand_pixel_count(region) -> int:
    # Gallery left hand color #38BDF8 in BGR is (248, 189, 56): strong blue & green relative to red.
    return int(((region[:, :, 0].astype(int) - region[:, :, 2].astype(int) > 100)
                & (region[:, :, 1].astype(int) - region[:, :, 2].astype(int) > 60)).sum())


def _caption_green_x_extent(frame, band_height: int) -> int:
    # Inspect the top caption text rows (above the bottom progress bar & timecode).
    band = frame[-band_height + 4:-band_height + 80, :, :]
    # Gallery caption body text #DBE4F3 in BGR is (243, 228, 219) over #0D1421 (33, 20, 13).
    mask = (band[:, :, 0] > 140) & (band[:, :, 1] > 130) & (band[:, :, 2] > 120)
    xs = mask.nonzero()[1]
    return int(xs.max()) if len(xs) else 0


@requires_ffmpeg
def test_render_timestamp_aligned_exact_pose_and_caption_switching(tmp_path):
    """Non-blocking + Blocking #6: assert exact pose quadrant & caption switch at t=1.5s on 30fps video."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_video_result

    video_path = _make_cfr_mp4(tmp_path / "orig_30fps.mp4", fps="30", duration=3.0, size="320x240", color="black")
    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_two_zone_window_doc(num_frames=45, switch_frame=23)))
    labels_path = tmp_path / "ar-wgo.json"
    labels_path.write_text(json.dumps([
        {"start_sec": 0.0, "end_sec": 1.5, "subtask": "A"},
        {"start_sec": 1.5, "end_sec": 3.0, "subtask": "SECOND LONG SEGMENT CAPTION AT ONE POINT FIVE"},
    ]))

    out_path = tmp_path / "rendered_30fps_2pane.mp4"
    render_video_result(
        result_path, video_path, out_path, width=640, height=400, layout="two-pane", labels=labels_path
    )

    cap = cv2.VideoCapture(str(out_path))
    try:
        frames = []
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            frames.append(frm)
    finally:
        cap.release()
    assert len(frames) == 90

    band_h = 165  # _caption_band(400) == 165
    pane_h = 400 - band_h
    pane_w = 320

    def _pose_quadrants(frm):
        left_pane = frm[:pane_h, :pane_w]
        # Skip the top-left header pill (y < 34) which carries the L/R legend dot.
        tl = _green_hand_pixel_count(left_pane[34:pane_h // 2, :pane_w // 2])
        br = _green_hand_pixel_count(left_pane[pane_h // 2:, pane_w // 2:])
        return tl, br

    # t = 0.50s (frame 15 -> anno_index 8 < 23) and t = 1.43s (frame 43 -> anno_index 22 < 23): TOP-LEFT + short caption "A"
    for idx in (15, 43):
        tl, br = _pose_quadrants(frames[idx])
        assert tl > 40 and br == 0, f"frame {idx}: expected top-left hand, got tl={tl} br={br}"
    short_x = _caption_green_x_extent(frames[43], band_h)

    # t = 1.53s (frame 46 -> anno_index 23 >= 23) and t = 2.50s (frame 75 -> anno_index 38 >= 23): BOTTOM-RIGHT + long caption
    for idx in (46, 75):
        tl, br = _pose_quadrants(frames[idx])
        assert br > 40 and tl == 0, f"frame {idx}: expected bottom-right hand, got tl={tl} br={br}"
    long_x = _caption_green_x_extent(frames[46], band_h)
    assert long_x > short_x + 150, f"caption did not switch at t=1.5s: short_x={short_x}, long_x={long_x}"


@requires_ffmpeg
def test_render_fails_closed_on_truncated_video_without_publishing_partial(tmp_path):
    """Blocking #6: truncated faststart MP4 must raise and NEVER publish a partial MP4."""
    pytest.importorskip("cv2")
    from ego_anno.rendering import render_video_result

    full = _make_cfr_mp4(tmp_path / "full_30.mp4", fps="30", duration=3.0, size="320x240")
    trunc = tmp_path / "truncated_30.mp4"
    raw = full.read_bytes()
    trunc.write_bytes(raw[:len(raw) // 2])

    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_two_zone_window_doc(num_frames=45)))

    out_path = tmp_path / "should_not_exist.mp4"
    with pytest.raises(ego_anno.ClientError, match="truncated"):
        render_video_result(result_path, trunc, out_path, width=640, height=360)
    assert not out_path.exists()
    assert not list(tmp_path.glob(".ego-render-*"))

    # Direct renderer script invocation must also fail-closed and preserve any existing destination
    existing_out = tmp_path / "existing_keep.mp4"
    existing_out.write_bytes(b"original-good-output")
    renderer_script = Path(media.__file__).with_name("rendering") / "render_ego_json_overlay.py"
    completed = subprocess.run(
        [
            sys.executable, str(renderer_script),
            str(result_path), "--video", str(trunc),
            "-o", str(existing_out), "--width", "640", "--height", "360",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode != 0
    assert "truncated" in completed.stderr.lower()
    assert existing_out.read_bytes() == b"original-good-output"
    assert not list(tmp_path.glob(".ego-render-*"))


@requires_ffmpeg
def test_render_vfr_average_15fps_rejected_strict_and_accurate_timeline_nonstrict(tmp_path):
    """Blocking #6: average-15fps VFR clip must fail --strict-video-fps and stay playback-synced in non-strict mode."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_video_result

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    # True average-15fps VFR: 45 frames over 3.0s -> 15 frames at 10fps (0.0..1.4s), then 30 frames at 20fps (1.5..2.95s)
    vfr15 = tmp_path / "avg15_vfr.mp4"
    cfr_flag = media._cfr_mode_flag(ffmpeg)
    vfr_flag = ["-fps_mode", "vfr"] if cfr_flag[0] == "-fps_mode" else ["-vsync", "vfr"]
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=60",
            "-frames:v", "45",
            "-vf", "setpts='if(lt(N,15), N*0.1/TB, (1.5 + (N-15)*0.05)/TB)'",
            *vfr_flag, "-video_track_timescale", "90000",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(vfr15),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr

    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_two_zone_window_doc(num_frames=45, switch_frame=23)))
    labels_path = tmp_path / "ar-wgo.json"
    labels_path.write_text(json.dumps([
        {"start_sec": 0.0, "end_sec": 1.5, "subtask": "A"},
        {"start_sec": 1.5, "end_sec": 3.0, "subtask": "LATE VFR CAPTION AFTER ONE POINT FIVE SECONDS"},
    ]))

    # 1) --strict-video-fps MUST reject average-15fps VFR (no false 1:1 fast path!)
    renderer_script = Path(media.__file__).with_name("rendering") / "render_ego_json_overlay.py"
    strict_run = subprocess.run(
        [
            sys.executable, str(renderer_script),
            str(result_path), "--video", str(vfr15),
            "-o", str(tmp_path / "strict_vfr_fail.mp4"),
            "--width", "640", "--height", "400", "--strict-video-fps",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert strict_run.returncode != 0
    assert "variable-frame-rate" in strict_run.stderr.lower() or "vfr" in strict_run.stderr.lower()

    # 2) Non-strict render resamples onto clean CFR timeline locked to real playback time
    out_path = tmp_path / "rendered_vfr15.mp4"
    render_video_result(
        result_path, vfr15, out_path, width=640, height=400, layout="two-pane", labels=labels_path
    )
    cap = cv2.VideoCapture(str(out_path))
    try:
        out_fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = []
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            frames.append(frm)
    finally:
        cap.release()
    assert abs(out_fps - 15.0) <= 0.1
    assert 44 <= len(frames) <= 46

    band_h = 165
    pane_h = 400 - band_h
    pane_w = 320

    def _pose_quadrants(frm):
        left_pane = frm[:pane_h, :pane_w]
        return (
            _green_hand_pixel_count(left_pane[34:pane_h // 2, :pane_w // 2]),
            _green_hand_pixel_count(left_pane[pane_h // 2:, pane_w // 2:]),
        )

    # At playback time t=1.0s (output frame 15): MUST still show TOP-LEFT pose & early short caption "A"
    # (a broken 1:1 VFR dump would have already jumped to t_src=1.5s here!)
    tl_1s, br_1s = _pose_quadrants(frames[15])
    assert tl_1s > 40 and br_1s == 0, f"VFR drifted early at t=1.0s: tl={tl_1s}, br={br_1s}"
    early_x = _caption_green_x_extent(frames[15], band_h)

    # At playback time t=1.6s (output frame 24): MUST have switched to BOTTOM-RIGHT pose & late long caption
    tl_16s, br_16s = _pose_quadrants(frames[24])
    assert br_16s > 40 and tl_16s == 0, f"VFR failed to switch by t=1.6s: tl={tl_16s}, br={br_16s}"
    late_x = _caption_green_x_extent(frames[24], band_h)
    assert late_x > early_x + 150, f"VFR caption failed to switch at t=1.5s: early_x={early_x}, late_x={late_x}"


def test_monotonic_frame_clock_never_goes_backward():
    """Blocking #6: _MonotonicFrameClock must stay strictly monotonic even if CAP_PROP_POS_MSEC glitches."""
    pytest.importorskip("cv2")
    from ego_anno.rendering import render_ego_json_overlay as renderer

    class _GlitchCapture:
        def __init__(self, ms_values):
            self._vals = iter(ms_values)

        def get(self, prop):
            return next(self._vals)

    # Starts ahead of 30fps nominal (0, 50, 100, 150ms), then glitches to 0, NaN, duplicate
    cap = _GlitchCapture([0.0, 50.0, 100.0, 150.0, 0.0, float("nan"), 150.0, 200.0])
    clock = renderer._MonotonicFrameClock(nominal_fps=30.0)
    emitted = [clock.tick(cap, i) for i in range(8)]
    assert emitted[0] == 0.0
    assert emitted[1] == pytest.approx(0.05)
    assert emitted[2] == pytest.approx(0.10)
    assert emitted[3] == pytest.approx(0.15)
    assert all(b > a for a, b in zip(emitted, emitted[1:])), f"non-monotonic timestamps: {emitted}"


# --- Regression tests for PR #225 round-2 review findings & parity refinements ---


@requires_ffmpeg
def test_near_15fps_long_clip_242_source_frames_falls_through_to_transcode_240(tmp_path):
    """Finding #1: 16.0s clip at 15.125 fps (242 source frames) falls through fast-path to transcode -> 240 valid frames."""
    clip = _make_cfr_mp4(tmp_path / "near15_16s.mp4", fps="121/8", duration=16.0, size="160x120")
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None

    info = media.probe_stream(clip, ffprobe)
    assert info.avg_fps is not None and abs(info.avg_fps - 15.125) < 1e-3
    assert media._looks_15fps_fast_candidate(info) is True

    strict_src = media._probe_strict_cfr_15(clip, ffprobe)
    assert strict_src is not None
    assert strict_src["frame_count"] == 242
    assert strict_src["valid_preflight"] is False
    assert strict_src["reason"] == "unsupported_video_frame_count"

    err = io.StringIO()
    with media.normalize_for_submit(clip, input_mode="mono", stderr=err) as res:
        assert res.reencoded is True
        assert res.views[0].frame_count == 240
        verified = media._probe_strict_cfr_15(res.left, ffprobe)
        assert verified is not None
        assert verified["valid_preflight"] is True
        assert verified["frame_count"] == 240

    # Tight upfront bounds reject 2.03s and 16.10s without wasting a transcode
    for bad_dur in (2.03, 16.10):
        oob = _make_cfr_mp4(tmp_path / f"oob_{bad_dur}.mp4", fps="30", duration=bad_dur)
        with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail fast upfront")):
            with pytest.raises(MediaNormalizationError) as exc:
                media.normalize_for_submit(oob, input_mode="mono")
        assert exc.value.code == "unsupported_video_frame_count"


@pytest.mark.parametrize(
    ("right_start", "message"), [(0.5, "start times differ"), (0.0, "durations differ")]
)
def test_stereo_duration_mismatch_with_and_without_start_offset(right_start, message):
    left = media.StreamInfo(Path("l.mp4"), 160, 120, 30, 30, 30, 3.0, 90, 100, start_time_sec=0.0)
    right = media.StreamInfo(Path("r.mp4"), 160, 120, 30, 30, 30, 3.5, 90, 100, start_time_sec=right_start)
    with mock.patch.object(media, "find_ffmpeg_tools", return_value=("ffmpeg", "ffprobe")), \
         mock.patch.object(media, "probe_stream", side_effect=[left, right]), \
         pytest.raises(MediaNormalizationError, match=message):
        media.normalize_for_submit(left.path, right.path, input_mode="stereo")


@requires_ffmpeg
def test_stereo_audio_start_time_does_not_mask_video_desync(tmp_path):
    """Finding #2A: audio stream at 0.0s must never mask a 0.5s video start-time offset via format.start_time."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None
    cfr_flag = media._cfr_mode_flag(ffmpeg)
    passthrough_flag = ["-fps_mode", "passthrough"] if cfr_flag[0] == "-fps_mode" else ["-vsync", "0"]

    # Build left (audio@0 + video@0, 3.0s) and right (audio@0 + video@0.5s, 3.0s) so container format.start_time is 0.0 on both!
    left_av = tmp_path / "left_av.mp4"
    right_av = tmp_path / "right_av_vdelay.mp4"
    for dst, video_offset in ((left_av, 0.0), (right_av, 0.5)):
        cmd = [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-t", f"{3.0 + video_offset:.3f}",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-itsoffset", f"{video_offset:.3f}",
            "-t", "3.0",
            "-f", "lavfi", "-i", "color=c=navy:s=160x120:r=30",
            "-map", "1:v:0", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            *passthrough_flag,  # Preserve the delayed first video PTS across FFmpeg versions.
            "-c:a", "aac",
            str(dst),
        ]
        completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert completed.returncode == 0, completed.stderr

    # 1) Real container rejects stereo video offset even though container format.start_time is 0.0
    with mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must reject upfront")):
        with pytest.raises(MediaNormalizationError, match="start times differ") as exc:
            media.normalize_for_submit(left_av, right_av, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"

    # 2) Even when video stream headers omit start_time & start_pts while format.start_time is 0.0 (from audio),
    # probe_stream MUST NOT fall back to format.start_time; _probe_first_frame_start_time must catch the 0.5s offset.
    real_json_probe = media._run_bounded_json_probe

    def _strip_video_start_headers(command, limit, **kwargs):
        data, err_msg = real_json_probe(command, limit, **kwargs)
        if data is not None and "stream=width,height" in " ".join(command):
            data = json.loads(json.dumps(data))
            data["streams"][0].pop("start_time", None)
            data["streams"][0].pop("start_pts", None)
            data.setdefault("format", {})["start_time"] = "0.000000"
        return data, err_msg

    with mock.patch.object(media, "_run_bounded_json_probe", side_effect=_strip_video_start_headers), \
         mock.patch.object(media, "_probe_first_frame_start_time", wraps=media._probe_first_frame_start_time) as probe_f0, \
         mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must reject upfront")):
        info_r = media.probe_stream(right_av, ffprobe)
        assert info_r.start_time_frac is None and info_r.start_time_sec is None
        with pytest.raises(MediaNormalizationError, match="start times differ") as exc2:
            media.normalize_for_submit(left_av, right_av, input_mode="stereo")
        assert exc2.value.code == "stereo_media_mismatch"
        assert probe_f0.call_count == 2


@requires_ffmpeg
def test_stereo_missing_start_time_on_both_eyes_fails_closed(tmp_path):
    """Finding #2B: if neither stereo eye yields a video start time, fail closed instead of skipping check."""
    left = _make_cfr_mp4(tmp_path / "l30.mp4", fps="30", duration=3.0, color="blue")
    right = _make_cfr_mp4(tmp_path / "r30.mp4", fps="30", duration=3.0, color="green")
    real_probe_stream = media.probe_stream

    def _no_start_probe(path: Path, ffprobe: str) -> media.StreamInfo:
        info = real_probe_stream(path, ffprobe)
        return media.StreamInfo(
            path=info.path,
            width=info.width,
            height=info.height,
            avg_fps=info.avg_fps,
            r_fps=info.r_fps,
            effective_fps=info.effective_fps,
            duration_sec=info.duration_sec,
            nb_frames=info.nb_frames,
            size_bytes=info.size_bytes,
            start_time_sec=None,
            rotation=info.rotation,
            start_time_frac=None,
        )

    with mock.patch.object(media, "probe_stream", side_effect=_no_start_probe), \
         mock.patch.object(media, "_probe_first_frame_start_time", return_value=None), \
         mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must fail closed")):
        with pytest.raises(MediaNormalizationError, match="could not determine video stream start time") as exc:
            media.normalize_for_submit(left, right, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"


@requires_ffmpeg
def test_stereo_start_time_exact_fraction_boundary_4ms_pass_6ms_reject(tmp_path):
    """Finding #2 (non-blocking): exact Fraction comparison passes 4ms and 0.1/0.105 (5ms), rejects 6ms."""
    left = _make_cfr_mp4(tmp_path / "l_b.mp4", fps="30", duration=3.0, color="blue")
    right = _make_cfr_mp4(tmp_path / "r_b.mp4", fps="30", duration=3.0, color="green")
    real_probe_stream = media.probe_stream

    def _with_starts(left_frac: Fraction, right_frac: Fraction):
        def _probe(path: Path, ffprobe: str) -> media.StreamInfo:
            info = real_probe_stream(path, ffprobe)
            st = left_frac if path.resolve() == left.resolve() else right_frac
            return media.StreamInfo(
                path=info.path,
                width=info.width,
                height=info.height,
                avg_fps=info.avg_fps,
                r_fps=info.r_fps,
                effective_fps=info.effective_fps,
                duration_sec=info.duration_sec,
                nb_frames=info.nb_frames,
                size_bytes=info.size_bytes,
                start_time_sec=float(st),
                rotation=info.rotation,
                start_time_frac=st,
            )
        return _probe

    # 4ms offset passes
    with mock.patch.object(media, "probe_stream", side_effect=_with_starts(Fraction(0), Fraction(4, 1000))):
        with media.normalize_for_submit(left, right, input_mode="stereo", stderr=io.StringIO()) as res:
            assert res.reencoded is True

    # Exact 5ms offset with IEEE-754 float trap (0.105 - 0.1 == 0.0050000000000000044 in binary float) passes via Fraction!
    with mock.patch.object(media, "probe_stream", side_effect=_with_starts(Fraction("0.1"), Fraction("0.105"))):
        with media.normalize_for_submit(left, right, input_mode="stereo", stderr=io.StringIO()) as res:
            assert res.reencoded is True

    # 6ms offset rejects upfront
    with mock.patch.object(media, "probe_stream", side_effect=_with_starts(Fraction(0), Fraction(6, 1000))), \
         mock.patch.object(media, "_transcode_to_15fps_cfr", side_effect=AssertionError("must reject 6ms offset")):
        with pytest.raises(MediaNormalizationError, match="start times differ") as exc:
            media.normalize_for_submit(left, right, input_mode="stereo")
    assert exc.value.code == "stereo_media_mismatch"


@requires_ffmpeg
def test_missing_avg_frame_rate_uses_count_frames_not_bogus_r_frame_rate(tmp_path):
    """Parity check: missing avg_frame_rate with bogus r_frame_rate=90000 and lying nb_frames uses -count_frames."""
    clip = _make_cfr_mp4(tmp_path / "true15.mp4", fps="15", duration=3.0, timescale=15360)
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    real_json_probe = media._run_bounded_json_probe

    def _corrupt_header_fps(command, limit, **kwargs):
        data, err_msg = real_json_probe(command, limit, **kwargs)
        if data is not None and str(clip.resolve()) in command and "stream=width,height" in " ".join(command):
            data = json.loads(json.dumps(data))
            data["streams"][0]["avg_frame_rate"] = "0/0"
            data["streams"][0]["r_frame_rate"] = "90000/1"
            data["streams"][0]["nb_frames"] = "999999"
        return data, err_msg

    with mock.patch.object(media, "_run_bounded_json_probe", side_effect=_corrupt_header_fps), \
         mock.patch.object(media, "_probe_measured_fps", wraps=media._probe_measured_fps) as measured_spy:
        info = media.probe_stream(clip, ffprobe)
        assert info.avg_fps is None
        assert info.r_fps == 90000.0
        assert info.effective_fps is not None
        assert abs(info.effective_fps - 15.0) < 0.1
        assert measured_spy.call_count == 1
        # Must NOT reject with unsupported_source_fps!
        with media.normalize_for_submit(clip, input_mode="mono", stderr=io.StringIO()) as res:
            assert res.views[0].frame_count == 45


def test_publish_atomic_exdev_cross_device_no_partial_file(tmp_path):
    """Non-blocking polish: EXDEV copies to private temp in dest.parent first, then hard-links atomically."""
    save_dir = tmp_path / "dest_dir"
    save_dir.mkdir()
    staged_dir = tmp_path / "staged_dir"
    staged_dir.mkdir()
    payload = b"complete-mp4-bytes-" * 100

    # 1) Normal EXDEV fallback publishes atomically via temp file + os.link and cleans temp
    staged = staged_dir / "left.mp4"
    staged.write_bytes(payload)
    dest = save_dir / "left_clip_15fps.mp4"
    real_link = os.link
    link_calls: list[tuple[str, str]] = []

    def _exdev_first_link(src: str, dst: str) -> None:
        link_calls.append((src, dst))
        if Path(src) == staged:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_link(src, dst)

    with mock.patch.object(media.os, "link", side_effect=_exdev_first_link):
        media._publish_atomic_no_overwrite(staged, dest)
    assert dest.read_bytes() == payload
    assert not staged.exists()
    assert len(link_calls) == 2
    assert Path(link_calls[1][0]).parent == save_dir
    assert not list(save_dir.glob(".ego-anno-pub-*"))

    # 2) Interrupted cross-device copy NEVER leaves a half-written file at dest and cleans up temp
    staged2 = staged_dir / "left2.mp4"
    staged2.write_bytes(payload)
    dest2 = save_dir / "left_clip2_15fps.mp4"

    def _always_exdev(src: str, dst: str) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    def _failing_copy(src_f, dst_f, length=1024 * 1024):
        dst_f.write(b"half-written")
        raise OSError(errno.ENOSPC, "No space left on device")

    with mock.patch.object(media.os, "link", side_effect=_always_exdev), \
         mock.patch.object(media.shutil, "copyfileobj", side_effect=_failing_copy):
        with pytest.raises(OSError, match="No space left on device"):
            media._publish_atomic_no_overwrite(staged2, dest2)
    assert not dest2.exists(), "interrupted EXDEV copy must never create partial dest file"
    assert not list(save_dir.glob(".ego-anno-pub-*"))

    # 3) Concurrent race where dest already exists before EXDEV temp link preserves existing dest
    staged3 = staged_dir / "left3.mp4"
    staged3.write_bytes(payload)
    dest3 = save_dir / "left_clip3_15fps.mp4"
    dest3.write_bytes(b"existing-winner")

    with mock.patch.object(media.os, "link", side_effect=_exdev_first_link):
        with pytest.raises(MediaNormalizationError, match="already exists"):
            media._publish_atomic_no_overwrite(staged3, dest3)
    assert dest3.read_bytes() == b"existing-winner"
    assert not list(save_dir.glob(".ego-anno-pub-*"))


@requires_ffmpeg
def test_render_vfr_partial_range_max_frames_premature_eof_fails_closed(tmp_path):
    """Finding #3A: 60-frame VFR clip truncated at frame 10 with --max-frames 30 must raise RuntimeError and leave no MP4."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_ego_json_overlay as renderer

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    # Build a real 60-frame VFR clip (~4.0s at avg 15fps -> 20 frames @ 10fps + 40 frames @ 20fps)
    vfr60 = tmp_path / "vfr60.mp4"
    cfr_flag = media._cfr_mode_flag(ffmpeg)
    vfr_flag = ["-fps_mode", "vfr"] if cfr_flag[0] == "-fps_mode" else ["-vsync", "vfr"]
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=60",
            "-frames:v", "60",
            "-vf", "setpts='if(lt(N,20), N*0.1/TB, (2.0 + (N-20)*0.05)/TB)'",
            *vfr_flag, "-video_track_timescale", "90000",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(vfr60),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr

    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_two_zone_window_doc(num_frames=60, switch_frame=30)))
    out_path = tmp_path / "partial_vfr_should_not_exist.mp4"

    real_video_capture = cv2.VideoCapture

    class _TruncatingCapture:
        def __init__(self, path_str: str):
            self._inner = real_video_capture(path_str)
            self._reads = 0

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            return self._inner.get(prop)

        def set(self, prop: int, val: float) -> bool:
            return self._inner.set(prop, val)

        def grab(self) -> bool:
            return self._inner.grab()

        def read(self):
            if self._reads >= 10:
                return False, None
            self._reads += 1
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    argv = [
        "render_ego_json_overlay.py",
        str(result_path),
        "--video", str(vfr60),
        "-o", str(out_path),
        "--width", "640", "--height", "360",
        "--max-frames", "30",
    ]
    with mock.patch.object(renderer.cv2, "VideoCapture", side_effect=_TruncatingCapture), \
         mock.patch.object(sys, "argv", argv):
        with pytest.raises(RuntimeError, match="truncated"):
            renderer.main()
    assert not out_path.exists()
    assert not list(tmp_path.glob(".ego-render-*"))


@requires_ffmpeg
def test_render_non_cosmos_dag_premature_eof_fails_closed(tmp_path):
    """Finding #3B: non-Cosmos (DAG) render must raise RuntimeError on premature EOF instead of gray fallback frames."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_ego_json_overlay as renderer

    clip = _make_cfr_mp4(tmp_path / "dag_30f.mp4", fps="15", duration=2.0, size="320x240")
    frames = []
    for idx in range(30):
        frames.append({
            f"帧{idx + 1}": {
                "相机世界位姿": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                "左手是否存在": False,
                "右手是否存在": False,
                "手0": None,
                "手1": None,
            }
        })
    dag_doc = {
        "Metadata": {
            "schema": "ego-anno-result/v3",
            "帧数": 30,
            "相机内参": [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]],
        },
        "逐帧轨迹": frames,
        "字幕": [],
    }
    dag_path = tmp_path / "dag-result.json"
    dag_path.write_text(json.dumps(dag_doc))
    out_path = tmp_path / "dag_truncated_should_not_exist.mp4"

    real_video_capture = cv2.VideoCapture

    class _TruncatingDagCapture:
        def __init__(self, path_str: str):
            self._inner = real_video_capture(path_str)
            self._reads = 0

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            return self._inner.get(prop)

        def set(self, prop: int, val: float) -> bool:
            return self._inner.set(prop, val)

        def read(self):
            if self._reads >= 10:
                return False, None
            self._reads += 1
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    argv = [
        "render_ego_json_overlay.py",
        str(dag_path),
        "--video", str(clip),
        "--fps", "15",
        "-o", str(out_path),
        "--width", "640", "--height", "360",
    ]
    with mock.patch.object(renderer.cv2, "VideoCapture", side_effect=_TruncatingDagCapture), \
         mock.patch.object(sys, "argv", argv):
        with pytest.raises(RuntimeError, match="truncated"):
            renderer.main()
    assert not out_path.exists()
    assert not list(tmp_path.glob(".ego-render-*"))


@requires_ffmpeg
def test_render_alternating_1_5ms_vfr_jitter_strict_rejected_nonstrict_timestamp_aligned(tmp_path):
    """Finding #4B: +/-1.5ms alternating VFR jitter on 60f 15fps clip fails --strict-video-fps and routes to VFR->CFR non-strict."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_ego_json_overlay as renderer

    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    # 60 frames at nominal 15fps with +/-1.5ms alternating jitter: every PTS is within +/-1.5ms (<2ms grid tol)
    # while frame-to-frame deltas alternate by 6ms -> true VFR!
    jitter_clip = tmp_path / "jitter_1_5ms_60f.mp4"
    cfr_flag = media._cfr_mode_flag(ffmpeg)
    vfr_flag = ["-fps_mode", "vfr"] if cfr_flag[0] == "-fps_mode" else ["-vsync", "vfr"]
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=10000",
            "-frames:v", "60",
            "-vf", "setpts='if(eq(N,0), 0, (N/15.0 + if(eq(mod(N,2),1), 0.0015, -0.0015))/TB)'",
            *vfr_flag, "-video_track_timescale", "90000",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(jitter_clip),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert completed.returncode == 0, completed.stderr

    doc = {
        "Metadata": {
            "source_schema": "cosmos-handhead-window/v1",
            "fps": 15,
            "帧数": 60,
            "source_size_wh": [320, 240],
        }
    }
    cap = cv2.VideoCapture(str(jitter_clip))
    try:
        assert cap.isOpened()
        timeline = renderer._probe_video_timeline(jitter_clip, cap)
        assert timeline["is_cfr"] is False
        assert timeline["pts_times"] is not None and len(timeline["pts_times"]) == 60
        assert all(abs(t - idx / 15.0) <= 0.002 for idx, t in enumerate(timeline["pts_times"]))

        # Under --strict-video-fps: MUST fail closed with ValueError!
        with pytest.raises(ValueError, match="variable-frame-rate|VFR"):
            renderer._validate_source_video(doc, cap, strict_video_fps=True, video_path=jitter_clip)

        # In non-strict mode: MUST route to timestamp-aligned VFR->CFR rendering (NOT 1:1)!
        info = renderer._validate_source_video(doc, cap, strict_video_fps=False, video_path=jitter_clip)
        assert info["timestamp_aligned"] is True
        assert info["is_vfr"] is True
    finally:
        cap.release()


@requires_ffmpeg
def test_render_strict_video_fps_missing_timeline_fails_closed(tmp_path):
    """Finding #4A: --strict-video-fps must fail closed with ValueError when no per-frame PTS timeline can be verified."""
    cv2 = pytest.importorskip("cv2")
    from ego_anno.rendering import render_ego_json_overlay as renderer

    clip = _make_cfr_mp4(tmp_path / "cfr15_60f.mp4", fps="15", duration=4.0, size="320x240", timescale=15360)
    doc = {
        "Metadata": {
            "source_schema": "cosmos-handhead-window/v1",
            "fps": 15,
            "帧数": 60,
            "source_size_wh": [320, 240],
        }
    }
    no_timeline = {
        "pts_times": None,
        "duration_sec": None,
        "expected_frames": 60,
        "actual_frames": 60,
        "truncated": False,
        "is_cfr": None,
    }
    cap = cv2.VideoCapture(str(clip))
    try:
        assert cap.isOpened()
        with mock.patch.object(renderer, "_probe_video_timeline", return_value=no_timeline):
            with pytest.raises(ValueError, match="per-frame PTS timeline|could not verify"):
                renderer._validate_source_video(doc, cap, strict_video_fps=True, video_path=clip)
    finally:
        cap.release()



# ---------------------------------------------------------------------------
# v0.9.3 regressions: Matroska 1ms timebase (16.067s) & 64 MiB fast-path fallback
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_mkv_241_frame_15fps_16_067s_matroska_timebase_accepted(tmp_path):
    """v0.9.3 [P2]: 241-frame 15fps .mkv reports 16.067000s (1ms Matroska timebase) and must pass."""
    ffmpeg, ffprobe = media.find_ffmpeg_tools()
    assert ffmpeg and ffprobe

    mkv_path = tmp_path / "valid_241f_15fps.mkv"
    cmd = [
        ffmpeg,
        "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", "testsrc=size=160x120:rate=15",
        "-frames:v", "241",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-an", str(mkv_path),
    ]
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert completed.returncode == 0, completed.stderr

    info = media.probe_stream(mkv_path, ffprobe)
    assert info.duration_sec is not None
    assert info.duration_sec >= 16.0665
    assert media.DURATION_BOUND_EPSILON_SEC >= 2e-3
    assert media.MIN_SOURCE_DURATION_SEC <= info.duration_sec <= media.MAX_SOURCE_DURATION_SEC

    # Even when routed through the transcode path (e.g. non-fast-path container or oversized),
    # _validate_view_for_transcode and full normalize_for_submit must produce exactly 241 frames.
    err = io.StringIO()
    with mock.patch.object(media, "_looks_15fps_fast_candidate", return_value=False):
        with media.normalize_for_submit(mkv_path, input_mode="mono", stderr=err) as res:
            assert res.reencoded is True
            assert res.views[0].frame_count == 241

    # Also test near-boundary exact nb_read_frames fallback when container duration slightly overshoots
    # MAX_SOURCE_DURATION_SEC (e.g. 16.075s) while actual decoded frame count is 241.
    slightly_over = media.StreamInfo(
        path=mkv_path,
        width=info.width,
        height=info.height,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=16.075,
        nb_frames=None,
        size_bytes=info.size_bytes,
        start_time_sec=0.0,
    )
    media._validate_view_for_transcode(slightly_over, io.StringIO(), ffprobe=ffprobe)

    # A true 242-frame clip (16.133s) must still fail closed with unsupported_video_frame_count.
    too_long_mkv = tmp_path / "invalid_242f_15fps.mkv"
    cmd_242 = [
        ffmpeg,
        "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", "testsrc=size=160x120:rate=15",
        "-frames:v", "242",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-an", str(too_long_mkv),
    ]
    assert subprocess.run(cmd_242, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
    with pytest.raises(media.MediaNormalizationError) as exc:
        media.normalize_for_submit(too_long_mkv, input_mode="mono", stderr=io.StringIO())
    assert exc.value.code == "unsupported_video_frame_count"


@requires_ffmpeg
def test_15fps_cfr_fast_path_exceeding_64mib_falls_back_to_crf18_reencode(tmp_path):
    """v0.9.3 [P2]: 15fps CFR inputs > 64 MiB (single, stereo combined, or +IMU) fall back to CRF 18."""
    clip = _make_cfr_mp4(tmp_path / "big_15fps.mp4", fps="15", duration=3.0, size="160x120", timescale=15360)
    clip_r = _make_cfr_mp4(tmp_path / "big_15fps_r.mp4", fps="15", duration=3.0, size="160x120", timescale=15360)
    real_probe = media.probe_stream

    # 1. Mono 67 MiB 15fps CFR: _looks_15fps_fast_candidate is False and normalize_for_submit re-encodes.
    def fake_probe_67mib(path, ffprobe):
        info = real_probe(path, ffprobe)
        return media.StreamInfo(
            path=info.path,
            width=info.width,
            height=info.height,
            avg_fps=info.avg_fps,
            r_fps=info.r_fps,
            effective_fps=info.effective_fps,
            duration_sec=info.duration_sec,
            nb_frames=info.nb_frames,
            size_bytes=67 * 1024 * 1024,
            start_time_sec=info.start_time_sec,
            rotation=info.rotation,
            start_time_frac=info.start_time_frac,
        )

    big_info = fake_probe_67mib(clip, media.find_ffmpeg_tools()[1])
    assert media._looks_15fps_media_candidate(big_info) is True
    assert media._looks_15fps_fast_candidate(big_info) is False

    err = io.StringIO()
    with mock.patch.object(media, "probe_stream", side_effect=fake_probe_67mib):
        with media.normalize_for_submit(clip, input_mode="mono", stderr=err) as res:
            assert res.reencoded is True
            assert res.left != clip
            assert res.views[0].frame_count == 45
            assert res.views[0].output_bytes < 1024 * 1024
    assert "64.00 MiB" in err.getvalue() and "CRF 18" in err.getvalue()

    # 2. Stereo 35 MiB + 35 MiB (= 70 MiB > 64 MiB combined) also falls back to CRF 18 for BOTH views.
    def fake_probe_35mib(path, ffprobe):
        info = real_probe(path, ffprobe)
        return media.StreamInfo(
            path=info.path,
            width=info.width,
            height=info.height,
            avg_fps=info.avg_fps,
            r_fps=info.r_fps,
            effective_fps=info.effective_fps,
            duration_sec=info.duration_sec,
            nb_frames=info.nb_frames,
            size_bytes=35 * 1024 * 1024,
            start_time_sec=info.start_time_sec,
            rotation=info.rotation,
            start_time_frac=info.start_time_frac,
        )

    err_stereo = io.StringIO()
    with mock.patch.object(media, "probe_stream", side_effect=fake_probe_35mib):
        with media.normalize_for_submit(clip, clip_r, input_mode="stereo", stderr=err_stereo) as res:
            assert res.reencoded is True
            assert res.left != clip and res.right != clip_r
            assert [v.frame_count for v in res.views] == [45, 45]
    assert "CRF 18" in err_stereo.getvalue()

    # 3. Mono 55 MiB + 12 MiB IMU extra_payload_bytes (= 67 MiB) also falls back to CRF 18.
    def fake_probe_55mib(path, ffprobe):
        info = real_probe(path, ffprobe)
        return media.StreamInfo(
            path=info.path,
            width=info.width,
            height=info.height,
            avg_fps=info.avg_fps,
            r_fps=info.r_fps,
            effective_fps=info.effective_fps,
            duration_sec=info.duration_sec,
            nb_frames=info.nb_frames,
            size_bytes=55 * 1024 * 1024,
            start_time_sec=info.start_time_sec,
            rotation=info.rotation,
            start_time_frac=info.start_time_frac,
        )

    with mock.patch.object(media, "probe_stream", side_effect=fake_probe_55mib):
        with media.normalize_for_submit(
            clip, input_mode="mono", extra_payload_bytes=12 * 1024 * 1024, stderr=io.StringIO()
        ) as res:
            assert res.reencoded is True
