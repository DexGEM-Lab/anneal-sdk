"""Unit and mocked tests for Option A MP4 display rotation policy and IMU inversion warning in SDK."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import mock

import pytest

from anneal import chunking, client as client_mod, imu as imu_mod, media, meta_validation
from anneal.media import (
    UNSUPPORTED_ROTATION_ERROR_CODE,
    MediaNormalizationError,
    StreamInfo,
    display_dimensions,
    validate_video_rotation_policy,
)
from anneal.v2 import V2Client


def _make_imu_npz(acc_vec: tuple[float, float, float]) -> bytes:
    t = [i / 15.0 for i in range(32)]
    s_start, s_end, n = -0.2, t[-1] + 0.2, 100
    dt = (s_end - s_start) / (n - 1)
    gyro = [(s_start + i * dt, 0.0, 0.0, 0.0) for i in range(n)]
    acc = [(s_start + i * dt, acc_vec[0], acc_vec[1], acc_vec[2]) for i in range(n)]
    calib = {
        "R_imu_to_head": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "clock_offset_s": 0.0,
        "clock_rate": 1.0,
        "nominal_rate_hz": {"gyro": 100.0, "acc": 100.0},
    }
    return imu_mod.build_imu_npz_bytes(t=t, gyro=gyro, acc=acc, calib_info=calib)


def test_parse_rotation_hardening_and_fast_path_requires_zero_rotation(tmp_path: Path) -> None:
    assert media._parse_rotation({"side_data_list": [{"rotation": 0}], "tags": {"rotate": 90}}) == 90
    assert media._parse_rotation({"side_data_list": [{"rotation": -90}], "tags": {"rotate": 90}}) == 270
    assert media._parse_rotation({"side_data_list": [{"rotation": 0}], "tags": {"rotate": 0}}) == 0

    assert display_dimensions(1920, 1080, 90) == (1080, 1920)
    assert display_dimensions(1920, 1080, 180) == (1920, 1080)
    assert display_dimensions(1920, 1080, 270) == (1080, 1920)

    info_rot = StreamInfo(
        path=tmp_path / "rot15.mp4",
        width=1920,
        height=1080,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=4.0,
        nb_frames=60,
        size_bytes=1024,
        rotation=90,
    )
    assert media._looks_15fps_media_candidate(info_rot) is False
    assert media._looks_15fps_fast_candidate(info_rot) is False

    info_zero = StreamInfo(
        path=tmp_path / "up15.mp4",
        width=1920,
        height=1080,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=4.0,
        nb_frames=60,
        size_bytes=1024,
        rotation=0,
    )
    assert media._looks_15fps_media_candidate(info_zero) is True
    assert media._looks_15fps_fast_candidate(info_zero) is True


def test_slice_video_chunk_ffmpeg_bakes_rotation_by_default(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    dst = tmp_path / "out.mp4"
    captured: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        captured.append(cmd)
        return mock.Mock(returncode=0, stderr=b"")

    with mock.patch.object(chunking.subprocess, "run", side_effect=fake_run):
        chunking.slice_video_chunk_ffmpeg("/usr/bin/ffmpeg", src, dst, start_frame=0, frame_count=31)
        chunking.slice_video_chunk_ffmpeg(
            "/usr/bin/ffmpeg", src, dst, start_frame=0, frame_count=31, bake_rotation=False
        )

    assert "-noautorotate" not in captured[0]
    assert "-metadata:s:v:0" in captured[0]
    assert captured[0][captured[0].index("-metadata:s:v:0") + 1] == "rotate="

    assert "-noautorotate" in captured[1]
    assert "-metadata:s:v:0" not in captured[1]


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_validate_rotation_policy_and_meta_validation(angle: int) -> None:
    assert validate_video_rotation_policy(angle, has_calibration=False, has_imu=False) == angle

    with pytest.raises(MediaNormalizationError) as exc_cal:
        validate_video_rotation_policy(angle, has_calibration=True)
    assert exc_cal.value.code == UNSUPPORTED_ROTATION_ERROR_CODE

    with pytest.raises(MediaNormalizationError) as exc_imu:
        validate_video_rotation_policy(angle, has_imu=True)
    assert exc_imu.value.code == UNSUPPORTED_ROTATION_ERROR_CODE

    with pytest.raises(meta_validation.MetaValidationError) as exc_meta:
        meta_validation.validate_submission_metadata(
            input_mode="mono",
            intrinsics={"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "image_size": [640, 480]},
            video_rotation=angle,
        )
    assert exc_meta.value.code == UNSUPPORTED_ROTATION_ERROR_CODE

    with pytest.raises(MediaNormalizationError) as exc_45:
        validate_video_rotation_policy(45)
    assert exc_45.value.code == UNSUPPORTED_ROTATION_ERROR_CODE


def test_normalize_for_submit_mocked_15fps_rotated_bakes_upright_instead_of_fast_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "rot90_15fps.mp4"
    src.write_bytes(b"mp4")
    monkeypatch.setattr(media, "find_ffmpeg_tools", lambda: ("/usr/bin/ffmpeg", "/usr/bin/ffprobe"))
    monkeypatch.setattr(
        media,
        "probe_stream",
        lambda p, _ffp: StreamInfo(
            path=p,
            width=1920,
            height=1080,
            avg_fps=15.0,
            r_fps=15.0,
            effective_fps=15.0,
            duration_sec=3.0,
            nb_frames=45,
            size_bytes=1024,
            rotation=90,
        ),
    )

    transcoded: list[Path] = []

    def fake_transcode(_src: Path, dst: Path, _ffmpeg: str, *, threads: int, bake_rotation: bool = True) -> None:
        _ = threads
        assert bake_rotation is True
        dst.write_bytes(b"baked")
        transcoded.append(dst)

    monkeypatch.setattr(media, "_transcode_to_15fps_cfr", fake_transcode)
    monkeypatch.setattr(
        media,
        "_probe_strict_cfr_15",
        lambda _p, _ffp: {
            "frame_count": 45,
            "fps": 15.0,
            "width": 1080,
            "height": 1920,
            "rotation": 0,
            "time_base": "1/15360",
            "source_start_pts": 0,
            "relative_pts": [i * 1024 for i in range(45)],
            "container_duration_seconds": 3.0,
            "valid_preflight": True,
            "reason": None,
        },
    )

    with media.normalize_for_submit(src, input_mode="mono", stderr=io.StringIO()) as res:
        assert res.reencoded is True
        assert len(transcoded) == 1
        assert res.views[0].width == 1080
        assert res.views[0].height == 1920

    # Calibrated mono rotated 90 deg must fail before transcoding.
    with pytest.raises(MediaNormalizationError) as exc_cal:
        media.normalize_for_submit(src, input_mode="mono", has_calibration=True, stderr=io.StringIO())
    assert exc_cal.value.code == UNSUPPORTED_ROTATION_ERROR_CODE


def test_normalize_long_video_rejects_calibrated_rotated_and_retained_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "long_rot90.mp4"
    src.write_bytes(b"mp4")
    dst = tmp_path / "out.mp4"
    rot_info = StreamInfo(
        path=src,
        width=1920,
        height=1080,
        avg_fps=30.0,
        r_fps=30.0,
        effective_fps=30.0,
        duration_sec=25.0,
        nb_frames=750,
        size_bytes=1024,
        rotation=90,
    )
    with pytest.raises(MediaNormalizationError) as exc_cal:
        media.normalize_long_video_to_15fps_cfr(
            src, dst, ffmpeg="/usr/bin/ffmpeg", ffprobe="/usr/bin/ffprobe", info=rot_info, has_calibration=True
        )
    assert exc_cal.value.code == UNSUPPORTED_ROTATION_ERROR_CODE

    monkeypatch.setattr(media, "_transcode_to_15fps_cfr", lambda *_a, **_k: dst.write_bytes(b"ok"))
    monkeypatch.setattr(
        media,
        "probe_stream",
        lambda p, _ffp: StreamInfo(
            path=p,
            width=1080,
            height=1920,
            avg_fps=15.0,
            r_fps=15.0,
            effective_fps=15.0,
            duration_sec=25.0,
            nb_frames=375,
            size_bytes=1024,
            rotation=90,
        ),
    )
    with pytest.raises(MediaNormalizationError) as exc_ret:
        media.normalize_long_video_to_15fps_cfr(
            src, dst, ffmpeg="/usr/bin/ffmpeg", ffprobe="/usr/bin/ffprobe", info=rot_info
        )
    assert exc_ret.value.code == "video_normalization_failed"


def test_v2_client_submit_fast_fails_locally_on_calibrated_rotated_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vid = tmp_path / "rot90.mp4"
    vid.write_bytes(b"fake")
    calib = tmp_path / "calib.json"
    calib.write_text(
        json.dumps({"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "image_size": [640, 480]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(media, "find_ffmpeg_tools", lambda: ("/usr/bin/ffmpeg", "/usr/bin/ffprobe"))
    monkeypatch.setattr(
        media,
        "probe_stream",
        lambda p, _ffp: StreamInfo(
            path=p,
            width=640,
            height=480,
            avg_fps=15.0,
            r_fps=15.0,
            effective_fps=15.0,
            duration_sec=3.0,
            nb_frames=45,
            size_bytes=4,
            rotation=90,
        ),
    )

    v2 = V2Client("test-key", url="https://anneal.example")
    monkeypatch.setattr(
        v2,
        "create_upload",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("network must not be called")),
    )
    with pytest.raises(MediaNormalizationError) as exc_info:
        v2.submit(vid, calibration_path=calib)
    assert exc_info.value.code == UNSUPPORTED_ROTATION_ERROR_CODE


def test_client_submit_e2e_rejects_calibrated_rotated_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vid = tmp_path / "rot90.mp4"
    vid.write_bytes(b"fake")
    monkeypatch.setattr(media, "find_ffmpeg_tools", lambda: ("/usr/bin/ffmpeg", "/usr/bin/ffprobe"))
    monkeypatch.setattr(
        media,
        "probe_stream",
        lambda p, _ffp: StreamInfo(
            path=p,
            width=640,
            height=480,
            avg_fps=15.0,
            r_fps=15.0,
            effective_fps=15.0,
            duration_sec=3.0,
            nb_frames=45,
            size_bytes=4,
            rotation=90,
        ),
    )
    client = client_mod.EgoAnnoClient(api_key="test-key", service_url="https://anneal.example")
    with pytest.raises(MediaNormalizationError) as exc_info:
        client.submit_mono(
            vid,
            intrinsics={"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "image_size": [640, 480]},
            normalize_fps=True,
        )
    assert exc_info.value.code == UNSUPPORTED_ROTATION_ERROR_CODE


def test_client_submit_e2e_normalize_fps_false_does_not_invoke_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When normalize_fps=False, submit_e2e must not spawn ffprobe or sleep before network admission."""
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake")
    monkeypatch.setattr(
        client_mod,
        "find_ffmpeg_tools",
        lambda: (_ for _ in ()).throw(AssertionError("ffprobe must not be invoked when normalize_fps=False")),
    )
    monkeypatch.setattr(
        media,
        "find_ffmpeg_tools",
        lambda: (_ for _ in ()).throw(AssertionError("ffprobe must not be invoked when normalize_fps=False")),
    )
    client = client_mod.EgoAnnoClient(api_key="test-key", service_url="https://anneal.example")
    monkeypatch.setattr(
        client,
        "_connect",
        lambda: (_ for _ in ()).throw(RuntimeError("reached_network_without_ffprobe")),
    )
    with pytest.raises(RuntimeError, match="reached_network_without_ffprobe"):
        client.submit_mono(vid, normalize_fps=False)


def test_sdk_imu_gravity_inversion_warning() -> None:
    inv_summary = imu_mod.validate_imu_npz(_make_imu_npz((0.0, 9.81, 0.0)))
    assert "imu_gravity_inverted" in {w["code"] for w in inv_summary["warnings"]}

    up_summary = imu_mod.validate_imu_npz(_make_imu_npz((0.0, -9.81, 0.0)))
    assert "imu_gravity_inverted" not in {w["code"] for w in up_summary["warnings"]}

    z_summary = imu_mod.validate_imu_npz(_make_imu_npz((0.0, 0.0, 9.78)))
    assert "imu_gravity_inverted" not in {w["code"] for w in z_summary["warnings"]}

    v1_json = {
        "schema": "anneal-imu/v1",
        "timestamp_unit": "seconds",
        "accelerometer_unit": "m/s^2",
        "gyroscope_unit": "rad/s",
        "accelerometer_semantics": "specific_force",
        "imu_frame": "imu",
        "camera_frame": "opencv",
        "T_camera_imu": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "camera_clock_offset_seconds": 0.0,
        "max_gap_seconds": 0.1,
        "provenance": {"source_id": "sdk-test", "source_sha256": "b" * 64},
        "samples": [
            {"timestamp_seconds": i / 50.0, "accelerometer": [0.0, 9.81, 0.0], "gyroscope": [0.0, 0.0, 0.0]}
            for i in range(60)
        ],
    }
    json_summary = imu_mod.validate_imu_bytes(json.dumps(v1_json).encode("utf-8"))
    assert "imu_gravity_inverted" in {w["code"] for w in json_summary["warnings"]}
