"""Unit tests for W50 O2 KR3 SDK features: IMU .npz/JSON, metadata preflight, and chunking."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from unittest import mock
import zipfile

import pytest

import ego_anno
from ego_anno import (
    ChunkResult,
    ChunkWindow,
    ChunkingError,
    ClientError,
    EgoAnnoClient,
    ImuValidationError,
    MetaValidationError,
    chunking,
    cli,
    client as client_mod,
    media,
    plan_video_chunks,
    slice_imu_npz_window,
    stitch_chunk_frame_series,
    transport,
    validate_imu_bytes,
    validate_imu_npz,
    validate_submission_metadata,
)
from ego_anno.imu import (
    MAX_IMU_COMPRESSED_BYTES,
    MAX_IMU_UNCOMPRESSED_BYTES,
    build_imu_npz_bytes,
    encode_npy_bytes,
    load_and_validate_imu,
    parse_imu_npz,
)

from test_ego_anno import COS_HOST, IDEM, JOB, Response, WEB_KEY, fields, finalized, lease, network, wire  # noqa: F401


def _handoff_profile_imu_npz() -> bytes:
    """Deterministic wsyz-imu-npz/v1 fixture matching the 241-frame ~503 Hz handoff profile."""
    return _synthetic_npz(
        rate_hz=502.88,
        t_start=5.5,
        num_frames=241,
        lead_s=0.15,
        tail_s=0.15,
        acc_z=9.772,
        nominal_rate_hz=500.0,
    )


def _identity_r():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _calib_info(rate_hz=500.0):
    return {
        "frame_id": "wsyz_imu_native",
        "acc_unit": "m/s^2",
        "gyro_unit": "rad/s",
        "acc_includes_gravity": True,
        "R_imu_to_head": _identity_r(),
        "clock_offset_s": 2.986,
        "clock_rate": 0.9999967,
        "nominal_rate_hz": {"gyro": rate_hz, "acc": rate_hz},
    }


def _synthetic_npz(
    *,
    rate_hz=500.0,
    nominal_rate_hz=None,
    t_start=5.5,
    num_frames=31,
    lead_s=0.15,
    tail_s=0.15,
    acc_z=9.78,
    acc_drop_count=0,
    extra_members=None,
):
    t = [t_start + k / 15.0 for k in range(num_frames)]
    dt = 1.0 / rate_hz
    s_start = t[0] - lead_s
    s_end = t[-1] + tail_s
    n = int(round((s_end - s_start) * rate_hz)) + 1
    gyro = [(s_start + i * dt, 0.01, -0.02, 0.03) for i in range(n)]
    acc_n = max(2, n - acc_drop_count)
    acc_dt = (s_end - s_start) / (acc_n - 1)
    acc = [(s_start + i * acc_dt, 0.0, 0.0, acc_z) for i in range(acc_n)]
    nom = rate_hz if nominal_rate_hz is None else nominal_rate_hz
    return build_imu_npz_bytes(
        t=t, gyro=gyro, acc=acc, calib_info=_calib_info(nom), extra_members=extra_members
    )


def _valid_stereo_calibration():
    return {
        "K_left": [[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]],
        "K_right": [[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]],
        "R_left_to_right": _identity_r(),
        "T_left_to_right_m": [-0.064, 0.0, 0.0],
        "image_size_wh": [1280, 720],
    }


def _valid_anneal_imu_json_bytes():
    doc = {
        "schema": "anneal-imu/v1",
        "timestamp_unit": "seconds",
        "accelerometer_unit": "m/s^2",
        "gyroscope_unit": "rad/s",
        "accelerometer_semantics": "specific_force",
        "imu_frame": "wsyz_imu_native",
        "camera_frame": "opencv",
        "T_camera_imu": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "camera_clock_offset_seconds": 0.0,
        "max_gap_seconds": 0.25,
        "provenance": {"source_id": "clip-0.mcap", "source_sha256": "a" * 64},
        "samples": [
            {
                "timestamp_seconds": k / 50.0,
                "accelerometer": [0.0, 0.0, 9.78],
                "gyroscope": [0.0, 0.0, 0.05],
            }
            for k in range(105)
        ],
    }
    return json.dumps(doc).encode("utf-8")


# ---------------------------------------------------------------------------
# Feature 1: SDK IMU validator & multipart wiring
# ---------------------------------------------------------------------------


def test_sdk_validates_real_handoff_imu_npz(tmp_path):
    imu_path = tmp_path / "imu.npz"
    imu_path.write_bytes(_handoff_profile_imu_npz())
    validated = load_and_validate_imu(imu_path)
    assert validated.schema == "wsyz-imu-npz/v1"
    assert validated.filename == "imu.npz"
    assert validated.content_type == "application/octet-stream"
    s = validated.summary
    assert s["gyro_samples"] == 8198
    assert s["acc_samples"] == 8198
    assert 500.0 <= s["measured_rate_hz"] <= 506.0
    assert abs(s["acc_norm_median"] - 9.772) < 0.01
    assert abs(s["lead_s"] - 0.15) < 0.01
    assert abs(s["tail_s"] - 0.15) < 0.01
    assert s["warnings"] == []


@pytest.mark.parametrize("rate_hz", [200.0, 400.0, 500.0])
def test_sdk_imu_variable_rates_negative_ts_and_unequal_counts(rate_hz):
    raw = _synthetic_npz(rate_hz=rate_hz, t_start=-2.5, num_frames=45, acc_drop_count=15)
    summary = validate_imu_npz(raw)
    assert abs(summary["measured_rate_hz"] - rate_hz) < 1.0
    assert summary["has_negative_timestamps"] is True
    assert summary["t_start"] == pytest.approx(-2.5)
    assert summary["gyro_samples"] - summary["acc_samples"] == 15
    assert [w["code"] for w in summary["warnings"]] == ["imu_sample_count_mismatch"]


def test_sdk_imu_security_and_unit_rejections():
    # Pickle object array rejected fail-closed
    evil = encode_npy_bytes(descr="|O", shape=(1,), payload=b"\x80\x04\x95\x00.")
    with pytest.raises(ImuValidationError) as exc_pkl:
        validate_imu_npz(_synthetic_npz(extra_members={"evil.npy": evil}))
    assert exc_pkl.value.code == "imu_pickle_forbidden"

    # Zip bomb rejected
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.bin", b"\x00" * (MAX_IMU_UNCOMPRESSED_BYTES + 1024))
    with pytest.raises(ImuValidationError) as exc_bomb:
        validate_imu_npz(buf.getvalue())
    assert exc_bomb.value.code == "imu_too_large"

    # >16 MiB compressed rejected
    with pytest.raises(ImuValidationError) as exc_big:
        validate_imu_bytes(b"PK\x03\x04" + b"\x00" * MAX_IMU_COMPRESSED_BYTES)
    assert exc_big.value.code == "imu_too_large"

    # g-unit rejected
    with pytest.raises(ImuValidationError) as exc_g:
        validate_imu_npz(_synthetic_npz(acc_z=1.0))
    assert exc_g.value.code == "imu_unit_invalid"

    # Insufficient coverage rejected
    with pytest.raises(ImuValidationError) as exc_cov:
        validate_imu_npz(_synthetic_npz(lead_s=-0.5))
    assert exc_cov.value.code == "imu_coverage_insufficient"


def test_sdk_multipart_includes_imu_npz_and_json_and_enforces_single_part(tmp_path, network):  # noqa: F811
    queues, opened = network
    left = tmp_path / "left.mp4"
    left.write_bytes(b"fake-left-video")
    imu_npz_path = tmp_path / "imu.npz"
    imu_npz_bytes = _synthetic_npz(rate_hz=200.0, num_frames=31)
    imu_npz_path.write_bytes(imu_npz_bytes)

    # Single-imu-part invariant enforced on Multipart directly
    with pytest.raises(ClientError, match="at most one imu part"):
        transport.Multipart(
            [("params", '{"input_mode":"mono","seed":951267612}')],
            [
                ("left", left, "application/octet-stream"),
                ("imu", imu_npz_path, "application/octet-stream", "imu.npz"),
                ("imu", imu_npz_path, "application/octet-stream", "imu.npz"),
            ],
        )

    # Build expected multipart for mono + imu.npz
    boundary = "ego-anno-" + IDEM.replace("-", "")
    expected_body = transport.Multipart(
        [("params", '{"input_mode":"mono","seed":951267612}')],
        [
            ("left", left, "application/octet-stream"),
            ("imu", imu_npz_path, "application/octet-stream", "imu.npz"),
        ],
        boundary=boundary,
    )
    sha = expected_body.sha256
    expected_body.close()

    queues["anneal.dex-gem.com"] = [lease(), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    api = EgoAnnoClient(WEB_KEY)
    job_id = api.submit_mono(left, imu=imu_npz_path, idempotency_key=IDEM, normalize_fps=False)
    assert job_id == JOB

    lease_headers = fields(opened[0][1])
    upload_params = json.loads(lease_headers["x-upload-params"])
    assert upload_params["imu_format"] == "wsyz-imu-npz/v1"
    assert upload_params["imu_bytes"] == len(imu_npz_bytes)
    assert upload_params["imu_sha256"] == hashlib.sha256(imu_npz_bytes).hexdigest()

    cos_wire = wire(opened[1][1])
    assert b'Content-Disposition: form-data; name="imu"; filename="imu.npz"' in cos_wire
    assert b"Content-Type: application/octet-stream" in cos_wire
    assert imu_npz_bytes in cos_wire

    # Also test anneal-imu/v1 JSON compat upload
    imu_json_path = tmp_path / "imu.json"
    imu_json_bytes = _valid_anneal_imu_json_bytes()
    imu_json_path.write_bytes(imu_json_bytes)
    expected_json_body = transport.Multipart(
        [("params", '{"input_mode":"mono","seed":951267612}')],
        [
            ("left", left, "application/octet-stream"),
            ("imu", imu_json_path, "application/json", "imu.json"),
        ],
        boundary=boundary,
    )
    sha_json = expected_json_body.sha256
    expected_json_body.close()
    queues["anneal.dex-gem.com"] = [lease(), finalized(sha_json)]
    queues[COS_HOST] = [Response(200)]
    job_id_json = api.submit_mono(
        left, imu=imu_json_path, idempotency_key=IDEM, normalize_fps=False
    )
    assert job_id_json == JOB
    cos_wire_json = wire(opened[4][1])
    assert b'Content-Disposition: form-data; name="imu"; filename="imu.json"' in cos_wire_json
    assert b"Content-Type: application/json" in cos_wire_json


# ---------------------------------------------------------------------------
# Feature 2: SDK metadata preflight + --strict-meta
# ---------------------------------------------------------------------------


def test_sdk_meta_validation_hard_rejects_warnings_and_strict_mode(tmp_path):
    # Stereo missing calibration -> reject
    with pytest.raises(MetaValidationError) as exc:
        validate_submission_metadata(input_mode="stereo", calibration=None)
    assert exc.value.code == "stereo_calibration_required"

    # Stereo valid calibration file + missing IMU -> imu_missing warning only
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps(_valid_stereo_calibration()))
    res = validate_submission_metadata(input_mode="stereo", calibration=cal_path, source_fps=30.0)
    assert {w["code"] for w in res.warnings} == {
        "imu_missing",
        "fps_normalization_recommended",
    }

    # Strict mode promotes warnings to MetaValidationError
    with pytest.raises(MetaValidationError):
        validate_submission_metadata(
            input_mode="stereo", calibration=cal_path, source_fps=30.0, strict=True
        )


# ---------------------------------------------------------------------------
# Feature 3: Long-video chunking, signed-timestamp IMU slicing, trajectory stitching
# ---------------------------------------------------------------------------


def test_plan_video_chunks_default_31_overlap_1_overlap_and_short_tail_safeguard():
    assert chunking.DEFAULT_OVERLAP_FRAMES == 31

    # Single chunk <= 241
    single = plan_video_chunks(241)
    assert single == [ChunkWindow(index=0, start_frame=0, end_frame=241, overlap_with_prev=0)]

    # Default overlap (31 frames) edge cases: 242, 451, 452, 661 frames
    edge_242 = plan_video_chunks(242)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in edge_242] == [
        (0, 241, 241, 0),
        (210, 242, 32, 31),
    ]
    edge_451 = plan_video_chunks(451)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in edge_451] == [
        (0, 241, 241, 0),
        (210, 451, 241, 31),
    ]
    edge_452 = plan_video_chunks(452)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in edge_452] == [
        (0, 241, 241, 0),
        (210, 451, 241, 31),
        (420, 452, 32, 31),
    ]
    # Default 31-frame overlap: step = 210 -> [0, 241), [210, 451), [420, 661)
    ov31_default = plan_video_chunks(661)
    assert [(w.start_frame, w.end_frame, w.overlap_with_prev) for w in ov31_default] == [
        (0, 241, 0),
        (210, 451, 31),
        (420, 661, 31),
    ]
    assert plan_video_chunks(661, overlap_frames=31) == ov31_default

    # Exact 1-frame overlap still supported explicitly: [0, 241), [240, 481)
    two = plan_video_chunks(481, overlap_frames=1)
    assert [(w.start_frame, w.end_frame, w.overlap_with_prev) for w in two] == [
        (0, 241, 0),
        (240, 481, 1),
    ]

    # Short-tail safeguard: 250 frames would leave 10 frames after [0, 241) with overlap=1;
    # final chunk shifts back to [219, 250) (31 frames, overlap = 22 >= 1).
    short_tail = plan_video_chunks(250, overlap_frames=1)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in short_tail] == [
        (0, 241, 241, 0),
        (219, 250, 31, 22),
    ]
    # Short-tail safeguard with default overlap=31 when custom min_frames > 32:
    # 242 frames would leave 32 frames at [210, 242); shifts back to [182, 242) (60 frames, overlap = 59 >= 31).
    short_tail_custom_min = plan_video_chunks(242, min_frames=60)
    assert [
        (w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev)
        for w in short_tail_custom_min
    ] == [
        (0, 241, 241, 0),
        (182, 242, 60, 59),
    ]

    # Sweep across many lengths and overlaps to prove universal invariants
    for total in (31, 241, 242, 250, 270, 451, 452, 481, 485, 661, 700, 1000):
        for overlap in (1, 5, 15, 31):
            wins = plan_video_chunks(total, overlap_frames=overlap)
            assert wins[0].start_frame == 0
            assert wins[-1].end_frame == total
            for w in wins:
                assert 31 <= w.frame_count <= 241
            for prev, curr in zip(wins, wins[1:]):
                assert curr.start_frame > prev.start_frame
                assert prev.end_frame - curr.start_frame >= overlap
                assert curr.overlap_with_prev == prev.end_frame - curr.start_frame

    # Invalid overlap / total_frames rejected
    for bad_ov in (0, -1, 32):
        with pytest.raises(ChunkingError):
            plan_video_chunks(300, overlap_frames=bad_ov)
    with pytest.raises(ChunkingError):
        plan_video_chunks(30)


def test_slice_imu_npz_window_preserves_negative_timestamps_and_pad():
    # Long clip spanning -2.5s .. +20.0s at 200 Hz
    raw = _synthetic_npz(rate_hz=200.0, t_start=-2.5, num_frames=338, lead_s=0.3, tail_s=0.3)

    # First chunk includes negative timestamps: [-2.5, -2.5 + 112/15]
    t1_end = -2.5 + 112 / 15.0
    win1 = slice_imu_npz_window(raw, t_start=-2.5, t_end=t1_end, pad_seconds=0.150)
    s1 = validate_imu_npz(win1)
    assert s1["has_negative_timestamps"] is True
    assert s1["t_start"] == pytest.approx(-2.5, abs=1e-4)
    assert s1["t_end"] == pytest.approx(t1_end, abs=1e-4)
    assert s1["lead_s"] == pytest.approx(0.150, abs=0.01)
    assert s1["tail_s"] == pytest.approx(0.150, abs=0.01)

    # Second chunk starts at positive time: [-2.5 + 111/15, -2.5 + 260/15]
    t2_start = -2.5 + 111 / 15.0
    t2_end = -2.5 + 260 / 15.0
    win2 = slice_imu_npz_window(raw, t_start=t2_start, t_end=t2_end, pad_seconds=0.150)
    s2 = validate_imu_npz(win2)
    assert s2["has_negative_timestamps"] is False
    assert s2["t_start"] == pytest.approx(t2_start, abs=1e-4)
    assert s2["lead_s"] == pytest.approx(0.150, abs=0.01)
    assert s2["tail_s"] == pytest.approx(0.150, abs=0.01)


def test_slice_real_handoff_imu_npz_subwindow():
    raw = _handoff_profile_imu_npz()
    orig = validate_imu_npz(raw)
    mid = 0.5 * (orig["t_start"] + orig["t_end"])
    sliced = slice_imu_npz_window(raw, t_start=orig["t_start"], t_end=mid, pad_seconds=0.150)
    sub = validate_imu_npz(sliced)
    assert sub["schema"] == "wsyz-imu-npz/v1"
    assert 500.0 <= sub["measured_rate_hz"] <= 506.0
    assert sub["gyro_samples"] < orig["gyro_samples"]
    assert abs(sub["acc_norm_median"] - 9.772) < 0.05


def _rot_z(theta: float):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _se3(theta: float, tx: float, ty: float = 0.0, tz: float = 0.0):
    r = _rot_z(theta)
    return [
        [r[0][0], r[0][1], r[0][2], tx],
        [r[1][0], r[1][1], r[1][2], ty],
        [r[2][0], r[2][1], r[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_stitch_chunk_frame_series_exact_frame_count_and_se3_continuity():
    # 1. Scalar/vector series across 1-frame overlap
    w0 = ChunkWindow(index=0, start_frame=0, end_frame=5, overlap_with_prev=0)
    w1 = ChunkWindow(index=1, start_frame=4, end_frame=9, overlap_with_prev=1)
    stitched_vec = stitch_chunk_frame_series(
        [
            ChunkResult(window=w0, frames=[[0.0], [1.0], [2.0], [3.0], [4.0]]),
            ChunkResult(window=w1, frames=[[4.2], [5.0], [6.0], [7.0], [8.0]]),
        ]
    )
    assert stitched_vec["total_frames"] == 9
    assert len(stitched_vec["frames"]) == 9
    assert stitched_vec["overlaps"] == [1]
    assert stitched_vec["frames"][4][0] == pytest.approx(4.1)

    # 2. SE(3) pose series across 31-frame overlap where chunk 1 starts in its own local frame
    wins = plan_video_chunks(400, overlap_frames=31)
    assert len(wins) == 2
    # Chunk 0: smooth linear motion in x and gentle yaw rotation
    c0_frames = [{"c2w": _se3(0.01 * i, 0.05 * i)} for i in range(wins[0].start_frame, wins[0].end_frame)]
    # Chunk 1: same relative motion, shifted to start at origin in chunk 1's local frame!
    c1_frames = [
        {"c2w": _se3(0.01 * (i - wins[1].start_frame), 0.05 * (i - wins[1].start_frame))}
        for i in range(wins[1].start_frame, wins[1].end_frame)
    ]
    stitched_pose = stitch_chunk_frame_series(
        [
            ChunkResult(window=wins[0], frames=c0_frames),
            ChunkResult(window=wins[1], frames=c1_frames),
        ]
    )
    assert stitched_pose["total_frames"] == 400
    assert len(stitched_pose["frames"]) == 400
    assert stitched_pose["overlaps"] == [31]

    # Verify proper SE(3) & continuous translation at boundary and end
    for idx in (wins[1].start_frame, wins[1].start_frame + 15, wins[0].end_frame - 1, 399):
        pose = stitched_pose["frames"][idx]["c2w"]
        r = [row[:3] for row in pose[:3]]
        det = (
            r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
        )
        assert det == pytest.approx(1.0, abs=1e-6)
        assert pose[3] == [0.0, 0.0, 0.0, 1.0]
    # Monotonic x motion smoothly preserved across boundary
    x_before = stitched_pose["frames"][wins[1].start_frame - 1]["c2w"][0][3]
    x_at = stitched_pose["frames"][wins[1].start_frame]["c2w"][0][3]
    x_after = stitched_pose["frames"][wins[1].start_frame + 1]["c2w"][0][3]
    assert x_before < x_at < x_after

    # 3. Minimal multi-chunk edge case (242 frames) with default 31-frame overlap -> [0, 241) + [210, 242)
    wins_242 = plan_video_chunks(242)
    assert [(w.start_frame, w.end_frame, w.overlap_with_prev) for w in wins_242] == [
        (0, 241, 0),
        (210, 242, 31),
    ]
    stitched_242 = stitch_chunk_frame_series(
        [
            ChunkResult(window=w, frames=[[float(i)] for i in range(w.start_frame, w.end_frame)])
            for w in wins_242
        ]
    )
    assert stitched_242["total_frames"] == 242
    assert len(stitched_242["frames"]) == 242
    assert stitched_242["overlaps"] == [31]
    assert stitched_242["frames"][-1][0] == pytest.approx(241.0)


def test_cli_flags_imu_strict_meta_and_auto_chunk(monkeypatch):
    monkeypatch.setenv("EGO_ANNO_API_KEY", WEB_KEY)
    # Default --chunk-overlap-frames when omitted must be 31
    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        rc = cli.main(
            [
                "submit",
                "--input-mode",
                "mono",
                "--left",
                "clip.mp4",
                "--auto-chunk",
            ]
        )
        assert rc == 0
        kw = constructor.return_value.submit_e2e.call_args.kwargs
        assert kw["auto_chunk"] is True
        assert kw["chunk_overlap_frames"] == 31

    with mock.patch.object(cli, "EgoAnnoClient") as constructor:
        rc = cli.main(
            [
                "submit",
                "--input-mode",
                "mono",
                "--left",
                "clip.mp4",
                "--imu",
                "imu.npz",
                "--strict-meta",
                "--auto-chunk",
                "--chunk-overlap-frames",
                "15",
            ]
        )
        assert rc == 0
        kw = constructor.return_value.submit_e2e.call_args.kwargs
        assert kw["imu"] == "imu.npz"
        assert kw["strict_meta"] is True
        assert kw["auto_chunk"] is True
        assert kw["chunk_overlap_frames"] == 15

    # Reject out-of-range --chunk-overlap-frames
    for bad in ("0", "32"):
        with pytest.raises(SystemExit) as err:
            cli.main(
                [
                    "submit",
                    "--input-mode",
                    "mono",
                    "--left",
                    "clip.mp4",
                    "--auto-chunk",
                    "--chunk-overlap-frames",
                    bad,
                ]
            )
        assert err.value.code == 2

    assert ego_anno.plan_video_chunks is plan_video_chunks


# ---------------------------------------------------------------------------
# Review regression tests (Findings 1-4)
# ---------------------------------------------------------------------------


def _find_test_ffmpeg_and_ffprobe():
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        # Check uv static_ffmpeg cache if system ffprobe is not on PATH.
        cache_root = Path.home() / ".cache" / "uv" / "archive-v0"
        if cache_root.is_dir():
            for candidate in cache_root.glob("**/static_ffmpeg/bin/linux/ffprobe"):
                if candidate.is_file():
                    ffprobe = str(candidate)
                    break
    return ffmpeg, ffprobe


def _valid_mono_intrinsics():
    return {
        "fx": 640.0,
        "fy": 640.0,
        "cx": 320.0,
        "cy": 240.0,
        "model": "pinhole",
        "image_size": [640, 480],
    }


def test_slice_video_chunk_ffmpeg_puts_fps_before_select(tmp_path):
    src = tmp_path / "src.mp4"
    dst = tmp_path / "dst.mp4"
    src.write_bytes(b"fake")
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with mock.patch.object(chunking.subprocess, "run", side_effect=fake_run):
        chunking.slice_video_chunk_ffmpeg(
            "/usr/bin/ffmpeg", src, dst, start_frame=240, frame_count=60, fps=15
        )
    cmd = captured["cmd"]
    vf = cmd[cmd.index("-vf") + 1]
    fps_pos = vf.index("fps=15")
    select_pos = vf.index("select=between(n\\,240\\,299)")
    assert fps_pos < select_pos, f"fps=15 must precede select=between in -vf: {vf}"


def test_auto_chunk_30fps_20s_video_real_ffmpeg_timing_and_no_double_reencode(tmp_path):
    ffmpeg, ffprobe = _find_test_ffmpeg_and_ffprobe()
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg/ffprobe not available in test environment")

    # Create a 20s 30fps (600 raw frames) video: [0..10s) RED, [10..20s) BLUE.
    src30 = tmp_path / "clip_20s_30fps.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=10:r=30",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:d=10:r=30",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(src30),
        ],
        check=True,
    )

    def _sample_rgb(video_path: Path, frame_idx: int):
        raw = subprocess.check_output(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"select=eq(n\\,{frame_idx})",
                "-vframes",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
        )
        off = (32 * 64 + 32) * 3
        return raw[off], raw[off + 1], raw[off + 2]

    # 1. Direct slice_video_chunk_ffmpeg on 30fps source preserves true [0..16s] / [16..20s] timing.
    c0_direct = tmp_path / "direct_c0.mp4"
    c1_direct = tmp_path / "direct_c1.mp4"
    chunking.slice_video_chunk_ffmpeg(ffmpeg, src30, c0_direct, start_frame=0, frame_count=241)
    chunking.slice_video_chunk_ffmpeg(ffmpeg, src30, c1_direct, start_frame=240, frame_count=60)
    chk0 = media._probe_strict_cfr_15(c0_direct, ffprobe)
    chk1 = media._probe_strict_cfr_15(c1_direct, ffprobe)
    assert chk0 is not None and chk0["valid_preflight"] is True
    assert chk0["frame_count"] == 241
    assert chk0["container_duration_seconds"] == pytest.approx(241 / 15.0, abs=0.01)
    assert chk1 is not None and chk1["valid_preflight"] is True
    assert chk1["frame_count"] == 60
    assert chk1["container_duration_seconds"] == pytest.approx(60 / 15.0, abs=0.01)
    # Chunk 0 starts RED (t=0s) and ends BLUE (t=16s); chunk 1 starts & ends BLUE (t=16..20s).
    r0_first = _sample_rgb(c0_direct, 0)
    r0_last = _sample_rgb(c0_direct, 240)
    r1_first = _sample_rgb(c1_direct, 0)
    r1_last = _sample_rgb(c1_direct, 59)
    assert r0_first[0] > 200 and r0_first[2] < 50
    assert r0_last[2] > 200 and r0_last[0] < 50
    assert r1_first[2] > 200 and r1_first[0] < 50
    assert r1_last[2] > 200 and r1_last[0] < 50

    # 2. Full _maybe_submit_chunked normalizes once, slices accurately, and passes normalize_fps=False.
    imu_path = tmp_path / "imu_300f.npz"
    imu_path.write_bytes(_synthetic_npz(rate_hz=200.0, t_start=0.0, num_frames=300))

    api = EgoAnnoClient(WEB_KEY)
    recursive_calls = []
    chunk_checks = []
    real_submit = EgoAnnoClient.submit_e2e

    def spy_submit(self, *args, **kwargs):
        if kwargs.get("auto_chunk") is False:
            recursive_calls.append(dict(kwargs))
            chunk_checks.append(media._probe_strict_cfr_15(Path(kwargs["left"]), ffprobe))
            return f"00000000-0000-4000-8000-00000000000{len(recursive_calls)}"
        return real_submit(self, *args, **kwargs)

    with (
        mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=(ffmpeg, ffprobe)),
        mock.patch.object(EgoAnnoClient, "submit_e2e", autospec=True, side_effect=spy_submit),
    ):
        jids = api.submit_mono(
            src30,
            intrinsics=_valid_mono_intrinsics(),
            imu=imu_path,
            strict_meta=True,
            auto_chunk=True,
            normalize_fps=True,
        )

    assert len(jids) == 2
    assert len(recursive_calls) == 2
    # Recursive chunk submissions MUST receive normalize_fps=False (zero double re-encode).
    assert all(call["normalize_fps"] is False for call in recursive_calls)
    # Default overlap is 31 frames -> 300-frame clip splits into [0, 241) (241f) and [210, 300) (90f).
    assert chunk_checks[0]["valid_preflight"] is True and chunk_checks[0]["frame_count"] == 241
    assert chunk_checks[1]["valid_preflight"] is True and chunk_checks[1]["frame_count"] == 90


def test_auto_chunk_normalize_fps_false_rejects_non_15fps_and_vfr(tmp_path):
    left = tmp_path / "clip.mp4"
    left.write_bytes(b"fake")
    api = EgoAnnoClient(WEB_KEY)

    info_30fps = media.StreamInfo(
        path=left,
        width=640,
        height=480,
        avg_fps=30.0,
        r_fps=30.0,
        effective_fps=30.0,
        duration_sec=20.0,
        nb_frames=600,
        size_bytes=4,
    )
    with (
        mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")),
        mock.patch.object(client_mod, "probe_stream", return_value=info_30fps),
    ):
        with pytest.raises(ClientError) as exc_30:
            api.submit_mono(left, normalize_fps=False, auto_chunk=True)
        assert exc_30.value.code == "unsupported_video_fps"

    info_vfr = media.StreamInfo(
        path=left,
        width=640,
        height=480,
        avg_fps=15.0,
        r_fps=30.0,
        effective_fps=15.0,
        duration_sec=20.0,
        nb_frames=300,
        size_bytes=4,
    )
    with (
        mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")),
        mock.patch.object(client_mod, "probe_stream", return_value=info_vfr),
    ):
        with pytest.raises(ClientError) as exc_vfr:
            api.submit_mono(left, normalize_fps=False, auto_chunk=True)
        assert exc_vfr.value.code == "unsupported_video_fps"


def test_mono_intrinsics_strict_meta_with_auto_chunk_and_params_dict(tmp_path, network):  # noqa: F811
    queues, _opened = network
    left = tmp_path / "left.mp4"
    left.write_bytes(b"fake-left-video")
    imu_path = tmp_path / "imu.npz"
    imu_path.write_bytes(_synthetic_npz(rate_hz=200.0, t_start=0.0, num_frames=300))
    intr = _valid_mono_intrinsics()
    api = EgoAnnoClient(WEB_KEY)

    # 1. submit_mono(..., params={"input_mode": "mono", "input_intrinsics": ...}, strict_meta=True)
    #    must succeed with ZERO mono_intrinsics_missing warning/error.
    params_dict = {"input_mode": "mono", "seed": 951267612, "input_intrinsics": intr}
    boundary = "ego-anno-" + IDEM.replace("-", "")
    expected_body = transport.Multipart(
        [("params", json.dumps(params_dict, separators=(",", ":")))],
        [
            ("left", left, "application/octet-stream"),
            ("imu", imu_path, "application/octet-stream", "imu.npz"),
        ],
        boundary=boundary,
    )
    sha = expected_body.sha256
    expected_body.close()

    queues["anneal.dex-gem.com"] = [lease(), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    jid = api.submit_mono(
        left,
        params=params_dict,
        imu=imu_path,
        idempotency_key=IDEM,
        normalize_fps=False,
        strict_meta=True,
    )
    assert jid == JOB
    assert api.last_meta_warnings == []

    # Also works when params is a JSON file path containing input_intrinsics.
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params_dict, separators=(",", ":")), encoding="utf-8")
    queues["anneal.dex-gem.com"] = [lease(), finalized(sha)]
    queues[COS_HOST] = [Response(200)]
    jid_file = api.submit_mono(
        left,
        params=params_file,
        imu=imu_path,
        idempotency_key=IDEM,
        normalize_fps=False,
        strict_meta=True,
    )
    assert jid_file == JOB
    assert api.last_meta_warnings == []

    # 2. submit_mono(..., intrinsics=valid, imu=valid, strict_meta=True, auto_chunk=True)
    #    must execute real recursive submit_e2e validation across all chunks without raising
    #    mono_intrinsics_missing.
    info_15fps_20s = media.StreamInfo(
        path=left,
        width=640,
        height=480,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=20.0,
        nb_frames=300,
        size_bytes=15,
    )
    uploaded_chunks = []

    def fake_slice(_ffmpeg, _src, dst, *, start_frame, frame_count, fps=15):
        dst.write_bytes(f"chunk-{start_frame}-{frame_count}".encode("utf-8"))

    def fake_finalize(self, upload_id, body_sha):
        uploaded_chunks.append((upload_id, body_sha))
        return {"annotation_job_id": JOB, "sha256": body_sha}

    with (
        mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")),
        mock.patch.object(client_mod, "probe_stream", return_value=info_15fps_20s),
        mock.patch.object(client_mod, "slice_video_chunk_ffmpeg", side_effect=fake_slice),
        mock.patch.object(client_mod, "cos_put", return_value=None),
        mock.patch.object(EgoAnnoClient, "finalize_upload", autospec=True, side_effect=fake_finalize),
    ):
        # Lease responses for 2 chunks (uuids derived from IDEM)
        import uuid as _uuid

        base = _uuid.UUID(IDEM)
        c0_id = str(_uuid.uuid5(base, "chunk-0"))
        c1_id = str(_uuid.uuid5(base, "chunk-1"))
        queues["anneal.dex-gem.com"] = [
            Response(307, headers={"Location": f"https://{COS_HOST}/c0", "X-Upload-Id": c0_id}),
            Response(307, headers={"Location": f"https://{COS_HOST}/c1", "X-Upload-Id": c1_id}),
        ]
        jids = api.submit_mono(
            left,
            intrinsics=intr,
            imu=imu_path,
            idempotency_key=IDEM,
            normalize_fps=False,
            strict_meta=True,
            auto_chunk=True,
        )
    assert jids == [JOB, JOB]
    assert len(uploaded_chunks) == 2
    assert api.last_meta_warnings == []


def test_sdk_imu_json_rejects_huge_timestamp_dos_fast():
    doc = json.loads(_valid_anneal_imu_json_bytes().decode("utf-8"))
    doc["samples"] = [
        {"timestamp_seconds": 0.0, "accelerometer": [0.0, 0.0, 9.78], "gyroscope": [0.0, 0.0, 0.0]},
        {"timestamp_seconds": 1e9, "accelerometer": [0.0, 0.0, 9.78], "gyroscope": [0.0, 0.0, 0.0]},
    ]
    raw = json.dumps(doc).encode("utf-8")
    t0 = time.monotonic()
    with pytest.raises(ImuValidationError) as exc:
        validate_imu_bytes(raw)
    assert exc.value.code == "imu_invalid"
    assert (time.monotonic() - t0) < 0.1


def test_auto_chunk_fails_closed_when_ffmpeg_or_probe_missing(tmp_path):
    left = tmp_path / "clip.mp4"
    left.write_bytes(b"fake")
    api = EgoAnnoClient(WEB_KEY)

    # 1. Missing ffmpeg/ffprobe raises ClientError instead of silently skipping chunking
    for tools in ((None, None), ("/bin/ffmpeg", None), (None, "/bin/ffprobe")):
        with mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=tools):
            with pytest.raises(ClientError) as exc:
                api.submit_mono(left, auto_chunk=True)
            assert exc.value.code == "ffmpeg_unavailable"

    # 2. Missing file raises ClientError
    with mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")):
        with pytest.raises(ClientError) as exc_missing:
            api.submit_mono(tmp_path / "does_not_exist.mp4", auto_chunk=True)
        assert exc_missing.value.code == "video_not_found"

    # 3. duration_sec=None raises ClientError instead of silently skipping chunking
    no_dur = media.StreamInfo(
        path=left,
        width=640,
        height=480,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=None,
        nb_frames=None,
        size_bytes=4,
    )
    with (
        mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")),
        mock.patch.object(client_mod, "probe_stream", return_value=no_dur),
    ):
        with pytest.raises(ClientError) as exc_dur:
            api.submit_mono(left, auto_chunk=True)
        assert exc_dur.value.code == "video_probe_failed"


def test_slice_imu_npz_window_preserves_boundary_frame_under_camera_jitter():
    # Realistic 300-frame clip with negative t0 pre-roll and sub-ms camera jitter,
    # specifically pushing boundary frame 240 past nominal t0 + 240/15 by +0.5ms
    # and frame 0 earlier by -0.3ms.
    t0 = -1.5
    num_frames = 300
    t_jittered = []
    for k in range(num_frames):
        jitter = 0.0002 * ((k % 5) - 2)  # -0.4ms .. +0.4ms
        if k == 0:
            jitter = -0.0003
        elif k == 240:
            jitter = 0.0005  # +0.5ms past nominal boundary!
        elif k == 299:
            jitter = 0.0004
        t_jittered.append(t0 + k / 15.0 + jitter)

    rate_hz = 200.0
    dt = 1.0 / rate_hz
    s_start = t_jittered[0] - 0.25
    s_end = t_jittered[-1] + 0.25
    n_samples = int(round((s_end - s_start) * rate_hz)) + 1
    gyro = [(s_start + i * dt, 0.01, -0.02, 0.03) for i in range(n_samples)]
    acc = [(s_start + i * dt, 0.0, 0.0, 9.78) for i in range(n_samples)]
    raw = build_imu_npz_bytes(t=t_jittered, gyro=gyro, acc=acc, calib_info=_calib_info(rate_hz))

    windows = plan_video_chunks(num_frames, overlap_frames=1)
    assert [(w.start_frame, w.end_frame) for w in windows] == [(0, 241), (240, 300)]

    # 1. Frame-indexed slicing (used by _maybe_submit_chunked) preserves exact frame counts
    #    even with pad_seconds=0.0 (bracketing guarantees strict temporal coverage).
    for pad in (0.150, 0.0):
        for win in windows:
            sliced = slice_imu_npz_window(
                raw,
                t_start=t0 + win.start_frame / 15.0,
                t_end=t0 + (win.end_frame - 1) / 15.0,
                start_frame=win.start_frame,
                end_frame=win.end_frame,
                pad_seconds=pad,
            )
            parsed = parse_imu_npz(sliced)
            assert len(parsed["t"]) == win.frame_count
            assert parsed["t"][0] == pytest.approx(t_jittered[win.start_frame])
            assert parsed["t"][-1] == pytest.approx(t_jittered[win.end_frame - 1])
            summary = validate_imu_npz(sliced)
            assert summary["video_frames"] == win.frame_count

    # 2. Time-range-only slicing (no start_frame/end_frame) ALSO preserves jittered boundary frame 240!
    for win in windows:
        sliced_time_only = slice_imu_npz_window(
            raw,
            t_start=t0 + win.start_frame / 15.0,
            t_end=t0 + (win.end_frame - 1) / 15.0,
            pad_seconds=0.150,
        )
        parsed_t = parse_imu_npz(sliced_time_only)
        assert len(parsed_t["t"]) == win.frame_count
        summary_t = validate_imu_npz(sliced_time_only)
        assert summary_t["video_frames"] == win.frame_count


def test_sdk_meta_and_imu_reject_huge_int_without_overflow_error() -> None:
    huge = 10**400

    with pytest.raises(MetaValidationError) as exc_imu:
        validate_submission_metadata(
            input_mode="mono", imu_summary={"acc_norm_median": huge}
        )
    assert exc_imu.value.code == "imu_unit_invalid"

    with pytest.raises(MetaValidationError) as exc_fps:
        validate_submission_metadata(input_mode="mono", source_fps=huge)
    assert exc_fps.value.code == "unsupported_source_fps"

    with pytest.raises(MetaValidationError) as exc_intr:
        validate_submission_metadata(
            input_mode="mono",
            intrinsics={
                "fx": huge,
                "fy": 600.0,
                "cx": 320.0,
                "cy": 240.0,
                "image_size": [640, 480],
            },
        )
    assert exc_intr.value.code == "input_intrinsics_invalid"

    ci_huge = _calib_info(200.0)
    ci_huge["clock_offset_s"] = huge
    raw_huge = build_imu_npz_bytes(
        t=[0.0, 1.0],
        gyro=[(-0.1, 0.0, 0.0, 0.0), (1.1, 0.0, 0.0, 0.0)],
        acc=[(-0.1, 0.0, 0.0, 9.8), (1.1, 0.0, 0.0, 9.8)],
        calib_info=ci_huge,
    )
    with pytest.raises(ImuValidationError) as exc_npz:
        validate_imu_npz(raw_huge)
    assert exc_npz.value.code == "invalid_imu"


def test_plan_video_chunks_imu_tail_right_alignment_and_compat():
    assert chunking.IMU_MIN_CHUNK_FRAMES == 61
    assert chunking.IMU_MIN_CHUNK_SECONDS == 4.0
    assert ego_anno.IMU_MIN_CHUNK_FRAMES == 61
    assert ego_anno.IMU_MIN_CHUNK_SECONDS == 4.0

    # 1. Real 45.0s (675 frames @ 15fps) stereo+IMU acceptance test regression:
    #    Without IMU: [0, 241), [210, 451), [420, 661), [630, 675) (45f / 3.0s tail)
    #    With IMU:    [0, 241), [210, 451), [420, 661), [614, 675) (61f / 4.0s tail, overlap=47 >= 31)
    wins_675_no_imu = plan_video_chunks(675, max_frames=241, overlap_frames=31, has_imu=False)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in wins_675_no_imu] == [
        (0, 241, 241, 0),
        (210, 451, 241, 31),
        (420, 661, 241, 31),
        (630, 675, 45, 31),
    ]
    assert plan_video_chunks(675, max_frames=241, overlap_frames=31) == wins_675_no_imu

    wins_675_imu = plan_video_chunks(675, max_frames=241, overlap_frames=31, has_imu=True)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in wins_675_imu] == [
        (0, 241, 241, 0),
        (210, 451, 241, 31),
        (420, 661, 241, 31),
        (614, 675, 61, 47),
    ]
    stitched_675 = stitch_chunk_frame_series(
        [
            ChunkResult(window=w, frames=[[float(i)] for i in range(w.start_frame, w.end_frame)])
            for w in wins_675_imu
        ]
    )
    assert stitched_675["total_frames"] == 675
    assert len(stitched_675["frames"]) == 675
    assert stitched_675["overlaps"] == [31, 31, 47]
    assert stitched_675["frames"][-1][0] == pytest.approx(674.0)

    # 2. 250 frames: without IMU tail is [210, 250) (40f); with IMU tail right-aligns to [189, 250) (61f)
    wins_250_no_imu = plan_video_chunks(250, overlap_frames=31, has_imu=False)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in wins_250_no_imu] == [
        (0, 241, 241, 0),
        (210, 250, 40, 31),
    ]
    wins_250_imu = plan_video_chunks(250, overlap_frames=31, has_imu=True)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in wins_250_imu] == [
        (0, 241, 241, 0),
        (189, 250, 61, 52),
    ]
    wins_250_imu_ov1 = plan_video_chunks(250, overlap_frames=1, has_imu=True)
    assert [(w.start_frame, w.end_frame, w.frame_count, w.overlap_with_prev) for w in wins_250_imu_ov1] == [
        (0, 241, 241, 0),
        (189, 250, 61, 52),
    ]

    # 3. 61-frame boundary & < 61 frames single-chunk passthrough (no crash; server handles 422)
    assert plan_video_chunks(61, has_imu=True) == [
        ChunkWindow(index=0, start_frame=0, end_frame=61, overlap_with_prev=0)
    ]
    assert plan_video_chunks(60, has_imu=True) == [
        ChunkWindow(index=0, start_frame=0, end_frame=60, overlap_with_prev=0)
    ]
    assert plan_video_chunks(45, has_imu=True) == [
        ChunkWindow(index=0, start_frame=0, end_frame=45, overlap_with_prev=0)
    ]
    assert plan_video_chunks(31, has_imu=True) == [
        ChunkWindow(index=0, start_frame=0, end_frame=31, overlap_with_prev=0)
    ]
    with pytest.raises(ChunkingError):
        plan_video_chunks(30, has_imu=True)

    # 4. Invalid has_imu type or max_frames < 61 with has_imu=True rejected
    with pytest.raises(ChunkingError):
        plan_video_chunks(300, has_imu="yes")  # type: ignore[arg-type]
    with pytest.raises(ChunkingError):
        plan_video_chunks(300, max_frames=60, has_imu=True)

    # 5. Universal invariant sweep for has_imu=True across lengths and overlaps
    for total in (242, 250, 270, 451, 452, 481, 485, 661, 675, 700, 1000):
        for overlap in (1, 5, 15, 31):
            wins = plan_video_chunks(total, overlap_frames=overlap, has_imu=True)
            assert wins[0].start_frame == 0
            assert wins[-1].end_frame == total
            for w in wins:
                assert 61 <= w.frame_count <= 241
            for prev, curr in zip(wins, wins[1:]):
                assert curr.start_frame > prev.start_frame
                assert prev.end_frame - curr.start_frame >= overlap
                assert curr.overlap_with_prev == prev.end_frame - curr.start_frame


def test_auto_chunk_675f_imu_right_aligns_tail_and_preserves_4s_imu_coverage(tmp_path):
    left = tmp_path / "left_45s.mp4"
    left.write_bytes(b"fake-left-45s")
    imu_path = tmp_path / "imu_675f.npz"
    imu_path.write_bytes(_synthetic_npz(rate_hz=200.0, t_start=0.0, num_frames=675))

    info_15fps_45s = media.StreamInfo(
        path=left,
        width=640,
        height=480,
        avg_fps=15.0,
        r_fps=15.0,
        effective_fps=15.0,
        duration_sec=45.0,
        nb_frames=675,
        size_bytes=13,
    )

    api = EgoAnnoClient(WEB_KEY)
    real_submit = EgoAnnoClient.submit_e2e

    def run_case(*, with_imu: bool):
        sliced_windows = []
        imu_spans = []

        def fake_slice(_ffmpeg, _src, dst, *, start_frame, frame_count, fps=15):
            sliced_windows.append((start_frame, start_frame + frame_count, frame_count))
            dst.write_bytes(f"chunk-{start_frame}-{frame_count}".encode("utf-8"))

        def spy_submit(self, *args, **kwargs):
            if kwargs.get("auto_chunk") is False:
                if kwargs.get("imu") is not None:
                    summary = validate_imu_npz(Path(kwargs["imu"]).read_bytes())
                    imu_spans.append((summary["video_frames"], summary["t_end"] - summary["t_start"]))
                return f"00000000-0000-4000-8000-00000000000{len(sliced_windows)}"
            return real_submit(self, *args, **kwargs)

        with (
            mock.patch.object(client_mod, "find_ffmpeg_tools", return_value=("/bin/ffmpeg", "/bin/ffprobe")),
            mock.patch.object(client_mod, "probe_stream", return_value=info_15fps_45s),
            mock.patch.object(client_mod, "slice_video_chunk_ffmpeg", side_effect=fake_slice),
            mock.patch.object(EgoAnnoClient, "submit_e2e", autospec=True, side_effect=spy_submit),
        ):
            jids = api.submit_mono(
                left,
                intrinsics=_valid_mono_intrinsics(),
                imu=imu_path if with_imu else None,
                normalize_fps=False,
                auto_chunk=True,
            )
        return jids, sliced_windows, imu_spans

    jids_imu, wins_imu, spans_imu = run_case(with_imu=True)
    assert len(jids_imu) == 4
    assert wins_imu == [
        (0, 241, 241),
        (210, 451, 241),
        (420, 661, 241),
        (614, 675, 61),
    ]
    assert [frames for frames, _ in spans_imu] == [241, 241, 241, 61]
    assert all(span >= 4.0 - 1e-6 for _, span in spans_imu)

    jids_no_imu, wins_no_imu, spans_no_imu = run_case(with_imu=False)
    assert len(jids_no_imu) == 4
    assert wins_no_imu == [
        (0, 241, 241),
        (210, 451, 241),
        (420, 661, 241),
        (630, 675, 45),
    ]
    assert spans_no_imu == []



# ---------------------------------------------------------------------------
# v0.9.3 regressions: seam-cut anchoring (discard incoming[:15]) & AR WGO merge
# ---------------------------------------------------------------------------


def test_stitch_chunk_frame_series_discards_incoming_15_and_anchors_at_seam_cut():
    """v0.9.3 [P1]: anchor SE(3) at cut = start + max(15, overlap // 2), discarding incoming[:15]."""
    wins = plan_video_chunks(400, overlap_frames=31)
    assert [(w.start_frame, w.end_frame, w.overlap_with_prev) for w in wins] == [
        (0, 241, 0),
        (210, 400, 31),
    ]
    start = wins[1].start_frame
    expected_cut = start + 15  # max(15, 31 // 2) == 15

    # Ground-truth smooth trajectory across [0, 400).
    gt = [_se3(0.01 * i, 0.05 * i, 0.01 * i, -0.02 * i) for i in range(400)]

    # Chunk 0 matches ground truth.
    c0_frames = [{"c2w": gt[i]} for i in range(wins[0].start_frame, wins[0].end_frame)]

    # Chunk 1 lives in a shifted local frame AND has severe warm-up corruption on incoming[:15]!
    local_shift_inv = chunking._se3_inv(_se3(0.42, 1.5, -0.8, 0.6))
    c1_frames = []
    for offset, g_idx in enumerate(range(wins[1].start_frame, wins[1].end_frame)):
        if offset < 15:
            # Corrupt warm-up frames incoming[0..14] by +0.5 m and +0.6 rad!
            bad_pose = _se3(0.01 * g_idx + 0.6, 0.05 * g_idx + 0.5, -0.4, 0.3)
            c1_frames.append({"c2w": bad_pose})
        else:
            c1_frames.append({"c2w": chunking._mat4_mul(local_shift_inv, gt[g_idx])})

    stitched = stitch_chunk_frame_series(
        [
            ChunkResult(window=wins[0], frames=c0_frames),
            ChunkResult(window=wins[1], frames=c1_frames),
        ]
    )
    assert stitched["total_frames"] == 400
    assert stitched["overlaps"] == [31]
    assert stitched["cuts"] == [expected_cut]

    # Pre-cut overlap [210, 225) must remain 100% untouched from chunk 0 (incoming[:15] discarded).
    for g_idx in range(start, expected_cut):
        got = stitched["frames"][g_idx]["c2w"]
        for r in range(4):
            for c in range(4):
                assert got[r][c] == pytest.approx(gt[g_idx][r][c], abs=1e-9)

    # Cut frame and entire post-cut tail [225, 400) must match ground truth exactly
    # (proving anchor is at incoming[15], never corrupted incoming[0]).
    for g_idx in (expected_cut, expected_cut + 5, wins[0].end_frame - 1, wins[0].end_frame, 399):
        got = stitched["frames"][g_idx]["c2w"]
        for r in range(4):
            for c in range(4):
                assert got[r][c] == pytest.approx(gt[g_idx][r][c], abs=1e-6)


def test_stitch_chunk_frame_series_large_right_aligned_overlap_uses_midpoint_cut():
    """For right-aligned IMU tail overlaps > 31 (e.g. 60 frames), cut = start + overlap // 2."""
    w0 = ChunkWindow(index=0, start_frame=0, end_frame=241, overlap_with_prev=0)
    w1 = ChunkWindow(index=1, start_frame=181, end_frame=242, overlap_with_prev=60)
    c0 = [[float(i)] for i in range(0, 241)]
    # Corrupt incoming[:30] with huge bogus value 999.0; post-midpoint matches ground truth.
    c1 = [[999.0 if off < 30 else float(181 + off)] for off in range(61)]
    stitched = stitch_chunk_frame_series(
        [ChunkResult(window=w0, frames=c0), ChunkResult(window=w1, frames=c1)]
    )
    assert stitched["cuts"] == [181 + 30]
    assert stitched["overlaps"] == [60]
    # Pre-cut frames [181, 211) must stay unpolluted by incoming[:30].
    for idx in range(181, 211):
        assert stitched["frames"][idx][0] == pytest.approx(float(idx), abs=1e-9)
    assert stitched["frames"][241][0] == pytest.approx(241.0, abs=1e-9)


def test_expand_wgo_carry_over_and_stitch_chunk_ar_wgo_merges_and_validates():
    """v0.9.3 [P1]: expand '=' within each window first, clip at seam midpoint, dedup across seams."""
    from ego_anno import expand_wgo_carry_over, stitch_chunk_ar_wgo
    from ego_anno.rendering import labels as render_labels

    # 1. Standalone expand_wgo_carry_over covers L:/R: (comma/pipe/semicolon/reversed), B:, bare '='.
    expanded = expand_wgo_carry_over(
        [
            {"start_sec": 0.0, "end_sec": 1.0, "subtask": "L: pick up mug, R: hold phone"},
            {"start_sec": 1.0, "end_sec": 2.0, "subtask": "L: = | R: put down phone"},
            {"start_sec": 2.0, "end_sec": 3.0, "subtask": "R: =; L: set down mug"},
            {"start_sec": 3.0, "end_sec": 4.0, "subtask": "B: lift tray"},
            {"start_sec": 4.0, "end_sec": 5.0, "subtask": "B: ="},
            {"start_sec": 5.0, "end_sec": 6.0, "subtask": "="},
        ]
    )
    assert [s["subtask"] for s in expanded] == [
        "L: pick up mug, R: hold phone",
        "L: pick up mug, R: put down phone",
        "L: set down mug, R: put down phone",
        "B: lift tray",
        "B: lift tray",
        "B: lift tray",
    ]

    # 2. Cross-window stitching with 31-frame overlap:
    #    W0: [0, 241) -> [0.0, 16.066667) s
    #    W1: [210, 451) -> [14.0, 30.066667) s
    #    Seam cut: frame 210 + 15 = 225 -> 15.0 s (overlap midpoint).
    wins = plan_video_chunks(451, overlap_frames=31)
    assert [(w.start_frame, w.end_frame) for w in wins] == [(0, 241), (210, 451)]

    w0_wgo = [
        {"start_sec": 0.0, "end_sec": 8.0, "subtask": "L: hold bowl, R: pick up spoon"},
        {"start_sec": 8.0, "end_sec": 16.0, "subtask": "L: =, R: stir soup"},
    ]
    # W1 defines L: hold bowl only in [0.0, 0.8) (BEFORE cut at local 1.0s!),
    # then uses L: = after the cut. Expanding before clipping preserves "hold bowl"!
    w1_wgo = [
        {"start_sec": 0.0, "end_sec": 0.8, "subtask": "L: hold bowl, R: stir soup"},
        {"start_sec": 0.8, "end_sec": 2.0, "subtask": "L: =, R: stir soup"},
        {"start_sec": 2.0, "end_sec": 6.0, "subtask": "L: =, R: put down spoon"},
    ]
    stitched = stitch_chunk_ar_wgo(wins, [w0_wgo, w1_wgo], fps=15.0)

    # Must pass official renderer validate_raw_wgo!
    validated = render_labels.validate_raw_wgo(stitched)
    assert len(validated["segments"]) == len(stitched)

    # No literal '=' remains anywhere.
    assert all("=" not in seg["subtask"] for seg in stitched)
    # Straddling "L: hold bowl, R: stir soup" across 15.0s seam must merge into ONE [8.0, 16.0) segment!
    assert stitched == [
        {"start_sec": 0.0, "end_sec": 8.0, "subtask": "L: hold bowl, R: pick up spoon"},
        {"start_sec": 8.0, "end_sec": 16.0, "subtask": "L: hold bowl, R: stir soup"},
        {"start_sec": 16.0, "end_sec": 20.0, "subtask": "L: hold bowl, R: put down spoon"},
    ]

    # 3. Cross-seam dangling '=' fallback: W1 opens directly with 'L: =' (no intra-window antecedent).
    w1_dangling = [
        {"start_sec": 0.0, "end_sec": 4.0, "subtask": "L: =, R: rinse spoon"},
    ]
    stitched_dangling = stitch_chunk_ar_wgo(wins, [w0_wgo, w1_dangling], fps=15.0)
    assert stitched_dangling[-1] == {
        "start_sec": 15.0,
        "end_sec": 18.0,
        "subtask": "L: hold bowl, R: rinse spoon",
    }
    render_labels.validate_raw_wgo(stitched_dangling)
