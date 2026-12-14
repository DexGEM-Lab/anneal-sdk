"""Unit tests for native cosmos-handhead-window/v1 rendering, decode156 parity, and raw ar-wgo.json labels."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

np = pytest.importorskip("numpy")

from ego_anno.rendering import COSMOS_SCHEMAS, decode156, labels, render_video_result  # noqa: E402 — optional dependencies must be available before rendering imports.
from ego_anno.rendering.cosmos_e2e import CosmosHandHeadWindowDocument  # noqa: E402 — optional dependencies must be available before rendering imports.

REPO_ROOT = Path(__file__).resolve().parents[3]
EXECUTOR_DECODE156 = REPO_ROOT / "services/e2e/runtime/deployment/cosmos_e2e_executor/decode156.py"


def _load_executor_decode156():
    spec = importlib.util.spec_from_file_location("executor_decode156", EXECUTOR_DECODE156)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_action(num_steps: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    action = np.zeros((num_steps, 156), dtype=np.float64)
    # Deliberately non-orthogonal rot6d predictions so SVD vs Gram-Schmidt diverge
    action[:, 0:3] = rng.uniform(-0.02, 0.02, size=(num_steps, 3))
    action[:, 3:6] = np.array([1.0, 0.0, 0.0]) + rng.normal(0.0, 0.15, size=(num_steps, 3))
    action[:, 6:9] = np.array([0.0, 1.0, 0.0]) + rng.normal(0.0, 0.15, size=(num_steps, 3))
    for side in ("right", "left"):
        ws = decode156.WRIST[side]
        ts = decode156.TIPS[side]
        rs = decode156.REMAINING[side]
        action[:, ws.start:ws.start + 3] = np.array([0.15 if side == "right" else -0.15, 0.1, 0.5]) + rng.normal(0.0, 0.01, size=(num_steps, 3))
        action[:, ws.start + 3:ws.start + 6] = np.array([1.0, 0.0, 0.0]) + rng.normal(0.0, 0.15, size=(num_steps, 3))
        action[:, ws.start + 6:ws.start + 9] = np.array([0.0, 1.0, 0.0]) + rng.normal(0.0, 0.15, size=(num_steps, 3))
        action[:, ts] = rng.uniform(-0.08, 0.08, size=(num_steps, 15))
        action[:, rs] = rng.uniform(-0.06, 0.06, size=(num_steps, 45))
    return action


def _window_doc(num_frames: int = 6, *, camera_known: bool = True, receipt_num_frames: int | None = None) -> dict:
    action = _synthetic_action(num_frames - 1)
    receipt_cam = {
        "camera_known": camera_known,
        "depth_mode": "physical",
        "alpha": 1.0,
    }
    if camera_known:
        receipt_cam["source_size_wh"] = [320, 240]
        receipt_cam["source_K"] = [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]]
    return {
        "schema": "cosmos-handhead-window/v1",
        "fps": 15,
        "num_frames": num_frames,
        "num_actions": num_frames - 1,
        "action": action.tolist(),
        "frame_alignment": "row k pairs RGB frame k+1 (I_k -> I_{k+1}); frame 0 has no hand output",
        "receipt": {
            "num_frames": receipt_num_frames if receipt_num_frames is not None else num_frames,
            "camera": receipt_cam,
        },
    }


def test_decode156_exact_parity_with_executor_and_svd_vs_gram_schmidt_invariants():
    action = _synthetic_action(25, seed=42)
    sample = _synthetic_action(25, seed=99)

    # Non-orthogonal rot6d MUST produce distinct rotations under SVD vs Gram-Schmidt
    cam_rot6d = action[:, 3:9]
    r_gs = decode156.rot6d_to_matrix_camera(cam_rot6d)
    r_svd = decode156.rot6d_to_matrix(cam_rot6d)
    assert np.max(np.abs(r_gs - r_svd)) > 1e-3
    assert np.allclose(np.linalg.det(r_gs), 1.0, atol=1e-9)
    assert np.allclose(np.linalg.det(r_svd), 1.0, atol=1e-9)
    assert np.allclose(r_gs @ r_gs.transpose(0, 2, 1), np.eye(3), atol=1e-9)
    assert np.allclose(r_svd @ r_svd.transpose(0, 2, 1), np.eye(3), atol=1e-9)

    if EXECUTOR_DECODE156.is_file():
        ref = _load_executor_decode156()
        np.testing.assert_allclose(decode156.rot6d_to_matrix(cam_rot6d), ref.rot6d_to_matrix(cam_rot6d), rtol=0, atol=1e-12)
        np.testing.assert_allclose(decode156.rot6d_to_matrix_camera(cam_rot6d), ref.rot6d_to_matrix_camera(cam_rot6d), rtol=0, atol=1e-12)
        np.testing.assert_allclose(decode156.integrate_camera9(action[:, :9]), ref.integrate_camera9(action[:, :9]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(decode156.integrate_hybrid(action[:, :9], sample[:, :9]), ref.integrate_hybrid(action[:, :9], sample[:, :9]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(decode156.sample_rotations(sample[:, :9]), ref.sample_rotations(sample[:, :9]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(decode156.decode_hands(action), ref.decode_hands(action), rtol=0, atol=1e-12)


def test_window_document_stereo_padded_uses_top_level_count_not_receipt():
    assert "cosmos-handhead-window/v1" in COSMOS_SCHEMAS
    # Stereo padded: real clip has 61 frames (60 actions), receipt.num_frames stays 241
    doc = _window_doc(num_frames=61, camera_known=True, receipt_num_frames=241)
    converted = CosmosHandHeadWindowDocument.convert(doc)
    meta = converted["Metadata"]
    assert meta["source_schema"] == "cosmos-handhead-window/v1"
    assert meta["帧数"] == 61
    assert len(converted["逐帧轨迹"]) == 61
    assert meta["source_size_wh"] == [320, 240]
    assert meta["相机内参"] == [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]]

    # Frame 0 is identity with no hands; frame 1+ have projected 2D coordinates & 3D world joints
    frame0 = converted["逐帧轨迹"][0]["帧1"]
    np.testing.assert_allclose(frame0["相机世界位姿"], np.eye(4), atol=1e-12)
    assert frame0["手0"] is None and frame0["手1"] is None
    frame1 = converted["逐帧轨迹"][1]["帧2"]
    assert frame1["手0"]["左或右"] == "left"
    assert frame1["手1"]["左或右"] == "right"
    assert frame1["手0"]["手部21点投影坐标"] is not None
    assert len(frame1["手0"]["手部21点投影坐标"]) == 21

    # Verify camera pose trajectory matches Gram-Schmidt integrate_camera9 (NOT SVD)
    expected_poses = decode156.integrate_camera9(np.asarray(doc["action"])[:, :9])
    actual_poses = np.asarray([entry[f"帧{i + 1}"]["相机世界位姿"] for i, entry in enumerate(converted["逐帧轨迹"])])
    np.testing.assert_allclose(actual_poses, expected_poses, rtol=0, atol=1e-12)


def test_window_document_mono_without_intrinsics_returns_none_camera():
    doc = _window_doc(num_frames=8, camera_known=False)
    converted = CosmosHandHeadWindowDocument.convert(doc)
    meta = converted["Metadata"]
    assert meta["帧数"] == 8
    assert meta["相机内参"] is None
    assert meta["source_size_wh"] is None
    frame1 = converted["逐帧轨迹"][1]["帧2"]
    assert frame1["手0"]["手部21点投影坐标"] is None
    assert frame1["手1"]["手部21点投影坐标"] is None
    assert np.isfinite(np.asarray(frame1["手0"]["手部21点坐标"])).all()


def test_window_document_explicit_camera_override_and_mismatch_rejection():
    doc = _window_doc(num_frames=6, camera_known=False)
    override = {
        "source_size_wh": [640, 480],
        "source_K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
    }
    converted = CosmosHandHeadWindowDocument.convert(doc, camera=override)
    assert converted["Metadata"]["source_size_wh"] == [640, 480]
    assert converted["Metadata"]["相机内参"] == override["source_K"]

    bad = dict(doc, num_frames=99)
    with pytest.raises(ValueError, match="num_frames"):
        CosmosHandHeadWindowDocument.convert(bad)


def test_raw_ar_wgo_label_validation():
    raw = [
        {"start_sec": 1.0, "end_sec": 2.0, "subtask": "Fold the cloth."},
        {"start_sec": 0.0, "end_sec": 1.0, "subtask": "Adjust the cloth."},
    ]
    checked = labels.validate_raw_wgo(raw)
    assert checked["segments"] == [(0.0, 1.0, "Adjust the cloth."), (1.0, 2.0, "Fold the cloth.")]
    assert checked["input_sha256"] is None
    assert checked["target_identity_sha256"] is None
    assert len(checked["content_sha256"]) == 64

    with pytest.raises(ValueError, match="list"):
        labels.validate_raw_wgo({"not": "a list"})
    with pytest.raises(ValueError, match="start_sec < end_sec"):
        labels.validate_raw_wgo([{"start_sec": 2.0, "end_sec": 1.0, "subtask": "bad"}])


@pytest.mark.parametrize("camera_known", [False, True])
def test_render_video_result_native_window_and_raw_wgo(tmp_path, camera_known):
    cv2 = pytest.importorskip("cv2")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed on PATH")
    num_frames = 6
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(num_frames):
        frame = np.full((240, 320, 3), 40 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    result_path = tmp_path / "dm-native-result.json"
    result_path.write_text(json.dumps(_window_doc(num_frames=num_frames, camera_known=camera_known, receipt_num_frames=241)))
    labels_path = tmp_path / "ar-wgo.json"
    labels_path.write_text(json.dumps([
        {"start_sec": 0.0, "end_sec": 0.2, "subtask": "Reach forward."},
        {"start_sec": 0.2, "end_sec": 0.4, "subtask": "Grasp object."},
    ]))
    out_path = tmp_path / "rendered.mp4"
    produced = render_video_result(result_path, video_path, out_path, width=640, height=360, labels=labels_path)
    assert produced == out_path.resolve()
    assert out_path.is_file() and out_path.stat().st_size > 1000
    cap = cv2.VideoCapture(str(out_path))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == num_frames
    finally:
        cap.release()


def test_is_cosmos_and_output_fps_accept_anneal_motion_v2():
    """anneal.motion.v2 must be recognized by _is_cosmos so --fps is read from metadata."""
    from anneal.rendering import render_ego_json_overlay as overlay

    doc = {"Metadata": {"source_schema": "anneal.motion.v2", "fps": 15.0}}
    assert overlay._is_cosmos(doc) is True
    assert overlay._output_fps(doc, requested=None) == 15.0
    assert overlay._output_fps(doc, requested=15.0) == 15.0
    with pytest.raises(SystemExit, match="must equal Cosmos metadata fps"):
        overlay._output_fps(doc, requested=30.0)

