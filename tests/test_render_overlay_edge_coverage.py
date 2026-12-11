"""Synthetic geometry and raster boundaries, with external processes forbidden."""
import subprocess
import sys

import numpy as np
from types import SimpleNamespace
import pytest

from ego_anno import rendering as wrapper
from ego_anno.rendering import render_ego_json_overlay as overlay
from ego_anno.transport import ClientError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external process")
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(wrapper.shutil, "which", lambda name: None)


@pytest.mark.parametrize("target", [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]])
def test_rotation_between(target):
    source = np.array([1., 0, 0])
    rotation = overlay._rotation_between(source, np.array(target, dtype=float))
    np.testing.assert_allclose(rotation @ source, target, atol=1e-7)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
    assert np.linalg.det(rotation) == pytest.approx(1)


def test_intrinsics_translation_and_invalid_depth():
    pose = np.eye(4)
    pose[:3, 3] = [10, 20, 30]
    points = np.array([[11, 22, 32], [10, 20, 29], [np.nan, 20, 32]])
    camera = overlay._camera_coordinates(points, pose)
    pixels, depth, valid = overlay._project_camera(camera, np.array([[100, 0, 50], [0, 80, 40], [0, 0, 1]]))
    np.testing.assert_allclose(pixels[0], [100, 120])
    assert valid.tolist() == [True, False, False]
    assert np.isnan(pixels[1:]).all()
    np.testing.assert_allclose(depth[:2], [2, -1])


def test_anchored_affine_and_degenerate_inputs(monkeypatch):
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 1, 0.]])
    target = source * [2, 3, 4] + [5, 6, 7]
    fit = overlay._anchored_affine(source, target)
    assert fit is not None
    np.testing.assert_allclose(overlay._apply_anchored_affine(source, source[0], fit), target, atol=1e-10)
    assert overlay._anchored_affine(source[:3], target[:3]) is None
    assert overlay._anchored_affine(np.zeros_like(source), target) is None
    target[0] = np.nan
    assert overlay._anchored_affine(source, target) is None
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("synthetic")
    monkeypatch.setattr(np.linalg, "lstsq", fail)
    assert overlay._anchored_affine(source, source) is None


@pytest.mark.parametrize("alpha,edges", [(1., False), (0.5, True), (1., True)])
def test_mesh_raster_clipping(alpha, edges):
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    pixels = np.array([[10., 10], [50, 10], [30, 50]])
    xyz = np.column_stack((pixels, np.ones(3)))
    faces = np.array([[0, 1, 2], [0, 0, 0]])
    assert overlay._draw_mesh_pixels(canvas, pixels, xyz, faces, (40, 180, 220), alpha, edges) == 1
    assert canvas[25, 30].sum() > 0
    before = canvas.copy()
    assert overlay._draw_mesh_pixels(canvas, pixels + 1000, xyz, faces, (255, 0, 0)) == 0
    xyz[:, 2] = -1
    assert overlay._draw_mesh_pixels(canvas, pixels, xyz, faces, (255, 0, 0)) == 0
    np.testing.assert_array_equal(canvas, before)


def test_skeleton_drawing_and_world_projection():
    canvas = np.zeros((120, 160, 3), dtype=np.uint8)
    pixels = np.column_stack((np.linspace(20, 120, 21), np.linspace(20, 80, 21)))
    pixels[1] = np.nan
    pixels[2] = 10000
    overlay._draw_source_skeleton(canvas, pixels, (30, 200, 90))
    assert canvas.any()
    view = {"eye": np.zeros(3), "right": np.array([1, 0, 0]), "up": np.array([0, 1, 0]),
            "forward": np.array([0, 0, 1]), "focal": 50., "cx": 80., "cy": 60.}
    joints = np.column_stack((np.linspace(-.5, .5, 21), np.zeros(21), np.ones(21)))
    projected, _, valid, xyz = overlay._project_view(joints, view, (160, 120))
    np.testing.assert_allclose(projected[[0, -1]], [[55, 60], [105, 60]])
    np.testing.assert_allclose(xyz, joints)
    assert valid.all()
    overlay._draw_world_skeleton(canvas, joints, view, (255, 0, 0))
    overlay._draw_view_line(canvas, joints, view, (0, 255, 0))
    assert canvas[60, 80].any()


def test_track_filters():
    values = np.array([0., 2, 0, 4])
    np.testing.assert_array_equal(overlay._rolling_extreme(values, 1, True), [2, 2, 4, 4])
    np.testing.assert_array_equal(overlay._rolling_extreme(values, 1, False), [0, 0, 0, 0])
    np.testing.assert_allclose(overlay._deadband_follow(values, 1), [0, 1, 1, 3])
    np.testing.assert_allclose(overlay._slew_limit(values, 1), [0, 1, 0, 1])
    assert overlay._deadband_follow(np.empty((0, 3)), 1).shape == (0, 3)
    assert overlay._slew_limit(np.empty((0, 3)), 1).shape == (0, 3)
    np.testing.assert_allclose(overlay._gaussian_smooth(np.ones((4, 3)), 2), 1)
    np.testing.assert_array_equal(overlay._gaussian_smooth(values, 0), values)
    np.testing.assert_array_equal(overlay._fill_invalid(values, [False] * 4), np.zeros(4))
    np.testing.assert_array_equal(overlay._fill_invalid(values, [True, False, False, True]), [0, 0, 4, 4])


def test_floor_and_world_up():
    up, metadata = overlay._estimate_world_up(np.eye(4)[None], np.array([False]), np.array([0., -2, 0]))
    np.testing.assert_allclose(up, [0, -1, 0])
    assert metadata["branch"] == "given"
    h1, h2 = overlay._horizontal_basis(up, up)
    assert np.dot(up, h1) == pytest.approx(0)
    assert np.dot(up, h2) == pytest.approx(0)
    np.testing.assert_allclose(overlay._rotate_about(np.array([1., 0, 0]), np.array([0., 0, 1]), np.pi / 2),
                               [0, 1, 0], atol=1e-7)
    assert all(np.isfinite(value).all() for value in overlay._floor_plane(np.empty((0, 3)), up, h1).values())


def test_letterbox_and_pil_text(monkeypatch):
    canvas = overlay._resize_to_contain(np.full((10, 20, 3), 200, dtype=np.uint8), 40, 40)
    np.testing.assert_array_equal(canvas[10:30], 200)
    np.testing.assert_array_equal(canvas[0, 0], list(overlay.BAND_BG_COLOR))
    overlay._put_text_mixed(canvas, "ASCII", (1, 20), 12, (255, 255, 255))
    # Exercise the optional PIL adapter without requiring Pillow in the render extra.
    draws = []
    monkeypatch.setattr(overlay, "Image", SimpleNamespace(fromarray=lambda array: array))
    monkeypatch.setattr(overlay, "ImageDraw", SimpleNamespace(
        Draw=lambda image: SimpleNamespace(text=lambda *a, **k: draws.append((a, k)))))
    font = object()
    monkeypatch.setattr(overlay, "_text_font", lambda size: font)
    overlay._put_text_mixed(canvas, "é", (1, 1), 12, (255, 200, 100))
    assert draws[0][0] == ((1, 1), "é")
    assert draws[0][1]["font"] is font
    assert draws[0][1]["fill"] == (100, 200, 255)
    assert overlay._wrap_text("", 0, .5, 1, 20) == []
    lines = overlay._wrap_text("one two three", 0, .5, 1, 30)
    assert " ".join(lines) == "one two three"
    assert len(lines) > 1


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_dimension_validation(value):
    assert not wrapper._positive_integer(value)
    with pytest.raises(ClientError):
        wrapper._check_output_dimensions(value, 200, [200, 200])


@pytest.mark.parametrize("world_up", ["0,0,0", "nan,1,0", "1,2", "bad", 42])
def test_world_up_argument_errors(world_up):
    with pytest.raises(ClientError, match="world-up"):
        wrapper._world_up_argument(world_up)


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_legacy_rate(fps):
    with pytest.raises(SystemExit, match="finite and positive"):
        overlay._output_fps({"Metadata": {}}, fps)


def test_rate_and_layout_arguments():
    document = {"Metadata": {"source_schema": "cosmos-e2e-result/v1", "fps": 15}}
    assert overlay._output_fps(document, None) == 15
    with pytest.raises(SystemExit, match="must equal"):
        overlay._output_fps(document, 30)
    with pytest.raises(SystemExit, match="required"):
        overlay._output_fps({"Metadata": {}}, None)
    assert wrapper._world_up_argument("0,-1,0") == ["--world-up", "0.0,-1.0,0.0"]
    assert wrapper._world_up_argument(None) == []
    assert wrapper._layout_argument("two-pane") == ["--layout", "two-pane"]
    with pytest.raises(ClientError, match="layout"):
        wrapper._layout_argument("unknown")


@pytest.mark.parametrize("change,message", [({"schema": "bad"}, "schema"),
    ({"num_frames": 1}, "at least"), ({"num_frames": 3}, "frame count"),
    ({"fps": 30}, "fps"), ({"width": True}, "width")])
def test_submission_error_branches(change, message):
    submission = {"schema": "ego-anno-e2e-input/v1", "pipeline": "e2e", "num_frames": 2,
                  "fps": 15, "width": 640, "height": 480, **change}
    with pytest.raises(ClientError, match=message):
        wrapper._validate_submission(submission, {"num_frames": 2, "fps": 15}, None)


def test_json_and_collision_errors(tmp_path):
    path = tmp_path / "document.json"
    with pytest.raises(ClientError, match="cannot read"):
        wrapper._read_object(path, "result")
    path.write_text("[]")
    with pytest.raises(ClientError, match="JSON object"):
        wrapper._read_object(path, "result")
    path.write_text('{"x": 1}')
    assert wrapper._read_object(path, "result") == {"x": 1}
    alias = tmp_path / "alias"
    alias.hardlink_to(path)
    with pytest.raises(ClientError, match="overwrite"):
        wrapper._refuse_collision(alias, [path])


def test_trajectory_excludes_future_and_nan():
    points = np.array([[0., 0, 0], [np.nan, 0, 0], [2, 0, 0], [3, 0, 0]])
    np.testing.assert_array_equal(overlay._trajectory_upto(points, 2), points[[0, 2]])
    assert overlay._trajectory_upto(points, -1).shape == (0, 3)


@pytest.mark.parametrize("notice,labels", [(None, ["AR: pour"]), ("AR labels absent", None), (None, None)])
def test_caption_band_preserves_video_pixels(notice, labels):
    canvas = np.full((360, 640, 3), 180, dtype=np.uint8)
    overlay._draw_subtitle(canvas, "", "Measured hand movement", 0, 10, 165,
                           label_lines=labels, label_notice=notice)
    np.testing.assert_array_equal(canvas[:195], 180)
    assert (canvas[200] < 180).all()


def test_label_half_open_intervals_and_subtitle_cursor():
    segments = [(0, 1, "first"), (1, 2, "second")]
    assert overlay._label_lines_for_frame(segments, 1, "", 500) == ["second"]
    assert overlay._label_lines_for_frame(segments, 2, "", 500) == []
    assert overlay._label_lines_for_frame(segments, 1, "AR: ", 500) == ["AR: second"]
    assert len(overlay._label_lines_for_frame([(0, 2, "word " * 30)], 1, "", 50)) == 2
    rows = [{"起始帧": [2, 3], "总体描述": " action "}]
    assert overlay._subtitle_for_frame(rows, 0, 0) == ("", "", 0)
    assert overlay._subtitle_for_frame(rows, 1, 0) == ("", "action", 0)
    assert overlay._subtitle_for_frame(rows, 3, 0) == ("", "", 1)
    assert overlay._subtitle_for_frame([], 0, 0, cosmos=True) == ("", "", 0)
    assert overlay._subtitle_for_frame([], 1, 0, cosmos=True) == ("", "", 0)


@pytest.mark.parametrize("arguments,code", [(["--help"], 0), ([], 2),
    (["x.json", "--video", "x.mp4", "-o", "out.mp4", "--layout", "bad"], 2)])
def test_cli_parser_exits_before_io(monkeypatch, arguments, code):
    monkeypatch.setattr(sys, "argv", ["overlay", *arguments])
    with pytest.raises(SystemExit) as caught:
        overlay.main()
    assert caught.value.code == code


@pytest.mark.parametrize("value", ["bad", "0,0,0", "nan,0,1", "1,2"])
def test_cli_world_up_rejected_before_loading(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["overlay", "x.json", "--video", "x.mp4",
                                             "-o", "out.mp4", "--world-up", value])
    with pytest.raises(SystemExit, match="world-up"):
        overlay.main()


def test_wrapper_process_error_and_environment(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("EGO_ANNO_API_KEY", "private")
    monkeypatch.setenv("OTHER_API_KEY", "private")
    environment = wrapper._subprocess_environment()
    assert "EGO_ANNO_API_KEY" not in environment
    assert "OTHER_API_KEY" not in environment
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stderr="synthetic encoder error", stdout=""))
    with pytest.raises(ClientError, match="synthetic encoder error"):
        wrapper._run(["fake"], environment, "encoder")


@pytest.mark.parametrize("width,height", [(1920, 1080), (640, 480), (1280, 720)])
def test_pane_layout_fills_width(width, height):
    layout = overlay._three_pane_layout(width, height)
    panes = layout["panes"]
    assert sum(pane[2] for pane in panes) == width
    assert panes[0][0] == 0
    assert panes[-1][0] + panes[-1][2] == width
    assert layout["pane_height"] + layout["band"] == height


@pytest.mark.parametrize("opened,count,rate,requested,message", [
    (False, 2, 15, None, "decode"), (True, 3, 15, None, "frames"),
    (True, 2, 15, 0, "positive"), (True, 2, 15, 30, "reports"),
    (True, 2, 0, None, "frame rate"), (True, 2, 15, None, None),
    (True, 2, 0, 30, None)])
def test_dag_video_validation_uses_capture_stub(opened, count, rate, requested, message):
    cv = SimpleNamespace(CAP_PROP_FRAME_COUNT=1, CAP_PROP_FPS=2)
    capture = SimpleNamespace(isOpened=lambda: opened, get=lambda key: count if key == 1 else rate)
    if message:
        with pytest.raises(ClientError, match=message):
            wrapper._validate_dag_video(cv, capture, 2, requested)
    else:
        assert wrapper._validate_dag_video(cv, capture, 2, requested) == (requested or rate)


@pytest.mark.parametrize("document,message", [({}, "Metadata"),
    ({"Metadata": {}}, "schema"),
    ({"Metadata": {"schema": wrapper.DAG_SCHEMA, "帧数": True}}, "positive"),
    ({"Metadata": {"schema": wrapper.DAG_SCHEMA, "帧数": 1}, "逐帧轨迹": []}, "entries"),
    ({"Metadata": {"schema": wrapper.DAG_SCHEMA, "帧数": 1}, "逐帧轨迹": [{}]}, "keyed")])
def test_dag_document_errors(document, message):
    with pytest.raises(ClientError, match=message):
        wrapper._validate_dag_document(document)


def test_mano_shape_copy_keeps_original_and_other_measurements(tmp_path):
    hand = {"beta参数": [1] * 10, "joints": [1, 2, 3]}
    document = {"逐帧轨迹": [{"帧1": {"手0": hand}}, None, {"a": 1, "b": 2}, {"帧4": None}]}
    prepared = wrapper._without_mano_shapes(document)
    assert prepared["逐帧轨迹"][0]["帧1"]["手0"]["beta参数"] is None
    assert hand["beta参数"] == [1] * 10
    assert prepared["逐帧轨迹"][0]["帧1"]["手0"]["joints"] == [1, 2, 3]
    assert prepared["逐帧轨迹"][1:] == document["逐帧轨迹"][1:]
    path = tmp_path / "prepared.json"
    wrapper._write_document(path, prepared)
    assert wrapper._read_object(path, "prepared") == prepared


@pytest.mark.parametrize("content,message", [("bad json", "cannot read"), ("42", "JSON object"),
    ('[{"start_sec": 2, "end_sec": 1, "subtask": "bad"}]', "invalid"),
    ('{"schema":"bad"}', "invalid")])
def test_labels_input_error_envelopes(tmp_path, content, message):
    path = tmp_path / "labels.json"
    path.write_text(content)
    with pytest.raises(ClientError, match=message):
        wrapper._prepare_labels(path, tmp_path / "video.mp4")


def test_raw_labels_and_model_asset_paths(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text('[{"start_sec": 0, "end_sec": 1, "subtask": "pour"}]')
    assert wrapper._prepare_labels(labels, tmp_path / "unused") == labels.resolve()
    with pytest.raises(ClientError, match="does not exist"):
        wrapper._check_mano_dir(tmp_path / "missing")
    with pytest.raises(ClientError, match="missing"):
        wrapper._check_mano_dir(tmp_path)
    (tmp_path / "HAND_LEFT.pkl").touch()
    with pytest.raises(ClientError, match="missing"):
        wrapper._check_mano_dir(tmp_path)
    (tmp_path / "HAND_RIGHT.pkl").touch()
    assert wrapper._check_mano_dir(tmp_path) == tmp_path.resolve()
