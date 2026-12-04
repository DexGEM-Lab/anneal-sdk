#!/usr/bin/env python3
"""Inspect decoded 3D hand joints & head trajectory and render a customized offline MP4.

Demonstrates:
1. Loading ``dm-native-result.json`` (schema ``cosmos-handhead-window/v1``) and optional ``ar-wgo.json``
2. Decoding the 156-D physical action array in Python via ``ego_anno.rendering.decode156``:
   - Gram-Schmidt SE(3) camera trajectory ``c2w`` (shape ``[N, 4, 4]``)
   - SVD-projected camera-frame 21-joint hands (shape ``[N-1, 2, 21, 3]``, sides: right, left)
   - World-frame 3D hand joints (shape ``[N-1, 2, 21, 3]``)
3. Rendering a customized MP4 with ``ego_anno.rendering.render_video_result`` (layout, resolution,
   world-up vector, camera override, licensed MANO surface directory, and AR action captions).

Usage:
    # Inspect 3D kinematics + render a 1280x720 three-pane MP4:
    python3 examples/custom_render.py \
        --result ./out_dir/dm-native-result.json \
        --video ./clip.mp4 \
        --labels ./out_dir/ar-wgo.json \
        --width 1280 --height 720 \
        -o ./custom_preview.mp4

    # Inspect decoded 3D arrays in Python without rendering video:
    python3 examples/custom_render.py \
        --result ./out_dir/dm-native-result.json \
        --labels ./out_dir/ar-wgo.json \
        --inspect-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from ego_anno import ClientError
from ego_anno.rendering import decode156, labels as ar_labels, render_video_result


def inspect_native_result(result_path: Path, labels_path: Path | None = None) -> dict[str, np.ndarray]:
    """Decode a cosmos-handhead-window/v1 JSON into 3D camera poses and hand joints."""
    doc = json.loads(result_path.read_text(encoding="utf-8"))
    schema = doc.get("schema")
    if schema != "cosmos-handhead-window/v1":
        print(f"Schema: {schema} (156-D decode summary applies to cosmos-handhead-window/v1)")
        return {}

    action = np.asarray(doc["action"], dtype=np.float64)
    num_frames = int(doc["num_frames"])
    fps = float(doc.get("fps", 15))
    cam_receipt = (doc.get("receipt") or {}).get("camera") or {}

    # 1. Head / camera trajectory: Gram-Schmidt SE(3) chaining from channels [0:9)
    #    Frame 0 is identity; action row k transitions frame k -> k+1.
    c2w = decode156.integrate_camera9(action[:, decode156.CAMERA9])  # (N, 4, 4)
    cam_positions = c2w[:, :3, 3]
    step_lengths = np.linalg.norm(np.diff(cam_positions, axis=0), axis=1)
    path_length_m = float(step_lengths.sum())
    net_displacement_m = float(np.linalg.norm(cam_positions[-1] - cam_positions[0]))

    # 2. Camera-frame 21-joint hands: SVD wrists + wrist-local joints, sides (right=0, left=1)
    #    Row k corresponds to RGB frame k+1 (frame 0 has no hand output).
    hands_cam = decode156.decode_hands(action)  # (N-1, 2, 21, 3)

    # 3. Transform camera-frame hand joints into the world frame (origin = camera frame 0)
    rot_c2w = c2w[1:, :3, :3]  # (N-1, 3, 3)
    trans_c2w = c2w[1:, :3, 3]  # (N-1, 3)
    hands_world = (
        np.einsum("tij,tsnj->tsni", rot_c2w, hands_cam)
        + trans_c2w[:, None, None, :]
    )

    print(f"Result: {result_path}")
    print(f"  schema: {schema} | frames: {num_frames} ({len(action)} actions @ {fps:g} fps)")
    print(
        f"  camera_known: {cam_receipt.get('camera_known')} | "
        f"source_size_wh: {cam_receipt.get('source_size_wh')}"
    )
    print(
        f"  camera trajectory: c2w shape={c2w.shape}, "
        f"path_length={path_length_m:.3f} m, net_displacement={net_displacement_m:.3f} m"
    )
    for idx, side in enumerate(decode156.SIDE_ORDER):
        wrist_cam = hands_cam[:, idx, 0, :]
        wrist_world = hands_world[:, idx, 0, :]
        print(
            f"  {side:5s} hand: cam_joints={hands_cam[:, idx].shape}, "
            f"mean_cam_z={wrist_cam[:, 2].mean():.3f} m, "
            f"world_wrist_range=[{wrist_world.min(axis=0).round(3).tolist()} .. "
            f"{wrist_world.max(axis=0).round(3).tolist()}]"
        )

    if labels_path is not None:
        raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(raw_labels, list):
            segments = ar_labels.validate_raw_wgo(raw_labels)["segments"]
        else:
            segments = ar_labels.validate_sidecar(raw_labels)["segments"]
        print(f"  AR segments ({len(segments)}):")
        for start_s, end_s, text in segments[:5]:
            print(f"    [{start_s:5.2f}s, {end_s:5.2f}s) {text}")
        if len(segments) > 5:
            print(f"    ... ({len(segments) - 5} more)")

    return {
        "c2w": c2w,
        "hands_cam": hands_cam,
        "hands_world": hands_world,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect 3D camera/hand kinematics and render a customized offline MP4.",
    )
    parser.add_argument("--result", required=True, help="Path to dm-native-result.json (or other supported result JSON).")
    parser.add_argument("--video", default=None, help="Path to the exact submitted MP4 clip (required unless --inspect-only).")
    parser.add_argument("--labels", default=None, help="Optional ar-wgo.json (raw array or sidecar JSON).")
    parser.add_argument("-o", "--output", default="./custom_preview.mp4", help="Destination MP4 path.")
    parser.add_argument("--layout", choices=("three-pane", "two-pane"), default="three-pane", help="Output pane layout.")
    parser.add_argument("--width", type=int, default=None, help="Optional even output width in pixels.")
    parser.add_argument("--height", type=int, default=None, help="Optional even output height in pixels.")
    parser.add_argument("--world-up", default=None, help="Optional gravity-up vector x,y,z in camera-0 world frame.")
    parser.add_argument("--camera", default=None, help="Optional camera intrinsics JSON override.")
    parser.add_argument("--mano-dir", default=None, help="Optional licensed MANO directory (HAND_LEFT.pkl + HAND_RIGHT.pkl).")
    parser.add_argument("--inspect-only", action="store_true", help="Print decoded 3D kinematics summary without rendering.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result_path = Path(args.result)
    labels_path = Path(args.labels) if args.labels else None

    inspect_native_result(result_path, labels_path)
    if args.inspect_only:
        return 0

    if not args.video:
        print("error: --video is required unless --inspect-only is set", file=sys.stderr)
        return 2

    rendered = render_video_result(
        result=result_path,
        video=args.video,
        output=args.output,
        width=args.width,
        height=args.height,
        camera=args.camera,
        mano_dir=args.mano_dir,
        world_up=args.world_up,
        layout=args.layout,
        labels=labels_path,
    )
    print(f"Rendered custom MP4: {rendered}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
