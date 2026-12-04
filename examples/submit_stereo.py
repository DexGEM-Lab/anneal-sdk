#!/usr/bin/env python3
"""Submit a stereo pair + calibration to Anneal, poll, download all artifacts, and render locally.

Usage:
    export EGO_ANNO_API_KEY="your-api-key"
    python3 examples/submit_stereo.py \
        --left ./left.mp4 --right ./right.mp4 --calibration ./calibration.json \
        --output-dir ./out_stereo
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ego_anno import ClientError, EgoAnnoClient
from ego_anno.transport import SERVICE_URL


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit a synchronized stereo 15 fps pair (31-241 frames), download all artifacts, and render.",
    )
    parser.add_argument("--left", required=True, help="Path to left-view MP4 clip (31-241 frames at 15 fps).")
    parser.add_argument("--right", required=True, help="Path to synchronized right-view MP4 clip.")
    parser.add_argument("--calibration", required=True, help="Path to stereo calibration JSON.")
    parser.add_argument("--output-dir", default="./out_stereo", help="Directory for downloaded artifacts and preview.")
    parser.add_argument("--idempotency-key", default=None, help="Optional UUID to safely resume/replay a submission.")
    parser.add_argument("--poll-interval", type=float, default=10.0, help="Status polling interval in seconds.")
    parser.add_argument("--url", default=SERVICE_URL, help="Anneal service URL (default: https://anneal.dex-gem.com).")
    parser.add_argument("--ca", default=None, help="Optional custom CA bundle PEM for a test service.")
    parser.add_argument("--no-render", action="store_true", help="Skip local offline MP4 rendering after download.")
    parser.add_argument("--layout", choices=("three-pane", "two-pane"), default="three-pane", help="Render layout.")
    parser.add_argument("--width", type=int, default=None, help="Optional even output width (default: 1920 for 3-pane).")
    parser.add_argument("--height", type=int, default=None, help="Optional even output height (default: 1080 for 3-pane).")
    parser.add_argument("--mano-dir", default=None, help="Optional licensed MANO directory for fitted hand surfaces.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)

    client = EgoAnnoClient(service_url=args.url, ca_file=args.ca)
    job_id = client.submit_stereo(
        args.left,
        args.right,
        args.calibration,
        idempotency_key=args.idempotency_key,
    )
    print(f"Submitted stereo job: {job_id}")

    client.wait(job_id, interval=args.poll_interval)
    files = client.download_all(job_id, str(out_dir))
    print("Downloaded artifacts:")
    for name, path in sorted(files.items()):
        print(f"  {name}: {path}")

    if args.no_render:
        return 0

    dm_result = files.get("dm-native-result.json")
    if not dm_result:
        print("No dm-native-result.json found in artifacts; skipping local render.", file=sys.stderr)
        return 0

    from ego_anno.rendering import render_video_result

    preview_path = out_dir / "preview.mp4"
    rendered = render_video_result(
        result=dm_result,
        video=args.left,
        output=preview_path,
        labels=files.get("ar-wgo.json"),
        layout=args.layout,
        width=args.width,
        height=args.height,
        mano_dir=args.mano_dir,
    )
    print(f"Rendered preview: {rendered}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
