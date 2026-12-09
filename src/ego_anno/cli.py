"""Command-line interface for ego-anno."""
import argparse
import getpass
import http.client
import json
import os
import sys

from . import __version__
from .chunking import DEFAULT_OVERLAP_FRAMES, MAX_OVERLAP_FRAMES, MIN_OVERLAP_FRAMES
from .client import EgoAnnoClient
from .transport import SERVICE_URL, ClientError, check_response, connect, headers


def _ping():
    conn = connect()
    try:
        headers(conn, "GET", "/healthz", None)
        response = conn.getresponse()
        check_response(response, 200)
        response.read(1024 * 1024)
        print("HTTP 200 /healthz; TLS hostname and CA verified")
    finally:
        conn.close()


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    try:
        if arguments == ["_ping"]:
            _ping()
            return 0
        parser = argparse.ArgumentParser(
            prog="ego-anno", description="Submit stereo or mono E2E AR+DM annotations and retrieve results.")
        parser.add_argument("-V", "--version", action="version", version="%(prog)s {}".format(__version__))
        parser.add_argument("--url", default=SERVICE_URL, help="HTTPS service origin (system CA verified)")
        parser.add_argument("--ca", help="explicit service CA file, e.g. for an IP/test endpoint; COS always uses system CAs")
        commands = parser.add_subparsers(dest="command", required=True)
        sub = commands.add_parser("submit", help="submit video for annotation")
        sub.add_argument("--input-mode", choices=("stereo", "mono"), default="stereo", help="input mode (default: stereo)")
        sub.add_argument("--left", required=True, help="left or only video (5..120 fps, auto-normalized to 15 fps CFR / 31..241 frames)")
        sub.add_argument("--right", help="synchronized right video (required for stereo; ignored for mono)")
        sub.add_argument("--calibration", help="stereo calibration JSON (required for stereo; ignored for mono)")
        sub.add_argument("--pipeline", choices=("e2e",), default="e2e", help="E2E AR+DM only (default)")
        sub.add_argument("--params", help="native params JSON file; numerical/prompt overrides are forbidden")
        sub.add_argument("--intrinsics", help="mono only: camera intrinsics JSON ({fx,fy,cx,cy,image_size} or {K/source_K, image_size/source_size_wh})")
        sub.add_argument("--imu", help="optional head IMU file (wsyz-imu-npz/v1 .npz or anneal-imu/v1 .json, <= 16 MiB)")
        sub.add_argument("--strict-meta", action="store_true",
                         help="enforce strict local metadata preflight and treat metadata warnings as errors")
        sub.add_argument("--auto-chunk", action="store_true",
                         help="automatically split >16s (>241-frame) videos into overlapping 31..241-frame chunks")
        sub.add_argument(
            "--chunk-overlap-frames",
            type=int,
            default=DEFAULT_OVERLAP_FRAMES,
            help=(
                "overlap frames between adjacent chunks when --auto-chunk is enabled "
                "({}..{}, default: {})"
            ).format(MIN_OVERLAP_FRAMES, MAX_OVERLAP_FRAMES, DEFAULT_OVERLAP_FRAMES),
        )
        sub.add_argument("--duration-seconds", type=float, help="optional locally measured quote metadata, not billing authority")
        sub.add_argument("--task-id", help="optional safe task label; unchanged across retries")
        sub.add_argument("--idempotency-key")
        sub.add_argument("--no-normalize-fps", action="store_true",
                         help="skip automatic 15 fps CFR normalization and upload original video bytes as-is")
        sub.add_argument("--save-normalized-dir",
                         help="keep auto-normalized 15 fps CFR MP4s in this directory instead of a temporary folder")
        sub.add_argument("--wait", action="store_true")
        status = commands.add_parser("status", help="show job status")
        status.add_argument("job_id")
        waiter = commands.add_parser("wait", help="wait for a result")
        waiter.add_argument("job_id")
        waiter.add_argument("--interval", type=float, default=10)
        dl = commands.add_parser("download", help="download results (or --all into a directory)")
        dl.add_argument("job_id")
        dl.add_argument("--all", action="store_true", dest="download_all",
                        help="download e2e-receipt.json and all available artifacts into directory -o")
        dl.add_argument("-o", default=None,
                        help="output file (default: annotation.json) or directory when --all is set (default: .)")
        native = commands.add_parser("results", help="list owner-bound native AR/DM artifacts")
        native.add_argument("job_id", help="annotation job UUID (or legacy upload UUID)")
        native.add_argument("--after", default="", help="cursor returned by the previous page")
        artifact = commands.add_parser("download-artifact", help="download a listed native artifact with byte/SHA256 verification")
        artifact.add_argument("job_id", help="annotation job UUID (or legacy upload UUID)")
        artifact.add_argument("name", help="artifact alias (e.g. dm-native-result.json, ar-wgo.json) or path (dm/native-result.json)")
        artifact.add_argument("-o", required=True)
        upload = commands.add_parser("upload-status", help="query an existing upload task without resubmission")
        upload.add_argument("upload_id")
        finalize = commands.add_parser("finalize", help="replay finalization only after an interrupted response")
        finalize.add_argument("upload_id")
        finalize.add_argument("--sha256", required=True, help="original multipart object SHA256")
        server_render = commands.add_parser("request-render", help="render an existing job on the server; no annotation resubmission")
        server_render.add_argument("job_id")
        rendered_download = commands.add_parser("download-rendered", help="download the current server-rendered MP4")
        rendered_download.add_argument("job_id")
        rendered_download.add_argument("-o", default="annotation.mp4")
        rendered_download.add_argument("--render-identity", help="pin the labeled render identity returned by request-render")
        render = commands.add_parser("render", help="render a downloaded result offline")
        render.add_argument("--result", required=True, help="downloaded result JSON (DAG or Cosmos e2e)")
        render.add_argument("--inputs", help="directory created by submit --save-inputs (e2e bundle)")
        render.add_argument("--video", help="the exact video the job was submitted with")
        render.add_argument("--camera", help="Cosmos only: calibration JSON for the processed video")
        render.add_argument("--mano-dir", help="licensed MANO asset directory for surface rendering")
        render.add_argument("--fps", type=float, help="DAG only: source frame rate when it cannot be probed")
        render.add_argument("--world-up", metavar="X,Y,Z",
                            help="gravity-up direction in the result's world frame; estimated when omitted")
        render.add_argument("--layout", choices=("three-pane", "two-pane"), default="three-pane",
                            help="three-pane (default, 1920x1080): overlay | follow view | measured "
                                 "camera/hands; two-pane: overlay | follow view at the source size")
        render.add_argument("-o", "--output", required=True, help="output H.264 MP4")
        render.add_argument("--labels",
                            help="AR labels: raw ar-wgo.json segment array or ego-anno-ar-labels/v1 sidecar")
        render.add_argument("--width", type=int)
        render.add_argument("--height", type=int)
        if any(arg == "--api-key" or arg.startswith("--api-key=") for arg in arguments):
            parser.error("API keys are accepted only from EGO_ANNO_API_KEY or the hidden prompt, not command-line arguments")
        args = parser.parse_args(arguments)
        if args.command == "submit" and args.input_mode == "stereo" and not (args.right and args.calibration):
            parser.error("stereo requires both --right and --calibration")
        if args.command == "submit" and args.intrinsics is not None and args.input_mode != "mono":
            parser.error("--intrinsics applies only to --input-mode mono")
        if args.command == "submit" and args.intrinsics is not None and args.params is not None:
            parser.error("provide either --intrinsics or --params, not both")
        if args.command == "submit" and args.no_normalize_fps and args.save_normalized_dir is not None:
            parser.error("--save-normalized-dir cannot be combined with --no-normalize-fps")
        if args.command == "submit" and not (
            MIN_OVERLAP_FRAMES <= args.chunk_overlap_frames <= MAX_OVERLAP_FRAMES
        ):
            parser.error(
                "--chunk-overlap-frames must be between {} and {}".format(
                    MIN_OVERLAP_FRAMES, MAX_OVERLAP_FRAMES
                )
            )
        if args.command == "wait" and args.interval <= 0:
            parser.error("--interval must be positive")
        if args.command == "render":
            from .rendering import render_result, render_video_result
            if (args.inputs is None) == (args.video is None):
                parser.error("provide exactly one of --inputs DIR (saved e2e bundle) or --video FILE")
            if args.inputs is not None:
                for name in ("camera", "fps", "world_up"):
                    if getattr(args, name) is not None:
                        parser.error("--{} applies only to the --video form".format(name.replace("_", "-")))
                output = render_result(args.result, args.inputs, args.output,
                                       args.width, args.height, mano_dir=args.mano_dir, layout=args.layout,
                                       labels=args.labels)
            else:
                output = render_video_result(args.result, args.video, args.output,
                                             width=args.width, height=args.height,
                                             camera=args.camera, fps=args.fps, mano_dir=args.mano_dir,
                                             world_up=args.world_up, layout=args.layout, labels=args.labels)
            print("Rendered {}".format(output))
            return 0
        key = os.environ.get("EGO_ANNO_API_KEY") or getpass.getpass("API key: ")
        client = EgoAnnoClient(key, service_url=args.url, ca_file=args.ca)
        if args.command == "submit":
            stereo = {"right": args.right, "calibration": args.calibration} if args.input_mode == "stereo" else {}
            submit_kwargs = dict(
                input_mode=args.input_mode, left=args.left, **stereo,
                params=args.params, duration_seconds=args.duration_seconds,
                task_id=args.task_id, idempotency_key=args.idempotency_key, wait=args.wait,
                normalize_fps=not args.no_normalize_fps,
                save_normalized_dir=args.save_normalized_dir,
            )
            if args.intrinsics is not None:
                submit_kwargs["intrinsics"] = args.intrinsics
            if args.imu is not None:
                submit_kwargs["imu"] = args.imu
            if args.strict_meta:
                submit_kwargs["strict_meta"] = True
            if args.auto_chunk:
                submit_kwargs["auto_chunk"] = True
                submit_kwargs["chunk_overlap_frames"] = args.chunk_overlap_frames
            client.submit_e2e(**submit_kwargs)
        elif args.command == "status":
            print(json.dumps(client.status(args.job_id), indent=2))
        elif args.command == "wait":
            client.wait(args.job_id, args.interval)
        elif args.command == "results":
            print(json.dumps(client.results(args.job_id, args.after), indent=2))
        elif args.command == "download-artifact":
            client.download_artifact(args.job_id, args.name, args.o)
        elif args.command == "upload-status":
            print(json.dumps(client.upload_status(args.upload_id), indent=2))
        elif args.command == "finalize":
            print(json.dumps(client.finalize_upload(args.upload_id, args.sha256), indent=2))
        elif args.command == "request-render":
            print(json.dumps(client.request_render(args.job_id), indent=2))
        elif args.command == "download-rendered":
            client.download_rendered(args.job_id, args.o, render_identity=args.render_identity)
        else:
            if args.download_all:
                client.download_all(args.job_id, args.o or ".")
            else:
                client.download(args.job_id, args.o or "annotation.json")
        return 0
    except (ClientError, ValueError, KeyError, OSError, http.client.HTTPException) as exc:
        print("Error: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
