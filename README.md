# Anneal client 1.1.1

> **Read-only release mirror**: This repository (`DexGEM-Lab/anneal-sdk`) is an automated read-only release mirror generated from Anneal's single-source SDK package.
>
> - Install wheel from GitHub Releases: `python3 -m pip install "https://github.com/DexGEM-Lab/anneal-sdk/releases/download/v1.1.1/anneal-1.1.1-py3-none-any.whl"`
> - Or clone and install: `git clone https://github.com/DexGEM-Lab/anneal-sdk.git && cd anneal-sdk && python3 -m pip install .`
> - Feedback & support: [GitHub Issues](https://github.com/DexGEM-Lab/anneal-sdk/issues) on `DexGEM-Lab/anneal-sdk` is the official tracker for bugs, annotation/model quality feedback, and feature requests.
> - See [`NOTICE.md`](./NOTICE.md) for mirror policy.

> [!IMPORTANT]
> **Upgrade required for existing `anneal <= v1.0.x` users:** API v2 output downloads (`motion`, `semantics`, `receipt`) now return `307 Temporary Redirect` to pre-signed object-storage URLs. Older `anneal <= v1.0.x` clients do not follow `307` redirects and will fail when downloading outputs. Upgrade to `v1.1.1` and verify `anneal --version` reports `1.1.1`:
> ```bash
> python3 -m pip install --upgrade "git+https://github.com/DexGEM-Lab/anneal-sdk.git@v1.1.1"
> ```

Python 3.8+ SDK (`import anneal`) and CLI (`anneal`) for **Anneal Public API v2** — egocentric 3D hand motion, camera trajectory, and hierarchical semantic annotation, plus optional local offline visualization.

Submission, polling, cancellation, and object-storage redirect downloads use only the Python standard library; no private repository or model/GPU dependency is required.

## Install and authenticate

Install the standalone Python package from the public GitHub repository (**https://github.com/DexGEM-Lab/anneal-sdk**) or from the hosted release downloads:

### From GitHub (recommended)

```bash
# Core client (stdlib only, no numerical dependencies; use --upgrade if upgrading from <= v1.0.x):
python3 -m pip install --upgrade "git+https://github.com/DexGEM-Lab/anneal-sdk.git@v1.1.1"

# With optional offline visualization ([render]: numpy + opencv-python-headless):
python3 -m pip install --upgrade "anneal[render] @ git+https://github.com/DexGEM-Lab/anneal-sdk.git@v1.1.1"
```

### Direct wheel or source download (`https://anneal.dex-gem.com/client/v1.1.1/`)

```bash
# Core client (stdlib only, no numerical dependencies):
python3 -m pip install --upgrade "https://anneal.dex-gem.com/client/v1.1.1/anneal-1.1.1-py3-none-any.whl"

# With optional offline visualization ([render]: numpy + opencv-python-headless):
python3 -m pip install --upgrade "anneal[render] @ https://anneal.dex-gem.com/client/v1.1.1/anneal-1.1.1-py3-none-any.whl"

# Or install from the source tarball:
python3 -m pip install --upgrade "https://anneal.dex-gem.com/client/v1.1.1/anneal-1.1.1.tar.gz"
```

Verify installation:

```bash
anneal --version
anneal --help
```

Create your account and API key at **https://anneal.dex-gem.com**. Set `ANNEAL_API_KEY` privately in your environment; the CLI prompts without echo if unset. Python also accepts `api_key=` explicitly. Never put an API key in command-line arguments, source code, configuration JSON, logs, chat, or a Git commit.

```bash
export ANNEAL_API_KEY="<your-api-key>"
```

The default service is **https://anneal.dex-gem.com** with standard system CA and hostname verification. For an explicitly configured test service, pass a trusted CA file:

```bash
anneal --url https://your-test-service.example --ca ./test-ca.pem v2 status "$JOB_ID"
```

## Quick Start (API v2)

### Python SDK

```python
import anneal

client = anneal.Client()  # reads ANNEAL_API_KEY
caps = client.v2.capabilities()

job = client.submit_v2(
    "clip.mp4",
    calibration_path="intrinsics.json",
    include_world_joints=True,
    wait=True,
)
motion_json = client.v2.download_motion(job["job_id"], output_format="json")
motion_npz = client.v2.download_motion(job["job_id"], output_format="npz")
semantics = client.v2.download_semantics(job["job_id"])
receipt = client.v2.download_receipt(job["job_id"])
```

### CLI

```bash
# Monocular submission:
anneal v2 submit ./clip.mp4 --wait

# Monocular submission with camera intrinsics and world-frame hand joints:
anneal v2 submit ./clip.mp4 --calibration ./intrinsics.json --include-world-joints --wait

# Stereo submission with calibration:
anneal v2 submit ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --wait

# Stereo submission with optional head IMU (anneal.imu.v2 JSON or .npz):
anneal v2 submit ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --imu ./head_imu.json --wait

# Idempotent retry with explicit Idempotency-Key:
anneal v2 submit ./clip.mp4 --idempotency-key "$JOB_ID"
```

## Poll, cancel, and download outputs

```bash
anneal v2 status "$JOB_ID"
anneal v2 wait "$JOB_ID" --interval 5
anneal v2 cancel "$JOB_ID"

# Download motion.json + semantics.json + receipt.json into a directory:
anneal v2 download "$JOB_ID" -o ./out_dir --format json

# Download compressed motion.npz + semantics.json + receipt.json:
anneal v2 download "$JOB_ID" -o ./out_dir --format npz
```

Completed output downloads use `307 Temporary Redirect` to short-lived pre-signed object storage URLs so data transfers directly from object storage. The SDK follows redirects automatically without ever forwarding `Authorization` headers to external storage hosts.

## Input specifications

Query `GET /api/v2/capabilities` (`client.v2.capabilities()`) for authoritative limits:

- **Frame rate**: **5–120 fps** (automatically normalized server-side to **15 fps CFR**).
- **Duration**: **2.1 s – 600 s** (up to 10 minutes per job).
- **Resolution**: up to **4096 × 4096**.
- **File size**: up to **2 GiB** per file (`.mp4`, `.mov`, `.mkv`, `.webm`).
- **Display rotation**:
  - Uncalibrated non-IMU monocular MP4/MOV clips with standard `90°`/`180°`/`270°` display rotation metadata are baked upright to `0°` (`receipt.input_summary.rotation_baked=true`, `source_rotation_deg`). All `anneal.motion.v2` outputs align to the display-oriented upright frame; callers decoding the original source MP4 via PyAV/decord must apply display rotation or use upright media to match `camera.source_size_wh`.
  - Clips with camera calibration, stereo mode, or IMU attached and non-zero display rotation (or any non-90° rotation angle) are rejected with `unsupported_video_rotation`; bake the video to `0°` upright and transform camera intrinsics and IMU extrinsics to the upright pixel frame before submitting.
- **Camera modes**:
  - `monocular`: `video_left`, plus optional pinhole intrinsics `calibration` JSON (`{"fx": ..., "fy": ..., "cx": ..., "cy": ..., "image_size": [W, H]}` or `{"K": ..., "image_size": [W, H]}` / `{"source_K": ..., "source_size_wh": [W, H]}`) and optional head IMU.
  - `stereo`: synchronized `video_left` + `video_right`, stereo `calibration` JSON, and optional head IMU.
- **Head IMU (`anneal.imu.v2`)**: JSON or `.npz` with SI units (`rad/s`, `m/s^2`) and camera-IMU extrinsic matrix `T_camera_from_imu`.

## Public API v2 contracts

Full OpenAPI 3.1 spec: `GET /api/v2/openapi.json`  
Markdown guide: `GET /api/v2/skill.md`  
JSON Schemas: `GET /api/v2/schemas/{name}`:

- **`anneal.job.v2`**: job lifecycle (`queued`, `preprocessing`, `running`, `succeeded`, `failed`, `canceling`, `canceled`), `progress` (`stage`, `percent`), `billing`, `outputs`, and structured `error`.
- **`anneal.motion.v2`**: OpenCV RDF (`+X` right, `+Y` down, `+Z` forward) in meters, frame-0 world origin, `camera_poses` (`poses`, `relative_deltas`, `refined_by`), and `hands` (`mano_21` `wrist_pose_camera`, `joints_camera_m`, optional `joints_world_m`). Available as JSON or compressed `.npz`.
- **`anneal.semantics.v2`**: source-video half-open `[start_sec, end_sec)` timeline with hierarchical `activities` and fully expanded bilateral `atomic_actions` (`left_hand`, `right_hand`, `bimanual`, `summary`).
- **`anneal.receipt.v2`**: `input_summary` (including optional `rotation_baked` and `source_rotation_deg`), `processing` (`trajectory_refinement`, `model_version`), `billing`, `outputs`, and `warnings` (including non-blocking `imu_gravity_inverted` when IMU specific force indicates a 180° inverted camera mount).

## Local offline rendering

With the `[render]` extra (`numpy`, `opencv-python-headless`) and system `ffmpeg` (`libx264`) on `PATH`, render downloaded `motion.json` and `semantics.json` locally:

```bash
# Default three-pane layout (1920x1080):
anneal render \
  --result ./out_dir/motion.json \
  --labels ./out_dir/semantics.json \
  --video ./clip.mp4 \
  -o ./out_dir/preview.mp4

# Two-pane layout:
anneal render \
  --result ./out_dir/motion.json \
  --labels ./out_dir/semantics.json \
  --video ./clip.mp4 \
  --layout two-pane \
  -o ./out_dir/preview-2pane.mp4
```

- Supports original arbitrary-FPS source videos (e.g., 24/30/60 fps) as well as 15 fps clips.
- Automatically reads `source_K` and `source_size_wh` from `motion.json` when `camera.camera_known` is `true` (or override with `--camera`).
- Supply licensed `--mano-dir` (`HAND_LEFT.pkl` + `HAND_RIGHT.pkl`) for fitted MANO hand surfaces overlaid with 21-joint skeletons; without `--mano-dir`, renders 21-joint skeletons.

## Development

```bash
PYTHONPATH=packages/client/src python3 -m pytest packages/client/tests -q
uv build --project packages/client --out-dir /tmp/anneal-client-dist
python3 scripts/build-client-downloads.py --distributions /tmp/anneal-client-dist \
  --output /tmp/anneal-client-downloads
```

CLI exit codes: `0` success, `1` client/server/network error, `2` invalid usage, `130` interruption.
