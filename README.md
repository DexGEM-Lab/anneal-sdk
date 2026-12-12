# Anneal client 1.0.0

> **Read-only release mirror**: This repository (`DexGEM-Lab/anneal-sdk`) is an automated read-only release mirror generated from Anneal's single-source SDK package.
>
> - Install wheel from GitHub Releases: `python3 -m pip install "https://github.com/DexGEM-Lab/anneal-sdk/releases/download/v1.0.0/anneal-1.0.0-py3-none-any.whl"`
> - Or clone and install: `git clone https://github.com/DexGEM-Lab/anneal-sdk.git && cd anneal-sdk && python3 -m pip install .`
> - Feedback & support: [GitHub Issues](https://github.com/DexGEM-Lab/anneal-sdk/issues) on `DexGEM-Lab/anneal-sdk` is the official tracker for bugs, annotation/model quality feedback, and feature requests.
> - See [`NOTICE.md`](./NOTICE.md) for mirror policy.

Python 3.8+ SDK (`import anneal`) and CLI (`anneal`, with legacy alias `ego-anno`) for **Anneal Public API v2** (and backward-compatible v1) egocentric 3D hand motion, camera trajectory, and hierarchical semantic annotation, plus local offline visualization.

Every active account and API key with annotation credits uses this same service. Submission, IMU/metadata preflight, polling, cancellation, and artifact downloads use only the Python standard library; no private repository or model/GPU dependency is required to submit.

## Install and authenticate

Install the standalone Python package from the public GitHub repository (**https://github.com/DexGEM-Lab/anneal-sdk**) or from the hosted release downloads:

### From GitHub (recommended)

```bash
# Core client (stdlib only, no numerical dependencies):
python3 -m pip install "git+https://github.com/DexGEM-Lab/anneal-sdk.git@v1.0.0"

# With optional offline visualization ([render]: numpy + opencv-python-headless):
python3 -m pip install "anneal[render] @ git+https://github.com/DexGEM-Lab/anneal-sdk.git@v1.0.0"
```

### Direct wheel or source download (`https://anneal.dex-gem.com/client/v1.0.0/`)

```bash
# Core client (stdlib only, no numerical dependencies):
python3 -m pip install "https://anneal.dex-gem.com/client/v1.0.0/anneal-1.0.0-py3-none-any.whl"

# With optional offline visualization ([render]: numpy + opencv-python-headless):
python3 -m pip install "anneal[render] @ https://anneal.dex-gem.com/client/v1.0.0/anneal-1.0.0-py3-none-any.whl"

# Or install from the source tarball:
python3 -m pip install "https://anneal.dex-gem.com/client/v1.0.0/anneal-1.0.0.tar.gz"
```

### Quick Start (API v2)

```python
import anneal

client = anneal.Client()  # reads ANNEAL_API_KEY
job = client.submit_v2("clip.mp4", include_world_joints=True, wait=True)
motion = client.v2.download_motion(job["job_id"], output_format="json")
motion_npz = client.v2.download_motion(job["job_id"], output_format="npz")
semantics = client.v2.download_semantics(job["job_id"])
receipt = client.v2.download_receipt(job["job_id"])
```

```bash
anneal v2 submit clip.mp4 --wait
anneal v2 download <job_id> -o ./out --format json
anneal render --result ./out/motion.json --labels ./out/semantics.json --video clip.mp4 -o ./out/preview.mp4
```

Verify installation (`anneal` is the primary CLI; legacy alias `ego-anno` invokes the same entrypoint):

```bash
anneal --version
anneal --help
ego-anno --help
```

Create your account and API key at **https://anneal.dex-gem.com**. Set `ANNEAL_API_KEY` privately in your environment (`EGO_ANNO_API_KEY` is also supported as a legacy fallback); the CLI prompts without echo if neither is set. Python also accepts `api_key=` explicitly. Never put an API key in command-line arguments, source code, configuration JSON, logs, chat, or a Git commit.

```bash
export ANNEAL_API_KEY="<your-web-api-key>"
```

The default service is **https://anneal.dex-gem.com** with standard system CA and hostname verification. For an explicitly configured test service, pass a trusted CA file:

```bash
anneal --url https://your-test-service.example --ca ./test-ca.pem status "$JOB_ID"
```

## Submit stereo or mono

Submit **5–120 fps** (CFR or VFR) clips whose duration yields **31–241 frames at 15 fps** (~2.07–16.07 s, total multipart body **≤ 64 MiB**).

- **Automatic 15 fps CFR normalization (default)**:
  - Inputs already on the exact **15 fps CFR** grid take the zero-reencode fast path and upload byte-identically — provided the combined upload payload fits within the **64 MiB** single-PUT limit; oversized 15 fps CFR inputs (e.g., high-bitrate/lossless `> 64 MiB`) automatically fall back to **CRF 18** H.264 re-encoding so they fit cleanly.
  - Non-15 fps (e.g., 24/29.97/30/60/120 fps, or 5–14 fps with a frame-duplication warning) and VFR clips are automatically transcoded to 15 fps CFR H.264 MP4 before upload using local `ffmpeg`/`ffprobe` (stereo left/right in parallel). Duration preflight uses a 2 ms tolerance (accommodating Matroska/WebM 1 ms timebases such as 241-frame `16.067 s` `.mkv` clips) with exact decoded-frame verification on near-boundary 15 fps clips; videos outside the 31–241 frame (~2.07–16.07 s) or 5–120 fps bounds are rejected immediately — the SDK never silently truncates videos.
  - Pass `--no-normalize-fps` to opt out and upload original bytes as-is, or `--save-normalized-dir ./norm_dir` to keep the normalized MP4s instead of cleaning up the temporary directory (transcodes in a private temporary folder first and publishes atomically without overwriting existing or source files; fails closed if a destination already exists).
  - If `ffmpeg`/`ffprobe` are not installed on `PATH`, the SDK emits a one-line stderr notice and uploads the original video bytes untouched.
- **Stereo (default)**: synchronized left/right videos (matching resolution, display rotation, start time within 0.005 s, and source duration within 0.05 s — note that the 0.05 s source duration tolerance still requires identical final frame counts after 15 Hz rounding) plus real stereo calibration JSON.
- **Mono**: single video in `--left`, optionally paired with `--intrinsics` (when omitted, the model uses a learned null camera token, omits `head_pose` in `dm-native-result.json`, and produces 3D camera-frame hands and integrated head trajectory via `integrate_camera9(action[:, :9])` without 2D image-plane projection). Mono requires `DLC_MONO_ENABLED` on the target deployment (`422 input_mode_unavailable` if disabled).
- **Optional head IMU (`--imu`, v0.9.0)**: pass a `wsyz-imu-npz/v1` `.npz` (primary) or `anneal-imu/v1` `.json` file (`≤ 16 MiB` compressed / `≤ 32 MiB` uncompressed). The SDK runs pure-stdlib local safety, zip-bomb, schema, gravity-unit, and timestamp preflight (zero `numpy`/`pickle` dependency) before upload. Server-side live IMU ingestion is capability-gated — query `client.capabilities()` (`GET /api/v1/annotation-jobs/capabilities`); deployments with IMU uploads disabled return `422 imu_not_supported`.
- **Metadata preflight (`--strict-meta` / `meta_warnings`, v0.9.0)**: `submit` validates calibration, intrinsics, IMU summary, and duration locally before leasing, printing non-blocking `meta_warnings` to stderr (also recorded on `client.last_meta_warnings`). Pass `--strict-meta` to enforce strict calibration validation and fail closed on any metadata warning.
- **Long-video `>16s` (`>241`-frame) auto-chunking (`--auto-chunk`, v0.9.0+; default overlap `31` in v0.9.1+; IMU tail right-alignment in v0.9.2+; seam-anchored stitching & AR WGO merging in v0.9.3+)**: clips longer than 241 frames at 15 fps (~16.07 s) are rejected by default, or split automatically with `--auto-chunk` into overlapping `31..241`-frame 15 fps CFR windows (`--chunk-overlap-frames 1..31`, default `31`), slicing `wsyz-imu-npz/v1` IMU windows in lockstep and stitching per-chunk trajectories offline via `stitch_chunk_frame_series` (discarding unstable `incoming[:15]` warm-up frames and anchoring/transitioning at `cut = start + max(15, overlap // 2)`) and per-chunk `ar-wgo.json` segments via `stitch_chunk_ar_wgo` (expanding `=` carry-over shorthand within each window before clipping at the overlap seam midpoint and deduplicating across seams). When `--imu` is attached, tail windows shorter than 61 frames (`< 4.0 s` at 15 fps) are automatically right-aligned to `[total_frames - 61, total_frames)` so every chunk satisfies IMU fusion calibration coverage (`has_imu=True` in `plan_video_chunks`). Recommended single-submission ceiling: **≤ 10 min / 600 s** (`9,001` frames at 15 fps, ~43 overlapping windows at the default 31-frame overlap; **~8 min / 500 s** when attaching 200 Hz IMU due to the 100,000-sample cap). Split longer recordings into ≤ 10-min batches; browser direct upload and `/try` remain single-window (`≤ 16.07 s` / `≤ 64 MiB`).
- There are no legacy `--video`, `--prompt`, `--camera`, or DAG submission options.

```bash
# Stereo submission (default; auto-normalizes 5..120 fps to 15 fps CFR):
anneal submit --left ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --wait

# Mono submission without camera intrinsics:
anneal submit --input-mode mono --left ./clip.mp4 --wait

# Mono submission with camera intrinsics JSON:
anneal submit --input-mode mono --left ./clip.mp4 \
  --intrinsics ./intrinsics.json --wait

# Stereo submission with optional head IMU (.npz or .json) and strict metadata preflight:
anneal submit --left ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --imu ./head_imu.npz --strict-meta --wait

# Long (>16s / >241 frames @15fps) video with automatic multi-window chunking:
anneal submit --input-mode mono --left ./long_clip.mp4 \
  --intrinsics ./intrinsics.json --auto-chunk --wait
# (--chunk-overlap-frames accepts 1..31; defaults to 31 frames)

# Opt out of automatic 15 fps normalization (upload exact bytes as-is):
anneal submit --input-mode mono --left ./clip_15fps.mp4 --no-normalize-fps

# Keep auto-normalized 15 fps CFR MP4s locally:
anneal submit --input-mode mono --left ./clip_60fps.mp4 \
  --save-normalized-dir ./normalized_clips
```

`--intrinsics` accepts either direct pinhole fields (`{"fx": 689.1, "fy": 689.1, "cx": 799.4, "cy": 600.6, "image_size": [1600, 1200]}`) or a 3×3 matrix (`{"K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "image_size": [W, H]}` or `{"source_K": ..., "source_size_wh": [W, H]}`). The SDK normalizes it into `params.input_intrinsics` automatically so you do not need to hand-write `params.json`.

The command prints an `Idempotency-Key` (also the upload UUID) and the Web `annotation_job_id`. `--wait` polls until both AR and DM stages succeed (`status=succeeded`, `result_available=true`, `stages={ar: succeeded, dm: succeeded}`).

One AR+DM job has one credit settlement: the server reserves an upper bound of **2 credit-seconds** for the bounded 31–241 frame profile, then charges `max(1, ceil(actual_duration_seconds × 0.1))` from verified worker usage.

### Direct-COS protocol (`X-Upload-Params` and retry identity)

No uploaded video bytes pass through the Web API:

1. Header-only `PUT /uploads` with Bearer API key and metadata headers returns an empty **307** with `Location`, `X-Upload-Id`, and `X-Annotation-Job-Id`.
   - `X-Upload-Params` **must** carry the actual multipart boundary, and for mono **must** include `"input_mode":"mono"` matching the `params` multipart field:
     - Stereo: `{"boundary":"<boundary>"}` (or explicit `"input_mode":"stereo"`)
     - Mono: `{"boundary":"<boundary>","input_mode":"mono"}`
   - Default multipart `params` is `{"input_mode":"stereo","seed":951267612}` or `{"input_mode":"mono","seed":951267612}`. Custom `--params ./params.json` must preserve `seed=951267612` (if present) and matching `input_mode`; scheduler/steps/guidance/flow-shift/readout/prompt overrides are rejected.
2. A **separate**, credential-free HTTPS PUT sends the exact multipart body to COS `Location` (no `Authorization` or Cookie headers forwarded).
3. Same-origin `POST /uploads/{upload_id}/finalize` sends `{"sha256":"<multipart body SHA256>"}` and returns the Web `annotation_job_id`.

Retries reuse the exact same files, params/intrinsics, `--task-id`, and `--idempotency-key`:

```bash
anneal submit --left ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --idempotency-key "$UPLOAD_ID"
```

After an interrupted finalize response, inspect or replay finalization without starting a new job:

```bash
anneal upload-status "$UPLOAD_ID"
anneal finalize "$UPLOAD_ID" --sha256 "$BODY_SHA256"
```

## Poll and download results

All job status, listing, and artifact download commands accept the unified `annotation_job_id` (`$JOB_ID`):

```bash
anneal status "$JOB_ID"
anneal wait "$JOB_ID" --interval 10

# One-shot download: e2e-receipt.json + dm-native-result.json + ar-wgo.json (+ optional ar-activities.json) into a directory:
anneal download "$JOB_ID" --all -o ./out_dir

# Or download the main receipt JSON only:
anneal download "$JOB_ID" -o ./e2e-receipt.json

# List and download individual artifacts by job_id (flat alias or receipt path):
anneal results "$JOB_ID"
anneal download-artifact "$JOB_ID" dm-native-result.json -o ./dm-native-result.json
anneal download-artifact "$JOB_ID" ar-wgo.json -o ./ar-wgo.json
anneal download-artifact "$JOB_ID" ar-activities.json -o ./ar-activities.json
anneal download-artifact "$JOB_ID" dm/native-result.json -o ./dm-native-result.json
```

`results` and `download-artifact` call `/api/v1/annotation-jobs/{job_id}/artifacts` and `/api/v1/annotation-jobs/{job_id}/artifacts/{name}` (returning a credential-free 307 COS grant verified against expected byte count and SHA-256 before atomic replacement). If you pass a legacy `$UPLOAD_ID` or talk to an older server without `/artifacts`, the SDK falls back gracefully to `/uploads/{upload_id}/results`.

Python API:

```python
from ego_anno import (
    ChunkResult,
    EgoAnnoClient,
    plan_video_chunks,
    stitch_chunk_ar_wgo,
    stitch_chunk_frame_series,
)

client = EgoAnnoClient()  # reads ANNEAL_API_KEY (or legacy EGO_ANNO_API_KEY)

# Optional: inspect server capabilities (e.g., IMU upload gating, chunk overlap bounds)
caps = client.capabilities()

# Standard <=16s submission (mono or stereo), with optional head IMU & strict preflight:
job_id = client.submit_mono("clip.mp4", intrinsics="intrinsics.json")
# Or stereo with IMU:
# job_id = client.submit_stereo(
#     "left.mp4", "right.mp4", "calibration.json",
#     imu="head_imu.npz", strict_meta=True,
# )
client.wait(job_id)
files = client.download_all(job_id, "./out_dir")
# files -> {"e2e-receipt.json": ..., "dm-native-result.json": ..., "ar-wgo.json": ...}

# Long (>16s / >241-frame) submission with auto-chunking (returns list of job IDs):
# chunk_job_ids = client.submit_mono(
#     "long_clip.mp4", intrinsics="intrinsics.json",
#     imu="head_imu.npz", auto_chunk=True, wait=True,  # chunk_overlap_frames defaults to 31 (1..31)
# )
# windows = plan_video_chunks(total_frames)  # overlap_frames defaults to 31
# stitched = stitch_chunk_frame_series([ChunkResult(w, frames) for w, frames in ...])
# stitched_wgo = stitch_chunk_ar_wgo(windows, per_window_wgo_lists)
```

## Local native rendering (`dm-native-result.json` + `ar-wgo.json` + optional `ar-activities.json`)

With the `[render]` extra (`numpy`, `opencv-python-headless`) and system `ffmpeg` (`libx264`) on `PATH`, you can render downloaded `cosmos-handhead-window/v1` (`dm-native-result.json`), raw `ar-wgo.json`, and optional `ar-activities.json` artifacts directly offline using the **v0.9.3 Gallery-aligned three-pane renderer**:

```bash
# Render downloaded DM native result + AR WGO captions (auto-discovers sibling ar-activities.json):
anneal render \
  --result ./out_dir/dm-native-result.json \
  --video ./clip.mp4 \
  --labels ./out_dir/ar-wgo.json \
  -o ./preview.mp4

# Explicitly specify ar-activities.json (or pass --mano-dir for MANO hand surfaces + 21-joint skeleton):
anneal render \
  --result ./out_dir/dm-native-result.json \
  --video ./clip.mp4 \
  --labels ./out_dir/ar-wgo.json \
  --activities ./out_dir/ar-activities.json \
  -o ./preview-activities.mp4

# Two-pane layout:
anneal render \
  --result ./out_dir/dm-native-result.json \
  --video ./clip.mp4 \
  --labels ./out_dir/ar-wgo.json \
  --layout two-pane \
  -o ./preview-2pane.mp4
```

Key native rendering behaviors (v0.9.3):

- **Gallery-aligned 3-pane layout (`1920×1080`, default)**: matches the Anneal website Gallery visual style — egocentric RGB overlay with MANO surface + 21-joint skeleton, unified Z-depth 3D camera trajectory & upper-body pane, and a 3-track segmented **Activity / Left / Right** timeline with L/R carry-over resolution.
- **Original-FPS local rendering**: `--video` accepts either the 15 fps CFR clip (exact 1:1 frame mapping) or your original arbitrary-FPS video (e.g., 24/30/60 fps) with matching resolution and duration. For arbitrary-FPS videos, each decoded frame's timestamp maps to the nearest 15 Hz annotation frame while keeping `ar-wgo.json` captions synced in real seconds and writing the output MP4 at the source video's FPS.
- **Auto-extracted intrinsics**: When `receipt.camera.camera_known` is `true`, `source_K` and `source_size_wh` are read automatically from `dm-native-result.json` (you can still pass `--camera ./camera.json` to override). When `camera_known` is `false` (mono without intrinsics) and `--camera` is omitted, 2D source overlay is skipped cleanly while full 3D world hands, camera trajectory, video, and AR captions still render.
- **Native AR labels & activities**: `--labels` accepts both raw `ar-wgo.json` arrays (`[{"start_sec": 0.0, "end_sec": 1.0, "subtask": "..."}, ...]`) and legacy `ego-anno-ar-labels/v1` sidecars. Optional `--activities` accepts `ar-activities.json` (`anneal.ar.activities.v1`) and is auto-discovered from a sibling `ar-activities.json` next to `--labels` when omitted.
- **Real frame count authority**: Frame and action counts are always read from top-level `num_frames` and `len(action)` — never from `receipt.num_frames` (which stays `241` on padded stereo clips).
- **Hand surfaces vs. skeletons**: Licensed MANO assets are not distributed with this SDK; without `--mano-dir` the renderer draws 21-joint skeletons. Supply licensed `--mano-dir` (`HAND_LEFT.pkl` + `HAND_RIGHT.pkl`) for fitted MANO hand surfaces overlaid with 21-joint skeletons. Body completion is unavailable because the model predicts camera pose and hand joints only.

Historical `cosmos-e2e-result/v1`, `cosmos-e2e-result/v2`, and `ego.annotation.product_json.v3` result files remain supported by `anneal render`.

## Output format: `cosmos-handhead-window/v1` (156-D action vector)

Each downloaded `dm-native-result.json` has `schema: "cosmos-handhead-window/v1"`, `fps: 15`, `num_frames: N` (`31..241`), `num_actions: N-1`, and `action: float[N-1][156]` in physical metres.

- **Frame alignment**: Action row `k` (`0 <= k < N-1`) pairs RGB frame `k+1` (camera delta maps frame `k -> k+1`; frame `0` is the world origin identity pose and has no hand output). Always use top-level `num_frames` and `len(action)`, never `receipt.num_frames`.
- **Optional `head_pose` vs. uncalibrated `mono` fallback**: When camera intrinsics are known (`receipt.camera.camera_known == true`, i.e., stereo or calibrated mono), `dm-native-result.json` includes bundle-adjusted `head_pose` (`head_pose.c2w`, shape `[N][4][4]`). **When submitting `mono` without camera intrinsics, `dm-native-result.json` omits `head_pose` entirely**; clients must fall back to integrating `action[:, :9]` via Gram-Schmidt (`integrate_camera9(action[:, :9])`, provided in `ego_anno.rendering.decode156.integrate_camera9`) to obtain the `[N][4][4]` camera-to-world trajectory `c2w`.
- **Coordinate convention**: Right-Down-Forward (RDF) camera coordinates in metres (`+X` right, `+Y` down, `+Z` forward). World frame origin is camera frame `I0`. All `rot6d` channels store the first two **columns** of the 3×3 rotation matrix.

| Channel slice | Dim | Meaning | Rotation decoder |
| --- | --- | --- | --- |
| `[0:9)` | 9 | `camera9_delta`: translation `t3` + `rot6d` (`I_k -> I_{k+1}`) | **Gram-Schmidt** (`rot6d_to_matrix_camera`) + SE(3) chaining (`integrate_camera9`) |
| `[9:18)` | 9 | `right_wrist`: absolute wrist pose in frame `k+1` camera coords (`pos3` + `rot6d`) | **SVD projection** (`rot6d_to_matrix`, `det = +1`) |
| `[18:33)` | 15 | `right_tips`: right fingertips XYZ (joints 4, 8, 12, 16, 20), wrist-local | — |
| `[33:42)` | 9 | `left_wrist`: absolute wrist pose in frame `k+1` camera coords (`pos3` + `rot6d`) | **SVD projection** (`rot6d_to_matrix`, `det = +1`) |
| `[42:57)` | 15 | `left_tips`: left fingertips XYZ (joints 4, 8, 12, 16, 20), wrist-local | — |
| `[57:102)` | 45 | `right_remaining`: right joints `(1,2,3,5,6,7,9,10,11,13,14,15,17,18,19)` XYZ, wrist-local | — |
| `[102:147)` | 45 | `left_remaining`: left joints `(1,2,3,5,6,7,9,10,11,13,14,15,17,18,19)` XYZ, wrist-local | — |
| `[147:156)` | 9 | `head_anchor_pose`: `inv(T0) · T_{k+1}` of the owning window (do not integrate; integrate `[0:9)`) | — |

21-joint hand order: `wrist0-thumb1_4-index5_8-middle9_12-ring13_16-little17_20`. Camera-frame joints are reconstructed as `p_wrist + R_wrist @ local20` (provided in `ego_anno.rendering.decode156`), and world-frame joints as `c2w[k+1] @ homogeneous(joints_camera[k])`.

`ar-wgo.json` is a JSON array of time-synced action segments on the rendered video's 0-based timeline (half-open `[start_sec, end_sec)`):

```json
[
  {"start_sec": 0.0, "end_sec": 1.0, "subtask": "Pick up the object."}
]
```

## Development

```bash
PYTHONPATH=packages/client/src python3 -m pytest packages/client/tests -q
uv build --project packages/client --out-dir /tmp/ego-anno-client-dist
python3 scripts/build-client-downloads.py --distributions /tmp/ego-anno-client-dist \
  --output /tmp/ego-anno-client-downloads
```

CLI exit codes: `0` success, `1` client/server/network error, `2` invalid usage, `130` interruption.
