# ego-anno / anneal client 0.7.0

Python 3.8+ SDK and CLI (`ego-anno` or its alias `anneal`) for **Anneal's unified E2E AR+DM annotation service** and local offline visualization.

Every active account and Web API key with annotation credits uses this same service. Submission, polling, and artifact downloads use only the Python standard library; no private repository, Kit directory, model/GPU dependency, or FFmpeg installation is required to submit.

## Install and authenticate

Install either directly from the hosted release package or from the public Git repository:

### Option 1: Direct wheel or source download (`https://anneal.dex-gem.com/client/v0.7.0/`)

```bash
# Core client (stdlib only, no numerical dependencies):
python3 -m pip install "https://anneal.dex-gem.com/client/v0.7.0/ego_anno_client-0.7.0-py3-none-any.whl"

# With optional offline visualization ([render]: numpy + opencv-python-headless):
python3 -m pip install "ego-anno-client[render] @ https://anneal.dex-gem.com/client/v0.7.0/ego_anno_client-0.7.0-py3-none-any.whl"

# Or install from the source tarball:
python3 -m pip install "https://anneal.dex-gem.com/client/v0.7.0/ego_anno_client-0.7.0.tar.gz"
```

### Option 2: Clone from GitHub

```bash
git clone https://github.com/DexGEM-Lab/anneal-sdk.git && cd anneal-sdk && pip install -e ".[render]"
```

Verify installation (both `ego-anno` and `anneal` invoke the same CLI):

```bash
ego-anno --help
anneal --help
```

Create your account and API key at **https://anneal.dex-gem.com**. Set `EGO_ANNO_API_KEY` privately in your environment; the CLI prompts without echo if it is absent. Python also accepts `api_key=` explicitly. Never put an API key in command-line arguments, source code, configuration JSON, logs, chat, or a Git commit.

The default service is **https://anneal.dex-gem.com** with standard system CA and hostname verification. For an explicitly configured test service, pass a trusted CA file:

```bash
ego-anno --url https://your-test-service.example --ca ./test-ca.pem status "$JOB_ID"
```

## Submit stereo or mono

Prepare **31–241 real frames per view at 15 fps** (total multipart body **≤ 64 MiB**). The SDK uploads exact bytes — it does not resample, truncate, pad videos, or invent a stereo pair.

- **Stereo (default)**: synchronized left/right videos plus real stereo calibration JSON.
- **Mono**: single video in `--left`, optionally paired with `--intrinsics` (when omitted, the model uses a learned null camera token and produces 3D camera-frame hands and integrated head trajectory without 2D image-plane projection). Mono requires `DLC_MONO_ENABLED` on the target deployment (`422 input_mode_unavailable` if disabled).
- **IMU is NOT supported** in current E2E production. There are no legacy `--video`, `--prompt`, `--camera`, or DAG submission options.

```bash
# Stereo submission (default):
ego-anno submit --left ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --wait

# Mono submission without camera intrinsics:
ego-anno submit --input-mode mono --left ./clip.mp4 --wait

# Mono submission with camera intrinsics JSON:
ego-anno submit --input-mode mono --left ./clip.mp4 \
  --intrinsics ./intrinsics.json --wait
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
ego-anno submit --left ./left.mp4 --right ./right.mp4 \
  --calibration ./calibration.json --idempotency-key "$UPLOAD_ID"
```

After an interrupted finalize response, inspect or replay finalization without starting a new job:

```bash
ego-anno upload-status "$UPLOAD_ID"
ego-anno finalize "$UPLOAD_ID" --sha256 "$BODY_SHA256"
```

## Poll and download results

All job status, listing, and artifact download commands accept the unified `annotation_job_id` (`$JOB_ID`):

```bash
ego-anno status "$JOB_ID"
ego-anno wait "$JOB_ID" --interval 10

# One-shot download: e2e-receipt.json + dm-native-result.json + ar-wgo.json into a directory:
ego-anno download "$JOB_ID" --all -o ./out_dir

# Or download the main receipt JSON only:
ego-anno download "$JOB_ID" -o ./e2e-receipt.json

# List and download individual artifacts by job_id (flat alias or receipt path):
ego-anno results "$JOB_ID"
ego-anno download-artifact "$JOB_ID" dm-native-result.json -o ./dm-native-result.json
ego-anno download-artifact "$JOB_ID" ar-wgo.json -o ./ar-wgo.json
ego-anno download-artifact "$JOB_ID" dm/native-result.json -o ./dm-native-result.json
```

`results` and `download-artifact` call `/api/v1/annotation-jobs/{job_id}/artifacts` and `/api/v1/annotation-jobs/{job_id}/artifacts/{name}` (returning a credential-free 307 COS grant verified against expected byte count and SHA-256 before atomic replacement). If you pass a legacy `$UPLOAD_ID` or talk to an older server without `/artifacts`, the SDK falls back gracefully to `/uploads/{upload_id}/results`.

Python API:

```python
from ego_anno import EgoAnnoClient

client = EgoAnnoClient()  # reads EGO_ANNO_API_KEY
job_id = client.submit_mono("clip.mp4", intrinsics="intrinsics.json")
# Or stereo:
# job_id = client.submit_stereo("left.mp4", "right.mp4", "calibration.json")
client.wait(job_id)
files = client.download_all(job_id, "./out_dir")
# files -> {"e2e-receipt.json": ..., "dm-native-result.json": ..., "ar-wgo.json": ...}
```

## Local native rendering (`dm-native-result.json` + `ar-wgo.json`)

With the `[render]` extra (`numpy`, `opencv-python-headless`) and system `ffmpeg` (`libx264`) on `PATH`, you can render downloaded `cosmos-handhead-window/v1` (`dm-native-result.json`) and raw `ar-wgo.json` artifacts directly offline:

```bash
# Render downloaded DM native result + AR WGO captions against the submitted video:
ego-anno render \
  --result ./out_dir/dm-native-result.json \
  --video ./clip.mp4 \
  --labels ./out_dir/ar-wgo.json \
  -o ./preview.mp4

# Equivalent using the anneal alias and two-pane layout:
anneal render \
  --result ./out_dir/dm-native-result.json \
  --video ./clip.mp4 \
  --labels ./out_dir/ar-wgo.json \
  --layout two-pane \
  -o ./preview-2pane.mp4
```

Key native rendering behaviors:

- **Auto-extracted intrinsics**: When `receipt.camera.camera_known` is `true`, `source_K` and `source_size_wh` are read automatically from `dm-native-result.json` (you can still pass `--camera ./camera.json` to override). When `camera_known` is `false` (mono without intrinsics) and `--camera` is omitted, 2D source overlay is skipped cleanly while full 3D world hands, camera trajectory, video, and AR captions still render.
- **Native AR labels**: `--labels` accepts both raw `ar-wgo.json` arrays (`[{"start_sec": 0.0, "end_sec": 1.0, "subtask": "..."}, ...]`) and legacy `ego-anno-ar-labels/v1` sidecars.
- **Real frame count authority**: Frame and action counts are always read from top-level `num_frames` and `len(action)` — never from `receipt.num_frames` (which stays `241` on padded stereo clips).
- **Hand surfaces vs. skeletons**: Licensed MANO assets are not distributed with this SDK; without `--mano-dir` the renderer draws 21-joint skeletons. Supply licensed `--mano-dir` (`HAND_LEFT.pkl` + `HAND_RIGHT.pkl`) for fitted MANO hand surfaces. Body completion is unavailable because the model predicts camera pose and hand joints only.

Historical `cosmos-e2e-result/v1`, `cosmos-e2e-result/v2`, and `ego.annotation.product_json.v3` result files remain supported by `ego-anno render`.

## Output format: `cosmos-handhead-window/v1` (156-D action vector)

Each downloaded `dm-native-result.json` has `schema: "cosmos-handhead-window/v1"`, `fps: 15`, `num_frames: N` (`31..241`), `num_actions: N-1`, and `action: float[N-1][156]` in physical metres.

- **Frame alignment**: Action row `k` (`0 <= k < N-1`) pairs RGB frame `k+1` (camera delta maps frame `k -> k+1`; frame `0` is the world origin identity pose and has no hand output). Always use top-level `num_frames` and `len(action)`, never `receipt.num_frames`.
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

## Examples

Ready-to-run, customizable Python examples live in `examples/`:

- [`examples/submit_mono.py`](examples/submit_mono.py) — submit a mono clip (with optional `--intrinsics`), poll until done, download all artifacts (`download_all`), and render an offline preview MP4.
- [`examples/submit_stereo.py`](examples/submit_stereo.py) — submit a synchronized stereo pair plus `calibration.json`, poll, download all artifacts, and render locally.
- [`examples/custom_render.py`](examples/custom_render.py) — standalone offline visualization and 3D kinematics inspection script (`decode156` camera trajectory & 21-joint hand reconstruction, customizable resolution/layout/world-up/MANO directory).

## Development

```bash
pip install -e ".[render]"
pytest -q
```

CLI exit codes: `0` success, `1` client/server/network error, `2` invalid usage, `130` interruption.
