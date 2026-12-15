"""3D upper-body inspection pane aligned 1:1 with the official website Gallery.

Ports ``reconstructBody()`` from ``anneal-production-frontend/src/gallery/homeData.ts``
and Gallery ``SpatialView`` body mode styling: dark slate-blue background
(``#18263C`` -> ``#0E1626``), subtle horizontal floor grid (``#6985AD`` / ``#4B658B``),
reconstructed upper-body torso (``#C5D8F5``) and two-bone IK arms (left ``#38BDF8``,
right ``#F59E0B``), Gallery camera frustum wireframe (``#C7D9FF``), shaded MANO
hand meshes alongside crisp 21-joint hand skeletons, and subtle dashed wrist
connectors (``#8EADD5``).

Display coordinates are a rigid rotation of the product world around its origin,
with +Z aligned to the supplied world-up. Missing hands are never fabricated at
render time: only frames with finite observed hand joints draw that hand's
21-joint skeleton and MANO mesh.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - optional dependency
    Image = ImageDraw = ImageFont = None

UPZ = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
PALM_RING = (0, 1, 5, 9, 13, 17)

BODY_EDGES = (
    ("head", "neck_top"), ("neck_top", "c7"), ("c7", "sh_c"),
    ("sh_c", "spine0"), ("spine0", "spine1"), ("spine1", "spine2"), ("spine2", "pelvis"),
    ("sh_c", "shoulder_left"), ("sh_c", "shoulder_right"),
    ("shoulder_left", "elbow_left"), ("elbow_left", "wrist_left"),
    ("shoulder_right", "elbow_right"), ("elbow_right", "wrist_right"),
    ("pelvis", "hip_left"), ("pelvis", "hip_right"),
)
TORSO_EDGES = tuple(
    (a, b) for a, b in BODY_EDGES
    if not a.startswith("shoulder_") and not a.startswith("elbow_")
)
ARM_EDGES = (
    (("shoulder_left", "elbow_left"), ("elbow_left", "wrist_left")),
    (("shoulder_right", "elbow_right"), ("elbow_right", "wrist_right")),
)

# Compact Gallery camera frustum geometry (~0.75x scale, metres, camera RDF frame).
FRUSTUM_CORNERS = np.asarray((
    (-0.020, -0.015, 0.020), (0.020, -0.015, 0.020),
    (0.020,  0.015, 0.020), (-0.020,  0.015, 0.020),
    (-0.065, -0.048, 0.112), (0.065, -0.048, 0.112),
    (0.065,  0.048, 0.112), (-0.065,  0.048, 0.112),
), dtype=np.float64)
FRUSTUM_REAR_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
FRUSTUM_FRONT_EDGES = ((4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
FRUSTUM_EDGES = FRUSTUM_REAR_EDGES + FRUSTUM_FRONT_EDGES
FRUSTUM_FACES = np.asarray((
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
    (0, 3, 2), (0, 2, 1),
), dtype=np.int32)
FRUSTUM_SUBDIVS = 10
BONE_SUBDIVS = 6


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


# Exact Gallery palette converted RGB -> BGR for OpenCV rasterization.
C_LEFT = _bgr((56, 189, 248))          # #38BDF8
C_RIGHT = _bgr((245, 158, 11))         # #F59E0B
C_HANDS = (C_LEFT, C_RIGHT)
C_TORSO = _bgr((197, 216, 245))        # #C5D8F5
C_TORSO_JOINT = _bgr((218, 232, 252))  # highlight joint tint
C_FRUSTUM = _bgr((199, 217, 255))      # #C7D9FF frustum front/struts
C_FRUSTUM_REAR = _bgr((125, 153, 194)) # #7D99C2 softer frustum rear
C_FRUSTUM_FACE = _bgr((56, 90, 138))   # #385A8A translucent frustum faces
C_OPTICAL = _bgr((226, 236, 255))      # #E2ECFF optical center dot
C_SHADOW = (20, 12, 7)                 # Soft dark-slate floor contact shadow (BGR)
C_GAP = _bgr((142, 173, 213))          # #8EADD5
C_HALO = _bgr((8, 15, 30))             # dark navy halo rgba(8,15,30)
C_WHITE = (255, 255, 255)
C_GRID_MAJOR = _bgr((105, 133, 173))   # #6985AD
C_GRID_MINOR = _bgr((75, 101, 139))    # #4B658B
C_BG_TOP = _bgr((24, 38, 60))          # #18263C
C_BG_MID = _bgr((20, 31, 50))          # #141F32
C_BG_BOT = _bgr((14, 22, 38))          # #0E1626
C_PILL_BG = _bgr((13, 20, 33))         # #0D1421
C_PILL_BORDER = _bgr((37, 50, 74))     # #25324A
C_BADGE_TEXT = _bgr((180, 196, 220))   # subtle cool light slate
C_WARN = _bgr((245, 158, 11))          # #F59E0B

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Reference pane: 580 x 914 px. Reserves and line weights scale with the pane.
REF_PANE = (580.0, 914.0)
SS = 2  # supersampling factor

_BADGE_FONT_CACHE: dict[tuple[int, bool], object] = {}


def _badge_font(size: int, bold: bool = False):
    if ImageFont is None:
        return None
    key = (int(size), bool(bold))
    if key in _BADGE_FONT_CACHE:
        return _BADGE_FONT_CACHE[key]
    if bold:
        candidates = (
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
        )
    else:
        candidates = (
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
        )
    font = None
    for candidate in candidates:
        if candidate.is_file():
            try:
                font = ImageFont.truetype(str(candidate), size=size)
                break
            except OSError:
                continue
    _BADGE_FONT_CACHE[key] = font
    return font


# ---------------------------------------------------------------------------
# vector & smoothing helpers (exact port of homeData.ts)
# ---------------------------------------------------------------------------
def nrm(v, fallback=(1.0, 0.0, 0.0)) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        return np.asarray(fallback, dtype=np.float64)
    return v / n


def hand_axes(joints) -> np.ndarray:
    """Wrist frame from the 21 joints: x toward the middle MCP, z the palm normal."""
    x = nrm(joints[9] - joints[0])
    z = nrm(np.cross(joints[5] - joints[0], joints[17] - joints[0]))
    return np.column_stack([x, np.cross(z, x), z])


def display_frame(poses, pose_valid, up):
    """Product world -> display world: p_disp = p @ M.T + offset (z = up)."""
    up = nrm(up, (0.0, -1.0, 0.0))
    poses = np.asarray(poses, dtype=np.float64)
    valid = np.asarray(pose_valid, dtype=bool)
    fw = poses[valid, :3, 2].mean(axis=0) if valid.any() else np.asarray((0.0, 0.0, 1.0))
    fw = fw - up * float(fw @ up)
    if np.linalg.norm(fw) < 1e-6:
        seed = np.asarray((0.0, 0.0, 1.0)) if abs(up[2]) < 0.9 else np.asarray((1.0, 0.0, 0.0))
        fw = seed - up * float(seed @ up)
    fw = nrm(fw)
    M = np.stack([np.cross(fw, up), fw, up])
    offset = np.zeros(3, dtype=np.float64)
    return M, offset


def _smooth_scalars(rows: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64)
    if sigma <= 0.0 or len(arr) < 3:
        return arr.copy()
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    padded = np.pad(arr, (radius, radius), mode="edge")
    return np.convolve(padded, weights, mode="valid")


def _smooth_vectors(rows: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    if sigma <= 0.0 or len(arr) < 3:
        return arr.copy()
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    padded = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(arr)
    for axis in range(3):
        out[:, axis] = np.convolve(padded[:, axis], weights, mode="valid")
    return out


def _solve_two_bone_ik(
    root: np.ndarray,
    target: np.ndarray,
    l1: float,
    l2: float,
    pole: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    v = target - root
    d = float(np.linalg.norm(v))
    u = nrm(v, UPZ)
    dc = min(0.9995 * (l1 + l2), max(abs(l1 - l2) + 1e-4, d))
    a = (l1 * l1 - l2 * l2 + dc * dc) / (2.0 * dc)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    n = nrm(pole - u * float(np.dot(pole, u)), (0.0, -1.0, 0.0))
    return root + u * a + n * h, root + u * dc


def reconstruct_body(
    centres: np.ndarray,
    rotations: np.ndarray,
    wrists: dict[str, list[np.ndarray | None]],
    fps: float = 30.0,
) -> list[dict[str, np.ndarray]]:
    """Upper-body display reconstruction ported 1:1 from ``homeData.ts:reconstructBody``."""
    sides = ("left", "right")
    stature = 1.70
    upper = 0.186 * stature
    fore = 0.146 * stature
    arm = upper + fore
    shoulder = 0.106 * stature
    hip = 0.048 * stature
    neck = 0.118 * stature
    spine_len = 0.290 * stature
    pro_max = 0.070 * stature
    pivot = np.asarray((0.0, 0.075, -0.085), dtype=np.float64)
    spine_weights = (0.11, 0.13, 0.13, 0.13)
    spine_total = sum(spine_weights)
    comfort = 0.85
    lean_max = math.pi / 6.0
    neck_max = math.pi / 4.0
    reach = 0.9995 * arm

    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    rotations = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    n = len(centres)
    if n == 0:
        return []
    k = (float(fps) if np.isfinite(fps) and fps > 0.0 else 30.0) / 30.0

    held: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side in sides:
        side_wrists = wrists.get(side, [])
        valid = [
            w is not None and np.asarray(w, dtype=np.float64).shape == (3,)
            and bool(np.isfinite(w).all())
            for w in side_wrists
        ]
        first = next((i for i, ok in enumerate(valid) if ok), -1)
        if first < 0:
            held[side] = None
            continue
        last = np.asarray(side_wrists[first], dtype=np.float64)
        arr = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            if i < len(valid) and valid[i]:
                last = np.asarray(side_wrists[i], dtype=np.float64)
            arr[i] = last
        held[side] = arr

    pitch = np.arcsin(np.clip(-rotations[:, 2, 2], -1.0, 1.0))
    raw_f = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        # Smooth pitch-safe horizontal forward: R[:,2] + R[2,2]*R[:,1] has horizontal
        # magnitude (cos(a) + sin^2(a)) >= 1 for all pitch angles in [-90, +90] deg
        # and never flips 180 deg when gazing upward (> +45 deg).
        v = rotations[i, :, 2] + float(rotations[i, 2, 2]) * rotations[i, :, 1]
        raw_f[i] = nrm((v[0], v[1], 0.0), (0.0, 1.0, 0.0))
    fwd_smooth = _smooth_vectors(raw_f, 8.0 * k)
    fwd = np.asarray([nrm((row[0], row[1], 0.0), (0.0, 1.0, 0.0)) for row in fwd_smooth], dtype=np.float64)

    def pose(i: int, lean_angle: float) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
        C = centres[i]
        R = rotations[i]
        f = fwd[i]
        lat = nrm(np.cross(UPZ, f))
        H = C + R @ pivot
        flex = min(neck_max, max(0.0, 0.5 * (float(pitch[i]) - lean_angle)))

        def axis(a: float) -> np.ndarray:
            return UPZ * math.cos(a) + f * math.sin(a)

        c7 = H - axis(lean_angle + flex) * neck
        S = c7 - axis(lean_angle) * 0.03
        cum = 0.0
        steps: list[np.ndarray] = []
        for weight in spine_weights:
            cum += weight
            steps.append(axis(lean_angle * (0.45 + 0.55 * cum / spine_total)) * (weight / spine_total * spine_len))
        pelvis = S - sum(steps, np.zeros(3, dtype=np.float64))
        p = pelvis.copy()
        spine: list[np.ndarray] = []
        for step in steps[:-1]:
            p = p + step
            spine.append(p.copy())
        spine.reverse()
        joints_map = {
            "head": C.copy(),
            "neck_top": H,
            "c7": c7,
            "sh_c": S,
            "pelvis": pelvis,
            "hip_left": pelvis + lat * hip,
            "hip_right": pelvis - lat * hip,
        }
        return joints_map, spine

    def rest_shoulder(S: np.ndarray, lat: np.ndarray, axis_vec: np.ndarray, sign: float) -> np.ndarray:
        return S + nrm(lat * sign - axis_vec * 0.10) * shoulder

    def solve_lean(i: int) -> float:
        targets = [s for s in sides if held[s] is not None]
        if not targets:
            return 4.0 * math.pi / 180.0
        f = fwd[i]
        lat = nrm(np.cross(UPZ, f))
        best = 0.0
        best_cost = float("inf")
        for step in range(31):
            a = lean_max * step / 30.0
            S = pose(i, a)[0]["sh_c"]
            axis_vec = UPZ * math.cos(a) + f * math.sin(a)
            cost = 0.0
            for s in targets:
                W = held[s][i]
                d = float(np.linalg.norm(W - rest_shoulder(S, lat, axis_vec, 1.0 if s == "left" else -1.0)))
                cost += (4.0 if d > comfort * arm else 1.0) * (d - comfort * arm) ** 2
            if cost < best_cost:
                best_cost = cost
                best = a
        return best

    raw_lean = np.asarray(
        [max(min(lean_max, max(0.0, 0.12 * float(pitch[i]))), solve_lean(i)) for i in range(n)],
        dtype=np.float64,
    )
    lean = np.clip(_smooth_scalars(raw_lean, 4.0 * k), 0.0, lean_max)

    pro_smoothed: dict[str, np.ndarray] | None = None

    def build_frame(i: int) -> tuple[dict[str, np.ndarray], list[np.ndarray], dict[str, float]]:
        f = fwd[i]
        lat = nrm(np.cross(UPZ, f))
        a = float(lean[i])
        axis_vec = UPZ * math.cos(a) + f * math.sin(a)
        joints_map, spine = pose(i, a)
        S = joints_map["sh_c"]
        frame_pro = {"left": 0.0, "right": 0.0}
        for side in sides:
            sign = 1.0 if side == "left" else -1.0
            sh0 = rest_shoulder(S, lat, axis_vec, sign)
            side_held = held[side]
            if side_held is None:
                d_vec = nrm(f * 0.3 - UPZ + lat * (0.1 * sign))
                joints_map[f"shoulder_{side}"] = sh0
                joints_map[f"elbow_{side}"] = sh0 + d_vec * upper
                joints_map[f"wrist_{side}"] = sh0 + d_vec * arm
                continue
            W = side_held[i]
            over = float(np.linalg.norm(W - sh0)) - 0.97 * arm
            pr = float(pro_smoothed[side][i]) if pro_smoothed is not None else min(1.0, max(0.0, over / 0.035)) * pro_max
            frame_pro[side] = pr
            clav = sh0 - S
            sh = S + nrm(clav + nrm(W - S) * pr) * float(np.linalg.norm(clav))
            pole = nrm(lat * (sign * 0.4) - UPZ * 0.8 - f * 0.6)
            elbow, wrist = _solve_two_bone_ik(sh, W, upper, fore, pole)
            joints_map[f"shoulder_{side}"] = sh
            joints_map[f"elbow_{side}"] = elbow
            joints_map[f"wrist_{side}"] = wrist
        return joints_map, spine, frame_pro

    raw_pro = [build_frame(i)[2] for i in range(n)]
    radius = max(1, int(round(4.0 * k)))
    pro_smoothed = {}
    for side in sides:
        vals = np.asarray([row[side] for row in raw_pro], dtype=np.float64)
        dil = np.asarray([vals[max(0, i - radius):i + radius + 1].max() for i in range(n)], dtype=np.float64)
        pro_smoothed[side] = np.minimum(_smooth_scalars(dil, 3.0 * k), pro_max)

    built = [build_frame(i) for i in range(n)]
    for side in sides:
        side_held = held[side]
        if side_held is None:
            continue
        elbows = _smooth_vectors(np.asarray([item[0][f"elbow_{side}"] for item in built]), 1.5 * k)
        for i, (joints_map, _, _) in enumerate(built):
            sh = joints_map[f"shoulder_{side}"]
            W = side_held[i]
            v = W - sh
            d = float(np.linalg.norm(v))
            if abs(upper - fore) + 1e-4 < d <= reach:
                u = v / d
                a = (upper * upper - fore * fore + d * d) / (2.0 * d)
                h = math.sqrt(max(0.0, upper * upper - a * a))
                c = sh + u * a
                radial = elbows[i] - c
                rn = nrm(radial - u * float(np.dot(radial, u)), joints_map[f"elbow_{side}"] - c)
                e = c + rn * h
            else:
                e = sh + nrm(elbows[i] - sh) * upper
            joints_map[f"elbow_{side}"] = e
            joints_map[f"wrist_{side}"] = e + nrm(W - e) * fore

    output: list[dict[str, np.ndarray]] = []
    for joints_map, spine, _ in built:
        row = dict(joints_map)
        for idx, pt in enumerate(spine):
            row[f"spine{idx}"] = pt
        output.append(row)
    return output


def _fill_nearest_valid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).copy()
    valid = np.asarray(valid, dtype=bool)
    if valid.all() or not valid.any():
        return arr
    indices = np.arange(len(arr))
    good = indices[valid]
    right = good[np.clip(np.searchsorted(good, indices), 0, len(good) - 1)]
    left = good[np.clip(np.searchsorted(good, indices, side="right") - 1, 0, len(good) - 1)]
    pick = np.where(np.abs(right - indices) <= np.abs(indices - left), right, left)
    return arr[pick]


# ---------------------------------------------------------------------------
# Gallery mesh shading & projection
# ---------------------------------------------------------------------------
def _shade_faces(xyz: np.ndarray, selected: np.ndarray, color_bgr: tuple[int, int, int]) -> np.ndarray:
    """Gallery-aligned HemisphereLight(0xd9eeff, 0x263348) + DirectionalLight shading."""
    normals = np.cross(
        xyz[selected[:, 1]] - xyz[selected[:, 0]],
        xyz[selected[:, 2]] - xyz[selected[:, 0]],
    )
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    n = normals / np.maximum(norms, 1e-8)
    # Orient normals toward viewer (-z in view space, since +z is depth away from eye).
    flip = np.where(n[:, 2:3] > 0.0, -1.0, 1.0)
    n = n * flip
    hemi = 0.5 * (n[:, 1:2] + 1.0)
    sky_bgr = np.asarray((1.00, 0.96, 0.90), dtype=np.float64)
    ground_bgr = np.asarray((0.46, 0.36, 0.30), dtype=np.float64)
    hemi_light = (1.0 - hemi) * ground_bgr + hemi * sky_bgr

    key_dir = np.asarray((0.32, 0.55, -0.77), dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.asarray((-0.45, -0.18, -0.87), dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)
    ndotl = np.clip(n @ key_dir, 0.0, 1.0)[:, None]
    ndotl2 = np.clip(n @ fill_dir, 0.0, 1.0)[:, None]

    half_vec = key_dir + np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    half_vec /= np.linalg.norm(half_vec)
    spec = (np.clip(n @ half_vec, 0.0, 1.0) ** 12)[:, None] * 0.14

    base = np.asarray(color_bgr, dtype=np.float64).reshape(1, 3)
    lit = base * (0.44 * hemi_light + 0.56 * ndotl + 0.14 * ndotl2) + spec * np.asarray((255.0, 245.0, 235.0))
    return np.clip(np.rint(lit), 0, 255).astype(np.int32)


def _draw_rounded_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    color: tuple[int, int, int],
    thickness: int = -1,
) -> None:
    r = max(0, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    if r <= 1:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
        return
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        cv2.circle(img, (x0 + r, y0 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 - r, y0 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x0 + r, y1 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 - r, y1 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


class _View:
    def __init__(self, w: int, h: int, eye: np.ndarray, target: np.ndarray, fov_deg: float):
        fz = nrm(target - eye)
        rx = nrm(np.cross(fz, UPZ), (1.0, 0.0, 0.0))
        uy = np.cross(rx, fz)
        self.Rv = np.stack([rx, uy, fz])
        self.t = -self.Rv @ eye
        self.eye = np.asarray(eye, dtype=np.float64)
        self.w, self.h = int(w), int(h)
        self.f = 0.5 * h / math.tan(0.5 * math.radians(fov_deg))
        self.shift = np.zeros(2, dtype=np.float64)

    def view_xyz(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float64).reshape(-1, 3) @ self.Rv.T + self.t

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.view_xyz(pts)
        z = np.maximum(c[:, 2], 1e-6)
        uv = np.stack(
            [
                0.5 * self.w + self.shift[0] + self.f * c[:, 0] / z,
                0.5 * self.h + self.shift[1] - self.f * c[:, 1] / z,
            ],
            axis=1,
        )
        return uv, c[:, 2]

    def matrix(self) -> np.ndarray:
        """(4, 4) view matrix with the principal-point shift folded into row 3."""
        out = np.eye(4, dtype=np.float64)
        out[:3, :3], out[:3, 3] = self.Rv, self.t
        out[3, :2] = self.shift
        return out


def _ip(p) -> tuple[int, int]:
    return (int(round(float(p[0]))), int(round(float(p[1]))))


class _Raster:
    """Draws on a supersampled Gallery-styled canvas."""

    def __init__(
        self,
        width: int,
        height: int,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
        centre: np.ndarray,
        facing: np.ndarray,
        azim_deg: float = 36.0,
        elev_deg: float = 22.0,
        content: np.ndarray | None = None,
    ):
        self.W, self.H = int(width), int(height)
        self.s = min(self.W / REF_PANE[0], self.H / REF_PANE[1])
        ss = SS
        self.lo = np.asarray(box_lo, dtype=np.float64)
        self.hi = np.asarray(box_hi, dtype=np.float64)
        self.centre = np.asarray(centre, dtype=np.float64)

        f = nrm(np.asarray((facing[0], facing[1], 0.0), dtype=np.float64), (0.0, 1.0, 0.0))
        right = nrm(np.cross(f, UPZ), (1.0, 0.0, 0.0))
        # Rear-3/4 observer behind the person (matching spatialView.ts:612-618) so
        # Left (#38BDF8) stays on screen-left and Right (#F59E0B) stays on screen-right
        # consistently across all 3 panes, with forward reaching cleanly to the right-front.
        azim, elev = math.radians(azim_deg), math.radians(elev_deg)
        d = math.cos(elev) * (-math.cos(azim) * f + math.sin(azim) * right) + math.sin(elev) * UPZ

        fit_pts = np.asarray(content, dtype=np.float64).reshape(-1, 3) if (content is not None and len(content)) else np.zeros((1, 3))
        fit_pts = fit_pts[np.isfinite(fit_pts).all(axis=1)]
        if not len(fit_pts):
            fit_pts = np.asarray([[x, y, z] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1]) for z in (self.lo[2], self.hi[2])])

        x0, x1 = 26 * self.s * ss, (self.W - 26 * self.s) * ss
        y0, y1 = 76 * self.s * ss, (self.H - 42 * self.s) * ss
        c = self.centre
        dist = 0.85
        for _ in range(240):
            view = _View(self.W * ss, self.H * ss, c + dist * d, c, 36.0)
            uv, zs = view.project(fit_pts)
            if zs.min() > 0.05 and np.ptp(uv[:, 0]) < (x1 - x0) and np.ptp(uv[:, 1]) < (y1 - y0):
                break
            dist *= 1.03
        dist *= 1.04
        view = _View(self.W * ss, self.H * ss, c + dist * d, c, 36.0)
        uv, _ = view.project(fit_pts)
        view.shift = np.asarray((
            0.5 * (x0 + x1) - 0.5 * (uv[:, 0].min() + uv[:, 0].max()),
            0.5 * (y0 + y1) - 0.5 * (uv[:, 1].min() + uv[:, 1].max()),
        ), dtype=np.float64)
        self.view = view
        self.bg = self._background()

    def P(self, pts: np.ndarray) -> np.ndarray:
        return self.view.project(pts)[0]

    def th(self, px: float) -> int:
        return max(1, int(round(px * self.s * SS)))

    def seg(self, img: np.ndarray, a, b, col: tuple[int, int, int], th: int) -> None:
        uv, zs = self.view.project(np.asarray([a, b], dtype=np.float64))
        if zs[0] <= 1e-4 or zs[1] <= 1e-4:
            return
        cv2.line(img, _ip(uv[0]), _ip(uv[1]), col, th, cv2.LINE_AA)

    def _background(self) -> np.ndarray:
        """Gallery dark slate-blue vertical gradient + subtle horizontal floor grid only."""
        ss = SS
        h_ss, w_ss = self.H * ss, self.W * ss
        y = np.linspace(0.0, 1.0, max(h_ss, 1), dtype=np.float64)[:, None, None]
        top = np.asarray(C_BG_TOP, dtype=np.float64).reshape(1, 1, 3)
        bot = np.asarray(C_BG_BOT, dtype=np.float64).reshape(1, 1, 3)
        img = np.rint((1.0 - y) * top + y * bot).astype(np.uint8)
        img = np.broadcast_to(img, (h_ss, w_ss, 3)).copy()

        # Subtle Gallery GridHelper on the horizontal floor plane at box.min.z - 0.025.
        z_floor = float(self.lo[2]) - 0.025
        cx, cy = float(self.centre[0]), float(self.centre[1])
        span = float(np.linalg.norm(self.hi - self.lo))
        half = max(1.1, 0.75 * span)
        divisions = 14
        coords = np.linspace(-half, half, divisions + 1)
        layer = img.copy()
        line_th = max(1, ss // 2)
        for idx, offset in enumerate(coords):
            is_center = idx == divisions // 2
            col = C_GRID_MAJOR if is_center else C_GRID_MINOR
            self.seg(layer, (cx + offset, cy - half, z_floor), (cx + offset, cy + half, z_floor), col, line_th)
            self.seg(layer, (cx - half, cy + offset, z_floor), (cx + half, cy + offset, z_floor), col, line_th)
        cv2.addWeighted(layer, 0.22, img, 0.78, 0.0, img)
        return img

    @staticmethod
    def _scale_bgr(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
        return (
            int(max(0, min(255, round(color[0] * factor)))),
            int(max(0, min(255, round(color[1] * factor)))),
            int(max(0, min(255, round(color[2] * factor)))),
        )

    @staticmethod
    def _blend_poly_roi(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
        h, w = img.shape[:2]
        x0 = max(0, int(pts[:, 0].min()) - 1)
        y0 = max(0, int(pts[:, 1].min()) - 1)
        x1 = min(w, int(pts[:, 0].max()) + 2)
        y1 = min(h, int(pts[:, 1].max()) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        layer = roi.copy()
        cv2.fillConvexPoly(layer, pts - np.asarray((x0, y0), dtype=np.int32), color, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, roi)

    def draw_floor_shadows(self, img: np.ndarray, targets: list[tuple[np.ndarray, float, float]]) -> None:
        """Project subtle perspective-correct contact shadows onto the horizontal floor grid."""
        z_floor = float(self.lo[2]) - 0.025
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        for pt, base_r, base_alpha in targets:
            if pt is None or not np.isfinite(pt).all():
                continue
            h_above = max(0.0, float(pt[2]) - z_floor)
            spread = 1.0 + 0.30 * min(1.4, h_above)
            soften = 1.0 / (1.0 + 0.35 * min(1.4, h_above))
            for scale_r, alpha_mult in ((1.35 * spread, 0.50 * soften), (0.82 * spread, 0.90 * soften)):
                r = base_r * scale_r
                ring = np.column_stack((pt[0] + r * cos_a, pt[1] + r * sin_a, np.full_like(cos_a, z_floor)))
                uv, zs = self.view.project(ring)
                if not (zs > 1e-4).all() or not np.isfinite(uv).all():
                    continue
                self._blend_poly_roi(img, np.rint(uv).astype(np.int32), C_SHADOW, min(0.32, base_alpha * alpha_mult))

    def flush(self, img: np.ndarray, queue: list[tuple[float, int, str, tuple]]) -> None:
        """Rasterize all queued 3D primitives in unified back-to-front view-space Z order."""
        if not queue:
            return
        queue.sort(key=lambda entry: (-entry[0], entry[1]))
        zs = [entry[0] for entry in queue]
        z_lo = min(zs)
        z_span = max(0.0, max(zs) - z_lo)
        for z_val, _, kind, payload in queue:
            if kind == "tri":
                pts, col, alpha = payload
                if alpha >= 0.999:
                    cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA)
                else:
                    self._blend_poly_roi(img, pts, col, alpha)
            elif kind == "line":
                p0, p1, col, th, cue = payload
                if cue and z_span > 1e-4:
                    t = max(0.0, min(1.0, (z_val - z_lo) / z_span))
                    col = self._scale_bgr(col, 1.04 - 0.18 * t)
                cv2.line(img, p0, p1, col, th, cv2.LINE_AA)
            elif kind == "dot":
                center, r, col = payload
                cv2.circle(img, center, r, col, -1, cv2.LINE_AA)

    def _enqueue_bone(
        self,
        queue: list[tuple[float, int, str, tuple]],
        pa: np.ndarray,
        pb: np.ndarray,
        col: tuple[int, int, int],
        thickness_px: float,
    ) -> None:
        core_th = self.th(thickness_px)
        shadow_th = core_th + max(2, self.th(1.2))
        hi_th = max(1, core_th // 3)
        hi_col = tuple(min(255, int(c * 0.78 + 255 * 0.22)) for c in col)
        ts = np.linspace(0.0, 1.0, BONE_SUBDIVS + 1)[:, None]
        pts_3d = pa[None, :] * (1.0 - ts) + pb[None, :] * ts
        uv, zs = self.view.project(pts_3d)
        for k in range(BONE_SUBDIVS):
            if zs[k] <= 1e-4 or zs[k + 1] <= 1e-4:
                continue
            p0, p1 = _ip(uv[k]), _ip(uv[k + 1])
            z_mid = 0.5 * (float(zs[k]) + float(zs[k + 1]))
            queue.append((z_mid + 0.0006, 1, "line", (p0, p1, C_HALO, shadow_th, False)))
            queue.append((z_mid, 2, "line", (p0, p1, col, core_th, False)))
            queue.append((z_mid - 0.0004, 3, "line", (p0, p1, hi_col, hi_th, False)))

    def _enqueue_joint(
        self,
        queue: list[tuple[float, int, str, tuple]],
        pt: np.ndarray,
        col: tuple[int, int, int],
        radius_px: float,
    ) -> None:
        uv, zs = self.view.project(np.asarray([pt], dtype=np.float64))
        if zs[0] <= 1e-4:
            return
        center = _ip(uv[0])
        r = self.th(radius_px)
        z_val = float(zs[0])
        hi_r = max(1, int(round(r * 0.42)))
        hi_off = max(1, int(round(r * 0.28)))
        hi_col = tuple(min(255, int(c * 0.65 + 255 * 0.35)) for c in col)
        queue.append((z_val - 0.0005, 4, "dot", (center, r + max(1, self.th(0.8)), C_HALO)))
        queue.append((z_val - 0.0008, 5, "dot", (center, r, col)))
        queue.append((z_val - 0.0010, 6, "dot", ((center[0] - hi_off, center[1] - hi_off), hi_r, hi_col)))

    def _draw_dashed_seg(
        self,
        target,
        pa: np.ndarray,
        pb: np.ndarray,
        col: tuple[int, int, int],
        thickness_px: float = 1.2,
    ) -> None:
        uv, zs = self.view.project(np.asarray([pa, pb], dtype=np.float64))
        if zs[0] <= 1e-4 or zs[1] <= 1e-4:
            return
        delta = uv[1] - uv[0]
        length = float(np.linalg.norm(delta))
        if length < 2.0:
            return
        dash = max(4.0, 5.0 * self.s * SS)
        gap = max(3.0, 4.0 * self.s * SS)
        step = dash + gap
        th = self.th(thickness_px)
        pos = 0.0
        is_queue = isinstance(target, list)
        while pos < length:
            t0 = pos / length
            t1 = min(1.0, (pos + dash) / length)
            p0 = _ip(uv[0] + delta * t0)
            p1 = _ip(uv[0] + delta * t1)
            if is_queue:
                tm = 0.5 * (t0 + t1)
                zm = float(zs[0] * (1.0 - tm) + zs[1] * tm)
                target.append((zm, 2, "line", (p0, p1, col, th, False)))
            else:
                cv2.line(target, p0, p1, col, th, cv2.LINE_AA)
            pos += step

    def body(self, target, joints_map: dict[str, np.ndarray]) -> None:
        """Draw or enqueue Gallery upper-body torso (#C5D8F5) and arms (#38BDF8 / #F59E0B)."""
        is_queue = isinstance(target, list)
        queue = target if is_queue else []

        for a_name, b_name in TORSO_EDGES:
            pa, pb = joints_map.get(a_name), joints_map.get(b_name)
            if pa is not None and pb is not None:
                self._enqueue_bone(queue, pa, pb, C_TORSO, 5.4)

        for side_idx, edges in enumerate(ARM_EDGES):
            col = C_HANDS[side_idx]
            for a_name, b_name in edges:
                pa, pb = joints_map.get(a_name), joints_map.get(b_name)
                if pa is not None and pb is not None:
                    self._enqueue_bone(queue, pa, pb, col, 5.6)

        for name, pt in joints_map.items():
            if pt is None or not np.isfinite(pt).all():
                continue
            if name in ("shoulder_left", "elbow_left", "wrist_left"):
                col, rad = C_LEFT, 7.0
            elif name in ("shoulder_right", "elbow_right", "wrist_right"):
                col, rad = C_RIGHT, 7.0
            elif name == "head":
                col, rad = C_TORSO_JOINT, 7.4
            else:
                col, rad = C_TORSO_JOINT, 6.8
            self._enqueue_joint(queue, pt, col, rad)

        if not is_queue:
            self.flush(target, queue)

    def camera(self, target, C: np.ndarray, R: np.ndarray) -> None:
        """Draw or enqueue compact Gallery camera frustum (translucent faces + subdivided edges + center dot)."""
        is_queue = isinstance(target, list)
        queue = target if is_queue else []
        center = np.asarray(C, dtype=np.float64)
        rot = np.asarray(R, dtype=np.float64)
        world_corners = center + FRUSTUM_CORNERS @ rot.T
        xyz = self.view.view_xyz(world_corners)
        uv, zs = self.view.project(world_corners)

        # Translucent #385A8A side & rear frustum faces
        for tri_idx in FRUSTUM_FACES:
            if not (zs[tri_idx] > 1e-4).all():
                continue
            pts = np.rint(uv[tri_idx]).astype(np.int32)
            if abs(float(cv2.contourArea(pts))) < 0.15:
                continue
            n = np.cross(xyz[tri_idx[1]] - xyz[tri_idx[0]], xyz[tri_idx[2]] - xyz[tri_idx[0]])
            facing = abs(float(n[2])) / max(float(np.linalg.norm(n)), 1e-8)
            face_col = self._scale_bgr(C_FRUSTUM_FACE, 0.78 + 0.36 * facing)
            queue.append((float(zs[tri_idx].mean()), 0, "tri", (pts, face_col, 0.16)))

        # Subdivided frustum edges (10 segments per edge) for exact Z-clipping against closer hands/arms
        front_th = max(1, self.th(1.25))
        rear_th = max(1, self.th(0.85))
        ts = np.linspace(0.0, 1.0, FRUSTUM_SUBDIVS + 1)[:, None]
        for edges_group, edge_col, edge_th in (
            (FRUSTUM_REAR_EDGES, C_FRUSTUM_REAR, rear_th),
            (FRUSTUM_FRONT_EDGES, C_FRUSTUM, front_th),
        ):
            for a, b in edges_group:
                seg_world = world_corners[a] * (1.0 - ts) + world_corners[b] * ts
                seg_uv, seg_z = self.view.project(seg_world)
                for k in range(FRUSTUM_SUBDIVS):
                    if seg_z[k] <= 1e-4 or seg_z[k + 1] <= 1e-4:
                        continue
                    z_mid = 0.5 * (float(seg_z[k]) + float(seg_z[k + 1])) - 0.002
                    queue.append((z_mid, 2, "line", (_ip(seg_uv[k]), _ip(seg_uv[k + 1]), edge_col, edge_th, True)))

        # Crisp #E2ECFF optical center dot + short forward gaze tick
        gaze_pts = np.vstack((center, center + rot[:, 2] * 0.036))
        g_uv, g_z = self.view.project(gaze_pts)
        if g_z[0] > 1e-4:
            c_pt = _ip(g_uv[0])
            queue.append((float(g_z[0]) - 0.003, 5, "dot", (c_pt, max(2, self.th(2.1)), C_OPTICAL)))
            if g_z[1] > 1e-4:
                queue.append((0.5 * (float(g_z[0]) + float(g_z[1])) - 0.0025, 2, "line", (c_pt, _ip(g_uv[1]), C_FRUSTUM, rear_th, False)))

        if not is_queue:
            self.flush(target, queue)

    def hand(
        self,
        target,
        joints: np.ndarray,
        verts: np.ndarray | None = None,
        faces: np.ndarray | None = None,
        side: int | str = 0,
    ) -> None:
        """Draw or enqueue shaded MANO mesh + 3-pass 21-joint hand skeleton in unified Z-depth order."""
        is_queue = isinstance(target, list)
        queue = target if is_queue else []
        if isinstance(side, str):
            side_idx = 0 if side.upper().startswith("L") else 1
        else:
            side_idx = int(side)
        col = C_HANDS[side_idx]

        if verts is not None and faces is not None:
            xyz = self.view.view_xyz(verts)
            uv, zs = self.view.project(verts)
            faces_arr = np.asarray(faces, dtype=np.int32)
            finite = np.isfinite(uv).all(axis=1) & np.isfinite(xyz).all(axis=1) & (zs > 1e-4)
            selected = faces_arr[finite[faces_arr].all(axis=1)]
            if len(selected):
                tri_depth = xyz[selected, 2].mean(axis=1)
                colors = _shade_faces(xyz, selected, col)
                triangles = np.rint(uv[selected]).astype(np.int32)
                for depth, tri, shaded in zip(tri_depth, triangles, colors):
                    if abs(float(cv2.contourArea(tri))) < 0.15:
                        continue
                    queue.append((float(depth), 0, "tri", (tri, (int(shaded[0]), int(shaded[1]), int(shaded[2])), 1.0)))
        else:
            palm_uv, palm_z = self.view.project(joints[list(PALM_RING)])
            if (palm_z > 1e-4).all() and np.isfinite(palm_uv).all():
                queue.append((float(palm_z.mean()) + 0.004, 0, "tri", (np.rint(palm_uv).astype(np.int32), col, 0.35)))

        # 3-pass 21-joint hand skeleton with small surface bias so it sits cleanly over its own MANO mesh
        # while still being occluded by any body part or frustum genuinely closer to the observer.
        uj, jz = self.view.project(joints)
        bone_halo = self.th(2.4)
        bone_core = self.th(1.25)
        r_halo = self.th(1.85)
        r_collar = self.th(1.4)
        r_dot = self.th(0.95)
        for a, b in HAND_EDGES:
            if jz[a] <= 1e-4 or jz[b] <= 1e-4:
                continue
            pa, pb = _ip(uj[a]), _ip(uj[b])
            z_mid = 0.5 * (float(jz[a]) + float(jz[b]))
            queue.append((z_mid - 0.020, 1, "line", (pa, pb, C_HALO, bone_halo, False)))
            queue.append((z_mid - 0.022, 3, "line", (pa, pb, col, bone_core, False)))
        for idx in range(len(uj)):
            if jz[idx] <= 1e-4:
                continue
            center = _ip(uj[idx])
            zj = float(jz[idx])
            queue.append((zj - 0.0205, 2, "dot", (center, r_halo, C_HALO)))
            queue.append((zj - 0.0225, 4, "dot", (center, r_collar, col)))
            queue.append((zj - 0.0240, 5, "dot", (center, r_dot, C_WHITE)))

        if not is_queue:
            self.flush(target, queue)

    def finish(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# public pane
# ---------------------------------------------------------------------------
class BodyPane:
    """Gallery-aligned 3D upper-body + hands inspection pane.

    Reconstructs upper-body pose from head poses and wrists using the exact
    ``reconstructBody()`` algorithm from ``homeData.ts``, while never
    fabricating missing hands at render time.
    """

    def __init__(self, poses, pose_valid, joints, up, fps, size):
        poses = np.asarray(poses, dtype=np.float64)
        valid = np.asarray(pose_valid, dtype=bool) & np.isfinite(poses).all(axis=(1, 2))
        self.n = len(poses)
        self.pose_valid = valid
        self.fps = float(fps) if (np.isfinite(fps) and fps > 0.0) else 30.0
        self.up = nrm(up, (0.0, -1.0, 0.0))
        self.M, self.offset = display_frame(poses, valid, self.up)
        self.width, self.height = int(size[0]), int(size[1])

        raw_centres = self.p(poses[:, :3, 3])
        raw_rotations = np.einsum("ij,njk->nik", self.M, poses[:, :3, :3])
        self.centres = raw_centres
        self.rotations = raw_rotations

        # Prepare wrists in display world for Gallery body reconstruction.
        wrists: dict[str, list[np.ndarray | None]] = {"left": [], "right": []}
        for side_idx, side_name in ((0, "left"), (1, "right")):
            rows = np.asarray(joints[side_idx], dtype=np.float64).reshape(self.n, 21, 3) if side_idx < len(joints) else np.full((self.n, 21, 3), np.nan)
            for i in range(self.n):
                w = rows[i, 0]
                if np.isfinite(w).all():
                    wrists[side_name].append(self.p(w))
                else:
                    wrists[side_name].append(None)

        if valid.any():
            filled_centres = _fill_nearest_valid(raw_centres, valid)
            filled_rotations = _fill_nearest_valid(raw_rotations, valid)
            reconstructed = reconstruct_body(filled_centres, filled_rotations, wrists, fps=self.fps)
            self.body: list[dict[str, np.ndarray] | None] = [
                reconstructed[i] if valid[i] else None for i in range(self.n)
            ]
        else:
            self.body = [None] * self.n

        # Gather all full-clip content points for static Gallery framing.
        chunks: list[np.ndarray] = []
        if valid.any():
            chunks.append(self.centres[valid])
            for i in np.flatnonzero(valid):
                frust = self.centres[i] + FRUSTUM_CORNERS @ self.rotations[i].T
                chunks.append(frust)
                b_frame = self.body[i]
                if b_frame:
                    chunks.append(np.asarray(list(b_frame.values()), dtype=np.float64))
        for rows in joints:
            points = self.p(np.asarray(rows, dtype=np.float64).reshape(-1, 3))
            finite_pts = points[np.isfinite(points).all(axis=1)]
            if len(finite_pts):
                chunks.append(finite_pts)
        content = np.vstack(chunks) if chunks else np.zeros((1, 3), dtype=np.float64)

        # Solve observer facing direction from reconstructed shoulders (matching spatialView.ts:571-596).
        facing = np.zeros(3, dtype=np.float64)
        for b_frame in self.body:
            if not b_frame:
                continue
            sh_l = b_frame.get("shoulder_left")
            sh_r = b_frame.get("shoulder_right")
            if sh_l is not None and sh_r is not None:
                left_vec = np.asarray((sh_l[0] - sh_r[0], sh_l[1] - sh_r[1], 0.0), dtype=np.float64)
                if float(np.dot(left_vec, left_vec)) > 1e-12:
                    facing += np.cross(nrm(left_vec), UPZ)
        facing[2] = 0.0
        if float(np.dot(facing, facing)) <= 1e-10:
            facing = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        else:
            facing = nrm(facing, (0.0, 1.0, 0.0))

        lo = content.min(axis=0)
        hi = content.max(axis=0)
        centre = 0.5 * (lo + hi)
        self.raster = _Raster(
            self.width,
            self.height,
            lo,
            hi,
            centre,
            facing,
            azim_deg=38.0,
            elev_deg=28.0,
            content=content,
        )

    def p(self, pts) -> np.ndarray:
        """Product-world points -> display world."""
        return np.asarray(pts, dtype=np.float64) @ self.M.T + self.offset

    @property
    def view_matrix(self) -> np.ndarray:
        return self.raster.view.matrix()

    def render(self, index: int, joints=(None, None), meshes=(None, None), faces=(None, None)) -> np.ndarray:
        """BGR uint8 (height, width, 3) pane for frame ``index`` (0-based)."""
        ras = self.raster
        img = ras.bg.copy()
        b_frame = self.body[index] if (0 <= index < len(self.body)) else None

        # Project subtle floor drop shadows for pelvis and visible hands on the floor grid.
        shadow_targets: list[tuple[np.ndarray, float, float]] = []
        if self.pose_valid[index] and b_frame is not None and "pelvis" in b_frame:
            shadow_targets.append((b_frame["pelvis"], 0.14, 0.26))
        visible_hands: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        for side in range(2):
            J = joints[side]
            if J is None or np.asarray(J).shape != (21, 3) or not np.isfinite(J).all():
                continue
            Jd = self.p(J)
            shadow_targets.append((Jd[list(PALM_RING)].mean(axis=0), 0.068, 0.26))
            verts = self.p(meshes[side]) if meshes[side] is not None else None
            visible_hands.append((side, Jd, verts, faces[side]))
        if shadow_targets:
            ras.draw_floor_shadows(img, shadow_targets)

        # Unified back-to-front Z-depth painter queue across body, frustum, wrist connectors, and hands.
        queue: list[tuple[float, int, str, tuple]] = []
        if self.pose_valid[index]:
            if b_frame is not None:
                ras.body(queue, b_frame)
            ras.camera(queue, self.centres[index], self.rotations[index])

        for side, Jd, verts, hand_faces in visible_hands:
            if b_frame is not None:
                side_name = "left" if side == 0 else "right"
                ik_wrist = b_frame.get(f"wrist_{side_name}")
                if ik_wrist is not None and float(np.linalg.norm(Jd[0] - ik_wrist)) > 0.004:
                    ras._draw_dashed_seg(queue, ik_wrist, Jd[0], C_GAP, thickness_px=1.2)
            ras.hand(queue, Jd, verts, hand_faces, side)

        ras.flush(img, queue)
        out = ras.finish(img)
        self._draw_frame_badge(out, index)
        if not self.pose_valid[index]:
            s = ras.s
            cv2.putText(
                out,
                "Camera pose unavailable",
                _ip((18 * s, 68 * s)),
                FONT,
                max(0.45, 0.52 * s),
                C_WARN,
                max(1, int(round(1.5 * s))),
                cv2.LINE_AA,
            )
        return out

    def _draw_frame_badge(self, img: np.ndarray, index: int) -> None:
        """Top-right subtle translucent dark pill badge: ``mm:ss.t · frame N``."""
        s = self.raster.s
        t_sec = max(0.0, float(index) / self.fps)
        mins = int(t_sec // 60)
        secs = int(t_sec % 60)
        tenths = int(math.floor(t_sec * 10.0)) % 10
        label = f"{mins:02d}:{secs:02d}.{tenths} · frame {index + 1}"
        margin_x = max(8, int(round(14 * s)))
        margin_y = max(8, int(round(14 * s)))
        pad_x = max(7, int(round(10 * s)))
        pad_y = max(4, int(round(6 * s)))

        font_size = max(11, int(round(13 * s)))
        pil_font = _badge_font(font_size, bold=False)
        if Image is not None and ImageDraw is not None and pil_font is not None:
            bbox = pil_font.getbbox(label)
            tw = max(1, int(bbox[2] - bbox[0]))
            th = max(1, int(bbox[3] - bbox[1]))
            pill_w = tw + 2 * pad_x
            pill_h = th + 2 * pad_y
            x1 = self.width - margin_x
            x0 = max(margin_x, x1 - pill_w)
            y0 = margin_y
            y1 = min(self.height - 4, y0 + pill_h)
            roi = img[y0:y1, x0:x1]
            if roi.size == 0:
                return
            layer = roi.copy()
            _draw_rounded_rect(layer, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, max(4, int(round(6 * s))), C_PILL_BG, -1)
            cv2.addWeighted(layer, 0.78, roi, 0.22, 0.0, roi)
            _draw_rounded_rect(roi, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, max(4, int(round(6 * s))), C_PILL_BORDER, 1)
            pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            tx = (roi.shape[1] - tw) // 2 - bbox[0]
            ty = (roi.shape[0] - th) // 2 - bbox[1]
            draw.text((tx, ty), label, font=pil_font, fill=(C_BADGE_TEXT[2], C_BADGE_TEXT[1], C_BADGE_TEXT[0]))
            roi[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            return

        # OpenCV fallback when PIL is unavailable
        ascii_label = f"{mins:02d}:{secs:02d}.{tenths} | frame {index + 1}"
        cv_scale = max(0.38, 0.44 * s)
        cv_thick = max(1, int(round(1.1 * s)))
        (tw, th), _ = cv2.getTextSize(ascii_label, FONT, cv_scale, cv_thick)
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        x1 = self.width - margin_x
        x0 = max(margin_x, x1 - pill_w)
        y0 = margin_y
        y1 = min(self.height - 4, y0 + pill_h)
        roi = img[y0:y1, x0:x1]
        if roi.size == 0:
            return
        layer = roi.copy()
        _draw_rounded_rect(layer, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, max(4, int(round(6 * s))), C_PILL_BG, -1)
        cv2.addWeighted(layer, 0.78, roi, 0.22, 0.0, roi)
        _draw_rounded_rect(roi, 0, 0, roi.shape[1] - 1, roi.shape[0] - 1, max(4, int(round(6 * s))), C_PILL_BORDER, 1)
        cv2.putText(roi, ascii_label, (pad_x, pad_y + th), FONT, cv_scale, C_BADGE_TEXT, cv_thick, cv2.LINE_AA)
