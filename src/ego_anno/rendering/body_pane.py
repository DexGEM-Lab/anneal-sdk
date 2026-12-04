"""Static camera/hand inspection pane; never synthesize unobserved body joints.

The supported result schemas provide camera poses and hand joints, not measured
shoulders, elbows, spine or pelvis. Show the supplied geometry and an explicit
body-unavailable notice. Display coordinates are a rigid rotation of the product
world around its original origin, with z aligned to the supplied world-up.
The metric reference grid is not a measured floor.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

UPZ = np.asarray((0.0, 0.0, 1.0))

HAND_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
              (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))


def _bgr(rgb):
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


C_CAM = _bgr((100, 112, 128))
C_GAZE = _bgr((235, 60, 30))
C_GRID = _bgr((44, 44, 44))
C_SPINE = (150, 150, 150)
C_LABEL = (200, 200, 200)
C_AXIS_LABEL = (210, 210, 210)
C_HAND = _bgr((88, 132, 220))
C_HAND_J = _bgr((230, 140, 120))
C_HAND_MESH = _bgr((40, 66, 120))
C_COUNTER = (238, 238, 238)
AX = (_bgr((225, 60, 45)), _bgr((60, 200, 80)), _bgr((65, 120, 240)))
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Reference pane: 580 x 914 px. Reserves and font sizes scale with the pane.
REF_PANE = (580.0, 914.0)
SS = 2                                # supersampling factor


# ---------------------------------------------------------------------------
# vector helpers
# ---------------------------------------------------------------------------
def nrm(v, fallback=(1.0, 0.0, 0.0)):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        return np.asarray(fallback, dtype=np.float64)
    return v / n


def hand_axes(joints):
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
    offset = np.zeros(3)
    return M, offset


class _View:
    def __init__(self, w, h, eye, target, fov_deg):
        fz = nrm(target - eye)
        rx = nrm(np.cross(fz, UPZ))
        uy = np.cross(rx, fz)
        self.Rv = np.stack([rx, uy, fz])
        self.t = -self.Rv @ eye
        self.eye = np.asarray(eye, dtype=np.float64)
        self.w, self.h = w, h
        self.f = 0.5 * h / math.tan(0.5 * math.radians(fov_deg))
        self.shift = np.zeros(2)

    def project(self, pts):
        c = np.asarray(pts, dtype=np.float64).reshape(-1, 3) @ self.Rv.T + self.t
        z = np.maximum(c[:, 2], 1e-6)
        return np.stack([0.5 * self.w + self.shift[0] + self.f * c[:, 0] / z,
                         0.5 * self.h + self.shift[1] - self.f * c[:, 1] / z], 1), c[:, 2]

    def matrix(self):
        """(4, 4) view matrix with the principal-point shift folded into row 3."""
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = self.Rv, self.t
        out[3, :2] = self.shift
        return out


def _ip(p):
    return (int(round(float(p[0]))), int(round(float(p[1]))))


class _Raster:
    """Draws on a supersampled canvas; text is placed in final-pane pixels times SS."""

    def __init__(self, width, height, box_lo, box_hi, centre, facing, azim_deg=40.0, elev_deg=22.0,
                 content=None):
        self.W, self.H = int(width), int(height)
        self.s = min(self.W / REF_PANE[0], self.H / REF_PANE[1])
        ss = SS
        self.lo, self.hi = np.asarray(box_lo, float), np.asarray(box_hi, float)
        f = nrm(np.asarray((facing[0], facing[1], 0.0)), (0.0, 1.0, 0.0))
        right = -nrm(np.cross(UPZ, f))
        azim, elev = math.radians(azim_deg), math.radians(elev_deg)
        d = math.cos(elev) * (math.cos(azim) * f + math.sin(azim) * right) + math.sin(elev) * UPZ
        lo = self.lo - np.asarray((0.05, 0.05, 0.0))
        hi = self.hi + np.asarray((0.0, 0.0, 0.15))
        corners = np.asarray([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        if content is not None and len(content):
            corners = np.vstack([corners, content])
        x0, x1 = 50 * self.s * ss, (self.W - 20 * self.s) * ss
        y0, y1 = 120 * self.s * ss, (self.H - 10 * self.s) * ss
        c = np.asarray(centre, float)
        dist = 2.0
        for _ in range(200):
            view = _View(self.W * ss, self.H * ss, c + dist * d, c, 30.0)
            uv = view.project(corners)[0]
            if np.ptp(uv[:, 0]) < (x1 - x0) and np.ptp(uv[:, 1]) < (y1 - y0):
                break
            dist *= 1.03
        view.shift = np.asarray((0.5 * (x0 + x1) - 0.5 * (uv[:, 0].min() + uv[:, 0].max()),
                                 0.5 * (y0 + y1) - 0.5 * (uv[:, 1].min() + uv[:, 1].max())))
        self.view = view
        self.bg = self._background()

    # -- primitives ------------------------------------------------------------
    def P(self, pts):
        return self.view.project(pts)[0]

    def th(self, px):
        return max(1, int(round(px * self.s * SS)))

    def seg(self, img, a, b, col, th):
        uv = self.P(np.asarray([a, b]))
        cv2.line(img, _ip(uv[0]), _ip(uv[1]), col, th, cv2.LINE_AA)

    def text(self, img, u, v, s, col, size, bold=False, anchor="la"):
        """Hershey text; `size` is the reference-pane pixel size of the approved labels."""
        scale = size * self.s * SS / 30.0
        thick = max(1, int(round((2.0 if bold else 1.0) * self.s * SS * (size / 14.0 if bold else 0.75))))
        (tw, tht), _ = cv2.getTextSize(s, FONT, scale, thick)
        x = u - {"l": 0.0, "m": 0.5 * tw, "r": float(tw)}[anchor[0]]
        y = v + {"a": float(tht), "m": 0.5 * tht, "s": 0.0}[anchor[1]]
        cv2.putText(img, s, _ip((x, y)), FONT, scale, col, thick, cv2.LINE_AA)

    # -- static background ----------------------------------------------------------
    def _background(self):
        ss = SS
        img = np.zeros((self.H * ss, self.W * ss, 3), np.uint8)
        lo, hi = self.lo, self.hi
        eye = self.view.eye
        xb = hi[0] if eye[0] < 0.5 * (lo[0] + hi[0]) else lo[0]      # far x wall
        yb = lo[1] if eye[1] > 0.5 * (lo[1] + hi[1]) else hi[1]      # far y wall
        xn, yn = lo[0] + hi[0] - xb, lo[1] + hi[1] - yb
        xs = np.arange(math.ceil(lo[0] / 0.25) * 0.25, hi[0] + 1e-9, 0.25)
        ys = np.arange(math.ceil(lo[1] / 0.25) * 0.25, hi[1] + 1e-9, 0.25)
        z0 = lo[2]
        zs = np.arange(z0, hi[2] + 1e-9, 0.2)
        th = max(1, ss // 2)
        for x in xs:
            self.seg(img, (x, lo[1], z0), (x, hi[1], z0), C_GRID, th)
            self.seg(img, (x, yb, z0), (x, yb, hi[2]), C_GRID, th)
        for y in ys:
            self.seg(img, (lo[0], y, z0), (hi[0], y, z0), C_GRID, th)
            self.seg(img, (xb, y, z0), (xb, y, hi[2]), C_GRID, th)
        for z in zs:
            self.seg(img, (lo[0], yb, z), (hi[0], yb, z), C_GRID, th)
            self.seg(img, (xb, lo[1], z), (xb, hi[1], z), C_GRID, th)
        sp = self.th(1.0)
        self.seg(img, (lo[0], yn, z0), (hi[0], yn, z0), C_SPINE, sp)        # X axis
        self.seg(img, (xn, lo[1], z0), (xn, hi[1], z0), C_SPINE, sp)        # Y axis
        zx, zy = xn, yb
        self.seg(img, (zx, zy, z0), (zx, zy, hi[2]), C_SPINE, sp)           # Z axis
        tick = 0.035
        sx, sy = np.sign(yn - yb), np.sign(xn - xb)
        for x in xs[::2]:
            self.seg(img, (x, yn, z0), (x, yn + sx * tick, z0), C_SPINE, sp)
            uv = self.P([(x, yn + sx * 3.2 * tick, z0)])[0]
            self.text(img, uv[0], uv[1], "%.2f" % x, C_LABEL, 10, anchor="mm")
        for y in ys[::2]:
            self.seg(img, (xn, y, z0), (xn + sy * tick, y, z0), C_SPINE, sp)
            uv = self.P([(xn + sy * 3.2 * tick, y, z0)])[0]
            self.text(img, uv[0], uv[1], "%.2f" % y, C_LABEL, 10, anchor="mm")
        for z in zs:
            uv = self.P([(zx, zy, z)])[0]
            cv2.line(img, _ip(uv), _ip(uv - (10 * self.s * ss, 0)), C_SPINE, sp, cv2.LINE_AA)
            self.text(img, uv[0] - 14 * self.s * ss, uv[1], "%.2f" % z, C_LABEL, 10, anchor="rm")
        uv = self.P([(0.5 * (lo[0] + hi[0]), yn + sx * 9 * tick, z0)])[0]
        self.text(img, uv[0], uv[1], "X (m)", C_AXIS_LABEL, 13, anchor="mm")
        uv = self.P([(xn + sy * 9 * tick, 0.5 * (lo[1] + hi[1]), z0)])[0]
        self.text(img, uv[0], uv[1], "Y (m)", C_AXIS_LABEL, 13, anchor="mm")
        uv = self.P([(zx, zy, hi[2] + 0.08)])[0]
        self.text(img, uv[0], uv[1], "Z (m)", C_AXIS_LABEL, 13, anchor="mm")
        origin = np.asarray((zx + 0.12 * np.sign(xb - xn), zy + 0.12 * np.sign(yn - yb), z0))
        self.triad(img, origin, np.eye(3), 0.18, "", world=True)
        return img

    # -- dynamic objects ----------------------------------------------------------
    def triad(self, img, o, R, L, prefix, world=False):
        uv0 = self.P(o[None])[0]
        for k, name in enumerate("XYZ"):
            uv1 = self.P((o + L * R[:, k])[None])[0]
            if world:
                cv2.arrowedLine(img, _ip(uv0), _ip(uv1), AX[k], self.th(1.5), cv2.LINE_AA, tipLength=0.06)
            else:
                cv2.line(img, _ip(uv0), _ip(uv1), AX[k], self.th(1.6), cv2.LINE_AA)
            d = nrm(uv1 - uv0, (1.0, 0.0)) * 7 * self.s * SS
            self.text(img, uv1[0] + d[0], uv1[1] + d[1], prefix + name, AX[k], 10 if world else 9,
                      bold=not world, anchor="mm")

    def camera(self, img, C, R, s=0.06):
        hw, hh, dz = s, 0.75 * s, 1.3 * s
        back = np.asarray([[-hw, -hh, -0.5 * dz], [hw, -hh, -0.5 * dz], [hw, hh, -0.5 * dz], [-hw, hh, -0.5 * dz]])
        front = back * np.asarray((0.55, 0.55, 1.0)) + np.asarray((0.0, 0.0, dz))
        uv = self.P(C + np.vstack([back, front]) @ R.T)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(img, _ip(uv[a]), _ip(uv[b]), C_CAM, self.th(1.7), cv2.LINE_AA)
        a, b = self.P(np.asarray([C, C + 0.20 * R[:, 2]]))
        cv2.arrowedLine(img, _ip(a), _ip(b), C_GAZE, self.th(2.2), cv2.LINE_AA, tipLength=0.3)
        self.triad(img, C, R, 0.08, "C-")

    def hand(self, img, joints, verts=None, faces=None, prefix=""):
        if verts is not None and faces is not None:
            uv = self.P(verts)
            tri = np.rint(uv[np.asarray(faces)]).astype(np.int32)
            layer = img.copy()
            for t in tri:                       # one colour: painter order is irrelevant
                cv2.fillConvexPoly(layer, t, C_HAND_MESH, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.75, img, 0.25, 0, img)
        uj = self.P(joints)
        for a, b in HAND_EDGES:
            cv2.line(img, _ip(uj[a]), _ip(uj[b]), C_HAND, self.th(1.3), cv2.LINE_AA)
        r = self.th(1.5)
        for p in uj:
            cv2.circle(img, _ip(p), r, C_HAND_J, -1, cv2.LINE_AA)
        self.triad(img, joints[0], hand_axes(joints), 0.07, prefix)

    def finish(self, img):
        return cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# public pane
# ---------------------------------------------------------------------------
class BodyPane:
    """Measured camera/hand pane with explicit unavailable body completion.

    Inputs retain their product-world coordinates. No missing pose or hand is
    filled from a neighbouring frame, and no anatomical dimensions are assumed.
    """

    def __init__(self, poses, pose_valid, joints, up, fps, size):
        poses = np.asarray(poses, dtype=np.float64)
        valid = np.asarray(pose_valid, dtype=bool) & np.isfinite(poses).all(axis=(1, 2))
        self.n = len(poses)
        self.pose_valid = valid
        self.up = nrm(up, (0.0, -1.0, 0.0))
        self.M, self.offset = display_frame(poses, valid, self.up)
        self.width, self.height = int(size[0]), int(size[1])
        self.centres = self.p(poses[:, :3, 3])
        self.rotations = np.einsum("ij,njk->nik", self.M, poses[:, :3, :3])
        chunks = [self.centres[valid]]
        for rows in joints:
            points = self.p(np.asarray(rows, dtype=np.float64).reshape(-1, 3))
            chunks.append(points[np.isfinite(points).all(axis=1)])
        content = np.vstack(chunks)
        if not len(content):
            content = np.zeros((1, 3))
        lo, hi = content.min(axis=0) - 0.15, content.max(axis=0) + 0.15
        centre = 0.5 * (lo + hi)
        half = np.maximum(0.25, 0.5 * (hi - lo))
        self.raster = _Raster(self.width, self.height, centre - half, centre + half,
                              centre, (0.0, 1.0, 0.0), content=content)

    def p(self, pts):
        """Product-world points -> display world."""
        return np.asarray(pts, dtype=np.float64) @ self.M.T + self.offset

    @property
    def view_matrix(self):
        return self.raster.view.matrix()

    def render(self, index, joints=(None, None), meshes=(None, None), faces=(None, None)):
        """BGR uint8 (height, width, 3) pane for frame `index` (0-based).

        joints: this frame's (21, 3) product-world joints per side (None/NaN: no hand);
        meshes/faces: the main renderer's MANO surface for that hand, when it built one.
        """
        ras = self.raster
        img = ras.bg.copy()
        s = ras.s
        if self.pose_valid[index]:
            ras.camera(img, self.centres[index], self.rotations[index])
        for side in range(2):
            J = joints[side]
            if J is None or np.asarray(J).shape != (21, 3) or not np.isfinite(J).all():
                continue
            Jd = self.p(J)
            verts = self.p(meshes[side]) if meshes[side] is not None else None
            ras.hand(img, Jd, verts, faces[side], "L-" if side == 0 else "R-")
        out = ras.finish(img)
        self._counter(out, index)
        cv2.putText(out, "Body unavailable: no measured joints", _ip((18 * s, 108 * s)),
                    FONT, 0.65 * s, (0, 215, 255), max(1, int(round(2 * s))), cv2.LINE_AA)
        if not self.pose_valid[index]:
            cv2.putText(out, "Camera pose unavailable", _ip((18 * s, 132 * s)),
                        FONT, 0.6 * s, (0, 215, 255), max(1, int(round(2 * s))), cv2.LINE_AA)
        return out

    def _counter(self, img, index):
        s = self.raster.s
        cv2.putText(img, "frame %d" % (index + 1), _ip((18 * s, 84 * s)), FONT, 0.7 * s,
                    C_COUNTER, max(1, int(round(2 * s))), cv2.LINE_AA)
