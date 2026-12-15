"""Pure-stdlib safe IMU validator and parser for ``wsyz-imu-npz/v1`` and ``anneal-imu/v1``.

Zero heavy runtime dependencies (no numpy, no pickle). Python 3.8+ compatible.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import zipfile

from .transport import ClientError

IMU_NPZ_SCHEMA = "wsyz-imu-npz/v1"
IMU_JSON_SCHEMA = "anneal-imu/v1"
SUPPORTED_IMU_FORMATS: Tuple[str, str] = (IMU_NPZ_SCHEMA, IMU_JSON_SCHEMA)

MAX_IMU_COMPRESSED_BYTES = 16 * 1024 * 1024
MAX_IMU_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_ZIP_MEMBERS = 64
MAX_NPY_HEADER_BYTES = 64 * 1024
MAX_ANNEAL_IMU_DURATION_SECONDS = 3600.0
MAX_ANNEAL_IMU_INFERRED_FRAMES = 54_000
_READ_CHUNK_BYTES = 64 * 1024

GRAVITY_HARD_MIN_M_S2 = 5.0
GRAVITY_HARD_MAX_M_S2 = 20.0
GRAVITY_WARN_MIN_M_S2 = 9.67
GRAVITY_WARN_MAX_M_S2 = 9.88
GRAVITY_INVERTED_FY_MIN_M_S2 = 5.0
GRAVITY_INVERTED_RATIO_MIN = 0.5

_ROTATION_ABS_TOL = 1e-5
_COVERAGE_TOL_S = 1e-6
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NPY_MAGIC = b"\x93NUMPY"
_UNICODE_DESCR_RE = re.compile(r"^([<>=|]?)U(\d+)$")
_BYTES_DESCR_RE = re.compile(r"^([<>=|]?)[Sa](\d+)$")
_FLOAT_DESCR_MAP: Dict[str, Tuple[str, int]] = {
    "<f8": ("<d", 8),
    ">f8": (">d", 8),
    "=f8": ("=d", 8),
    "f8": ("=d", 8),
    "<f4": ("<f", 4),
    ">f4": (">f", 4),
    "=f4": ("=f", 4),
    "f4": ("=f", 4),
}


class ImuValidationError(ClientError):
    """Fail-closed local IMU validation error (subclass of ClientError)."""

    def __init__(self, message: str, *, code: str = "invalid_imu") -> None:
        super().__init__(message, code=code)


@dataclass(frozen=True)
class ParsedNpyHeader:
    descr: Any
    fortran_order: bool
    shape: Tuple[int, ...]
    data_offset: int


@dataclass(frozen=True)
class ValidatedImuFile:
    schema: str
    path: Path
    size_bytes: int
    sha256: str
    content_type: str
    filename: str
    summary: Dict[str, Any]


def _descr_contains_object(descr: Any) -> bool:
    if isinstance(descr, str):
        return descr.lstrip("<>=|").startswith("O")
    if isinstance(descr, list):
        for item in descr:
            if not isinstance(item, tuple) or len(item) < 2:
                return True
            if _descr_contains_object(item[1]):
                return True
        return False
    return True


def parse_npy_header(data: bytes, *, member_name: str = "<memory>") -> ParsedNpyHeader:
    """Parse a NumPy ``.npy`` v1.0/v2.0/v3.0 header without numpy or pickle."""
    if len(data) < 10 or data[:6] != _NPY_MAGIC:
        raise ImuValidationError(f"{member_name}: invalid .npy magic header", code="invalid_imu")
    major, minor = data[6], data[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack("<H", data[8:10])[0]
        header_start = 10
        encoding = "latin1"
    elif (major, minor) == (2, 0):
        if len(data) < 12:
            raise ImuValidationError(
                f"{member_name}: truncated .npy v2.0 header", code="invalid_imu"
            )
        header_len = struct.unpack("<I", data[8:12])[0]
        header_start = 12
        encoding = "latin1"
    elif (major, minor) == (3, 0):
        if len(data) < 12:
            raise ImuValidationError(
                f"{member_name}: truncated .npy v3.0 header", code="invalid_imu"
            )
        header_len = struct.unpack("<I", data[8:12])[0]
        header_start = 12
        encoding = "utf-8"
    else:
        raise ImuValidationError(
            f"{member_name}: unsupported .npy version {major}.{minor}", code="invalid_imu"
        )

    if header_len == 0 or header_len > MAX_NPY_HEADER_BYTES:
        raise ImuValidationError(
            f"{member_name}: .npy header length out of bounds", code="invalid_imu"
        )
    data_offset = header_start + header_len
    if data_offset > len(data):
        raise ImuValidationError(
            f"{member_name}: truncated .npy header payload", code="invalid_imu"
        )
    try:
        header = ast.literal_eval(data[header_start:data_offset].decode(encoding).strip())
    except (UnicodeError, SyntaxError, ValueError, TypeError) as exc:
        raise ImuValidationError(
            f"{member_name}: malformed .npy header dict", code="invalid_imu"
        ) from exc

    if not isinstance(header, dict) or set(header.keys()) != {"descr", "fortran_order", "shape"}:
        raise ImuValidationError(
            f"{member_name}: .npy header missing required keys", code="invalid_imu"
        )
    descr = header["descr"]
    if _descr_contains_object(descr):
        raise ImuValidationError(
            f"{member_name}: object/pickle arrays are forbidden in IMU archives",
            code="imu_pickle_forbidden",
        )
    fortran_order = header["fortran_order"]
    if not isinstance(fortran_order, bool):
        raise ImuValidationError(
            f"{member_name}: .npy fortran_order must be bool", code="invalid_imu"
        )
    raw_shape = header["shape"]
    if not isinstance(raw_shape, tuple) or any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in raw_shape
    ):
        raise ImuValidationError(
            f"{member_name}: .npy shape must be a tuple of non-negative ints", code="invalid_imu"
        )
    return ParsedNpyHeader(
        descr=descr,
        fortran_order=fortran_order,
        shape=tuple(int(dim) for dim in raw_shape),
        data_offset=data_offset,
    )


def _parse_float_1d(data: bytes, *, member_name: str) -> List[float]:
    hdr = parse_npy_header(data, member_name=member_name)
    if not isinstance(hdr.descr, str) or hdr.descr not in _FLOAT_DESCR_MAP:
        raise ImuValidationError(
            f"{member_name}: expected float64/float32 array, got {hdr.descr!r}", code="invalid_imu"
        )
    if len(hdr.shape) != 1:
        raise ImuValidationError(
            f"{member_name}: expected 1D array, got shape {hdr.shape}", code="invalid_imu"
        )
    count = hdr.shape[0]
    fmt_char, itemsize = _FLOAT_DESCR_MAP[hdr.descr]
    payload = data[hdr.data_offset :]
    expected_bytes = count * itemsize
    if len(payload) != expected_bytes:
        raise ImuValidationError(
            f"{member_name}: payload length {len(payload)} != expected {expected_bytes}",
            code="invalid_imu",
        )
    endian, code_char = fmt_char[0], fmt_char[1]
    values = list(struct.unpack(f"{endian}{count}{code_char}", payload))
    if any(not math.isfinite(v) for v in values):
        raise ImuValidationError(
            f"{member_name}: array contains non-finite NaN/Inf values", code="invalid_imu"
        )
    return values


def _parse_float_2d_cols4(
    data: bytes, *, member_name: str
) -> List[Tuple[float, float, float, float]]:
    hdr = parse_npy_header(data, member_name=member_name)
    if not isinstance(hdr.descr, str) or hdr.descr not in _FLOAT_DESCR_MAP:
        raise ImuValidationError(
            f"{member_name}: expected float64/float32 array, got {hdr.descr!r}", code="invalid_imu"
        )
    if len(hdr.shape) != 2 or hdr.shape[1] != 4:
        raise ImuValidationError(
            f"{member_name}: expected 2D (N, 4) array, got shape {hdr.shape}", code="invalid_imu"
        )
    rows = hdr.shape[0]
    fmt_char, itemsize = _FLOAT_DESCR_MAP[hdr.descr]
    payload = data[hdr.data_offset :]
    expected_bytes = rows * 4 * itemsize
    if len(payload) != expected_bytes:
        raise ImuValidationError(
            f"{member_name}: payload length {len(payload)} != expected {expected_bytes}",
            code="invalid_imu",
        )
    endian, code_char = fmt_char[0], fmt_char[1]
    flat = struct.unpack(f"{endian}{rows * 4}{code_char}", payload)
    if any(not math.isfinite(v) for v in flat):
        raise ImuValidationError(
            f"{member_name}: array contains non-finite NaN/Inf values", code="invalid_imu"
        )
    if hdr.fortran_order:
        return [
            (flat[i], flat[rows + i], flat[2 * rows + i], flat[3 * rows + i]) for i in range(rows)
        ]
    return [
        (flat[4 * i], flat[4 * i + 1], flat[4 * i + 2], flat[4 * i + 3]) for i in range(rows)
    ]


def _parse_scalar_unicode(data: bytes, *, member_name: str) -> str:
    hdr = parse_npy_header(data, member_name=member_name)
    if hdr.shape != ():
        raise ImuValidationError(
            f"{member_name}: expected 0D scalar string, got shape {hdr.shape}", code="invalid_imu"
        )
    if not isinstance(hdr.descr, str):
        raise ImuValidationError(
            f"{member_name}: expected Unicode scalar string", code="invalid_imu"
        )
    payload = data[hdr.data_offset :]
    u_match = _UNICODE_DESCR_RE.fullmatch(hdr.descr)
    if u_match is not None:
        endian_prefix, char_count_s = u_match.groups()
        char_count = int(char_count_s)
        if len(payload) != char_count * 4:
            raise ImuValidationError(
                f"{member_name}: payload length {len(payload)} != expected {char_count * 4}",
                code="invalid_imu",
            )
        encoding = "utf-32-be" if endian_prefix == ">" else "utf-32-le"
        try:
            return payload.decode(encoding).rstrip("\x00")
        except UnicodeError as exc:
            raise ImuValidationError(
                f"{member_name}: invalid UTF-32 string payload", code="invalid_imu"
            ) from exc
    s_match = _BYTES_DESCR_RE.fullmatch(hdr.descr)
    if s_match is not None:
        byte_count = int(s_match.group(2))
        if len(payload) != byte_count:
            raise ImuValidationError(
                f"{member_name}: payload length {len(payload)} != expected {byte_count}",
                code="invalid_imu",
            )
        try:
            return payload.rstrip(b"\x00").decode("utf-8")
        except UnicodeError as exc:
            raise ImuValidationError(
                f"{member_name}: invalid UTF-8 string payload", code="invalid_imu"
            ) from exc
    raise ImuValidationError(
        f"{member_name}: expected 0D Unicode string (<U...), got {hdr.descr!r}",
        code="invalid_imu",
    )


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ImuValidationError(f"{name} must be finite numeric", code="invalid_imu")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ImuValidationError(
            f"{name} must be finite numeric", code="invalid_imu"
        ) from None
    if not math.isfinite(num):
        raise ImuValidationError(f"{name} must be finite numeric", code="invalid_imu")
    return num


def _validate_rotation_3x3(matrix: Any, name: str) -> List[List[float]]:
    if (
        not isinstance(matrix, list)
        or len(matrix) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
    ):
        raise ImuValidationError(f"{name} must be a 3x3 matrix", code="invalid_imu")
    r = [[_finite_number(v, name) for v in row] for row in matrix]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            if not math.isclose(dot, 1.0 if i == j else 0.0, rel_tol=0.0, abs_tol=_ROTATION_ABS_TOL):
                raise ImuValidationError(
                    f"{name} must be an orthonormal proper rotation matrix", code="invalid_imu"
                )
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    if not math.isclose(det, 1.0, rel_tol=0.0, abs_tol=_ROTATION_ABS_TOL):
        raise ImuValidationError(
            f"{name} must be a proper rotation matrix with det=+1", code="invalid_imu"
        )
    return r


def _extract_valid_rotation_3x3(matrix: Any) -> Optional[List[List[float]]]:
    if not isinstance(matrix, list) or len(matrix) not in (3, 4):
        return None
    if any(not isinstance(row, list) or len(row) not in (3, 4) for row in matrix[:3]):
        return None
    top3 = [[row[c] for c in range(3)] for row in matrix[:3]]
    try:
        return _validate_rotation_3x3(top3, "rotation")
    except ImuValidationError:
        return None


def _maybe_gravity_inversion_warning(
    rot: Optional[List[List[float]]],
    acc_xyz: Sequence[Tuple[float, float, float]],
    acc_norm_median: float,
) -> Optional[Dict[str, str]]:
    """Emit a non-blocking warning when camera +Y sees strong positive specific force."""
    if (
        rot is None
        or not acc_xyz
        or not math.isfinite(acc_norm_median)
        or acc_norm_median <= 0.0
    ):
        return None
    r10, r11, r12 = rot[1][0], rot[1][1], rot[1][2]
    fy_vals = [r10 * ax + r11 * ay + r12 * az for ax, ay, az in acc_xyz]
    fy_median = float(statistics.median(fy_vals))
    fy_ratio = fy_median / acc_norm_median
    if fy_median > GRAVITY_INVERTED_FY_MIN_M_S2 and fy_ratio > GRAVITY_INVERTED_RATIO_MIN:
        return {
            "code": "imu_gravity_inverted",
            "severity": "warning",
            "field": "imu.acc",
            "message": (
                f"Median accelerometer specific force in camera +Y is +{fy_median:.2f} m/s^2 "
                f"(norm ratio {fy_ratio:.2f}), which indicates the camera may be mounted "
                "upside-down (180 deg) under standard specific-force convention "
                "(+Y down expects negative fy). Verify video upright orientation and "
                "camera-IMU extrinsics."
            ),
        }
    return None


def _validate_calib_info(raw_text: str) -> Tuple[Dict[str, Any], float, Dict[str, float]]:
    try:
        calib = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        raise ImuValidationError(
            "calib_info.npy must contain valid JSON", code="invalid_imu"
        ) from exc
    if not isinstance(calib, dict):
        raise ImuValidationError("calib_info.npy JSON must be an object", code="invalid_imu")
    for key in ("R_imu_to_head", "clock_offset_s", "clock_rate", "nominal_rate_hz"):
        if key not in calib:
            raise ImuValidationError(
                f"calib_info missing required field {key}", code="invalid_imu"
            )
    _validate_rotation_3x3(calib["R_imu_to_head"], "calib_info.R_imu_to_head")
    _finite_number(calib["clock_offset_s"], "calib_info.clock_offset_s")
    clock_rate = _finite_number(calib["clock_rate"], "calib_info.clock_rate")
    if clock_rate <= 0:
        raise ImuValidationError(
            "calib_info.clock_rate must be positive finite", code="invalid_imu"
        )

    raw_nom = calib["nominal_rate_hz"]
    if isinstance(raw_nom, dict):
        if "gyro" not in raw_nom or "acc" not in raw_nom:
            raise ImuValidationError(
                "calib_info.nominal_rate_hz dict must contain gyro and acc", code="invalid_imu"
            )
        gyro_nom = _finite_number(raw_nom["gyro"], "calib_info.nominal_rate_hz.gyro")
        acc_nom = _finite_number(raw_nom["acc"], "calib_info.nominal_rate_hz.acc")
        if gyro_nom <= 0 or acc_nom <= 0:
            raise ImuValidationError(
                "calib_info.nominal_rate_hz values must be positive finite", code="invalid_imu"
            )
        return calib, gyro_nom, {"gyro": gyro_nom, "acc": acc_nom}
    nom = _finite_number(raw_nom, "calib_info.nominal_rate_hz")
    if nom <= 0:
        raise ImuValidationError(
            "calib_info.nominal_rate_hz must be positive finite", code="invalid_imu"
        )
    return calib, nom, {"gyro": nom, "acc": nom}


def _read_npz_members_bounded(raw: bytes) -> Dict[str, bytes]:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise ImuValidationError("imu.npz payload must be non-empty bytes", code="invalid_imu")
    if len(raw) > MAX_IMU_COMPRESSED_BYTES:
        raise ImuValidationError(
            f"imu.npz exceeds {MAX_IMU_COMPRESSED_BYTES} byte compressed limit",
            code="imu_too_large",
        )
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), mode="r")
    except zipfile.BadZipFile as exc:
        raise ImuValidationError(
            "imu.npz is not a valid ZIP archive", code="invalid_imu"
        ) from exc

    members: Dict[str, bytes] = {}
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ImuValidationError(
                f"imu.npz contains too many archive members ({len(infos)} > {MAX_ZIP_MEMBERS})",
                code="imu_too_large",
            )
        declared_total = 0
        for info in infos:
            name = info.filename
            if not name or "/" in name or "\\" in name or name in members:
                raise ImuValidationError(
                    f"imu.npz contains invalid or duplicate member name {name!r}",
                    code="invalid_imu",
                )
            declared_total += max(0, info.file_size)
            if declared_total > MAX_IMU_UNCOMPRESSED_BYTES:
                raise ImuValidationError(
                    f"imu.npz decompressed size exceeds {MAX_IMU_UNCOMPRESSED_BYTES} bytes",
                    code="imu_too_large",
                )
            members[name] = b""

        actual_total = 0
        for info in infos:
            buf = bytearray()
            try:
                with zf.open(info, "r") as stream:
                    while True:
                        chunk = stream.read(_READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        actual_total += len(chunk)
                        if actual_total > MAX_IMU_UNCOMPRESSED_BYTES:
                            raise ImuValidationError(
                                "imu.npz decompressed size exceeds "
                                f"{MAX_IMU_UNCOMPRESSED_BYTES} bytes",
                                code="imu_too_large",
                            )
                        buf.extend(chunk)
            except ImuValidationError:
                raise
            except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, ValueError) as exc:
                raise ImuValidationError(
                    f"imu.npz failed to decompress member {info.filename}", code="invalid_imu"
                ) from exc
            members[info.filename] = bytes(buf)

    for name, payload in members.items():
        if name.endswith(".npy"):
            parse_npy_header(payload, member_name=name)

    return members


def parse_imu_npz(raw: bytes) -> Dict[str, Any]:
    """Parse and validate a ``wsyz-imu-npz/v1`` archive without numpy or pickle."""
    members = _read_npz_members_bounded(raw)
    required = ("t.npy", "gyro.npy", "acc.npy", "calib_info.npy")
    missing = [name for name in required if name not in members]
    if missing:
        raise ImuValidationError(
            f"imu.npz missing required members: {', '.join(missing)}", code="invalid_imu"
        )

    t = _parse_float_1d(members["t.npy"], member_name="t.npy")
    if len(t) < 2:
        raise ImuValidationError("t.npy must contain at least 2 timestamps", code="invalid_imu")
    for idx in range(len(t) - 1):
        if not (t[idx + 1] > t[idx]):
            raise ImuValidationError(
                "t.npy timestamps must be strictly increasing", code="invalid_imu"
            )

    gyro = _parse_float_2d_cols4(members["gyro.npy"], member_name="gyro.npy")
    if len(gyro) < 2:
        raise ImuValidationError("gyro.npy must contain at least 2 rows", code="invalid_imu")
    for idx in range(len(gyro) - 1):
        if gyro[idx + 1][0] < gyro[idx][0]:
            raise ImuValidationError(
                "gyro.npy timestamps must be non-decreasing", code="invalid_imu"
            )

    acc = _parse_float_2d_cols4(members["acc.npy"], member_name="acc.npy")
    if len(acc) < 2:
        raise ImuValidationError("acc.npy must contain at least 2 rows", code="invalid_imu")
    for idx in range(len(acc) - 1):
        if acc[idx + 1][0] < acc[idx][0]:
            raise ImuValidationError(
                "acc.npy timestamps must be non-decreasing", code="invalid_imu"
            )

    calib_text = _parse_scalar_unicode(members["calib_info.npy"], member_name="calib_info.npy")
    calib_info, nominal_rate_hz, nominal_rates = _validate_calib_info(calib_text)

    pos_dts = [
        gyro[i + 1][0] - gyro[i][0]
        for i in range(len(gyro) - 1)
        if gyro[i + 1][0] > gyro[i][0]
    ]
    if not pos_dts:
        raise ImuValidationError(
            "gyro.npy timestamps must span a positive duration", code="invalid_imu"
        )
    median_dt = statistics.median(pos_dts)
    if not math.isfinite(median_dt) or median_dt <= 0.0:
        raise ImuValidationError(
            "gyro.npy median sample interval must be positive", code="invalid_imu"
        )
    measured_rate_hz = 1.0 / median_dt

    t_start = t[0]
    t_end = t[-1]
    if gyro[0][0] > t_start + _COVERAGE_TOL_S or gyro[-1][0] < t_end - _COVERAGE_TOL_S:
        raise ImuValidationError(
            f"gyro timestamps [{gyro[0][0]:.6f}, {gyro[-1][0]:.6f}] do not cover video "
            f"[{t_start:.6f}, {t_end:.6f}]",
            code="imu_coverage_insufficient",
        )
    if acc[0][0] > t_start + _COVERAGE_TOL_S or acc[-1][0] < t_end - _COVERAGE_TOL_S:
        raise ImuValidationError(
            f"acc timestamps [{acc[0][0]:.6f}, {acc[-1][0]:.6f}] do not cover video "
            f"[{t_start:.6f}, {t_end:.6f}]",
            code="imu_coverage_insufficient",
        )

    acc_norms = [math.hypot(r[1], r[2], r[3]) for r in acc]
    acc_norm_median = float(statistics.median(acc_norms))
    if acc_norm_median < GRAVITY_HARD_MIN_M_S2 or acc_norm_median > GRAVITY_HARD_MAX_M_S2:
        raise ImuValidationError(
            f"accelerometer norm median {acc_norm_median:.3f} m/s^2 is outside valid SI gravity "
            f"range [{GRAVITY_HARD_MIN_M_S2}, {GRAVITY_HARD_MAX_M_S2}] (expected m/s^2, not g)",
            code="imu_unit_invalid",
        )

    warnings: List[Dict[str, str]] = []
    if acc_norm_median < GRAVITY_WARN_MIN_M_S2 or acc_norm_median > GRAVITY_WARN_MAX_M_S2:
        warnings.append(
            {
                "code": "imu_gravity_norm_drift",
                "severity": "warning",
                "field": "imu.acc",
                "message": (
                    f"Accelerometer gravity norm median ({acc_norm_median:.3f} m/s^2) is outside "
                    f"nominal [{GRAVITY_WARN_MIN_M_S2}, {GRAVITY_WARN_MAX_M_S2}] m/s^2."
                ),
            }
        )
    if len(gyro) != len(acc):
        warnings.append(
            {
                "code": "imu_sample_count_mismatch",
                "severity": "warning",
                "field": "imu",
                "message": (
                    f"Gyro sample count ({len(gyro)}) differs from accelerometer sample count "
                    f"({len(acc)}); pair samples by timestamp rather than row index."
                ),
            }
        )
    cam_rot = _extract_valid_rotation_3x3(
        calib_info.get("T_camera_imu")
    ) or _extract_valid_rotation_3x3(calib_info.get("R_imu_to_head"))
    grav_inv_warn = _maybe_gravity_inversion_warning(
        cam_rot,
        [(r[1], r[2], r[3]) for r in acc],
        acc_norm_median,
    )
    if grav_inv_warn is not None:
        warnings.append(grav_inv_warn)

    has_negative_timestamps = t_start < 0.0 or gyro[0][0] < 0.0 or acc[0][0] < 0.0
    lead_s = t_start - max(gyro[0][0], acc[0][0])
    tail_s = min(gyro[-1][0], acc[-1][0]) - t_end

    summary: Dict[str, Any] = {
        "schema": IMU_NPZ_SCHEMA,
        "measured_rate_hz": measured_rate_hz,
        "nominal_rate_hz": nominal_rate_hz,
        "nominal_rates_hz": nominal_rates,
        "gyro_samples": len(gyro),
        "acc_samples": len(acc),
        "video_frames": len(t),
        "has_negative_timestamps": has_negative_timestamps,
        "acc_norm_median": acc_norm_median,
        "t_start": t_start,
        "t_end": t_end,
        "lead_s": lead_s,
        "tail_s": tail_s,
        "clock_offset_s": float(calib_info["clock_offset_s"]),
        "clock_rate": float(calib_info["clock_rate"]),
        "warnings": warnings,
    }
    return {
        "t": t,
        "gyro": gyro,
        "acc": acc,
        "calib_info": calib_info,
        "calib_info_text": calib_text,
        "extra_members": {
            k: v
            for k, v in members.items()
            if k not in ("t.npy", "gyro.npy", "acc.npy", "calib_info.npy")
        },
        "summary": summary,
    }


def validate_imu_npz(raw: bytes) -> Dict[str, Any]:
    """Validate a ``wsyz-imu-npz/v1`` archive and return its structured summary."""
    return dict(parse_imu_npz(raw)["summary"])


def _validate_imu_json(raw: bytes) -> Dict[str, Any]:
    if len(raw) > MAX_IMU_COMPRESSED_BYTES:
        raise ImuValidationError("imu JSON exceeds 16 MiB", code="imu_too_large")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ImuValidationError(
            f"imu must contain a finite UTF-8 JSON object: {exc}", code="invalid_imu"
        ) from exc
    if not isinstance(doc, dict):
        raise ImuValidationError("imu JSON must be an object", code="invalid_imu")
    required_keys = {
        "schema",
        "timestamp_unit",
        "accelerometer_unit",
        "gyroscope_unit",
        "accelerometer_semantics",
        "imu_frame",
        "camera_frame",
        "T_camera_imu",
        "camera_clock_offset_seconds",
        "max_gap_seconds",
        "provenance",
        "samples",
    }
    if set(doc.keys()) != required_keys:
        raise ImuValidationError(
            "anneal-imu/v1 JSON is missing required fields or has unexpected keys",
            code="invalid_imu",
        )
    if doc["schema"] != IMU_JSON_SCHEMA or doc["timestamp_unit"] != "seconds":
        raise ImuValidationError(
            "imu schema must be anneal-imu/v1 and timestamp_unit seconds", code="invalid_imu"
        )
    if doc["accelerometer_unit"] not in ("m/s^2", "g"):
        raise ImuValidationError("accelerometer_unit must be m/s^2 or g", code="invalid_imu")
    if doc["gyroscope_unit"] not in ("rad/s", "deg/s"):
        raise ImuValidationError("gyroscope_unit must be rad/s or deg/s", code="invalid_imu")
    if doc["accelerometer_semantics"] != "specific_force":
        raise ImuValidationError(
            "accelerometer_semantics must be specific_force", code="invalid_imu"
        )
    if not isinstance(doc["imu_frame"], str) or not doc["imu_frame"].strip():
        raise ImuValidationError("imu_frame must be a non-empty string", code="invalid_imu")
    if doc["camera_frame"] != "opencv":
        raise ImuValidationError("camera_frame must be opencv", code="invalid_imu")
    offset = _finite_number(doc["camera_clock_offset_seconds"], "camera_clock_offset_seconds")
    gap = _finite_number(doc["max_gap_seconds"], "max_gap_seconds")
    if not (0 < gap <= 0.25):
        raise ImuValidationError("max_gap_seconds must be in (0, 0.25]", code="invalid_imu")

    transform = doc["T_camera_imu"]
    if (
        not isinstance(transform, list)
        or len(transform) != 4
        or any(not isinstance(row, list) or len(row) != 4 for row in transform)
    ):
        raise ImuValidationError("T_camera_imu must be a rigid 4x4 transform", code="invalid_imu")
    t_mat = [[_finite_number(v, "T_camera_imu") for v in row] for row in transform]
    _validate_rotation_3x3([row[:3] for row in t_mat[:3]], "T_camera_imu[:3,:3]")
    if any(abs(v - expected) > 1e-8 for v, expected in zip(t_mat[3], (0.0, 0.0, 0.0, 1.0))):
        raise ImuValidationError(
            "T_camera_imu bottom row must be [0, 0, 0, 1]", code="invalid_imu"
        )

    prov = doc["provenance"]
    if not isinstance(prov, dict) or set(prov.keys()) != {"source_id", "source_sha256"}:
        raise ImuValidationError(
            "provenance must contain source_id and source_sha256", code="invalid_imu"
        )
    if (
        not isinstance(prov["source_id"], str)
        or not prov["source_id"].strip()
        or not isinstance(prov["source_sha256"], str)
        or not _SHA256_RE.fullmatch(prov["source_sha256"])
    ):
        raise ImuValidationError("provenance fields are invalid", code="invalid_imu")

    samples = doc["samples"]
    if not isinstance(samples, list) or len(samples) < 2 or len(samples) > 100_000:
        raise ImuValidationError("samples must contain 2..100000 items", code="invalid_imu")
    times: List[float] = []
    acc_xyz: List[Tuple[float, float, float]] = []
    acc_norms: List[float] = []
    acc_scale = 9.80665 if doc["accelerometer_unit"] == "g" else 1.0
    for idx, sample in enumerate(samples):
        if (
            not isinstance(sample, dict)
            or set(sample.keys()) != {"timestamp_seconds", "accelerometer", "gyroscope"}
        ):
            raise ImuValidationError(f"samples[{idx}] has invalid keys", code="invalid_imu")
        ts = _finite_number(sample["timestamp_seconds"], f"samples[{idx}].timestamp_seconds")
        vt = ts + offset
        if not math.isfinite(vt) or (times and vt <= times[-1]):
            raise ImuValidationError(
                "IMU timestamps after clock offset must be finite and strictly increasing",
                code="invalid_imu",
            )
        times.append(vt)
        acc = sample["accelerometer"]
        gyro = sample["gyroscope"]
        if (
            not isinstance(acc, list)
            or len(acc) != 3
            or not isinstance(gyro, list)
            or len(gyro) != 3
        ):
            raise ImuValidationError(
                f"samples[{idx}] accelerometer and gyroscope must have 3 components",
                code="invalid_imu",
            )
        ax, ay, az = (_finite_number(v, "accelerometer") * acc_scale for v in acc)
        for v in gyro:
            _finite_number(v, "gyroscope")
        acc_xyz.append((ax, ay, az))
        acc_norms.append(math.hypot(ax, ay, az))

    span = times[-1] - times[0]
    if (
        not math.isfinite(span)
        or span <= 0.0
        or times[-1] <= 0.0
        or times[-1] > MAX_ANNEAL_IMU_DURATION_SECONDS
        or span > MAX_ANNEAL_IMU_DURATION_SECONDS
    ):
        raise ImuValidationError(
            f"anneal-imu/v1 timeline [{times[0]}, {times[-1]}] exceeds bounded "
            f"duration limit ({MAX_ANNEAL_IMU_DURATION_SECONDS:.0f}s)",
            code="imu_invalid",
        )
    dts = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    measured_rate_hz = 1.0 / statistics.median(dts)
    acc_norm_median = float(statistics.median(acc_norms))
    warnings: List[Dict[str, str]] = []
    if acc_norm_median < GRAVITY_WARN_MIN_M_S2 or acc_norm_median > GRAVITY_WARN_MAX_M_S2:
        warnings.append(
            {
                "code": "imu_gravity_norm_drift",
                "severity": "warning",
                "field": "imu.acc",
                "message": (
                    f"Accelerometer gravity norm median ({acc_norm_median:.3f} m/s^2) is outside "
                    f"nominal [{GRAVITY_WARN_MIN_M_S2}, {GRAVITY_WARN_MAX_M_S2}] m/s^2."
                ),
            }
        )
    cam_rot = _extract_valid_rotation_3x3(t_mat)
    grav_inv_warn = _maybe_gravity_inversion_warning(cam_rot, acc_xyz, acc_norm_median)
    if grav_inv_warn is not None:
        warnings.append(grav_inv_warn)
    return {
        "schema": IMU_JSON_SCHEMA,
        "measured_rate_hz": measured_rate_hz,
        "nominal_rate_hz": None,
        "gyro_samples": len(samples),
        "acc_samples": len(samples),
        "has_negative_timestamps": any(t < 0.0 for t in times),
        "acc_norm_median": acc_norm_median,
        "t_start": times[0],
        "t_end": times[-1],
        "warnings": warnings,
    }


def validate_imu_bytes(raw: bytes) -> Dict[str, Any]:
    """Detect and validate ``wsyz-imu-npz/v1`` (.npz) or ``anneal-imu/v1`` (.json)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise ImuValidationError("imu payload must be non-empty bytes", code="invalid_imu")
    if len(raw) > MAX_IMU_COMPRESSED_BYTES:
        raise ImuValidationError(
            f"imu payload exceeds {MAX_IMU_COMPRESSED_BYTES} byte limit", code="imu_too_large"
        )
    data = bytes(raw)
    if data[:4] == b"PK\x03\x04":
        return validate_imu_npz(data)
    return _validate_imu_json(data)


def load_and_validate_imu(path: Union[str, os.PathLike]) -> ValidatedImuFile:
    """Read and strictly validate an IMU file (.npz or anneal-imu/v1 .json) locally."""
    if not isinstance(path, (str, os.PathLike)):
        raise ImuValidationError("imu must be a file path (.npz or .json)", code="invalid_imu")
    resolved = Path(path)
    try:
        with resolved.open("rb") as handle:
            raw = handle.read(MAX_IMU_COMPRESSED_BYTES + 1)
    except OSError as exc:
        raise ImuValidationError(f"cannot read imu file {path}: {exc}", code="invalid_imu") from exc
    if len(raw) > MAX_IMU_COMPRESSED_BYTES:
        raise ImuValidationError("imu file exceeds 16 MiB limit", code="imu_too_large")
    if not raw:
        raise ImuValidationError("imu file is empty", code="invalid_imu")
    summary = validate_imu_bytes(raw)
    schema = summary["schema"]
    if schema == IMU_NPZ_SCHEMA:
        content_type = "application/octet-stream"
        filename = "imu.npz"
    else:
        content_type = "application/json"
        filename = "imu.json"
    return ValidatedImuFile(
        schema=schema,
        path=resolved,
        size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        content_type=content_type,
        filename=filename,
        summary=summary,
    )


def encode_npy_bytes(
    *,
    descr: str,
    shape: Tuple[int, ...],
    payload: bytes,
    fortran_order: bool = False,
) -> bytes:
    """Encode a pure-stdlib NumPy ``.npy`` v1.0/v2.0 binary payload."""
    header_dict = (
        f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}"
    ).encode("latin1")
    total = 10 + len(header_dict) + 1
    pad = (64 - (total % 64)) % 64
    header_bytes = header_dict + (b" " * pad) + b"\n"
    if len(header_bytes) <= 0xFFFF:
        prefix = _NPY_MAGIC + bytes((1, 0)) + struct.pack("<H", len(header_bytes))
        return prefix + header_bytes + payload
    total = 12 + len(header_dict) + 1
    pad = (64 - (total % 64)) % 64
    header_bytes = header_dict + (b" " * pad) + b"\n"
    prefix = _NPY_MAGIC + bytes((2, 0)) + struct.pack("<I", len(header_bytes))
    return prefix + header_bytes + payload


def build_imu_npz_bytes(
    *,
    t: Sequence[float],
    gyro: Sequence[Tuple[float, float, float, float]],
    acc: Sequence[Tuple[float, float, float, float]],
    calib_info: Union[Dict[str, Any], str],
    extra_members: Optional[Dict[str, bytes]] = None,
) -> bytes:
    """Build a valid ``wsyz-imu-npz/v1`` archive using only Python stdlib."""
    t_payload = struct.pack(f"<{len(t)}d", *t)
    gyro_flat = [v for row in gyro for v in row]
    gyro_payload = struct.pack(f"<{len(gyro_flat)}d", *gyro_flat)
    acc_flat = [v for row in acc for v in row]
    acc_payload = struct.pack(f"<{len(acc_flat)}d", *acc_flat)
    calib_text = (
        calib_info
        if isinstance(calib_info, str)
        else json.dumps(calib_info, separators=(",", ":"), allow_nan=False)
    )
    calib_payload = calib_text.encode("utf-32-le") if calib_text else b"\x00\x00\x00\x00"
    calib_descr = f"<U{max(1, len(calib_text))}"

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("t.npy", encode_npy_bytes(descr="<f8", shape=(len(t),), payload=t_payload))
        zf.writestr(
            "gyro.npy",
            encode_npy_bytes(descr="<f8", shape=(len(gyro), 4), payload=gyro_payload),
        )
        zf.writestr(
            "acc.npy",
            encode_npy_bytes(descr="<f8", shape=(len(acc), 4), payload=acc_payload),
        )
        zf.writestr(
            "calib_info.npy",
            encode_npy_bytes(descr=calib_descr, shape=(), payload=calib_payload),
        )
        if extra_members:
            for name, raw in extra_members.items():
                zf.writestr(name, raw)
    return out.getvalue()
