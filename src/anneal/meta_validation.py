"""Client-side metadata completeness preflight mirroring the control plane.

Provides structured hard-reject validation (``MetaValidationError``) and
non-blocking warnings (``meta_warnings``) with optional ``--strict-meta`` mode.
Pure Python 3.8+ stdlib only.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import os
from typing import Any, Dict, List, Optional, Union

from .imu import (
    GRAVITY_HARD_MAX_M_S2,
    GRAVITY_HARD_MIN_M_S2,
    GRAVITY_WARN_MAX_M_S2,
    GRAVITY_WARN_MIN_M_S2,
    ImuValidationError,
    ValidatedImuFile,
    load_and_validate_imu,
    validate_imu_bytes,
)
from .media import (
    UNSUPPORTED_ROTATION_ERROR_CODE,
    MediaNormalizationError,
    validate_video_rotation_policy,
)
from .transport import ClientError

MIN_SOURCE_FPS = 5.0
MAX_SOURCE_FPS = 120.0
TARGET_FPS = 15.0
FPS_EXACT_TOL = 1e-3
_ROTATION_ABS_TOL = 1e-5
_MAX_META_JSON_BYTES = 1024 * 1024

_STEREO_REQUIRED_KEYS = frozenset(
    {"K_left", "K_right", "R_left_to_right", "T_left_to_right_m", "image_size_wh"}
)
_STEREO_ALLOWED_KEYS = _STEREO_REQUIRED_KEYS | {"D_left", "D_right"}


class MetaValidationError(ClientError):
    """Hard preflight rejection error (subclass of ClientError)."""

    def __init__(self, message: str, *, code: str, field_name: str) -> None:
        super().__init__(message, code=code)
        self.field = field_name


@dataclass(frozen=True)
class MetaPreflightResult:
    warnings: List[Dict[str, str]] = field(default_factory=list)
    imu_file: Optional[ValidatedImuFile] = None
    imu_summary: Optional[Dict[str, Any]] = None


def _warn(code: str, field_name: str, message: str) -> Dict[str, str]:
    return {
        "code": code,
        "severity": "warning",
        "field": field_name,
        "message": message,
    }


def _load_json_object(value: Any, *, field_name: str, code: str) -> Dict[str, Any]:
    if isinstance(value, (str, os.PathLike)):
        try:
            with open(value, "rb") as handle:
                raw = handle.read(_MAX_META_JSON_BYTES + 1)
        except OSError as exc:
            raise MetaValidationError(
                f"cannot read {field_name} file {value}: {exc}", code=code, field_name=field_name
            ) from exc
        if len(raw) > _MAX_META_JSON_BYTES:
            raise MetaValidationError(
                f"{field_name} JSON exceeds 1 MiB.", code=code, field_name=field_name
            )
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise MetaValidationError(
                f"{field_name} must contain a valid UTF-8 JSON object.",
                code=code,
                field_name=field_name,
            ) from exc
    elif isinstance(value, Mapping):
        parsed = dict(value)
    else:
        raise MetaValidationError(
            f"{field_name} must be a JSON file path or dict.", code=code, field_name=field_name
        )
    if not isinstance(parsed, dict):
        raise MetaValidationError(
            f"{field_name} must be a JSON object.", code=code, field_name=field_name
        )
    return parsed


def _finite_number(value: Any, *, field_name: str, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetaValidationError(
            f"{field_name} must be a finite number.", code=code, field_name=field_name
        )
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        raise MetaValidationError(
            f"{field_name} must be a finite number.", code=code, field_name=field_name
        ) from None
    if not math.isfinite(num):
        raise MetaValidationError(
            f"{field_name} must be finite.", code=code, field_name=field_name
        )
    return num


def _validate_matrix_3x3(value: Any, *, field_name: str, code: str) -> List[List[float]]:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in value)
    ):
        raise MetaValidationError(
            f"{field_name} must be a 3x3 numeric matrix.", code=code, field_name=field_name
        )
    return [
        [_finite_number(item, field_name=field_name, code=code) for item in row] for row in value
    ]


def _validate_proper_rotation(
    matrix: List[List[float]], *, field_name: str, code: str
) -> None:
    for i in range(3):
        for j in range(3):
            dot = sum(matrix[k][i] * matrix[k][j] for k in range(3))
            if not math.isclose(dot, 1.0 if i == j else 0.0, rel_tol=0.0, abs_tol=_ROTATION_ABS_TOL):
                raise MetaValidationError(
                    f"{field_name} must be an orthonormal proper rotation matrix.",
                    code=code,
                    field_name=field_name,
                )
    det = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    if not math.isclose(det, 1.0, rel_tol=0.0, abs_tol=_ROTATION_ABS_TOL):
        raise MetaValidationError(
            f"{field_name} must be a proper rotation matrix with determinant +1.",
            code=code,
            field_name=field_name,
        )


def validate_stereo_calibration(calibration: Any) -> Dict[str, Any]:
    """Validate stereo calibration dict or JSON file path."""
    if calibration is None:
        raise MetaValidationError(
            "Stereo submissions require calibration metadata.",
            code="stereo_calibration_required",
            field_name="calibration",
        )
    doc = _load_json_object(
        calibration, field_name="calibration", code="stereo_calibration_invalid"
    )
    unknown = set(doc) - _STEREO_ALLOWED_KEYS
    if unknown:
        raise MetaValidationError(
            f"calibration contains unknown fields: {', '.join(sorted(unknown))}.",
            code="stereo_calibration_invalid",
            field_name="calibration",
        )
    missing = _STEREO_REQUIRED_KEYS - set(doc)
    if missing:
        raise MetaValidationError(
            f"calibration is missing required fields: {', '.join(sorted(missing))}.",
            code="stereo_calibration_incomplete",
            field_name="calibration",
        )
    size = doc["image_size_wh"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)
    ):
        raise MetaValidationError(
            "calibration.image_size_wh must be two positive integers [width, height].",
            code="stereo_calibration_invalid",
            field_name="calibration.image_size_wh",
        )
    k_left = _validate_matrix_3x3(
        doc["K_left"], field_name="calibration.K_left", code="stereo_calibration_invalid"
    )
    k_right = _validate_matrix_3x3(
        doc["K_right"], field_name="calibration.K_right", code="stereo_calibration_invalid"
    )
    for key, mat in (("K_left", k_left), ("K_right", k_right)):
        if mat[0][0] <= 0 or mat[1][1] <= 0:
            raise MetaValidationError(
                f"calibration.{key} focal lengths must be positive.",
                code="stereo_calibration_invalid",
                field_name=f"calibration.{key}",
            )
    r_mat = _validate_matrix_3x3(
        doc["R_left_to_right"],
        field_name="calibration.R_left_to_right",
        code="stereo_calibration_invalid",
    )
    _validate_proper_rotation(
        r_mat, field_name="calibration.R_left_to_right", code="stereo_calibration_invalid"
    )
    t_vec = doc["T_left_to_right_m"]
    if not isinstance(t_vec, list) or len(t_vec) != 3:
        raise MetaValidationError(
            "calibration.T_left_to_right_m must be a 3-element numeric vector.",
            code="stereo_calibration_invalid",
            field_name="calibration.T_left_to_right_m",
        )
    t_nums = [
        _finite_number(
            item, field_name="calibration.T_left_to_right_m", code="stereo_calibration_invalid"
        )
        for item in t_vec
    ]
    if not abs(t_nums[0]) > 0.0:
        raise MetaValidationError(
            "calibration.T_left_to_right_m x-baseline must be nonzero.",
            code="stereo_calibration_invalid",
            field_name="calibration.T_left_to_right_m",
        )
    for key in ("D_left", "D_right"):
        if key in doc:
            dist = doc[key]
            if not isinstance(dist, list) or any(
                _finite_number(
                    item, field_name=f"calibration.{key}", code="stereo_calibration_invalid"
                )
                != 0.0
                for item in dist
            ):
                raise MetaValidationError(
                    f"calibration.{key} must be omitted or all-zero.",
                    code="stereo_calibration_invalid",
                    field_name=f"calibration.{key}",
                )
    return {
        "K_left": k_left,
        "K_right": k_right,
        "R_left_to_right": r_mat,
        "T_left_to_right_m": t_nums,
        "image_size_wh": [size[0], size[1]],
    }


def validate_mono_intrinsics(intrinsics: Any) -> Dict[str, Any]:
    """Validate optional mono pinhole intrinsics dict or JSON file path."""
    doc = _load_json_object(intrinsics, field_name="intrinsics", code="input_intrinsics_invalid")
    if "model" in doc and doc["model"] != "pinhole":
        raise MetaValidationError(
            "intrinsics.model must be 'pinhole'.",
            code="input_intrinsics_invalid",
            field_name="intrinsics.model",
        )
    size: Any = None
    for key in ("image_size", "source_size_wh", "image_size_wh"):
        if key in doc:
            size = doc[key]
            break
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)
    ):
        raise MetaValidationError(
            "intrinsics image_size (or source_size_wh/image_size_wh) must be "
            "[width, height] positive integers.",
            code="input_intrinsics_invalid",
            field_name="intrinsics.image_size",
        )
    width, height = int(size[0]), int(size[1])

    matrix = doc.get("K") if "K" in doc else doc.get("source_K")
    if matrix is not None:
        k_mat = _validate_matrix_3x3(
            matrix, field_name="intrinsics.K", code="input_intrinsics_invalid"
        )
        if (
            not math.isclose(k_mat[0][1], 0.0, abs_tol=1e-9)
            or not math.isclose(k_mat[1][0], 0.0, abs_tol=1e-9)
            or not math.isclose(k_mat[2][0], 0.0, abs_tol=1e-9)
            or not math.isclose(k_mat[2][1], 0.0, abs_tol=1e-9)
            or not math.isclose(k_mat[2][2], 1.0, abs_tol=1e-9)
        ):
            raise MetaValidationError(
                "intrinsics K/source_K must be a zero-skew pinhole matrix.",
                code="input_intrinsics_invalid",
                field_name="intrinsics.K",
            )
        fx, fy, cx, cy = k_mat[0][0], k_mat[1][1], k_mat[0][2], k_mat[1][2]
    else:
        missing = [k for k in ("fx", "fy", "cx", "cy") if k not in doc]
        if missing:
            raise MetaValidationError(
                f"intrinsics is missing required pinhole fields: {', '.join(missing)}.",
                code="input_intrinsics_invalid",
                field_name="intrinsics",
            )
        fx = _finite_number(doc["fx"], field_name="intrinsics.fx", code="input_intrinsics_invalid")
        fy = _finite_number(doc["fy"], field_name="intrinsics.fy", code="input_intrinsics_invalid")
        cx = _finite_number(doc["cx"], field_name="intrinsics.cx", code="input_intrinsics_invalid")
        cy = _finite_number(doc["cy"], field_name="intrinsics.cy", code="input_intrinsics_invalid")

    if fx <= 0 or fy <= 0:
        raise MetaValidationError(
            "intrinsics focal lengths fx and fy must be positive.",
            code="input_intrinsics_invalid",
            field_name="intrinsics",
        )
    if not (0.0 < cx < width and 0.0 < cy < height):
        raise MetaValidationError(
            "intrinsics principal point (cx, cy) must lie strictly inside image bounds.",
            code="input_intrinsics_invalid",
            field_name="intrinsics",
        )
    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "model": "pinhole",
        "image_size": [width, height],
    }


def validate_submission_metadata(
    *,
    input_mode: str,
    calibration: Any = None,
    intrinsics: Any = None,
    imu: Union[str, os.PathLike, bytes, None] = None,
    imu_summary: Optional[Dict[str, Any]] = None,
    source_fps: Union[int, float, None] = None,
    duration_seconds: Union[int, float, None] = None,
    video_rotation: Optional[int] = None,
    right_video_rotation: Optional[int] = None,
    strict: bool = False,
    check_calibration: bool = True,
) -> MetaPreflightResult:
    """Validate submission metadata locally and collect structured ``meta_warnings``."""
    if input_mode not in ("mono", "stereo"):
        raise MetaValidationError(
            "input_mode must be 'mono' or 'stereo'.",
            code="invalid_input_mode",
            field_name="input_mode",
        )

    warnings: List[Dict[str, str]] = []
    seen_codes = set()

    def add_warning(code: str, field_name: str, message: str) -> None:
        if code not in seen_codes:
            seen_codes.add(code)
            warnings.append(_warn(code, field_name, message))

    if duration_seconds is not None:
        dur = _finite_number(
            duration_seconds, field_name="duration_seconds", code="invalid_duration"
        )
        if dur <= 0.0:
            raise MetaValidationError(
                "duration_seconds must be positive.",
                code="invalid_duration",
                field_name="duration_seconds",
            )

    if source_fps is not None:
        fps = _finite_number(
            source_fps, field_name="source_fps", code="unsupported_source_fps"
        )
        if fps < MIN_SOURCE_FPS or fps > MAX_SOURCE_FPS:
            raise MetaValidationError(
                f"source_fps ({fps:.3f}) must be within "
                f"[{MIN_SOURCE_FPS:.0f}, {MAX_SOURCE_FPS:.0f}] fps.",
                code="unsupported_source_fps",
                field_name="source_fps",
            )
        if abs(fps - TARGET_FPS) > FPS_EXACT_TOL:
            add_warning(
                "fps_normalization_recommended",
                "source_fps",
                f"Source frame rate is {fps:.3f} fps (not 15 fps CFR); "
                "SDK/server will normalize to 15 fps CFR.",
            )

    if input_mode == "stereo":
        if intrinsics is not None:
            raise MetaValidationError(
                "Mono intrinsics cannot be supplied for stereo uploads; "
                "provide calibration instead.",
                code="stereo_intrinsics_forbidden",
                field_name="intrinsics",
            )
        if check_calibration:
            validate_stereo_calibration(calibration)
    else:
        if intrinsics is not None:
            validate_mono_intrinsics(intrinsics)
        else:
            add_warning(
                "mono_intrinsics_missing",
                "intrinsics",
                "Mono submission omits optional pinhole intrinsics; "
                "server default geometry fallback will be used.",
            )

    validated_imu_file: Optional[ValidatedImuFile] = None
    effective_summary = imu_summary
    if imu is not None:
        try:
            if isinstance(imu, (bytes, bytearray)):
                effective_summary = validate_imu_bytes(bytes(imu))
            else:
                validated_imu_file = load_and_validate_imu(imu)
                effective_summary = validated_imu_file.summary
        except ImuValidationError as exc:
            raise MetaValidationError(
                str(exc), code=exc.code or "invalid_imu", field_name="imu"
            ) from exc

    if effective_summary is not None:
        for w in effective_summary.get("warnings") or []:
            if isinstance(w, dict) and isinstance(w.get("code"), str):
                add_warning(
                    w["code"],
                    str(w.get("field") or "imu"),
                    str(w.get("message") or w["code"]),
                )
        acc_med_raw = effective_summary.get("acc_norm_median")
        if acc_med_raw is not None:
            acc_med = _finite_number(
                acc_med_raw, field_name="imu_summary.acc_norm_median", code="imu_unit_invalid"
            )
            if acc_med < GRAVITY_HARD_MIN_M_S2 or acc_med > GRAVITY_HARD_MAX_M_S2:
                raise MetaValidationError(
                    f"IMU accelerometer norm median ({acc_med:.3f} m/s^2) is outside SI range "
                    f"[{GRAVITY_HARD_MIN_M_S2}, {GRAVITY_HARD_MAX_M_S2}].",
                    code="imu_unit_invalid",
                    field_name="imu.acc",
                )
            if acc_med < GRAVITY_WARN_MIN_M_S2 or acc_med > GRAVITY_WARN_MAX_M_S2:
                add_warning(
                    "imu_gravity_norm_drift",
                    "imu.acc",
                    f"Accelerometer gravity norm median ({acc_med:.3f} m/s^2) is outside nominal "
                    f"[{GRAVITY_WARN_MIN_M_S2}, {GRAVITY_WARN_MAX_M_S2}] m/s^2.",
                )
        g_cnt = effective_summary.get("gyro_samples")
        a_cnt = effective_summary.get("acc_samples")
        if (
            isinstance(g_cnt, int)
            and not isinstance(g_cnt, bool)
            and isinstance(a_cnt, int)
            and not isinstance(a_cnt, bool)
            and g_cnt != a_cnt
        ):
            add_warning(
                "imu_sample_count_mismatch",
                "imu",
                f"Gyro sample count ({g_cnt}) differs from accelerometer sample count ({a_cnt}); "
                "pair samples by timestamp, not row index.",
            )
    else:
        add_warning(
            "imu_missing",
            "imu",
            "Submission omits optional IMU data; "
            "head-pose BA refinement will use vision-only fallback.",
        )

    if video_rotation is not None or right_video_rotation is not None:
        has_cal = input_mode == "stereo" or intrinsics is not None or calibration is not None
        has_imu_flag = imu is not None or effective_summary is not None
        try:
            validate_video_rotation_policy(
                int(video_rotation or 0),
                right_rotation=(
                    int(right_video_rotation) if right_video_rotation is not None else None
                ),
                has_calibration=has_cal,
                has_imu=has_imu_flag,
            )
        except MediaNormalizationError as exc:
            raise MetaValidationError(
                str(exc),
                code=exc.code or UNSUPPORTED_ROTATION_ERROR_CODE,
                field_name="video_rotation",
            ) from exc

    if strict and warnings:
        first = warnings[0]
        raise MetaValidationError(
            f"Strict metadata preflight rejected warning {first['code']}: {first['message']}",
            code=first["code"],
            field_name=first["field"],
        )

    return MetaPreflightResult(
        warnings=warnings,
        imu_file=validated_imu_file,
        imu_summary=effective_summary,
    )
