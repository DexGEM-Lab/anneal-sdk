"""Submit/retrieve annotations; optional extras add offline visualization."""
from .chunking import (
    IMU_MIN_CHUNK_FRAMES,
    IMU_MIN_CHUNK_SECONDS,
    ChunkResult,
    ChunkWindow,
    ChunkingError,
    expand_wgo_carry_over,
    plan_video_chunks,
    slice_imu_npz_window,
    stitch_chunk_ar_wgo,
    stitch_chunk_frame_series,
)
from .client import EgoAnnoClient
from .imu import (
    ImuValidationError,
    ValidatedImuFile,
    load_and_validate_imu,
    validate_imu_bytes,
    validate_imu_npz,
)
from .media import MediaNormalizationError
from .meta_validation import (
    MetaPreflightResult,
    MetaValidationError,
    validate_submission_metadata,
)
from .transport import ClientError, PinError, RetryableError

__version__ = "0.9.3"

__all__ = [
    "ChunkResult",
    "ChunkWindow",
    "ChunkingError",
    "ClientError",
    "EgoAnnoClient",
    "IMU_MIN_CHUNK_FRAMES",
    "IMU_MIN_CHUNK_SECONDS",
    "ImuValidationError",
    "MediaNormalizationError",
    "MetaPreflightResult",
    "MetaValidationError",
    "PinError",
    "RetryableError",
    "ValidatedImuFile",
    "expand_wgo_carry_over",
    "load_and_validate_imu",
    "plan_video_chunks",
    "slice_imu_npz_window",
    "stitch_chunk_ar_wgo",
    "stitch_chunk_frame_series",
    "validate_imu_bytes",
    "validate_imu_npz",
    "validate_submission_metadata",
    "__version__",
]
