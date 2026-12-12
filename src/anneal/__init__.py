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
from .client import AnnealClient, Client, EgoAnnoClient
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
from .v2 import V2Client

__version__ = "1.0.0"

__all__ = [
    "AnnealClient",
    "ChunkResult",
    "ChunkWindow",
    "ChunkingError",
    "Client",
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
    "V2Client",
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
