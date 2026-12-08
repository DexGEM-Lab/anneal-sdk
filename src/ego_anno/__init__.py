"""Submit/retrieve annotations; optional extras add offline visualization."""
from .client import EgoAnnoClient
from .media import MediaNormalizationError
from .transport import ClientError, PinError, RetryableError

__version__ = "0.8.0"

__all__ = [
    "EgoAnnoClient",
    "ClientError",
    "MediaNormalizationError",
    "PinError",
    "RetryableError",
    "__version__",
]
