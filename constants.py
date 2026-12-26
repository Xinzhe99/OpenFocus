
ACCOUNT_BASE_URL = "https://account.openfocus.top"
APP_VERSION = "2.2.3"
OPENFOCUS_WIDE_ALIGNMENT_BACKEND = 'openfocus-wide4d-v7'
PERSPECTIVE_PLAN_BACKEND = 'opencv-perspective-v1'
ALIGN_DEFAULT = "openfocus"
CLI_SUBCOMMANDS = frozenset((
    'fuse', 'batch', 'preview', 'inspect', 'video', 'doctor',
    'ctl', 'gui', 'describe', 'version', 'recipe', 'retouch',
))
LANGUAGE_PACK_ORDER = ("en", "zh", "es", "de", "fr", "ru", "ko", "pt", "it", "nl", "pl", "ja")


def app_display_version():
    """Return the build identity while preserving the numeric package version."""
    from build_identity import BETA_SUFFIX
    return APP_VERSION + BETA_SUFFIX


WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 950

TILE_BLOCK_SIZE = 1024
TILE_OVERLAP = 128
TILE_THRESHOLD = 2048
TILE_BLOCK_MIN = 64
TILE_BLOCK_MAX = 16384
TILE_OVERLAP_MAX = 4096
TILE_THRESHOLD_MIN = 256
TILE_THRESHOLD_MAX = 131072

RETOUCH_UNDO_DEFAULT_STROKES = 100
RETOUCH_UNDO_DEFAULT_MIB = 512
RETOUCH_UNDO_MAX_STROKES = 1000
RETOUCH_UNDO_MAX_MIB = 4096

REG_DOWNSCALE_WIDTH = 1024

FRAME_RAM_BUDGET_BYTES = 384 * 1024 ** 2
OPENFOCUS_MAX_IN_FLIGHT_FRAMES = 2

DEFAULT_THREAD_COUNT = 0
RESOURCE_PREFERENCE_DEFAULT = "maximum"
NATIVE_WORKER_STACK_BYTES = 8 * 1024 ** 2

AI_BATCH_SIZE = 2

JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))
FUSION_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".tif", ".tiff", ".bmp")
VIDEO_EXTS = frozenset((
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
    ".mts", ".m2ts", ".ts", ".flv", ".wmv", ".mpg", ".mpeg",
    ".3gp", ".ogv", ".mxf", ".vob", ".asf",
))
