"""Safe startup thread caps for native numerical runtimes."""
import os

DEFAULT_NATIVE_THREAD_CAP = 32
NATIVE_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_THREAD_LIMIT",
)


def configure_native_thread_env(max_threads: int = DEFAULT_NATIVE_THREAD_CAP, *, cpu_count: int | None = None) -> int:
    """Bound BLAS/OpenMP runtime threads while preserving explicit user overrides."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    available = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    cap = max(1, min(int(max_threads), int(available)))
    for var in NATIVE_THREAD_ENV_VARS:
        os.environ.setdefault(var, str(cap))
    return cap
