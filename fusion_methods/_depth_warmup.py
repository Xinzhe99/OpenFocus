"""Retained warmup entry points (all depth kernels are precompiled in C++17)."""


def depth_cache_revision():
    """Return None: no runtime JIT cache is required."""
    return None


def warm_depth_cache():
    """Return True immediately: depth kernels are precompiled in C++17."""
    return True
