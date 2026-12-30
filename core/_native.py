"""Optional loader for the compiled C++17 native extension."""
from __future__ import annotations

import importlib
import threading
from typing import Any

_lock = threading.Lock()
_loaded = False
_module: Any = None


def load_native() -> Any:
    """Return ``core._openfocus_native`` if built and loadable, else ``None``."""
    global _loaded, _module
    if _loaded:
        return _module
    with _lock:
        if not _loaded:
            try:
                module = importlib.import_module("core._openfocus_native")
                # ABI 2 pins the complete native export contract.
                _module = module if module.abi_version() == 2 else None
            except Exception:
                _module = None
            _loaded = True
    return _module


def native_available() -> bool:
    """Return True when the C++17 native extension is loaded."""
    return load_native() is not None


def native_info() -> dict[str, Any]:
    """Return diagnostic metadata about the native extension."""
    mod = load_native()
    if mod is None:
        return {"available": False}
    return {"available": True, "abi_version": int(mod.abi_version()), "compiler": str(mod.compiler_info())}

# Small per-band kernels shared by the DCT, StackMFF, and image-utility kernel
# modules (cpp/misc_kernels.*). ``misc_kernel`` is the clean wrapper surface:
# it resolves one export by name and hands back None whenever the native
# extension is unavailable, so callers keep their pure-NumPy fallbacks.
_MISC_KERNEL_NAMES = frozenset((
    "background_add_offsets",
    "background_peel",
    "background_reduce_energy_f32",
    "guided_filter_color",
    "of_background_halo_blend",
    "of_stack_motion_score",
    "of_block_variance_u8_band",
    "of_block_variance_f32",
    "of_dct_argmax_update_blocks",
    "of_dct_median_filter_i32_band",
    "of_dct_copy_selected_blocks",
    "of_smf_pack_rgb_window",
    "of_smf_pack_rgb_indexed",
    "of_smf_rgb_u8_to_luma_window",
    "of_smf_rgb_u8_to_luma_indexed",
    "of_smf_u8_to_luma_rows",
    "of_smf_pack_rows_f32",
    "of_v2_weighted_sum_layers",
    "of_v2_scatter_strip",
    "of_sum_u16_2d_norm_f64",
    "of_sum_u16_3ch_norm_f64",
    "of_apply_lut_bgr_rev_rows",
    "of_apply_lut_exchange_red_blue_rows",
    "of_apply_lut_bgra_rows",
    "of_u16_bgr_rev_to_display_u8",
    "of_float_to_display_u8",
    "of_sparse_lsqr_f64",
    "of_dng_apply_gain_strip_u16",
))


def misc_kernel(name: str) -> Any:
    """Return the named misc C++ kernel, or ``None`` when it is unavailable."""
    mod = load_native()
    if mod is None or name not in _MISC_KERNEL_NAMES:
        return None
    return getattr(mod, name, None)
