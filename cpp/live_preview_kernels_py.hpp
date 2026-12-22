#pragma once

#include "live_preview_kernels.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the real-time color live-preview CPU kernels ported from
// core/live_preview.py. Every export is bound under an ``of_lp_*`` name,
// converts its NumPy arguments to element-strided views (up to 4-D), and
// releases the GIL around the C++17 computation, mirroring the kernel
// exports in cpp/gff_kernels_py.*.
void register_live_preview_kernels(nanobind::module_& m);

}  // namespace openfocus
