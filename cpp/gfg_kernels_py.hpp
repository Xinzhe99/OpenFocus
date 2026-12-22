#pragma once

#include "gfg_kernels.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the GFG-FGF gradient-domain fusion kernels that back the public
// entry points of fusion_methods/_gfg_kernels.py. Every export is bound under
// an ``of_gfg_*`` name, converts its NumPy arguments to ArrayViews, and
// releases the GIL around the C++17 computation, mirroring the misc-kernel
// exports in cpp/misc_kernels.*.
void register_gfg_kernels(nanobind::module_& m);

}  // namespace openfocus
