#pragma once

#include "gff_kernels.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the Guided Filter fusion CPU kernels that back the public entry
// points of fusion_methods/_gff_kernels.py. Every export is bound under an
// ``of_gff_*`` name, converts its NumPy arguments to ArrayViews, and
// releases the GIL around the C++17 computation, mirroring the GFG kernel
// exports in cpp/gfg_kernels_py.*.
void register_gff_kernels(nanobind::module_& m);

}  // namespace openfocus
