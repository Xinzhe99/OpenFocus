#pragma once

#include "fused_saliency_simd.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the fused guided-filter focus saliency kernels (GFF Pass 1)
// exposed under ``of_gff_fused_saliency_argmax`` and
// ``of_gff_fused_saliency_map``. Converts NumPy arguments to ArrayViews and
// releases the GIL around the pure C++17 computation.
void register_fused_saliency_kernels(nanobind::module_& m);

}  // namespace openfocus
