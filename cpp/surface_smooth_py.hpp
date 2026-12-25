#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the Wave-1 depth surface smoothing kernels ported from
// core/_surface_smooth.py. Exports ``of_surface_despike_5x5``,
// ``of_surface_separable_gaussian_f32``, and ``of_surface_confidence_blend``,
// validating shapes/dtypes/contiguity and releasing the GIL around C++17 work.
void register_surface_smooth_kernels(nanobind::module_& m);

}  // namespace openfocus
