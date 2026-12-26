#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the depth surface smoothing kernels ported from core/_surface_smooth.py.
// Exports Gaussian, sparse invalid-fill Gaussian, and confidence blend kernels,
// validating shapes/dtypes/contiguity and releasing the GIL around C++17 work.
void register_surface_smooth_kernels(nanobind::module_& m);

}  // namespace openfocus
