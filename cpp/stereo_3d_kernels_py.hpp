#pragma once

#include "stereo_3d_kernels.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the Stereo 3D warp and heightfield-normal kernels ported from
// core/stereo_3d_export.py. Exports ``of_stereo_warp_eye`` and
// ``of_heightfield_normals``, validating shapes/dtypes/contiguity and
// releasing the GIL around the C++17 computation.
void register_stereo_3d_kernels(nanobind::module_& m);

}  // namespace openfocus
