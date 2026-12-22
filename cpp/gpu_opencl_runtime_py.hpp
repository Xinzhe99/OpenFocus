#pragma once

#include "gpu_opencl_runtime.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the C++17 dynamic OpenCL runtime discovery functions and deterministic
// DeviceBufferPool bindings on the _openfocus_native module.
void register_gpu_opencl_runtime(nanobind::module_& m);

}  // namespace openfocus
