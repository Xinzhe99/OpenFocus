#pragma once

#include "io_kernels.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

void register_io_kernels(nanobind::module_& m);

}  // namespace openfocus
