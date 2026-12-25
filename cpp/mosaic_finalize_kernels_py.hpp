#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {
void register_mosaic_finalize_kernels(nanobind::module_& m);
}
