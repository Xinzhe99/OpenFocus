#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {

void register_retouch_kernels(nanobind::module_& m);

}  // namespace openfocus
