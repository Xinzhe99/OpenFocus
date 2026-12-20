#pragma once

#include "openfocus_a_weber.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the OpenFocus A Weber-normalized Burt-pyramid CPU kernels that
// back the hard-mode selection loop of fusion_methods/openfocus_a.py. The
// ``of_a_weber_*`` exports convert their NumPy arguments to ArrayViews and
// release the GIL around the C++17 computation.
void register_openfocus_a_weber(nanobind::module_& m);

}  // namespace openfocus
