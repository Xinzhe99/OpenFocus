#pragma once

#include "canvas_engine.hpp"

#include <nanobind/nanobind.h>

namespace openfocus {

// Registers the C++17 display pyramid, viewport/wipe renderers, dirty-rect
// updater, and brush dab compositors on the _openfocus_native module.
void register_canvas_engine(nanobind::module_& m);

}  // namespace openfocus
