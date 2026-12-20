#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {

// Binds the C++17 CPU kernels for the dual-tree complex wavelet transform
// fusion path (the ``of_dtcwt_*`` exports consumed by
// fusion_methods._dtcwt_native and fusion_methods._dtcwt_kernels). Float32
// operation order, reflect-edge indexing, complex64 pairing, and integer vote
// tie-breaks are reproduced exactly so fusion output parity holds across the
// native and pure-NumPy dispatch tiers. Build this translation unit with
// floating-point contraction disabled - the same per-file flags that
// cpp/misc_kernels.cpp uses.
void register_dtcwt_kernels(nanobind::module_& m);

}  // namespace openfocus
