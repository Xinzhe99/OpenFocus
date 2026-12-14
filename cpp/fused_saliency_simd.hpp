#pragma once

#include <nanobind/nanobind.h>

namespace openfocus {

// Fused guided-filter focus saliency engine (GFF Pass 1). One cache-resident
// pass per frame replaces the separate channel-sum, Laplacian, Gaussian-blur,
// and argmax passes: each worker thread keeps only a small band scratch
// (ring of horizontally filtered Laplacian rows plus a rolling three-row
// window of channel sums), so an 8K stack never materializes full-frame
// float32 temporaries. The Laplacian, separable Gaussian kernel, BORDER_REFLECT
// folding, channel normalization, and argmax update reproduce the OpenCV and
// Numba reference semantics used by fusion_methods/gff.py.
void register_fused_saliency_kernels(nanobind::module_& m);

}  // namespace openfocus
