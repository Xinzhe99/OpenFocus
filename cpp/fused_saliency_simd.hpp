#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>

namespace openfocus::fused_saliency {

// Fused guided-filter focus saliency engine (GFF Pass 1). One cache-resident
// pass per frame replaces the separate channel-sum, Laplacian, Gaussian-blur,
// and argmax passes: each worker thread keeps only a small band scratch
// (ring of horizontally filtered Laplacian rows plus a rolling three-row
// window of channel sums), so an 8K stack never materializes full-frame
// float32 temporaries. The Laplacian, separable Gaussian kernel, BORDER_REFLECT
// folding, channel normalization, and argmax update reproduce the OpenCV
// reference semantics used by fusion_methods/gff.py.

void saliency_argmax(const ArrayView& raw, const ArrayView& best_saliency,
                     const ArrayView& max_indices, int frame_k, float sigma,
                     bool downsample_2x, int num_threads);

void saliency_map(const ArrayView& raw, const ArrayView& out_sal, float sigma,
                  bool downsample_2x, int num_threads);

}  // namespace openfocus::fused_saliency
