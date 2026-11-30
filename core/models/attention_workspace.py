"""Score-workspace limits shared by the StackMFF worker and desktop planner."""

# Apply this limit independently to spatial and cross-layer attention. Allow
# four fp32 score-sized buffers for scores, probabilities, masks and temporaries.
# QKV, features and outputs scale linearly and are budgeted separately.
SCORE_ELEMENTS = 4 * 1024**2
SCORE_WORKSPACE_BYTES_PER_ELEMENT = 4 * 4
FOCUS_QUERY_LIMIT = 128

# These limits apply to the verified Flash checkpoint and its released graph.
V4_ONNX_SHA256 = '1623a4fd98ac75118bcbda7fb23391de2848f4b90d5654c1c8f6e0e633bb49db'
V4_ONNX_SIZE = 1_750_818
V4_TORCH_CHUNK_SIZE = 2


def released_attention_workspace_bytes(layers, padded_height, padded_width):
    """Batch-one released checkpoints: 3 heads, window 8, inter-layer pool 2."""
    pixels = padded_height * padded_width
    spatial_scores = (pixels // 16) * 3 * layers * 64
    focus_scores = (pixels // 64) * 3 * layers * layers
    return min(SCORE_ELEMENTS, max(spatial_scores, focus_scores)) * SCORE_WORKSPACE_BYTES_PER_ELEMENT


def v4_torch_workspace_bytes(layers, padded_height, padded_width, *, mixed_precision):
    """Flash features, summaries and operator workspace for one scoring chunk."""
    active = min(layers, V4_TORCH_CHUNK_SIZE)
    # The half-scale competition keeps FP32 normalization and difference
    # tensors live even on CUDA. Also allow for convolution scratch and cache.
    per_layer, fixed = (480, 512) if mixed_precision else (640, 640)
    return padded_height * padded_width * (active * per_layer + fixed) + (64 << 20)
