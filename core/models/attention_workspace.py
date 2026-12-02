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
V4_CUDA_MAX_AUTO_BLOCK = 1408
_DEFAULT_TILE_BLOCK_SIZE = 1024
_DEFAULT_TILE_THRESHOLD = 2048


def released_attention_workspace_bytes(layers, padded_height, padded_width):
    """Batch-one released checkpoints: 3 heads, window 8, inter-layer pool 2."""
    pixels = padded_height * padded_width
    spatial_scores = (pixels // 16) * 3 * layers * 64
    focus_scores = (pixels // 64) * 3 * layers * layers
    return min(SCORE_ELEMENTS, max(spatial_scores, focus_scores)) * SCORE_WORKSPACE_BYTES_PER_ELEMENT


def v4_torch_workspace_bytes(layers, padded_height, padded_width, *, mixed_precision):
    """Flash features, summaries and operator workspace for one scoring chunk."""
    active = min(layers, V4_TORCH_CHUNK_SIZE)
    # Pure FP16 execution on CUDA avoids FP32 autocast upcasts while keeping
    # streaming summary states and competition reductions in FP32.
    per_layer, fixed = (280, 288) if mixed_precision else (640, 640)
    return padded_height * padded_width * (active * per_layer + fixed) + (64 << 20)


def v4_cuda_target_block(requested_block, height, width, device):
    """Expand the default 1024 tile block on native CUDA for >2K images."""
    if (str(device).upper() == 'TORCH_CUDA'
            and int(requested_block) == _DEFAULT_TILE_BLOCK_SIZE
            and max(int(height), int(width)) > _DEFAULT_TILE_THRESHOLD):
        return min(V4_CUDA_MAX_AUTO_BLOCK, int(height), int(width))
    return int(requested_block)
