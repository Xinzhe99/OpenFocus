#pragma once

#include <cstdint>
#include <string>

namespace openfocus::stackmff {

enum class StackMffArch {
    Unknown = 0,
    V123Loop = 1,
    V4Flash = 2,
};

struct StackMffNativeInfo {
    bool gpu_available = false;
    std::string gpu_name;
    uint64_t gpu_vram_bytes = 0;
    uint32_t gpu_compute_units = 0;
    bool has_avx2 = false;
};

// Probe built-in OpenCL GPU and CPU SIMD capability (cached once per process).
StackMffNativeInfo stackmff_native_info();

// Detect whether an ONNX checkpoint matches a natively supported StackMFF architecture.
StackMffArch stackmff_detect_arch(const std::string& onnx_path);

// Execute StackMFF V4 (StreamFocusNet Flash) logits inference on OpenCL GPU (if use_gpu) or C++17 CPU.
// Input:  input_nhw  [N, H, W] float32 in [0, 1]
// Output: out_logits [N, H, W] float32
bool stackmff_v4_logits(
    const float* input_nhw,
    int N,
    int H,
    int W,
    const std::string& onnx_path,
    bool use_gpu,
    int num_threads,
    float* out_logits_nhw,
    std::string* actual_backend,
    std::string* error_out);

// Execute StackMFF V1/V2/V3 (StackMFFLoop single-scale K=1) logits inference on OpenCL GPU or C++17 CPU.
// Input:  input_nhw  [N, H, W] float32 in [0, 1]
// Output: out_logits [N, H, W] float32
bool stackmff_v3_logits(
    const float* input_nhw,
    int N,
    int H,
    int W,
    const std::string& onnx_path,
    bool use_gpu,
    int num_threads,
    float* out_logits_nhw,
    std::string* actual_backend,
    std::string* error_out);

// Release cached GPU workspaces and model buffers to reclaim VRAM.
void stackmff_release_gpu_cache();

// Internal per-engine cache release hooks.
void stackmff_v4_release_gpu_cache();
void stackmff_v3_release_gpu_cache();

}  // namespace openfocus::stackmff
