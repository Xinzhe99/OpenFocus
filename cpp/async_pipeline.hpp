#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace openfocus {

struct RingSelfTestResult {
    size_t consumed = 0;
    size_t allocated_bytes = 0;
    bool order_ok = false;
    bool checksum_ok = false;
    bool cancelled = false;
};

struct RingWarpGainSummary {
    size_t consumed = 0;
    size_t allocated_bytes = 0;
    bool order_ok = false;
    bool checksum_ok = false;
    bool cancelled = false;
};

// Descriptor for one frame stored in a TIFF file (single-strip or multi-strip,
// uncompressed or PackBits). ``channels`` is the stored samples-per-pixel:
// 3 for chunky RGB, or 1 for grayscale (photometric=1), which is expanded to
// R=G=B at decode time so downstream fusion kernels still receive packed RGB.
// The path is UTF-8 so producers can open it portably on Windows, Linux and
// macOS. The ``big_endian`` flag describes the byte order of uint16 samples in
// the file; ``swap_rb`` swaps the red and blue channels in place after reading
// (no-op for grayscale). ``orientation`` is the TIFF Orientation tag (1..8):
// values 2..8 are applied after decoding into the logical (oriented) frame
// geometry, and 5..8 swap the stored width/height.
struct TiffFrameSpec {
    std::string path;
    // Optional in-memory packed RGB payload (native-endian uint8/uint16 chunky
    // RGB). When set, read_rgb_tiff_into copies these bytes instead of opening
    // `path`; TIFF specs leave it null and keep the existing file path.
    std::shared_ptr<const std::vector<uint8_t>> memory;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    bool big_endian = false;
    bool swap_rb = false;
    bool normalize_gain = false;
    uint16_t compression = 1;  // 1 = uncompressed, 32773 = PackBits
    uint16_t orientation = 1;  // TIFF Orientation 1..8; 2..8 applied after decode
    uint16_t channels = 3;  // stored samples per pixel: 3 = RGB, 1 = grayscale
    uint32_t rows_per_strip = 0;  // 0 = single strip covering full height
    std::vector<uint64_t> strip_offsets;
    std::vector<uint64_t> strip_byte_counts;
};

inline bool tiff_orientation_swaps_dimensions(uint16_t orientation) noexcept {
    return orientation >= 5u && orientation <= 8u;
}

// Fixed-capacity, 64-byte-aligned byte ring for ordered multi-producer,
// single-consumer frame pipelines. All slot buffers are allocated once in the
// constructor; no per-frame heap allocation happens on the hot path.
class FrameRingBuffer {
public:
    explicit FrameRingBuffer(
        size_t num_slots,
        size_t slot_bytes,
        size_t total_frames = std::numeric_limits<size_t>::max()
    );
    ~FrameRingBuffer();

    FrameRingBuffer(const FrameRingBuffer&) = delete;
    FrameRingBuffer& operator=(const FrameRingBuffer&) = delete;
    FrameRingBuffer(FrameRingBuffer&&) = delete;
    FrameRingBuffer& operator=(FrameRingBuffer&&) = delete;

    size_t num_slots() const noexcept { return num_slots_; }
    size_t slot_bytes() const noexcept { return slot_bytes_; }
    size_t total_allocated_bytes() const noexcept { return num_slots_ * slot_bytes_; }
    uint8_t* slot_data(size_t slot);
    const uint8_t* slot_data(size_t slot) const;

    int acquire_write(size_t frame_index);
    void commit_write(int slot, size_t frame_index);
    int acquire_read(size_t& out_frame_index);
    void release_read(int slot);

    void cancel();
    void set_error(std::exception_ptr ep);
    bool has_error() const;
    void rethrow_if_error();
    bool is_cancelled() const;

private:
    enum SlotState : uint8_t { kEmpty = 0, kReserved = 1, kReady = 2 };

    size_t num_slots_;
    size_t slot_bytes_;
    size_t total_frames_;
    std::vector<uint8_t*> buffers_;
    std::vector<uint8_t> states_;
    std::vector<size_t> slot_frames_;
    std::vector<size_t> reserved_frames_;
    size_t next_consume_index_ = 0;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> cancelled_{false};
    std::exception_ptr error_{};
};

// Fixed-size 64-byte-aligned scratch buffers, one per producer worker. The
// buffers are allocated once before the ring pipeline starts and reused for
// every frame that needs a raw decode buffer before warping.
class WorkerScratchBuffers {
public:
    WorkerScratchBuffers(size_t num_buffers, size_t bytes_per_buffer);
    ~WorkerScratchBuffers();

    WorkerScratchBuffers(const WorkerScratchBuffers&) = delete;
    WorkerScratchBuffers& operator=(const WorkerScratchBuffers&) = delete;
    WorkerScratchBuffers(WorkerScratchBuffers&&) = delete;
    WorkerScratchBuffers& operator=(WorkerScratchBuffers&&) = delete;

    size_t num_buffers() const noexcept { return num_buffers_; }
    size_t bytes_per_buffer() const noexcept { return bytes_per_buffer_; }
    size_t total_allocated_bytes() const noexcept {
        return num_buffers_ * bytes_per_buffer_;
    }
    uint8_t* data(size_t worker);
    const uint8_t* data(size_t worker) const;

private:
    size_t num_buffers_;
    size_t bytes_per_buffer_;
    std::vector<uint8_t*> buffers_;
};

// Ordered multi-producer -> single-consumer pipeline over an existing ring.
// Producers pull frame indices from an atomic counter and write into the
// pre-allocated slot for that frame; the calling thread consumes frames in
// strict 0..total_frames-1 order. All workers are always joined before return.
// Returns true when every frame was consumed, false when cancelled. The first
// exception from any callback is rethrown after all workers are joined.
template <typename ProduceFn, typename ConsumeFn, typename CancelFn>
inline bool run_ordered_ring_pipeline_with_worker(
    FrameRingBuffer& ring,
    size_t total_frames,
    int num_workers,
    ProduceFn&& produce_fn,
    ConsumeFn&& consume_fn,
    CancelFn&& cancel_fn
) {
    if (total_frames == 0) {
        return !ring.is_cancelled();
    }

    const int requested = num_workers <= 0 ? 1 : num_workers;
    const int workers = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(requested), total_frames));

    std::atomic<size_t> next_frame{0};

    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(workers));

        struct JoinGuard {
            std::vector<std::thread>& threads;
            ~JoinGuard() {
                for (auto& thread : threads) {
                    if (thread.joinable()) {
                        thread.join();
                    }
                }
            }
        } guard{threads};

        try {
            for (int worker = 0; worker < workers; ++worker) {
                threads.emplace_back([&, worker]() {
                    try {
                        for (;;) {
                            if (ring.is_cancelled() || ring.has_error()) {
                                break;
                            }
                            const size_t frame = next_frame.fetch_add(1, std::memory_order_relaxed);
                            if (frame >= total_frames) {
                                break;
                            }
                            if (cancel_fn(frame)) {
                                ring.cancel();
                                break;
                            }
                            const int slot = ring.acquire_write(frame);
                            if (slot < 0) {
                                break;
                            }
                            produce_fn(frame,
                                       ring.slot_data(static_cast<size_t>(slot)),
                                       ring.slot_bytes(), worker);
                            if (ring.is_cancelled() || ring.has_error()) {
                                break;
                            }
                            if (cancel_fn(frame)) {
                                ring.cancel();
                                break;
                            }
                            ring.commit_write(slot, frame);
                        }
                    } catch (...) {
                        ring.set_error(std::current_exception());
                    }
                });
            }
        } catch (...) {
            ring.set_error(std::current_exception());
            ring.cancel();
            throw;
        }

        try {
            size_t consumed = 0;
            for (;;) {
                if (cancel_fn(consumed)) {
                    ring.cancel();
                    break;
                }
                size_t frame_index = 0;
                const int slot = ring.acquire_read(frame_index);
                if (slot < 0) {
                    break;
                }
                try {
                    consume_fn(frame_index, ring.slot_data(static_cast<size_t>(slot)), ring.slot_bytes());
                } catch (...) {
                    ring.set_error(std::current_exception());
                    ring.cancel();
                    break;
                }
                ring.release_read(slot);
                ++consumed;
            }
        } catch (...) {
            ring.set_error(std::current_exception());
            ring.cancel();
        }
    }

    ring.rethrow_if_error();
    return !ring.is_cancelled();
}

template <typename ProduceFn, typename ConsumeFn, typename CancelFn>
inline bool run_ordered_ring_pipeline(
    FrameRingBuffer& ring,
    size_t total_frames,
    int num_workers,
    ProduceFn&& produce_fn,
    ConsumeFn&& consume_fn,
    CancelFn&& cancel_fn
) {
    auto wrapped = [&](size_t frame, uint8_t* data, size_t bytes, int) {
        produce_fn(frame, data, bytes);
    };
    return run_ordered_ring_pipeline_with_worker(
        ring, total_frames, num_workers, wrapped, consume_fn, cancel_fn);
}

template <typename ProduceFn, typename ConsumeFn, typename CancelFn>
inline bool run_ordered_ring_pipeline(
    size_t total_frames,
    size_t num_slots,
    size_t slot_bytes,
    int num_workers,
    ProduceFn&& produce_fn,
    ConsumeFn&& consume_fn,
    CancelFn&& cancel_fn
) {
    FrameRingBuffer ring(num_slots, slot_bytes, total_frames);
    return run_ordered_ring_pipeline(
        ring, total_frames, num_workers,
        std::forward<ProduceFn>(produce_fn),
        std::forward<ConsumeFn>(consume_fn),
        std::forward<CancelFn>(cancel_fn));
}

RingSelfTestResult of_ring_self_test_cpp(
    size_t num_frames,
    size_t num_slots,
    int num_workers,
    size_t slot_bytes,
    int64_t cancel_at,
    int64_t fail_at
);

RingWarpGainSummary of_ring_warp_gain_reduce_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    size_t num_slots,
    int num_workers,
    bool allow_simd,
    int64_t cancel_at
);

// Reads one RGB or grayscale TIFF frame (single-strip or multi-strip,
// uncompressed or PackBits) into ``dst`` and applies the requested uint16 byte
// swap, RGB<->BGR swap and TIFF Orientation (2..8) transform. Grayscale frames
// are expanded to packed RGB (R=G=B) so ``dst`` always holds
// ``expected_bytes`` of RGB samples. ``in_h`` and ``in_w`` are the logical
// oriented frame dimensions; for orientations 5..8 the stored TIFF geometry is
// transposed. Throws std::invalid_argument on unsupported
// compression/arguments and std::runtime_error on any I/O, offset,
// byte-count, short-read or corrupt PackBits stream failure.
void read_rgb_tiff_into(
    const TiffFrameSpec& spec,
    uint8_t* dst,
    size_t expected_bytes,
    int itemsize,
    int64_t in_h,
    int64_t in_w,
    int warp_threads = 1,
    bool apply_swap_rb = true
);

// Backward-compatible entry point for single-strip uncompressed RGB TIFFs.
void read_uncompressed_rgb_tiff_into(
    const TiffFrameSpec& spec,
    uint8_t* dst,
    size_t expected_bytes,
    int itemsize,
    int warp_threads = 1,
    bool apply_swap_rb = true
);

// Exact identity 3x3 inverse warp and matching input/output dimensions allow a
// frame to bypass the Lanczos warp completely; a unit BGR gain additionally
// allows reading straight into the ring slot with no post-pass.
bool is_identity_warp(
    const double* minv,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w
);
bool is_unit_gain(const float* gains);

// Shared disk-streaming TIFF producer used by both the OpenFocus C and A ring
// fusers. Identity-warp/unit-gain frames are read straight into the ring slot;
// all other frames use the worker's reusable raw buffer and Lanczos warp into
// the ring slot.
void produce_tiff_frame_into_slot(
    const TiffFrameSpec* specs,
    size_t frame,
    uint8_t* slot,
    uint8_t* scratch,
    int itemsize,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    const double* minv,
    const float* gains,
    const void* wtab,
    bool allow_simd,
    int warp_threads = 1
);

}  // namespace openfocus
