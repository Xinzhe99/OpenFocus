#include "async_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "lanczos_warp.hpp"

namespace openfocus {
namespace {

uint8_t* aligned_alloc_64(size_t bytes) {
    const size_t request = bytes == 0 ? 1 : bytes;
#if defined(_WIN32)
    void* ptr = _aligned_malloc(request, 64);
#else
    const size_t rounded = (request + 63u) & ~static_cast<size_t>(63u);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, rounded == 0 ? 64 : rounded) != 0) {
        ptr = nullptr;
    }
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return static_cast<uint8_t*>(ptr);
}

void aligned_free_64(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

uint8_t ring_selftest_pattern(size_t frame, size_t index) {
    return static_cast<uint8_t>(
        (frame * 131u + index * 17u + (index >> 3) * 29u + ((frame ^ index) >> 2)) & 0xFFu);
}

}  // namespace

FrameRingBuffer::FrameRingBuffer(size_t num_slots, size_t slot_bytes, size_t total_frames)
    : num_slots_(std::max<size_t>(2, num_slots)),
      slot_bytes_(slot_bytes),
      total_frames_(total_frames),
      states_(std::max<size_t>(2, num_slots), kEmpty),
      slot_frames_(std::max<size_t>(2, num_slots), 0),
      reserved_frames_(std::max<size_t>(2, num_slots), 0) {
    if (slot_bytes_ > std::numeric_limits<size_t>::max() / num_slots_) {
        throw std::bad_alloc();
    }
    buffers_.reserve(num_slots_);
    try {
        for (size_t slot = 0; slot < num_slots_; ++slot) {
            buffers_.push_back(aligned_alloc_64(slot_bytes_));
        }
    } catch (...) {
        for (uint8_t* buffer : buffers_) {
            aligned_free_64(buffer);
        }
        buffers_.clear();
        throw;
    }
}

FrameRingBuffer::~FrameRingBuffer() {
    for (uint8_t* buffer : buffers_) {
        aligned_free_64(buffer);
    }
}

uint8_t* FrameRingBuffer::slot_data(size_t slot) {
    return slot < buffers_.size() ? buffers_[slot] : nullptr;
}

const uint8_t* FrameRingBuffer::slot_data(size_t slot) const {
    return slot < buffers_.size() ? buffers_[slot] : nullptr;
}

int FrameRingBuffer::acquire_write(size_t frame_index) {
    const size_t slot = frame_index % num_slots_;
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&]() {
        if (cancelled_.load(std::memory_order_relaxed) || error_) {
            return true;
        }
        if (frame_index >= total_frames_ || frame_index < next_consume_index_) {
            return true;
        }
        if (frame_index - next_consume_index_ >= num_slots_) {
            return false;
        }
        return states_[slot] == kEmpty;
    });
    if (cancelled_.load(std::memory_order_relaxed) || error_) {
        return -1;
    }
    if (frame_index >= total_frames_ || frame_index < next_consume_index_
            || frame_index - next_consume_index_ >= num_slots_
            || states_[slot] != kEmpty) {
        return -1;
    }
    states_[slot] = kReserved;
    reserved_frames_[slot] = frame_index;
    return static_cast<int>(slot);
}

void FrameRingBuffer::commit_write(int slot, size_t frame_index) {
    if (slot < 0 || static_cast<size_t>(slot) >= num_slots_) {
        throw std::out_of_range("FrameRingBuffer: commit slot out of range");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(slot);
        if (states_[index] != kReserved || reserved_frames_[index] != frame_index) {
            throw std::logic_error("FrameRingBuffer: commit of unacquired slot");
        }
        states_[index] = kReady;
        slot_frames_[index] = frame_index;
    }
    cv_.notify_all();
}

int FrameRingBuffer::acquire_read(size_t& out_frame_index) {
    std::unique_lock<std::mutex> lock(mutex_);
    const size_t slot = next_consume_index_ % num_slots_;
    cv_.wait(lock, [&]() {
        if (cancelled_.load(std::memory_order_relaxed) || error_) {
            return true;
        }
        if (next_consume_index_ >= total_frames_) {
            return true;
        }
        return states_[slot] == kReady && slot_frames_[slot] == next_consume_index_;
    });
    if (cancelled_.load(std::memory_order_relaxed) || error_) {
        return -1;
    }
    if (next_consume_index_ >= total_frames_) {
        return -1;
    }
    if (states_[slot] != kReady || slot_frames_[slot] != next_consume_index_) {
        return -1;
    }
    out_frame_index = next_consume_index_;
    return static_cast<int>(slot);
}

void FrameRingBuffer::release_read(int slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= num_slots_) {
        throw std::out_of_range("FrameRingBuffer: release slot out of range");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(slot);
        if (states_[index] != kReady || slot_frames_[index] != next_consume_index_) {
            throw std::logic_error("FrameRingBuffer: release of unread slot");
        }
        states_[index] = kEmpty;
        ++next_consume_index_;
    }
    cv_.notify_all();
}

void FrameRingBuffer::cancel() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

void FrameRingBuffer::set_error(std::exception_ptr ep) {
    if (!ep) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) {
            error_ = std::move(ep);
        }
    }
    cv_.notify_all();
}

bool FrameRingBuffer::has_error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<bool>(error_);
}

void FrameRingBuffer::rethrow_if_error() {
    std::exception_ptr error;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error = error_;
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

bool FrameRingBuffer::is_cancelled() const {
    return cancelled_.load(std::memory_order_acquire);
}

RingSelfTestResult of_ring_self_test_cpp(
    size_t num_frames,
    size_t num_slots,
    int num_workers,
    size_t slot_bytes,
    int64_t cancel_at,
    int64_t fail_at
) {
    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto produce_fn = [&](size_t frame, uint8_t* data, size_t bytes) {
        if (fail_at >= 0 && frame == static_cast<size_t>(fail_at)) {
            throw std::runtime_error("ring self-test injected producer failure");
        }
        if (num_workers > 1) {
            std::this_thread::yield();
            const unsigned delay = static_cast<unsigned>((frame * 7u + 3u) % 5u);
            if (delay == 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(60));
            } else if (delay == 1u) {
                std::this_thread::sleep_for(std::chrono::microseconds(15));
            }
        }
        for (size_t index = 0; index < bytes; ++index) {
            data[index] = ring_selftest_pattern(frame, index);
        }
    };

    const auto consume_fn = [&](size_t frame, const uint8_t* data, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        for (size_t index = 0; index < bytes; ++index) {
            if (data[index] != ring_selftest_pattern(frame, index)) {
                checksum_ok = false;
                break;
            }
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
    };

    const auto cancel_fn = [&](size_t) {
        return cancel_at >= 0
            && static_cast<size_t>(cancel_at) < num_frames
            && consumed_atomic.load(std::memory_order_relaxed) >= static_cast<size_t>(cancel_at);
    };

    run_ordered_ring_pipeline(ring, num_frames, num_workers, produce_fn, consume_fn, cancel_fn);

    return RingSelfTestResult{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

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
) {
    if (frames == nullptr || minv == nullptr || gains == nullptr || wtab == nullptr) {
        throw std::invalid_argument("ring warp: missing frame, matrix, gain or weight data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("ring warp: uint8 or uint16 RGB frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("ring warp: invalid image geometry");
    }

    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);
    if (num_frames > 0 && slot_bytes > std::numeric_limits<size_t>::max() / num_frames) {
        throw std::bad_alloc();
    }
    const size_t output_bytes = num_frames * slot_bytes;

    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes) {
        (void)bytes;
        ArrayView src{};
        src.data = const_cast<uint8_t*>(frames + frame * frame_bytes);
        src.shape[0] = height;
        src.shape[1] = width;
        src.shape[2] = 3;
        src.stride[0] = width * 3;
        src.stride[1] = 3;
        src.stride[2] = 1;
        src.ndim = 3;
        src.itemsize = itemsize;
        src.is_signed = false;
        src.is_float = false;

        ArrayView dst{};
        dst.data = slot;
        dst.shape[0] = out_h;
        dst.shape[1] = out_w;
        dst.shape[2] = 3;
        dst.stride[0] = out_w * 3;
        dst.stride[1] = 3;
        dst.stride[2] = 1;
        dst.ndim = 3;
        dst.itemsize = itemsize;
        dst.is_signed = false;
        dst.is_float = false;

        of_lanczos4_warp_rows_cpp(
            src, dst, minv + frame * 9u, wtab, 0, out_h, allow_simd,
            nullptr, 0, gains + frame * 3u);
    };

    const auto consume_fn = [&](size_t frame, const uint8_t* slot, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        if (slot == nullptr || bytes != slot_bytes
                || (frame + 1) * slot_bytes > output_bytes) {
            checksum_ok = false;
        } else if (output != nullptr) {
            std::memcpy(output + frame * slot_bytes, slot, slot_bytes);
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
    };

    const auto cancel_fn = [&](size_t) {
        return cancel_at >= 0
            && static_cast<size_t>(cancel_at) < num_frames
            && consumed_atomic.load(std::memory_order_relaxed) >= static_cast<size_t>(cancel_at);
    };

    run_ordered_ring_pipeline(ring, num_frames, num_workers, produce_fn, consume_fn, cancel_fn);

    return RingWarpGainSummary{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

}  // namespace openfocus
