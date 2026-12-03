#pragma once

#if defined(__MINGW32__)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <memory>
#include <new>
#endif

namespace openfocus {

template <typename Scratch>
Scratch& thread_scratch() {
#if defined(__MINGW32__)
    // MinGW can release emulated TLS before it runs C++ thread-local destructors.
    // Keep scratch on the heap and let Windows invoke its own cleanup callback.
    struct Slot {
        Slot() : index(FlsAlloc(destroy)) {
            if (index == FLS_OUT_OF_INDEXES) {
                throw std::bad_alloc();
            }
        }

        ~Slot() { FlsFree(index); }

        static void CALLBACK destroy(void* value) noexcept {
            delete static_cast<Scratch*>(value);
        }

        const DWORD index;
    };

    static const Slot slot;
    auto* scratch = static_cast<Scratch*>(FlsGetValue(slot.index));
    if (scratch == nullptr) {
        auto owned = std::make_unique<Scratch>();
        if (!FlsSetValue(slot.index, owned.get())) {
            throw std::bad_alloc();
        }
        scratch = owned.release();
    }
    return *scratch;
#else
    thread_local Scratch scratch;
    return scratch;
#endif
}

}  // namespace openfocus
