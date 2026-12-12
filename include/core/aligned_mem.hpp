#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <cstdlib>
#endif

namespace synapse {

inline constexpr std::size_t kCacheLineAlignment = 64;

inline void* aligned_alloc_64(std::size_t bytes) noexcept {
    if (bytes == 0) {
        return nullptr;
    }

#if defined(_WIN32)
    return _aligned_malloc(bytes, kCacheLineAlignment);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (kCacheLineAlignment - 1)) {
        return nullptr;
    }
    const std::size_t rounded =
        (bytes + (kCacheLineAlignment - 1)) & ~(kCacheLineAlignment - 1);
    return std::aligned_alloc(kCacheLineAlignment, rounded);
#endif
}

inline void aligned_free_64(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }

#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline bool is_aligned_64(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % kCacheLineAlignment) == 0;
}

}  // namespace synapse
