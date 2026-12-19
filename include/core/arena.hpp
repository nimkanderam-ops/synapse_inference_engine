#pragma once

#include "core/aligned_mem.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace synapse {

// Single 64-byte-aligned backing allocation split into two bump regions:
//  1) Persistent region: sampler buffers, speculation state, thread accumulators.
//  2) Scratch region: per-step working activations reset via reset_step().
class MemoryArena {
public:
    MemoryArena() = default;
    MemoryArena(std::size_t persistent_bytes, std::size_t scratch_bytes);

    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    MemoryArena(MemoryArena&& other) noexcept;
    MemoryArena& operator=(MemoryArena&& other) noexcept;

    ~MemoryArena() = default;

    void* alloc_persistent(std::size_t bytes, std::size_t align = kCacheLineAlignment);
    void* alloc_scratch(std::size_t bytes, std::size_t align = kCacheLineAlignment);

    template <typename T>
    T* alloc_persistent_array(std::size_t count, std::size_t align = kCacheLineAlignment) {
        return static_cast<T*>(alloc_persistent(checked_mul_bytes(count, sizeof(T)),
                                                  align < alignof(T) ? alignof(T) : align));
    }

    template <typename T>
    T* alloc_scratch_array(std::size_t count, std::size_t align = kCacheLineAlignment) {
        return static_cast<T*>(alloc_scratch(checked_mul_bytes(count, sizeof(T)),
                                               align < alignof(T) ? alignof(T) : align));
    }

    std::size_t checkpoint() const noexcept { return scratch_offset_; }
    void restore(std::size_t mark);
    void reset_step() noexcept { scratch_offset_ = 0; }

    std::size_t persistent_capacity() const noexcept { return persistent_cap_; }
    std::size_t persistent_used() const noexcept { return persistent_offset_; }
    std::size_t scratch_capacity() const noexcept { return scratch_cap_; }
    std::size_t scratch_used() const noexcept { return scratch_offset_; }
    std::size_t scratch_high_water() const noexcept { return scratch_high_water_; }
    std::size_t total_capacity() const noexcept { return persistent_cap_ + scratch_cap_; }

private:
    struct AlignedDeleter {
        void operator()(std::uint8_t* ptr) const noexcept { aligned_free_64(ptr); }
    };

    static std::size_t checked_mul_bytes(std::size_t count, std::size_t elem_size) {
        if (elem_size != 0 && count > std::numeric_limits<std::size_t>::max() / elem_size) {
            throw std::overflow_error("MemoryArena: array byte size overflow");
        }
        return count * elem_size;
    }

    std::unique_ptr<std::uint8_t[], AlignedDeleter> base_;
    std::uint8_t* persistent_base_ = nullptr;
    std::uint8_t* scratch_base_ = nullptr;
    std::size_t persistent_cap_ = 0;
    std::size_t persistent_offset_ = 0;
    std::size_t scratch_cap_ = 0;
    std::size_t scratch_offset_ = 0;
    std::size_t scratch_high_water_ = 0;
};

}  // namespace synapse
