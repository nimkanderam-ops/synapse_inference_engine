#include "core/arena.hpp"

#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace synapse {
namespace {

bool is_power_of_two(std::size_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

std::size_t align_up(std::size_t value, std::size_t align) {
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("MemoryArena: alignment must be a power of two");
    }
    const std::size_t mask = align - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
        throw std::overflow_error("MemoryArena: aligned size overflow");
    }
    return (value + mask) & ~mask;
}

void* bump_alloc(std::uint8_t* region_base,
                 std::size_t region_cap,
                 std::size_t& region_offset,
                 std::size_t bytes,
                 std::size_t align,
                 const char* region_name) {
    if (bytes == 0) {
        return nullptr;
    }
    if (!region_base) {
        throw std::runtime_error(std::string("MemoryArena: ") + region_name +
                                 " region is not initialized");
    }
    const std::size_t aligned_offset = align_up(region_offset, align);
    if (aligned_offset > region_cap || bytes > region_cap - aligned_offset) {
        throw std::runtime_error(std::string("MemoryArena: ") + region_name +
                                 " region exhausted");
    }
    void* ptr = region_base + aligned_offset;
    region_offset = aligned_offset + bytes;
    return ptr;
}

}  // namespace

MemoryArena::MemoryArena(std::size_t persistent_bytes, std::size_t scratch_bytes) {
    const std::size_t p_cap =
        (persistent_bytes == 0) ? 0 : align_up(persistent_bytes, kCacheLineAlignment);
    const std::size_t s_cap =
        (scratch_bytes == 0) ? 0 : align_up(scratch_bytes, kCacheLineAlignment);

    if (p_cap > std::numeric_limits<std::size_t>::max() - s_cap) {
        throw std::overflow_error("MemoryArena: total capacity overflow");
    }
    const std::size_t total = p_cap + s_cap;
    if (total == 0) {
        return;
    }

    auto* raw = static_cast<std::uint8_t*>(aligned_alloc_64(total));
    if (!raw) {
        throw std::bad_alloc();
    }

    base_.reset(raw);
    persistent_base_ = (p_cap > 0) ? raw : nullptr;
    scratch_base_ = (s_cap > 0) ? (raw + p_cap) : nullptr;
    persistent_cap_ = p_cap;
    scratch_cap_ = s_cap;
}

MemoryArena::MemoryArena(MemoryArena&& other) noexcept
    : base_(std::move(other.base_)),
      persistent_base_(std::exchange(other.persistent_base_, nullptr)),
      scratch_base_(std::exchange(other.scratch_base_, nullptr)),
      persistent_cap_(std::exchange(other.persistent_cap_, 0)),
      persistent_offset_(std::exchange(other.persistent_offset_, 0)),
      scratch_cap_(std::exchange(other.scratch_cap_, 0)),
      scratch_offset_(std::exchange(other.scratch_offset_, 0)),
      scratch_high_water_(std::exchange(other.scratch_high_water_, 0)) {}

MemoryArena& MemoryArena::operator=(MemoryArena&& other) noexcept {
    if (this != &other) {
        base_ = std::move(other.base_);
        persistent_base_ = std::exchange(other.persistent_base_, nullptr);
        scratch_base_ = std::exchange(other.scratch_base_, nullptr);
        persistent_cap_ = std::exchange(other.persistent_cap_, 0);
        persistent_offset_ = std::exchange(other.persistent_offset_, 0);
        scratch_cap_ = std::exchange(other.scratch_cap_, 0);
        scratch_offset_ = std::exchange(other.scratch_offset_, 0);
        scratch_high_water_ = std::exchange(other.scratch_high_water_, 0);
    }
    return *this;
}

void* MemoryArena::alloc_persistent(std::size_t bytes, std::size_t align) {
    return bump_alloc(persistent_base_, persistent_cap_, persistent_offset_,
                      bytes, align, "persistent");
}

void* MemoryArena::alloc_scratch(std::size_t bytes, std::size_t align) {
    void* ptr = bump_alloc(scratch_base_, scratch_cap_, scratch_offset_,
                           bytes, align, "scratch");
    if (scratch_offset_ > scratch_high_water_) {
        scratch_high_water_ = scratch_offset_;
    }
    return ptr;
}

void MemoryArena::restore(std::size_t mark) {
    if (mark > scratch_offset_ || mark > scratch_cap_) {
        throw std::invalid_argument("MemoryArena::restore: invalid checkpoint mark");
    }
    scratch_offset_ = mark;
}

}  // namespace synapse
