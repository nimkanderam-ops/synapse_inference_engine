#pragma once

#include "core/dtype.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace synapse {

// Value-type, fixed-rank, non-owning tensor view.
// Zero heap allocation on view/slice/row operations.
// All compute kernels require unit inner stride (strides[rank - 1] == 1).
// Linear weights are standardized to [out_features, in_features].
struct Tensor {
    static constexpr std::uint8_t kMaxRank = 4;

    std::int64_t shape[kMaxRank] = {0, 0, 0, 0};
    std::int64_t strides[kMaxRank] = {0, 0, 0, 0};  // In elements.
    std::uint8_t rank = 0;
    DType dtype = DType::FP32;
    void* data = nullptr;

    static Tensor make_contiguous(void* data, DType dtype,
                                  const std::int64_t* dims, std::uint8_t rank);
    static Tensor make_contiguous(void* data, DType dtype,
                                  std::initializer_list<std::int64_t> dims);
    static Tensor make_strided(void* data, DType dtype,
                               const std::int64_t* dims,
                               const std::int64_t* strides,
                               std::uint8_t rank);

    bool empty() const noexcept;
    bool has_unit_inner_stride() const noexcept;
    bool is_contiguous() const noexcept;

    std::int64_t numel() const;
    std::size_t row_bytes() const;
    std::size_t nbytes() const;

    Tensor view(const std::int64_t* new_dims, std::uint8_t new_rank) const;
    Tensor view(std::initializer_list<std::int64_t> new_dims) const;
    Tensor slice(std::uint8_t dim, std::int64_t start, std::int64_t len) const;
    Tensor row(std::int64_t index) const;

    std::size_t byte_offset(std::initializer_list<std::int64_t> indices) const;

    template <typename T>
    T* data_as() noexcept {
        return static_cast<T*>(data);
    }

    template <typename T>
    const T* data_as() const noexcept {
        return static_cast<const T*>(data);
    }
};

}  // namespace synapse
