#pragma once

#include "core/aligned_mem.hpp"
#include "core/dtype.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace synapse {

// Flat preallocated KV cache:
//   K[layer][max_seq][kv_dim], V[layer][max_seq][kv_dim]
// FP16 by default for production runs; FP32 for Tier 1 parity verification.
class StateCache {
public:
    StateCache() = default;
    StateCache(std::int64_t n_layers,
               std::int64_t max_seq,
               std::int64_t kv_dim,
               DType kv_dtype = DType::FP16);

    StateCache(const StateCache&) = delete;
    StateCache& operator=(const StateCache&) = delete;
    StateCache(StateCache&&) noexcept = default;
    StateCache& operator=(StateCache&&) noexcept = default;
    ~StateCache() = default;

    static std::size_t estimate_bytes(std::int64_t n_layers,
                                      std::int64_t max_seq,
                                      std::int64_t kv_dim,
                                      DType kv_dtype);

    std::int64_t n_layers() const noexcept { return n_layers_; }
    std::int64_t max_seq() const noexcept { return max_seq_; }
    std::int64_t kv_dim() const noexcept { return kv_dim_; }
    DType kv_dtype() const noexcept { return kv_dtype_; }
    std::size_t total_bytes() const noexcept { return total_bytes_; }

    std::int64_t length() const noexcept { return current_len_; }
    std::int64_t snapshot() const noexcept { return current_len_; }
    void commit(std::int64_t new_len);
    void rollback(std::int64_t new_len);
    void reset() noexcept { current_len_ = 0; }

    // Non-owning 1D [kv_dim] views for reading/writing a single (layer, pos) slot.
    Tensor key_row(std::int64_t layer, std::int64_t pos);
    Tensor value_row(std::int64_t layer, std::int64_t pos);
    Tensor key_row(std::int64_t layer, std::int64_t pos) const;
    Tensor value_row(std::int64_t layer, std::int64_t pos) const;

private:
    struct AlignedDeleter {
        void operator()(std::uint8_t* ptr) const noexcept { aligned_free_64(ptr); }
    };

    std::size_t slot_offset_bytes(std::int64_t layer, std::int64_t pos) const;

    std::unique_ptr<std::uint8_t[], AlignedDeleter> k_buf_;
    std::unique_ptr<std::uint8_t[], AlignedDeleter> v_buf_;
    std::int64_t n_layers_ = 0;
    std::int64_t max_seq_ = 0;
    std::int64_t kv_dim_ = 0;
    DType kv_dtype_ = DType::FP16;
    std::size_t row_bytes_ = 0;
    std::size_t total_bytes_ = 0;
    std::int64_t current_len_ = 0;
};

}  // namespace synapse
