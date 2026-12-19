#include "core/state_cache.hpp"

#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace synapse {
namespace {

void validate_kv_dtype(DType dt) {
    if (dt != DType::FP16 && dt != DType::FP32) {
        throw std::invalid_argument(
            std::string("StateCache: kv_dtype must be FP16 or FP32, got ") + dtype_name(dt));
    }
}

std::size_t checked_mul_sz(std::size_t a, std::size_t b, const char* ctx) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("StateCache: byte overflow in ") + ctx);
    }
    return a * b;
}

}  // namespace

std::size_t StateCache::estimate_bytes(std::int64_t n_layers,
                                       std::int64_t max_seq,
                                       std::int64_t kv_dim,
                                       DType kv_dtype) {
    validate_kv_dtype(kv_dtype);
    if (n_layers <= 0 || max_seq <= 0 || kv_dim <= 0) {
        throw std::invalid_argument(
            "StateCache: n_layers, max_seq, and kv_dim must be positive");
    }
    const std::size_t rb = dtype_row_bytes(kv_dtype, kv_dim);
    const std::size_t per_layer = checked_mul_sz(static_cast<std::size_t>(max_seq), rb, "per_layer");
    const std::size_t one_half =
        checked_mul_sz(static_cast<std::size_t>(n_layers), per_layer, "one_half");
    return checked_mul_sz(2U, one_half, "total_bytes");
}

StateCache::StateCache(std::int64_t n_layers,
                       std::int64_t max_seq,
                       std::int64_t kv_dim,
                       DType kv_dtype)
    : n_layers_(n_layers),
      max_seq_(max_seq),
      kv_dim_(kv_dim),
      kv_dtype_(kv_dtype),
      row_bytes_(dtype_row_bytes(kv_dtype, kv_dim)) {
    total_bytes_ = estimate_bytes(n_layers, max_seq, kv_dim, kv_dtype);
    const std::size_t half_bytes = total_bytes_ / 2U;

    auto* raw_k = static_cast<std::uint8_t*>(aligned_alloc_64(half_bytes));
    auto* raw_v = static_cast<std::uint8_t*>(aligned_alloc_64(half_bytes));
    if (!raw_k || !raw_v) {
        aligned_free_64(raw_k);
        aligned_free_64(raw_v);
        throw std::bad_alloc();
    }
    k_buf_.reset(raw_k);
    v_buf_.reset(raw_v);
}

void StateCache::commit(std::int64_t new_len) {
    if (new_len < 0 || new_len > max_seq_) {
        throw std::out_of_range("StateCache::commit: new_len out of [0, max_seq]");
    }
    current_len_ = new_len;
}

void StateCache::rollback(std::int64_t new_len) {
    if (new_len < 0 || new_len > current_len_) {
        throw std::out_of_range("StateCache::rollback: new_len out of [0, current_len]");
    }
    current_len_ = new_len;
}

std::size_t StateCache::slot_offset_bytes(std::int64_t layer, std::int64_t pos) const {
    if (layer < 0 || layer >= n_layers_) {
        throw std::out_of_range("StateCache: layer index out of range");
    }
    if (pos < 0 || pos >= max_seq_) {
        throw std::out_of_range("StateCache: position index out of range");
    }
    const std::size_t slot = static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_seq_) +
                             static_cast<std::size_t>(pos);
    return slot * row_bytes_;
}

Tensor StateCache::key_row(std::int64_t layer, std::int64_t pos) {
    return Tensor::make_contiguous(k_buf_.get() + slot_offset_bytes(layer, pos),
                                   kv_dtype_, {kv_dim_});
}

Tensor StateCache::value_row(std::int64_t layer, std::int64_t pos) {
    return Tensor::make_contiguous(v_buf_.get() + slot_offset_bytes(layer, pos),
                                   kv_dtype_, {kv_dim_});
}

Tensor StateCache::key_row(std::int64_t layer, std::int64_t pos) const {
    return Tensor::make_contiguous(k_buf_.get() + slot_offset_bytes(layer, pos),
                                   kv_dtype_, {kv_dim_});
}

Tensor StateCache::value_row(std::int64_t layer, std::int64_t pos) const {
    return Tensor::make_contiguous(v_buf_.get() + slot_offset_bytes(layer, pos),
                                   kv_dtype_, {kv_dim_});
}

}  // namespace synapse
