#include "core/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace synapse {
namespace {

std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b, const char* ctx) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument(std::string(ctx) + ": negative dimension");
    }
    if (b != 0 && a > std::numeric_limits<std::int64_t>::max() / b) {
        throw std::overflow_error(std::string(ctx) + ": size overflow");
    }
    return a * b;
}

std::size_t elements_to_bytes(DType dt, std::int64_t elem_offset, const char* ctx) {
    if (elem_offset < 0) {
        throw std::invalid_argument(std::string(ctx) + ": negative element offset");
    }
    return dtype_row_bytes(dt, elem_offset);
}

void validate_rank(std::uint8_t rank, const char* ctx) {
    if (rank == 0 || rank > Tensor::kMaxRank) {
        throw std::invalid_argument(std::string(ctx) + ": rank must be in [1, 4]");
    }
}

void validate_quant_inner(DType dt, const std::int64_t* dims, const std::int64_t* strides,
                          std::uint8_t rank, const char* ctx) {
    const std::int64_t bs = dtype_block_size(dt);
    if (bs <= 0) {
        throw std::invalid_argument(std::string(ctx) + ": unsupported DType");
    }
    if (bs == 1) {
        return;
    }
    if ((dims[rank - 1] % bs) != 0) {
        throw std::invalid_argument(
            std::string(ctx) + ": inner dimension must be divisible by block size for " +
            dtype_name(dt));
    }
    for (std::uint8_t d = 0; d + 1 < rank; ++d) {
        if ((strides[d] % bs) != 0) {
            throw std::invalid_argument(
                std::string(ctx) + ": outer stride must be block-aligned for " +
                dtype_name(dt));
        }
    }
}

}  // namespace

Tensor Tensor::make_contiguous(void* data, DType dtype,
                               const std::int64_t* dims, std::uint8_t rank) {
    validate_rank(rank, "Tensor::make_contiguous");
    if (dims == nullptr) {
        throw std::invalid_argument("Tensor::make_contiguous: dims pointer is null");
    }

    Tensor t;
    t.rank = rank;
    t.dtype = dtype;
    t.data = data;

    std::int64_t total = 1;
    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        if (dims[d] < 0) {
            throw std::invalid_argument("Tensor::make_contiguous: negative dimension");
        }
        t.shape[d] = dims[d];
        t.strides[d] = total;
        total = checked_mul_i64(total, dims[d], "Tensor::make_contiguous");
    }

    validate_quant_inner(t.dtype, t.shape, t.strides, t.rank, "Tensor::make_contiguous");
    return t;
}

Tensor Tensor::make_contiguous(void* data, DType dtype,
                               std::initializer_list<std::int64_t> dims) {
    if (dims.size() == 0 || dims.size() > kMaxRank) {
        throw std::invalid_argument("Tensor::make_contiguous: rank must be in [1, 4]");
    }
    std::int64_t buf[kMaxRank] = {0, 0, 0, 0};
    std::uint8_t i = 0;
    for (std::int64_t d : dims) {
        buf[i++] = d;
    }
    return make_contiguous(data, dtype, buf, i);
}

Tensor Tensor::make_strided(void* data, DType dtype,
                            const std::int64_t* dims,
                            const std::int64_t* strides,
                            std::uint8_t rank) {
    validate_rank(rank, "Tensor::make_strided");
    if (dims == nullptr || strides == nullptr) {
        throw std::invalid_argument("Tensor::make_strided: null dims or strides");
    }

    Tensor t;
    t.rank = rank;
    t.dtype = dtype;
    t.data = data;

    for (std::uint8_t d = 0; d < rank; ++d) {
        if (dims[d] < 0) {
            throw std::invalid_argument("Tensor::make_strided: negative dimension");
        }
        if (strides[d] < 0) {
            throw std::invalid_argument("Tensor::make_strided: negative stride");
        }
        t.shape[d] = dims[d];
        t.strides[d] = strides[d];
    }

    if (t.strides[rank - 1] != 1) {
        throw std::invalid_argument("Tensor::make_strided: inner stride must be 1");
    }
    validate_quant_inner(t.dtype, t.shape, t.strides, t.rank, "Tensor::make_strided");
    return t;
}

bool Tensor::empty() const noexcept {
    if (rank == 0) {
        return true;
    }
    for (std::uint8_t d = 0; d < rank; ++d) {
        if (shape[d] == 0) {
            return true;
        }
    }
    return false;
}

bool Tensor::has_unit_inner_stride() const noexcept {
    return rank > 0 && rank <= kMaxRank && strides[rank - 1] == 1;
}

bool Tensor::is_contiguous() const noexcept {
    if (rank == 0 || rank > kMaxRank) {
        return false;
    }
    std::int64_t expected = 1;
    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        if (shape[d] < 0) {
            return false;
        }
        if (shape[d] > 1 && strides[d] != expected) {
            return false;
        }
        if (shape[d] == 0) {
            return true;
        }
        if (shape[d] > 0 && expected > std::numeric_limits<std::int64_t>::max() / shape[d]) {
            return false;
        }
        expected *= shape[d];
    }
    return strides[rank - 1] == 1;
}

std::int64_t Tensor::numel() const {
    if (rank == 0) {
        return 0;
    }
    if (rank > kMaxRank) {
        throw std::invalid_argument("Tensor::numel: invalid rank");
    }
    std::int64_t total = 1;
    for (std::uint8_t d = 0; d < rank; ++d) {
        total = checked_mul_i64(total, shape[d], "Tensor::numel");
    }
    return total;
}

std::size_t Tensor::row_bytes() const {
    validate_rank(rank, "Tensor::row_bytes");
    return dtype_row_bytes(dtype, shape[rank - 1]);
}

std::size_t Tensor::nbytes() const {
    if (empty()) {
        return 0;
    }
    validate_rank(rank, "Tensor::nbytes");
    const std::int64_t n = numel();
    return dtype_row_bytes(dtype, n);
}

Tensor Tensor::view(const std::int64_t* new_dims, std::uint8_t new_rank) const {
    if (!is_contiguous()) {
        throw std::invalid_argument("Tensor::view: tensor must be contiguous");
    }
    validate_rank(new_rank, "Tensor::view");
    if (new_dims == nullptr) {
        throw std::invalid_argument("Tensor::view: new_dims is null");
    }

    Tensor out = make_contiguous(data, dtype, new_dims, new_rank);
    if (out.numel() != numel()) {
        throw std::invalid_argument("Tensor::view: element count mismatch");
    }
    return out;
}

Tensor Tensor::view(std::initializer_list<std::int64_t> new_dims) const {
    if (new_dims.size() == 0 || new_dims.size() > kMaxRank) {
        throw std::invalid_argument("Tensor::view: rank must be in [1, 4]");
    }
    std::int64_t buf[kMaxRank] = {0, 0, 0, 0};
    std::uint8_t i = 0;
    for (std::int64_t d : new_dims) {
        buf[i++] = d;
    }
    return view(buf, i);
}

Tensor Tensor::slice(std::uint8_t dim, std::int64_t start, std::int64_t len) const {
    validate_rank(rank, "Tensor::slice");
    if (dim >= rank) {
        throw std::out_of_range("Tensor::slice: dimension out of range");
    }
    if (start < 0 || len < 0 || start > shape[dim] || len > shape[dim] - start) {
        throw std::out_of_range("Tensor::slice: range out of bounds");
    }

    Tensor out = *this;
    out.shape[dim] = len;

    const std::int64_t elem_off = checked_mul_i64(start, strides[dim], "Tensor::slice");
    const std::size_t off_bytes = elements_to_bytes(dtype, elem_off, "Tensor::slice");
    validate_quant_inner(out.dtype, out.shape, out.strides, out.rank, "Tensor::slice");

    if (out.data != nullptr) {
        out.data = static_cast<std::uint8_t*>(out.data) + off_bytes;
    }
    return out;
}

Tensor Tensor::row(std::int64_t index) const {
    validate_rank(rank, "Tensor::row");
    if (index < 0 || index >= shape[0]) {
        throw std::out_of_range("Tensor::row: index out of bounds");
    }
    if (rank == 1 && dtype_is_quantized(dtype)) {
        throw std::invalid_argument(
            "Tensor::row: cannot take scalar element view from 1D quantized tensor");
    }

    const std::int64_t elem_off = checked_mul_i64(index, strides[0], "Tensor::row");
    const std::size_t off_bytes = elements_to_bytes(dtype, elem_off, "Tensor::row");

    Tensor out;
    out.dtype = dtype;
    out.data = (data != nullptr) ? (static_cast<std::uint8_t*>(data) + off_bytes) : nullptr;

    if (rank == 1) {
        out.rank = 1;
        out.shape[0] = 1;
        out.strides[0] = 1;
    } else {
        out.rank = static_cast<std::uint8_t>(rank - 1);
        for (std::uint8_t d = 0; d < out.rank; ++d) {
            out.shape[d] = shape[d + 1];
            out.strides[d] = strides[d + 1];
        }
    }
    return out;
}

std::size_t Tensor::byte_offset(std::initializer_list<std::int64_t> indices) const {
    validate_rank(rank, "Tensor::byte_offset");
    if (indices.size() != rank) {
        throw std::invalid_argument("Tensor::byte_offset: index count must match rank");
    }

    std::int64_t elem_off = 0;
    std::uint8_t d = 0;
    for (std::int64_t idx : indices) {
        if (idx < 0 || idx >= shape[d]) {
            throw std::out_of_range("Tensor::byte_offset: index out of bounds");
        }
        const std::int64_t term = checked_mul_i64(idx, strides[d], "Tensor::byte_offset");
        if (elem_off > std::numeric_limits<std::int64_t>::max() - term) {
            throw std::overflow_error("Tensor::byte_offset: offset overflow");
        }
        elem_off += term;
        ++d;
    }
    return elements_to_bytes(dtype, elem_off, "Tensor::byte_offset");
}

}  // namespace synapse
