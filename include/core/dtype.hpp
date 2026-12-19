#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace synapse {

enum class DType : std::uint8_t {
    FP32 = 0,
    BF16 = 1,
    FP16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Q4_K = 5,
    Q5_K = 6,
    Q6_K = 7,
    Q8_K = 8,
    INT32 = 9,
};

inline constexpr std::int64_t QK4_0 = 32;
inline constexpr std::int64_t QK8_0 = 32;
inline constexpr std::int64_t QK_K = 256;
inline constexpr std::int64_t K_SCALE_SIZE = 12;

// Standard GGML packed block layouts (FP16 stored as raw uint16_t bits).
struct BlockQ4_0 {
    std::uint16_t d;                    // FP16 delta
    std::uint8_t qs[QK4_0 / 2];         // 32 nibbles (4-bit)
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ8_0 {
    std::uint16_t d;                    // FP16 delta
    std::int8_t qs[QK8_0];              // 32 int8 quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ4_K {
    std::uint16_t d;                    // FP16 super-block scale
    std::uint16_t dmin;                 // FP16 super-block min
    std::uint8_t scales[K_SCALE_SIZE];  // packed 6-bit scales & mins
    std::uint8_t qs[QK_K / 2];          // 256 nibbles (4-bit)
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockQ5_K {
    std::uint16_t d;                    // FP16 super-block scale
    std::uint16_t dmin;                 // FP16 super-block min
    std::uint8_t scales[K_SCALE_SIZE];  // packed 6-bit scales & mins
    std::uint8_t qh[QK_K / 8];          // high 5th bit per quant
    std::uint8_t qs[QK_K / 2];          // low 4 bits per quant
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

struct BlockQ6_K {
    std::uint8_t ql[QK_K / 2];          // low 4 bits
    std::uint8_t qh[QK_K / 4];          // high 2 bits
    std::int8_t scales[QK_K / 16];      // 16 sub-block scales (16 elems each)
    std::uint16_t d;                    // FP16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

struct BlockQ8_K {
    float d;                            // FP32 delta
    std::int8_t qs[QK_K];               // 256 int8 quants
    std::int16_t bsums[QK_K / 16];      // sums of 16-element sub-blocks
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K must be 292 bytes");

inline constexpr const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:  return "FP32";
        case DType::BF16:  return "BF16";
        case DType::FP16:  return "FP16";
        case DType::Q8_0:  return "Q8_0";
        case DType::Q4_0:  return "Q4_0";
        case DType::Q4_K:  return "Q4_K";
        case DType::Q5_K:  return "Q5_K";
        case DType::Q6_K:  return "Q6_K";
        case DType::Q8_K:  return "Q8_K";
        case DType::INT32: return "INT32";
    }
    return "UNKNOWN";
}

inline constexpr bool dtype_is_quantized(DType dt) noexcept {
    switch (dt) {
        case DType::Q8_0:
        case DType::Q4_0:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::Q8_K:
            return true;
        case DType::FP32:
        case DType::BF16:
        case DType::FP16:
        case DType::INT32:
            return false;
    }
    return false;
}

inline constexpr std::int64_t dtype_block_size(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:  return 1;
        case DType::BF16:  return 1;
        case DType::FP16:  return 1;
        case DType::INT32: return 1;
        case DType::Q8_0:  return QK8_0;
        case DType::Q4_0:  return QK4_0;
        case DType::Q4_K:  return QK_K;
        case DType::Q5_K:  return QK_K;
        case DType::Q6_K:  return QK_K;
        case DType::Q8_K:  return QK_K;
    }
    return 0;
}

inline constexpr std::size_t dtype_block_bytes(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:  return sizeof(float);
        case DType::BF16:  return sizeof(std::uint16_t);
        case DType::FP16:  return sizeof(std::uint16_t);
        case DType::INT32: return sizeof(std::int32_t);
        case DType::Q8_0:  return sizeof(BlockQ8_0);
        case DType::Q4_0:  return sizeof(BlockQ4_0);
        case DType::Q4_K:  return sizeof(BlockQ4_K);
        case DType::Q5_K:  return sizeof(BlockQ5_K);
        case DType::Q6_K:  return sizeof(BlockQ6_K);
        case DType::Q8_K:  return sizeof(BlockQ8_K);
    }
    return 0;
}

inline std::size_t dtype_row_bytes(DType dt, std::int64_t ncols) {
    if (ncols < 0) {
        throw std::invalid_argument("dtype_row_bytes: ncols must be non-negative");
    }
    const std::int64_t bs = dtype_block_size(dt);
    const std::size_t bb = dtype_block_bytes(dt);
    if (bs <= 0 || bb == 0) {
        throw std::invalid_argument("dtype_row_bytes: unsupported DType");
    }
    if ((ncols % bs) != 0) {
        throw std::invalid_argument(
            std::string("dtype_row_bytes: ncols must be divisible by block size for ") +
            dtype_name(dt));
    }
    const std::size_t num_blocks = static_cast<std::size_t>(ncols / bs);
    if (num_blocks > std::numeric_limits<std::size_t>::max() / bb) {
        throw std::overflow_error("dtype_row_bytes: byte size overflow");
    }
    return num_blocks * bb;
}

}  // namespace synapse
