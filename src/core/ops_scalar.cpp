#include "core/ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace synapse::ops {
namespace {

constexpr double kPi = 3.14159265358979323846;

void write_kv_row(const float* src, Tensor dst_row, std::int64_t kv_dim) {
    if (dst_row.dtype == DType::FP32) {
        std::memcpy(dst_row.data, src, static_cast<std::size_t>(kv_dim) * sizeof(float));
    } else if (dst_row.dtype == DType::FP16) {
        auto* dst = dst_row.data_as<std::uint16_t>();
        for (std::int64_t i = 0; i < kv_dim; ++i) {
            dst[i] = f32_to_fp16(src[i]);
        }
    } else {
        throw std::invalid_argument("write_kv_row: unsupported KV cache dtype");
    }
}

void read_kv_row(Tensor src_row, float* dst, std::int64_t kv_dim) {
    dequantize_row(src_row.dtype, src_row.data, dst, kv_dim);
}

float llama3_rope_inv_freq(std::int64_t pair_idx,
                           std::int64_t rot_dim,
                           float freq_base,
                           float scaling_factor,
                           std::int64_t orig_ctx_len) {
    const double base_inv =
        1.0 / std::pow(static_cast<double>(freq_base),
                       static_cast<double>(2 * pair_idx) / static_cast<double>(rot_dim));
    if (scaling_factor <= 1.0f || orig_ctx_len <= 0) {
        return static_cast<float>(base_inv);
    }

    // Standard Llama-3 smooth frequency scaling factors.
    constexpr double kLowFreqFactor = 1.0;
    constexpr double kHighFreqFactor = 4.0;
    const double wavelen = 2.0 * kPi / base_inv;
    const double low_wavelen = static_cast<double>(orig_ctx_len) / kLowFreqFactor;
    const double high_wavelen = static_cast<double>(orig_ctx_len) / kHighFreqFactor;

    if (wavelen < high_wavelen) {
        return static_cast<float>(base_inv);
    }
    if (wavelen > low_wavelen) {
        return static_cast<float>(base_inv / static_cast<double>(scaling_factor));
    }
    const double smooth =
        (static_cast<double>(orig_ctx_len) / wavelen - kLowFreqFactor) /
        (kHighFreqFactor - kLowFreqFactor);
    const double scaled = (1.0 - smooth) * (base_inv / static_cast<double>(scaling_factor)) +
                          smooth * base_inv;
    return static_cast<float>(scaled);
}

void forward_chunk(const Model& model,
                   const std::int32_t* tokens,
                   std::int64_t pos,
                   std::int64_t seq_len,
                   std::int64_t kv_total_len,
                   const ExecParams& params,
                   StateCache& cache,
                   MemoryArena& arena,
                   float* out_logits,
                   bool emit_logits,
                   const LayerTraceFn& trace_cb) {
    const std::int64_t d_model = model.config.embedding_length;
    const std::int64_t n_heads = model.config.head_count;
    const std::int64_t n_kv_heads = model.config.head_count_kv;
    const std::int64_t head_dim = model.head_dim;
    const std::int64_t q_dim = n_heads * head_dim;
    const std::int64_t kv_dim = model.kv_dim;
    const std::int64_t d_ff = model.config.feed_forward_length;
    const std::int64_t vocab_size = model.config.vocab_size;
    const float eps = model.config.rms_norm_eps;

    const std::size_t mark = arena.checkpoint();
    auto* x = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * d_model));
    auto* norm_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * d_model));
    auto* q_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * q_dim));
    auto* k_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * kv_dim));
    auto* v_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * kv_dim));
    auto* attn_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * q_dim));
    auto* proj_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * d_model));
    auto* gate_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * d_ff));
    auto* up_buf = arena.alloc_scratch_array<float>(static_cast<std::size_t>(seq_len * d_ff));

    embedding(model.token_embd, tokens, seq_len, x);

    const std::int64_t n_layers = model.config.block_count;
    for (std::int64_t l = 0; l < n_layers; ++l) {
        if (!params.is_layer_active(l)) {
            if (trace_cb) {
                trace_cb(l, x, seq_len, d_model);
            }
            continue;
        }
        const TransformerLayerWeights& lw = model.layers[static_cast<std::size_t>(l)];

        // 1. Attention block
        rmsnorm(x, lw.attn_norm, seq_len, d_model, eps, norm_buf);
        matmul(norm_buf, lw.wq, seq_len, q_buf);
        matmul(norm_buf, lw.wk, seq_len, k_buf);
        matmul(norm_buf, lw.wv, seq_len, v_buf);
        add_bias(q_buf, lw.bq, seq_len, q_dim);
        add_bias(k_buf, lw.bk, seq_len, kv_dim);
        add_bias(v_buf, lw.bv, seq_len, kv_dim);

        rope(q_buf, seq_len, n_heads, head_dim, model.config.rope_dimension_count,
             pos, model.config.rope_freq_base, model.rope_type,
             model.config.rope_scaling_factor, model.config.rope_orig_context_length,
             model.config.rope_scaling_type);
        rope(k_buf, seq_len, n_kv_heads, head_dim, model.config.rope_dimension_count,
             pos, model.config.rope_freq_base, model.rope_type,
             model.config.rope_scaling_factor, model.config.rope_orig_context_length,
             model.config.rope_scaling_type);

        if (params.kv_write_policy != KVWritePolicy::READ_ONLY) {
            for (std::int64_t s = 0; s < seq_len; ++s) {
                write_kv_row(k_buf + s * kv_dim, cache.key_row(l, pos + s), kv_dim);
                write_kv_row(v_buf + s * kv_dim, cache.value_row(l, pos + s), kv_dim);
            }
        }

        tiled_online_attention(q_buf, seq_len, n_heads, n_kv_heads, head_dim,
                               l, pos, kv_total_len, cache, arena, attn_buf);

        matmul(attn_buf, lw.wo, seq_len, proj_buf);
        add(x, proj_buf, seq_len, d_model, false, x);

        // 2. SwiGLU FFN block
        rmsnorm(x, lw.ffn_norm, seq_len, d_model, eps, norm_buf);
        matmul(norm_buf, lw.w_gate, seq_len, gate_buf);
        matmul(norm_buf, lw.w_up, seq_len, up_buf);
        silu(gate_buf, seq_len * d_ff, gate_buf);
        mul(gate_buf, up_buf, seq_len * d_ff, gate_buf);
        matmul(gate_buf, lw.w_down, seq_len, proj_buf);
        add(x, proj_buf, seq_len, d_model, false, x);

        if (trace_cb) {
            trace_cb(l, x, seq_len, d_model);
        }
    }

    if (emit_logits && out_logits != nullptr) {
        if (params.compute_all_logits) {
            rmsnorm(x, model.output_norm, seq_len, d_model, eps, norm_buf);
            matmul(norm_buf, model.output_weight, seq_len, out_logits);
        } else {
            const float* last_hidden = x + (seq_len - 1) * d_model;
            rmsnorm(last_hidden, model.output_norm, 1, d_model, eps, norm_buf);
            matmul(norm_buf, model.output_weight, 1, out_logits);
        }
        (void)vocab_size;
    }

    arena.restore(mark);
}

}  // namespace

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal FP16 -> normalize to FP32.
        std::uint32_t m = mant;
        std::uint32_t e = 127U - 14U;
        while ((m & 0x0400U) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFU;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31U) {
        // Inf or NaN (preserve quiet bit/payload).
        const std::uint32_t f_mant = (mant != 0) ? ((mant << 13) | 0x00400000U) : 0U;
        return std::bit_cast<float>(sign | 0x7F800000U | f_mant);
    }
    const std::uint32_t f_exp = (exp + (127U - 15U)) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

std::uint16_t f32_to_fp16(float f) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFU;

    if (((bits >> 23) & 0xFFU) == 0xFFU) {
        // Inf or NaN.
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant != 0 ? 0x0200U : 0U));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;  // Underflow to signed zero.
        }
        mant |= 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        const std::uint32_t round_bit = 1U << (shift - 1);
        const std::uint32_t mask = (1U << shift) - 1U;
        std::uint32_t out_m = mant >> shift;
        const std::uint32_t rem = mant & mask;
        if (rem > round_bit || (rem == round_bit && (out_m & 1U) != 0)) {
            ++out_m;
        }
        return static_cast<std::uint16_t>(sign | out_m);
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);  // Overflow to Inf.
    }

    // Round-to-nearest-even for normal range.
    const std::uint32_t rem = mant & 0x1FFFU;
    std::uint32_t out_m = mant >> 13;
    std::uint32_t out_e = static_cast<std::uint32_t>(exp);
    if (rem > 0x1000U || (rem == 0x1000U && (out_m & 1U) != 0)) {
        ++out_m;
        if (out_m == 0x0400U) {
            out_m = 0;
            ++out_e;
            if (out_e >= 31U) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
        }
    }
    return static_cast<std::uint16_t>(sign | (out_e << 10) | out_m);
}

float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

std::uint16_t f32_to_bf16(float f) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
    if (((bits >> 23) & 0xFFU) == 0xFFU && (bits & 0x007FFFFFU) != 0) {
        // Preserve quiet NaN.
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    // Round-to-nearest-even.
    const std::uint32_t rounding_bias = 0x7FFFU + ((bits >> 16) & 1U);
    bits += rounding_bias;
    return static_cast<std::uint16_t>(bits >> 16);
}

void dequantize_row_fp32(const void* src, float* dst, std::int64_t ncols) {
    if (ncols <= 0) {
        return;
    }
    std::memcpy(dst, src, static_cast<std::size_t>(ncols) * sizeof(float));
}

void dequantize_row_fp16(const void* src, float* dst, std::int64_t ncols) {
    const auto* s = static_cast<const std::uint16_t*>(src);
    for (std::int64_t i = 0; i < ncols; ++i) {
        dst[i] = fp16_to_f32(s[i]);
    }
}

void dequantize_row_bf16(const void* src, float* dst, std::int64_t ncols) {
    const auto* s = static_cast<const std::uint16_t*>(src);
    for (std::int64_t i = 0; i < ncols; ++i) {
        dst[i] = bf16_to_f32(s[i]);
    }
}

void dequantize_row(DType dt, const void* src, float* dst, std::int64_t ncols) {
    switch (dt) {
        case DType::FP32:
            dequantize_row_fp32(src, dst, ncols);
            return;
        case DType::FP16:
            dequantize_row_fp16(src, dst, ncols);
            return;
        case DType::BF16:
            dequantize_row_bf16(src, dst, ncols);
            return;
        default:
            throw std::runtime_error(
                std::string("dequantize_row: dtype ") + dtype_name(dt) +
                " is not implemented in M1 (quantized kernels arrive in M3)");
    }
}

void embedding(const Tensor& weight, const std::int32_t* tokens,
               std::int64_t seq_len, float* out) {
    if (weight.rank != 2) {
        throw std::invalid_argument("embedding: weight must be 2D [vocab_size, d_model]");
    }
    const std::int64_t vocab_size = weight.shape[0];
    const std::int64_t d_model = weight.shape[1];
    const std::size_t rb = weight.row_bytes();
    const auto* base = static_cast<const std::uint8_t*>(weight.data);

    for (std::int64_t s = 0; s < seq_len; ++s) {
        const std::int32_t tid = tokens[s];
        if (tid < 0 || static_cast<std::int64_t>(tid) >= vocab_size) {
            throw std::out_of_range("embedding: token ID " + std::to_string(tid) +
                                    " out of [0, " + std::to_string(vocab_size) + ")");
        }
        const void* row_ptr = base + static_cast<std::size_t>(tid) * rb;
        dequantize_row(weight.dtype, row_ptr, out + s * d_model, d_model);
    }
}

void matmul(const float* x, const Tensor& w, std::int64_t seq_len, float* out) {
    if (w.rank != 2 || !w.has_unit_inner_stride()) {
        throw std::invalid_argument("matmul: weight must be 2D [out, in] with unit inner stride");
    }
    const std::int64_t out_dim = w.shape[0];
    const std::int64_t in_dim = w.shape[1];
    const std::size_t w_row_stride_elems = static_cast<std::size_t>(w.strides[0]);

    for (std::int64_t o = 0; o < out_dim; ++o) {
        if (w.dtype == DType::FP32) {
            const float* w_row = w.data_as<float>() + static_cast<std::size_t>(o) * w_row_stride_elems;
            for (std::int64_t s = 0; s < seq_len; ++s) {
                const float* x_row = x + s * in_dim;
                float acc = 0.0f;
                for (std::int64_t k = 0; k < in_dim; ++k) {
                    acc += x_row[k] * w_row[k];
                }
                out[s * out_dim + o] = acc;
            }
        } else if (w.dtype == DType::FP16) {
            const auto* w_row =
                w.data_as<std::uint16_t>() + static_cast<std::size_t>(o) * w_row_stride_elems;
            for (std::int64_t s = 0; s < seq_len; ++s) {
                const float* x_row = x + s * in_dim;
                float acc = 0.0f;
                for (std::int64_t k = 0; k < in_dim; ++k) {
                    acc += x_row[k] * fp16_to_f32(w_row[k]);
                }
                out[s * out_dim + o] = acc;
            }
        } else if (w.dtype == DType::BF16) {
            const auto* w_row =
                w.data_as<std::uint16_t>() + static_cast<std::size_t>(o) * w_row_stride_elems;
            for (std::int64_t s = 0; s < seq_len; ++s) {
                const float* x_row = x + s * in_dim;
                float acc = 0.0f;
                for (std::int64_t k = 0; k < in_dim; ++k) {
                    acc += x_row[k] * bf16_to_f32(w_row[k]);
                }
                out[s * out_dim + o] = acc;
            }
        } else {
            throw std::runtime_error(
                std::string("matmul: dtype ") + dtype_name(w.dtype) +
                " is not implemented in M1 (quantized dot kernels arrive in M3)");
        }
    }
}

void rmsnorm(const float* x, const Tensor& weight, std::int64_t seq_len,
             std::int64_t dim, float eps, float* out) {
    if (weight.rank != 1 || weight.shape[0] != dim) {
        throw std::invalid_argument("rmsnorm: weight shape mismatch");
    }
    if (dim <= 0) {
        throw std::invalid_argument("rmsnorm: dim must be positive");
    }

    for (std::int64_t s = 0; s < seq_len; ++s) {
        const float* xr = x + s * dim;
        float* orow = out + s * dim;
        double sum_sq = 0.0;
        for (std::int64_t i = 0; i < dim; ++i) {
            const double v = static_cast<double>(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));

        if (weight.dtype == DType::FP32) {
            const float* w = weight.data_as<float>();
            for (std::int64_t i = 0; i < dim; ++i) {
                orow[i] = xr[i] * inv_rms * w[i];
            }
        } else if (weight.dtype == DType::FP16) {
            const auto* w = weight.data_as<std::uint16_t>();
            for (std::int64_t i = 0; i < dim; ++i) {
                orow[i] = xr[i] * inv_rms * fp16_to_f32(w[i]);
            }
        } else if (weight.dtype == DType::BF16) {
            const auto* w = weight.data_as<std::uint16_t>();
            for (std::int64_t i = 0; i < dim; ++i) {
                orow[i] = xr[i] * inv_rms * bf16_to_f32(w[i]);
            }
        } else {
            throw std::runtime_error(std::string("rmsnorm: unsupported weight dtype ") +
                                     dtype_name(weight.dtype));
        }
    }
}

void layernorm(const float* x, const float* gamma, const float* beta,
               std::int64_t seq_len, std::int64_t dim, float eps, float* out) {
    if (dim <= 0) {
        throw std::invalid_argument("layernorm: dim must be positive");
    }
    for (std::int64_t s = 0; s < seq_len; ++s) {
        const float* xr = x + s * dim;
        float* orow = out + s * dim;
        double sum = 0.0;
        for (std::int64_t i = 0; i < dim; ++i) {
            sum += static_cast<double>(xr[i]);
        }
        const double mean = sum / static_cast<double>(dim);
        double var_sum = 0.0;
        for (std::int64_t i = 0; i < dim; ++i) {
            const double d = static_cast<double>(xr[i]) - mean;
            var_sum += d * d;
        }
        const float inv_std = static_cast<float>(
            1.0 / std::sqrt(var_sum / static_cast<double>(dim) + static_cast<double>(eps)));
        const float fmean = static_cast<float>(mean);
        for (std::int64_t i = 0; i < dim; ++i) {
            float v = (xr[i] - fmean) * inv_std;
            if (gamma) v *= gamma[i];
            if (beta) v += beta[i];
            orow[i] = v;
        }
    }
}

void rope(float* x,
          std::int64_t seq_len,
          std::int64_t n_heads,
          std::int64_t head_dim,
          std::int64_t rot_dim,
          std::int64_t start_pos,
          float freq_base,
          RoPEType rope_type,
          float scaling_factor,
          std::int64_t orig_ctx_len,
          std::string_view scaling_type) {
    if (rot_dim <= 0 || rot_dim > head_dim || (rot_dim % 2) != 0) {
        throw std::invalid_argument("rope: rot_dim must be even and in (0, head_dim]");
    }
    if (!std::isfinite(freq_base) || freq_base <= 0.0f) {
        throw std::invalid_argument("rope: freq_base must be finite and positive");
    }

    const bool is_llama3 = (scaling_type == "llama3");
    const std::int64_t half_rot = rot_dim / 2;
    const std::int64_t stride_s = n_heads * head_dim;

    for (std::int64_t s = 0; s < seq_len; ++s) {
        const double pos = static_cast<double>(start_pos + s);
        for (std::int64_t i = 0; i < half_rot; ++i) {
            const float inv_freq = is_llama3
                ? llama3_rope_inv_freq(i, rot_dim, freq_base, scaling_factor, orig_ctx_len)
                : static_cast<float>(
                      1.0 / std::pow(static_cast<double>(freq_base),
                                     static_cast<double>(2 * i) / static_cast<double>(rot_dim)));
            const double theta = pos * static_cast<double>(inv_freq);
            const float cos_t = static_cast<float>(std::cos(theta));
            const float sin_t = static_cast<float>(std::sin(theta));

            for (std::int64_t h = 0; h < n_heads; ++h) {
                float* vec = x + s * stride_s + h * head_dim;
                if (rope_type == RoPEType::INTERLEAVED) {
                    const float x0 = vec[2 * i];
                    const float x1 = vec[2 * i + 1];
                    vec[2 * i] = x0 * cos_t - x1 * sin_t;
                    vec[2 * i + 1] = x0 * sin_t + x1 * cos_t;
                } else {
                    const float x0 = vec[i];
                    const float x1 = vec[i + half_rot];
                    vec[i] = x0 * cos_t - x1 * sin_t;
                    vec[i + half_rot] = x0 * sin_t + x1 * cos_t;
                }
            }
        }
    }
}

void softmax(const float* x, std::int64_t rows, std::int64_t cols, float* out) {
    if (cols <= 0) {
        return;
    }
    for (std::int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        float max_v = xr[0];
        for (std::int64_t c = 1; c < cols; ++c) {
            if (xr[c] > max_v) {
                max_v = xr[c];
            }
        }
        if (!std::isfinite(max_v)) {
            const float fill = (max_v < 0.0f) ? 0.0f : std::numeric_limits<float>::quiet_NaN();
            for (std::int64_t c = 0; c < cols; ++c) {
                orow[c] = fill;
            }
            continue;
        }
        double sum = 0.0;
        for (std::int64_t c = 0; c < cols; ++c) {
            const double e = std::exp(static_cast<double>(xr[c] - max_v));
            orow[c] = static_cast<float>(e);
            sum += e;
        }
        if (sum > 0.0) {
            const float inv = static_cast<float>(1.0 / sum);
            for (std::int64_t c = 0; c < cols; ++c) {
                orow[c] *= inv;
            }
        }
    }
}

void silu(const float* x, std::int64_t n, float* out) {
    for (std::int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        out[i] = v / (1.0f + std::exp(-v));
    }
}

void gelu(const float* x, std::int64_t n, float* out) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (std::int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

void add(const float* a, const float* b, std::int64_t rows, std::int64_t cols,
         bool b_broadcast_row, float* out) {
    if (b_broadcast_row) {
        for (std::int64_t r = 0; r < rows; ++r) {
            for (std::int64_t c = 0; c < cols; ++c) {
                out[r * cols + c] = a[r * cols + c] + b[c];
            }
        }
    } else {
        const std::int64_t n = rows * cols;
        for (std::int64_t i = 0; i < n; ++i) {
            out[i] = a[i] + b[i];
        }
    }
}

void add_bias(float* x, const Tensor& bias, std::int64_t seq_len, std::int64_t cols) {
    if (bias.rank == 0 || bias.data == nullptr) {
        return;
    }
    if (bias.rank != 1 || bias.shape[0] != cols) {
        throw std::invalid_argument("add_bias: bias shape mismatch");
    }
    if (bias.dtype == DType::FP32) {
        add(x, bias.data_as<float>(), seq_len, cols, true, x);
    } else if (bias.dtype == DType::FP16) {
        const auto* b = bias.data_as<std::uint16_t>();
        for (std::int64_t s = 0; s < seq_len; ++s) {
            for (std::int64_t c = 0; c < cols; ++c) {
                x[s * cols + c] += fp16_to_f32(b[c]);
            }
        }
    } else if (bias.dtype == DType::BF16) {
        const auto* b = bias.data_as<std::uint16_t>();
        for (std::int64_t s = 0; s < seq_len; ++s) {
            for (std::int64_t c = 0; c < cols; ++c) {
                x[s * cols + c] += bf16_to_f32(b[c]);
            }
        }
    } else {
        throw std::runtime_error(std::string("add_bias: unsupported bias dtype ") +
                                 dtype_name(bias.dtype));
    }
}

void mul(const float* a, const float* b, std::int64_t n, float* out) {
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void scale(const float* x, float factor, std::int64_t n, float* out) {
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = x[i] * factor;
    }
}

void transpose_2d(const float* x, std::int64_t rows, std::int64_t cols, float* out) {
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) {
            out[c * rows + r] = x[r * cols + c];
        }
    }
}

void concat_last_dim(const float* a, std::int64_t a_cols,
                     const float* b, std::int64_t b_cols,
                     std::int64_t rows, float* out) {
    const std::int64_t out_cols = a_cols + b_cols;
    for (std::int64_t r = 0; r < rows; ++r) {
        std::memcpy(out + r * out_cols, a + r * a_cols,
                    static_cast<std::size_t>(a_cols) * sizeof(float));
        std::memcpy(out + r * out_cols + a_cols, b + r * b_cols,
                    static_cast<std::size_t>(b_cols) * sizeof(float));
    }
}

void causal_mask(float* scores, std::int64_t seq_len, std::int64_t kv_len,
                 std::int64_t query_pos_start) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (std::int64_t s = 0; s < seq_len; ++s) {
        const std::int64_t q_pos = query_pos_start + s;
        float* row = scores + s * kv_len;
        for (std::int64_t k = q_pos + 1; k < kv_len; ++k) {
            if (k >= 0) {
                row[k] = neg_inf;
            }
        }
    }
}

void tiled_online_attention(const float* q,
                            std::int64_t seq_len,
                            std::int64_t n_heads,
                            std::int64_t n_kv_heads,
                            std::int64_t head_dim,
                            std::int64_t layer_idx,
                            std::int64_t query_pos_start,
                            std::int64_t kv_total_len,
                            const StateCache& cache,
                            MemoryArena& arena,
                            float* out) {
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
        throw std::invalid_argument("tiled_online_attention: invalid GQA head counts");
    }
    if (kv_total_len < 0 || kv_total_len > cache.max_seq()) {
        throw std::out_of_range("tiled_online_attention: kv_total_len out of cache bounds");
    }

    const std::int64_t kv_group = n_heads / n_kv_heads;
    const std::int64_t q_dim = n_heads * head_dim;
    const std::int64_t kv_dim = n_kv_heads * head_dim;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // O(1) scratch w.r.t. kv_len: only 1 KV row scratch + 1 head accumulator + tile score buf.
    const std::size_t mark = arena.checkpoint();
    auto* k_row = arena.alloc_scratch_array<float>(static_cast<std::size_t>(kv_dim));
    auto* v_row = arena.alloc_scratch_array<float>(static_cast<std::size_t>(kv_dim));
    auto* o_acc = arena.alloc_scratch_array<float>(static_cast<std::size_t>(head_dim));
    auto* tile_scores = arena.alloc_scratch_array<float>(static_cast<std::size_t>(kAttentionTileKV));

    for (std::int64_t s = 0; s < seq_len; ++s) {
        const std::int64_t q_pos = query_pos_start + s;
        const std::int64_t valid_kv = std::min(kv_total_len, q_pos + 1);
        const float* q_tok = q + s * q_dim;
        float* o_tok = out + s * q_dim;

        for (std::int64_t h = 0; h < n_heads; ++h) {
            const std::int64_t kvh = h / kv_group;
            const float* q_vec = q_tok + h * head_dim;
            float* o_vec = o_tok + h * head_dim;

            if (valid_kv <= 0) {
                std::fill(o_vec, o_vec + head_dim, 0.0f);
                continue;
            }

            std::fill(o_acc, o_acc + head_dim, 0.0f);
            float m_i = -std::numeric_limits<float>::infinity();
            float l_i = 0.0f;

            for (std::int64_t tile_start = 0; tile_start < valid_kv;
                 tile_start += kAttentionTileKV) {
                const std::int64_t tile_end = std::min(valid_kv, tile_start + kAttentionTileKV);
                const std::int64_t tile_len = tile_end - tile_start;

                // 1. Compute scores for this KV tile and tile max.
                float m_tile = -std::numeric_limits<float>::infinity();
                for (std::int64_t t = 0; t < tile_len; ++t) {
                    const std::int64_t k_pos = tile_start + t;
                    read_kv_row(cache.key_row(layer_idx, k_pos), k_row, kv_dim);
                    const float* kh = k_row + kvh * head_dim;
                    float dot = 0.0f;
                    for (std::int64_t d = 0; d < head_dim; ++d) {
                        dot += q_vec[d] * kh[d];
                    }
                    const float sc = dot * inv_sqrt_d;
                    tile_scores[t] = sc;
                    if (sc > m_tile) {
                        m_tile = sc;
                    }
                }

                // 2. Online softmax rescale of running accumulator.
                const float m_new = std::max(m_i, m_tile);
                const float alpha = std::isfinite(m_i) ? std::exp(m_i - m_new) : 0.0f;
                l_i *= alpha;
                for (std::int64_t d = 0; d < head_dim; ++d) {
                    o_acc[d] *= alpha;
                }

                // 3. Accumulate exp(score - m_new) * V for this tile.
                for (std::int64_t t = 0; t < tile_len; ++t) {
                    const std::int64_t k_pos = tile_start + t;
                    const float p = std::exp(tile_scores[t] - m_new);
                    l_i += p;
                    read_kv_row(cache.value_row(layer_idx, k_pos), v_row, kv_dim);
                    const float* vh = v_row + kvh * head_dim;
                    for (std::int64_t d = 0; d < head_dim; ++d) {
                        o_acc[d] += p * vh[d];
                    }
                }
                m_i = m_new;
            }

            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (std::int64_t d = 0; d < head_dim; ++d) {
                o_vec[d] = o_acc[d] * inv_l;
            }
        }
    }

    arena.restore(mark);
}

void forward(const Model& model,
             const std::int32_t* tokens,
             const ExecParams& params,
             StateCache& cache,
             MemoryArena& arena,
             float* out_logits,
             const LayerTraceFn& trace_cb) {
    if (params.seq_len <= 0) {
        throw std::invalid_argument("forward: seq_len must be positive");
    }
    if (params.pos < 0 || params.pos > cache.max_seq() ||
        params.seq_len > cache.max_seq() - params.pos) {
        throw std::out_of_range("forward: [pos, pos + seq_len) exceeds KV cache capacity");
    }
    if (params.kv_write_policy == KVWritePolicy::APPEND && params.pos != cache.length()) {
        throw std::invalid_argument(
            "forward: APPEND requires params.pos == cache.length()");
    }
    if (tokens == nullptr) {
        throw std::invalid_argument("forward: tokens pointer is null");
    }
    if (out_logits == nullptr) {
        throw std::invalid_argument("forward: out_logits pointer is null");
    }

    const std::int64_t vocab_size = model.config.vocab_size;
    std::int64_t remaining = params.seq_len;
    std::int64_t cur_pos = params.pos;
    std::int64_t tok_off = 0;

    while (remaining > 0) {
        const std::int64_t chunk_len = std::min(remaining, kMaxPrefillChunk);
        const bool is_last_chunk = (remaining == chunk_len);
        const bool emit_logits = params.compute_all_logits || is_last_chunk;
        float* chunk_logits = params.compute_all_logits
                                  ? (out_logits + tok_off * vocab_size)
                                  : out_logits;

        const std::int64_t kv_total = (params.kv_write_policy == KVWritePolicy::READ_ONLY)
                                          ? ((params.kv_len > 0) ? params.kv_len : cache.length())
                                          : std::max(cache.length(), cur_pos + chunk_len);

        forward_chunk(model, tokens + tok_off, cur_pos, chunk_len, kv_total,
                      params, cache, arena, chunk_logits, emit_logits, trace_cb);

        if (params.kv_write_policy == KVWritePolicy::APPEND) {
            cache.commit(cur_pos + chunk_len);
        }

        cur_pos += chunk_len;
        tok_off += chunk_len;
        remaining -= chunk_len;
    }
}

}  // namespace synapse::ops
