#pragma once

#include "core/arena.hpp"
#include "core/dtype.hpp"
#include "core/exec_params.hpp"
#include "core/model.hpp"
#include "core/state_cache.hpp"
#include "core/tensor.hpp"

#include <cstdint>
#include <functional>
#include <string_view>

namespace synapse::ops {

inline constexpr std::int64_t kMaxPrefillChunk = 512;
inline constexpr std::int64_t kAttentionTileKV = 64;

// IEEE-754 FP16 / BF16 bit-cast conversions (no third-party dependencies).
float fp16_to_f32(std::uint16_t h) noexcept;
std::uint16_t f32_to_fp16(float f) noexcept;
float bf16_to_f32(std::uint16_t b) noexcept;
std::uint16_t f32_to_bf16(float f) noexcept;

// Scalar row dequantizers (M1 supports FP32/FP16/BF16; quantized types added in M3).
void dequantize_row_fp32(const void* src, float* dst, std::int64_t ncols);
void dequantize_row_fp16(const void* src, float* dst, std::int64_t ncols);
void dequantize_row_bf16(const void* src, float* dst, std::int64_t ncols);
void dequantize_row(DType dt, const void* src, float* dst, std::int64_t ncols);

// Stateless core FP32/FP16/BF16 primitives.
void embedding(const Tensor& weight, const std::int32_t* tokens,
               std::int64_t seq_len, float* out);

// x: [seq_len, in], w: [out_features, in], out: [seq_len, out_features].
void matmul(const float* x, const Tensor& w, std::int64_t seq_len, float* out);

void rmsnorm(const float* x, const Tensor& weight, std::int64_t seq_len,
             std::int64_t dim, float eps, float* out);

void layernorm(const float* x, const float* gamma, const float* beta,
               std::int64_t seq_len, std::int64_t dim, float eps, float* out);

void rope(float* x,
          std::int64_t seq_len,
          std::int64_t n_heads,
          std::int64_t head_dim,
          std::int64_t rot_dim,
          std::int64_t start_pos,
          float freq_base,
          RoPEType rope_type,
          float scaling_factor = 1.0f,
          std::int64_t orig_ctx_len = 0,
          std::string_view scaling_type = {});

void softmax(const float* x, std::int64_t rows, std::int64_t cols, float* out);
void silu(const float* x, std::int64_t n, float* out);
void gelu(const float* x, std::int64_t n, float* out);
void add(const float* a, const float* b, std::int64_t rows, std::int64_t cols,
         bool b_broadcast_row, float* out);
void add_bias(float* x, const Tensor& bias, std::int64_t seq_len, std::int64_t cols);
void mul(const float* a, const float* b, std::int64_t n, float* out);
void scale(const float* x, float factor, std::int64_t n, float* out);
void transpose_2d(const float* x, std::int64_t rows, std::int64_t cols, float* out);
void concat_last_dim(const float* a, std::int64_t a_cols,
                     const float* b, std::int64_t b_cols,
                     std::int64_t rows, float* out);
void causal_mask(float* scores, std::int64_t seq_len, std::int64_t kv_len,
                 std::int64_t query_pos_start);

// Head-by-head tiled online-softmax GQA attention reading K/V from StateCache.
// Scratch memory is O(1) w.r.t. kv_len (no H x S x kv_len score matrix allocated).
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
                            float* out);

// Optional per-layer hidden-state observer for Tier 1 PyTorch parity checks.
using LayerTraceFn = std::function<void(std::int64_t layer_idx,
                                        const float* hidden,
                                        std::int64_t seq_len,
                                        std::int64_t d_model)>;

// Full Transformer forward pass (zero heap allocations inside forward loop).
// When params.compute_all_logits == false, out_logits must hold [vocab_size].
// When params.compute_all_logits == true, out_logits must hold [params.seq_len * vocab_size].
void forward(const Model& model,
             const std::int32_t* tokens,
             const ExecParams& params,
             StateCache& cache,
             MemoryArena& arena,
             float* out_logits,
             const LayerTraceFn& trace_cb = nullptr);

}  // namespace synapse::ops
