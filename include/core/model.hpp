#pragma once

#include "core/gguf.hpp"
#include "core/tensor.hpp"

#include <cstdint>
#include <vector>

namespace synapse {

enum class RoPEType : std::uint8_t {
    INTERLEAVED = 0,     // Classic Llama pair rotation: (2i, 2i+1)
    NEOX_HALF_SPLIT = 1, // Qwen2 / NeoX rotation: (i, i + rot_dim/2)
};

struct TransformerLayerWeights {
    Tensor attn_norm;  // [d_model]
    Tensor wq;         // [n_heads * head_dim, d_model]
    Tensor wk;         // [n_kv_heads * head_dim, d_model]
    Tensor wv;         // [n_kv_heads * head_dim, d_model]
    Tensor wo;         // [d_model, n_heads * head_dim]

    // Optional QKV biases (e.g. Qwen2 / Qwen2.5).
    Tensor bq;         // rank == 0 if absent
    Tensor bk;         // rank == 0 if absent
    Tensor bv;         // rank == 0 if absent

    Tensor ffn_norm;   // [d_model]
    Tensor w_gate;     // [d_ff, d_model]
    Tensor w_up;       // [d_ff, d_model]
    Tensor w_down;     // [d_model, d_ff]
};

// Shape-parameterized Transformer graph descriptor holding non-owning views into GGUFFile.
struct Model {
    ModelConfig config;
    RoPEType rope_type = RoPEType::INTERLEAVED;
    std::int64_t head_dim = 0;
    std::int64_t kv_dim = 0;
    bool has_tied_embeddings = false;

    Tensor token_embd;     // [vocab_size, d_model]
    Tensor output_norm;    // [d_model]
    Tensor output_weight;  // [vocab_size, d_model] (tied or separate)

    std::vector<TransformerLayerWeights> layers;
};

}  // namespace synapse
