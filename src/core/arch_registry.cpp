#include "core/arch_registry.hpp"

#include <stdexcept>
#include <string>

namespace synapse {
namespace {

void check_shape_2d(const Tensor& t, std::int64_t d0, std::int64_t d1, const std::string& name) {
    if (t.rank != 2 || t.shape[0] != d0 || t.shape[1] != d1) {
        throw std::runtime_error(
            "ArchRegistry: tensor '" + name + "' expected shape [" + std::to_string(d0) + ", " +
            std::to_string(d1) + "], got rank=" + std::to_string(t.rank) + " [" +
            std::to_string(t.shape[0]) + ", " + std::to_string(t.shape[1]) + "]");
    }
}

void check_shape_1d(const Tensor& t, std::int64_t d0, const std::string& name) {
    if (t.rank != 1 || t.shape[0] != d0) {
        throw std::runtime_error(
            "ArchRegistry: tensor '" + name + "' expected shape [" + std::to_string(d0) +
            "], got rank=" + std::to_string(t.rank) + " [" + std::to_string(t.shape[0]) + "]");
    }
}

Tensor get_optional_bias(const GGUFFile& gguf, const std::string& name, std::int64_t expected) {
    const auto* info = gguf.find_tensor(name);
    if (!info) {
        return Tensor{};
    }
    check_shape_1d(info->tensor, expected, name);
    return info->tensor;
}

}  // namespace

ArchRegistry::ArchRegistry() {
    register_arch("llama", build_llama_style_model);
    register_arch("qwen2", build_llama_style_model);
    register_arch("mistral", build_llama_style_model);
    register_arch("smollm", build_llama_style_model);
    register_arch("tinyllama", build_llama_style_model);
}

void ArchRegistry::register_arch(std::string arch_name, ArchBuilderFn builder) {
    if (arch_name.empty() || !builder) {
        throw std::invalid_argument("ArchRegistry::register_arch: invalid name or null builder");
    }
    builders_[std::move(arch_name)] = std::move(builder);
}

bool ArchRegistry::supports(std::string_view arch_name) const noexcept {
    return builders_.find(arch_name) != builders_.end();
}

Model ArchRegistry::build(const GGUFFile& gguf) const {
    const std::string& arch = gguf.config().architecture;
    const auto it = builders_.find(arch);
    if (it == builders_.end()) {
        throw std::runtime_error("ArchRegistry: unsupported model architecture '" + arch + "'");
    }
    return it->second(gguf);
}

const ArchRegistry& ArchRegistry::default_registry() {
    static const ArchRegistry registry;
    return registry;
}

Model build_llama_style_model(const GGUFFile& gguf) {
    const ModelConfig& cfg = gguf.config();
    if (cfg.block_count <= 0 || cfg.block_count > 128) {
        throw std::runtime_error("build_llama_style_model: block_count must be in [1, 128]");
    }
    if (cfg.embedding_length <= 0 || cfg.head_count <= 0 || cfg.head_count_kv <= 0 ||
        cfg.feed_forward_length <= 0 || cfg.context_length <= 0) {
        throw std::runtime_error(
            "build_llama_style_model: missing or invalid hyperparameter(s) "
            "(arch=" + cfg.architecture +
            ", ctx=" + std::to_string(cfg.context_length) +
            ", d_model=" + std::to_string(cfg.embedding_length) +
            ", layers=" + std::to_string(cfg.block_count) +
            ", head_count=" + std::to_string(cfg.head_count) +
            ", head_count_kv=" + std::to_string(cfg.head_count_kv) +
            ", d_ff=" + std::to_string(cfg.feed_forward_length) + ")");
    }
    if ((cfg.embedding_length % cfg.head_count) != 0) {
        throw std::runtime_error(
            "build_llama_style_model: embedding_length must be divisible by head_count");
    }
    if ((cfg.head_count % cfg.head_count_kv) != 0) {
        throw std::runtime_error(
            "build_llama_style_model: head_count must be divisible by head_count_kv (GQA)");
    }

    const std::int64_t d_model = cfg.embedding_length;
    const std::int64_t n_heads = cfg.head_count;
    const std::int64_t n_kv_heads = cfg.head_count_kv;
    const std::int64_t head_dim = d_model / n_heads;
    const std::int64_t kv_dim = n_kv_heads * head_dim;
    const std::int64_t d_ff = cfg.feed_forward_length;

    if (cfg.rope_dimension_count <= 0 || cfg.rope_dimension_count > head_dim ||
        (cfg.rope_dimension_count % 2) != 0) {
        throw std::runtime_error(
            "build_llama_style_model: rope_dimension_count must be even and in (0, head_dim]");
    }

    Model m;
    m.config = cfg;
    m.head_dim = head_dim;
    m.kv_dim = kv_dim;
    m.has_tied_embeddings = gguf.has_tied_embeddings();
    // Qwen2/2.5 uses NeoX half-split RoPE; Llama/Mistral/SmolLM/TinyLlama use interleaved.
    m.rope_type = (cfg.architecture == "qwen2") ? RoPEType::NEOX_HALF_SPLIT
                                                : RoPEType::INTERLEAVED;

    m.token_embd = gguf.get_tensor("token_embd.weight");
    if (m.token_embd.rank != 2 || m.token_embd.shape[1] != d_model) {
        throw std::runtime_error(
            "build_llama_style_model: token_embd.weight must have shape [vocab_size, d_model]");
    }
    const std::int64_t vocab_size = m.token_embd.shape[0];
    if (m.config.vocab_size == 0) {
        m.config.vocab_size = vocab_size;
    }

    m.output_norm = gguf.get_tensor("output_norm.weight");
    check_shape_1d(m.output_norm, d_model, "output_norm.weight");

    m.output_weight = gguf.get_tensor("output.weight");
    check_shape_2d(m.output_weight, vocab_size, d_model, "output.weight");

    m.layers.reserve(static_cast<std::size_t>(cfg.block_count));
    for (std::int64_t i = 0; i < cfg.block_count; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        TransformerLayerWeights lw;

        lw.attn_norm = gguf.get_tensor(p + "attn_norm.weight");
        check_shape_1d(lw.attn_norm, d_model, p + "attn_norm.weight");

        lw.wq = gguf.get_tensor(p + "attn_q.weight");
        check_shape_2d(lw.wq, n_heads * head_dim, d_model, p + "attn_q.weight");

        lw.wk = gguf.get_tensor(p + "attn_k.weight");
        check_shape_2d(lw.wk, kv_dim, d_model, p + "attn_k.weight");

        lw.wv = gguf.get_tensor(p + "attn_v.weight");
        check_shape_2d(lw.wv, kv_dim, d_model, p + "attn_v.weight");

        lw.wo = gguf.get_tensor(p + "attn_output.weight");
        check_shape_2d(lw.wo, d_model, n_heads * head_dim, p + "attn_output.weight");

        lw.bq = get_optional_bias(gguf, p + "attn_q.bias", n_heads * head_dim);
        lw.bk = get_optional_bias(gguf, p + "attn_k.bias", kv_dim);
        lw.bv = get_optional_bias(gguf, p + "attn_v.bias", kv_dim);

        lw.ffn_norm = gguf.get_tensor(p + "ffn_norm.weight");
        check_shape_1d(lw.ffn_norm, d_model, p + "ffn_norm.weight");

        lw.w_gate = gguf.get_tensor(p + "ffn_gate.weight");
        check_shape_2d(lw.w_gate, d_ff, d_model, p + "ffn_gate.weight");

        lw.w_up = gguf.get_tensor(p + "ffn_up.weight");
        check_shape_2d(lw.w_up, d_ff, d_model, p + "ffn_up.weight");

        lw.w_down = gguf.get_tensor(p + "ffn_down.weight");
        check_shape_2d(lw.w_down, d_model, d_ff, p + "ffn_down.weight");

        m.layers.push_back(lw);
    }
    return m;
}

}  // namespace synapse
