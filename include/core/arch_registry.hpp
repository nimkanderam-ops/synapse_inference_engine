#pragma once

#include "core/gguf.hpp"
#include "core/model.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace synapse {

using ArchBuilderFn = std::function<Model(const GGUFFile&)>;

// Maps GGUF `general.architecture` strings to graph builders.
class ArchRegistry {
public:
    ArchRegistry();

    void register_arch(std::string arch_name, ArchBuilderFn builder);
    bool supports(std::string_view arch_name) const noexcept;
    Model build(const GGUFFile& gguf) const;

    static const ArchRegistry& default_registry();

private:
    std::unordered_map<std::string, ArchBuilderFn, TransparentStringHash, std::equal_to<>>
        builders_;
};

// Built-in Llama-style builder covering Llama 2/3, Qwen2/2.5, Mistral, SmolLM, TinyLlama.
Model build_llama_style_model(const GGUFFile& gguf);

}  // namespace synapse
