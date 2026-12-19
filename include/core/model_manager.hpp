#pragma once

#include "core/arena.hpp"
#include "core/dtype.hpp"
#include "core/gguf.hpp"
#include "core/model.hpp"
#include "core/state_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace synapse {

struct MemoryEstimate {
    std::size_t weights_bytes = 0;
    std::size_t kv_cache_bytes = 0;
    std::size_t persistent_arena_bytes = 0;
    std::size_t scratch_arena_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t available_ram_bytes = 0;
    std::int64_t suggested_context = 0;
    bool fits = false;
};

struct LoadOptions {
    std::int64_t context_length = 0;   // 0 = model's default context_length
    DType kv_dtype = DType::FP16;      // FP16 production, FP32 parity mode
    bool use_mmap = true;
    std::size_t available_ram_override = 0;  // 0 = query OS physical memory
    std::size_t safety_margin_bytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB headroom
    bool skip_fit_check = false;
};

class ModelManager {
public:
    ModelManager() = default;

    static MemoryEstimate estimate_memory(const Model& model,
                                          std::size_t weights_bytes,
                                          std::int64_t ctx_len,
                                          DType kv_dtype,
                                          std::size_t available_ram_bytes,
                                          std::size_t safety_margin_bytes =
                                              256ULL * 1024ULL * 1024ULL);

    void load(const std::string& gguf_path, const LoadOptions& opts = {});
    void unload() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    const GGUFFile& gguf() const;
    const Model& model() const;
    StateCache& cache();
    const StateCache& cache() const;
    MemoryArena& arena();
    const MemoryArena& arena() const;
    const MemoryEstimate& last_estimate() const noexcept { return last_estimate_; }

private:
    bool loaded_ = false;
    GGUFFile gguf_;
    Model model_;
    StateCache cache_;
    MemoryArena arena_;
    MemoryEstimate last_estimate_;
};

}  // namespace synapse
