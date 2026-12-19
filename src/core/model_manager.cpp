#include "core/model_manager.hpp"

#include "bench/harness.hpp"
#include "core/arch_registry.hpp"
#include "core/logger.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace synapse {
namespace {

constexpr std::int64_t kPrefillChunkSize = 512;

std::size_t checked_add_sz(std::size_t a, std::size_t b, const char* ctx) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error(std::string("ModelManager: byte overflow in ") + ctx);
    }
    return a + b;
}

std::size_t checked_mul_sz(std::size_t a, std::size_t b, const char* ctx) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("ModelManager: byte overflow in ") + ctx);
    }
    return a * b;
}

std::size_t estimate_scratch_bytes(const Model& model) {
    const std::size_t d_model = static_cast<std::size_t>(model.config.embedding_length);
    const std::size_t d_ff = static_cast<std::size_t>(model.config.feed_forward_length);
    const std::size_t q_dim =
        checked_mul_sz(static_cast<std::size_t>(model.config.head_count),
                       static_cast<std::size_t>(model.head_dim), "q_dim");
    const std::size_t kv_dim = static_cast<std::size_t>(model.kv_dim);
    const std::size_t vocab = static_cast<std::size_t>(model.config.vocab_size);
    const std::size_t chunk = static_cast<std::size_t>(kPrefillChunkSize);

    // FP32 working buffers for one chunked prefill step (O(1) w.r.t. kv_len).
    const std::size_t f1 = checked_mul_sz(4U, d_model, "4*d_model");
    const std::size_t f2 = checked_mul_sz(2U, kv_dim, "2*kv_dim");
    const std::size_t f3 = checked_mul_sz(3U, d_ff, "3*d_ff");
    const std::size_t per_tok_floats = checked_add_sz(
        checked_add_sz(f1, q_dim, "f1+q"),
        checked_add_sz(checked_add_sz(f2, f3, "f2+f3"), std::max(q_dim, d_ff), "f2+f3+max"),
        "per_tok_floats");
    const std::size_t chunk_floats = checked_mul_sz(chunk, per_tok_floats, "chunk_floats");
    const std::size_t chunk_bytes = checked_mul_sz(chunk_floats, sizeof(float), "chunk_bytes");
    const std::size_t head_bytes = checked_mul_sz(vocab, sizeof(float), "head_bytes");
    return checked_add_sz(chunk_bytes,
                          checked_add_sz(head_bytes, 16ULL * 1024ULL * 1024ULL, "head+pad"),
                          "scratch_bytes");
}

std::size_t estimate_persistent_bytes(const Model& model) {
    const std::size_t vocab = static_cast<std::size_t>(model.config.vocab_size);
    // Persistent logits / sampler / head buffers + small headroom.
    return checked_add_sz(checked_mul_sz(vocab, sizeof(float), "persistent_vocab"),
                          4ULL * 1024ULL * 1024ULL, "persistent_bytes");
}

std::string format_mib(std::size_t bytes) {
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(1);
    oss << mib << " MiB";
    return oss.str();
}

}  // namespace

MemoryEstimate ModelManager::estimate_memory(const Model& model,
                                             std::size_t weights_bytes,
                                             std::int64_t ctx_len,
                                             DType kv_dtype,
                                             std::size_t available_ram_bytes,
                                             std::size_t safety_margin_bytes) {
    if (ctx_len <= 0) {
        throw std::invalid_argument("ModelManager::estimate_memory: ctx_len must be positive");
    }

    MemoryEstimate est;
    est.weights_bytes = weights_bytes;
    est.kv_cache_bytes =
        StateCache::estimate_bytes(model.config.block_count, ctx_len, model.kv_dim, kv_dtype);
    est.persistent_arena_bytes = estimate_persistent_bytes(model);
    est.scratch_arena_bytes = estimate_scratch_bytes(model);
    est.total_bytes = checked_add_sz(
        checked_add_sz(est.weights_bytes, est.kv_cache_bytes, "w+kv"),
        checked_add_sz(est.persistent_arena_bytes, est.scratch_arena_bytes, "arena"),
        "total");
    est.available_ram_bytes = available_ram_bytes;

    const std::size_t usable_ram =
        (available_ram_bytes > safety_margin_bytes) ? (available_ram_bytes - safety_margin_bytes)
                                                    : 0;
    est.fits = (available_ram_bytes == 0) || (est.total_bytes <= usable_ram);

    if (!est.fits) {
        const std::size_t fixed_bytes = checked_add_sz(
            est.weights_bytes,
            checked_add_sz(est.persistent_arena_bytes, est.scratch_arena_bytes, "arena"),
            "fixed");
        if (usable_ram > fixed_bytes) {
            const std::size_t kv_budget = usable_ram - fixed_bytes;
            const std::size_t bytes_per_tok = StateCache::estimate_bytes(
                model.config.block_count, 1, model.kv_dim, kv_dtype);
            const std::int64_t raw_ctx = static_cast<std::int64_t>(kv_budget / bytes_per_tok);
            // Round down to a clean multiple of 64 tokens if >= 64.
            est.suggested_context = (raw_ctx >= 64) ? (raw_ctx & ~63LL) : raw_ctx;
        } else {
            est.suggested_context = 0;
        }
    } else {
        est.suggested_context = ctx_len;
    }
    return est;
}

void ModelManager::load(const std::string& gguf_path, const LoadOptions& opts) {
    unload();

    GGUFFile file = GGUFFile::load(gguf_path, opts.use_mmap);
    Model built = ArchRegistry::default_registry().build(file);

    const std::int64_t ctx_len =
        (opts.context_length > 0) ? opts.context_length : built.config.context_length;
    if (ctx_len <= 0 || ctx_len > built.config.context_length) {
        throw std::invalid_argument(
            "ModelManager::load: context_length must be in [1, " +
            std::to_string(built.config.context_length) + "]");
    }

    const std::size_t avail_ram = (opts.available_ram_override > 0)
                                      ? opts.available_ram_override
                                      : bench::query_available_physical_memory();

    const MemoryEstimate est = estimate_memory(
        built, file.file_size(), ctx_len, opts.kv_dtype, avail_ram, opts.safety_margin_bytes);

    if (!opts.skip_fit_check && !est.fits) {
        std::ostringstream msg;
        msg << "ModelManager: model does not fit in available physical memory.\n"
            << "  Weights   : " << format_mib(est.weights_bytes) << "\n"
            << "  KV cache  : " << format_mib(est.kv_cache_bytes) << " (ctx=" << ctx_len
            << ", dtype=" << dtype_name(opts.kv_dtype) << ")\n"
            << "  Arena     : " << format_mib(est.persistent_arena_bytes + est.scratch_arena_bytes)
            << "\n"
            << "  Total     : " << format_mib(est.total_bytes) << "\n"
            << "  Available : " << format_mib(est.available_ram_bytes);
        if (est.suggested_context > 0) {
            msg << "\n  Suggested context_length: " << est.suggested_context;
        } else {
            msg << "\n  Suggested action: free RAM or use a smaller/more quantized model.";
        }
        throw std::runtime_error(msg.str());
    }

    StateCache kv(built.config.block_count, ctx_len, built.kv_dim, opts.kv_dtype);
    MemoryArena mem(est.persistent_arena_bytes, est.scratch_arena_bytes);

    gguf_ = std::move(file);
    model_ = std::move(built);
    model_.config.context_length = ctx_len;
    cache_ = std::move(kv);
    arena_ = std::move(mem);
    last_estimate_ = est;
    loaded_ = true;

    SYNAPSE_LOG("[ModelManager] Loaded '" << gguf_path << "' (ctx=" << ctx_len
                << ", weights=" << format_mib(est.weights_bytes)
                << ", kv=" << format_mib(est.kv_cache_bytes)
                << ", arena=" << format_mib(est.persistent_arena_bytes + est.scratch_arena_bytes)
                << ")");
}

void ModelManager::unload() noexcept {
    loaded_ = false;
    arena_ = MemoryArena{};
    cache_ = StateCache{};
    model_ = Model{};
    gguf_ = GGUFFile{};
    last_estimate_ = MemoryEstimate{};
}

const GGUFFile& ModelManager::gguf() const {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return gguf_;
}

const Model& ModelManager::model() const {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return model_;
}

StateCache& ModelManager::cache() {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return cache_;
}

const StateCache& ModelManager::cache() const {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return cache_;
}

MemoryArena& ModelManager::arena() {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return arena_;
}

const MemoryArena& ModelManager::arena() const {
    if (!loaded_) throw std::runtime_error("ModelManager: no model loaded");
    return arena_;
}

}  // namespace synapse
