#pragma once

#include <array>
#include <cstdint>

namespace synapse {

enum class KVWritePolicy : std::uint8_t {
    APPEND = 0,
    OVERWRITE_RANGE = 1,
    READ_ONLY = 2,
};

enum class DraftHeadMode : std::uint8_t {
    FULL_VOCAB = 0,
    SHORTLIST_VOCAB = 1,
};

// Runtime parameters passed per forward call. Operators remain stateless.
struct ExecParams {
    std::int64_t pos = 0;       // Starting sequence position for this call.
    std::int64_t seq_len = 1;   // Number of tokens (M) processed in this call.
    std::int64_t kv_len = 0;    // Current valid KV cache length prior to the step.

    // Bitmask supporting up to 128 Transformer layers from day one.
    std::array<std::uint64_t, 2> layer_mask = {~0ULL, ~0ULL};

    KVWritePolicy kv_write_policy = KVWritePolicy::APPEND;
    DraftHeadMode draft_head_mode = DraftHeadMode::FULL_VOCAB;

    // false for normal prompt prefill (LM head runs only on last token seq_len - 1);
    // true for --perplexity row groups and speculative K+1 verification.
    bool compute_all_logits = false;

    bool is_layer_active(std::int64_t layer_idx) const noexcept {
        if (layer_idx < 0 || layer_idx >= 128) {
            return false;
        }
        const std::size_t word = static_cast<std::size_t>(layer_idx) / 64U;
        const std::size_t bit = static_cast<std::size_t>(layer_idx) % 64U;
        return (layer_mask[word] & (1ULL << bit)) != 0;
    }

    void set_layer_active(std::int64_t layer_idx, bool active) noexcept {
        if (layer_idx < 0 || layer_idx >= 128) {
            return;
        }
        const std::size_t word = static_cast<std::size_t>(layer_idx) / 64U;
        const std::size_t bit = static_cast<std::size_t>(layer_idx) % 64U;
        if (active) {
            layer_mask[word] |= (1ULL << bit);
        } else {
            layer_mask[word] &= ~(1ULL << bit);
        }
    }
};

}  // namespace synapse
