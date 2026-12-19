#include "core/arena.hpp"
#include "core/exec_params.hpp"
#include "core/gguf.hpp"
#include "core/model.hpp"
#include "core/model_manager.hpp"
#include "core/ops.hpp"
#include "core/state_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool close_combined(float a, float b, float atol = 1e-5f, float rtol = 1e-4f) {
    return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

float normalized_l2(const float* actual, const float* ref, std::int64_t n) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(actual[i]) - static_cast<double>(ref[i]);
        const double r = static_cast<double>(ref[i]);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    const double denom = std::max(std::sqrt(ref_sq), 1e-12);
    return static_cast<float>(std::sqrt(diff_sq) / denom);
}

float kl_divergence(const float* ref_logits, const float* act_logits, std::int64_t n) {
    std::vector<float> p(static_cast<std::size_t>(n));
    std::vector<float> q(static_cast<std::size_t>(n));
    synapse::ops::softmax(ref_logits, 1, n, p.data());
    synapse::ops::softmax(act_logits, 1, n, q.data());
    double kl = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (p[static_cast<std::size_t>(i)] > 1e-12f) {
            const double pv = static_cast<double>(p[static_cast<std::size_t>(i)]);
            const double qv = std::max(static_cast<double>(q[static_cast<std::size_t>(i)]), 1e-12);
            kl += pv * std::log(pv / qv);
        }
    }
    return static_cast<float>(kl);
}

std::int64_t argmax(const float* v, std::int64_t n) {
    std::int64_t best = 0;
    for (std::int64_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

bool test_fp16_bf16_bit_cast() {
    using namespace synapse::ops;
    const float vals[] = {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, 6.103515625e-5f, 1e-6f};
    for (float v : vals) {
        const float h_rt = fp16_to_f32(f32_to_fp16(v));
        const float b_rt = bf16_to_f32(f32_to_bf16(v));
        if (v == 0.0f && h_rt != 0.0f) {
            std::cerr << "[FAIL] fp16_bf16: zero round-trip failed\n";
            return false;
        }
        if (std::fabs(v) >= 1e-4f && !close_combined(h_rt, v, 1e-6f, 2e-3f)) {
            std::cerr << "[FAIL] fp16_bf16: FP16 round-trip error for " << v << " -> " << h_rt << "\n";
            return false;
        }
        if (!close_combined(b_rt, v, 1e-6f, 1e-2f)) {
            std::cerr << "[FAIL] fp16_bf16: BF16 round-trip error for " << v << " -> " << b_rt << "\n";
            return false;
        }
    }
    if (!std::isinf(fp16_to_f32(f32_to_fp16(1e9f))) ||
        !std::isnan(fp16_to_f32(f32_to_fp16(std::numeric_limits<float>::quiet_NaN()))) ||
        !std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN())))) {
        std::cerr << "[FAIL] fp16_bf16: Inf/NaN preservation failed\n";
        return false;
    }
    return true;
}

bool test_scalar_primitives() {
    using namespace synapse;
    using namespace synapse::ops;

    // RMSNorm
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float nw[4] = {1.0f, 0.5f, 2.0f, 1.0f};
    float y[4] = {};
    rmsnorm(x, Tensor::make_contiguous(nw, DType::FP32, {4}), 1, 4, 1e-5f, y);
    const float rms = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        if (!close_combined(y[i], x[i] / rms * nw[i])) {
            std::cerr << "[FAIL] scalar_primitives: rmsnorm mismatch\n";
            return false;
        }
    }

    // LayerNorm
    layernorm(x, nw, nullptr, 1, 4, 1e-5f, y);
    const float mean = 2.5f;
    const float var = ((2.25f + 0.25f + 0.25f + 2.25f) / 4.0f);
    for (int i = 0; i < 4; ++i) {
        const float expected = (x[i] - mean) / std::sqrt(var + 1e-5f) * nw[i];
        if (!close_combined(y[i], expected)) {
            std::cerr << "[FAIL] scalar_primitives: layernorm mismatch\n";
            return false;
        }
    }

    // Softmax incl. all -inf safety
    float neg_inf_row[3] = {-INFINITY, -INFINITY, -INFINITY};
    float sm_out[3] = {1.0f, 1.0f, 1.0f};
    softmax(neg_inf_row, 1, 3, sm_out);
    if (sm_out[0] != 0.0f || sm_out[1] != 0.0f || sm_out[2] != 0.0f) {
        std::cerr << "[FAIL] scalar_primitives: softmax -inf row mismatch\n";
        return false;
    }

    // SiLU & GELU
    float act_in[3] = {-1.0f, 0.0f, 2.0f};
    float act_out[3] = {};
    silu(act_in, 3, act_out);
    if (!close_combined(act_out[0], -1.0f / (1.0f + std::exp(1.0f))) ||
        !close_combined(act_out[1], 0.0f) ||
        !close_combined(act_out[2], 2.0f / (1.0f + std::exp(-2.0f)))) {
        std::cerr << "[FAIL] scalar_primitives: silu mismatch\n";
        return false;
    }
    gelu(act_in, 3, act_out);
    if (!close_combined(act_out[1], 0.0f) || !(act_out[2] > 1.9f && act_out[2] < 2.0f)) {
        std::cerr << "[FAIL] scalar_primitives: gelu mismatch\n";
        return false;
    }

    // RoPE norm preservation for interleaved, half-split, and llama3 scaling
    float r_vec[8] = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.5f, -3.0f};
    auto vec_norm = [](const float* p, int n) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += p[i] * p[i];
        return std::sqrt(s);
    };
    const float n0 = vec_norm(r_vec, 8);
    rope(r_vec, 1, 1, 8, 8, 5, 10000.0f, RoPEType::INTERLEAVED);
    if (!close_combined(vec_norm(r_vec, 8), n0)) {
        std::cerr << "[FAIL] scalar_primitives: interleaved rope broke norm\n";
        return false;
    }
    rope(r_vec, 1, 1, 8, 8, 17, 500000.0f, RoPEType::NEOX_HALF_SPLIT, 8.0f, 8192, "llama3");
    if (!close_combined(vec_norm(r_vec, 8), n0)) {
        std::cerr << "[FAIL] scalar_primitives: llama3 half-split rope broke norm\n";
        return false;
    }

    // MatMul FP16 & BF16 vs FP32
    float w_f32[6] = {1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 2.0f};
    std::uint16_t w_f16[6], w_bf16[6];
    for (int i = 0; i < 6; ++i) {
        w_f16[i] = f32_to_fp16(w_f32[i]);
        w_bf16[i] = f32_to_bf16(w_f32[i]);
    }
    float mm_in[3] = {2.0f, -1.0f, 0.5f};
    float mm_ref[2], mm_f16[2], mm_bf16[2];
    matmul(mm_in, Tensor::make_contiguous(w_f32, DType::FP32, {2, 3}), 1, mm_ref);
    matmul(mm_in, Tensor::make_contiguous(w_f16, DType::FP16, {2, 3}), 1, mm_f16);
    matmul(mm_in, Tensor::make_contiguous(w_bf16, DType::BF16, {2, 3}), 1, mm_bf16);
    if (!close_combined(mm_f16[0], mm_ref[0]) || !close_combined(mm_f16[1], mm_ref[1]) ||
        !close_combined(mm_bf16[0], mm_ref[0]) || !close_combined(mm_bf16[1], mm_ref[1])) {
        std::cerr << "[FAIL] scalar_primitives: FP16/BF16 matmul mismatch\n";
        return false;
    }

    // Transpose & Concat
    float tr_out[6];
    transpose_2d(w_f32, 2, 3, tr_out);
    if (tr_out[0] != 1.0f || tr_out[1] != -1.0f || tr_out[5] != 2.0f) {
        std::cerr << "[FAIL] scalar_primitives: transpose_2d mismatch\n";
        return false;
    }
    float cat_out[6];
    concat_last_dim(mm_in, 2, mm_in, 1, 1, cat_out);
    if (cat_out[0] != 2.0f || cat_out[1] != -1.0f || cat_out[2] != 2.0f) {
        std::cerr << "[FAIL] scalar_primitives: concat_last_dim mismatch\n";
        return false;
    }

    return true;
}

bool test_tiled_attention_vs_naive() {
    using namespace synapse;
    using namespace synapse::ops;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const std::int64_t n_heads = 4;
    const std::int64_t n_kv_heads = 2;
    const std::int64_t head_dim = 8;
    const std::int64_t kv_dim = n_kv_heads * head_dim;
    const std::int64_t q_dim = n_heads * head_dim;
    const std::int64_t max_seq = 160;
    const std::int64_t seq_len = 5;
    const std::int64_t q_start = 145;
    const std::int64_t kv_len = 150;  // Crosses 3 tiles of B_c = 64!

    StateCache cache(1, max_seq, kv_dim, DType::FP32);
    for (std::int64_t p = 0; p < kv_len; ++p) {
        float* kp = cache.key_row(0, p).data_as<float>();
        float* vp = cache.value_row(0, p).data_as<float>();
        for (std::int64_t d = 0; d < kv_dim; ++d) {
            kp[d] = dist(rng);
            vp[d] = dist(rng);
        }
    }
    cache.commit(kv_len);

    std::vector<float> q(static_cast<std::size_t>(seq_len * q_dim));
    for (float& v : q) v = dist(rng);

    std::vector<float> out_tiled(q.size(), 0.0f);
    MemoryArena arena(1024, 64 * 1024);
    tiled_online_attention(q.data(), seq_len, n_heads, n_kv_heads, head_dim,
                           0, q_start, kv_len, cache, arena, out_tiled.data());

    // Confirm scratch was restored and stays O(1) w.r.t. kv_len.
    if (arena.scratch_used() != 0 || arena.scratch_high_water() > 4096) {
        std::cerr << "[FAIL] tiled_attention: scratch not O(1) or not restored (hw="
                  << arena.scratch_high_water() << ")\n";
        return false;
    }

    // Naive full-score-matrix reference.
    std::vector<float> out_ref(q.size(), 0.0f);
    const std::int64_t group = n_heads / n_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<std::size_t>(seq_len * kv_len), 0.0f);
    for (std::int64_t h = 0; h < n_heads; ++h) {
        const std::int64_t kvh = h / group;
        for (std::int64_t s = 0; s < seq_len; ++s) {
            const float* qv = q.data() + s * q_dim + h * head_dim;
            for (std::int64_t k = 0; k < kv_len; ++k) {
                const float* kv = cache.key_row(0, k).data_as<float>() + kvh * head_dim;
                float dot = 0.0f;
                for (std::int64_t d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
                scores[static_cast<std::size_t>(s * kv_len + k)] = dot * inv_sqrt_d;
            }
        }
        causal_mask(scores.data(), seq_len, kv_len, q_start);
        softmax(scores.data(), seq_len, kv_len, scores.data());
        for (std::int64_t s = 0; s < seq_len; ++s) {
            float* ov = out_ref.data() + s * q_dim + h * head_dim;
            for (std::int64_t k = 0; k < kv_len; ++k) {
                const float p = scores[static_cast<std::size_t>(s * kv_len + k)];
                const float* vv = cache.value_row(0, k).data_as<float>() + kvh * head_dim;
                for (std::int64_t d = 0; d < head_dim; ++d) ov[d] += p * vv[d];
            }
        }
    }

    const float err = normalized_l2(out_tiled.data(), out_ref.data(),
                                    static_cast<std::int64_t>(out_ref.size()));
    if (err > 1e-5f) {
        std::cerr << "[FAIL] tiled_attention: normalized L2 error " << err << " > 1e-5\n";
        return false;
    }
    return true;
}

bool test_synthetic_forward_parity() {
    using namespace synapse;
    using namespace synapse::ops;

    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    const std::int64_t vocab = 12;
    const std::int64_t d_model = 8;
    const std::int64_t n_heads = 2;
    const std::int64_t n_kv_heads = 1;
    const std::int64_t head_dim = d_model / n_heads;
    const std::int64_t kv_dim = n_kv_heads * head_dim;
    const std::int64_t d_ff = 16;
    const std::int64_t n_layers = 2;

    std::vector<std::vector<float>> storage;
    auto alloc_tensor = [&](std::initializer_list<std::int64_t> dims, float fill = 0.0f,
                            bool random = true) -> Tensor {
        std::int64_t n = 1;
        for (auto d : dims) n *= d;
        storage.emplace_back(static_cast<std::size_t>(n), fill);
        if (random) {
            for (float& v : storage.back()) v = dist(rng);
        }
        return Tensor::make_contiguous(storage.back().data(), DType::FP32, dims);
    };

    Model m;
    m.config.architecture = "qwen2";
    m.config.vocab_size = vocab;
    m.config.embedding_length = d_model;
    m.config.block_count = n_layers;
    m.config.head_count = n_heads;
    m.config.head_count_kv = n_kv_heads;
    m.config.feed_forward_length = d_ff;
    m.config.context_length = 32;
    m.config.rms_norm_eps = 1e-6f;
    m.config.rope_freq_base = 10000.0f;
    m.config.rope_dimension_count = head_dim;
    m.head_dim = head_dim;
    m.kv_dim = kv_dim;
    m.rope_type = RoPEType::NEOX_HALF_SPLIT;
    m.has_tied_embeddings = true;

    m.token_embd = alloc_tensor({vocab, d_model});
    m.output_norm = alloc_tensor({d_model}, 1.0f, false);
    m.output_weight = m.token_embd;

    for (std::int64_t l = 0; l < n_layers; ++l) {
        TransformerLayerWeights lw;
        lw.attn_norm = alloc_tensor({d_model}, 1.0f, false);
        lw.wq = alloc_tensor({d_model, d_model});
        lw.wk = alloc_tensor({kv_dim, d_model});
        lw.wv = alloc_tensor({kv_dim, d_model});
        lw.wo = alloc_tensor({d_model, d_model});
        lw.bq = alloc_tensor({d_model});
        lw.bk = alloc_tensor({kv_dim});
        lw.bv = alloc_tensor({kv_dim});
        lw.ffn_norm = alloc_tensor({d_model}, 1.0f, false);
        lw.w_gate = alloc_tensor({d_ff, d_model});
        lw.w_up = alloc_tensor({d_ff, d_model});
        lw.w_down = alloc_tensor({d_model, d_ff});
        m.layers.push_back(lw);
    }

    const std::int32_t prompt[5] = {1, 4, 2, 7, 3};

    // Full prefill with compute_all_logits = true
    StateCache kv_full(n_layers, 32, kv_dim, DType::FP32);
    MemoryArena arena(1024, 512 * 1024);
    std::vector<float> logits_full(static_cast<std::size_t>(5 * vocab), 0.0f);
    ExecParams p_full;
    p_full.pos = 0;
    p_full.seq_len = 5;
    p_full.compute_all_logits = true;
    int traced_layers = 0;
    forward(m, prompt, p_full, kv_full, arena, logits_full.data(),
            [&](std::int64_t, const float*, std::int64_t, std::int64_t) { ++traced_layers; });

    if (traced_layers != n_layers || kv_full.length() != 5 || arena.scratch_used() != 0) {
        std::cerr << "[FAIL] synthetic_forward: trace/cache/arena invariant mismatch\n";
        return false;
    }

    // Prefill 3 + Decode 1 + Decode 1 must match full prefill!
    StateCache kv_step(n_layers, 32, kv_dim, DType::FP32);
    std::vector<float> logits_last(static_cast<std::size_t>(vocab), 0.0f);
    ExecParams p1;
    p1.pos = 0;
    p1.seq_len = 3;
    p1.compute_all_logits = false;
    forward(m, prompt, p1, kv_step, arena, logits_last.data());

    ExecParams p2;
    p2.pos = 3;
    p2.seq_len = 1;
    forward(m, prompt + 3, p2, kv_step, arena, logits_last.data());

    ExecParams p3;
    p3.pos = 4;
    p3.seq_len = 1;
    forward(m, prompt + 4, p3, kv_step, arena, logits_last.data());

    const float* ref_last = logits_full.data() + 4 * vocab;
    const float l2 = normalized_l2(logits_last.data(), ref_last, vocab);
    const float kl = kl_divergence(ref_last, logits_last.data(), vocab);
    if (l2 > 1e-4f || kl >= 1e-5f || argmax(logits_last.data(), vocab) != argmax(ref_last, vocab)) {
        std::cerr << "[FAIL] synthetic_forward: prefill+decode vs full mismatch (l2="
                  << l2 << ", kl=" << kl << ")\n";
        return false;
    }

    // READ_ONLY policy must not modify cache length.
    ExecParams p_ro;
    p_ro.pos = 4;
    p_ro.seq_len = 1;
    p_ro.kv_len = 5;
    p_ro.kv_write_policy = KVWritePolicy::READ_ONLY;
    std::vector<float> logits_ro(static_cast<std::size_t>(vocab), 0.0f);
    forward(m, prompt + 4, p_ro, kv_step, arena, logits_ro.data());
    if (kv_step.length() != 5) {
        std::cerr << "[FAIL] synthetic_forward: READ_ONLY altered cache length\n";
        return false;
    }

    // Layer skip via layer_mask must produce distinct logits and succeed cleanly.
    ExecParams p_skip;
    p_skip.pos = 0;
    p_skip.seq_len = 5;
    p_skip.set_layer_active(1, false);
    StateCache kv_skip(n_layers, 32, kv_dim, DType::FP32);
    std::vector<float> logits_skip(static_cast<std::size_t>(vocab), 0.0f);
    forward(m, prompt, p_skip, kv_skip, arena, logits_skip.data());
    if (normalized_l2(logits_skip.data(), ref_last, vocab) < 1e-4f) {
        std::cerr << "[FAIL] synthetic_forward: skipping layer 1 had no effect\n";
        return false;
    }

    return true;
}

}  // namespace

// Tier 1 real-model parity checker against offline dumps from tools/dump_pytorch_ref.py.
bool verify_tier1_fixture(const std::string& gguf_path, const std::string& synref_path) {
    using namespace synapse;
    std::ifstream in(synref_path, std::ios::binary);
    if (!in) {
        std::cerr << "[FAIL] verify_tier1_fixture: cannot open " << synref_path << "\n";
        return false;
    }

    char magic[4] = {};
    std::uint32_t ver = 0;
    std::int64_t n_layers = 0, seq_len = 0, d_model = 0, vocab_size = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&n_layers), 8);
    in.read(reinterpret_cast<char*>(&seq_len), 8);
    in.read(reinterpret_cast<char*>(&d_model), 8);
    in.read(reinterpret_cast<char*>(&vocab_size), 8);
    if (!in || std::memcmp(magic, "SYNR", 4) != 0 || ver != 1 ||
        n_layers <= 0 || seq_len <= 0 || d_model <= 0 || vocab_size <= 0) {
        std::cerr << "[FAIL] verify_tier1_fixture: invalid .synref header\n";
        return false;
    }

    auto checked_mul = [](std::int64_t a, std::int64_t b, std::size_t& out) {
        if (a <= 0 || b <= 0) return false;
        const auto ua = static_cast<std::size_t>(a);
        const auto ub = static_cast<std::size_t>(b);
        if (ua > std::numeric_limits<std::size_t>::max() / ub) return false;
        out = ua * ub;
        return true;
    };

    std::size_t seq_d = 0, hidden_elems = 0, logit_elems = 0;
    if (!checked_mul(seq_len, d_model, seq_d) ||
        !checked_mul(n_layers, static_cast<std::int64_t>(seq_d), hidden_elems) ||
        !checked_mul(seq_len, vocab_size, logit_elems) ||
        hidden_elems > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        logit_elems > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        static_cast<std::size_t>(seq_len) > std::numeric_limits<std::size_t>::max() / 4U) {
        std::cerr << "[FAIL] verify_tier1_fixture: fixture dimensions overflow\n";
        return false;
    }

    std::vector<std::int32_t> tokens(static_cast<std::size_t>(seq_len));
    in.read(reinterpret_cast<char*>(tokens.data()),
            static_cast<std::streamsize>(static_cast<std::size_t>(seq_len) * 4U));
    std::vector<float> ref_hidden(hidden_elems);
    in.read(reinterpret_cast<char*>(ref_hidden.data()),
            static_cast<std::streamsize>(hidden_elems * sizeof(float)));
    std::vector<float> ref_logits(logit_elems);
    in.read(reinterpret_cast<char*>(ref_logits.data()),
            static_cast<std::streamsize>(logit_elems * sizeof(float)));
    if (!in) {
        std::cerr << "[FAIL] verify_tier1_fixture: truncated .synref payload\n";
        return false;
    }

    ModelManager mgr;
    LoadOptions opts;
    opts.context_length = std::max<std::int64_t>(seq_len, 64);
    opts.kv_dtype = DType::FP32;
    mgr.load(gguf_path, opts);

    if (mgr.model().config.block_count != n_layers ||
        mgr.model().config.embedding_length != d_model ||
        mgr.model().config.vocab_size != vocab_size) {
        std::cerr << "[FAIL] verify_tier1_fixture: model shape does not match .synref fixture\n";
        return false;
    }

    const auto& cfg = mgr.model().config;
    std::cout << "[INFO] arch=" << cfg.architecture
              << " layers=" << cfg.block_count
              << " d_model=" << cfg.embedding_length
              << " d_ff=" << cfg.feed_forward_length
              << " heads=" << cfg.head_count << "/" << cfg.head_count_kv
              << " rope_dim=" << cfg.rope_dimension_count
              << " rope_base=" << cfg.rope_freq_base
              << " rms_eps=" << cfg.rms_norm_eps
              << " tied=" << (mgr.model().has_tied_embeddings ? "yes" : "no")
              << " emb_dt=" << dtype_name(mgr.model().token_embd.dtype)
              << " out_dt=" << dtype_name(mgr.model().output_weight.dtype)
              << " wq0_dt=" << dtype_name(mgr.model().layers[0].wq.dtype)
              << " norm0_dt=" << dtype_name(mgr.model().layers[0].attn_norm.dtype)
              << " bq0_dt="
              << (mgr.model().layers[0].bq.rank > 0 ? dtype_name(mgr.model().layers[0].bq.dtype)
                                                    : "none")
              << "\n";

    ExecParams params;
    params.pos = 0;
    params.seq_len = seq_len;
    params.compute_all_logits = true;

    bool ok = true;
    float max_layer_err = 0.0f;
    float max_kl = 0.0f;
    std::int64_t top1_ok = 0;
    std::vector<float> act_logits(logit_elems, 0.0f);
    ops::forward(mgr.model(), tokens.data(), params, mgr.cache(), mgr.arena(),
                 act_logits.data(),
                 [&](std::int64_t l, const float* hidden, std::int64_t s, std::int64_t d) {
                     const float* ref =
                         ref_hidden.data() + static_cast<std::size_t>(l * s * d);
                     const float err = normalized_l2(hidden, ref, s * d);
                     if (err > max_layer_err) max_layer_err = err;
                     if (l == 0) {
                         const float pos0_err = normalized_l2(hidden, ref, d);
                         const float pos1_err = (s > 1) ? normalized_l2(hidden + d, ref + d, d) : 0.0f;
                         float max_abs = 0.0f;
                         double ref_n = 0.0, act_n = 0.0;
                         for (std::int64_t i = 0; i < d; ++i) {
                             max_abs = std::max(max_abs, std::fabs(hidden[i] - ref[i]));
                             ref_n += static_cast<double>(ref[i]) * ref[i];
                             act_n += static_cast<double>(hidden[i]) * hidden[i];
                         }
                         std::cout << "[INFO] L0 pos0_L2=" << pos0_err
                                   << " pos1_L2=" << pos1_err
                                   << " pos0_ref_norm=" << std::sqrt(ref_n)
                                   << " pos0_act_norm=" << std::sqrt(act_n)
                                   << " pos0_max_abs=" << max_abs << "\n";
                         std::cout << "[INFO] L0 pos0 ref[0..3]="
                                   << ref[0] << "," << ref[1] << "," << ref[2] << "," << ref[3]
                                   << " act[0..3]="
                                   << hidden[0] << "," << hidden[1] << "," << hidden[2] << ","
                                   << hidden[3] << "\n";
                     }
                     if (err > 1e-4f) {
                         std::cerr << "[FAIL] layer " << l << " normalized L2=" << err
                                   << " > 1e-4\n";
                         ok = false;
                     }
                 });

    for (std::int64_t s = 0; s < seq_len; ++s) {
        const float* rl = ref_logits.data() + static_cast<std::size_t>(s * vocab_size);
        const float* al = act_logits.data() + static_cast<std::size_t>(s * vocab_size);
        const std::int64_t ref_top = argmax(rl, vocab_size);
        const std::int64_t act_top = argmax(al, vocab_size);
        if (act_top == ref_top) {
            ++top1_ok;
        } else {
            std::cerr << "[FAIL] token pos " << s << " top-1 mismatch (ref=" << ref_top
                      << ", act=" << act_top << ")\n";
            ok = false;
        }
        const float kl = kl_divergence(rl, al, vocab_size);
        if (kl > max_kl) max_kl = kl;
        if (kl >= 1e-5f) {
            std::cerr << "[FAIL] token pos " << s << " KL=" << kl << " >= 1e-5\n";
            ok = false;
        }
    }
    std::cout << "[PARITY] max_layer_L2=" << max_layer_err
              << ", top1=" << top1_ok << "/" << seq_len
              << ", max_KL=" << max_kl << "\n";
    return ok;
}

bool run_ops_parity_tests() {
    bool ok = true;
    ok &= test_fp16_bf16_bit_cast();
    ok &= test_scalar_primitives();
    ok &= test_tiled_attention_vs_naive();
    ok &= test_synthetic_forward_parity();
    return ok;
}
