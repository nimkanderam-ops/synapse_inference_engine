#include "core/arch_registry.hpp"
#include "core/exec_params.hpp"
#include "core/gguf.hpp"
#include "core/model_manager.hpp"
#include "core/state_cache.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename Ex, typename Fn>
bool expect_throw(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        std::cerr << "[FAIL] " << label << ": unexpected exception type\n";
        return false;
    }
    std::cerr << "[FAIL] " << label << ": expected exception was not thrown\n";
    return false;
}

class MiniGGUFWriter {
public:
    std::vector<std::uint8_t> buf;

    void write_bytes(const void* src, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(src);
        buf.insert(buf.end(), p, p + n);
    }
    template <typename T>
    void write_scalar(T v) {
        write_bytes(&v, sizeof(T));
    }
    void write_str(const std::string& s) {
        write_scalar<std::uint64_t>(s.size());
        write_bytes(s.data(), s.size());
    }
    void write_header(std::uint32_t v, std::uint64_t tc, std::uint64_t kvc) {
        write_scalar<std::uint32_t>(0x46554747U);
        write_scalar<std::uint32_t>(v);
        write_scalar<std::uint64_t>(tc);
        write_scalar<std::uint64_t>(kvc);
    }
    void kv_str(const std::string& k, const std::string& v) {
        write_str(k);
        write_scalar<std::uint32_t>(8);
        write_str(v);
    }
    void kv_u32(const std::string& k, std::uint32_t v) {
        write_str(k);
        write_scalar<std::uint32_t>(4);
        write_scalar<std::uint32_t>(v);
    }
    void tensor_info(const std::string& name, const std::vector<std::uint64_t>& ne,
                     std::uint32_t ggml_type, std::uint64_t off) {
        write_str(name);
        write_scalar<std::uint32_t>(static_cast<std::uint32_t>(ne.size()));
        for (std::uint64_t d : ne) write_scalar<std::uint64_t>(d);
        write_scalar<std::uint32_t>(ggml_type);
        write_scalar<std::uint64_t>(off);
    }
    void align_pad(std::size_t a) {
        const std::size_t r = buf.size() % a;
        if (r != 0) buf.resize(buf.size() + (a - r), 0);
    }
};

struct TempGGUF {
    std::filesystem::path path;
    TempGGUF(const std::string& name, const std::vector<std::uint8_t>& bytes)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ~TempGGUF() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    std::string str() const { return path.string(); }
};

std::vector<std::uint8_t> build_tiny_arch_gguf(const std::string& arch,
                                               bool with_qkv_bias,
                                               bool tied_output,
                                               std::uint32_t n_heads = 4,
                                               std::uint32_t n_kv_heads = 2) {
    const std::uint32_t d_model = 16;
    const std::uint32_t d_ff = 32;
    const std::uint32_t vocab = 8;
    const std::uint32_t head_dim = d_model / n_heads;
    const std::uint32_t kv_dim = n_kv_heads * head_dim;

    struct TSpec {
        std::string name;
        std::vector<std::uint64_t> ne;
        std::uint64_t nbytes;
        std::uint64_t off;
    };
    std::vector<TSpec> specs;
    std::uint64_t cursor = 0;
    auto add = [&](const std::string& name, std::vector<std::uint64_t> ne) {
        std::uint64_t elems = 1;
        for (auto d : ne) elems *= d;
        const std::uint64_t nb = elems * 4ULL;
        const std::uint64_t aligned = (cursor + 31ULL) & ~31ULL;
        specs.push_back({name, std::move(ne), nb, aligned});
        cursor = aligned + nb;
    };

    add("token_embd.weight", {d_model, vocab});
    add("output_norm.weight", {d_model});
    if (!tied_output) add("output.weight", {d_model, vocab});
    add("blk.0.attn_norm.weight", {d_model});
    add("blk.0.attn_q.weight", {d_model, d_model});
    add("blk.0.attn_k.weight", {d_model, kv_dim});
    add("blk.0.attn_v.weight", {d_model, kv_dim});
    add("blk.0.attn_output.weight", {d_model, d_model});
    if (with_qkv_bias) {
        add("blk.0.attn_q.bias", {d_model});
        add("blk.0.attn_k.bias", {kv_dim});
        add("blk.0.attn_v.bias", {kv_dim});
    }
    add("blk.0.ffn_norm.weight", {d_model});
    add("blk.0.ffn_gate.weight", {d_model, d_ff});
    add("blk.0.ffn_up.weight", {d_model, d_ff});
    add("blk.0.ffn_down.weight", {d_ff, d_model});

    MiniGGUFWriter b;
    b.write_header(3, specs.size(), 8);
    b.kv_str("general.architecture", arch);
    b.kv_u32(arch + ".context_length", 256);
    b.kv_u32(arch + ".embedding_length", d_model);
    b.kv_u32(arch + ".block_count", 1);
    b.kv_u32(arch + ".attention.head_count", n_heads);
    b.kv_u32(arch + ".attention.head_count_kv", n_kv_heads);
    b.kv_u32(arch + ".feed_forward_length", d_ff);
    b.kv_u32(arch + ".vocab_size", vocab);

    for (const auto& s : specs) b.tensor_info(s.name, s.ne, 0, s.off);
    b.align_pad(32);
    b.buf.resize(b.buf.size() + static_cast<std::size_t>(cursor), 0);
    return b.buf;
}

bool test_exec_params_mask() {
    synapse::ExecParams p;
    if (!p.is_layer_active(0) || !p.is_layer_active(63) || !p.is_layer_active(64) ||
        !p.is_layer_active(127) || p.is_layer_active(-1) || p.is_layer_active(128)) {
        std::cerr << "[FAIL] exec_params: default 128-layer mask mismatch\n";
        return false;
    }
    p.set_layer_active(79, false);
    if (p.is_layer_active(79) || !p.is_layer_active(78) || !p.is_layer_active(80)) {
        std::cerr << "[FAIL] exec_params: layer 79 toggle mismatch\n";
        return false;
    }
    p.set_layer_active(79, true);
    return p.is_layer_active(79);
}

bool test_state_cache() {
    using namespace synapse;
    const std::size_t est_fp16 = StateCache::estimate_bytes(2, 16, 8, DType::FP16);
    const std::size_t est_fp32 = StateCache::estimate_bytes(2, 16, 8, DType::FP32);
    if (est_fp16 != 2 * 2 * 16 * 8 * 2 || est_fp32 != 2 * est_fp16) {
        std::cerr << "[FAIL] state_cache: estimate_bytes mismatch\n";
        return false;
    }

    StateCache kv(2, 16, 8, DType::FP32);
    Tensor k0 = kv.key_row(1, 3);
    k0.data_as<float>()[7] = 9.5f;
    if (kv.key_row(1, 3).data_as<float>()[7] != 9.5f) {
        std::cerr << "[FAIL] state_cache: row read/write mismatch\n";
        return false;
    }

    const std::int64_t snap = kv.snapshot();
    kv.commit(6);
    kv.rollback(4);
    if (snap != 0 || kv.length() != 4) {
        std::cerr << "[FAIL] state_cache: snapshot/commit/rollback mismatch\n";
        return false;
    }
    kv.reset();
    if (kv.length() != 0) {
        std::cerr << "[FAIL] state_cache: reset failed\n";
        return false;
    }

    return expect_throw<std::invalid_argument>(
               [] { (void)StateCache::estimate_bytes(2, 16, 8, DType::Q4_0); },
               "invalid kv dtype") &&
           expect_throw<std::out_of_range>(
               [&] { kv.commit(17); }, "commit past max_seq") &&
           expect_throw<std::out_of_range>(
               [&] { kv.rollback(1); }, "rollback past current_len") &&
           expect_throw<std::out_of_range>(
               [&] { (void)kv.key_row(2, 0); }, "layer out of bounds") &&
           expect_throw<std::overflow_error>(
               [] {
                   (void)StateCache::estimate_bytes(
                       std::numeric_limits<std::int64_t>::max(), 1024, 1024, DType::FP32);
               },
               "estimate_bytes overflow");
}

bool test_arch_registry_and_manager() {
    using namespace synapse;

    // 1. Qwen2 with QKV biases + tied head.
    {
        TempGGUF tf("synapse_m13_qwen2.gguf", build_tiny_arch_gguf("qwen2", true, true));
        ModelManager mgr;
        LoadOptions opts;
        opts.context_length = 64;
        opts.kv_dtype = DType::FP16;
        opts.available_ram_override = 1ULL * 1024ULL * 1024ULL * 1024ULL;
        mgr.load(tf.str(), opts);

        if (!mgr.is_loaded() || mgr.model().rope_type != RoPEType::NEOX_HALF_SPLIT ||
            !mgr.model().has_tied_embeddings || mgr.model().layers[0].bq.rank != 1 ||
            mgr.cache().max_seq() != 64) {
            std::cerr << "[FAIL] arch_registry: qwen2 build mismatch\n";
            return false;
        }
        mgr.unload();
        if (mgr.is_loaded()) {
            std::cerr << "[FAIL] model_manager: unload failed\n";
            return false;
        }
    }

    // 2. Llama without biases + separate output head.
    {
        TempGGUF tf("synapse_m13_llama.gguf", build_tiny_arch_gguf("llama", false, false));
        GGUFFile file = GGUFFile::load(tf.str());
        Model m = ArchRegistry::default_registry().build(file);
        if (m.rope_type != RoPEType::INTERLEAVED || m.has_tied_embeddings ||
            m.layers[0].bq.rank != 0) {
            std::cerr << "[FAIL] arch_registry: llama build mismatch\n";
            return false;
        }
    }

    // 3. Unknown architecture fails loudly.
    {
        TempGGUF tf("synapse_m13_unknown.gguf", build_tiny_arch_gguf("mystery", false, true));
        GGUFFile file = GGUFFile::load(tf.str());
        if (!expect_throw<std::runtime_error>(
                [&] { (void)ArchRegistry::default_registry().build(file); },
                "unknown architecture")) {
            return false;
        }
    }

    // 4. Invalid GQA ratio fails loudly.
    {
        TempGGUF tf("synapse_m13_badgqa.gguf", build_tiny_arch_gguf("llama", false, true, 4, 3));
        GGUFFile file = GGUFFile::load(tf.str());
        if (!expect_throw<std::runtime_error>(
                [&] { (void)ArchRegistry::default_registry().build(file); },
                "invalid GQA ratio")) {
            return false;
        }
    }

    // 5. Load-time physical RAM fit check fails loudly with suggested context.
    {
        TempGGUF tf("synapse_m13_fit.gguf", build_tiny_arch_gguf("qwen2", true, true));
        ModelManager mgr;
        LoadOptions opts;
        opts.context_length = 256;
        opts.kv_dtype = DType::FP32;
        opts.safety_margin_bytes = 0;
        opts.available_ram_override = 1024ULL;  // Tiny RAM budget forces failure.
        if (!expect_throw<std::runtime_error>(
                [&] { mgr.load(tf.str(), opts); }, "fit check failure")) {
            return false;
        }
        if (mgr.is_loaded()) {
            std::cerr << "[FAIL] model_manager: must stay unloaded after fit failure\n";
            return false;
        }
    }

    return true;
}

}  // namespace

bool run_model_state_tests() {
    bool ok = true;
    ok &= test_exec_params_mask();
    ok &= test_state_cache();
    ok &= test_arch_registry_and_manager();
    return ok;
}
