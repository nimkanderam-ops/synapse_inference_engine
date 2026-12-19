#include "core/gguf.hpp"

#include <cmath>
#include <cstddef>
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

class GGUFBuilder {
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

    void write_header(std::uint32_t version, std::uint64_t tensor_count, std::uint64_t kv_count) {
        write_scalar<std::uint32_t>(0x46554747U);  // "GGUF"
        write_scalar<std::uint32_t>(version);
        write_scalar<std::uint64_t>(tensor_count);
        write_scalar<std::uint64_t>(kv_count);
    }

    void write_kv_str(const std::string& k, const std::string& v) {
        write_str(k);
        write_scalar<std::uint32_t>(8);  // STRING
        write_str(v);
    }

    void write_kv_u32(const std::string& k, std::uint32_t v) {
        write_str(k);
        write_scalar<std::uint32_t>(4);  // UINT32
        write_scalar<std::uint32_t>(v);
    }

    void write_kv_f32(const std::string& k, float v) {
        write_str(k);
        write_scalar<std::uint32_t>(6);  // FLOAT32
        write_scalar<float>(v);
    }

    void write_kv_bool(const std::string& k, bool v) {
        write_str(k);
        write_scalar<std::uint32_t>(7);  // BOOL
        write_scalar<std::uint8_t>(v ? 1 : 0);
    }

    void write_kv_str_array(const std::string& k, const std::vector<std::string>& arr) {
        write_str(k);
        write_scalar<std::uint32_t>(9);  // ARRAY
        write_scalar<std::uint32_t>(8);  // STRING
        write_scalar<std::uint64_t>(arr.size());
        for (const auto& s : arr) {
            write_str(s);
        }
    }

    void write_tensor_info(const std::string& name, const std::vector<std::uint64_t>& ne,
                           std::uint32_t ggml_type, std::uint64_t offset) {
        write_str(name);
        write_scalar<std::uint32_t>(static_cast<std::uint32_t>(ne.size()));
        for (std::uint64_t d : ne) {
            write_scalar<std::uint64_t>(d);
        }
        write_scalar<std::uint32_t>(ggml_type);
        write_scalar<std::uint64_t>(offset);
    }

    void align_pad(std::size_t align) {
        const std::size_t rem = buf.size() % align;
        if (rem != 0) {
            buf.resize(buf.size() + (align - rem), 0);
        }
    }
};

struct TempFile {
    std::filesystem::path path;

    TempFile(const std::string& name, const std::vector<std::uint8_t>& bytes)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to create temp GGUF file");
        }
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    std::string str() const { return path.string(); }
};

bool expect_load_error(const std::string& name, const std::vector<std::uint8_t>& bytes,
                       const std::string& expected_substr) {
    TempFile tf(name, bytes);
    try {
        (void)synapse::GGUFFile::load(tf.str(), true);
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (!expected_substr.empty() && msg.find(expected_substr) == std::string::npos) {
            std::cerr << "[FAIL] gguf_error(" << name << "): expected substring '"
                      << expected_substr << "', got '" << msg << "'\n";
            return false;
        }
        return true;
    }
    std::cerr << "[FAIL] gguf_error(" << name << "): expected load failure\n";
    return false;
}

std::vector<std::uint8_t> build_valid_sample_gguf() {
    GGUFBuilder b;
    b.write_header(3, 3, 12);
    b.write_kv_str("general.architecture", "qwen2");
    b.write_kv_str("general.name", "tiny-test");
    b.write_kv_u32("general.alignment", 64);
    b.write_kv_u32("qwen2.context_length", 2048);
    b.write_kv_u32("qwen2.embedding_length", 64);
    b.write_kv_u32("qwen2.block_count", 2);
    b.write_kv_u32("qwen2.attention.head_count", 4);
    b.write_kv_u32("qwen2.attention.head_count_kv", 2);
    b.write_kv_u32("qwen2.feed_forward_length", 128);
    b.write_kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_bool("qwen2.test_flag", true);
    b.write_kv_str_array("tokenizer.ggml.tokens", {"<a>", "<b>", "<c>", "<d>"});

    // Tensor 0: token_embd.weight, ne=[64, 4] -> C-order shape [4, 64], F32 (1024 B)
    // Tensor 1: blk.0.attn_q.weight, ne=[64, 4] -> C-order shape [4, 64], Q4_0 (144 B -> pad to 64)
    // Tensor 2: blk.0.attn_norm.weight, ne=[64] -> C-order shape [64], F32 (256 B)
    // Note: output.weight omitted -> tied to token_embd.weight.
    const std::uint64_t off0 = 0;
    const std::uint64_t off1 = 1024;
    const std::uint64_t off2 = 1024 + 192;  // 144 rounded up to 64 = 192

    b.write_tensor_info("token_embd.weight", {64, 4}, 0, off0);
    b.write_tensor_info("blk.0.attn_q.weight", {64, 4}, 2, off1);
    b.write_tensor_info("blk.0.attn_norm.weight", {64}, 0, off2);

    b.align_pad(64);
    std::vector<std::uint8_t> data(off2 + 256, 0);
    float emb_sample = 3.25f;
    std::memcpy(data.data() + off0, &emb_sample, sizeof(float));
    data[off1] = 0xAB;
    float norm_sample = 1.5f;
    std::memcpy(data.data() + off2 + 4, &norm_sample, sizeof(float));
    b.write_bytes(data.data(), data.size());
    return b.buf;
}

bool test_valid_gguf_load(bool use_mmap) {
    using namespace synapse;
    TempFile tf(use_mmap ? "synapse_valid_mmap.gguf" : "synapse_valid_nommap.gguf",
                build_valid_sample_gguf());
    GGUFFile gguf = GGUFFile::load(tf.str(), use_mmap);

    if (gguf.version() != 3 || gguf.alignment() != 64 || gguf.is_mmap() != use_mmap ||
        !gguf.has_tied_embeddings()) {
        std::cerr << "[FAIL] gguf_valid: header/alignment/mmap/tied mismatch\n";
        return false;
    }

    const auto& cfg = gguf.config();
    if (cfg.architecture != "qwen2" || cfg.model_name != "tiny-test" ||
        cfg.context_length != 2048 || cfg.embedding_length != 64 ||
        cfg.block_count != 2 || cfg.head_count != 4 || cfg.head_count_kv != 2 ||
        cfg.feed_forward_length != 128 || cfg.rope_dimension_count != 16 ||
        cfg.vocab_size != 4 || std::fabs(cfg.rms_norm_eps - 1e-6f) > 1e-9f) {
        std::cerr << "[FAIL] gguf_valid: ModelConfig mismatch\n";
        return false;
    }

    // Check reversed dimensions and data values.
    const Tensor& emb = gguf.get_tensor("token_embd.weight");
    const Tensor& out = gguf.get_tensor("output.weight");
    if (emb.rank != 2 || emb.shape[0] != 4 || emb.shape[1] != 64 ||
        emb.data != out.data || emb.data_as<float>()[0] != 3.25f) {
        std::cerr << "[FAIL] gguf_valid: token_embd/output alias mismatch\n";
        return false;
    }

    const Tensor& wq = gguf.get_tensor("blk.0.attn_q.weight");
    if (wq.dtype != DType::Q4_0 || wq.shape[0] != 4 || wq.shape[1] != 64 ||
        wq.nbytes() != 144 || wq.data_as<std::uint8_t>()[0] != 0xAB) {
        std::cerr << "[FAIL] gguf_valid: Q4_0 tensor mismatch\n";
        return false;
    }

    const Tensor& norm = gguf.get_tensor("blk.0.attn_norm.weight");
    if (norm.dtype != DType::FP32 || norm.rank != 1 || norm.shape[0] != 64 ||
        norm.data_as<float>()[1] != 1.5f) {
        std::cerr << "[FAIL] gguf_valid: norm tensor mismatch\n";
        return false;
    }

    // Move-construct & move-assign safety check (verifies index-based alias never dangles).
    GGUFFile moved(std::move(gguf));
    GGUFFile assigned;
    assigned = std::move(moved);
    const Tensor& moved_out = assigned.get_tensor("output.weight");
    const Tensor& moved_emb = assigned.get_tensor("token_embd.weight");
    if (moved_out.data != moved_emb.data || moved_out.data_as<float>()[0] != 3.25f) {
        std::cerr << "[FAIL] gguf_valid: tied output alias broken after move\n";
        return false;
    }

    assigned.prefetch();
    return true;
}

bool test_invalid_gguf_cases() {
    // 1. Bad magic
    {
        GGUFBuilder b;
        b.write_scalar<std::uint32_t>(0x12345678U);
        b.write_scalar<std::uint32_t>(3);
        b.write_scalar<std::uint64_t>(0);
        b.write_scalar<std::uint64_t>(0);
        if (!expect_load_error("bad_magic.gguf", b.buf, "magic")) return false;
    }
    // 2. Unsupported version
    {
        GGUFBuilder b;
        b.write_header(99, 0, 0);
        if (!expect_load_error("bad_ver.gguf", b.buf, "version")) return false;
    }
    // 3. Unsupported dtype names tensor loudly
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("blk.0.bad_weight", {32, 2}, 999, 0);
        b.align_pad(32);
        b.buf.resize(b.buf.size() + 256, 0);
        if (!expect_load_error("bad_dtype.gguf", b.buf, "blk.0.bad_weight")) return false;
    }
    // 4. Truncated tensor data / out-of-bounds offset
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("w", {64}, 0, 0);
        b.align_pad(32);
        b.buf.resize(b.buf.size() + 64, 0);  // needs 256 bytes
        if (!expect_load_error("trunc_data.gguf", b.buf, "end of file")) return false;
    }
    // 5a. kv_count exceeds remaining file bytes
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_scalar<std::uint64_t>(1);
        if (!expect_load_error("bad_kv_count.gguf", b.buf, "metadata_kv_count")) return false;
    }
    // 5b. Overflowing string length (with enough bytes to pass kv_count sanity check)
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_scalar<std::uint64_t>(std::numeric_limits<std::uint64_t>::max());
        b.buf.resize(b.buf.size() + 16, 0);
        if (!expect_load_error("bad_strlen.gguf", b.buf, "truncated")) return false;
    }
    // 6. Invalid general.alignment (non-power-of-two and zero)
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_kv_u32("general.alignment", 48);
        if (!expect_load_error("bad_align.gguf", b.buf, "alignment")) return false;
    }
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_kv_u32("general.alignment", 0);
        if (!expect_load_error("zero_align.gguf", b.buf, "alignment")) return false;
    }
    // 7. Invalid bool byte
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_str("flag");
        b.write_scalar<std::uint32_t>(7);  // BOOL
        b.write_scalar<std::uint8_t>(2);   // invalid
        if (!expect_load_error("bad_bool.gguf", b.buf, "bool")) return false;
    }
    // 8. Nested array rejected
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_str("nested");
        b.write_scalar<std::uint32_t>(9);  // ARRAY
        b.write_scalar<std::uint32_t>(9);  // ARRAY elem
        b.write_scalar<std::uint64_t>(1);
        if (!expect_load_error("nested_arr.gguf", b.buf, "nested")) return false;
    }
    // 9. Overflowing string array count rejected
    {
        GGUFBuilder b;
        b.write_header(3, 0, 1);
        b.write_str("toks");
        b.write_scalar<std::uint32_t>(9);  // ARRAY
        b.write_scalar<std::uint32_t>(8);  // STRING
        b.write_scalar<std::uint64_t>(std::numeric_limits<std::uint64_t>::max());
        if (!expect_load_error("bad_arr_cnt.gguf", b.buf, "truncated")) return false;
    }
    // 10. Duplicate metadata key rejected
    {
        GGUFBuilder b;
        b.write_header(3, 0, 2);
        b.write_kv_u32("dup", 1);
        b.write_kv_u32("dup", 2);
        if (!expect_load_error("dup_kv.gguf", b.buf, "duplicate metadata")) return false;
    }
    // 11. Duplicate tensor name rejected
    {
        GGUFBuilder b;
        b.write_header(3, 2, 0);
        b.write_tensor_info("dup_w", {32}, 0, 0);
        b.write_tensor_info("dup_w", {32}, 0, 128);
        b.align_pad(32);
        b.buf.resize(b.buf.size() + 256, 0);
        if (!expect_load_error("dup_tensor.gguf", b.buf, "duplicate tensor")) return false;
    }
    // 12. Zero-sized tensor dimension rejected
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("zero_w", {0, 4}, 0, 0);
        b.align_pad(32);
        if (!expect_load_error("zero_dim.gguf", b.buf, "zero-sized")) return false;
    }
    // 13. Invalid n_dims (0 and 5) rejected
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("bad_ndims", {1, 1, 1, 1, 1}, 0, 0);
        b.align_pad(32);
        if (!expect_load_error("ndims5.gguf", b.buf, "n_dims")) return false;
    }
    // 14. Tensor count exceeds remaining bytes
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.buf.resize(b.buf.size() + 8, 0);
        if (!expect_load_error("bad_tcount.gguf", b.buf, "tensor_count")) return false;
    }
    // 15. Tensor relative offset wrapping near UINT64_MAX rejected
    {
        GGUFBuilder b;
        b.write_header(3, 1, 0);
        b.write_tensor_info("wrap_w", {4}, 0, std::numeric_limits<std::uint64_t>::max() - 8);
        b.align_pad(32);
        b.buf.resize(b.buf.size() + 64, 0);
        if (!expect_load_error("wrap_off.gguf", b.buf, "bounds")) return false;
    }
    // 16. NaN / non-positive rms_norm_eps & rope_freq_base rejected
    {
        GGUFBuilder b;
        b.write_header(3, 0, 2);
        b.write_kv_str("general.architecture", "llama");
        b.write_kv_f32("llama.attention.layer_norm_rms_epsilon",
                       std::numeric_limits<float>::quiet_NaN());
        if (!expect_load_error("nan_eps.gguf", b.buf, "finite positive")) return false;
    }
    {
        GGUFBuilder b;
        b.write_header(3, 0, 2);
        b.write_kv_str("general.architecture", "llama");
        b.write_kv_f32("llama.rope.freq_base", -10000.0f);
        if (!expect_load_error("neg_rope.gguf", b.buf, "finite positive")) return false;
    }
    // 17. Valid GGUF v2 header accepted
    {
        GGUFBuilder b;
        b.write_header(2, 0, 1);
        b.write_kv_str("general.architecture", "llama");
        TempFile tf("valid_v2.gguf", b.buf);
        const auto v2 = synapse::GGUFFile::load(tf.str(), true);
        if (v2.version() != 2 || v2.alignment() != 32 || v2.config().architecture != "llama") {
            std::cerr << "[FAIL] valid_v2.gguf: unexpected v2 metadata\n";
            return false;
        }
    }
    // 18. Empty file rejected
    if (!expect_load_error("empty.gguf", {}, "empty")) return false;

    return true;
}

}  // namespace

bool run_gguf_loader_tests() {
    bool ok = true;
    ok &= test_valid_gguf_load(true);
    ok &= test_valid_gguf_load(false);
    ok &= test_invalid_gguf_cases();
    return ok;
}
