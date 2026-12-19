#pragma once

#include "core/dtype.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace synapse {

struct TransparentStringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    std::size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
    std::size_t operator()(const char* s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

enum class GGUFMetaType : std::uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct GGUFArray {
    GGUFMetaType elem_type = GGUFMetaType::UINT8;
    std::vector<std::uint8_t> u8;
    std::vector<std::int8_t> i8;
    std::vector<std::uint16_t> u16;
    std::vector<std::int16_t> i16;
    std::vector<std::uint32_t> u32;
    std::vector<std::int32_t> i32;
    std::vector<float> f32;
    std::vector<bool> b;
    std::vector<std::string> str;
    std::vector<std::uint64_t> u64;
    std::vector<std::int64_t> i64;
    std::vector<double> f64;

    std::size_t size() const noexcept;
};

struct GGUFMetaValue {
    GGUFMetaType type = GGUFMetaType::UINT8;
    std::variant<
        std::uint8_t,
        std::int8_t,
        std::uint16_t,
        std::int16_t,
        std::uint32_t,
        std::int32_t,
        float,
        bool,
        std::string,
        GGUFArray,
        std::uint64_t,
        std::int64_t,
        double> data;

    std::optional<std::uint64_t> as_u64() const noexcept;
    std::optional<std::int64_t> as_i64() const noexcept;
    std::optional<double> as_f64() const noexcept;
    std::optional<bool> as_bool() const noexcept;
    const std::string* as_string() const noexcept;
    const GGUFArray* as_array() const noexcept;
};

struct GGUFTensorInfo {
    std::string name;
    std::uint32_t ggml_type = 0;
    std::uint64_t relative_offset = 0;
    std::size_t nbytes = 0;
    Tensor tensor;  // Non-owning view pointing into mapped/loaded file bytes.
};

struct ModelConfig {
    std::string architecture;
    std::string model_name;
    std::int64_t context_length = 0;
    std::int64_t embedding_length = 0;
    std::int64_t block_count = 0;
    std::int64_t head_count = 0;
    std::int64_t head_count_kv = 0;
    std::int64_t feed_forward_length = 0;
    std::int64_t vocab_size = 0;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    std::int64_t rope_dimension_count = 0;
    float rope_scaling_factor = 1.0f;
    std::string rope_scaling_type;
    std::int64_t rope_orig_context_length = 0;
};

// Maps a file read-only via Win32 64-bit MapViewOfFile or POSIX mmap,
// or loads into a 64B-aligned heap buffer when use_mmap == false.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static MappedFile open(const std::string& utf8_path, bool use_mmap = true);

    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool is_mmap() const noexcept { return is_mmap_; }
    bool is_open() const noexcept { return data_ != nullptr; }

    // Best-effort OS page prefetch hint (PrefetchVirtualMemory / madvise).
    void prefetch() const noexcept;

private:
    void close() noexcept;

    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    bool is_mmap_ = false;
#if defined(_WIN32)
    void* file_handle_ = nullptr;     // INVALID_HANDLE_VALUE stored as nullptr when closed
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

class GGUFFile {
public:
    GGUFFile() = default;

    static GGUFFile load(const std::string& utf8_path, bool use_mmap = true);

    std::uint32_t version() const noexcept { return version_; }
    std::uint64_t alignment() const noexcept { return alignment_; }
    std::uint64_t tensor_data_offset() const noexcept { return tensor_data_offset_; }
    std::size_t file_size() const noexcept { return file_.size(); }
    bool is_mmap() const noexcept { return file_.is_mmap(); }
    bool has_tied_embeddings() const noexcept { return tied_embeddings_; }

    using MetaMap =
        std::unordered_map<std::string, GGUFMetaValue, TransparentStringHash, std::equal_to<>>;
    using TensorIndexMap =
        std::unordered_map<std::string, std::size_t, TransparentStringHash, std::equal_to<>>;

    const ModelConfig& config() const noexcept { return config_; }
    const MetaMap& metadata() const noexcept { return metadata_; }
    const std::vector<GGUFTensorInfo>& tensors() const noexcept { return tensors_; }

    const GGUFMetaValue* find_meta(std::string_view key) const noexcept;
    const GGUFTensorInfo* find_tensor(std::string_view name) const noexcept;
    const Tensor& get_tensor(std::string_view name) const;
    void prefetch() const noexcept { file_.prefetch(); }

private:
    MappedFile file_;
    std::uint32_t version_ = 0;
    std::uint64_t alignment_ = 32;
    std::uint64_t tensor_data_offset_ = 0;
    bool tied_embeddings_ = false;
    ModelConfig config_;
    MetaMap metadata_;
    std::vector<GGUFTensorInfo> tensors_;
    TensorIndexMap tensor_index_;
    std::optional<std::size_t> output_alias_index_;
};

}  // namespace synapse
