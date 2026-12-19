#include "core/gguf.hpp"

#include "core/aligned_mem.hpp"
#include "core/logger.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace synapse {
namespace {

constexpr std::uint32_t kGGUFMagic = 0x46554747U;  // "GGUF" little-endian
constexpr std::uint64_t kDefaultAlignment = 32ULL;
constexpr std::uint64_t kMaxAlignment = 1ULL << 30;  // 1 GiB sanity cap
constexpr std::size_t kReadChunkBytes = 1ULL << 28;  // 256 MiB chunk (< 2 GiB OS limit)

bool is_power_of_two(std::uint64_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t align) {
    if (!is_power_of_two(align)) {
        throw std::runtime_error("GGUF: alignment must be a non-zero power of two");
    }
    const std::uint64_t mask = align - 1;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        throw std::overflow_error("GGUF: aligned offset overflow");
    }
    return (value + mask) & ~mask;
}

DType ggml_type_to_dtype(std::uint32_t ggml_type, std::string_view tensor_name) {
    switch (ggml_type) {
        case 0:  return DType::FP32;
        case 1:  return DType::FP16;
        case 2:  return DType::Q4_0;
        case 8:  return DType::Q8_0;
        case 12: return DType::Q4_K;
        case 13: return DType::Q5_K;
        case 14: return DType::Q6_K;
        case 15: return DType::Q8_K;
        case 26: return DType::INT32;
        case 30: return DType::BF16;
        default:
            throw std::runtime_error(
                "GGUF: unsupported tensor dtype (ggml_type=" + std::to_string(ggml_type) +
                ") for tensor '" + std::string(tensor_name) + "'");
    }
}

class BinaryReader {
public:
    BinaryReader(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(static_cast<std::uint64_t>(size)), pos_(0) {}

    std::uint64_t pos() const noexcept { return pos_; }
    std::uint64_t remaining() const noexcept { return size_ - pos_; }

    void ensure(std::uint64_t count, const char* what) const {
        if (count > remaining()) {
            throw std::runtime_error(std::string("GGUF: truncated file while reading ") + what);
        }
    }

    template <typename T>
    T read_scalar(const char* what) {
        ensure(sizeof(T), what);
        T value{};
        std::memcpy(&value, data_ + static_cast<std::size_t>(pos_), sizeof(T));
        pos_ += sizeof(T);
        return value;
    }

    std::string read_string(const char* what) {
        const std::uint64_t len = read_scalar<std::uint64_t>(what);
        ensure(len, what);
        if (len > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::overflow_error(std::string("GGUF: string too large in ") + what);
        }
        const auto slen = static_cast<std::size_t>(len);
        std::string out(reinterpret_cast<const char*>(data_ + static_cast<std::size_t>(pos_)), slen);
        pos_ += len;
        return out;
    }

    bool read_bool(const char* what) {
        const std::uint8_t raw = read_scalar<std::uint8_t>(what);
        if (raw > 1) {
            throw std::runtime_error(std::string("GGUF: invalid bool byte (") +
                                     std::to_string(raw) + ") in " + what);
        }
        return raw != 0;
    }

private:
    const std::uint8_t* data_;
    std::uint64_t size_;
    std::uint64_t pos_;
};

template <typename T>
void read_scalar_array(BinaryReader& reader, std::uint64_t count, std::vector<T>& out,
                       const char* what) {
    if (count > reader.remaining() / sizeof(T)) {
        throw std::runtime_error(std::string("GGUF: truncated or overflowing array in ") + what);
    }
    const auto n = static_cast<std::size_t>(count);
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = reader.read_scalar<T>(what);
    }
}

GGUFMetaValue read_meta_value(BinaryReader& reader, std::uint32_t raw_type,
                              const std::string& key) {
    GGUFMetaValue mv;
    const auto type = static_cast<GGUFMetaType>(raw_type);
    mv.type = type;
    const char* ctx = key.c_str();

    switch (type) {
        case GGUFMetaType::UINT8:   mv.data = reader.read_scalar<std::uint8_t>(ctx); break;
        case GGUFMetaType::INT8:    mv.data = reader.read_scalar<std::int8_t>(ctx); break;
        case GGUFMetaType::UINT16:  mv.data = reader.read_scalar<std::uint16_t>(ctx); break;
        case GGUFMetaType::INT16:   mv.data = reader.read_scalar<std::int16_t>(ctx); break;
        case GGUFMetaType::UINT32:  mv.data = reader.read_scalar<std::uint32_t>(ctx); break;
        case GGUFMetaType::INT32:   mv.data = reader.read_scalar<std::int32_t>(ctx); break;
        case GGUFMetaType::FLOAT32: mv.data = reader.read_scalar<float>(ctx); break;
        case GGUFMetaType::BOOL:    mv.data = reader.read_bool(ctx); break;
        case GGUFMetaType::STRING:  mv.data = reader.read_string(ctx); break;
        case GGUFMetaType::UINT64:  mv.data = reader.read_scalar<std::uint64_t>(ctx); break;
        case GGUFMetaType::INT64:   mv.data = reader.read_scalar<std::int64_t>(ctx); break;
        case GGUFMetaType::FLOAT64: mv.data = reader.read_scalar<double>(ctx); break;
        case GGUFMetaType::ARRAY: {
            const std::uint32_t raw_elem = reader.read_scalar<std::uint32_t>(ctx);
            const std::uint64_t count = reader.read_scalar<std::uint64_t>(ctx);
            GGUFArray arr;
            arr.elem_type = static_cast<GGUFMetaType>(raw_elem);

            switch (arr.elem_type) {
                case GGUFMetaType::UINT8:   read_scalar_array(reader, count, arr.u8, ctx); break;
                case GGUFMetaType::INT8:    read_scalar_array(reader, count, arr.i8, ctx); break;
                case GGUFMetaType::UINT16:  read_scalar_array(reader, count, arr.u16, ctx); break;
                case GGUFMetaType::INT16:   read_scalar_array(reader, count, arr.i16, ctx); break;
                case GGUFMetaType::UINT32:  read_scalar_array(reader, count, arr.u32, ctx); break;
                case GGUFMetaType::INT32:   read_scalar_array(reader, count, arr.i32, ctx); break;
                case GGUFMetaType::FLOAT32: read_scalar_array(reader, count, arr.f32, ctx); break;
                case GGUFMetaType::UINT64:  read_scalar_array(reader, count, arr.u64, ctx); break;
                case GGUFMetaType::INT64:   read_scalar_array(reader, count, arr.i64, ctx); break;
                case GGUFMetaType::FLOAT64: read_scalar_array(reader, count, arr.f64, ctx); break;
                case GGUFMetaType::BOOL: {
                    if (count > reader.remaining()) {
                        throw std::runtime_error("GGUF: truncated bool array in " + key);
                    }
                    const auto n = static_cast<std::size_t>(count);
                    arr.b.reserve(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        arr.b.push_back(reader.read_bool(ctx));
                    }
                    break;
                }
                case GGUFMetaType::STRING: {
                    // Each string requires at least 8 bytes for its uint64_t length prefix.
                    if (count > reader.remaining() / sizeof(std::uint64_t)) {
                        throw std::runtime_error("GGUF: truncated string array in " + key);
                    }
                    const auto n = static_cast<std::size_t>(count);
                    arr.str.reserve(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        arr.str.push_back(reader.read_string(ctx));
                    }
                    break;
                }
                case GGUFMetaType::ARRAY:
                    throw std::runtime_error("GGUF: nested arrays are not supported (key '" +
                                             key + "')");
                default:
                    throw std::runtime_error("GGUF: unsupported array element type (" +
                                             std::to_string(raw_elem) + ") in key '" + key + "'");
            }
            mv.data = std::move(arr);
            break;
        }
        default:
            throw std::runtime_error("GGUF: unsupported metadata value type (" +
                                     std::to_string(raw_type) + ") for key '" + key + "'");
    }
    return mv;
}

std::int64_t checked_u64_to_i64(std::uint64_t v, const std::string& key) {
    if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::overflow_error("GGUF: metadata integer out of int64_t range for key '" +
                                  key + "'");
    }
    return static_cast<std::int64_t>(v);
}

std::int64_t meta_to_nonneg_i64(const GGUFMetaValue& mv, const std::string& key) {
    if (auto u = mv.as_u64()) {
        return checked_u64_to_i64(*u, key);
    }
    if (auto s = mv.as_i64()) {
        if (*s < 0) {
            throw std::runtime_error("GGUF: negative value not allowed for key '" + key + "'");
        }
        return *s;
    }
    throw std::runtime_error("GGUF: expected integer metadata for key '" + key + "'");
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) {
        throw std::invalid_argument("MappedFile: empty file path");
    }
    if (utf8.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("MappedFile: file path too long");
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) {
        throw std::runtime_error("MappedFile: invalid UTF-8 file path: " + utf8);
    }
    std::wstring wide(static_cast<std::size_t>(needed), L'\0');
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()),
        wide.data(), needed);
    if (written != needed) {
        throw std::runtime_error("MappedFile: UTF-8 to UTF-16 path conversion failed");
    }
    return wide;
}
#endif

}  // namespace

std::size_t GGUFArray::size() const noexcept {
    switch (elem_type) {
        case GGUFMetaType::UINT8:   return u8.size();
        case GGUFMetaType::INT8:    return i8.size();
        case GGUFMetaType::UINT16:  return u16.size();
        case GGUFMetaType::INT16:   return i16.size();
        case GGUFMetaType::UINT32:  return u32.size();
        case GGUFMetaType::INT32:   return i32.size();
        case GGUFMetaType::FLOAT32: return f32.size();
        case GGUFMetaType::BOOL:    return b.size();
        case GGUFMetaType::STRING:  return str.size();
        case GGUFMetaType::UINT64:  return u64.size();
        case GGUFMetaType::INT64:   return i64.size();
        case GGUFMetaType::FLOAT64: return f64.size();
        case GGUFMetaType::ARRAY:   return 0;
    }
    return 0;
}

std::optional<std::uint64_t> GGUFMetaValue::as_u64() const noexcept {
    switch (type) {
        case GGUFMetaType::UINT8:  return static_cast<std::uint64_t>(std::get<std::uint8_t>(data));
        case GGUFMetaType::UINT16: return static_cast<std::uint64_t>(std::get<std::uint16_t>(data));
        case GGUFMetaType::UINT32: return static_cast<std::uint64_t>(std::get<std::uint32_t>(data));
        case GGUFMetaType::UINT64: return std::get<std::uint64_t>(data);
        default: return std::nullopt;
    }
}

std::optional<std::int64_t> GGUFMetaValue::as_i64() const noexcept {
    switch (type) {
        case GGUFMetaType::INT8:  return static_cast<std::int64_t>(std::get<std::int8_t>(data));
        case GGUFMetaType::INT16: return static_cast<std::int64_t>(std::get<std::int16_t>(data));
        case GGUFMetaType::INT32: return static_cast<std::int64_t>(std::get<std::int32_t>(data));
        case GGUFMetaType::INT64: return std::get<std::int64_t>(data);
        default: return std::nullopt;
    }
}

std::optional<double> GGUFMetaValue::as_f64() const noexcept {
    switch (type) {
        case GGUFMetaType::FLOAT32: return static_cast<double>(std::get<float>(data));
        case GGUFMetaType::FLOAT64: return std::get<double>(data);
        default: return std::nullopt;
    }
}

std::optional<bool> GGUFMetaValue::as_bool() const noexcept {
    if (type == GGUFMetaType::BOOL) {
        return std::get<bool>(data);
    }
    return std::nullopt;
}

const std::string* GGUFMetaValue::as_string() const noexcept {
    if (type == GGUFMetaType::STRING) {
        return &std::get<std::string>(data);
    }
    return nullptr;
}

const GGUFArray* GGUFMetaValue::as_array() const noexcept {
    if (type == GGUFMetaType::ARRAY) {
        return &std::get<GGUFArray>(data);
    }
    return nullptr;
}

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      is_mmap_(std::exchange(other.is_mmap_, false)),
#if defined(_WIN32)
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#else
      fd_(std::exchange(other.fd_, -1))
#endif
{}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        is_mmap_ = std::exchange(other.is_mmap_, false);
#if defined(_WIN32)
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
    }
    return *this;
}

void MappedFile::close() noexcept {
#if defined(_WIN32)
    if (data_ != nullptr) {
        if (is_mmap_) {
            UnmapViewOfFile(data_);
        } else {
            aligned_free_64(const_cast<std::uint8_t*>(data_));
        }
        data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr) {
        if (is_mmap_) {
            ::munmap(const_cast<std::uint8_t*>(data_), size_);
        } else {
            aligned_free_64(const_cast<std::uint8_t*>(data_));
        }
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
    is_mmap_ = false;
}

MappedFile MappedFile::open(const std::string& utf8_path, bool use_mmap) {
    MappedFile mf;
#if defined(_WIN32)
    const std::wstring wpath = utf8_to_wide(utf8_path);
    HANDLE hfile = CreateFileW(
        wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hfile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("MappedFile: failed to open file: " + utf8_path);
    }
    mf.file_handle_ = hfile;

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(hfile, &fsize) || fsize.QuadPart < 0) {
        throw std::runtime_error("MappedFile: failed to query file size: " + utf8_path);
    }
    const std::uint64_t u64_size = static_cast<std::uint64_t>(fsize.QuadPart);
    if (u64_size == 0) {
        throw std::runtime_error("MappedFile: file is empty: " + utf8_path);
    }
    if (u64_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("MappedFile: file exceeds addressable size_t");
    }
    mf.size_ = static_cast<std::size_t>(u64_size);

    if (use_mmap) {
        HANDLE hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (hmap == nullptr) {
            throw std::runtime_error("MappedFile: CreateFileMappingW failed: " + utf8_path);
        }
        mf.mapping_handle_ = hmap;

        void* view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        if (view == nullptr) {
            throw std::runtime_error("MappedFile: MapViewOfFile failed: " + utf8_path);
        }
        mf.data_ = static_cast<const std::uint8_t*>(view);
        mf.is_mmap_ = true;
    } else {
        auto* buf = static_cast<std::uint8_t*>(aligned_alloc_64(mf.size_));
        if (!buf) {
            throw std::runtime_error("MappedFile: failed to allocate aligned buffer for: " +
                                     utf8_path);
        }
        mf.data_ = buf;
        mf.is_mmap_ = false;

        std::size_t total_read = 0;
        while (total_read < mf.size_) {
            const std::size_t remain = mf.size_ - total_read;
            const DWORD to_read = static_cast<DWORD>(remain < kReadChunkBytes ? remain : kReadChunkBytes);
            DWORD got = 0;
            if (!ReadFile(hfile, buf + total_read, to_read, &got, nullptr) || got == 0) {
                throw std::runtime_error("MappedFile: ReadFile failed on: " + utf8_path);
            }
            total_read += static_cast<std::size_t>(got);
        }
        CloseHandle(hfile);
        mf.file_handle_ = nullptr;
    }
#else
    if (utf8_path.empty()) {
        throw std::invalid_argument("MappedFile: empty file path");
    }
    const int fd = ::open(utf8_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("MappedFile: failed to open file: " + utf8_path);
    }
    mf.fd_ = fd;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        throw std::runtime_error("MappedFile: fstat failed on: " + utf8_path);
    }
    const std::uint64_t u64_size = static_cast<std::uint64_t>(st.st_size);
    if (u64_size == 0) {
        throw std::runtime_error("MappedFile: file is empty: " + utf8_path);
    }
    if (u64_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("MappedFile: file exceeds addressable size_t");
    }
    mf.size_ = static_cast<std::size_t>(u64_size);

    if (use_mmap) {
        void* view = ::mmap(nullptr, mf.size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            throw std::runtime_error("MappedFile: mmap failed on: " + utf8_path);
        }
        mf.data_ = static_cast<const std::uint8_t*>(view);
        mf.is_mmap_ = true;
    } else {
        auto* buf = static_cast<std::uint8_t*>(aligned_alloc_64(mf.size_));
        if (!buf) {
            throw std::runtime_error("MappedFile: failed to allocate aligned buffer for: " +
                                     utf8_path);
        }
        mf.data_ = buf;
        mf.is_mmap_ = false;

        std::size_t total_read = 0;
        while (total_read < mf.size_) {
            const std::size_t remain = mf.size_ - total_read;
            const std::size_t to_read = (remain < kReadChunkBytes) ? remain : kReadChunkBytes;
            const ssize_t got = ::read(fd, buf + total_read, to_read);
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error("MappedFile: read failed on: " + utf8_path);
            }
            if (got == 0) {
                throw std::runtime_error("MappedFile: unexpected EOF reading: " + utf8_path);
            }
            total_read += static_cast<std::size_t>(got);
        }
        ::close(fd);
        mf.fd_ = -1;
    }
#endif
    return mf;
}

void MappedFile::prefetch() const noexcept {
    if (!data_ || size_ == 0 || !is_mmap_) {
        return;
    }
#if defined(_WIN32)
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<std::uint8_t*>(data_);
    entry.NumberOfBytes = size_;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#elif defined(MADV_WILLNEED)
    ::madvise(const_cast<std::uint8_t*>(data_), size_, MADV_WILLNEED);
#endif
}

GGUFFile GGUFFile::load(const std::string& utf8_path, bool use_mmap) {
    GGUFFile gguf;
    gguf.file_ = MappedFile::open(utf8_path, use_mmap);

    BinaryReader reader(gguf.file_.data(), gguf.file_.size());
    const std::uint32_t magic = reader.read_scalar<std::uint32_t>("magic");
    if (magic != kGGUFMagic) {
        throw std::runtime_error("GGUF: invalid magic header in " + utf8_path);
    }

    gguf.version_ = reader.read_scalar<std::uint32_t>("version");
    if (gguf.version_ != 2 && gguf.version_ != 3) {
        throw std::runtime_error("GGUF: unsupported version " + std::to_string(gguf.version_) +
                                 " (expected 2 or 3)");
    }

    const std::uint64_t tensor_count = reader.read_scalar<std::uint64_t>("tensor_count");
    const std::uint64_t kv_count = reader.read_scalar<std::uint64_t>("metadata_kv_count");

    // Sanity check minimum entry sizes before reserving containers.
    // Each KV entry has >= 8 (key len) + 4 (type) + 1 (min val) = 13 bytes.
    if (kv_count > reader.remaining() / 13ULL) {
        throw std::runtime_error("GGUF: metadata_kv_count exceeds remaining file bytes");
    }
    gguf.metadata_.reserve(static_cast<std::size_t>(kv_count));
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key = reader.read_string("metadata key");
        const std::uint32_t raw_type = reader.read_scalar<std::uint32_t>("metadata type");
        GGUFMetaValue val = read_meta_value(reader, raw_type, key);
        auto [it, inserted] = gguf.metadata_.emplace(std::move(key), std::move(val));
        if (!inserted) {
            throw std::runtime_error("GGUF: duplicate metadata key '" + it->first + "'");
        }
    }

    if (const GGUFMetaValue* align_mv = gguf.find_meta("general.alignment")) {
        const std::int64_t a = meta_to_nonneg_i64(*align_mv, "general.alignment");
        const auto ua = static_cast<std::uint64_t>(a);
        if (!is_power_of_two(ua) || ua > kMaxAlignment) {
            throw std::runtime_error("GGUF: invalid general.alignment value " +
                                     std::to_string(ua));
        }
        gguf.alignment_ = ua;
    } else {
        gguf.alignment_ = kDefaultAlignment;
    }

    // Each tensor info has >= 8 (name len) + 4 (n_dims) + 8 (1 dim) + 4 (type) + 8 (offset) = 32 B.
    if (tensor_count > reader.remaining() / 32ULL) {
        throw std::runtime_error("GGUF: tensor_count exceeds remaining file bytes");
    }

    struct RawTensorDesc {
        std::string name;
        std::uint32_t n_dims = 0;
        std::int64_t dims[Tensor::kMaxRank] = {0, 0, 0, 0};
        std::uint32_t ggml_type = 0;
        DType dtype = DType::FP32;
        std::uint64_t rel_offset = 0;
    };

    std::vector<RawTensorDesc> raw_descs;
    raw_descs.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        RawTensorDesc d;
        d.name = reader.read_string("tensor name");
        d.n_dims = reader.read_scalar<std::uint32_t>("tensor n_dims");
        if (d.n_dims == 0 || d.n_dims > Tensor::kMaxRank) {
            throw std::runtime_error("GGUF: invalid n_dims=" + std::to_string(d.n_dims) +
                                     " for tensor '" + d.name + "'");
        }

        // GGUF stores dimensions innermost-first: ne[0], ne[1], ...
        // Reverse into C-order so linear weights land in [out_features, in_features].
        std::uint64_t ne[Tensor::kMaxRank] = {0, 0, 0, 0};
        for (std::uint32_t k = 0; k < d.n_dims; ++k) {
            ne[k] = reader.read_scalar<std::uint64_t>("tensor ne");
            if (ne[k] == 0) {
                throw std::runtime_error("GGUF: zero-sized dimension in tensor '" + d.name + "'");
            }
        }
        for (std::uint32_t k = 0; k < d.n_dims; ++k) {
            d.dims[k] = checked_u64_to_i64(ne[d.n_dims - 1 - k], d.name);
        }

        d.ggml_type = reader.read_scalar<std::uint32_t>("tensor type");
        d.dtype = ggml_type_to_dtype(d.ggml_type, d.name);
        d.rel_offset = reader.read_scalar<std::uint64_t>("tensor offset");
        raw_descs.push_back(std::move(d));
    }

    gguf.tensor_data_offset_ = align_up_u64(reader.pos(), gguf.alignment_);
    const std::uint64_t file_sz = static_cast<std::uint64_t>(gguf.file_.size());
    if (gguf.tensor_data_offset_ > file_sz && tensor_count > 0) {
        throw std::runtime_error("GGUF: tensor data offset exceeds file size");
    }

    gguf.tensors_.reserve(raw_descs.size());
    gguf.tensor_index_.reserve(raw_descs.size());

    for (auto& d : raw_descs) {
        if (d.rel_offset % gguf.alignment_ != 0) {
            SYNAPSE_LOG("[GGUF] Warning: tensor '" << d.name << "' offset "
                        << d.rel_offset << " not aligned to " << gguf.alignment_);
        }
        if (gguf.tensor_index_.find(d.name) != gguf.tensor_index_.end()) {
            throw std::runtime_error("GGUF: duplicate tensor name '" + d.name + "'");
        }

        Tensor view = Tensor::make_contiguous(
            nullptr, d.dtype, d.dims, static_cast<std::uint8_t>(d.n_dims));
        const std::size_t nbytes = view.nbytes();

        if (d.rel_offset > file_sz - gguf.tensor_data_offset_) {
            throw std::runtime_error("GGUF: tensor '" + d.name +
                                     "' offset exceeds file bounds");
        }
        const std::uint64_t abs_off = gguf.tensor_data_offset_ + d.rel_offset;
        if (static_cast<std::uint64_t>(nbytes) > file_sz - abs_off) {
            throw std::runtime_error("GGUF: tensor '" + d.name +
                                     "' data extends past end of file");
        }

        view.data = const_cast<std::uint8_t*>(
            gguf.file_.data() + static_cast<std::size_t>(abs_off));

        GGUFTensorInfo info;
        info.name = std::move(d.name);
        info.ggml_type = d.ggml_type;
        info.relative_offset = d.rel_offset;
        info.nbytes = nbytes;
        info.tensor = view;

        const std::size_t idx = gguf.tensors_.size();
        gguf.tensor_index_.emplace(info.name, idx);
        gguf.tensors_.push_back(std::move(info));
    }

    // Tied embedding alias: reuse token_embd.weight when output.weight is absent.
    // Stored as an index into tensors_ so moves/copies never dangle.
    const auto out_it = gguf.tensor_index_.find("output.weight");
    const auto emb_it = gguf.tensor_index_.find("token_embd.weight");
    if (out_it == gguf.tensor_index_.end() && emb_it != gguf.tensor_index_.end()) {
        gguf.tied_embeddings_ = true;
        gguf.output_alias_index_ = emb_it->second;
    }

    // Extract architecture-prefixed hyperparameters into ModelConfig.
    if (const auto* arch_mv = gguf.find_meta("general.architecture")) {
        if (const auto* s = arch_mv->as_string()) {
            gguf.config_.architecture = *s;
        }
    }
    if (const auto* name_mv = gguf.find_meta("general.name")) {
        if (const auto* s = name_mv->as_string()) {
            gguf.config_.model_name = *s;
        }
    }
    if (!gguf.config_.architecture.empty()) {
        const std::string p = gguf.config_.architecture + ".";
        auto read_opt_i64 = [&](const char* suffix, std::int64_t& dst) {
            if (const auto* mv = gguf.find_meta(p + suffix)) {
                dst = meta_to_nonneg_i64(*mv, p + suffix);
            }
        };
        auto read_opt_f32_positive = [&](const char* suffix, float& dst) {
            if (const auto* mv = gguf.find_meta(p + suffix)) {
                if (auto f = mv->as_f64()) {
                    const float vf = static_cast<float>(*f);
                    if (!std::isfinite(vf) || vf <= 0.0f) {
                        throw std::runtime_error(
                            "GGUF: expected finite positive float for key '" + p + suffix + "'");
                    }
                    dst = vf;
                } else {
                    throw std::runtime_error("GGUF: expected float metadata for key '" +
                                             p + suffix + "'");
                }
            }
        };

        read_opt_i64("context_length", gguf.config_.context_length);
        read_opt_i64("embedding_length", gguf.config_.embedding_length);
        read_opt_i64("block_count", gguf.config_.block_count);
        read_opt_i64("attention.head_count", gguf.config_.head_count);
        read_opt_i64("attention.head_count_kv", gguf.config_.head_count_kv);
        read_opt_i64("feed_forward_length", gguf.config_.feed_forward_length);
        read_opt_i64("vocab_size", gguf.config_.vocab_size);
        read_opt_f32_positive("attention.layer_norm_rms_epsilon", gguf.config_.rms_norm_eps);
        read_opt_f32_positive("rope.freq_base", gguf.config_.rope_freq_base);
        read_opt_i64("rope.dimension_count", gguf.config_.rope_dimension_count);
        read_opt_f32_positive("rope.scaling.factor", gguf.config_.rope_scaling_factor);
        read_opt_i64("rope.scaling.original_context_length",
                     gguf.config_.rope_orig_context_length);
        if (const auto* mv = gguf.find_meta(p + "rope.scaling.type")) {
            if (const auto* s = mv->as_string()) {
                gguf.config_.rope_scaling_type = *s;
            }
        }
    }

    if (gguf.config_.head_count_kv == 0 && gguf.config_.head_count > 0) {
        gguf.config_.head_count_kv = gguf.config_.head_count;
    }
    if (gguf.config_.rope_dimension_count == 0 &&
        gguf.config_.head_count > 0 &&
        gguf.config_.embedding_length > 0 &&
        (gguf.config_.embedding_length % gguf.config_.head_count) == 0) {
        gguf.config_.rope_dimension_count =
            gguf.config_.embedding_length / gguf.config_.head_count;
    }
    if (gguf.config_.vocab_size == 0) {
        if (const auto* tok_mv = gguf.find_meta("tokenizer.ggml.tokens")) {
            if (const auto* arr = tok_mv->as_array()) {
                if (arr->size() >
                    static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
                    throw std::overflow_error("GGUF: tokenizer vocab_size exceeds int64_t");
                }
                gguf.config_.vocab_size = static_cast<std::int64_t>(arr->size());
            }
        }
    }

    SYNAPSE_LOG("[GGUF] Loaded '" << utf8_path << "' v" << gguf.version_
                << " (" << gguf.tensors_.size() << " tensors, "
                << gguf.metadata_.size() << " KV pairs, arch="
                << gguf.config_.architecture << ", mmap=" << (gguf.is_mmap() ? "yes" : "no")
                << ")");
    return gguf;
}

const GGUFMetaValue* GGUFFile::find_meta(std::string_view key) const noexcept {
    const auto it = metadata_.find(key);
    return (it != metadata_.end()) ? &it->second : nullptr;
}

const GGUFTensorInfo* GGUFFile::find_tensor(std::string_view name) const noexcept {
    const auto it = tensor_index_.find(name);
    return (it != tensor_index_.end()) ? &tensors_[it->second] : nullptr;
}

const Tensor& GGUFFile::get_tensor(std::string_view name) const {
    if (const auto* info = find_tensor(name)) {
        return info->tensor;
    }
    if (name == "output.weight" && output_alias_index_.has_value()) {
        return tensors_[*output_alias_index_].tensor;
    }
    throw std::runtime_error("GGUF: tensor not found: '" + std::string(name) + "'");
}

}  // namespace synapse
