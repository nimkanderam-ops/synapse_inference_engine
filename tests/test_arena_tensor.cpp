#include "core/arena.hpp"
#include "core/dtype.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

template <typename Ex, typename Fn>
bool expect_throw(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        std::cerr << "[FAIL] " << label << ": threw unexpected exception type\n";
        return false;
    }
    std::cerr << "[FAIL] " << label << ": expected exception was not thrown\n";
    return false;
}

bool test_dtype_and_blocks() {
    using namespace synapse;

    if (dtype_block_size(DType::FP32) != 1 || dtype_block_bytes(DType::FP32) != 4 ||
        dtype_is_quantized(DType::FP32)) {
        std::cerr << "[FAIL] dtype_blocks: FP32 metadata mismatch\n";
        return false;
    }
    if (dtype_row_bytes(DType::Q4_0, 64) != 36 ||
        dtype_row_bytes(DType::Q8_0, 64) != 68 ||
        dtype_row_bytes(DType::Q4_K, 512) != 288 ||
        dtype_row_bytes(DType::Q5_K, 256) != 176 ||
        dtype_row_bytes(DType::Q6_K, 256) != 210 ||
        dtype_row_bytes(DType::Q8_K, 256) != 292 ||
        dtype_row_bytes(DType::BF16, 17) != 34 ||
        dtype_row_bytes(DType::FP16, 0) != 0) {
        std::cerr << "[FAIL] dtype_blocks: row byte calculation mismatch\n";
        return false;
    }

    if (!expect_throw<std::invalid_argument>(
            [] { (void)dtype_row_bytes(DType::Q4_0, 31); }, "Q4_0 unaligned ncols") ||
        !expect_throw<std::invalid_argument>(
            [] { (void)dtype_row_bytes(DType::Q6_K, 128); }, "Q6_K unaligned ncols") ||
        !expect_throw<std::invalid_argument>(
            [] { (void)dtype_row_bytes(DType::FP32, -4); }, "negative ncols") ||
        !expect_throw<std::overflow_error>(
            [] {
                (void)dtype_row_bytes(DType::FP32, std::numeric_limits<std::int64_t>::max());
            },
            "dtype_row_bytes overflow")) {
        return false;
    }
    return true;
}

bool test_memory_arena() {
    using namespace synapse;

    MemoryArena arena(128, 256);
    if (arena.persistent_capacity() != 128 || arena.scratch_capacity() != 256 ||
        arena.total_capacity() != 384) {
        std::cerr << "[FAIL] memory_arena: unexpected capacities\n";
        return false;
    }

    void* p1 = arena.alloc_persistent(10);
    void* p2 = arena.alloc_persistent(10);
    if (!p1 || !p2 || !is_aligned_64(p1) || !is_aligned_64(p2) || p1 == p2) {
        std::cerr << "[FAIL] memory_arena: persistent alignment/offset failure\n";
        return false;
    }
    if (arena.persistent_used() != 74) {  // 10 + 54 pad + 10
        std::cerr << "[FAIL] memory_arena: unexpected persistent_used="
                  << arena.persistent_used() << "\n";
        return false;
    }
    if (arena.alloc_persistent(0) != nullptr || arena.alloc_scratch(0) != nullptr) {
        std::cerr << "[FAIL] memory_arena: 0-byte alloc must return nullptr\n";
        return false;
    }

    if (!expect_throw<std::runtime_error>(
            [&] { (void)arena.alloc_persistent(64); }, "persistent exhaustion")) {
        return false;
    }

    void* s1 = arena.alloc_scratch(32);
    if (!s1 || !is_aligned_64(s1)) {
        std::cerr << "[FAIL] memory_arena: scratch s1 alignment failure\n";
        return false;
    }
    const std::size_t mark = arena.checkpoint();
    auto* arr = arena.alloc_scratch_array<float>(16);
    if (!arr || !is_aligned_64(arr) || arena.scratch_high_water() != 128) {
        std::cerr << "[FAIL] memory_arena: scratch high_water mismatch\n";
        return false;
    }
    arr[0] = 3.5f;
    arena.restore(mark);
    if (arena.scratch_used() != mark || arena.scratch_high_water() != 128) {
        std::cerr << "[FAIL] memory_arena: restore failed\n";
        return false;
    }
    if (!expect_throw<std::invalid_argument>(
            [&] { arena.restore(mark + 1); }, "restore past current offset")) {
        return false;
    }

    arena.reset_step();
    if (arena.scratch_used() != 0 || arena.persistent_used() != 74) {
        std::cerr << "[FAIL] memory_arena: reset_step must not affect persistent region\n";
        return false;
    }
    if (!expect_throw<std::runtime_error>(
            [&] { (void)arena.alloc_scratch(257); }, "scratch exhaustion") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)arena.alloc_scratch(8, 3); }, "non-power-of-two align") ||
        !expect_throw<std::overflow_error>(
            [&] { (void)arena.alloc_scratch_array<double>(std::numeric_limits<std::size_t>::max()); },
            "scratch array overflow")) {
        return false;
    }

    MemoryArena moved(std::move(arena));
    if (moved.persistent_used() != 74 || arena.total_capacity() != 0 ||
        !expect_throw<std::runtime_error>(
            [&] { (void)arena.alloc_scratch(16); }, "alloc on moved-from arena")) {
        std::cerr << "[FAIL] memory_arena: move semantics mismatch\n";
        return false;
    }
    return true;
}

bool test_tensor_views() {
    using namespace synapse;

    std::vector<float> buf(24, 0.0f);
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<float>(i);
    }

    Tensor t = Tensor::make_contiguous(buf.data(), DType::FP32, {2, 3, 4});
    if (t.rank != 3 || t.numel() != 24 || t.nbytes() != 96 || t.row_bytes() != 16 ||
        !t.is_contiguous() || !t.has_unit_inner_stride()) {
        std::cerr << "[FAIL] tensor_views: contiguous 3D metadata mismatch\n";
        return false;
    }

    Tensor flat = t.view({6, 4});
    if (flat.rank != 2 || flat.shape[0] != 6 || flat.shape[1] != 4 || flat.data != buf.data()) {
        std::cerr << "[FAIL] tensor_views: view reshape mismatch\n";
        return false;
    }

    Tensor r = flat.row(2);
    if (r.rank != 1 || r.shape[0] != 4 || r.data_as<float>()[0] != 8.0f ||
        r.data_as<float>()[3] != 11.0f) {
        std::cerr << "[FAIL] tensor_views: row(2) mismatch\n";
        return false;
    }

    Tensor sl = flat.slice(0, 1, 3).slice(1, 2, 2);
    if (sl.is_contiguous() || !sl.has_unit_inner_stride() ||
        sl.data_as<float>()[0] != 6.0f ||
        sl.byte_offset({2, 1}) != (2 * 4 + 1) * sizeof(float)) {
        std::cerr << "[FAIL] tensor_views: slice strided view mismatch\n";
        return false;
    }

    // Quantized [out_features, in_features] layout checks.
    std::vector<std::uint8_t> qbuf(4 * sizeof(BlockQ4_0) * 2, 0);
    Tensor qw = Tensor::make_contiguous(qbuf.data(), DType::Q4_0, {4, 64});
    if (qw.row_bytes() != 36 || qw.nbytes() != 144) {
        std::cerr << "[FAIL] tensor_views: Q4_0 metadata mismatch\n";
        return false;
    }
    Tensor qr = qw.row(3);
    const auto delta = static_cast<const std::uint8_t*>(qr.data) - qbuf.data();
    if (qr.rank != 1 || qr.shape[0] != 64 || delta != 108) {
        std::cerr << "[FAIL] tensor_views: Q4_0 row(3) offset mismatch\n";
        return false;
    }
    Tensor qsl = qw.slice(1, 32, 32);
    if (qsl.is_contiguous() || qsl.shape[1] != 32 ||
        static_cast<const std::uint8_t*>(qsl.data) - qbuf.data() != 18) {
        std::cerr << "[FAIL] tensor_views: Q4_0 block-aligned slice mismatch\n";
        return false;
    }

    // Invalid / boundary error checks.
    if (!expect_throw<std::invalid_argument>(
            [&] { (void)sl.view({6}); }, "view on non-contiguous tensor") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)flat.view({5, 5}); }, "view numel mismatch") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)Tensor::make_contiguous(buf.data(), DType::FP32, {-1, 4}); },
            "negative tensor dim") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)Tensor::make_contiguous(buf.data(), DType::Q4_0, {2, 33}); },
            "unaligned quantized inner dim") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)qw.slice(1, 16, 32); }, "unaligned quantized slice start") ||
        !expect_throw<std::invalid_argument>(
            [&] { (void)qr.row(0); }, "scalar row on 1D quantized tensor") ||
        !expect_throw<std::out_of_range>(
            [&] { (void)flat.row(6); }, "row out of bounds") ||
        !expect_throw<std::out_of_range>(
            [&] { (void)flat.slice(0, 4, 3); }, "slice out of bounds") ||
        !expect_throw<std::overflow_error>(
            [&] {
                (void)Tensor::make_contiguous(
                    nullptr, DType::FP32, {1000000000LL, 1000000000LL, 10LL});
            },
            "tensor numel overflow")) {
        return false;
    }

    const std::int64_t bad_dims[2] = {2, 4};
    const std::int64_t bad_strides[2] = {1, 2};
    if (!expect_throw<std::invalid_argument>(
            [&] { (void)Tensor::make_strided(buf.data(), DType::FP32, bad_dims, bad_strides, 2); },
            "non-unit inner stride")) {
        return false;
    }

    return true;
}

}  // namespace

bool run_arena_tensor_tests() {
    bool ok = true;
    ok &= test_dtype_and_blocks();
    ok &= test_memory_arena();
    ok &= test_tensor_views();
    return ok;
}
