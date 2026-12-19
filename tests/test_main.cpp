#include "bench/harness.hpp"
#include "compute/kernels.hpp"
#include "core/aligned_mem.hpp"
#include "core/logger.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

bool run_arena_tensor_tests();
bool run_gguf_loader_tests();
bool run_model_state_tests();
bool run_ops_parity_tests();
bool verify_tier1_fixture(const std::string& gguf_path, const std::string& synref_path);

namespace {

bool check_near(float actual, float expected, float eps, const char* name) {
    if (std::fabs(actual - expected) > eps) {
        std::cerr << "[FAIL] " << name << ": expected " << expected
                  << ", got " << actual << "\n";
        return false;
    }
    return true;
}

bool test_scalar_kernel_stub() {
    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[4] = {2.0f, -1.0f, 0.5f, 3.0f};
    const float dot = synapse_vec_dot_f32_scalar(a, b, 4);
    return check_near(dot, 13.5f, 1e-6f, "scalar_kernel_stub");
}

bool test_aligned_allocator() {
    if (synapse::aligned_alloc_64(0) != nullptr) {
        std::cerr << "[FAIL] aligned_allocator: size 0 must return nullptr\n";
        return false;
    }
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    if (synapse::aligned_alloc_64(max_sz) != nullptr ||
        synapse::aligned_alloc_64(max_sz - 10) != nullptr) {
        std::cerr << "[FAIL] aligned_allocator: overflowing size must return nullptr\n";
        return false;
    }
    synapse::aligned_free_64(nullptr);

    const std::size_t sizes[] = {1, 17, 64, 65, 4096, 1024 * 1024};
    for (std::size_t sz : sizes) {
        void* ptr = synapse::aligned_alloc_64(sz);
        if (ptr == nullptr) {
            std::cerr << "[FAIL] aligned_allocator: allocation failed for " << sz << " bytes\n";
            return false;
        }
        if (!synapse::is_aligned_64(ptr)) {
            std::cerr << "[FAIL] aligned_allocator: pointer not 64-byte aligned for "
                      << sz << " bytes\n";
            synapse::aligned_free_64(ptr);
            return false;
        }
        std::memset(ptr, 0xA5, sz);
        const auto* bytes = static_cast<const std::uint8_t*>(ptr);
        if (bytes[0] != 0xA5 || bytes[sz - 1] != 0xA5) {
            std::cerr << "[FAIL] aligned_allocator: memory write/read mismatch\n";
            synapse::aligned_free_64(ptr);
            return false;
        }
        synapse::aligned_free_64(ptr);
    }
    return true;
}

bool test_logging_gate() {
    std::ostringstream oss;
    synapse::set_log_stream(&oss);
    synapse::set_verbose(false);

    if (synapse::is_verbose()) {
        std::cerr << "[FAIL] logging_gate: expected verbose=false\n";
        synapse::set_log_stream(nullptr);
        return false;
    }

    int eval_count = 0;
    auto side_effect = [&]() -> const char* {
        ++eval_count;
        return "secret";
    };

    SYNAPSE_LOG("hidden " << side_effect());
    if (eval_count != 0 || !oss.str().empty()) {
        std::cerr << "[FAIL] logging_gate: logged or evaluated expression while verbose=false\n";
        synapse::set_log_stream(nullptr);
        return false;
    }

    synapse::set_verbose(true);
    SYNAPSE_LOG("visible " << side_effect() << " " << 42);
    synapse::set_verbose(false);
    synapse::set_log_stream(nullptr);

    if (eval_count != 1 || oss.str() != "visible secret 42\n") {
        std::cerr << "[FAIL] logging_gate: unexpected output '" << oss.str() << "'\n";
        return false;
    }
    return true;
}

bool test_stream_and_memory_harness() {
    const std::size_t total_ram = synapse::bench::query_total_physical_memory();
    if (total_ram == 0) {
        std::cerr << "[FAIL] stream_harness: total physical memory returned 0\n";
        return false;
    }

    const auto mem = synapse::bench::query_process_memory();
    if (mem.working_set_bytes == 0 && mem.private_bytes == 0) {
        std::cerr << "[FAIL] stream_harness: process memory stats returned 0\n";
        return false;
    }

    const auto res = synapse::bench::run_stream_benchmark(1024ULL * 1024ULL, 2, 0, 2);
    if (res.copy_gb_s <= 0.0 || res.scale_gb_s <= 0.0 ||
        res.add_gb_s <= 0.0 || res.triad_gb_s <= 0.0 ||
        res.peak_gb_s <= 0.0 || res.threads != 2) {
        std::cerr << "[FAIL] stream_harness: invalid STREAM bandwidth result\n";
        return false;
    }

    // Invalid parameter edge cases must throw cleanly without leaking.
    auto expect_invalid_arg = [](auto fn, const char* label) {
        try {
            fn();
            std::cerr << "[FAIL] stream_harness: expected invalid_argument for " << label << "\n";
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    if (!expect_invalid_arg([] { (void)synapse::bench::run_stream_benchmark(0, 1, 0, 1); }, "array_bytes=0") ||
        !expect_invalid_arg([] { (void)synapse::bench::run_stream_benchmark(7, 1, 0, 1); }, "array_bytes=7") ||
        !expect_invalid_arg([] { (void)synapse::bench::run_stream_benchmark(64, 1, 0, 0); }, "iterations=0") ||
        !expect_invalid_arg([] { (void)synapse::bench::run_stream_benchmark(64, 1, 0, -1); }, "iterations=-1")) {
        return false;
    }

    // More threads than elements clamps safely; negative warmup clamps to 0.
    const auto clamped = synapse::bench::run_stream_benchmark(sizeof(double), 4, -5, 1);
    if (clamped.threads != 1 || clamped.array_bytes != sizeof(double)) {
        std::cerr << "[FAIL] stream_harness: failed to clamp threads to n\n";
        return false;
    }

    // Non-divisible element count exercises remainder chunk partitioning.
    const auto uneven = synapse::bench::run_stream_benchmark(10 * sizeof(double), 3, 0, 1);
    if (uneven.threads != 3 || uneven.array_bytes != 10 * sizeof(double)) {
        std::cerr << "[FAIL] stream_harness: uneven chunk partitioning failed\n";
        return false;
    }

    return true;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 4 && std::string_view(argv[1]) == "--parity") {
        try {
            if (!verify_tier1_fixture(argv[2], argv[3])) {
                return 1;
            }
            std::cout << "[PASS] Tier 1 PyTorch fixture parity passed.\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "[FAIL] Tier 1 parity exception: " << e.what() << "\n";
            return 1;
        }
    }

    bool ok = true;
    ok &= test_scalar_kernel_stub();
    ok &= test_aligned_allocator();
    ok &= test_logging_gate();
    ok &= test_stream_and_memory_harness();
    ok &= run_arena_tensor_tests();
    ok &= run_gguf_loader_tests();
    ok &= run_model_state_tests();
    ok &= run_ops_parity_tests();

    if (!ok) {
        return 1;
    }
    std::cout << "[PASS] synapse_tests baseline checks passed.\n";
    return 0;
}
