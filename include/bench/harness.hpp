#pragma once

#include <cstddef>

namespace synapse::bench {

struct StreamResult {
    double copy_gb_s = 0.0;
    double scale_gb_s = 0.0;
    double add_gb_s = 0.0;
    double triad_gb_s = 0.0;
    double peak_gb_s = 0.0;
    std::size_t array_bytes = 0;
    int threads = 1;
    int iterations = 0;
};

struct ProcessMemoryStats {
    std::size_t private_bytes = 0;
    std::size_t shared_bytes = 0;
    std::size_t working_set_bytes = 0;
};

// Runs McCalpin STREAM-style Copy, Scale, Add, and Triad benchmarks on
// 64-byte aligned buffers of `array_bytes` each (3 arrays total).
// If `threads <= 0`, uses hardware concurrency (at least 1).
StreamResult run_stream_benchmark(
    std::size_t array_bytes = 256ULL * 1024ULL * 1024ULL,
    int threads = 0,
    int warmup = 1,
    int iterations = 5);

ProcessMemoryStats query_process_memory();
std::size_t query_total_physical_memory();
std::size_t query_available_physical_memory();

void print_stream_report(const StreamResult& res);

}  // namespace synapse::bench
