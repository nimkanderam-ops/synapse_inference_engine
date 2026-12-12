#include "bench/harness.hpp"

#include "core/aligned_mem.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fstream>
#include <string>
#include <unistd.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace synapse::bench {
namespace {

using Clock = std::chrono::steady_clock;

void init_range(double* a, double* b, double* c, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }
}

void copy_range(const double* a, double* c, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        c[i] = a[i];
    }
}

void scale_range(const double* c, double* b, double scalar, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        b[i] = scalar * c[i];
    }
}

void add_range(const double* a, const double* b, double* c, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        c[i] = a[i] + b[i];
    }
}

void triad_range(double* a, const double* b, const double* c, double scalar,
                 std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        a[i] = b[i] + scalar * c[i];
    }
}

double compute_gb_s(double bytes, double seconds) {
    if (seconds <= 0.0) {
        return 0.0;
    }
    return (bytes / 1e9) / seconds;
}

}  // namespace

StreamResult run_stream_benchmark(std::size_t array_bytes,
                                  int threads,
                                  int warmup,
                                  int iterations) {
    if (array_bytes < sizeof(double)) {
        throw std::invalid_argument("STREAM array_bytes must be at least 8 bytes.");
    }
    if (iterations <= 0) {
        throw std::invalid_argument("STREAM iterations must be positive.");
    }
    if (warmup < 0) {
        warmup = 0;
    }

    if (threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        threads = (hw > 0) ? static_cast<int>(hw) : 1;
    }

    const std::size_t n = array_bytes / sizeof(double);
    const std::size_t actual_bytes = n * sizeof(double);
    if (static_cast<std::size_t>(threads) > n) {
        threads = static_cast<int>(n);
    }

    auto* a = static_cast<double*>(synapse::aligned_alloc_64(actual_bytes));
    auto* b = static_cast<double*>(synapse::aligned_alloc_64(actual_bytes));
    auto* c = static_cast<double*>(synapse::aligned_alloc_64(actual_bytes));

    if (!a || !b || !c) {
        synapse::aligned_free_64(a);
        synapse::aligned_free_64(b);
        synapse::aligned_free_64(c);
        throw std::runtime_error("Failed to allocate 64B-aligned STREAM buffers.");
    }

    enum class OpKind { INIT, COPY, SCALE, ADD, TRIAD, STOP };
    OpKind current_op = OpKind::INIT;
    const double scalar = 3.0;

    std::vector<double> copy_times(iterations, 0.0);
    std::vector<double> scale_times(iterations, 0.0);
    std::vector<double> add_times(iterations, 0.0);
    std::vector<double> triad_times(iterations, 0.0);

    Clock::time_point t_stamp{};
    std::barrier sync_point(threads, [&]() noexcept { t_stamp = Clock::now(); });
    auto worker_fn = [&](int tid) {
        const std::size_t begin = (n * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(threads);
        const std::size_t end = (n * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(threads);

        while (true) {
            sync_point.arrive_and_wait();
            const OpKind op = current_op;
            if (op == OpKind::STOP) {
                break;
            }
            switch (op) {
                case OpKind::INIT:
                    init_range(a, b, c, begin, end);
                    break;
                case OpKind::COPY:
                    copy_range(a, c, begin, end);
                    break;
                case OpKind::SCALE:
                    scale_range(c, b, scalar, begin, end);
                    break;
                case OpKind::ADD:
                    add_range(a, b, c, begin, end);
                    break;
                case OpKind::TRIAD:
                    triad_range(a, b, c, scalar, begin, end);
                    break;
                case OpKind::STOP:
                    break;
            }
            sync_point.arrive_and_wait();
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads - 1));
    for (int t = 1; t < threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }

    const std::size_t main_begin = 0;
    const std::size_t main_end = n / static_cast<std::size_t>(threads);

    auto dispatch = [&](OpKind op) -> double {
        current_op = op;
        sync_point.arrive_and_wait();
        const auto t0 = t_stamp;
        switch (op) {
            case OpKind::INIT:
                init_range(a, b, c, main_begin, main_end);
                break;
            case OpKind::COPY:
                copy_range(a, c, main_begin, main_end);
                break;
            case OpKind::SCALE:
                scale_range(c, b, scalar, main_begin, main_end);
                break;
            case OpKind::ADD:
                add_range(a, b, c, main_begin, main_end);
                break;
            case OpKind::TRIAD:
                triad_range(a, b, c, scalar, main_begin, main_end);
                break;
            case OpKind::STOP:
                break;
        }
        sync_point.arrive_and_wait();
        const auto t1 = t_stamp;
        return std::chrono::duration<double>(t1 - t0).count();
    };

    // Touch and initialize all pages before timing.
    dispatch(OpKind::INIT);

    const int total_runs = warmup + iterations;
    for (int iter = 0; iter < total_runs; ++iter) {
        const double t_copy = dispatch(OpKind::COPY);
        const double t_scale = dispatch(OpKind::SCALE);
        const double t_add = dispatch(OpKind::ADD);
        const double t_triad = dispatch(OpKind::TRIAD);

        if (iter >= warmup) {
            const int idx = iter - warmup;
            copy_times[idx] = t_copy;
            scale_times[idx] = t_scale;
            add_times[idx] = t_add;
            triad_times[idx] = t_triad;
        }
    }

    current_op = OpKind::STOP;
    sync_point.arrive_and_wait();
    for (auto& w : workers) {
        w.join();
    }

    // Prevent dead-code elimination across whole arrays.
    volatile double sink = a[0] + b[n / 2] + c[n - 1];
    (void)sink;

    synapse::aligned_free_64(a);
    synapse::aligned_free_64(b);
    synapse::aligned_free_64(c);

    const double min_copy = *std::min_element(copy_times.begin(), copy_times.end());
    const double min_scale = *std::min_element(scale_times.begin(), scale_times.end());
    const double min_add = *std::min_element(add_times.begin(), add_times.end());
    const double min_triad = *std::min_element(triad_times.begin(), triad_times.end());

    const double bytes_2arr = 2.0 * static_cast<double>(actual_bytes);
    const double bytes_3arr = 3.0 * static_cast<double>(actual_bytes);

    StreamResult res;
    res.copy_gb_s = compute_gb_s(bytes_2arr, min_copy);
    res.scale_gb_s = compute_gb_s(bytes_2arr, min_scale);
    res.add_gb_s = compute_gb_s(bytes_3arr, min_add);
    res.triad_gb_s = compute_gb_s(bytes_3arr, min_triad);
    res.peak_gb_s = std::max({res.copy_gb_s, res.scale_gb_s, res.add_gb_s, res.triad_gb_s});
    res.array_bytes = actual_bytes;
    res.threads = threads;
    res.iterations = iterations;
    return res;
}

ProcessMemoryStats query_process_memory() {
    ProcessMemoryStats stats{};
#if defined(_WIN32)
    HANDLE proc = GetCurrentProcess();
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(proc, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        stats.private_bytes = static_cast<std::size_t>(pmc.PrivateUsage);
        stats.working_set_bytes = static_cast<std::size_t>(pmc.WorkingSetSize);
    }

    // Split working set into private vs shared pages via QueryWorkingSet.
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const std::size_t page_size = static_cast<std::size_t>(si.dwPageSize);
    std::size_t cap = (page_size > 0) ? (stats.working_set_bytes / page_size) + 1024 : 4096;
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::vector<ULONG_PTR> ws_raw(cap + 16, 0);
        if (QueryWorkingSet(proc, ws_raw.data(), static_cast<DWORD>(ws_raw.size() * sizeof(ULONG_PTR)))) {
            const auto* ws = reinterpret_cast<const PSAPI_WORKING_SET_INFORMATION*>(ws_raw.data());
            std::size_t shared_pages = 0;
            for (ULONG_PTR i = 0; i < ws->NumberOfEntries; ++i) {
                if (ws->WorkingSetInfo[i].Shared) {
                    ++shared_pages;
                }
            }
            stats.shared_bytes = shared_pages * page_size;
            break;
        }
        if (GetLastError() == ERROR_BAD_LENGTH) {
            const auto* ws = reinterpret_cast<const PSAPI_WORKING_SET_INFORMATION*>(ws_raw.data());
            cap = static_cast<std::size_t>(ws->NumberOfEntries) + 1024;
        } else {
            break;
        }
    }
#elif defined(__linux__)
    std::ifstream statm("/proc/self/statm");
    std::size_t size_pages = 0;
    std::size_t resident_pages = 0;
    std::size_t shared_pages = 0;
    if (statm >> size_pages >> resident_pages >> shared_pages) {
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (page_size > 0) {
            const std::size_t psz = static_cast<std::size_t>(page_size);
            stats.working_set_bytes = resident_pages * psz;
            stats.shared_bytes = shared_pages * psz;
            stats.private_bytes =
                (resident_pages > shared_pages) ? (resident_pages - shared_pages) * psz : 0;
        }
    }
#endif
    return stats;
}

std::size_t query_total_physical_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<std::size_t>(ms.ullTotalPhys);
    }
    return 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<std::size_t>(pages) * static_cast<std::size_t>(page_size);
    }
    return 0;
#else
    return 0;
#endif
}

std::size_t query_available_physical_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<std::size_t>(ms.ullAvailPhys);
    }
    return 0;
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    std::size_t kb = 0;
    std::string unit;
    while (meminfo >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            return kb * 1024ULL;
        }
    }
    return 0;
#else
    return 0;
#endif
}

void print_stream_report(const StreamResult& res) {
    const double mib = static_cast<double>(res.array_bytes) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[STREAM] Array size: " << mib << " MiB/array (total "
              << (3.0 * mib) << " MiB), threads=" << res.threads
              << ", iterations=" << res.iterations << "\n";
    std::cout << "  Copy : " << std::setw(8) << res.copy_gb_s << " GB/s\n";
    std::cout << "  Scale: " << std::setw(8) << res.scale_gb_s << " GB/s\n";
    std::cout << "  Add  : " << std::setw(8) << res.add_gb_s << " GB/s\n";
    std::cout << "  Triad: " << std::setw(8) << res.triad_gb_s << " GB/s\n";
    std::cout << "  Peak : " << std::setw(8) << res.peak_gb_s << " GB/s\n";
}

}  // namespace synapse::bench
