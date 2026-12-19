#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

#include "bench/harness.hpp"
#include "core/logger.hpp"

namespace {

constexpr std::size_t kMiB = 1024ULL * 1024ULL;

bool parse_size_arg(const char* text, std::size_t& out) {
    if (text == nullptr || text[0] == '\0' || text[0] == '-' || text[0] == '+') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        return false;
    }
    if (val > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }
    out = static_cast<std::size_t>(val);
    return true;
}

bool parse_nonneg_int_arg(const char* text, int& out) {
    if (text == nullptr || text[0] == '\0' || text[0] == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || val < 0 ||
        val > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

}  // namespace

int main(int argc, char* argv[])
{
    bool run_stream = false;
    std::size_t stream_mb = 256;
    int threads = 0;

    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--verbose")
        {
            synapse::set_verbose(true);
        }
        else if (arg == "--stream")
        {
            run_stream = true;
        }
        else if (arg == "--stream-mb")
        {
            if ((i + 1) >= argc)
            {
                std::cerr << "[ERROR] --stream-mb requires a positive integer value.\n";
                return 1;
            }
            std::size_t parsed_mb = 0;
            if (!parse_size_arg(argv[++i], parsed_mb) || parsed_mb == 0 ||
                parsed_mb > std::numeric_limits<std::size_t>::max() / kMiB)
            {
                std::cerr << "[ERROR] Invalid --stream-mb value: " << argv[i] << "\n";
                return 1;
            }
            stream_mb = parsed_mb;
        }
        else if (arg == "--threads")
        {
            if ((i + 1) >= argc)
            {
                std::cerr << "[ERROR] --threads requires a non-negative integer value.\n";
                return 1;
            }
            int parsed_threads = 0;
            if (!parse_nonneg_int_arg(argv[++i], parsed_threads))
            {
                std::cerr << "[ERROR] Invalid --threads value: " << argv[i] << "\n";
                return 1;
            }
            threads = parsed_threads;
        }
    }

    SYNAPSE_LOG("[SYSTEM] Synapse Engine initialized.");

    if (run_stream)
    {
        try
        {
            const auto res = synapse::bench::run_stream_benchmark(
                stream_mb * kMiB, threads, 1, 5);
            synapse::bench::print_stream_report(res);
            const auto mem = synapse::bench::query_process_memory();
            const std::size_t total_ram_mb =
                synapse::bench::query_total_physical_memory() / kMiB;
            const std::size_t avail_ram_mb =
                synapse::bench::query_available_physical_memory() / kMiB;
            std::cout << "[MEMORY] Host RAM: " << avail_ram_mb << " MiB avail / "
                      << total_ram_mb << " MiB total | Process RSS: "
                      << (mem.working_set_bytes / kMiB) << " MiB (private "
                      << (mem.private_bytes / kMiB) << " MiB, shared "
                      << (mem.shared_bytes / kMiB) << " MiB)\n";
            return 0;
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] STREAM benchmark failed: " << e.what() << "\n";
            return 1;
        }
    }

    std::cout << "Project Synapse (M1 core in progress). "
              << "Use --stream [--stream-mb N] [--threads N] [--verbose].\n";
    return 0;
}
