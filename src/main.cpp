#include <cstdlib>
#include <iostream>
#include <string_view>

#include "app/CLIApp.hpp"
#include "bench/harness.hpp"
#include "core/logger.hpp"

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
        else if (arg == "--stream-mb" && (i + 1) < argc)
        {
            const long val = std::atol(argv[++i]);
            if (val > 0)
            {
                stream_mb = static_cast<std::size_t>(val);
            }
        }
        else if (arg == "--threads" && (i + 1) < argc)
        {
            threads = std::atoi(argv[++i]);
        }
    }

    SYNAPSE_LOG("[SYSTEM] Synapse Engine initialized.");

    if (run_stream)
    {
        try
        {
            const auto res = synapse::bench::run_stream_benchmark(
                stream_mb * 1024ULL * 1024ULL, threads, 1, 5);
            synapse::bench::print_stream_report(res);
            const auto mem = synapse::bench::query_process_memory();
            const std::size_t total_ram_mb =
                synapse::bench::query_total_physical_memory() / (1024ULL * 1024ULL);
            const std::size_t avail_ram_mb =
                synapse::bench::query_available_physical_memory() / (1024ULL * 1024ULL);
            std::cout << "[MEMORY] Host RAM: " << avail_ram_mb << " MiB avail / "
                      << total_ram_mb << " MiB total | Process RSS: "
                      << (mem.working_set_bytes / (1024ULL * 1024ULL)) << " MiB (private "
                      << (mem.private_bytes / (1024ULL * 1024ULL)) << " MiB, shared "
                      << (mem.shared_bytes / (1024ULL * 1024ULL)) << " MiB)\n";
            return 0;
        }
        catch (const std::exception& e)
        {
            std::cerr << "[ERROR] STREAM benchmark failed: " << e.what() << "\n";
            return 1;
        }
    }

    CLIApp app;
    app.run();
    return 0;
}
