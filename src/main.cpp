#include <string_view>

#include "app/CLIApp.hpp"
#include "core/logger.hpp"

int main(int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i)
    {
        if (std::string_view(argv[i]) == "--verbose")
        {
            synapse::set_verbose(true);
        }
    }

    SYNAPSE_LOG("[SYSTEM] Synapse Engine initialized.");

    CLIApp app;
    app.run();
    return 0; 
}