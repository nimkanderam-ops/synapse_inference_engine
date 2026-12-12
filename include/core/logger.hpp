#pragma once

#include <atomic>
#include <ostream>
#include <sstream>
#include <string>

namespace synapse {

namespace detail {
inline std::atomic<bool> g_verbose{false};
void write_log_line(const std::string& msg);
}  // namespace detail

inline void set_verbose(bool enabled) noexcept {
    detail::g_verbose.store(enabled, std::memory_order_relaxed);
}

inline bool is_verbose() noexcept {
    return detail::g_verbose.load(std::memory_order_relaxed);
}

// Test/diagnostic hook; defaults to std::cerr when stream is nullptr.
void set_log_stream(std::ostream* stream) noexcept;

}  // namespace synapse

// Evaluates `expr` and emits a log line only when --verbose is enabled.
// Never call inside the token generation hot loop.
#define SYNAPSE_LOG(expr)                                      \
    do {                                                       \
        if (::synapse::is_verbose()) {                         \
            std::ostringstream synapse_log_oss_;               \
            synapse_log_oss_ << expr;                          \
            ::synapse::detail::write_log_line(                 \
                synapse_log_oss_.str());                       \
        }                                                      \
    } while (false)
