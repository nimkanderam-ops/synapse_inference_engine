#include "core/logger.hpp"

#include <iostream>
#include <mutex>

namespace synapse {
namespace {
std::mutex& log_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::ostream*& log_stream_ptr() {
    static std::ostream* stream = &std::cerr;
    return stream;
}
}  // namespace

void set_log_stream(std::ostream* stream) noexcept {
    std::lock_guard<std::mutex> lock(log_mutex());
    log_stream_ptr() = (stream != nullptr) ? stream : &std::cerr;
}

namespace detail {
void write_log_line(const std::string& msg) {
    std::lock_guard<std::mutex> lock(log_mutex());
    (*log_stream_ptr()) << msg << '\n';
}
}  // namespace detail

}  // namespace synapse
