#include "compute/kernels.hpp"

namespace {
static float dot_f32_impl(const float* a, const float* b, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
}  // namespace

extern "C" float synapse_vec_dot_f32_avx512(const float* a, const float* b, int64_t n) {
    return dot_f32_impl(a, b, n);
}
