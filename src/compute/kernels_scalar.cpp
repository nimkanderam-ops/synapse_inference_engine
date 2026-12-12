#include "compute/kernels.hpp"

extern "C" float synapse_vec_dot_f32_scalar(const float* a, const float* b, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
