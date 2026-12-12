#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Baseline scalar raw-pointer kernel stub (expanded in M3/M4).
float synapse_vec_dot_f32_scalar(const float* a, const float* b, int64_t n);

#if defined(__x86_64__) || defined(_M_X64)
float synapse_vec_dot_f32_avx2(const float* a, const float* b, int64_t n);
float synapse_vec_dot_f32_avx512(const float* a, const float* b, int64_t n);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
float synapse_vec_dot_f32_neon(const float* a, const float* b, int64_t n);
#endif

#ifdef __cplusplus
}
#endif
