#include "compute/kernels.hpp"
#include "core/tensor.hpp"

#include <cmath>
#include <iostream>

namespace {

bool check_near(float actual, float expected, float eps, const char* name) {
    if (std::fabs(actual - expected) > eps) {
        std::cerr << "[FAIL] " << name << ": expected " << expected
                  << ", got " << actual << "\n";
        return false;
    }
    return true;
}

bool test_scalar_kernel_stub() {
    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[4] = {2.0f, -1.0f, 0.5f, 3.0f};
    const float dot = synapse_vec_dot_f32_scalar(a, b, 4);
    return check_near(dot, 13.5f, 1e-6f, "scalar_kernel_stub");
}

bool test_existing_tensor_smoke() {
    const Tensor x({1, 2}, {1.5f, -2.0f});
    const Tensor w({2, 1}, {2.0f, 0.5f});
    const Tensor y = x.matmul(w);
    const auto& data = y.getdata();
    if (data.size() != 1) {
        std::cerr << "[FAIL] existing_tensor_smoke: unexpected output size\n";
        return false;
    }
    return check_near(data[0], 2.0f, 1e-6f, "existing_tensor_smoke");
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_scalar_kernel_stub();
    ok &= test_existing_tensor_smoke();

    if (!ok) {
        return 1;
    }
    std::cout << "[PASS] synapse_tests baseline checks passed.\n";
    return 0;
}
