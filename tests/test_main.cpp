#include "tensor.h"
#include "neon_math.h"
#include <iostream>
#include <chrono>
#include <random>
#include <cmath>
#include <cassert>

// check if backward gradients are correct
void run_autograd_test() {
    std::cout << "--- Test 1: Autograd Forward & Backward Passes ---" << std::endl;
    
    auto a = Tensor::create({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, true);
    auto w = Tensor::create({0.5f, -0.5f, 1.0f, 0.0f}, {2, 2}, true);
    auto b = Tensor::create({0.1f, 0.2f, 0.3f, 0.4f}, {2, 2}, true);

    // forward y = relu(a*w + b)
    auto aw = a->matmul(w);
    auto aw_b = aw->add(b);
    auto y = aw_b->relu();

    std::cout << "forward out:" << std::endl;
    a->print("a");
    w->print("w");
    b->print("b");
    aw->print("aw");
    y->print("y");

    // run backprop
    y->backward();

    std::cout << "grads:" << std::endl;
    a->print("a.grad");
    w->print("w.grad");
    b->print("b.grad");

    // verify values
    assert(std::abs(y->data[0] - 2.6f) < 1e-4);
    assert(std::abs(y->data[1] - 0.0f) < 1e-4);
    assert(std::abs(y->data[2] - 5.8f) < 1e-4);
    assert(std::abs(y->data[3] - 0.0f) < 1e-4);
    
    assert(std::abs(b->grad[0] - 1.0f) < 1e-4);
    assert(std::abs(b->grad[1] - 0.0f) < 1e-4);
    assert(std::abs(b->grad[2] - 1.0f) < 1e-4);
    assert(std::abs(b->grad[3] - 0.0f) < 1e-4);

    std::cout << "[ok] autograd works" << std::endl;
}

// compare normal loop and neon multiplication
void run_performance_test() {
    std::cout << "--- Test 2: SIMD Performance & Verification ---" << std::endl;
    
    const size_t M = 128;
    const size_t K = 256;
    const size_t N = 128;
    
    std::cout << "matmul size: " << M << "x" << K << " * " << K << "x" << N << std::endl;

    std::vector<float> A(M * K);
    std::vector<float> B(K * N);
    std::vector<float> C_generic(M * N, 0.0f);
    std::vector<float> C_neon(M * N, 0.0f);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (auto& val : A) val = dis(gen);
    for (auto& val : B) val = dis(gen);

    // warm up
    matmul_generic(A.data(), B.data(), C_generic.data(), M, N, K);

    // time generic loop
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        matmul_generic(A.data(), B.data(), C_generic.data(), M, N, K);
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration_generic = end - start;

    // time neon simd
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        matmul_neon(A.data(), B.data(), C_neon.data(), M, N, K);
    }
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration_neon = end - start;

    std::cout << "generic loop time (100 runs): " << duration_generic.count() << " ms" << std::endl;
    std::cout << "neon simd time (100 runs): " << duration_neon.count() << " ms" << std::endl;
    if (duration_neon.count() > 0) {
        std::cout << "speedup: " << (duration_generic.count() / duration_neon.count()) << "x" << std::endl;
    }

    // verify errors are small
    float max_error = 0.0f;
    for (size_t i = 0; i < M * N; ++i) {
        float err = std::abs(C_generic[i] - C_neon[i]);
        if (err > max_error) max_error = err;
    }
    std::cout << "max error: " << max_error << std::endl;
    assert(max_error < 1e-4);

    std::cout << "[ok] generic and neon results match" << std::endl;
}

int main() {
    std::cout << "================ NEON AUTOGRAD FRAMEWORK TESTS ================" << std::endl;
    try {
        run_autograd_test();
        run_performance_test();
        std::cout << "all tests pass successfully!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "test failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
