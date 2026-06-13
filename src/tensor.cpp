#include "tensor.h"
#include "autograd.h"
#include "neon_math.h"
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#include <set>

Tensor::Tensor(const std::vector<float>& values, const std::vector<size_t>& shape, bool requires_grad)
    : data(values), shape(shape), requires_grad(requires_grad) {
    compute_strides();
    if (requires_grad) {
        grad.resize(data.size(), 0.0f);
    }
}

Tensor::Tensor(std::vector<float>&& values, const std::vector<size_t>& shape, bool requires_grad)
    : data(std::move(values)), shape(shape), requires_grad(requires_grad) {
    compute_strides();
    if (requires_grad) {
        grad.resize(data.size(), 0.0f);
    }
}

std::shared_ptr<Tensor> Tensor::create(const std::vector<float>& values, const std::vector<size_t>& shape, bool requires_grad) {
    return std::make_shared<Tensor>(values, shape, requires_grad);
}

void Tensor::compute_strides() {
    strides.resize(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
}

void Tensor::zero_grad() {
    std::fill(grad.begin(), grad.end(), 0.0f);
}

void Tensor::print(const std::string& name) const {
    if (!name.empty()) {
        std::cout << name << ":\n";
    }
    std::cout << "  shape: [";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i] << (i == shape.size() - 1 ? "" : ", ");
    }
    std::cout << "]\n";
    
    std::cout << "  data:  [";
    for (size_t i = 0; i < std::min(data.size(), size_t(10)); ++i) {
        std::cout << std::fixed << std::setprecision(4) << data[i] << (i == data.size() - 1 ? "" : ", ");
    }
    if (data.size() > 10) std::cout << "...";
    std::cout << "]\n";

    if (requires_grad) {
        std::cout << "  grad:  [";
        for (size_t i = 0; i < std::min(grad.size(), size_t(10)); ++i) {
            std::cout << std::fixed << std::setprecision(4) << grad[i] << (i == grad.size() - 1 ? "" : ", ");
        }
        if (grad.size() > 10) std::cout << "...";
        std::cout << "]\n";
    }
    std::cout << std::endl;
}

// recursive topological sorting for backward pass
void topological_sort(const std::shared_ptr<Tensor>& tensor, 
                      std::vector<std::shared_ptr<Tensor>>& sorted, 
                      std::set<std::shared_ptr<Tensor>>& visited) {
    if (!tensor || visited.count(tensor)) return;
    visited.insert(tensor);
    
    if (tensor->creator) {
        for (const auto& input_weak : tensor->creator->inputs) {
            if (auto input = input_weak.lock()) {
                topological_sort(input, sorted, visited);
            }
        }
    }
    sorted.push_back(tensor);
}

void Tensor::backward() {
    if (!requires_grad) {
        throw std::runtime_error("called backward on tensor that doesn't need grads");
    }

    // 1. sort graph topologically
    std::vector<std::shared_ptr<Tensor>> sorted_tensors;
    std::set<std::shared_ptr<Tensor>> visited;
    topological_sort(shared_from_this(), sorted_tensors, visited);

    // 2. initialize gradients to 1.0 (sum loss)
    std::fill(grad.begin(), grad.end(), 1.0f);

    // 3. execute backward ops in reverse order
    for (auto it = sorted_tensors.rbegin(); it != sorted_tensors.rend(); ++it) {
        auto t = *it;
        if (t->creator && t->creator->backward_fn) {
            t->creator->backward_fn();
        }
    }
}

// add op
std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor>& other) {
    if (shape != other->shape) {
        throw std::runtime_error("add shape mismatch");
    }

    std::vector<float> out_data(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        out_data[i] = data[i] + other->data[i];
    }

    bool req_grad = requires_grad || other->requires_grad;
    auto out = std::make_shared<Tensor>(std::move(out_data), shape, req_grad);

    if (req_grad) {
        auto self_ptr = shared_from_this();
        out->creator = std::make_shared<Node>("Add", 
            std::vector<std::shared_ptr<Tensor>>{self_ptr, other}, 
            out, 
            [self_ptr, other, out]() {
                for (size_t i = 0; i < out->grad.size(); ++i) {
                    if (self_ptr->requires_grad) {
                        self_ptr->grad[i] += out->grad[i];
                    }
                    if (other->requires_grad) {
                        other->grad[i] += out->grad[i];
                    }
                }
            }
        );
    }

    return out;
}

// element-wise multiplication op
std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor>& other) {
    if (shape != other->shape) {
        throw std::runtime_error("mul shape mismatch");
    }

    std::vector<float> out_data(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        out_data[i] = data[i] * other->data[i];
    }

    bool req_grad = requires_grad || other->requires_grad;
    auto out = std::make_shared<Tensor>(std::move(out_data), shape, req_grad);

    if (req_grad) {
        auto self_ptr = shared_from_this();
        out->creator = std::make_shared<Node>("Mul", 
            std::vector<std::shared_ptr<Tensor>>{self_ptr, other}, 
            out, 
            [self_ptr, other, out]() {
                for (size_t i = 0; i < out->grad.size(); ++i) {
                    if (self_ptr->requires_grad) {
                        self_ptr->grad[i] += other->data[i] * out->grad[i];
                    }
                    if (other->requires_grad) {
                        other->grad[i] += self_ptr->data[i] * out->grad[i];
                    }
                }
            }
        );
    }

    return out;
}

// matrix multiplication op
std::shared_ptr<Tensor> Tensor::matmul(const std::shared_ptr<Tensor>& other) {
    if (shape.size() != 2 || other->shape.size() != 2) {
        throw std::runtime_error("matmul only supports 2d");
    }
    if (shape[1] != other->shape[0]) {
        throw std::runtime_error("matmul dimension mismatch");
    }

    size_t M = shape[0];
    size_t K = shape[1];
    size_t N = other->shape[1];

    std::vector<float> out_data(M * N);
    
    // call neon/simd math code
    matmul_neon(data.data(), other->data.data(), out_data.data(), M, N, K);

    bool req_grad = requires_grad || other->requires_grad;
    auto out = std::make_shared<Tensor>(std::move(out_data), std::vector<size_t>{M, N}, req_grad);

    if (req_grad) {
        auto self_ptr = shared_from_this();
        out->creator = std::make_shared<Node>("Matmul", 
            std::vector<std::shared_ptr<Tensor>>{self_ptr, other}, 
            out, 
            [self_ptr, other, out, M, N, K]() {
                // dA = dC * B^T
                if (self_ptr->requires_grad) {
                    std::vector<float> B_T(K * N);
                    for (size_t r = 0; r < K; ++r) {
                        for (size_t c = 0; c < N; ++c) {
                            B_T[c * K + r] = other->data[r * N + c];
                        }
                    }
                    std::vector<float> dA(M * K);
                    matmul_neon(out->grad.data(), B_T.data(), dA.data(), M, K, N);
                    for (size_t i = 0; i < self_ptr->grad.size(); ++i) {
                        self_ptr->grad[i] += dA[i];
                    }
                }

                // dB = A^T * dC
                if (other->requires_grad) {
                    std::vector<float> A_T(K * M);
                    for (size_t r = 0; r < M; ++r) {
                        for (size_t c = 0; c < K; ++c) {
                            A_T[c * M + r] = self_ptr->data[r * K + c];
                        }
                    }
                    std::vector<float> dB(K * N);
                    matmul_neon(A_T.data(), out->grad.data(), dB.data(), K, N, M);
                    for (size_t i = 0; i < other->grad.size(); ++i) {
                        other->grad[i] += dB[i];
                    }
                }
            }
        );
    }

    return out;
}

// relu op
std::shared_ptr<Tensor> Tensor::relu() {
    std::vector<float> out_data(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        out_data[i] = std::max(0.0f, data[i]);
    }

    auto out = std::make_shared<Tensor>(std::move(out_data), shape, requires_grad);

    if (requires_grad) {
        auto self_ptr = shared_from_this();
        out->creator = std::make_shared<Node>("ReLU", 
            std::vector<std::shared_ptr<Tensor>>{self_ptr}, 
            out, 
            [self_ptr, out]() {
                for (size_t i = 0; i < out->grad.size(); ++i) {
                    if (self_ptr->requires_grad) {
                        self_ptr->grad[i] += (self_ptr->data[i] > 0.0f) ? out->grad[i] : 0.0f;
                    }
                }
            }
        );
    }

    return out;
}
