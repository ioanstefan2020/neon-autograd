#ifndef TENSOR_H
#define TENSOR_H

#include <vector>
#include <memory>
#include <string>
#include <iostream>

struct Node;

class Tensor : public std::enable_shared_from_this<Tensor> {
public:
    std::vector<float> data;
    std::vector<float> grad;
    std::vector<size_t> shape;
    std::vector<size_t> strides;
    bool requires_grad;
    
    std::shared_ptr<Node> creator;

    Tensor(const std::vector<float>& values, const std::vector<size_t>& shape, bool requires_grad = false);
    Tensor(std::vector<float>&& values, const std::vector<size_t>& shape, bool requires_grad = false);
    
    static std::shared_ptr<Tensor> create(const std::vector<float>& values, const std::vector<size_t>& shape, bool requires_grad = false);

    void zero_grad();
    void backward();
    void print(const std::string& name = "") const;

    std::shared_ptr<Tensor> add(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> mul(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> matmul(const std::shared_ptr<Tensor>& other);
    std::shared_ptr<Tensor> relu();

private:
    void compute_strides();
};

#endif // TENSOR_H
