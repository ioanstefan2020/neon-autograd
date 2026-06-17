#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include <vector>
#include <memory>
#include <functional>

class Tensor;

// graph node representing an operation
struct Node {
    std::string op_name;
    // inputs used in op
    std::vector<std::weak_ptr<Tensor>> inputs;
    // output created (weak to avoid circular refs)
    std::weak_ptr<Tensor> output;
    
    // backprop function
    std::function<void()> backward_fn;

    Node(const std::string& name, 
         const std::vector<std::shared_ptr<Tensor>>& ins, 
         const std::shared_ptr<Tensor>& out,
         std::function<void()> back_fn)
        : op_name(name), backward_fn(back_fn) {
        for (const auto& in : ins) {
            inputs.push_back(in);
        }
        output = out;
    }
};

#endif // AUTOGRAD_H
