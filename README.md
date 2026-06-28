# neon autograd cpp

small autograd tensor library in c++17.
has backward pass (automatic differentiation) and arm neon simd acceleration.

## features
* custom tensor class (shape, strides, data)
* autograd engine with topological sort
* matrix multiply optimized with arm neon intrinsics
* generic fallback for x86 systems (checks at compile time)

## build and run
```bash
cmake -B build -S .
cmake --build build
./build/autograd_test
```

todo:
* add sub, div, transpose ops
* test performance on real raspberry pi
* build a simple linear layer and train it
