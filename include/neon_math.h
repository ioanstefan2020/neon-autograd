#ifndef NEON_MATH_H
#define NEON_MATH_H

#include <cstddef>

// normal 3-loop matrix multiply
void matmul_generic(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);

// simd matrix multiply using arm neon instructions
void matmul_neon(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);

#endif // NEON_MATH_H
