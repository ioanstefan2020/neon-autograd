#include "neon_math.h"
#include <iostream>

#if HAS_ARM_NEON
#include <arm_neon.h>
#endif

// standard cache friendly matmul (ikj loop)
void matmul_generic(const float* A, const float* B, float* C, size_t M, size_t N, size_t K) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C[i * N + j] = 0.0f;
        }
        for (size_t k = 0; k < K; ++k) {
            float a_val = A[i * K + k];
            for (size_t j = 0; j < N; ++j) {
                C[i * N + j] += a_val * B[k * N + j];
            }
        }
    }
}

// neon optimized version
void matmul_neon(const float* A, const float* B, float* C, size_t M, size_t N, size_t K) {
#if HAS_ARM_NEON
    // parallelize loop over j by 4 elements using 128-bit vector regs
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C[i * N + j] = 0.0f;
        }
        
        for (size_t k = 0; k < K; ++k) {
            // broadcast a_ik into 4 lanes
            float32x4_t a_ik = vdupq_n_f32(A[i * K + k]);
            
            size_t j = 0;
            // loop unrolling by 4
            for (; j + 3 < N; j += 4) {
                float32x4_t b_kj = vld1q_f32(&B[k * N + j]);
                float32x4_t c_ij = vld1q_f32(&C[i * N + j]);
                
                // multiply accumulate: C += A * B
                c_ij = vmlaq_f32(c_ij, a_ik, b_kj);
                
                vst1q_f32(&C[i * N + j], c_ij);
            }
            
            // clean up loop for remaining cols
            for (; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
#else
    // fallback if compiled on x86 laptop
    static bool warned = false;
    if (!warned) {
        std::cout << "warning: no neon, using fallback loops" << std::endl;
        warned = true;
    }
    matmul_generic(A, B, C, M, N, K);
#endif
}
