#pragma once
#include "nbody_common.h"

// Последовательная реализация на CPU
// Возвращает время работы и заполняет массив позиций
inline float nbody_cpu(const NBodyParams& P, sycl::float3* X_all, sycl::float3* V, float* M)
{
    // Копия текущего кадра
    std::vector<sycl::float3> X_cur(X_all, X_all + P.N);
    
    auto t0 = std::chrono::steady_clock::now();

    std::vector<sycl::float3> X_next(P.N);
    for (int it = 0; it < P.iterations; ++it)
    {
        for (int i = 0; i < P.N; ++i)
        {
            sycl::float3 A(0, 0, 0);
            compute_accel(i, X_cur.data(), A, M, P.N, P.soft_sq, P.G);
            X_next[i] = X_cur[i];
            integrate(X_next[i], V[i], A, P.dt);
        }
        X_cur.swap(X_next);
        std::memcpy(X_all + (it + 1) * P.N, X_cur.data(), P.N * sizeof(sycl::float3));
    }

    auto t1 = std::chrono::steady_clock::now();
    float total_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return total_ms;
}
