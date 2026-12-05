#pragma once
#include "nbody_common.h"

// Последовательная симуляция. Возвращает позиции после всех итераций.
inline float nbody_cpu(const NBodyParams& P, sycl::float3* X_all, sycl::float3* V, float* M)
{
    // Рабочая копия текущего кадра (чтобы не портить X_all[0] при чтении)
    std::vector<sycl::float3> X_cur(X_all, X_all + P.N);
    
    auto t0 = std::chrono::steady_clock::now();

    for (int it = 0; it < P.iterations; ++it)
    {
        for (int i = 0; i < P.N; ++i)
        {
            sycl::float3 A(0, 0, 0);
            compute_accel(i, X_cur.data(), A, M, P.N, P.soft_sq, P.G);
            integrate(X_cur[i], V[i], A, P.dt);
        }
        // Сохраняем кадр it+1
        //write_frame(X_all, it + 1, P.N, X_cur.data());
        std::memcpy(X_all + it + 1 * P.N, X_cur.data(), P.N * sizeof(sycl::float3));
    }

    auto t1 = std::chrono::steady_clock::now();
    float total_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return total_ms;
}