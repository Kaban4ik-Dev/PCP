#pragma once
#include "nbody_common.h"

inline float nbody_gpu_simple(sycl::queue& q, const NBodyParams& P,
    sycl::float3* X_all,
    sycl::float3* V,
    float* M)
{
    const size_t pos_bytes = (size_t)P.N * sizeof(sycl::float3);
    const size_t vel_bytes = (size_t)P.N * sizeof(sycl::float3);
    const size_t mas_bytes = (size_t)P.N * sizeof(float);
    const size_t all_bytes = (size_t)(P.iterations + 1) * P.N * sizeof(sycl::float3);

    // X_all целиком на устройстве
    sycl::float3* d_all = sycl::malloc_device<sycl::float3>((P.iterations + 1) * P.N, q);
    sycl::float3* d_vel = sycl::malloc_device<sycl::float3>(P.N, q);
    float* d_mas = sycl::malloc_device<float>(P.N, q);

    q.memcpy(d_all, X_all, all_bytes).wait();          // начальный кадр уже в X_all[0]
    q.memcpy(d_vel, V, vel_bytes).wait();
    q.memcpy(d_mas, M, mas_bytes).wait();

    constexpr int THREADS_PER_BLOCK = 256;
    const size_t blocks = (P.N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    std::vector<sycl::event> events;
    events.reserve(P.iterations);

    for (size_t it = 0; it < P.iterations; ++it)
    {
        sycl::float3* cur = d_all + it * P.N;          // читаем текущий кадр
        sycl::float3* nxt = d_all + (it + 1) * P.N;    // пишем следующий

        sycl::event e = q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>({ blocks * THREADS_PER_BLOCK },
                    { THREADS_PER_BLOCK }),
                [=](sycl::nd_item<1> item) {
                    const int i = (int)item.get_global_id(0);
                    if (i >= P.N) return;

                    sycl::float3 A(0, 0, 0);
                    compute_accel(i, cur, A, d_mas, P.N, P.soft_sq, P.G);

                    // интегрируем в локальные копии, пишем в nxt
                    sycl::float3 xi = cur[i];
                    sycl::float3 vi = d_vel[i];
                    integrate(xi, vi, A, P.dt);
                    nxt[i] = xi;
                    d_vel[i] = vi;
                });
            });
        events.push_back(e);
    }

    for (auto& e : events) e.wait();

    auto s1 = events.front().get_profiling_info<sycl::info::event_profiling::command_start>();
    auto f1 = events.back().get_profiling_info<sycl::info::event_profiling::command_end>();
    float kernel_ms = (f1 - s1) / 1e6f;

    q.memcpy(X_all, d_all, all_bytes).wait();

    sycl::free(d_all, q);
    sycl::free(d_vel, q);
    sycl::free(d_mas, q);
    return kernel_ms;
}