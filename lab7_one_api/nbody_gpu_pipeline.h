#pragma once
#include "nbody_common.h"

inline float nbody_gpu_pipeline(sycl::queue& q, const NBodyParams& P,
    sycl::float3* X_all,
    sycl::float3* V,
    float* M,
    int NUM_CHUNKS = 4)
{
    if (NUM_CHUNKS <= 0) NUM_CHUNKS = 1;

    const size_t pos_bytes = (size_t)P.N * sizeof(sycl::float3);
    const size_t vel_bytes = (size_t)P.N * sizeof(sycl::float3);
    const size_t mas_bytes = (size_t)P.N * sizeof(float);
    const size_t all_bytes = (size_t)(P.iterations + 1) * P.N * sizeof(sycl::float3);

    sycl::float3* d_all = sycl::malloc_device<sycl::float3>((P.iterations + 1) * P.N, q);
    sycl::float3* d_vel = sycl::malloc_device<sycl::float3>(P.N, q);
    float* d_mas = sycl::malloc_device<float>(P.N, q);

    q.memcpy(d_all, X_all, all_bytes).wait();
    q.memcpy(d_vel, V, vel_bytes).wait();
    q.memcpy(d_mas, M, mas_bytes).wait();

    constexpr int TILE = 256;
    const size_t blocks = (P.N + TILE - 1) / TILE;
    const int num_tiles_j = (int)((P.N + TILE - 1) / TILE);

    const size_t iters_per_chunk = (P.iterations + NUM_CHUNKS - 1) / NUM_CHUNKS;

    std::vector<sycl::event> chunk_events;
    chunk_events.reserve(NUM_CHUNKS);

    for (int c = 0; c < NUM_CHUNKS; ++c)
    {
        const size_t it0 = c * iters_per_chunk;
        const size_t it1 = std::min(P.iterations, it0 + iters_per_chunk);
        if (it0 >= it1) break;

        sycl::event last;
        for (size_t it = it0; it < it1; ++it)
        {
            sycl::float3* cur = d_all + it * P.N;
            sycl::float3* nxt = d_all + (it + 1) * P.N;

            last = q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::float3, 1> sh_pos({ TILE }, h);
                sycl::local_accessor<float, 1>        sh_mas({ TILE }, h);

                h.parallel_for(
                    sycl::nd_range<1>({ blocks * TILE }, { TILE }),
                    [=](sycl::nd_item<1> item) {
                        const int i = (int)item.get_global_id(0);
                        const int tid = (int)item.get_local_id(0);

                        sycl::float3 pi = (i < (int)P.N) ? cur[i] : sycl::float3(0, 0, 0);
                        sycl::float3 A(0, 0, 0);

                        for (int t = 0; t < num_tiles_j; ++t)
                        {
                            const int j = t * TILE + tid;
                            sh_pos[tid] = (j < (int)P.N) ? cur[j] : sycl::float3(0, 0, 0);
                            sh_mas[tid] = (j < (int)P.N) ? d_mas[j] : 0.0f;
                            item.barrier(sycl::access::fence_space::local_space);

                            if (i < (int)P.N)
                            {
#pragma unroll 4
                                for (int k = 0; k < TILE; ++k)
                                {
                                    const int jj = t * TILE + k;
                                    if (jj >= (int)P.N) break;
                                    sycl::float3 dpos = sh_pos[k] - pi;
                                    const float r2 = sycl::length(dpos) * sycl::length(dpos) + P.soft_sq;
                                    const float s = sh_mas[k] * P.G / (r2 * sycl::sqrt(r2));
                                    A += dpos * s;
                                }
                            }
                            item.barrier(sycl::access::fence_space::local_space);
                        }

                        if (i < (int)P.N)
                        {
                            sycl::float3 xi = pi;
                            sycl::float3 vi = d_vel[i];
                            integrate(xi, vi, A, P.dt);
                            nxt[i] = xi;
                            d_vel[i] = vi;
                        }
                    });
                });
        }
        chunk_events.push_back(last);
    }

    for (auto& e : chunk_events) e.wait();

    auto s1 = chunk_events.front().get_profiling_info<sycl::info::event_profiling::command_start>();
    auto f1 = chunk_events.back().get_profiling_info<sycl::info::event_profiling::command_end>();
    float kernel_ms = (f1 - s1) / 1e6f;

    q.memcpy(X_all, d_all, all_bytes).wait();

    sycl::free(d_all, q);
    sycl::free(d_vel, q);
    sycl::free(d_mas, q);
    return kernel_ms;
}