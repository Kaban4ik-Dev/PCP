#pragma once
#include "nbody_common.h"

// Конвейеризованная реализация на GPU
// Возвращает время работы и заполняет массив позиций
inline float nbody_gpu_pipeline(sycl::queue& q, const NBodyParams& P, sycl::float3* X_all, sycl::float3* V, float* M)
{
    const size_t N = P.N;
    const size_t frames = P.iterations + 1;
    const size_t pos_bytes = N * sizeof(sycl::float3);
    const size_t vel_bytes = N * sizeof(sycl::float3);
    const size_t mas_bytes = N * sizeof(float);

    // --- Две очереди задач ---
    // in-order, чтобы гарантировать порядок внутри каждой
    sycl::context ctx = q.get_context();
    sycl::device  dev = q.get_device();
    sycl::queue q_compute{ ctx, dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}} };
    sycl::queue q_copy{ ctx, dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}} };

    // --- Буферы ---
    // cur[0], cur[1] — два кадра, между которыми чередуется вычисление
    // staging[0], staging[1] — две области для D2H, чтобы memcpy кадра it не конфликтовал с записью кадра it+1
    sycl::float3* d_cur0 = sycl::malloc_device<sycl::float3>(N, q_compute);
    sycl::float3* d_cur1 = sycl::malloc_device<sycl::float3>(N, q_compute);
    sycl::float3* d_stage0 = sycl::malloc_device<sycl::float3>(N, q_compute);
    sycl::float3* d_stage1 = sycl::malloc_device<sycl::float3>(N, q_compute);
    sycl::float3* d_vel = sycl::malloc_device<sycl::float3>(N, q_compute);
    float* d_mas = sycl::malloc_device<float>(N, q_compute);

    // --- H2D ---
    sycl::event e_h2d_x = q_copy.memcpy(d_cur0, X_all, pos_bytes);
    sycl::event e_h2d_v = q_copy.memcpy(d_vel, V, vel_bytes);
    sycl::event e_h2d_m = q_copy.memcpy(d_mas, M, mas_bytes);
    e_h2d_x.wait(); e_h2d_v.wait(); e_h2d_m.wait();

    // --- Параметры ядра ---
    constexpr int TILE = 256;
    const size_t blocks = (N + TILE - 1) / TILE;
    const int    num_tiles_j = (int)((N + TILE - 1) / TILE);

    // --- События для профилирования ---
    std::vector<sycl::event> kernel_events;
    std::vector<sycl::event> copy_events;
    kernel_events.reserve(P.iterations);
    copy_events.reserve(P.iterations);

    // Зависимость: первое ядро ждёт H2D
    sycl::event prev_compute = e_h2d_x;

    // Зависимость: memcpy кадра it ждёт ядро it
    sycl::event prev_copy = e_h2d_x;

    // Чередование буферов (двойная буферизация)
    for (size_t it = 0; it < P.iterations; ++it)
    {
        sycl::float3* cur_buf = (it % 2 == 0) ? d_cur0 : d_cur1;
        sycl::float3* nxt_buf = (it % 2 == 0) ? d_cur1 : d_cur0;
        sycl::float3* stage = (it % 2 == 0) ? d_stage0 : d_stage1;

        // --- Ядро итерации it ---
        sycl::event e_kernel = q_compute.submit([&](sycl::handler& h) {
            h.depends_on(prev_compute);
            if (it >= 2) h.depends_on(copy_events[it - 2]);

            sycl::local_accessor<sycl::float3, 1> sh_pos({ TILE }, h);
            sycl::local_accessor<float, 1>        sh_mas({ TILE }, h);

            h.parallel_for(
                sycl::nd_range<1>({ blocks * TILE }, { TILE }),
                [=](sycl::nd_item<1> item) {
                    const int i = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(0);

                    sycl::float3 pi = (i < (int)N) ? cur_buf[i] : sycl::float3(0, 0, 0);
                    sycl::float3 A(0, 0, 0);

                    for (int t = 0; t < num_tiles_j; ++t) {
                        const int j = t * TILE + tid;
                        sh_pos[tid] = (j < (int)N) ? cur_buf[j] : sycl::float3(0, 0, 0);
                        sh_mas[tid] = (j < (int)N) ? d_mas[j] : 0.0f;
                        item.barrier(sycl::access::fence_space::local_space);

                        if (i < (int)N) {
#pragma unroll 4
                            for (int k = 0; k < TILE; ++k) {
                                const int jj = t * TILE + k;
                                if (jj >= (int)N) break;
                                sycl::float3 dpos = sh_pos[k] - pi;
                                const float r2 = sycl::dot(dpos, dpos) + P.soft_sq;
                                const float s = sh_mas[k] * P.G / (r2 * sycl::sqrt(r2));
                                A += dpos * s;
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }

                    if (i < (int)N) {
                        sycl::float3 xi = pi;
                        sycl::float3 vi = d_vel[i];
                        integrate(xi, vi, A, P.dt);
                        nxt_buf[i] = xi;    // новый кадр для следующей итерации
                        stage[i] = xi;      // копия для D2H, чтобы не обращаться nxt_buf
                        d_vel[i] = vi;
                    }
                });
            });

        kernel_events.push_back(e_kernel);
        prev_compute = e_kernel;

        // --- D2H кадра it: зависит только от ядра it, перекрывается с ядром it+1 ---
        sycl::event e_copy = q_copy.submit([&](sycl::handler& h) {
            h.depends_on(e_kernel);
            h.memcpy(X_all + (it + 1) * N, stage, pos_bytes);
            });
        copy_events.push_back(e_copy);
        prev_copy = e_copy;
    }

    // Финальный wait: ожидание всех memcpy (которые зависят от ядер, так что и ядер тоже)
    for (auto& e : copy_events) e.wait();
    for (auto& e : kernel_events) e.wait();

    // --- Суммарное время ядер ---
    float kernel_ms = 0.0f;
    for (auto& e : kernel_events) {
        auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto f = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        kernel_ms += (f - s) / 1e6f;
    }

    // --- Освобождение памяти ---
    sycl::free(d_cur0, q_compute);
    sycl::free(d_cur1, q_compute);
    sycl::free(d_stage0, q_compute);
    sycl::free(d_stage1, q_compute);
    sycl::free(d_vel, q_compute);
    sycl::free(d_mas, q_compute);

    return kernel_ms;
}
