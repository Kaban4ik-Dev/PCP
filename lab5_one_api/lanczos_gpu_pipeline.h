#pragma once
#include "lanczos_common.h"

// Конвейерная реализация на GPU
// Возвращает RGB-изображение
std::vector<float> lanczos_gpu_pipeline(sycl::queue& q, const std::vector<float>& src, const LanczosParams& P, float& kernel_ms, size_t NUM_CHUNKS = 8)
{
    // ------------------------------------------------------------------
    //  Валидация
    // ------------------------------------------------------------------
    if (src.size() != (size_t)P.inH * P.inW * P.channels) {
        std::cerr << "[ERR] GPU pipeline: неверный размер изображения.\n";
        std::exit(1);
    }
    if (NUM_CHUNKS == 0) NUM_CHUNKS = 1;
    if (P.outH % (int)NUM_CHUNKS != 0) {
        std::cerr << "[ERR] GPU pipeline: outH должно делиться на NUM_CHUNKS.\n";
        std::exit(1);
    }

    const int rows_out_per_chunk = P.outH / (int)NUM_CHUNKS;

    // ------------------------------------------------------------------
    //  Таблицы фильтра
    // ------------------------------------------------------------------
    AxisTables th = build_axis_tables(P.inW, P.outW);
    AxisTables tv = build_axis_tables(P.inH, P.outH);

    const size_t src_elems = (size_t)P.inH * P.inW * P.channels;
    const size_t tmp_elems = (size_t)P.inH * P.outW * P.channels;
    const size_t dst_elems = (size_t)P.outH * P.outW * P.channels;

    // ------------------------------------------------------------------
    //  Очереди: compute (H и V) и copy (D2H)
    // ------------------------------------------------------------------
    sycl::context ctx = q.get_context();
    sycl::device  dev = q.get_device();

    sycl::queue q_compute{ ctx, dev,
        {sycl::property::queue::in_order{},
         sycl::property::queue::enable_profiling{}} };
    sycl::queue q_copy{ ctx, dev,
        {sycl::property::queue::in_order{},
         sycl::property::queue::enable_profiling{}} };

    // ------------------------------------------------------------------
    //  Буферы устройства
    // ------------------------------------------------------------------
    float* d_src = sycl::malloc_device<float>(src_elems, q_compute);
    float* d_tmp = sycl::malloc_device<float>(tmp_elems, q_compute);

    int* d_th = sycl::malloc_device<int>(th.taps.size(), q_compute);
    float* d_wh = sycl::malloc_device<float>(th.w.size(), q_compute);
    int* d_tv = sycl::malloc_device<int>(tv.taps.size(), q_compute);
    float* d_wv = sycl::malloc_device<float>(tv.w.size(), q_compute);

    // Staging-слоты для D2H (глубина SLOTS)
    constexpr size_t SLOTS = 4;
    std::vector<float*> d_dst_slots(SLOTS);
    for (size_t s = 0; s < SLOTS; ++s)
        d_dst_slots[s] = sycl::malloc_device<float>((size_t)rows_out_per_chunk * P.outW * P.channels, q_compute);

    // ------------------------------------------------------------------
    //  H2D - src и таблицы
    // ------------------------------------------------------------------
    {
        sycl::event e1 = q_copy.memcpy(d_src, src.data(), src_elems * sizeof(float));
        sycl::event e2 = q_copy.memcpy(d_th, th.taps.data(), th.taps.size() * sizeof(int));
        sycl::event e3 = q_copy.memcpy(d_wh, th.w.data(), th.w.size() * sizeof(float));
        sycl::event e4 = q_copy.memcpy(d_tv, tv.taps.data(), tv.taps.size() * sizeof(int));
        sycl::event e5 = q_copy.memcpy(d_wv, tv.w.data(), tv.w.size() * sizeof(float));
        // Синхронизация перед стартом конвейера
        e1.wait(); e2.wait(); e3.wait(); e4.wait(); e5.wait();
    }

    // ------------------------------------------------------------------
    //  Метаданные полос
    // ------------------------------------------------------------------
    struct ChunkInfo {
        int out_oy0;    // начало выходной полосы
        int out_oy1;    // конец выходной полосы
        int h_y0;       // начало H-полосы (по строкам исходного изображения)
        int h_y1;       // конец H-полосы
        int ci_lo;      // индекс первой H-полосы, покрывающей src_lo
        int ci_hi;      // индекс последней H-полосы, покрывающей src_hi
    };
    std::vector<ChunkInfo> chunks(NUM_CHUNKS);

    // H-полосы - inH делится на NUM_CHUNKS равных частей (последний элемент остаётся больше)
    const int rows_in_per_chunk = (P.inH + (int)NUM_CHUNKS - 1) / (int)NUM_CHUNKS;

    for (size_t c = 0; c < NUM_CHUNKS; ++c) 
    {
        ChunkInfo& ci = chunks[c];
        ci.out_oy0 = (int)c * rows_out_per_chunk;
        ci.out_oy1 = ci.out_oy0 + rows_out_per_chunk;

        ci.h_y0 = (int)c * rows_in_per_chunk;
        ci.h_y1 = std::min(P.inH, ci.h_y0 + rows_in_per_chunk);

        // Диапазон исходных строк, нужных V-полосе
        int src_lo = INT_MAX, src_hi = INT_MIN;
        for (int y = ci.out_oy0; y < ci.out_oy1; ++y) 
        {
            for (int k = 0; k < LANCZOS_TAPS; ++k) 
            {
                const int t = tv.taps[(size_t)y * LANCZOS_TAPS + k];
                src_lo = std::min(src_lo, t);
                src_hi = std::max(src_hi, t);
            }
        }

        // H-полосы, покрывающие [src_lo, src_hi]
        ci.ci_lo = src_lo / rows_in_per_chunk;
        ci.ci_hi = src_hi / rows_in_per_chunk;
    }

    // ------------------------------------------------------------------
    //  Конвейер
    // ------------------------------------------------------------------
    std::vector<sycl::event> h_events(NUM_CHUNKS);
    std::vector<sycl::event> v_events(NUM_CHUNKS);
    std::vector<sycl::event> d2h_events(NUM_CHUNKS);
    std::vector<sycl::event> slot_free(SLOTS);   // когда слот освобождается (после D2H)

    std::vector<float> result(dst_elems, 0.0f);


    for (size_t c = 0; c < NUM_CHUNKS; ++c)
    {
        const ChunkInfo& ci = chunks[c];
        const int rows = ci.h_y1 - ci.h_y0;
        if (rows <= 0) continue;

        // ------------------ H-полоса ------------------
        h_events[c] = q_compute.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<3>(rows, P.outW, P.channels),
                [=](sycl::id<3> id) {
                    const int ly = id[0], x = id[1], ch = id[2];
                    const int y = ci.h_y0 + ly;
                    float s = 0.0f;
                    for (int k = 0; k < LANCZOS_TAPS; ++k) {
                        const int sx = d_th[(size_t)x * LANCZOS_TAPS + k];
                        s += d_src[((size_t)y * P.inW + sx) * P.channels + ch]
                            * d_wh[(size_t)x * LANCZOS_TAPS + k];
                    }
                    d_tmp[((size_t)y * P.outW + x) * P.channels + ch] = s;
                });
            });
    }

    for (size_t c = 0; c < NUM_CHUNKS; ++c)
    {
        const ChunkInfo& ci = chunks[c];
        if (ci.out_oy1 <= ci.out_oy0) continue;

        const size_t slot = c % SLOTS;
        float* d_dst_c = d_dst_slots[slot];

        // ------------------ V-полоса ------------------
        v_events[c] = q_compute.submit([&](sycl::handler& h) {
            for (int k = ci.ci_lo; k <= ci.ci_hi; ++k) {
                if (k >= 0 && k < (int)NUM_CHUNKS) {
                    h.depends_on(h_events[k]);
                }
            }
            if (c >= SLOTS) {
                h.depends_on(slot_free[slot]);  // запись запрещена, пока D2H[c-SLOTS] не прочитал
            }

            h.parallel_for(
                sycl::range<3>(rows_out_per_chunk, P.outW, P.channels),
                [=](sycl::id<3> id) {
                    const int ly = id[0], x = id[1], ch = id[2];
                    const int oy = ci.out_oy0 + ly;
                    float s = 0.0f;
                    for (int k = 0; k < LANCZOS_TAPS; ++k) {
                        const int sy = d_tv[(size_t)oy * LANCZOS_TAPS + k];
                        s += d_tmp[((size_t)sy * P.outW + x) * P.channels + ch]
                            * d_wv[(size_t)oy * LANCZOS_TAPS + k];
                    }
                    d_dst_c[((size_t)ly * P.outW + x) * P.channels + ch] = s;
                });
            });

        // ------------------ D2H полосы ------------------
        d2h_events[c] = q_copy.submit([&](sycl::handler& h) {
            h.depends_on(v_events[c]);
            h.memcpy(
                result.data() + (size_t)ci.out_oy0 * P.outW * P.channels,
                d_dst_slots[slot],
                (size_t)rows_out_per_chunk * P.outW * P.channels * sizeof(float));
            });

        // Слот slot освободится после D2H[c]
        slot_free[slot] = d2h_events[c];
    }

    // ------------------------------------------------------------------
    //  Ожидание копирования D2H
    // ------------------------------------------------------------------
    for (auto& e : d2h_events) e.wait();
    for (auto& e : v_events)    e.wait();
    for (auto& e : h_events)    e.wait();

    // ------------------------------------------------------------------
    //  Профилирование
    // ------------------------------------------------------------------
    kernel_ms = 0.0f;
    for (auto& e : h_events) 
    {
        auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto f = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        kernel_ms += (f - s) / 1e6f;
    }
    for (auto& e : v_events) 
    {
        auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto f = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        kernel_ms += (f - s) / 1e6f;
    }

    // ------------------------------------------------------------------
    //  Освобождение
    // ------------------------------------------------------------------
    q_compute.wait();
    q_copy.wait();

    for (size_t s = 0; s < SLOTS; ++s) sycl::free(d_dst_slots[s], q_compute);
    sycl::free(d_src, q_compute);
    sycl::free(d_tmp, q_compute);
    sycl::free(d_th, q_compute);
    sycl::free(d_wh, q_compute);
    sycl::free(d_tv, q_compute);
    sycl::free(d_wv, q_compute);

    return result;
}