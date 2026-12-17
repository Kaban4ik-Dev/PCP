#pragma once
#include "raycast_common.h"

inline std::vector<unsigned char> raycast_gpu_pipeline(sycl::queue& q,
    const RaycastParams& P,
    const Sphere& S,
    float& kernel_ms,
    size_t NUM_CHUNKS = 8)
{
    if (NUM_CHUNKS == 0) NUM_CHUNKS = 1;
    if (P.height % (int)NUM_CHUNKS != 0) {
        // Подгоняем: просто берём ceil
        NUM_CHUNKS = 1;
    }
    const int rows_per_chunk = (P.height + (int)NUM_CHUNKS - 1) / (int)NUM_CHUNKS;

    const size_t bytes = (size_t)P.width * P.height * 3;
    std::vector<unsigned char> img(bytes, 0);

    // Слоты для каждой полосы
    const size_t num_slots = 4;
    std::vector<unsigned char*> d_slots(num_slots);
    for (size_t s = 0; s < num_slots; ++s) {
        d_slots[s] = sycl::malloc_device<unsigned char>(
            (size_t)rows_per_chunk * P.width * 3, q);
    }

    std::vector<sycl::event> kernel_events;
    std::vector<sycl::event> copy_events;
    kernel_events.reserve(NUM_CHUNKS);
    copy_events.reserve(NUM_CHUNKS);

    constexpr int BX = 16, BY = 16;
    const size_t gx = (P.width + BX - 1) / BX;

    for (size_t c = 0; c < NUM_CHUNKS; ++c) {
        const int y0 = (int)c * rows_per_chunk;
        const int y1 = std::min((int)P.height, y0 + rows_per_chunk);
        const int rows = y1 - y0;
        if (rows <= 0) continue;

        const size_t slot = c % num_slots;
        if (c >= num_slots) copy_events[c - num_slots].wait();

        unsigned char* d_slot = d_slots[slot];
        const size_t gy = (rows + BY - 1) / BY;

        sycl::event e = q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>({ gy * BY, gx * BX }, { BY, BX }),
                [=](sycl::nd_item<2> it) {
                    const int li = (int)it.get_global_id(1);
                    const int lj = (int)it.get_global_id(0);
                    if (li >= P.width || lj >= rows) return;
                    const int j = y0 + lj;

                    Vec3f col = raycast_pixel_color(li, j, P, S);

                    size_t idx = ((size_t)lj * P.width + li) * 3;
                    d_slot[idx + 0] = to_byte(col.x);
                    d_slot[idx + 1] = to_byte(col.y);
                    d_slot[idx + 2] = to_byte(col.z);
                });
            });
        kernel_events.push_back(e);

        copy_events.push_back(q.memcpy(
            img.data() + (size_t)y0 * P.width * 3,
            d_slot,
            (size_t)rows * P.width * 3,
            { e }));
    }

    for (auto& ev : copy_events) ev.wait();

    auto s1 = kernel_events.front()
        .get_profiling_info<sycl::info::event_profiling::command_start>();
    auto f2 = kernel_events.back()
        .get_profiling_info<sycl::info::event_profiling::command_end>();
    kernel_ms = (f2 - s1) / 1e6;

    for (size_t s = 0; s < num_slots; ++s) sycl::free(d_slots[s], q);
    return img;
}
