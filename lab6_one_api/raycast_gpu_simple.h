#pragma once
#include "raycast_common.h"

inline std::vector<unsigned char> raycast_gpu_simple(sycl::queue& q,
    const RaycastParams& P,
    const Sphere& S,
    float& kernel_ms)
{
    const size_t n_pixels = (size_t)P.width * P.height;
    const size_t bytes = n_pixels * 3;

    unsigned char* d_img = sycl::malloc_device<unsigned char>(bytes, q);

    constexpr int BX = 16, BY = 16;
    const size_t gx = (P.width + BX - 1) / BX;
    const size_t gy = (P.height + BY - 1) / BY;

    sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>({ gy * BY, gx * BX }, { BY, BX }),
            [=](sycl::nd_item<2> it) {
                const int i = (int)it.get_global_id(1);
                const int j = (int)it.get_global_id(0);
                if (i >= P.width || j >= P.height) return;

                Vec3f c = raycast_pixel_color(i, j, P, S);
                size_t idx = ((size_t)j * P.width + i) * 3;
                d_img[idx + 0] = to_byte(c.x);
                d_img[idx + 1] = to_byte(c.y);
                d_img[idx + 2] = to_byte(c.z);
            });
        });
    e.wait();

    auto s1 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto f1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    kernel_ms = (f1 - s1) / 1e6;

    std::vector<unsigned char> img(bytes);
    q.memcpy(img.data(), d_img, bytes).wait();
    sycl::free(d_img, q);
    return img;
}