#pragma once
#include "raycast_common.h"

inline std::vector<unsigned char> raycast_gpu_shared(sycl::queue& q,
    const RaycastParams& P,
    const Sphere& S,
    float& kernel_ms)
{
    const size_t bytes = (size_t)P.width * P.height * 3;
    unsigned char* d_img = sycl::malloc_device<unsigned char>(bytes, q);

    // ќдин work-item на пиксель, но параметры сцены Ч в local.
    constexpr int TY = 16, TX = 16;
    const size_t gx = (P.width + TX - 1) / TX;
    const size_t gy = (P.height + TY - 1) / TY;

    sycl::event e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> l_params({ 32 }, h); // запас
        sycl::local_accessor<float, 1> l_sphere({ 8 }, h);

        h.parallel_for(
            sycl::nd_range<2>({ gy * TY, gx * TX }, { TY, TX }),
            [=](sycl::nd_item<2> it) {
                const int lid0 = (int)it.get_local_id(0);
                const int lid1 = (int)it.get_local_id(1);

                // --- загрузка констант сцены в local один раз на блок ---
                if (lid0 == 0 && lid1 == 0) {
                    l_params[0] = (float)P.width;
                    l_params[1] = (float)P.height;
                    l_params[2] = P.aspect;
                    l_params[3] = P.cam_pos.x;   l_params[4] = P.cam_pos.y;   l_params[5] = P.cam_pos.z;
                    l_params[6] = P.light_pos.x; l_params[7] = P.light_pos.y; l_params[8] = P.light_pos.z;
                    l_params[9] = P.bg_top.x;    l_params[10] = P.bg_top.y;    l_params[11] = P.bg_top.z;
                    l_params[12] = P.bg_bottom.x; l_params[13] = P.bg_bottom.y; l_params[14] = P.bg_bottom.z;
                    l_params[15] = S.top_color.x;
                    l_params[16] = S.top_color.y;
                    l_params[17] = S.top_color.z;
                    l_params[18] = S.bot_color.x;
                    l_params[19] = S.bot_color.y;
                    l_params[20] = S.bot_color.z;

                    l_sphere[0] = S.center.x; l_sphere[1] = S.center.y; l_sphere[2] = S.center.z;
                    l_sphere[3] = S.radius;
                }
                it.barrier(sycl::access::fence_space::local_space);

                // --- реконструкци€ локальной копии параметров -----------
                RaycastParams Pl = P;
                Pl.width = (int)l_params[0];
                Pl.height = (int)l_params[1];
                Pl.aspect = l_params[2];
                Pl.cam_pos = v3(l_params[3], l_params[4], l_params[5]);
                Pl.light_pos = v3(l_params[6], l_params[7], l_params[8]);
                Pl.bg_top = v3(l_params[9], l_params[10], l_params[11]);
                Pl.bg_bottom = v3(l_params[12], l_params[13], l_params[14]);

                Sphere Sl;
                Sl.center = v3(l_sphere[0], l_sphere[1], l_sphere[2]);
                Sl.radius = l_sphere[3];
                Sl.top_color = v3(l_params[15], l_params[16], l_params[17]);
                Sl.bot_color = v3(l_params[18], l_params[19], l_params[20]);

                const int i = (int)it.get_global_id(1);
                const int j = (int)it.get_global_id(0);
                if (i >= Pl.width || j >= Pl.height) return;

                Vec3f c = raycast_pixel_color(i, j, Pl, Sl);
                size_t idx = ((size_t)j * Pl.width + i) * 3;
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