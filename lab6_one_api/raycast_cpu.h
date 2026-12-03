#pragma once
#include "raycast_common.h"

// Последовательный рейкастинг на CPU. Возвращает RGB-буфер width*height*3.
inline std::vector<unsigned char> raycast_cpu(const RaycastParams& P,
    const Sphere& S,
    float& kernel_ms)
{
    auto t0 = std::chrono::steady_clock::now();

    std::vector<unsigned char> img((size_t)P.width * P.height * 3);
    for (int j = 0; j < P.height; ++j) {
        for (int i = 0; i < P.width; ++i) {
            Vec3f c = raycast_pixel_color(i, j, P, S);
            size_t idx = ((size_t)j * P.width + i) * 3;
            img[idx + 0] = to_byte(c.x);
            img[idx + 1] = to_byte(c.y);
            img[idx + 2] = to_byte(c.z);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    kernel_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return img;
}