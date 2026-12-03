#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <sycl/sycl.hpp>

// ============================================================================
//                          Математика Vec3f
// ============================================================================

struct Vec3f { float x, y, z; };

inline Vec3f v3(float x, float y, float z) { return Vec3f{ x, y, z }; }
inline Vec3f v3_add(Vec3f a, Vec3f b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline Vec3f v3_sub(Vec3f a, Vec3f b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline Vec3f v3_scale(Vec3f a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
inline Vec3f v3_mul(Vec3f a, Vec3f b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline float v3_dot(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float v3_len(Vec3f a) { return sycl::sqrt(v3_dot(a, a)); }
inline Vec3f v3_norm(Vec3f a) { float l = v3_len(a); return l > 1e-20f ? v3_scale(a, 1.0f / l) : v3(0, 0, 0); }

// ============================================================================
//                          Параметры кадра / сцены
// ============================================================================

// Структура параметров сцены
struct RaycastParams
{
    size_t width = 1024;    // Ширина изображения (пиксели)
    size_t height = 1024;   // Высота изображения (пиксели)
    float aspect = 1.0f;    // Соотношение сторон

    // Позиция камеры
    Vec3f cam_pos = v3(0.0f, 0.0f, 0.0f);
    // Позиция источника света
    Vec3f light_pos = v3(-2.0f, 2.0f, 6.0f);

    // Верх фона
    Vec3f bg_top = v3(1.0f, 1.0f, 1.0f);
    // Низ фона
    Vec3f bg_bottom = v3(0.5f, 0.75f, 1.0f);
};

// Структура параметров сферы
struct Sphere
{
    Vec3f center = v3(0.0f, 0.0f, -3.0f);   // Координаты центра
    float radius = 1.0f;                    // Радиус
    Vec3f top_color = v3(0.0f, 0.0f, 1.0f); // Цвет верха сферы
    Vec3f bot_color = v3(0.0f, 0.0f, 0.0f); // Цвет низа сферы
};

// ============================================================================
//          Общая (host+device) функция: цвет пикселя для рейкастинга
//  Возвращает RGB float в [0,1]. Используется всеми реализациями.
// ============================================================================

inline Vec3f raycast_pixel_color(int i, int j, const RaycastParams& P, const Sphere& S)
{
    // --- 1. Нормализованные координаты пикселя -------------------------
    const float x = ((float)i + 0.5f) / (float)P.width * 2.0f - 1.0f;
    const float y = 1.0f - ((float)j + 0.5f) / (float)P.height * 2.0f; // y вверх
    const float xn = x * P.aspect;

    // --- 2. Луч --------------------------------------------------------
    Vec3f origin = P.cam_pos;
    Vec3f dir = v3_norm(v3(xn, y, -1.0f));

    // --- 3. Пересечение сферы -----------------------------------------
    Vec3f oc = v3_sub(origin, S.center);
    const float a = v3_dot(dir, dir);
    const float b = 2.0f * v3_dot(oc, dir);
    const float c = v3_dot(oc, oc) - S.radius * S.radius;
    const float disc = b * b - 4.0f * a * c;

    if (disc < 0.0f)
    {
        // --- 5. Фон: градиент по направлению луча ----------------------
        const float t_bg = 0.5f * (dir.y + 1.0f);
        Vec3f bg = v3_add(v3_scale(P.bg_top, 1.0f - t_bg),
            v3_scale(P.bg_bottom, t_bg));
        return bg;
    }

    // --- 4. Затенение (Ламберт + ambient) ------------------------------
    const float sq = sycl::sqrt(disc);
    float t = (-b - sq) / (2.0f * a);
    if (t < 0.0f) t = (-b + sq) / (2.0f * a);
    if (t < 0.0f) {
        // Обе точки позади камеры — фон
        const float t_bg = 0.5f * (dir.y + 1.0f);
        return v3_add(v3_scale(P.bg_top, 1.0f - t_bg),
            v3_scale(P.bg_bottom, t_bg));
    }

    Vec3f hit = v3_add(origin, v3_scale(dir, t));
    Vec3f normal = v3_norm(v3_sub(hit, S.center));

    // Вектор к свету
    Vec3f light_dir = v3_norm(v3_sub(P.light_pos, hit));
    float ndotl = std::max(0.0f, v3_dot(normal, light_dir));

    // Ambient + diffuse, clamp
    float intensity = std::min(1.0f, ndotl + 0.15f);

    // Градиент по нормали: верх синий, низ чёрный
    // ny = normal.y ? [-1,1] -> k ? [0,1]
    float k = 0.5f * (normal.y + 1.0f);
    Vec3f sphere_base = v3_add(v3_scale(S.bot_color, 1.0f - k),
        v3_scale(S.top_color, k));

    return v3_scale(sphere_base, intensity);
}

// ============================================================================
//                          Сохранение PPM P6
// ============================================================================

inline void save_ppm(const char* filename,
    const std::vector<unsigned char>& image,
    int width, int height)
{
    FILE* file = std::fopen(filename, "wb");
    if (!file) {
        std::fprintf(stderr, "Error: Could not open file %s\n", filename);
        return;
    }
    std::fprintf(file, "P6\n%d %d\n255\n", width, height);
    std::fwrite(image.data(), sizeof(unsigned char),
        (size_t)width * height * 3, file);
    std::fclose(file);
    std::printf("Image saved to %s\n", filename);
}

// Утилита: float RGB [0,1] -> unsigned char [0,255]
inline unsigned char to_byte(float v)
{
    int i = (int)(v * 255.0f + 0.5f);
    if (i < 0)   i = 0;
    if (i > 255) i = 255;
    return (unsigned char)i;
}