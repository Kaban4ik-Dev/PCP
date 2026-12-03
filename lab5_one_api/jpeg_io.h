#pragma once
#include <vector>
#include <string>
#include <cstdint>

// Загрузка JPEG в RGB (3 байта на пиксель, построчно сверху вниз).
// Возвращает true при успехе.
bool load_jpeg_rgb(const std::string& path,
    std::vector<unsigned char>& rgb,
    int& width, int& height);

// Сохранение RGB в JPEG с заданным качеством (0..100).
bool save_jpeg_rgb(const std::string& path,
    const unsigned char* rgb,
    int width, int height,
    int quality = 90);

// --- Удобные обёртки под float-RGBA, который использует Lanczos ---

// Загружает JPEG и возвращает float-RGBA (значения 0..255), alpha = 255.
bool load_jpeg_rgba_float(const std::string& path,
    std::vector<float>& rgba,
    int& width, int& height);

// Принимает float-RGBA, конвертирует в RGB (8 бит, clamp 0..255) и сохраняет.
bool save_jpeg_from_rgba_float(const std::string& path,
    const std::vector<float>& rgba,
    int width, int height,
    int quality = 90);