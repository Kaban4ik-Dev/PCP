#pragma once
#include <vector>
#include <string>
#include <cstdint>

// Функция чтения изображения JPEG в RGB (3 байта на пиксель, построчно сверху вниз)
// Возвращает true при успехе
bool load_jpeg_rgb(const std::string& path, std::vector<unsigned char>& rgb, int& width, int& height);

// Функция сохранения изображения JPEG из RGB с заданным качеством (0..100)
// Возвращает true при успехе
bool save_jpeg_rgb(const std::string& path, const unsigned char* rgb, int width, int height, int quality = 90);



// --- Обёртки под float-RGB (нормированный диапазон 0.0f .. 1.0f) ---

// Функция чтения изображения JPEG в float-RGB
// Буфер: 3 float на пиксель (R, G, B), значения в [0.0f, 1.0f], построчно сверху вниз
// Возвращает true при успехе
bool load_jpeg_rgb_float(const std::string& path, std::vector<float>& rgb, int& width, int& height);

// Функция сохранения изображения JPEG из float-RGB
// Ожидает 3 float на пиксель в [0.0f, 1.0f]; значения вне диапазона зажимаются
// Возвращает true при успехе
bool save_jpeg_rgb_float(const std::string& path, const std::vector<float>& rgb, int width, int height, int quality = 90);