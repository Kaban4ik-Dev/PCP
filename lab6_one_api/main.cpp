#include <sycl/sycl.hpp>
#include <vector>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "raycast_common.h"
#include "raycast_cpu.h"
#include "raycast_gpu_simple.h"
#include "raycast_gpu_shared.h"
#include "raycast_gpu_pipeline.h"
#include "config_loader.h"
#include "metrics.h"

// Функция выбора подходящего графического устройства
sycl::device pick_device()
{
    // Проверка существования GPU
    try {
        auto gpu = sycl::device{ sycl::gpu_selector_v };
        //if (!gpu.has(sycl::aspect::fp64)) throw std::runtime_error("Device has no float support\n");
        std::cout << "[INFO] Используется GPU: " << gpu.get_info<sycl::info::device::name>() << "\n";
        return gpu;
    }
    // Проверка существования CPU
    catch (const sycl::exception& e) {
        try {
            std::cerr << "[WARN] GPU не найден (" << e.what() << "), поиск CPU.\n";
            auto cpu = sycl::device{ sycl::cpu_selector_v };
            std::cout << "[INFO] Используется CPU: " << cpu.get_info<sycl::info::device::name>() << "\n";
            return cpu;
        }
        // Если совместимых устройств нет - выход
        catch (const sycl::exception& e) {
            std::cerr << "[ERR] GPU и CPU не найдены (" << e.what() << "), завершение работы.\n";
            exit(1);
            return;
        }
    }
}

// Максимальное отклонение по каналам (байты)
static int max_channel_diff(const std::vector<unsigned char>& A,
    const std::vector<unsigned char>& B)
{
    if (A.size() != B.size()) return 255;
    int m = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        int d = std::abs((int)A[i] - (int)B[i]);
        if (d > m) m = d;
    }
    return m;
}



// ============================================
// ===      Основная функция программы      ===
// ============================================
int main()
{
    setlocale(LC_ALL, "RU");

    // Результаты работы
    Results res;
    // Параметры сцены
    RaycastParams sc_par;
    // Сфера
    Sphere sp_par;
    // Параметры системы
    DeviceSpecs specs;

    // Загрузка файла конфигурации
    cfg::load_config("config.ini", specs, sc_par, sp_par);

    std::printf("Изображение: %dx%d, Соотношение сторон=%.3f\n", sc_par.width, sc_par.height, sc_par.aspect);
    std::printf("Центр сферы в (%.2f, %.2f, %.2f), Радиус сферы: %.2f\n",
        sp_par.center.x, sp_par.center.y, sp_par.center.z, sp_par.radius);
    std::printf("Размер файла изображения: %.2f МБ\n",
        (double)sc_par.width * sc_par.height * 3 * sizeof(unsigned char) / (1024.0 * 1024.0));

    // Очередь событий sycl
    sycl::queue q{ pick_device(), sycl::property::queue::enable_profiling() };

    // ---------- CPU ----------
    auto img_cpu = raycast_cpu(sc_par, sp_par, res.cpu_ms);

    // ---------- Замер memcpy ----------
    const size_t src_bytes = sc_par.width * sc_par.height * 3 * sizeof(unsigned char);
    std::vector<unsigned char> src((size_t)sc_par.width * sc_par.height * 3, 0);
    float* d_buf = sycl::malloc_device<float>(sc_par.width * sc_par.height * 3, q);
    q.memcpy(d_buf, src.data(), src_bytes).wait(); // прогрев
    auto t0 = std::chrono::steady_clock::now();
    q.memcpy(d_buf, src.data(), src_bytes).wait();
    auto t1 = std::chrono::steady_clock::now();
    res.memcpy_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    sycl::free(d_buf, q);

    // ---------- GPU simple ----------
    auto img_simple = raycast_gpu_simple(q, sc_par, sp_par, res.gpu_simple_ms);

    // ---------- GPU shared ----------
    auto img_shared = raycast_gpu_shared(q, sc_par, sp_par, res.gpu_shared_ms);

    // ---------- GPU pipeline ----------
    auto img_pipeline = raycast_gpu_pipeline(q, sc_par, sp_par, res.gpu_pipeline_ms, 8);

    // ---------- Проверка корректности ----------
    const int d_simple = max_channel_diff(img_cpu, img_simple);
    const int d_shared = max_channel_diff(img_cpu, img_shared);
    const int d_pipeline = max_channel_diff(img_cpu, img_pipeline);
    if (d_simple > specs.tol || d_shared > specs.tol || d_pipeline > specs.tol) 
    {
        std::fprintf(stderr, "[WARN] Результаты отличаются более чем на %d единиц цвета\n", specs.tol);
        std::printf("\nMax |cpu - simple|   = %d\n", d_simple);
        std::printf("Max |cpu - shared|   = %d\n", d_shared);
        std::printf("Max |cpu - pipeline| = %d\n", d_pipeline);
    }

    // ---------- Сохранение результатов ----------
    save_ppm("img_cpu.ppm", img_cpu, sc_par.width, sc_par.height);
    save_ppm("img_simple.ppm", img_simple, sc_par.width, sc_par.height);
    save_ppm("img_shared.ppm", img_shared, sc_par.width, sc_par.height);
    save_ppm("img_pipeline.ppm", img_pipeline, sc_par.width, sc_par.height);

    // ---------- Метрики ----------
    sycl::device cpu{ sycl::cpu_selector_v };
    MetricCalc metrics(res, specs, sc_par, sp_par, cpu, q.get_device());
    metrics.calculate();

    return 0;
}