#include <sycl/sycl.hpp>
#include <vector>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <clocale>
#include <iostream>

#include "lanczos_kernel.h"
#include "lanczos_cpu.h"
#include "lanczos_gpu_simple.h"
#include "lanczos_gpu_shared.h"
#include "lanczos_gpu_pipeline.h"
#include "config_loader.h"
#include "metrics.h"
#include "jpeg_io.h"

// Количество прогонов
const size_t RUN_CNT = 5;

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

// Функция расчёта медианы в векторе
float median(std::vector<float> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size() / 2;
    return (v.size() % 2)
        ? v[n]
        : 0.5 * (v[n - 1] + v[n]);
}

// Сравнение изображений (по среднему абсолютному отклонению)
bool approx_equal_img(const std::vector<float>& A,
    const std::vector<float>& B,
    double tol = 1e-3,
    double* mae_out = nullptr)
{
    if (A.size() != B.size()) {
        std::cerr << "[ERR] approx_equal_img: размеры не совпадают.\n";
        return false;
    }
    double mae = 0.0;
    for (size_t i = 0; i < A.size(); ++i)
        mae += std::fabs((double)A[i] - (double)B[i]);
    mae /= (double)A.size();
    if (mae_out) *mae_out = mae;
    return mae <= tol;
}


// ============================================
// ===      Основная функция программы      ===
// ============================================
int main()
{
    setlocale(LC_ALL, "RU");

    // ---------- Загрузка реального изображения ----------
    const std::string in_path = "example.jpg";
    const std::string out_path = "example_x2.jpg";

    std::vector<float> src;
    int inW = 0, inH = 0;
    if (!load_jpeg_rgba_float(in_path, src, inW, inH)) {
        std::fprintf(stderr, "[ERR] Не удалось загрузить %s\n", in_path.c_str());
        return 1;
    }

    // ---------- Параметры задачи ----------
    LanczosParams P;
    P.inH = (size_t)inH;  P.inW = (size_t)inW;  // Размеры входного изображения
    P.channels = 4;                             // Число каналов (RGBA)
    P.outH = inH * 2; P.outW = P.inW * 2;       // Размеры выходного изображения

    const size_t src_elems = P.inH * P.inW * P.channels;
    const size_t dst_elems = P.outH * P.outW * P.channels;

    std::printf("Изображение: %dx%d -> %dx%d, каналов = %d\n",
        P.inH, P.inW, P.outH, P.outW, P.channels);
    std::printf("Радиус ядра Ланцоша a = %d (taps = %d)\n",
        LANCZOS_A, LANCZOS_TAPS);
    std::printf("Исходный объём: %.2f МБ, результат: %.2f МБ\n",
        (double)src_elems * sizeof(float) / (1024.0 * 1024.0),
        (double)dst_elems * sizeof(float) / (1024.0 * 1024.0));

    DeviceSpecs specs;
    cfg::load_config("config.ini", specs);

    sycl::queue q{ pick_device(), sycl::property::queue::enable_profiling() };

    // Результаты работы
    Results res;
    res.p = P;

    // Результаты итераций
    const size_t s = RUN_CNT;
    std::vector<float> cpu_ms(s), memcpy_ms(s),
        gpu_simple_ms(s), gpu_shared_ms(s),
        gpu_pipeline_ms(s);

    // Буфер для замера копирования
    float* d_buf = sycl::malloc_device<float>(src_elems, q);

    // Буферы результатов итераций
    std::vector<float> tmp_cpu, tmp_simple, tmp_shared, tmp_pipeline;

    for (size_t j = 0; j < RUN_CNT; ++j)
    {
        // ---------- CPU ----------
        tmp_cpu = lanczos_cpu(src, P, cpu_ms[j]);

        // ---------- Замер memcpy ----------
        const size_t src_bytes = src_elems * sizeof(float);
        auto t0 = std::chrono::steady_clock::now();
        q.memcpy(d_buf, src.data(), src_bytes).wait();
        auto t1 = std::chrono::steady_clock::now();
        memcpy_ms[j] = std::chrono::duration<float, std::milli>(t1 - t0).count();

        // ---------- GPU ----------
        tmp_simple = lanczos_gpu_simple(q, src, P, gpu_simple_ms[j]);
        tmp_shared = lanczos_gpu_shared(q, src, P, gpu_shared_ms[j]);
        tmp_pipeline = lanczos_gpu_pipeline(q, src, P, gpu_pipeline_ms[j], 8);

        // ---------- Проверка корректности ----------
        double mae_simple = 0, mae_shared = 0, mae_pipeline = 0;
        bool ok_s = approx_equal_img(tmp_cpu, tmp_simple, specs.tol, &mae_simple);
        bool ok_h = approx_equal_img(tmp_cpu, tmp_shared, specs.tol, &mae_shared);
        bool ok_p = approx_equal_img(tmp_cpu, tmp_pipeline, specs.tol, &mae_pipeline);
        bool ok = ok_s && ok_h && ok_p;

        if (!ok) {
            std::printf("[ERR] итерация %3zu: MAE simple=%.3e shared=%.3e pipeline=%.3e\n",
                j + 1, mae_simple, mae_shared, mae_pipeline);
        }
    }

    // ---------- Сохранение результата ----------
    if (!save_jpeg_from_rgba_float(out_path, tmp_cpu, (int)P.outW, (int)P.outH, 92))
    {
        std::fprintf(stderr, "[ERR] Не удалось сохранить %s\n", out_path.c_str());
        return 1;
    }
    std::printf("[INFO] Результат сохранён: %s (%zux%zu)\n", out_path.c_str(), P.outW, P.outH);

    sycl::free(d_buf, q);

    // ---------- Медианы ----------
    res.cpu_ms = median(cpu_ms);
    res.memcpy_ms = median(memcpy_ms);
    res.gpu_simple_ms = median(gpu_simple_ms);
    res.gpu_shared_ms = median(gpu_shared_ms);
    res.gpu_pipeline_ms = median(gpu_pipeline_ms);

    // ---------- Метрики ----------
    sycl::device cpu{ sycl::cpu_selector_v };
    MetricCalc metrics(res, specs, cpu, q.get_device());
    metrics.calculate();

    return 0;
}