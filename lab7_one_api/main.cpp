#include <sycl/sycl.hpp>
#include <vector>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "nbody_common.h"
#include "nbody_cpu.h"
#include "nbody_gpu_simple.h"
#include "nbody_gpu_shared.h"
#include "nbody_gpu_pipeline.h"
#include "visualization.h"
#include "config_loader.h"
#include "metrics.h"

// Функция выбора подходящего графического устройства
sycl::device pick_device()
{
    // Проверка существования GPU
    try {
        auto gpu = sycl::device{ sycl::gpu_selector_v };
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
            std::exit(1);
        }
    }
}



// ============================================
// ===      Основная функция программы      ===
// ============================================
int main()
{
    setlocale(LC_ALL, "RU");

    // Результаты работы
    Results res;
    // Параметры задачи
    NBodyParams nb_par;
    // Параметры системы
    DeviceSpecs specs;

    // Загрузка файла конфигурации
    cfg::load_config("config.ini", specs, nb_par);

    std::printf("Количество тел: %zu, Временной шаг: %.3f\n", nb_par.N, nb_par.dt);
    std::printf("Квадрат параметра смягчения: %.3f, Гравитационная постоянная: %.8f\n", nb_par.soft_sq, nb_par.G);
    std::printf("Число шагов: %zu\n", nb_par.iterations);

    const size_t N = nb_par.N;                      // Количество тел
    const size_t frames = nb_par.iterations + 1;    // Количество кадров

    // Начальные условия
    std::vector<sycl::float3> X0(N), V0(N);
    std::vector<float>        M(N);
    init_bodies(X0, V0, M, N);

    // Для каждой реализации свой массив всех кадров
    std::vector<sycl::float3> Xall_cpu(frames * N);
    std::vector<sycl::float3> Xall_simple(frames * N);
    std::vector<sycl::float3> Xall_shared(frames * N);
    std::vector<sycl::float3> Xall_pipeline(frames * N);

    // Очередь sycl с профилированием
    sycl::queue q{ pick_device(), { sycl::property::queue::in_order{},
                                sycl::property::queue::enable_profiling{} } };

    // ---------- CPU ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_cpu.data(), X0.data(), N * sizeof(sycl::float3));
        res.cpu_ms = nbody_cpu(nb_par, Xall_cpu.data(), V.data(), M.data());
    }

    // ---------- Замер memcpy ----------
    {
        // Полный объём обмена
        const size_t h2d_bytes = N * sizeof(sycl::float3)   // X0
            + N * sizeof(sycl::float3)   // V0
            + N * sizeof(float);         // M
        const size_t d2h_bytes = frames * N * sizeof(sycl::float3);

        sycl::float3* d_x = sycl::malloc_device<sycl::float3>(N, q);
        sycl::float3* d_v = sycl::malloc_device<sycl::float3>(N, q);
        float* d_m = sycl::malloc_device<float>(N, q);
        sycl::float3* d_all = sycl::malloc_device<sycl::float3>(frames * N, q);


        // Временный буфер только для замера D2H
        std::vector<sycl::float3> h_scratch(frames * N);

        // Прогрев
        q.memcpy(d_x, X0.data(), N * sizeof(sycl::float3));
        q.memcpy(d_v, V0.data(), N * sizeof(sycl::float3));
        q.memcpy(d_m, M.data(), N * sizeof(float));
        q.memcpy(h_scratch.data(), d_all, d2h_bytes);   // было Xall_cpu.data()
        q.wait();

        auto t0 = std::chrono::steady_clock::now();
        q.memcpy(d_x, X0.data(), N * sizeof(sycl::float3));
        q.memcpy(d_v, V0.data(), N * sizeof(sycl::float3));
        q.memcpy(d_m, M.data(), N * sizeof(float));
        q.memcpy(h_scratch.data(), d_all, d2h_bytes);   // было Xall_cpu.data()
        q.wait();
        auto t1 = std::chrono::steady_clock::now();

        res.memcpy_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    }

    // ---------- GPU simple ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_simple.data(), X0.data(), N * sizeof(sycl::float3));
        res.gpu_simple_ms = nbody_gpu_simple(q, nb_par, Xall_simple.data(), V.data(), M.data());
    }

    // ---------- GPU shared ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_shared.data(), X0.data(), N * sizeof(sycl::float3));
        res.gpu_shared_ms = nbody_gpu_shared(q, nb_par, Xall_shared.data(), V.data(), M.data());
    }

    // ---------- GPU pipeline ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_pipeline.data(), X0.data(), N * sizeof(sycl::float3));
        res.gpu_pipeline_ms = nbody_gpu_pipeline(q, nb_par, Xall_pipeline.data(), V.data(), M.data());
    }

    // ---------- Метрики ----------
    {
        sycl::device cpu{ sycl::cpu_selector_v };
        MetricCalc metrics(res, specs, nb_par, cpu, q.get_device());
        metrics.calculate();
    }
    auto radius = [&](const std::vector<sycl::float3>& X, size_t f) {
        double cx = 0, cy = 0, cz = 0, r = 0;
        for (size_t i = 0; i < N; ++i) { auto p = X[f * N + i]; cx += p.x(); cy += p.y(); cz += p.z(); }
        cx /= N; cy /= N; cz /= N;
        for (size_t i = 0; i < N; ++i) {
            auto p = X[f * N + i];
            double dx = p.x() - cx, dy = p.y() - cy, dz = p.z() - cz;
            r += dx * dx + dy * dy + dz * dz;
        }
        return std::sqrt(r / N);
    };
    for (size_t f : { size_t(0), size_t(1), frames / 2, frames - 1 })
        std::printf("frame %zu: cpu=%.3f simple=%.3f shared=%.3f pipeline=%.3f\n", f,
            radius(Xall_cpu, f), radius(Xall_simple, f), radius(Xall_shared, f), radius(Xall_pipeline, f));

    auto maxdiff = [&](const std::vector<sycl::float3>& X) {
        float d = 0;
        for (size_t k = 0; k < frames * N; ++k)
            d = std::max(d, (float)sycl::length(X[k] - Xall_cpu[k]));
        return d;
    };
    std::printf("max diff vs CPU: simple=%g shared=%g pipeline=%g\n",
        maxdiff(Xall_simple), maxdiff(Xall_shared), maxdiff(Xall_pipeline));
    // ---------- Визуализация ----------
    visualize(720, 720, Xall_pipeline, N, frames, 10);

    return 0;
}
