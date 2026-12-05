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

    const size_t N = nb_par.N;
    const size_t frames = nb_par.iterations + 1;

    // Начальные условия (общие для всех реализаций)
    std::vector<sycl::float3> X0(N), V0(N);
    std::vector<float>        M(N);
    init_bodies(X0, V0, M, N);

    // Для каждой реализации — свой массив всех кадров
    std::vector<sycl::float3> Xall_cpu(frames * N);
    std::vector<sycl::float3> Xall_simple(frames * N);
    std::vector<sycl::float3> Xall_shared(frames * N);
    std::vector<sycl::float3> Xall_pipe(frames * N);

    // Основная очередь с профилированием
    sycl::queue q{ pick_device(), sycl::property::queue::enable_profiling() };

    // ---------- CPU ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_cpu.data(), X0.data(), N * sizeof(sycl::float3));
        res.cpu_ms = nbody_cpu(nb_par, Xall_cpu.data(), V.data(), M.data());
    }

    // ---------- Замер memcpy ----------
    const size_t all_bytes = frames * N * sizeof(sycl::float3);
    {
        sycl::float3* d = sycl::malloc_device<sycl::float3>(frames * N, q);
        // прогрев
        q.memcpy(d, Xall_cpu.data(), all_bytes).wait();
        auto t0 = std::chrono::steady_clock::now();
        q.memcpy(d, Xall_cpu.data(), all_bytes).wait();
        auto t1 = std::chrono::steady_clock::now();
        res.memcpy_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        sycl::free(d, q);
    }

    // ---------- GPU simple ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_simple.data(), X0.data(), N * sizeof(sycl::float3));
        try {
            res.gpu_simple_ms = nbody_gpu_simple(q, nb_par,
                Xall_simple.data(), V.data(), M.data());
        }
        catch (const sycl::exception& e) {
            std::cerr << "[ERR] gpu_simple: " << e.what() << "\n";
        }
    }

    // ---------- GPU shared ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_shared.data(), X0.data(), N * sizeof(sycl::float3));
        try {
            res.gpu_shared_ms = nbody_gpu_shared(q, nb_par,
                Xall_shared.data(), V.data(), M.data());
        }
        catch (const sycl::exception& e) {
            std::cerr << "[ERR] gpu_shared: " << e.what() << "\n";
        }
    }

    // ---------- GPU pipeline ----------
    {
        std::vector<sycl::float3> V = V0;
        std::memcpy(Xall_shared.data(), X0.data(), N * sizeof(sycl::float3));
        try {
            res.gpu_pipeline_ms = nbody_gpu_pipeline(q, nb_par,
                Xall_pipe.data(), V.data(), M.data(), 4);
        }
        catch (const sycl::exception& e) {
            std::cerr << "[ERR] gpu_pipeline: " << e.what() << "\n";
        }
    }

    // ---------- Метрики ----------
    {
        sycl::device cpu{ sycl::cpu_selector_v };
        MetricCalc metrics(res, specs, nb_par, cpu, q.get_device());
        metrics.calculate();
    }

    // ---------- Визуализация (shared — как оптимум) ----------
    visualize(720, 720, Xall_shared, N, frames, 10);

    return 0;
}