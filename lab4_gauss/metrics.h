#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string.h>
#include <sycl/sycl.hpp>

#include "config_loader.h"

// Структура результатов одной серии замеров
struct Results {
  // Размер задачи (N = width * height * channels)
  size_t N = 0;         // Количество элементов float
  size_t elem_size = 0; // Размер одного элемента, байт

  // Измеренные времена, мс
  float cpu_ms = 0.0; // Последовательный фильтр Гаусса на CPU (1 поток)
  float gpu_naive_ms =
      0.0; // Наивный двухпроходный фильтр Гаусса на GPU (только ядра)
  float gpu_shared_ms =
      0.0; // Оптимизированный фильтр Гаусса на GPU с local memory (только ядра)
  float gpu_pipeline_ms =
      0.0;               // Конвейерный фильтр Гаусса на GPU (чанки с halo)
  float memcpy_ms = 0.0; // Копирование памяти (DRAM -> VRAM/UMA)
};

// ============================================================================
//                      Класс рассчёта метрик
// ============================================================================
class MetricCalc {
private:
  Results _r;
  DeviceSpecs _c;
  sycl::device _cpu;
  sycl::device _gpu;

public:
  // Конструктор и деструктор
  MetricCalc(Results r, DeviceSpecs c, const sycl::device &cpu,
             const sycl::device &gpu)
      : _r(std::move(r)), _c(std::move(c)), _cpu(cpu), _gpu(gpu) {}

  ~MetricCalc() = default;

  // Функция рассчёта метрик
void calculate() {
    // ------ Базовые параметры задачи ------
    const int K = 2 * _c.gaussian_radius + 1; // Размер ядра
    int64_t data_size = (int64_t)_r.N * (int64_t)_r.elem_size; // Размер данных в байтах
    
    // Трафик памяти для 2-проходного фильтра (чтение + запись temp + чтение temp + запись) = 4 прохода
    int64_t gpu_traffic_bytes = 4 * data_size; 

    // FLOPs: 2 прохода по K умножений и K-1 сложений на элемент -> ~ 4*K*N
    int64_t flops = (int64_t)4 * K * (int64_t)_r.N;
    // Обращения к памяти (байты)
    int64_t mops = (int64_t)4 * (int64_t)_r.N * (int64_t)sizeof(float);
    
    // Вычислительная интенсивность (FLOP/байт)
    double CI = (double)flops / mops;

    // ------ Пропускная способность (ГБ/с) ------
    // В конфиге ddr_bandwidth уже в ГБ/с. 
    // VRAM: шина (байт) * частота (ГГц) = ГБ/с
    double cpu_bw_gbs = _c.ddr_bandwidth; 
    double gpu_bw_gbs = _c.vram_bus_bytes * _c.vram_freq_ghz;
    double active_bw_gbs = _c.is_uma ? cpu_bw_gbs : gpu_bw_gbs;

    // ------ Теоретические пики (GFLOP/s) ------
    // CPU: частота (ГГц) * (1 / циклов на операцию)
    double cpu_calc_ceil = _c.cpu_freq_ghz * (1.0 / _c.cpu_cycles_per_op);
    // GPU: частота (ГГц) * операций за цикл
    double gpu_calc_ceil = _c.gpu_core_freq_ghz * _c.gpu_ops_per_cycle;

    // Потолки памяти (GFLOP/s) по модели Roofline: CI * Bandwidth(ГБ/с)
    double cpu_mem_ceil = CI * cpu_bw_gbs;
    double gpu_mem_ceil = CI * gpu_bw_gbs;

    // ------ Теоретические времена (мс) ------
    // 1. Время чтения из ОЗУ/VRAM (только передача данных)
    double T_ram_ms = (double)data_size / (cpu_bw_gbs * 1e9) * 1000.0;
    double T_vram_ms = _c.is_uma ? T_ram_ms : (double)data_size / (gpu_bw_gbs * 1e9) * 1000.0;

    // 2. Время вычислений (только арифметика)
    double T_cpu_calc_ms = (double)flops * _c.cpu_cycles_per_op / (_c.cpu_freq_ghz * 1e9) * 1000.0;
    double T_gpu_calc_ms = (double)flops / (gpu_calc_ceil * 1e9) * 1000.0;

    // 3. Время передачи данных на GPU (только арифметика на GPU, без учёта перекрытия)
    double T_gpu_mem_ms = (double)gpu_traffic_bytes / (gpu_bw_gbs * 1e9) * 1000.0;

    // 4. Итоговое теоретическое время (Roofline: берём максимум, т.к. Гаусс memory-bound)
    double T_cpu_theor = T_ram_ms + T_cpu_calc_ms;
    double T_gpu_theor = std::max(T_gpu_calc_ms, T_gpu_mem_ms);

    // ------ Вывод метрик ------
    std::cout << "\n===================================================\n";
    std::cout << "Ускорение    | cpu_ms | gpu_naive_ms\n";
    std::cout << "  gpu_shared_ms  | " << std::fixed << std::setprecision(3) << std::setw(6) << (_r.cpu_ms / _r.gpu_shared_ms) << " | " << std::setw(12) << (_r.gpu_naive_ms / _r.gpu_shared_ms) << "\n";
    std::cout << " gpu_pipeline_ms | " << std::fixed << std::setprecision(3) << std::setw(6) << (_r.cpu_ms / _r.gpu_pipeline_ms) << " | " << std::setw(12) << (_r.gpu_naive_ms / _r.gpu_pipeline_ms) << "\n";
    
    std::cout << "\n===================== МЕТРИКИ =====================\n";
    std::cout << "N = " << _r.N << ", размер элемента = " << sizeof(float) << " байт\n";
    std::cout << "V (объём данных) = " << std::fixed << std::setprecision(3) << ((double)data_size / 1e9) << " ГБ\n";
    
    std::cout << "\n--- CPU ---\n";
    std::cout << std::left << std::setw(20) << "T_read(теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_ram_ms << " мс\n";
    std::cout << std::left << std::setw(20) << "T_comp(теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_cpu_calc_ms << " мс\n";
    std::cout << std::left << std::setw(20) << "T_cpu (теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_cpu_theor << " мс\n";
    std::cout << std::left << std::setw(20) << "Измерено" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << _r.cpu_ms << " мс\n";
    
    std::cout << "\n--- GPU " << (_c.is_uma ? "(UMA)" : "(VRAM)") << " ---\n";
    std::cout << std::left << std::setw(25) << "Пропускная способность" << " = " << std::fixed << std::setprecision(1) << std::setw(6) << active_bw_gbs << " ГБ/с\n";
    std::cout << std::left << std::setw(25) << "Скорость копирования" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << ((double)data_size / (_r.memcpy_ms / 1000.0) / 1e9) << " ГБ/с\n";
    std::cout << std::left << std::setw(25) << "T_gpu вычисления (теор)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << T_gpu_calc_ms << " мс\n";
    std::cout << std::left << std::setw(25) << "T_gpu память (теор)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << T_gpu_mem_ms << " мс\n";
    std::cout << std::left << std::setw(25) << "T_gpu (теор, Roofline)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << T_gpu_theor << " мс\n";
    
    std::cout << std::left << std::setw(25) << "T_mem (измерено)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.memcpy_ms << " мс\n";
    std::cout << std::left << std::setw(25) << "T_naive (измерено)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_naive_ms << " мс\n";
    std::cout << std::left << std::setw(25) << "T_shared (измерено)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_shared_ms << " мс\n";
    std::cout << std::left << std::setw(25) << "T_pipeline (измерено)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_pipeline_ms << " мс\n";
    
    std::cout << "\n--- Вычислительная интенсивность (Roofline) ---\n";
    std::cout << std::left << std::setw(25) << "CI фильтра Гаусса" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << CI << " FLOP/байт\n";
    std::cout << std::left << std::setw(25) << "Потолок памяти CPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << cpu_mem_ceil << " GFLOP/s\n";
    std::cout << std::left << std::setw(25) << "Потолок вычислений CPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << cpu_calc_ceil << " GFLOP/s\n";
    std::cout << std::left << std::setw(25) << "Потолок памяти GPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << gpu_mem_ceil << " GFLOP/s\n";
    std::cout << std::left << std::setw(25) << "Потолок вычислений GPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << gpu_calc_ceil << " GFLOP/s\n";
    std::cout << "===================================================\n";
}
};
