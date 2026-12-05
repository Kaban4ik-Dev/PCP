#pragma once
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <iostream>
#include <iomanip>

// ============================================================================
//                      Параметры устройств CPU и GPU
// ============================================================================
struct DeviceSpecs
{
    // CPU
    float cpu_freq_hz = 1.3e9;      // Частота работы процессора, Гц
    float ram_bandwidth = 42.6;     // Пропускная способность ОЗУ, ГБ/с
    float cpu_cycles_per_add = 1.0; // Количество тактов на операцию сложения
    float cpu_cycles_per_mul = 4.0; // Количество тактов на операцию умножения
    float cpu_cycles_per_sqrt = 4.0;
    float cpu_cycles_per_div = 4.0;
    unsigned cpu_vector_size = 8;   // Размер вектора операции (AVX)

    // GPU
    float   gpu_core_freq_hz = 3.0e9;   // Частота работы ядра GPU, Гц
    float   vram_freq_hz = 28.0e9;      // Частота работы видеопамяти, Гц
    int     vram_bus_bytes = 16;        // Ширина шины GPU, Байт
    bool    is_uma = false;             // Флаг наличия интегрированной графики

    // PCIe
    float pcie_expected_gbps = 7.0;   // Скорость работы шины PCIe, ГБ/с

    // Допустимая точность вычислений
    unsigned tol = 2;
};

// Структура результатов одной серии замеров
struct Results
{
    // Измеренные времена, мс
    float cpu_ms = 0.0;             // Последовательная реализация на CPU
    float gpu_simple_ms = 0.0;      // Простая реализация на GPU (только ядро)
    float gpu_shared_ms = 0.0;      // Оптимизированная реализация на GPU (только ядро)
    float gpu_pipeline_ms = 0.0;    // Конвейерная реализация на GPU (только ядро)
    float memcpy_ms = 0.0;          // Копирование памяти (DRAM -> VRAM/UMA)
};


// ============================================================================
//                      Класс рассчёта метрик
// ============================================================================
class MetricCalc
{
private:
    Results _r;
    DeviceSpecs _c;
    NBodyParams _nb_par;
    sycl::device _cpu;
    sycl::device _gpu;

public:

    // Конструктор и деструктор
    MetricCalc(Results r, DeviceSpecs c, NBodyParams nbp, const sycl::device& cpu, const sycl::device& gpu)
        : _r(std::move(r)), _c(std::move(c)), _nb_par(std::move(nbp)), _cpu(cpu), _gpu(gpu) {}

    ~MetricCalc() = default;

    // Функция рассчёта метрик
    void calculate()
    {
        // ------ Метрики по "Оценке реалистичности" ------

        // Размер данных в байтах
        int64_t data_size = _nb_par.iterations * _nb_par.N * sizeof(sycl::float3) * 2
                        + _nb_par.N * sizeof(sycl::float3) + _nb_par.N * sizeof(float);
        // Минимальное теоретическое время чтения из ОЗУ, мс
        double T_ram = (double)data_size / std::pow(2, 30) / (double)_c.ram_bandwidth * 1000.0;

        // Число пар (i, j) за всю симуляцию
        const double pairs = (double)_nb_par.iterations * (double)_nb_par.N * (double)_nb_par.N;

        // Операции на одну пару (compute_accel с двумя length — «честно»)
        const double adds_per_pair = 13.0;
        const double muls_per_pair = 15.0;

        // Операции integrate (на тело на итерацию)
        const double adds_per_integrate = 6.0;
        const double muls_per_integrate = 6.0;

        const double total_adds = pairs * adds_per_pair
            + (double)_nb_par.iterations * _nb_par.N * adds_per_integrate;
        const double total_muls = pairs * muls_per_pair
            + (double)_nb_par.iterations * _nb_par.N * muls_per_integrate;

        // Такты с учётом SIMD
        const double cycles = (total_adds * _c.cpu_cycles_per_add
            + total_muls * _c.cpu_cycles_per_mul)
            / (double)_c.cpu_vector_size;
        const double extra_cycles = pairs * (_c.cpu_cycles_per_sqrt + _c.cpu_cycles_per_div);
        // Минимальное теоретическое время вычислений на CPU, мс
        double T_calc = (cycles + extra_cycles) / (double)_c.cpu_freq_hz * 1000.0;
        // Общее теоретическое время работы процессора
        double T_cpu_theor = T_ram + T_calc;

        // Параметры параллелизации GPU
        size_t cu = _gpu.get_info<sycl::info::device::max_compute_units>();
        auto sgs = _gpu.get_info<sycl::info::device::sub_group_sizes>();
        int sg = *std::min_element(sgs.begin(), sgs.end());
        // Минимальное теоретическое время копирования в видеопамять
        double T_vram = (_c.is_uma) ? T_ram : data_size / ((double)_c.vram_bus_bytes * _c.vram_freq_hz);
        // Количество итераций на GPU
        int64_t gpu_num_iter = _nb_par.iterations * _nb_par.N * _nb_par.N / (cu * sg);
        // Минимальное теоретическое время работы GPU, нс
        double T_gpu_theor = (double)gpu_num_iter * 1000.0 * 1000.0 * 1000.0 / _c.gpu_core_freq_hz;


        // ------ Метрики по "Вычислительной интенсивности" ------

        // FLOP на одну пару (compute_accel): 9 add + 9 mul = 18
        // 1 div + 1 sqrt
        const int64_t flops_per_pair = 18 + 4 + 4;
        // FLOP на integrate: 6 add + 6 mul = 12
        const int64_t flops_per_integrate = 12;

        // Количество операций (FLOP)
        int64_t flops = pairs * flops_per_pair
            + (int64_t)_nb_par.iterations * _nb_par.N * flops_per_integrate;
        // Количество обращений к памяти (байт)
        int64_t mops = pairs * 16
            + (int64_t)_nb_par.iterations * _nb_par.N * (12 + 4 + 12 + 12 + 12);
        // Вычислительная интенсивность, flops/байт
        double CI = (double)flops / mops;

        // Потолок памяти CPU, Gflops
        double cpu_mem_ceil = CI * _c.ram_bandwidth;
        
        auto cus_c = _cpu.get_info<sycl::info::device::max_compute_units>();      // Количество ядер
        auto freq_c = _cpu.get_info<sycl::info::device::max_clock_frequency>();   // Частота работы, МГц
        auto sgs_c = _cpu.get_info<sycl::info::device::sub_group_sizes>();        // Размер группы для операций
        int sg_c = *std::max_element(sgs_c.begin(), sgs_c.end());                 // для CPU берётся МАКС
        // Потолок вычислений CPU, flops
        double cpu_calc_ceil = 2 * cus_c * sg_c * freq_c * 1e6 / std::pow(2, 30);

        // Потолок памяти GPU, Gflops
        double gpu_mem_ceil = (_c.is_uma) ? cpu_mem_ceil : CI * _c.vram_bus_bytes * _c.vram_freq_hz / std::pow(2, 30);
        
        auto cus_g = _gpu.get_info<sycl::info::device::max_compute_units>();      // Количество ядер
        auto freq_g = _gpu.get_info<sycl::info::device::max_clock_frequency>();   // Частота работы, МГц
        auto sgs_g = _gpu.get_info<sycl::info::device::sub_group_sizes>();        // Размер группы для операций
        int sg_g = *std::min_element(sgs_g.begin(), sgs_g.end());                 // для GPU берётся МИН
        // Потолок вычислений GPU, Gflops
        double gpu_calc_ceil = 2 * cus_g * sg_g * freq_g * 1e6 / std::pow(2, 30);


        // ------ Вывод метрик ------
        std::cout << "\n===================================================\n";
        std::cout << "\n    Ускорение    |   cpu_ms   | gpu_simple_ms\n";
        std::cout << "  gpu_shared_ms  | " << std::fixed << std::setprecision(3)
            << std::setw(10) << (_r.cpu_ms / _r.gpu_shared_ms) << " | "
            << std::setw(10) << (_r.gpu_simple_ms / _r.gpu_shared_ms) << "\n";
        std::cout << " gpu_pipeline_ms | " << std::fixed << std::setprecision(3)
            << std::setw(10) << (_r.cpu_ms / _r.gpu_pipeline_ms) << " | "
            << std::setw(10) << (_r.gpu_simple_ms / _r.gpu_pipeline_ms) << "\n";

        std::cout << "\n===================== МЕТРИКИ =====================\n";
        std::cout << "V (объём входных и выходных данных) = " << std::fixed << std::setprecision(3)
            << ((double)data_size / 1024.0 / 1024.0) << " МБ\n";

        std::cout << "\n--- CPU ---\n";
        std::cout << std::left << std::setw(12) << "T_read(теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_ram << " мс\n";
        std::cout << std::left << std::setw(12) << "T_comp(теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_calc << " мс\n";
        std::cout << std::left << std::setw(12) << "T_cpu (теор)" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << T_cpu_theor << " мс\n";
        std::cout << std::left << std::setw(12) << "Измерено" << " = " << std::fixed << std::setprecision(4) << std::setw(6) << _r.cpu_ms << " мс\n";

        std::cout << "\n--- GPU " << (_c.is_uma ? "(UMA)" : "(VRAM)") << " ---\n";
        std::cout << std::left << std::setw(20) << "Скорость шины (теор)" << " = " << std::fixed << std::setprecision(1) << std::setw(6)
            << (_c.is_uma ? _c.ram_bandwidth : _c.pcie_expected_gbps) << " ГБ/с\n";
        std::cout << std::left << std::setw(20) << "Скорость копирования" << " = " << std::fixed << std::setprecision(3) << std::setw(6)
            << ((double)data_size / ((double)_r.memcpy_ms / 1000.0) / std::pow(2, 30)) << " ГБ/с\n";
        std::cout << std::left << std::setw(20) << "Количество итераций" << " = " << std::setw(6) << gpu_num_iter << "\n";
        std::cout << std::left << std::setw(20) << "T_gpu (теор)" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << T_gpu_theor << " нс\n";
        std::cout << std::left << std::setw(20) << "T_mem" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.memcpy_ms << " мс\n";
        std::cout << std::left << std::setw(20) << "T_simple" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_simple_ms << " мс\n";
        std::cout << std::left << std::setw(20) << "T_shared" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_shared_ms << " мс\n";
        std::cout << std::left << std::setw(20) << "T_pipeline" << " = " << std::fixed << std::setprecision(3) << std::setw(6) << _r.gpu_pipeline_ms << " мс\n";

        std::cout << "\n--- Вычислительная интенсивность ---\n";
        std::cout << std::left << std::setw(23) << "CI" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << CI << " FLOP/байт\n";
        std::cout << std::left << std::setw(23) << "Потолок памяти CPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << cpu_mem_ceil << " GFLOP/байт\n";
        std::cout << std::left << std::setw(23) << "Потолок вычислений CPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << cpu_calc_ceil << " GFLOP/байт\n";
        std::cout << std::left << std::setw(23) << "Потолок памяти GPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << gpu_mem_ceil << " GFLOP/байт\n";
        std::cout << std::left << std::setw(23) << "Потолок вычислений GPU" << " = " << std::fixed << std::setprecision(4) << std::setw(10) << gpu_calc_ceil << " GFLOP/байт\n";
        std::cout << "===================================================\n";
    }
};
