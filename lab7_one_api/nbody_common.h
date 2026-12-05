#pragma once
#include <sycl/sycl.hpp>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>

// ============================================================
//                      Типы данных
// ============================================================

// Параметры симуляции
struct NBodyParams
{
    size_t  N = 4096;         // Количество тел
    float   dt = 0.01f;       // Временной шаг
    float   soft_sq = 0.01f;  // Квадрат параметра смягчения
    float   G = 5.0e-7f;      // Гравитационная постоянная
    size_t  iterations = 100; // Число шагов
};

// ============================================================
//          Инициализация тел (галактический диск)
//  Та же логика, что в методичке: вращение + шум.
// ============================================================
inline void init_bodies(std::vector<sycl::float3>& X, std::vector<sycl::float3>& V, std::vector<float>& M, size_t N)
{
    X.resize(N);
    V.resize(N);
    M.resize(N);
    for (int i = 0; i < N; ++i)
    {
        float x = (float)rand() / RAND_MAX * 100.0f - 50.0f;
        float y = (float)rand() / RAND_MAX * 100.0f - 50.0f;
        float z = (float)rand() / RAND_MAX * 100.0f - 50.0f;

        float mass = (float)rand() / RAND_MAX * 10.0f + 1.0f;

        const float speed = 0.3f;
        float vx = y * speed * 0.1f;
        float vy = -x * speed * 0.1f;
        float vz = 0.0f;

        const float noise = 0.1f;
        vx += (float)rand() / RAND_MAX * noise - noise * 0.5f;
        vy += (float)rand() / RAND_MAX * noise - noise * 0.5f;
        vz += (float)rand() / RAND_MAX * noise - noise * 0.5f;

        X[i] = sycl::float3(x, y, z);
        V[i] = sycl::float3(vx, vy, vz);
        M[i] = mass;
    }
}

// ============================================================
//      Общая функция расчёта силы для одного тела i
//  Используется во всех версиях (CPU / GPU simple / shared / pipeline).
// ============================================================
inline void compute_accel(const size_t i, const sycl::float3* X, sycl::float3& A, float* M, const size_t N, const float soft_sq, const float G)
{
    A = 0.0f;
    for (size_t j = 0; j < N; ++j)
    {
        sycl::float3 dpos = X[j] - X[i];
        const float dist = sycl::sqrt(sycl::length(dpos) * sycl::length(dpos) + soft_sq);
        const float s = M[j] * G / dist / dist / dist;
        A += dpos * s;
    }
}

// ============================================================
//   Интегрирование Эйлера для одного тела (используется везде)
// ============================================================
inline void integrate(sycl::float3& X, sycl::float3& V, const sycl::float3& A, const float dt)
{
    V += A * dt;
    X += V * dt;
}

// ============================================================
//   Копирование одного кадра (N тел) в общий массив всех кадров
//   X_all[(frame)*N + i] = X[i]
// ============================================================
//inline void write_frame(sycl::float3* X_all, size_t frame, size_t N,
//    const sycl::float3* X)
//{
//    std::memcpy(X_all + frame * N, X, N * sizeof(sycl::float3));
//}