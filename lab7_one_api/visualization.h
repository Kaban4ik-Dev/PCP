#pragma once
#include "nbody_common.h"

#define SDL_MAIN_HANDLED
#include <SDL2/SDL.h>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

// Функция визуализации
// width/height - параметры окна
// X_all        - массив координат всех тел в каждом кадре
// N            - количество тел
// frames       - количество кадров
// target_fps   - целевая частота кадров
inline void visualize(int width, int height, const std::vector<sycl::float3>& X_all, size_t N, size_t frames, int target_fps = 60)
{
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_VIDEO) != 0)
    {
        std::fprintf(stderr, "[SDL] Init error: %s\n", SDL_GetError());
        return;
    }

    SDL_Window* win = SDL_CreateWindow(
        "N-Body Simulation",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        width, height, SDL_WINDOW_SHOWN);
    if (!win) { std::fprintf(stderr, "[SDL] Window error: %s\n", SDL_GetError()); SDL_Quit(); return; }

    SDL_Renderer* ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) { std::fprintf(stderr, "[SDL] Renderer error: %s\n", SDL_GetError()); SDL_DestroyWindow(win); SDL_Quit(); return; }

    // ------------------------------------------------------------------
    // 1) Габариты облака по всем кадрам
    // ------------------------------------------------------------------
    float min_x = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();

    // Обнаружение максимального и минимального значений
    for (size_t f = 0; f < frames; ++f)
    {
        const sycl::float3* p = X_all.data() + f * N;
        for (size_t i = 0; i < N; ++i)
        {
            float x = p[i].x();
            float y = p[i].y();
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
        }
    }

    // Защита от вырожденных случаев (пустой массив, все точки в одной точке)
    if (!std::isfinite(min_x) || !std::isfinite(max_x) ||
        !std::isfinite(min_y) || !std::isfinite(max_y))
    {
        min_x = max_x = min_y = max_y = 0.0f;
    }

    const float span_x = max_x - min_x;
    const float span_y = max_y - min_y;
    const float span = std::max(span_x, span_y);

    // Отступ по 5 % с каждой стороны окна
    const float margin_frac = 0.05f;
    const float usable = 1.0f - 2.0f * margin_frac;

    // Масштаб - самая длинная сторона облака должна занять usable от меньшей стороны окна
    const float scale = (span > 1e-12f)
        ? usable * (float)std::min(width, height) / span
        : 1.0f;

    // Центр облака (по bounding box)
    const float cloud_cx = 0.5f * (min_x + max_x);
    const float cloud_cy = 0.5f * (min_y + max_y);

    // Экранные координаты
    const float cx = (float)width * 0.5f - cloud_cx * scale;
    const float cy = (float)height * 0.5f + cloud_cy * scale;

    // ------------------------------------------------------------------
    // 2) Рендер-цикл
    // ------------------------------------------------------------------
    const Uint32 frame_ms = 1000u / (Uint32)target_fps;
    bool running = true;
    size_t frame = 0;

    while (running && frame < frames)
    {
        Uint32 t_frame0 = SDL_GetTicks();

        SDL_Event ev;
        while (SDL_PollEvent(&ev))
        {
            if (ev.type == SDL_QUIT) running = false;
            if (ev.type == SDL_KEYDOWN) {
                if (ev.key.keysym.sym == SDLK_ESCAPE) running = false;
                if (ev.key.keysym.sym == SDLK_SPACE)  frame = frames; // пропустить
            }
        }
        if (!running) break;

        SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
        SDL_RenderClear(ren);

        const sycl::float3* p = X_all.data() + frame * N;
        SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
        for (size_t i = 0; i < N; ++i)
        {
            int px = (int)(cx + p[i].x() * scale);
            int py = (int)(cy - p[i].y() * scale);
            if (px >= 0 && px < width && py >= 0 && py < height)
                SDL_RenderDrawPoint(ren, px, py);
        }

        SDL_RenderPresent(ren);

        if (frame % 10 == 0)
            std::printf("\r[VIS] frame %zu / %zu", frame, frames);

        ++frame;

        Uint32 elapsed = SDL_GetTicks() - t_frame0;
        if (elapsed < frame_ms) SDL_Delay(frame_ms - elapsed);
    }

    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    std::printf("\n[VIS] Closed at frame %zu / %zu\n", frame, frames);
}