#pragma once
#include "nbody_common.h"

#define SDL_MAIN_HANDLED
#include <SDL2/SDL.h>
#include <cstring>
#include <vector>

// X_all: массив (frames) * N, кадр f Ч X_all[f*N .. f*N+N)
// frames = P.iterations + 1
inline void visualize(int width, int height,
    const std::vector<sycl::float3>& X_all,
    size_t N, size_t frames,
    int target_fps = 60)
{
    SDL_SetMainReady();
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::fprintf(stderr, "[SDL] Init error: %s\n", SDL_GetError());
        return;
    }

    SDL_Window* win = SDL_CreateWindow(
        "N-Body Simulation (all frames)",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        width, height, SDL_WINDOW_SHOWN);
    if (!win) { std::fprintf(stderr, "[SDL] Window error: %s\n", SDL_GetError()); SDL_Quit(); return; }

    SDL_Renderer* ren = SDL_CreateRenderer(
        win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) { std::fprintf(stderr, "[SDL] Renderer error: %s\n", SDL_GetError()); SDL_DestroyWindow(win); SDL_Quit(); return; }

    // √лобальный масштаб по ¬—≈ћ кадрам, чтобы картинка не Ђпрыгалаї
    auto compute_scale = [&]() {
        float max_r = 1.0f;
        for (size_t f = 0; f < frames; ++f) {
            const sycl::float3* p = X_all.data() + f * N;
            for (size_t i = 0; i < N; ++i) {
                float r = sycl::sqrt(p[i].x() * p[i].x() + p[i].y() * p[i].y());
                if (r > max_r) max_r = r;
            }
        }
        return (float)std::min(width, height) * 0.45f / max_r;
        };
    const float scale = compute_scale();
    const float cx = (float)width * 0.5f;
    const float cy = (float)height * 0.5f;

    const Uint32 frame_ms = 1000u / (Uint32)target_fps;
    bool running = true;
    size_t frame = 0;

    while (running && frame < frames)
    {
        Uint32 t_frame0 = SDL_GetTicks();

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) running = false;
            if (ev.type == SDL_KEYDOWN) {
                if (ev.key.keysym.sym == SDLK_ESCAPE) running = false;
                if (ev.key.keysym.sym == SDLK_SPACE) frame = frames; // пропустить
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