#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sycl/sycl.hpp>
#include <vector>

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

inline size_t pipeline_block_size(size_t N, size_t chunk_size) {
  size_t CS = std::min(chunk_size, N);
  return (CS + TILE_SIZE - 1) / TILE_SIZE * TILE_SIZE;
}

inline void matmul_gpu_pipeline(sycl::queue &q, const float *h_A, const float *h_B, float *h_C,
                                size_t N, size_t chunk_size, float &ms) {
  auto t0 = std::chrono::steady_clock::now();

  // CS — сторона блока и шаг для всех упакованных буферов (кратно
  // TILE_SIZE)
  const size_t CS = pipeline_block_size(N, chunk_size);

  // Количество блоков по каждому измерению (округление вверх)
  const size_t nb = (N + CS - 1) / CS;
  const size_t block_elems = CS * CS;

  // Хостовые буферы: упакованный блок A, упакованный блок B, промежуточный блок C (все CS*CS
  // float)
  std::vector<float> h_Ablk(block_elems), h_Bblk(block_elems),
      h_Cblk(block_elems);

  // Буферы устройства: выделяются один раз (все CS*CS float)
  float *d_A = sycl::malloc_device<float>(block_elems, q);
  float *d_B = sycl::malloc_device<float>(block_elems, q);
  float *d_C = sycl::malloc_device<float>(block_elems, q);

  const size_t block_bytes = block_elems * sizeof(float);
  const size_t num_tiles = CS / TILE_SIZE;
  sycl::event copyA, copyB, prevKernel; // событие по умолчанию = уже завершено

  for (size_t bi = 0; bi < nb; ++bi) {             // block row of C
    for (size_t bj = 0; bj < nb; ++bj) {           // block column of C
      const size_t bm = std::min(CS, N - bi * CS); // real height of C block
      const size_t bn = std::min(CS, N - bj * CS); // real width of C block

      for (size_t bk = 0; bk < nb; ++bk) {            // K dimension
        const size_t bkk = std::min(CS, N - bk * CS); // real K depth

        // ---- Этап 2: упаковка с дополнением нулями (шаг строки = CS) ----
        // хостовые буферы всё ещё могут читаться предыдущими копиями H2D
        copyA.wait();
        copyB.wait();

        std::fill(h_Ablk.begin(), h_Ablk.end(), 0.0f);
        std::fill(h_Bblk.begin(), h_Bblk.end(), 0.0f);

        // A(bi,bk): bm строк x bkk столбцов
        for (size_t r = 0; r < bm; ++r) {
          const float *src = h_A + (bi * CS + r) * N + bk * CS;
          std::copy(src, src + bkk, h_Ablk.begin() + r * CS);
        }
        // B(bk,bj): bkk строк x bn столбцов
        for (size_t r = 0; r < bkk; ++r) {
          const float *src = h_B + (bk * CS + r) * N + bj * CS;
          std::copy(src, src + bn, h_Bblk.begin() + r * CS);
        }

        // ---- H2D: должен ждать предыдущее ядро (оно читает d_A/d_B) ----
        copyA = q.memcpy(d_A, h_Ablk.data(), block_bytes, prevKernel);
        copyB = q.memcpy(d_B, h_Bblk.data(), block_bytes, prevKernel);

        // ---- Тайловое ядро; первый шаг по K перезаписывает d_C, остальные накапливают
        // ----
        const bool accumulate = (bk > 0);
        prevKernel = q.submit([&](sycl::handler &h) {
          h.depends_on({copyA, copyB, prevKernel});
          sycl::local_accessor<float, 2> tileA({TILE_SIZE, TILE_SIZE}, h);
          sycl::local_accessor<float, 2> tileB({TILE_SIZE, TILE_SIZE}, h);

          h.parallel_for(
              sycl::nd_range<2>({CS, CS}, {TILE_SIZE, TILE_SIZE}),
              [=](sycl::nd_item<2> item) {
                const size_t gi = item.get_global_id(0);
                const size_t gj = item.get_global_id(1);
                const size_t li = item.get_local_id(0);
                const size_t lj = item.get_local_id(1);

                float sum = 0.0f;
                for (size_t t = 0; t < num_tiles; t++) {
                  tileA[li][lj] = d_A[gi * CS + (t * TILE_SIZE + lj)];
                  tileB[li][lj] = d_B[(t * TILE_SIZE + li) * CS + gj];
                  item.barrier(sycl::access::fence_space::local_space);

                  for (size_t k = 0; k < TILE_SIZE; k++)
                    sum += tileA[li][k] * tileB[k][lj];

                  item.barrier(sycl::access::fence_space::local_space);
                }
                d_C[gi * CS + gj] = accumulate ? d_C[gi * CS + gj] + sum : sum;
              });
        });
      }
      // ---- D2H готового блока C, затем распаковка допустимой части bm x bn
      // ----
      q.memcpy(h_Cblk.data(), d_C, block_bytes, prevKernel).wait();
      for (size_t r = 0; r < bm; ++r) {
        const float *src = h_Cblk.data() + r * CS;
        std::copy(src, src + bn, h_C + (bi * CS + r) * N + bj * CS);
      }
    }
  }

  q.wait();
  sycl::free(d_A, q);
  sycl::free(d_B, q);
  sycl::free(d_C, q);

  auto t1 = std::chrono::steady_clock::now();
  ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
}
