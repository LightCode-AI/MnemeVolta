// SPDX-License-Identifier: Apache-2.0
// Included from volta_attention.cu after select_score_kernel.

// Keep the 16x16x16 WMMA, the eight consecutive K steps and ReLU/sum
// operation order identical to select_score_kernel. Stage many tiles' queries
// and keys once per CTA instead of loading them separately in each warp.
template <int QTiles, int KTiles, int Warps>
__global__ void select_score_tiled(const __half* __restrict__ q_index,
                                   const __half* __restrict__ pool, int start, int rows,
                                   int groups, float* __restrict__ keys) {
  namespace w = nvcuda::wmma;
  constexpr int tile = 16, q_rows = tile * QTiles, k_rows = tile * KTiles;
  constexpr int pitch = kIndexDim + 8, vector_halves = 8;
  constexpr int tiles_per_warp = QTiles * KTiles / Warps;
  static_assert(QTiles * KTiles % Warps == 0 && kIndexHeads == 4);
  union Shared {
    struct {
      alignas(32) __half query[q_rows * pitch];
      alignas(32) __half key[k_rows * pitch];
    } staging;
    alignas(32) float dots[Warps][tile * tile];
  };
  __shared__ Shared smem;
  const int row0 = blockIdx.x * (q_rows / kIndexHeads);
  const int group0 = blockIdx.y * k_rows;
  const int tid = threadIdx.x, warp = tid / kWarp, lane = tid % kWarp;
  constexpr int vectors = kIndexDim / vector_halves;
  for (int j = tid; j < q_rows * vectors; j += Warps * kWarp) {
    const int h = j / vectors, d = (j % vectors) * vector_halves;
    const int abs = row0 * kIndexHeads + h;
    *reinterpret_cast<int4*>(smem.staging.query + h * pitch + d) = abs < rows * kIndexHeads
        ? *reinterpret_cast<const int4*>(q_index + abs * kIndexDim + d) : make_int4(0, 0, 0, 0);
  }
  for (int j = tid; j < k_rows * vectors; j += Warps * kWarp) {
    const int g = j / vectors, d = (j % vectors) * vector_halves;
    const int abs = group0 + g;
    *reinterpret_cast<int4*>(smem.staging.key + g * pitch + d) = abs < groups
        ? *reinterpret_cast<const int4*>(pool + abs * kIndexDim + d) : make_int4(0, 0, 0, 0);
  }
  __syncthreads();

  w::fragment<w::accumulator, tile, tile, tile, float> acc[tiles_per_warp];
#pragma unroll
  for (int i = 0; i < tiles_per_warp; ++i) w::fill_fragment(acc[i], 0.0f);
#pragma unroll
  for (int d = 0; d < kIndexDim; d += tile) {
#pragma unroll
    for (int i = 0; i < tiles_per_warp; ++i) {
      const int index = warp * tiles_per_warp + i;
      w::fragment<w::matrix_a, tile, tile, tile, __half, w::row_major> a;
      w::fragment<w::matrix_b, tile, tile, tile, __half, w::col_major> b;
      w::load_matrix_sync(a, smem.staging.query + (index / KTiles) * tile * pitch + d, pitch);
      w::load_matrix_sync(b, smem.staging.key + (index % KTiles) * tile * pitch + d, pitch);
      w::mma_sync(acc[i], a, b, acc[i]);
    }
  }
  // Every warp has finished reading the staging data before writing its dots.
  __syncthreads();
#pragma unroll
  for (int i = 0; i < tiles_per_warp; ++i) {
    const int index = warp * tiles_per_warp + i;
    w::store_matrix_sync(smem.dots[warp], acc[i], tile, w::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int j = lane; j < tile * (tile / kIndexHeads); j += kWarp) {
      const int row = row0 + (index / KTiles) * (tile / kIndexHeads) + j / tile;
      const int group = group0 + (index % KTiles) * tile + j % tile;
      if (row < rows && group < groups) {
        float score = 0.0f;
        if (group < (start + row + 1) / kIndexGroup) {
#pragma unroll
          for (int h = 0; h < kIndexHeads; ++h) {
            score += fmaxf(0.0f, smem.dots[warp][((j / tile) * kIndexHeads + h) * tile + j % tile]);
          }
          score *= rsqrtf(static_cast<float>(kIndexDim));
        } else {
          score = -CUDART_INF_F;
        }
        keys[std::size_t(row) * groups + group] = score;
      }
    }
    __syncwarp();
  }
}

template <int QTiles, int KTiles, int Warps>
void launch_select_score_tiled(const __half* q_index, const __half* pool, int start,
                               int rows, int groups, float* keys, cudaStream_t stream) {
  constexpr int q = 4 * QTiles, k = 16 * KTiles;
  select_score_tiled<QTiles, KTiles, Warps>
      <<<dim3((rows + q - 1) / q, (groups + k - 1) / k), Warps * kWarp, 0, stream>>>(
          q_index, pool, start, rows, groups, keys);
}

// Opt-in wider CTA tile. The 16x16x16 WMMA, per-output accumulation order,
// ReLU sum and scaling are unchanged; only how outputs share staged operands
// across warps changes. Dynamic shared memory avoids changing the 48 KiB
// static limit of the established variants.
template <int QTiles, int KTiles, int Warps>
__global__ void select_score_tiled_wide(const __half* __restrict__ q_index,
                                        const __half* __restrict__ pool, int start, int rows,
                                        int groups, float* __restrict__ keys) {
  namespace w = nvcuda::wmma;
  constexpr int tile = 16, q_rows = tile * QTiles, k_rows = tile * KTiles;
  constexpr int pitch = kIndexDim + 8, vector_halves = 8;
  constexpr int tiles_per_warp = QTiles * KTiles / Warps;
  static_assert(QTiles * KTiles % Warps == 0 && kIndexHeads == 4);
  union Shared {
    struct {
      alignas(32) __half query[q_rows * pitch];
      alignas(32) __half key[k_rows * pitch];
    } staging;
    alignas(32) float dots[Warps][tile * tile];
  };
  extern __shared__ __align__(32) unsigned char shared_raw[];
  Shared& smem = *reinterpret_cast<Shared*>(shared_raw);
  const int row0 = blockIdx.x * (q_rows / kIndexHeads);
  const int group0 = blockIdx.y * k_rows;
  const int tid = threadIdx.x, warp = tid / kWarp, lane = tid % kWarp;
  constexpr int vectors = kIndexDim / vector_halves;
  for (int j = tid; j < q_rows * vectors; j += Warps * kWarp) {
    const int h = j / vectors, d = (j % vectors) * vector_halves;
    const int abs = row0 * kIndexHeads + h;
    *reinterpret_cast<int4*>(smem.staging.query + h * pitch + d) = abs < rows * kIndexHeads
        ? *reinterpret_cast<const int4*>(q_index + abs * kIndexDim + d) : make_int4(0, 0, 0, 0);
  }
  for (int j = tid; j < k_rows * vectors; j += Warps * kWarp) {
    const int g = j / vectors, d = (j % vectors) * vector_halves;
    const int abs = group0 + g;
    *reinterpret_cast<int4*>(smem.staging.key + g * pitch + d) = abs < groups
        ? *reinterpret_cast<const int4*>(pool + abs * kIndexDim + d) : make_int4(0, 0, 0, 0);
  }
  __syncthreads();

  w::fragment<w::accumulator, tile, tile, tile, float> acc[tiles_per_warp];
#pragma unroll
  for (int i = 0; i < tiles_per_warp; ++i) w::fill_fragment(acc[i], 0.0f);
#pragma unroll
  for (int d = 0; d < kIndexDim; d += tile) {
#pragma unroll
    for (int i = 0; i < tiles_per_warp; ++i) {
      const int index = warp * tiles_per_warp + i;
      w::fragment<w::matrix_a, tile, tile, tile, __half, w::row_major> a;
      w::fragment<w::matrix_b, tile, tile, tile, __half, w::col_major> b;
      w::load_matrix_sync(a, smem.staging.query + (index / KTiles) * tile * pitch + d, pitch);
      w::load_matrix_sync(b, smem.staging.key + (index % KTiles) * tile * pitch + d, pitch);
      w::mma_sync(acc[i], a, b, acc[i]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < tiles_per_warp; ++i) {
    const int index = warp * tiles_per_warp + i;
    w::store_matrix_sync(smem.dots[warp], acc[i], tile, w::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int j = lane; j < tile * (tile / kIndexHeads); j += kWarp) {
      const int row = row0 + (index / KTiles) * (tile / kIndexHeads) + j / tile;
      const int group = group0 + (index % KTiles) * tile + j % tile;
      if (row < rows && group < groups) {
        float score = 0.0f;
        if (group < (start + row + 1) / kIndexGroup) {
#pragma unroll
          for (int h = 0; h < kIndexHeads; ++h) {
            score += fmaxf(0.0f, smem.dots[warp][((j / tile) * kIndexHeads + h) * tile + j % tile]);
          }
          score *= rsqrtf(static_cast<float>(kIndexDim));
        } else {
          score = -CUDART_INF_F;
        }
        keys[std::size_t(row) * groups + group] = score;
      }
    }
    __syncwarp();
  }
}

template <int QTiles, int KTiles, int Warps>
bool launch_select_score_tiled_wide(const __half* q_index, const __half* pool, int start,
                                    int rows, int groups, float* keys, cudaStream_t stream) {
  constexpr int pitch = kIndexDim + 8;
  constexpr std::size_t staging =
      std::size_t(QTiles + KTiles) * 16 * pitch * sizeof(__half);
  constexpr std::size_t partials = std::size_t(Warps) * 16 * 16 * sizeof(float);
  constexpr std::size_t smem_bytes = staging > partials ? staging : partials;
  static const cudaError_t configured = cudaFuncSetAttribute(
      select_score_tiled_wide<QTiles, KTiles, Warps>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (configured != cudaSuccess) return false;
  constexpr int q = 4 * QTiles, k = 16 * KTiles;
  select_score_tiled_wide<QTiles, KTiles, Warps>
      <<<dim3((rows + q - 1) / q, (groups + k - 1) / k), Warps * kWarp, smem_bytes, stream>>>(
          q_index, pool, start, rows, groups, keys);
  return true;
}
