#pragma once

#include "tensor_product_kernels.cuh"

namespace sfem {
namespace codegen {

// sum_q sum_{i <= j} d_i(phi_a)(q) d_j(phi_a)(q) m[q][o][ij] added to out[a][o], one direction at a time. Along a
// direction a pair of derivatives meets the square of the 1D basis functions, their product with the
// derivatives or the square of those: 0, 1 or 2 derivatives.
//
//   m[(q * NO + o) * NP + ij],  the pairs in the order (0, 0), (0, 1), .., (1, 1), ..

template <typename s_t, int NQ1, int NS1>
static __host__ __device__ __forceinline__ void squares_1d(const s_t *const RSTR shape_1d, const s_t *const RSTR grad_1d, s_t (&square)[3][NQ1 * NS1]) {
  for (int i = 0; i < NQ1 * NS1; ++i) {
    square[0][i] = shape_1d[i] * shape_1d[i];
    square[1][i] = shape_1d[i] * grad_1d[i];
    square[2][i] = grad_1d[i] * grad_1d[i];
  }
}

template <typename s_t, int NQ, int NS, int NO>
static __host__ __device__ __forceinline__ void tensor_diagonal_3d(
    const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t (*const RSTR m),
    s_t *const RSTR out_streams[NS * NO]) {
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static constexpr int NP = 6;
  static constexpr int along[NP][3] = {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
  s_t square[3][NQ1 * NS1];
  squares_1d<s_t, NQ1, NS1>(shape_1d, grad_1d, square);
  for (int o = 0; o < NO; ++o) {
    s_t in_y[3][NQ1 * NS1 * NS1];
    for (int d = 0; d < 3; ++d) {
      for (int i = 0; i < NQ1 * NS1 * NS1; ++i) {
        {
          in_y[d][i] = s_t(0);
        }
      }
    }
    for (int p = 0; p < NP; ++p) {
      for (int qz = 0; qz < NQ1; ++qz) {
        for (int qy = 0; qy < NQ1; ++qy) {
          for (int sx = 0; sx < NS1; ++sx) {
            s_t in_x;
            {
              in_x = s_t(0);
            }
            for (int qx = 0; qx < NQ1; ++qx) {
              const s_t w = square[along[p][0]][qx * NS1 + sx];
              const int at_q = ((qx + NQ1 * (qy + NQ1 * qz)) * NO + o) * NP + p;
              {
                in_x += w * m[at_q];
              }
            }
            for (int sy = 0; sy < NS1; ++sy) {
              const s_t w = square[along[p][1]][qy * NS1 + sy];
              const int to = (qz * NS1 + sy) * NS1 + sx;
              {
                in_y[along[p][2]][to] += w * in_x;
              }
            }
          }
        }
      }
    }
    for (int sz = 0; sz < NS1; ++sz) {
      for (int i = 0; i < NS1 * NS1; ++i) {
        s_t *const RSTR out = out_streams[(sz * NS1 * NS1 + i) * NO + o];
        for (int qz = 0; qz < NQ1; ++qz) {
          const s_t w0 = square[0][qz * NS1 + sz];
          const s_t w1 = square[1][qz * NS1 + sz];
          const s_t w2 = square[2][qz * NS1 + sz];
          const int from = qz * NS1 * NS1 + i;
          {
            out[0] += w0 * in_y[0][from] + w1 * in_y[1][from] + w2 * in_y[2][from];
          }
        }
      }
    }
  }
}

template <typename s_t, int NQ, int NS, int NO>
static __host__ __device__ __forceinline__ void tensor_diagonal_2d(
    const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t (*const RSTR m),
    s_t *const RSTR out_streams[NS * NO]) {
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static constexpr int NP = 3;
  s_t square[3][NQ1 * NS1];
  squares_1d<s_t, NQ1, NS1>(shape_1d, grad_1d, square);
  for (int o = 0; o < NO; ++o) {
    for (int qy = 0; qy < NQ1; ++qy) {
      for (int sx = 0; sx < NS1; ++sx) {
        // The pair (0, 0) has both derivatives along x, (0, 1) one and (1, 1) none.
        s_t in_x[NP];
        for (int p = 0; p < NP; ++p) {
          {
            in_x[p] = s_t(0);
          }
          for (int qx = 0; qx < NQ1; ++qx) {
            const s_t w = square[2 - p][qx * NS1 + sx];
            const int at_q = ((qx + NQ1 * qy) * NO + o) * NP + p;
            {
              in_x[p] += w * m[at_q];
            }
          }
        }
        for (int sy = 0; sy < NS1; ++sy) {
          const s_t w0 = square[0][qy * NS1 + sy];
          const s_t w1 = square[1][qy * NS1 + sy];
          const s_t w2 = square[2][qy * NS1 + sy];
          s_t *const RSTR out = out_streams[(sy * NS1 + sx) * NO + o];
          {
            out[0] += w0 * in_x[0] + w1 * in_x[1] + w2 * in_x[2];
          }
        }
      }
    }
  }
}

}  // namespace codegen
}  // namespace sfem
