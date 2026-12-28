#pragma once

#include "kernel_math.cuh"
#include "macro_lattice.cuh"

namespace sfem {
namespace codegen {

// The nodal values of a trilinear element, nodes in lexicographic order, are combinations of eight modes: mode k is
// the sum of the values, each with a minus sign for every axis in k along which its node comes first.  Bit 0 of a
// node and of a mode is x, bit 1 is y and bit 2 is z.  A derivative at a point is
//
//   du/dx = (m1 + y m3 + z m5 + y z m7) / 4,   with x, y and z the point's place, in [-1, 1],
//
// and the transpose goes back the same way.  The rule has two points along each axis, all of the same weight.

template <typename s_t>
struct TrilinearPoint {
  s_t x, y, z;
  s_t weight;  // along one axis

  __device__ __forceinline__ explicit TrilinearPoint(const int q) : weight(s_t(0.5)) {
    const s_t at = s_t(0.57735026918962576451);
    x = q & 1 ? at : -at;
    y = q & 2 ? at : -at;
    z = q & 4 ? at : -at;
  }
};

// The combinations of eight numbers along the axes, in place: the sum of each two neighbours in the place of the
// first, and the second minus the first in that of the second.  Then the transpose.
template <typename s_t>
static __device__ __forceinline__ void sums_and_differences(s_t *const RSTR v) {
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
#pragma unroll
    for (int line = 0; line < 4; ++line) {
      const int below = line & ((1 << axis) - 1);
      const int k = 2 * (line - below) + below;
      const int next = k + (1 << axis);
      const s_t first = v[k], second = v[next];
      v[k] = first + second;
      v[next] = second - first;
    }
  }
}

template <typename s_t>
static __device__ __forceinline__ void transposed_sums_and_differences(s_t *const RSTR v) {
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
#pragma unroll
    for (int line = 0; line < 4; ++line) {
      const int below = line & ((1 << axis) - 1);
      const int k = 2 * (line - below) + below;
      const int next = k + (1 << axis);
      const s_t sum = v[k], difference = v[next];
      v[k] = sum - difference;
      v[next] = sum + difference;
    }
  }
}

// The modes over 4 of N numbers of the nodes, from number `first` on: modes[mode * N + number].  In single precision
// of the numbers less the first node's, which a gradient does not see; mode 0 is of no use there.
template <typename s_t, int NS, int N>
static __device__ __forceinline__ void trilinear_modes(const s_t *const (&in)[NS], const int first, s_t *const RSTR modes) {
#pragma unroll
  for (int c = 0; c < N; ++c) {
    s_t v[NS];
#pragma unroll
    for (int k = 0; k < NS; ++k) v[k] = sfem_less_first(in[k][first + c], in[0][first + c]);
    sums_and_differences(v);
#pragma unroll
    for (int k = 0; k < NS; ++k) modes[k * N + c] = s_t(0.25) * v[k];
  }
}

// The way back: `scale` times the transpose, added to N numbers of the nodes.
template <typename s_t, int NS, int N>
static __device__ __forceinline__ void add_trilinear_modes(const s_t scale, const s_t *const RSTR modes, s_t *const (&out)[NS]) {
#pragma unroll
  for (int c = 0; c < N; ++c) {
    s_t v[NS];
#pragma unroll
    for (int k = 0; k < NS; ++k) v[k] = scale * modes[k * N + c];
    transposed_sums_and_differences(v);
#pragma unroll
    for (int k = 0; k < NS; ++k) out[k][c] += v[k];
  }
}

// The gradient along the reference axes of a number, from its modes.
template <typename s_t>
static __device__ __forceinline__ void trilinear_gradient(const TrilinearPoint<s_t> &at, const s_t *const RSTR m, s_t *const RSTR to) {
  const s_t m37 = m[3] + at.z * m[7];
  to[0] = m[1] + at.z * m[5] + at.y * m37;
  to[1] = m[2] + at.z * m[6] + at.x * m37;
  to[2] = m[4] + at.y * m[6] + at.x * (m[5] + at.y * m[7]);
}

// The contractions of a block that is handed a point in the place of its tables: its streams are modes.

template <typename s_t, int NQ, int NS, int ND, int NC = ND>
static __device__ __forceinline__ void tensor_gradient_scalar(
    const TrilinearPoint<s_t> *const point,
    const TrilinearPoint<s_t> *const,
    const s_t *const RSTR streams[NS * NC],
    const int component,
    s_t *const RSTR gradient) {
  static_assert(NQ == 1 && NS == 8 && ND == 3, "a point of a trilinear element");
  s_t m[NS];
#pragma unroll
  for (int k = 0; k < NS; ++k) m[k] = *streams[k * NC + component];
  trilinear_gradient(*point, m, gradient);
}

template <typename s_t, int NQ, int NS, int ND, int NC = ND>
static __device__ __forceinline__ void tensor_gradient_contiguous_scalar(
    const TrilinearPoint<s_t> *const point,
    const TrilinearPoint<s_t> *const,
    const s_t *const RSTR modes,
    const int component,
    s_t *const RSTR gradient) {
  static_assert(NQ == 1 && NS == 8 && ND == 3, "a point of a trilinear element");
  s_t m[NS];
#pragma unroll
  for (int k = 0; k < NS; ++k) m[k] = modes[k * NC + component];
  trilinear_gradient(*point, m, gradient);
}

template <typename s_t, int NQ, int NS, int ND, int NC = ND>
static __device__ __forceinline__ void tensor_test_scalar(
    const TrilinearPoint<s_t> *const point,
    const TrilinearPoint<s_t> *const,
    const s_t *const RSTR flux,
    s_t *const RSTR out_streams[NS * NC],
    const int component) {
  static_assert(NQ == 1 && NS == 8 && ND == 3, "a point of a trilinear element");
  const TrilinearPoint<s_t> &at = *point;
  const s_t m3 = at.y * flux[0] + at.x * flux[1];
  *out_streams[1 * NC + component] += flux[0];
  *out_streams[2 * NC + component] += flux[1];
  *out_streams[3 * NC + component] += m3;
  *out_streams[4 * NC + component] += flux[2];
  *out_streams[5 * NC + component] += at.z * flux[0] + at.x * flux[2];
  *out_streams[6 * NC + component] += at.z * flux[1] + at.y * flux[2];
  *out_streams[7 * NC + component] += at.z * m3 + at.x * at.y * flux[2];
}

// sum_{i <= j} d_i(phi_a) d_j(phi_a) m[ij], the pairs in the order xx, xy, xz, yy, yz, zz, as modes over the nodes a.
template <typename s_t, int NQ, int NS, int NO>
static __device__ __forceinline__ void tensor_diagonal_3d(
    const TrilinearPoint<s_t> *const point,
    const TrilinearPoint<s_t> *const,
    const s_t (*const RSTR m),
    s_t *const RSTR out_streams[NS * NO]) {
  static_assert(NQ == 1 && NS == 8, "a point of a trilinear element");
  const s_t ninth = s_t(1) / s_t(9), sixth = s_t(1) / s_t(6), twelfth = s_t(1) / s_t(12), eighth = s_t(0.125);
  const s_t x = (*point).x, y = (*point).y, z = (*point).z;
  const s_t xy = x * y, xz = x * z, yz = y * z;
#pragma unroll
  for (int o = 0; o < NO; ++o) {
    const s_t xx = m[o * 6 + 0], yy = m[o * 6 + 3], zz = m[o * 6 + 5];
    const s_t of_xy = m[o * 6 + 1], of_xz = m[o * 6 + 2], of_yz = m[o * 6 + 4];
    *out_streams[0 * NO + o] += ninth * (xx + yy + zz) + twelfth * (xy * of_xy + xz * of_xz + yz * of_yz);
    *out_streams[1 * NO + o] += x * (sixth * (yy + zz) + eighth * yz * of_yz) + twelfth * (y * of_xy + z * of_xz);
    *out_streams[2 * NO + o] += y * (sixth * (xx + zz) + eighth * xz * of_xz) + twelfth * (x * of_xy + z * of_yz);
    *out_streams[3 * NO + o] += s_t(0.25) * xy * zz + twelfth * of_xy + eighth * (yz * of_xz + xz * of_yz);
    *out_streams[4 * NO + o] += z * (sixth * (xx + yy) + eighth * xy * of_xy) + twelfth * (x * of_xz + y * of_yz);
    *out_streams[5 * NO + o] += s_t(0.25) * xz * yy + twelfth * of_xz + eighth * (yz * of_xy + xy * of_yz);
    *out_streams[6 * NO + o] += s_t(0.25) * yz * xx + twelfth * of_yz + eighth * (xz * of_xy + xy * of_xz);
    *out_streams[7 * NO + o] += eighth * (z * of_xy + y * of_xz + x * of_yz);
  }
}

}  // namespace codegen
}  // namespace sfem
