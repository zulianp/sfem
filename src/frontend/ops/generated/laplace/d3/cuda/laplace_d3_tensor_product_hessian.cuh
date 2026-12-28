#ifndef LAPLACE_D3_TENSOR_PRODUCT_HESSIAN_CUH
#define LAPLACE_D3_TENSOR_PRODUCT_HESSIAN_CUH
#include <math.h>
#include <stddef.h>
#if defined(__has_include)
#if __has_include("sfem_base.hpp")
#include "sfem_base.hpp"
#define SFEM_GENERATED_SCALAR_T
#endif
#endif
#include "kernel_math.cuh"
#include "tensor_product_kernels.cuh"
#include "tensor_product_diagonal.cuh"
#ifndef SFEM_RESTRICT
#define SFEM_RESTRICT __restrict__
#endif
#ifndef RSTR
#define RSTR SFEM_RESTRICT
#endif
#ifndef SFEM_GENERATED_SCALAR_T
#define SFEM_GENERATED_SCALAR_T
typedef double real_t;
typedef ptrdiff_t idx_t;
typedef ptrdiff_t element_idx_t;
typedef ptrdiff_t count_t;
typedef double geom_t;
#endif
namespace sfem {
namespace codegen {

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_direct_hessian_tensor_product_element_matrix(
    const s_t *const RSTR badj0,
    const s_t *const RSTR badj1,
    const s_t *const RSTR badj2,
    const s_t *const RSTR badj3,
    const s_t *const RSTR badj4,
    const s_t *const RSTR badj5,
    const s_t *const RSTR badj6,
    const s_t *const RSTR badj7,
    const s_t *const RSTR badj8,
    const s_t *const RSTR bdet0,
    const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t *const RSTR q_weight_1d,
    const s_t kappa,
    s_t *const RSTR element_matrix
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(NS > 0, "NS must be positive");
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NDOFS = NC * NS;
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  auto point_tangent = [&](const int q, s_t *const RSTR D, s_t *const RSTR adj_q, s_t &weight) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const ptrdiff_t goff = q;
    const s_t adj_value0 = badj0[goff];
    const s_t adj_value1 = badj1[goff];
    const s_t adj_value2 = badj2[goff];
    const s_t adj_value3 = badj3[goff];
    const s_t adj_value4 = badj4[goff];
    const s_t adj_value5 = badj5[goff];
    const s_t adj_value6 = badj6[goff];
    const s_t adj_value7 = badj7[goff];
    const s_t adj_value8 = badj8[goff];
    const s_t det_value0 = bdet0[goff];
    const s_t idet = s_t(1) / det_value0;
    D[0] = kappa;
    D[1] = s_t(0);
    D[2] = s_t(0);
    D[4] = kappa;
    D[5] = s_t(0);
    D[8] = kappa;
    D[3] = D[1];
    D[6] = D[2];
    D[7] = D[5];
    adj_q[0] = adj_value0;
    adj_q[1] = adj_value1;
    adj_q[2] = adj_value2;
    adj_q[3] = adj_value3;
    adj_q[4] = adj_value4;
    adj_q[5] = adj_value5;
    adj_q[6] = adj_value6;
    adj_q[7] = adj_value7;
    adj_q[8] = adj_value8;
    weight = qw * idet;
  };
  if constexpr (NS1 == 2) {
    for (int q = 0; q < NQ; ++q) {
      s_t D[9], adj_q[ND * ND], weight;
      point_tangent(q, D, adj_q, weight);
      s_t g_ref[ND * NS];
      tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
      point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, weight, D, element_matrix);
    }
    mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
  } else {
    static constexpr int NP = NQ1 * NQ1;
    s_t slab_tangent[NP * 9];
    s_t flux[NC * ND * NP];
    for (int q_last = 0; q_last < NQ1; ++q_last) {
      for (int p = 0; p < NP; ++p) {
        s_t D[9], adj_q[ND * ND], weight;
        point_tangent(p + NP * q_last, D, adj_q, weight);
        const s_t pullback_weight = weight;
        const s_t pullback_0_0_0_0 = adj_q[0] * D[0] + adj_q[1] * D[3] + adj_q[2] * D[6];
        const s_t pullback_0_0_0_1 = adj_q[0] * D[1] + adj_q[1] * D[4] + adj_q[2] * D[7];
        const s_t pullback_0_0_0_2 = adj_q[0] * D[2] + adj_q[1] * D[5] + adj_q[2] * D[8];
        const s_t pullback_0_0_1_0 = adj_q[3] * D[0] + adj_q[4] * D[3] + adj_q[5] * D[6];
        const s_t pullback_0_0_1_1 = adj_q[3] * D[1] + adj_q[4] * D[4] + adj_q[5] * D[7];
        const s_t pullback_0_0_1_2 = adj_q[3] * D[2] + adj_q[4] * D[5] + adj_q[5] * D[8];
        const s_t pullback_0_0_2_0 = adj_q[6] * D[0] + adj_q[7] * D[3] + adj_q[8] * D[6];
        const s_t pullback_0_0_2_1 = adj_q[6] * D[1] + adj_q[7] * D[4] + adj_q[8] * D[7];
        const s_t pullback_0_0_2_2 = adj_q[6] * D[2] + adj_q[7] * D[5] + adj_q[8] * D[8];
        slab_tangent[p * 9 + 0] = pullback_weight * (pullback_0_0_0_0 * adj_q[0] + pullback_0_0_0_1 * adj_q[1] + pullback_0_0_0_2 * adj_q[2]);
        slab_tangent[p * 9 + 1] = pullback_weight * (pullback_0_0_0_0 * adj_q[3] + pullback_0_0_0_1 * adj_q[4] + pullback_0_0_0_2 * adj_q[5]);
        slab_tangent[p * 9 + 2] = pullback_weight * (pullback_0_0_0_0 * adj_q[6] + pullback_0_0_0_1 * adj_q[7] + pullback_0_0_0_2 * adj_q[8]);
        slab_tangent[p * 9 + 3] = pullback_weight * (pullback_0_0_1_0 * adj_q[0] + pullback_0_0_1_1 * adj_q[1] + pullback_0_0_1_2 * adj_q[2]);
        slab_tangent[p * 9 + 4] = pullback_weight * (pullback_0_0_1_0 * adj_q[3] + pullback_0_0_1_1 * adj_q[4] + pullback_0_0_1_2 * adj_q[5]);
        slab_tangent[p * 9 + 5] = pullback_weight * (pullback_0_0_1_0 * adj_q[6] + pullback_0_0_1_1 * adj_q[7] + pullback_0_0_1_2 * adj_q[8]);
        slab_tangent[p * 9 + 6] = pullback_weight * (pullback_0_0_2_0 * adj_q[0] + pullback_0_0_2_1 * adj_q[1] + pullback_0_0_2_2 * adj_q[2]);
        slab_tangent[p * 9 + 7] = pullback_weight * (pullback_0_0_2_0 * adj_q[3] + pullback_0_0_2_1 * adj_q[4] + pullback_0_0_2_2 * adj_q[5]);
        slab_tangent[p * 9 + 8] = pullback_weight * (pullback_0_0_2_0 * adj_q[6] + pullback_0_0_2_1 * adj_q[7] + pullback_0_0_2_2 * adj_q[8]);
      }
      for (int trial_component = 0; trial_component < NC; ++trial_component) {
        for (int trial_shape = 0; trial_shape < NS; ++trial_shape) {
          const int trial_sx = trial_shape % NS1;
          const int trial_sy = (trial_shape / NS1) % NS1;
          const int trial_sz = trial_shape / (NS1 * NS1);
          const s_t b_last = shape_1d[q_last * NS1 + trial_sz], g_last = grad_1d[q_last * NS1 + trial_sz];
          for (int p = 0; p < NP; ++p) {
            const int qx = p % NQ1, qy = p / NQ1;
            const s_t bx = shape_1d[qx * NS1 + trial_sx], gx = grad_1d[qx * NS1 + trial_sx];
            const s_t by = shape_1d[qy * NS1 + trial_sy], gy = grad_1d[qy * NS1 + trial_sy];
            const s_t r0 = gx * by * b_last, r1 = bx * gy * b_last, r2 = bx * by * g_last;
            const s_t *const RSTR tangent_p = &slab_tangent[p * 9 + trial_component * ND];
            for (int row = 0; row < NC * ND; ++row) {
              flux[row * NP + p] = tangent_p[row * NC * ND + 0] * r0 + tangent_p[row * NC * ND + 1] * r1 + tangent_p[row * NC * ND + 2] * r2;
            }
          }
          for (int component = 0; component < NC; ++component) {
            tensor_slab_test_scalar<s_t, NQ1, NS1, ND>(shape_1d, grad_1d, q_last, &flux[component * ND * NP],
                &element_matrix[(trial_component * NS + trial_shape) * NDOFS + component * NS]);
          }
        }
      }
    }
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_hex8_affine_hessian_block_diag_sym_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NS == 8, "NS does not match the element");
  {
    const s_t metric_scale = kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[0]*metric_scale;
    const s_t t01_00 = geom_metric1[0]*t_t0;
    const s_t t02_00 = geom_metric2[0]*t_t0;
    const s_t t11_00 = geom_metric3[0]*metric_scale;
    const s_t t12_00 = geom_metric4[0]*t_t0;
    const s_t t22_00 = geom_metric5[0]*metric_scale;
    const s_t d_t0 = ((s_t(1) / s_t(12)))*t01_00;
    const s_t d_t1 = ((s_t(1) / s_t(12)))*t02_00;
    const s_t d_t2 = ((s_t(1) / s_t(9)))*t00_00;
    const s_t d_t3 = ((s_t(1) / s_t(9)))*t11_00;
    const s_t d_t4 = ((s_t(1) / s_t(9)))*t22_00;
    const s_t d_t5 = ((s_t(1) / s_t(12)))*t12_00;
    const s_t d_t6 = d_t2 + d_t3 + d_t4 + d_t5;
    const s_t d_t7 = d_t0 + d_t1 + d_t6;
    const s_t d_t8 = -d_t0;
    const s_t d_t9 = -d_t1;
    const s_t d_t10 = d_t6 + d_t8 + d_t9;
    const s_t d_t11 = d_t2 + d_t3 + d_t4 - d_t5;
    const s_t d_t12 = d_t1 + d_t11 + d_t8;
    const s_t d_t13 = d_t0 + d_t11 + d_t9;
    out_streams[0][0] += d_t7;
    out_streams[1][0] += d_t10;
    out_streams[2][0] += d_t12;
    out_streams[3][0] += d_t13;
    out_streams[4][0] += d_t13;
    out_streams[5][0] += d_t12;
    out_streams[6][0] += d_t10;
    out_streams[7][0] += d_t7;
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_hessian_block_diag_sym_block(
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR adj4,
        const s_t *const RSTR adj5,
        const s_t *const RSTR adj6,
        const s_t *const RSTR adj7,
        const s_t *const RSTR adj8,
        const s_t *const RSTR det0,
        const B *const RSTR shape_1d,
        const B *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 1;
  static constexpr int NP = 6;
  s_t pulled_back[NQ * NO * NP];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    s_t (*const RSTR to) = &pulled_back[q * NO * NP];
    {
      const ptrdiff_t goff = q * geometry_stride + 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t adj_value4 = adj4[goff];
      const s_t adj_value5 = adj5[goff];
      const s_t adj_value6 = adj6[goff];
      const s_t adj_value7 = adj7[goff];
      const s_t adj_value8 = adj8[goff];
      const s_t det_value0 = det0[goff];
      const s_t idet = s_t(1) / det_value0;
      const s_t tangent0_0 = kappa;
      const s_t tangent1_1 = kappa;
      const s_t tangent2_2 = kappa;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_value0*tangent0_0;
      const s_t half_00_01 = adj_value1*tangent1_1;
      const s_t half_00_02 = adj_value2*tangent2_2;
      const s_t half_00_10 = adj_value3*tangent0_0;
      const s_t half_00_11 = adj_value4*tangent1_1;
      const s_t half_00_12 = adj_value5*tangent2_2;
      const s_t half_00_20 = adj_value6*tangent0_0;
      const s_t half_00_21 = adj_value7*tangent1_1;
      const s_t half_00_22 = adj_value8*tangent2_2;
      to[0] = weight1 * (adj_value0*half_00_00 + adj_value1*half_00_01 + adj_value2*half_00_02);
      to[1] = weight2 * (adj_value3*half_00_00 + adj_value4*half_00_01 + adj_value5*half_00_02);
      to[2] = weight2 * (adj_value6*half_00_00 + adj_value7*half_00_01 + adj_value8*half_00_02);
      to[3] = weight1 * (adj_value3*half_00_10 + adj_value4*half_00_11 + adj_value5*half_00_12);
      to[4] = weight2 * (adj_value6*half_00_10 + adj_value7*half_00_11 + adj_value8*half_00_12);
      to[5] = weight1 * (adj_value6*half_00_20 + adj_value7*half_00_21 + adj_value8*half_00_22);
    }
  }
  tensor_diagonal_3d<s_t, NQ, NS, NO>(shape_1d, grad_1d, pulled_back, out_streams);
}

} // namespace codegen
} // namespace sfem

#endif
