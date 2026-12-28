#ifndef LAPLACE_D3_TENSOR_PRODUCT_HESSIAN_HPP
#define LAPLACE_D3_TENSOR_PRODUCT_HESSIAN_HPP
#include <math.h>
#include <stddef.h>
#if defined(__has_include)
#if __has_include("sfem_base.hpp")
#include "sfem_base.hpp"
#define SFEM_GENERATED_SCALAR_T
#endif
#endif
#include "kernel_math.hpp"
#include "tensor_product_kernels.hpp"
#include "tensor_product_diagonal.hpp"
#ifndef SFEM_INLINE
#define SFEM_INLINE inline
#endif
#ifndef SFEM_RESTRICT
#define SFEM_RESTRICT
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
static SFEM_INLINE void laplace_d3_tensor_product_direct_hessian_tensor_product_element_matrix(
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
    const s_t adj_lane0 = badj0[goff];
    const s_t adj_lane1 = badj1[goff];
    const s_t adj_lane2 = badj2[goff];
    const s_t adj_lane3 = badj3[goff];
    const s_t adj_lane4 = badj4[goff];
    const s_t adj_lane5 = badj5[goff];
    const s_t adj_lane6 = badj6[goff];
    const s_t adj_lane7 = badj7[goff];
    const s_t adj_lane8 = badj8[goff];
    const s_t det_lane0 = bdet0[goff];
    const s_t idet = s_t(1) / det_lane0;
    D[0] = kappa;
    D[1] = s_t(0);
    D[2] = s_t(0);
    D[4] = kappa;
    D[5] = s_t(0);
    D[8] = kappa;
    D[3] = D[1];
    D[6] = D[2];
    D[7] = D[5];
    adj_q[0] = adj_lane0;
    adj_q[1] = adj_lane1;
    adj_q[2] = adj_lane2;
    adj_q[3] = adj_lane3;
    adj_q[4] = adj_lane4;
    adj_q[5] = adj_lane5;
    adj_q[6] = adj_lane6;
    adj_q[7] = adj_lane7;
    adj_q[8] = adj_lane8;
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

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_hex8_affine_hessian_block_diag_sym_block(
        const int ne,
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 8, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[lane]*metric_scale;
    const s_t t01_00 = geom_metric1[lane]*t_t0;
    const s_t t02_00 = geom_metric2[lane]*t_t0;
    const s_t t11_00 = geom_metric3[lane]*metric_scale;
    const s_t t12_00 = geom_metric4[lane]*t_t0;
    const s_t t22_00 = geom_metric5[lane]*metric_scale;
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
    out_streams[0][lane] += d_t7;
    out_streams[1][lane] += d_t10;
    out_streams[2][lane] += d_t12;
    out_streams[3][lane] += d_t13;
    out_streams[4][lane] += d_t13;
    out_streams[5][lane] += d_t12;
    out_streams[6][lane] += d_t10;
    out_streams[7][lane] += d_t7;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_hessian_block_diag_sym_block(
        const int ne,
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
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 1;
  static constexpr int NP = 6;
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    s_t (*const RSTR to)[VS] = &pulled_back[q * NO * NP];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t adj_lane4 = adj4[goff];
      const s_t adj_lane5 = adj5[goff];
      const s_t adj_lane6 = adj6[goff];
      const s_t adj_lane7 = adj7[goff];
      const s_t adj_lane8 = adj8[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t tangent0_0 = kappa;
      const s_t tangent1_1 = kappa;
      const s_t tangent2_2 = kappa;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0;
      const s_t half_00_01 = adj_lane1*tangent1_1;
      const s_t half_00_02 = adj_lane2*tangent2_2;
      const s_t half_00_10 = adj_lane3*tangent0_0;
      const s_t half_00_11 = adj_lane4*tangent1_1;
      const s_t half_00_12 = adj_lane5*tangent2_2;
      const s_t half_00_20 = adj_lane6*tangent0_0;
      const s_t half_00_21 = adj_lane7*tangent1_1;
      const s_t half_00_22 = adj_lane8*tangent2_2;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      to[1][lane] = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      to[2][lane] = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      to[3][lane] = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      to[4][lane] = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      to[5][lane] = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
    }
  }
  tensor_diagonal_3d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

template <typename s_t, int NS>
static SFEM_INLINE void laplace_d3_tensor_product_hex8_affine_element_matrix(
        const s_t geom_metric0,
        const s_t geom_metric1,
        const s_t geom_metric2,
        const s_t geom_metric3,
        const s_t geom_metric4,
        const s_t geom_metric5,
        const s_t kappa,
        s_t *const RSTR element_matrix
) {
  static_assert(NS == 8, "NS does not match the element");
  const s_t metric_scale = kappa;
  const s_t t_t0 = geom_metric1*metric_scale;
  const s_t t_t1 = geom_metric2*metric_scale;
  const s_t t_t2 = geom_metric4*metric_scale;
  const s_t tensor[9][1] = {
    {geom_metric0*metric_scale},
    {t_t0},
    {t_t1},
    {t_t0},
    {geom_metric3*metric_scale},
    {t_t2},
    {t_t1},
    {t_t2},
    {geom_metric5*metric_scale},
  };
  s_t stiffness[NS * NS][1];
  #pragma omp simd
  for (int lane = 0; lane < 1; ++lane) {
    const s_t tensor0 = tensor[0][lane];
    const s_t tensor1 = tensor[1][lane];
    const s_t tensor2 = tensor[2][lane];
    const s_t tensor4 = tensor[4][lane];
    const s_t tensor5 = tensor[5][lane];
    const s_t tensor8 = tensor[8][lane];
    const s_t scale = (s_t(1) / s_t(72));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = s_t(12)*scaled_tensor1;
    const s_t k_t1 = s_t(12)*scaled_tensor2;
    const s_t k_t2 = s_t(12)*scaled_tensor5;
    const s_t k_t3 = s_t(8)*scaled_tensor0;
    const s_t k_t4 = s_t(8)*scaled_tensor4;
    const s_t k_t5 = s_t(8)*scaled_tensor8;
    const s_t k_t6 = k_t2 + k_t3 + k_t4 + k_t5;
    const s_t k_t7 = k_t0 + k_t1 + k_t6;
    const s_t k_t8 = s_t(6)*scaled_tensor5;
    const s_t k_t9 = s_t(4)*scaled_tensor4;
    const s_t k_t10 = s_t(4)*scaled_tensor8;
    const s_t k_t11 = k_t10 + k_t9;
    const s_t k_t12 = k_t11 - k_t3 + k_t8;
    const s_t k_t13 = s_t(6)*scaled_tensor2;
    const s_t k_t14 = s_t(4)*scaled_tensor0;
    const s_t k_t15 = k_t10 + k_t14;
    const s_t k_t16 = k_t15 - k_t4;
    const s_t k_t17 = k_t13 + k_t16;
    const s_t k_t18 = s_t(2)*scaled_tensor8;
    const s_t k_t19 = k_t14 + k_t9;
    const s_t k_t20 = -k_t18 + k_t19;
    const s_t k_t21 = -k_t0 - k_t20;
    const s_t k_t22 = s_t(6)*scaled_tensor1;
    const s_t k_t23 = k_t19 - k_t5;
    const s_t k_t24 = k_t22 + k_t23;
    const s_t k_t25 = s_t(2)*scaled_tensor4;
    const s_t k_t26 = k_t15 - k_t25;
    const s_t k_t27 = -k_t1 - k_t26;
    const s_t k_t28 = s_t(2)*scaled_tensor0;
    const s_t k_t29 = -k_t11 - k_t2 + k_t28;
    const s_t k_t30 = k_t18 + k_t25 + k_t28 + k_t8;
    const s_t k_t31 = -k_t13 - k_t22 - k_t30;
    const s_t k_t32 = -k_t0;
    const s_t k_t33 = -k_t1;
    const s_t k_t34 = k_t32 + k_t33 + k_t6;
    const s_t k_t35 = -k_t20 - k_t32;
    const s_t k_t36 = -k_t13;
    const s_t k_t37 = k_t16 + k_t36;
    const s_t k_t38 = -k_t26 - k_t33;
    const s_t k_t39 = -k_t22;
    const s_t k_t40 = k_t23 + k_t39;
    const s_t k_t41 = -k_t30 - k_t36 - k_t39;
    const s_t k_t42 = -k_t2 + k_t3 + k_t4 + k_t5;
    const s_t k_t43 = k_t1 + k_t32 + k_t42;
    const s_t k_t44 = -k_t10 - k_t9;
    const s_t k_t45 = -k_t3 - k_t44 - k_t8;
    const s_t k_t46 = k_t2 + k_t28 + k_t44;
    const s_t k_t47 = k_t18 + k_t25 + k_t28 - k_t8;
    const s_t k_t48 = -k_t13 - k_t39 - k_t47;
    const s_t k_t49 = k_t0 + k_t33 + k_t42;
    const s_t k_t50 = -k_t22 - k_t36 - k_t47;
    stiffness[0][lane] = k_t7;
    stiffness[1][lane] = k_t12;
    stiffness[2][lane] = k_t17;
    stiffness[3][lane] = k_t21;
    stiffness[4][lane] = k_t24;
    stiffness[5][lane] = k_t27;
    stiffness[6][lane] = k_t29;
    stiffness[7][lane] = k_t31;
    stiffness[8][lane] = k_t12;
    stiffness[9][lane] = k_t34;
    stiffness[10][lane] = k_t35;
    stiffness[11][lane] = k_t37;
    stiffness[12][lane] = k_t38;
    stiffness[13][lane] = k_t40;
    stiffness[14][lane] = k_t41;
    stiffness[15][lane] = k_t29;
    stiffness[16][lane] = k_t17;
    stiffness[17][lane] = k_t35;
    stiffness[18][lane] = k_t43;
    stiffness[19][lane] = k_t45;
    stiffness[20][lane] = k_t46;
    stiffness[21][lane] = k_t48;
    stiffness[22][lane] = k_t40;
    stiffness[23][lane] = k_t27;
    stiffness[24][lane] = k_t21;
    stiffness[25][lane] = k_t37;
    stiffness[26][lane] = k_t45;
    stiffness[27][lane] = k_t49;
    stiffness[28][lane] = k_t50;
    stiffness[29][lane] = k_t46;
    stiffness[30][lane] = k_t38;
    stiffness[31][lane] = k_t24;
    stiffness[32][lane] = k_t24;
    stiffness[33][lane] = k_t38;
    stiffness[34][lane] = k_t46;
    stiffness[35][lane] = k_t50;
    stiffness[36][lane] = k_t49;
    stiffness[37][lane] = k_t45;
    stiffness[38][lane] = k_t37;
    stiffness[39][lane] = k_t21;
    stiffness[40][lane] = k_t27;
    stiffness[41][lane] = k_t40;
    stiffness[42][lane] = k_t48;
    stiffness[43][lane] = k_t46;
    stiffness[44][lane] = k_t45;
    stiffness[45][lane] = k_t43;
    stiffness[46][lane] = k_t35;
    stiffness[47][lane] = k_t17;
    stiffness[48][lane] = k_t29;
    stiffness[49][lane] = k_t41;
    stiffness[50][lane] = k_t40;
    stiffness[51][lane] = k_t38;
    stiffness[52][lane] = k_t37;
    stiffness[53][lane] = k_t35;
    stiffness[54][lane] = k_t34;
    stiffness[55][lane] = k_t12;
    stiffness[56][lane] = k_t31;
    stiffness[57][lane] = k_t29;
    stiffness[58][lane] = k_t27;
    stiffness[59][lane] = k_t24;
    stiffness[60][lane] = k_t21;
    stiffness[61][lane] = k_t17;
    stiffness[62][lane] = k_t12;
    stiffness[63][lane] = k_t7;
  }
  for (int a = 0; a < NS; ++a) {
    for (int b = 0; b < NS; ++b) {
      s_t *const RSTR block = &element_matrix[(a * NS + b) * 1];
      const s_t *const RSTR ab = stiffness[a * NS + b];
      block[0] = ab[0];
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
