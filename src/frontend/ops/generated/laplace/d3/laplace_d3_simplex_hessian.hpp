#ifndef LAPLACE_D3_SIMPLEX_HESSIAN_HPP
#define LAPLACE_D3_SIMPLEX_HESSIAN_HPP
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
static SFEM_INLINE void laplace_d3_simplex_direct_hessian_reference_element_matrix(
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
    const s_t *const RSTR grad_ref_x,
    const s_t *const RSTR grad_ref_y,
    const s_t *const RSTR grad_ref_z,
    const s_t *const RSTR q_weight,
    const s_t kappa,
    s_t *const RSTR element_matrix
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(NS > 0, "NS must be positive");
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NDOFS = NC * NS;
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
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
    s_t D[9];
    D[0] = kappa;
    D[1] = s_t(0);
    D[2] = s_t(0);
    D[4] = kappa;
    D[5] = s_t(0);
    D[8] = kappa;
    D[3] = D[1];
    D[6] = D[2];
    D[7] = D[5];
    s_t g_ref[ND * NS];
    for (int shape = 0; shape < NS; ++shape) {
      g_ref[0 * NS + shape] = grad_ref_x[q * NS + shape];
      g_ref[1 * NS + shape] = grad_ref_y[q * NS + shape];
      g_ref[2 * NS + shape] = grad_ref_z[q * NS + shape];
    }
    const s_t adj_q[ND * ND] = {adj_lane0, adj_lane1, adj_lane2, adj_lane3, adj_lane4, adj_lane5, adj_lane6, adj_lane7, adj_lane8};
    point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);
  }
  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
}

template <typename s_t, int NS>
static SFEM_INLINE void laplace_d3_simplex_tet4_direct_hessian_element_matrix(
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
    const s_t kappa,
    s_t *const RSTR element_matrix
) {
  static_assert(NS > 0, "NS must be positive");
  const ptrdiff_t goff = 0;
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
  const s_t hessian_tmp0 = ((s_t(1) / s_t(6)))*idet*kappa;
  const s_t hessian_tmp1 = hessian_tmp0*(-adj_lane0 - adj_lane3 - adj_lane6);
  const s_t hessian_tmp2 = hessian_tmp0*(-adj_lane1 - adj_lane4 - adj_lane7);
  const s_t hessian_tmp3 = hessian_tmp0*(-adj_lane2 - adj_lane5 - adj_lane8);
  const s_t hessian_tmp4 = adj_lane0*hessian_tmp1 + adj_lane1*hessian_tmp2 + adj_lane2*hessian_tmp3;
  const s_t hessian_tmp5 = adj_lane3*hessian_tmp1 + adj_lane4*hessian_tmp2 + adj_lane5*hessian_tmp3;
  const s_t hessian_tmp6 = adj_lane6*hessian_tmp1 + adj_lane7*hessian_tmp2 + adj_lane8*hessian_tmp3;
  const s_t hessian_tmp7 = pow_2(adj_lane0)*hessian_tmp0 + pow_2(adj_lane1)*hessian_tmp0 + pow_2(adj_lane2)*hessian_tmp0;
  const s_t hessian_tmp8 = adj_lane0*hessian_tmp0;
  const s_t hessian_tmp9 = adj_lane1*hessian_tmp0;
  const s_t hessian_tmp10 = adj_lane2*hessian_tmp0;
  const s_t hessian_tmp11 = adj_lane3*hessian_tmp8 + adj_lane4*hessian_tmp9 + adj_lane5*hessian_tmp10;
  const s_t hessian_tmp12 = adj_lane6*hessian_tmp8 + adj_lane7*hessian_tmp9 + adj_lane8*hessian_tmp10;
  const s_t hessian_tmp13 = pow_2(adj_lane3)*hessian_tmp0 + pow_2(adj_lane4)*hessian_tmp0 + pow_2(adj_lane5)*hessian_tmp0;
  const s_t hessian_tmp14 = adj_lane3*adj_lane6*hessian_tmp0 + adj_lane4*adj_lane7*hessian_tmp0 + adj_lane5*adj_lane8*hessian_tmp0;
  const s_t hessian_tmp15 = pow_2(adj_lane6)*hessian_tmp0 + pow_2(adj_lane7)*hessian_tmp0 + pow_2(adj_lane8)*hessian_tmp0;
  element_matrix[0] = -hessian_tmp4 - hessian_tmp5 - hessian_tmp6;
  element_matrix[4] = hessian_tmp4;
  element_matrix[8] = hessian_tmp5;
  element_matrix[12] = hessian_tmp6;
  element_matrix[1] = -hessian_tmp11 - hessian_tmp12 - hessian_tmp7;
  element_matrix[5] = hessian_tmp7;
  element_matrix[9] = hessian_tmp11;
  element_matrix[13] = hessian_tmp12;
  element_matrix[2] = -hessian_tmp11 - hessian_tmp13 - hessian_tmp14;
  element_matrix[6] = hessian_tmp11;
  element_matrix[10] = hessian_tmp13;
  element_matrix[14] = hessian_tmp14;
  element_matrix[3] = -hessian_tmp12 - hessian_tmp14 - hessian_tmp15;
  element_matrix[7] = hessian_tmp12;
  element_matrix[11] = hessian_tmp14;
  element_matrix[15] = hessian_tmp15;
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_affine_hessian_block_diag_sym_block(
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
  static_assert(NS == 4, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = s_t(6)*kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[lane]*metric_scale;
    const s_t t01_00 = geom_metric1[lane]*t_t0;
    const s_t t02_00 = geom_metric2[lane]*t_t0;
    const s_t t11_00 = geom_metric3[lane]*metric_scale;
    const s_t t12_00 = geom_metric4[lane]*t_t0;
    const s_t t22_00 = geom_metric5[lane]*metric_scale;
    const s_t d_t0 = ((s_t(1) / s_t(6)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(6)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(6)))*t22_00;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(6)))*t01_00 + ((s_t(1) / s_t(6)))*t02_00 + ((s_t(1) / s_t(6)))*t12_00;
    out_streams[1][lane] += d_t0;
    out_streams[2][lane] += d_t1;
    out_streams[3][lane] += d_t2;
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet10_affine_hessian_block_diag_sym_block(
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
  static_assert(NS == 10, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = s_t(6)*kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[lane]*metric_scale;
    const s_t t01_00 = geom_metric1[lane]*t_t0;
    const s_t t02_00 = geom_metric2[lane]*t_t0;
    const s_t t11_00 = geom_metric3[lane]*metric_scale;
    const s_t t12_00 = geom_metric4[lane]*t_t0;
    const s_t t22_00 = geom_metric5[lane]*metric_scale;
    const s_t d_t0 = ((s_t(1) / s_t(10)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(10)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(10)))*t22_00;
    const s_t d_t3 = ((s_t(4) / s_t(15)))*t00_00;
    const s_t d_t4 = ((s_t(4) / s_t(15)))*t11_00;
    const s_t d_t5 = d_t3 + d_t4;
    const s_t d_t6 = d_t5 + ((s_t(2) / s_t(15)))*t01_00;
    const s_t d_t7 = ((s_t(4) / s_t(15)))*t22_00;
    const s_t d_t8 = d_t7 + ((s_t(2) / s_t(15)))*t02_00;
    const s_t d_t9 = ((s_t(2) / s_t(15)))*t12_00;
    const s_t d_t10 = d_t7 + d_t9;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(10)))*t01_00 + ((s_t(1) / s_t(10)))*t02_00 + ((s_t(1) / s_t(10)))*t12_00;
    out_streams[1][lane] += d_t0;
    out_streams[2][lane] += d_t1;
    out_streams[3][lane] += d_t2;
    out_streams[4][lane] += d_t6 + d_t8 + ((s_t(4) / s_t(15)))*t12_00;
    out_streams[5][lane] += d_t6;
    out_streams[6][lane] += d_t10 + d_t6 + ((s_t(4) / s_t(15)))*t02_00;
    out_streams[7][lane] += d_t5 + d_t8 + d_t9 + ((s_t(4) / s_t(15)))*t01_00;
    out_streams[8][lane] += d_t3 + d_t8;
    out_streams[9][lane] += d_t10 + d_t4;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_hessian_block_diag_sym_block(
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
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR grad_ref_z,
        const s_t *const RSTR q_weight,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NO = 1;
  static constexpr int NP = 6;
  s_t pulled_back[NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
    s_t (*const RSTR to)[VS] = &pulled_back[0];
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
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref0 = grad_ref_x[q * NS + shape];
      const s_t gref1 = grad_ref_y[q * NS + shape];
      const s_t gref2 = grad_ref_z[q * NS + shape];
      const s_t w0 = gref0 * gref0;
      const s_t w1 = gref0 * gref1;
      const s_t w2 = gref0 * gref2;
      const s_t w3 = gref1 * gref1;
      const s_t w4 = gref1 * gref2;
      const s_t w5 = gref2 * gref2;
      for (int o = 0; o < NO; ++o) {
        s_t *const RSTR out = out_streams[shape * NO + o];
        const int at0 = o * NP + 0;
        const int at1 = o * NP + 1;
        const int at2 = o * NP + 2;
        const int at3 = o * NP + 3;
        const int at4 = o * NP + 4;
        const int at5 = o * NP + 5;
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out[lane] += w0 * pulled_back[at0][lane] + w1 * pulled_back[at1][lane] + w2 * pulled_back[at2][lane] + w3 * pulled_back[at3][lane] + w4 * pulled_back[at4][lane] + w5 * pulled_back[at5][lane];
        }
      }
    }
  }
}

template <typename s_t, int NS>
static SFEM_INLINE void laplace_d3_simplex_tet4_affine_element_matrix(
        const s_t geom_metric0,
        const s_t geom_metric1,
        const s_t geom_metric2,
        const s_t geom_metric3,
        const s_t geom_metric4,
        const s_t geom_metric5,
        const s_t kappa,
        s_t *const RSTR element_matrix
) {
  static_assert(NS == 4, "NS does not match the element");
  const s_t metric_scale = s_t(6)*kappa;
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
    const s_t scale = (s_t(1) / s_t(6));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = -scaled_tensor0 - scaled_tensor1 - scaled_tensor2;
    const s_t k_t1 = -scaled_tensor1 - scaled_tensor4 - scaled_tensor5;
    const s_t k_t2 = -scaled_tensor2 - scaled_tensor5 - scaled_tensor8;
    stiffness[0][lane] = scaled_tensor0 + s_t(2)*scaled_tensor1 + s_t(2)*scaled_tensor2 + scaled_tensor4 + s_t(2)*scaled_tensor5 + scaled_tensor8;
    stiffness[1][lane] = k_t0;
    stiffness[2][lane] = k_t1;
    stiffness[3][lane] = k_t2;
    stiffness[4][lane] = k_t0;
    stiffness[5][lane] = scaled_tensor0;
    stiffness[6][lane] = scaled_tensor1;
    stiffness[7][lane] = scaled_tensor2;
    stiffness[8][lane] = k_t1;
    stiffness[9][lane] = scaled_tensor1;
    stiffness[10][lane] = scaled_tensor4;
    stiffness[11][lane] = scaled_tensor5;
    stiffness[12][lane] = k_t2;
    stiffness[13][lane] = scaled_tensor2;
    stiffness[14][lane] = scaled_tensor5;
    stiffness[15][lane] = scaled_tensor8;
  }
  for (int a = 0; a < NS; ++a) {
    for (int b = 0; b < NS; ++b) {
      s_t *const RSTR block = &element_matrix[(a * NS + b) * 1];
      const s_t *const RSTR ab = stiffness[a * NS + b];
      block[0] = ab[0];
    }
  }
}

template <typename s_t, int NS>
static SFEM_INLINE void laplace_d3_simplex_tet10_affine_element_matrix(
        const s_t geom_metric0,
        const s_t geom_metric1,
        const s_t geom_metric2,
        const s_t geom_metric3,
        const s_t geom_metric4,
        const s_t geom_metric5,
        const s_t kappa,
        s_t *const RSTR element_matrix
) {
  static_assert(NS == 10, "NS does not match the element");
  const s_t metric_scale = s_t(6)*kappa;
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
    const s_t scale = (s_t(1) / s_t(30));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = s_t(3)*scaled_tensor0;
    const s_t k_t1 = s_t(3)*scaled_tensor4;
    const s_t k_t2 = s_t(3)*scaled_tensor8;
    const s_t k_t3 = scaled_tensor0 + scaled_tensor2;
    const s_t k_t4 = k_t3 + scaled_tensor1;
    const s_t k_t5 = scaled_tensor4 + scaled_tensor5;
    const s_t k_t6 = k_t5 + scaled_tensor1;
    const s_t k_t7 = scaled_tensor5 + scaled_tensor8;
    const s_t k_t8 = k_t7 + scaled_tensor2;
    const s_t k_t9 = s_t(4)*scaled_tensor0;
    const s_t k_t10 = s_t(5)*scaled_tensor1;
    const s_t k_t11 = s_t(5)*scaled_tensor2;
    const s_t k_t12 = scaled_tensor4 + s_t(2)*scaled_tensor5 + scaled_tensor8;
    const s_t k_t13 = -k_t10 - k_t11 - k_t12 - k_t9;
    const s_t k_t14 = s_t(2)*scaled_tensor1;
    const s_t k_t15 = k_t14 + k_t3 + k_t5;
    const s_t k_t16 = s_t(4)*scaled_tensor4;
    const s_t k_t17 = s_t(2)*scaled_tensor2;
    const s_t k_t18 = scaled_tensor0 + s_t(5)*scaled_tensor5;
    const s_t k_t19 = -k_t10 - k_t16 - k_t17 - k_t18 - scaled_tensor8;
    const s_t k_t20 = s_t(4)*scaled_tensor8;
    const s_t k_t21 = -k_t11 - k_t14 - k_t18 - k_t20 - scaled_tensor4;
    const s_t k_t22 = scaled_tensor0 + scaled_tensor1;
    const s_t k_t23 = k_t17 + k_t22 + k_t7;
    const s_t k_t24 = scaled_tensor1 + scaled_tensor2;
    const s_t k_t25 = k_t12 + k_t24;
    const s_t k_t26 = -scaled_tensor1;
    const s_t k_t27 = -scaled_tensor2;
    const s_t k_t28 = s_t(3)*scaled_tensor1;
    const s_t k_t29 = s_t(3)*scaled_tensor2;
    const s_t k_t30 = -k_t28 - k_t29 - k_t9;
    const s_t k_t31 = k_t28 - scaled_tensor0;
    const s_t k_t32 = k_t29 - scaled_tensor0;
    const s_t k_t33 = -k_t24;
    const s_t k_t34 = -scaled_tensor5;
    const s_t k_t35 = k_t28 - scaled_tensor4;
    const s_t k_t36 = s_t(3)*scaled_tensor5;
    const s_t k_t37 = -k_t16 - k_t28 - k_t36;
    const s_t k_t38 = scaled_tensor1 + scaled_tensor4;
    const s_t k_t39 = -scaled_tensor1 - scaled_tensor5;
    const s_t k_t40 = k_t36 - scaled_tensor4;
    const s_t k_t41 = -scaled_tensor2 - scaled_tensor5;
    const s_t k_t42 = scaled_tensor2 + scaled_tensor8;
    const s_t k_t43 = -k_t20 - k_t29 - k_t36;
    const s_t k_t44 = -scaled_tensor8;
    const s_t k_t45 = k_t29 + k_t44;
    const s_t k_t46 = k_t36 + k_t44;
    const s_t k_t47 = s_t(8)*scaled_tensor0;
    const s_t k_t48 = s_t(8)*scaled_tensor1;
    const s_t k_t49 = s_t(8)*scaled_tensor4;
    const s_t k_t50 = k_t48 + k_t49;
    const s_t k_t51 = k_t47 + k_t50;
    const s_t k_t52 = s_t(8)*scaled_tensor2;
    const s_t k_t53 = s_t(8)*scaled_tensor8;
    const s_t k_t54 = k_t52 + k_t53;
    const s_t k_t55 = s_t(8)*scaled_tensor5;
    const s_t k_t56 = s_t(4)*scaled_tensor2;
    const s_t k_t57 = k_t55 + k_t56;
    const s_t k_t58 = -k_t50 - k_t57;
    const s_t k_t59 = s_t(4)*scaled_tensor5;
    const s_t k_t60 = k_t48 + k_t59;
    const s_t k_t61 = k_t20 + k_t56 + k_t60;
    const s_t k_t62 = s_t(4)*scaled_tensor1;
    const s_t k_t63 = k_t16 + k_t52 + k_t59 + k_t62;
    const s_t k_t64 = -k_t54 - k_t55 - k_t62;
    const s_t k_t65 = -k_t16 - k_t20 - k_t55;
    const s_t k_t66 = -k_t47 - k_t52 - k_t60;
    const s_t k_t67 = -k_t16 - k_t48 - k_t9;
    const s_t k_t68 = k_t57 + k_t62 + k_t9;
    const s_t k_t69 = k_t53 + k_t55;
    const s_t k_t70 = -k_t20 - k_t52 - k_t9;
    const s_t k_t71 = k_t47 + k_t54;
    stiffness[0][lane] = k_t0 + k_t1 + k_t2 + s_t(6)*scaled_tensor1 + s_t(6)*scaled_tensor2 + s_t(6)*scaled_tensor5;
    stiffness[1][lane] = k_t4;
    stiffness[2][lane] = k_t6;
    stiffness[3][lane] = k_t8;
    stiffness[4][lane] = k_t13;
    stiffness[5][lane] = k_t15;
    stiffness[6][lane] = k_t19;
    stiffness[7][lane] = k_t21;
    stiffness[8][lane] = k_t23;
    stiffness[9][lane] = k_t25;
    stiffness[10][lane] = k_t4;
    stiffness[11][lane] = k_t0;
    stiffness[12][lane] = k_t26;
    stiffness[13][lane] = k_t27;
    stiffness[14][lane] = k_t30;
    stiffness[15][lane] = k_t31;
    stiffness[16][lane] = k_t3;
    stiffness[17][lane] = k_t22;
    stiffness[18][lane] = k_t32;
    stiffness[19][lane] = k_t33;
    stiffness[20][lane] = k_t6;
    stiffness[21][lane] = k_t26;
    stiffness[22][lane] = k_t1;
    stiffness[23][lane] = k_t34;
    stiffness[24][lane] = k_t5;
    stiffness[25][lane] = k_t35;
    stiffness[26][lane] = k_t37;
    stiffness[27][lane] = k_t38;
    stiffness[28][lane] = k_t39;
    stiffness[29][lane] = k_t40;
    stiffness[30][lane] = k_t8;
    stiffness[31][lane] = k_t27;
    stiffness[32][lane] = k_t34;
    stiffness[33][lane] = k_t2;
    stiffness[34][lane] = k_t7;
    stiffness[35][lane] = k_t41;
    stiffness[36][lane] = k_t42;
    stiffness[37][lane] = k_t43;
    stiffness[38][lane] = k_t45;
    stiffness[39][lane] = k_t46;
    stiffness[40][lane] = k_t13;
    stiffness[41][lane] = k_t30;
    stiffness[42][lane] = k_t5;
    stiffness[43][lane] = k_t7;
    stiffness[44][lane] = k_t51 + k_t54 + s_t(16)*scaled_tensor5;
    stiffness[45][lane] = k_t58;
    stiffness[46][lane] = k_t61;
    stiffness[47][lane] = k_t63;
    stiffness[48][lane] = k_t64;
    stiffness[49][lane] = k_t65;
    stiffness[50][lane] = k_t15;
    stiffness[51][lane] = k_t31;
    stiffness[52][lane] = k_t35;
    stiffness[53][lane] = k_t41;
    stiffness[54][lane] = k_t58;
    stiffness[55][lane] = k_t51;
    stiffness[56][lane] = k_t66;
    stiffness[57][lane] = k_t67;
    stiffness[58][lane] = k_t68;
    stiffness[59][lane] = k_t63;
    stiffness[60][lane] = k_t19;
    stiffness[61][lane] = k_t3;
    stiffness[62][lane] = k_t37;
    stiffness[63][lane] = k_t42;
    stiffness[64][lane] = k_t61;
    stiffness[65][lane] = k_t66;
    stiffness[66][lane] = k_t51 + k_t69 + s_t(16)*scaled_tensor2;
    stiffness[67][lane] = k_t68;
    stiffness[68][lane] = k_t70;
    stiffness[69][lane] = k_t64;
    stiffness[70][lane] = k_t21;
    stiffness[71][lane] = k_t22;
    stiffness[72][lane] = k_t38;
    stiffness[73][lane] = k_t43;
    stiffness[74][lane] = k_t63;
    stiffness[75][lane] = k_t67;
    stiffness[76][lane] = k_t68;
    stiffness[77][lane] = k_t49 + k_t55 + k_t71 + s_t(16)*scaled_tensor1;
    stiffness[78][lane] = k_t66;
    stiffness[79][lane] = k_t58;
    stiffness[80][lane] = k_t23;
    stiffness[81][lane] = k_t32;
    stiffness[82][lane] = k_t39;
    stiffness[83][lane] = k_t45;
    stiffness[84][lane] = k_t64;
    stiffness[85][lane] = k_t68;
    stiffness[86][lane] = k_t70;
    stiffness[87][lane] = k_t66;
    stiffness[88][lane] = k_t71;
    stiffness[89][lane] = k_t61;
    stiffness[90][lane] = k_t25;
    stiffness[91][lane] = k_t33;
    stiffness[92][lane] = k_t40;
    stiffness[93][lane] = k_t46;
    stiffness[94][lane] = k_t65;
    stiffness[95][lane] = k_t63;
    stiffness[96][lane] = k_t64;
    stiffness[97][lane] = k_t58;
    stiffness[98][lane] = k_t61;
    stiffness[99][lane] = k_t49 + k_t69;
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
