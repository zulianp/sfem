#ifndef LAPLACE_D3_SIMPLEX_HESSIAN_CUH
#define LAPLACE_D3_SIMPLEX_HESSIAN_CUH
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
#include "sfem_cuda_CooperativeAssembly.cuh"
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
static __host__ __device__ __forceinline__ void laplace_d3_simplex_direct_hessian_reference_element_matrix(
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
    const s_t adj_q[ND * ND] = {adj_value0, adj_value1, adj_value2, adj_value3, adj_value4, adj_value5, adj_value6, adj_value7, adj_value8};
    point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);
  }
  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_direct_hessian_reference_point_tangent(
    const int q,
    const s_t *const RSTR adj,
    const s_t det,
    const s_t *const RSTR,
    const s_t *const RSTR,
    const s_t *const RSTR,
    const s_t *const RSTR q_weight,
    const s_t kappa,
    s_t *const RSTR T
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(NS > 0, "NS must be positive");
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  const s_t qw = q_weight[q];
  const s_t adj_value0 = adj[0];
  const s_t adj_value1 = adj[1];
  const s_t adj_value2 = adj[2];
  const s_t adj_value3 = adj[3];
  const s_t adj_value4 = adj[4];
  const s_t adj_value5 = adj[5];
  const s_t adj_value6 = adj[6];
  const s_t adj_value7 = adj[7];
  const s_t adj_value8 = adj[8];
  const s_t det_value0 = det;
  const s_t idet = s_t(1) / det_value0;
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
  const s_t adj_q[ND * ND] = {adj_value0, adj_value1, adj_value2, adj_value3, adj_value4, adj_value5, adj_value6, adj_value7, adj_value8};
  sfem::cooperative::pullback_symmetric<s_t, NC, ND>(adj_q, qw * idet, D, T);
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_direct_hessian_element_matrix(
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
  const s_t hessian_tmp0 = ((s_t(1) / s_t(6)))*idet*kappa;
  const s_t hessian_tmp1 = hessian_tmp0*(-adj_value0 - adj_value3 - adj_value6);
  const s_t hessian_tmp2 = hessian_tmp0*(-adj_value1 - adj_value4 - adj_value7);
  const s_t hessian_tmp3 = hessian_tmp0*(-adj_value2 - adj_value5 - adj_value8);
  const s_t hessian_tmp4 = adj_value0*hessian_tmp1 + adj_value1*hessian_tmp2 + adj_value2*hessian_tmp3;
  const s_t hessian_tmp5 = adj_value3*hessian_tmp1 + adj_value4*hessian_tmp2 + adj_value5*hessian_tmp3;
  const s_t hessian_tmp6 = adj_value6*hessian_tmp1 + adj_value7*hessian_tmp2 + adj_value8*hessian_tmp3;
  const s_t hessian_tmp7 = pow_2(adj_value0)*hessian_tmp0 + pow_2(adj_value1)*hessian_tmp0 + pow_2(adj_value2)*hessian_tmp0;
  const s_t hessian_tmp8 = adj_value0*hessian_tmp0;
  const s_t hessian_tmp9 = adj_value1*hessian_tmp0;
  const s_t hessian_tmp10 = adj_value2*hessian_tmp0;
  const s_t hessian_tmp11 = adj_value3*hessian_tmp8 + adj_value4*hessian_tmp9 + adj_value5*hessian_tmp10;
  const s_t hessian_tmp12 = adj_value6*hessian_tmp8 + adj_value7*hessian_tmp9 + adj_value8*hessian_tmp10;
  const s_t hessian_tmp13 = pow_2(adj_value3)*hessian_tmp0 + pow_2(adj_value4)*hessian_tmp0 + pow_2(adj_value5)*hessian_tmp0;
  const s_t hessian_tmp14 = adj_value3*adj_value6*hessian_tmp0 + adj_value4*adj_value7*hessian_tmp0 + adj_value5*adj_value8*hessian_tmp0;
  const s_t hessian_tmp15 = pow_2(adj_value6)*hessian_tmp0 + pow_2(adj_value7)*hessian_tmp0 + pow_2(adj_value8)*hessian_tmp0;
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

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_affine_hessian_block_diag_sym_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NS == 4, "NS does not match the element");
  {
    const s_t metric_scale = s_t(6)*kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[0]*metric_scale;
    const s_t t01_00 = geom_metric1[0]*t_t0;
    const s_t t02_00 = geom_metric2[0]*t_t0;
    const s_t t11_00 = geom_metric3[0]*metric_scale;
    const s_t t12_00 = geom_metric4[0]*t_t0;
    const s_t t22_00 = geom_metric5[0]*metric_scale;
    const s_t d_t0 = ((s_t(1) / s_t(6)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(6)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(6)))*t22_00;
    out_streams[0][0] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(6)))*t01_00 + ((s_t(1) / s_t(6)))*t02_00 + ((s_t(1) / s_t(6)))*t12_00;
    out_streams[1][0] += d_t0;
    out_streams[2][0] += d_t1;
    out_streams[3][0] += d_t2;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet10_affine_hessian_block_diag_sym_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NS == 10, "NS does not match the element");
  {
    const s_t metric_scale = s_t(6)*kappa;
    const s_t t_t0 = s_t(2)*metric_scale;
    const s_t t00_00 = geom_metric0[0]*metric_scale;
    const s_t t01_00 = geom_metric1[0]*t_t0;
    const s_t t02_00 = geom_metric2[0]*t_t0;
    const s_t t11_00 = geom_metric3[0]*metric_scale;
    const s_t t12_00 = geom_metric4[0]*t_t0;
    const s_t t22_00 = geom_metric5[0]*metric_scale;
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
    out_streams[0][0] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(10)))*t01_00 + ((s_t(1) / s_t(10)))*t02_00 + ((s_t(1) / s_t(10)))*t12_00;
    out_streams[1][0] += d_t0;
    out_streams[2][0] += d_t1;
    out_streams[3][0] += d_t2;
    out_streams[4][0] += d_t6 + d_t8 + ((s_t(4) / s_t(15)))*t12_00;
    out_streams[5][0] += d_t6;
    out_streams[6][0] += d_t10 + d_t6 + ((s_t(4) / s_t(15)))*t02_00;
    out_streams[7][0] += d_t5 + d_t8 + d_t9 + ((s_t(4) / s_t(15)))*t01_00;
    out_streams[8][0] += d_t3 + d_t8;
    out_streams[9][0] += d_t10 + d_t4;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_hessian_block_diag_sym_block(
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
  static constexpr int NO = 1;
  static constexpr int NP = 6;
  s_t pulled_back[NO * NP];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
    s_t (*const RSTR to) = &pulled_back[0];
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
        {
          out[0] += w0 * pulled_back[at0] + w1 * pulled_back[at1] + w2 * pulled_back[at2] + w3 * pulled_back[at3] + w4 * pulled_back[at4] + w5 * pulled_back[at5];
        }
      }
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
