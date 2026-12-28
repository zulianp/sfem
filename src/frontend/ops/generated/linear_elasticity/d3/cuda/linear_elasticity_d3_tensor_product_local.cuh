#ifndef LINEAR_ELASTICITY_D3_TENSOR_PRODUCT_LOCAL_CUH
#define LINEAR_ELASTICITY_D3_TENSOR_PRODUCT_LOCAL_CUH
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
#if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
#include "sfem_cuda_TensorProductMatrixCoreApply.cuh"
#endif
namespace sfem {
namespace codegen {

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_objective_at_state_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR adj_q4 = adj4 + q * geometry_stride;
    const s_t *const RSTR adj_q5 = adj5 + q * geometry_stride;
    const s_t *const RSTR adj_q6 = adj6 + q * geometry_stride;
    const s_t *const RSTR adj_q7 = adj7 + q * geometry_stride;
    const s_t *const RSTR adj_q8 = adj8 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    {
      const s_t adj_value0 = adj_q0[0];
      const s_t adj_value1 = adj_q1[0];
      const s_t adj_value2 = adj_q2[0];
      const s_t adj_value3 = adj_q3[0];
      const s_t adj_value4 = adj_q4[0];
      const s_t adj_value5 = adj_q5[0];
      const s_t adj_value6 = adj_q6[0];
      const s_t adj_value7 = adj_q7[0];
      const s_t adj_value8 = adj_q8[0];
      const s_t det_value0 = det_q0[0];
      s_t gu[9];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      gu[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      gu[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      gu[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      gu[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      gu[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      gu[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu[0] + gu[4] + gu[8]) + mu*(pow_2(gu[0]) + pow_2(gu[4]) + pow_2(gu[8]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[1] + ((s_t(1) / s_t(2)))*gu[3]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[2] + ((s_t(1) / s_t(2)))*gu[6]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[5] + ((s_t(1) / s_t(2)))*gu[7])));
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_objective_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    linear_elasticity_d3_tensor_product_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, lmbda, mu, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t grad_h_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR adj_q4 = adj4 + q * geometry_stride;
    const s_t *const RSTR adj_q5 = adj5 + q * geometry_stride;
    const s_t *const RSTR adj_q6 = adj6 + q * geometry_stride;
    const s_t *const RSTR adj_q7 = adj7 + q * geometry_stride;
    const s_t *const RSTR adj_q8 = adj8 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    s_t gu_base_v[9];
    s_t trial_grad_v[9];
    {
      const s_t adj_value0 = adj_q0[0];
      const s_t adj_value1 = adj_q1[0];
      const s_t adj_value2 = adj_q2[0];
      const s_t adj_value3 = adj_q3[0];
      const s_t adj_value4 = adj_q4[0];
      const s_t adj_value5 = adj_q5[0];
      const s_t adj_value6 = adj_q6[0];
      const s_t adj_value7 = adj_q7[0];
      const s_t adj_value8 = adj_q8[0];
      const s_t det_value0 = det_q0[0];
      const s_t idet = s_t(1) / det_value0;
      gu_base_v[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      trial_grad_v[0] = (grad_h_ref0[0] * adj_value0 + grad_h_ref1[0] * adj_value3 + grad_h_ref2[0] * adj_value6) * idet;
      gu_base_v[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      trial_grad_v[1] = (grad_h_ref0[0] * adj_value1 + grad_h_ref1[0] * adj_value4 + grad_h_ref2[0] * adj_value7) * idet;
      gu_base_v[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      trial_grad_v[2] = (grad_h_ref0[0] * adj_value2 + grad_h_ref1[0] * adj_value5 + grad_h_ref2[0] * adj_value8) * idet;
      gu_base_v[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      trial_grad_v[3] = (grad_h_ref3[0] * adj_value0 + grad_h_ref4[0] * adj_value3 + grad_h_ref5[0] * adj_value6) * idet;
      gu_base_v[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      trial_grad_v[4] = (grad_h_ref3[0] * adj_value1 + grad_h_ref4[0] * adj_value4 + grad_h_ref5[0] * adj_value7) * idet;
      gu_base_v[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      trial_grad_v[5] = (grad_h_ref3[0] * adj_value2 + grad_h_ref4[0] * adj_value5 + grad_h_ref5[0] * adj_value8) * idet;
      gu_base_v[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      trial_grad_v[6] = (grad_h_ref6[0] * adj_value0 + grad_h_ref7[0] * adj_value3 + grad_h_ref8[0] * adj_value6) * idet;
      gu_base_v[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      trial_grad_v[7] = (grad_h_ref6[0] * adj_value1 + grad_h_ref7[0] * adj_value4 + grad_h_ref8[0] * adj_value7) * idet;
      gu_base_v[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
      trial_grad_v[8] = (grad_h_ref6[0] * adj_value2 + grad_h_ref7[0] * adj_value5 + grad_h_ref8[0] * adj_value8) * idet;
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      {
        const s_t det_value0 = det_q0[0];
        s_t gu[9];
        gu[0] = gu_base_v[0] + alpha * trial_grad_v[0];
        gu[1] = gu_base_v[1] + alpha * trial_grad_v[1];
        gu[2] = gu_base_v[2] + alpha * trial_grad_v[2];
        gu[3] = gu_base_v[3] + alpha * trial_grad_v[3];
        gu[4] = gu_base_v[4] + alpha * trial_grad_v[4];
        gu[5] = gu_base_v[5] + alpha * trial_grad_v[5];
        gu[6] = gu_base_v[6] + alpha * trial_grad_v[6];
        gu[7] = gu_base_v[7] + alpha * trial_grad_v[7];
        gu[8] = gu_base_v[8] + alpha * trial_grad_v[8];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu[0] + gu[4] + gu[8]) + mu*(pow_2(gu[0]) + pow_2(gu[4]) + pow_2(gu[8]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[1] + ((s_t(1) / s_t(2)))*gu[3]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[2] + ((s_t(1) / s_t(2)))*gu[6]) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu[5] + ((s_t(1) / s_t(2)))*gu[7])));
      }
    }
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_hex8_affine_objective_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NS == 8, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    {
      const s_t adj_value0 = adj0[0];
      const s_t adj_value1 = adj1[0];
      const s_t adj_value2 = adj2[0];
      const s_t adj_value3 = adj3[0];
      const s_t adj_value4 = adj4[0];
      const s_t adj_value5 = adj5[0];
      const s_t adj_value6 = adj6[0];
      const s_t adj_value7 = adj7[0];
      const s_t adj_value8 = adj8[0];
      const s_t weight1 = ((s_t(1) / s_t(144)))/det0[0];
      const s_t lmbda_w1 = lmbda*weight1;
      const s_t mu_w1 = mu*weight1;
      const s_t weight3 = s_t(3)*weight1;
      const s_t lmbda_w3 = lmbda*weight3;
      const s_t mu_w3 = mu*weight3;
      const s_t weight9 = s_t(9)*weight1;
      const s_t lmbda_w9 = lmbda*weight9;
      const s_t mu_w9 = mu*weight9;
      const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
      const s_t u_less1_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
      const s_t u_less2_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
      const s_t u_less3_0 = sfem_less_first(u_streams[9][0], u_streams[0][0]);
      const s_t u_less4_0 = sfem_less_first(u_streams[12][0], u_streams[0][0]);
      const s_t u_less5_0 = sfem_less_first(u_streams[15][0], u_streams[0][0]);
      const s_t u_less6_0 = sfem_less_first(u_streams[18][0], u_streams[0][0]);
      const s_t u_less7_0 = sfem_less_first(u_streams[21][0], u_streams[0][0]);
      const s_t u_s0_0 = u_less0_0 + u_less1_0;
      const s_t u_s1_0 = u_less2_0 + u_less3_0;
      const s_t u_s2_0 = u_less4_0 + u_less5_0;
      const s_t u_s3_0 = u_less6_0 + u_less7_0;
      const s_t u_d0_0 = -u_less0_0 + u_less1_0;
      const s_t u_d1_0 = -u_less2_0 + u_less3_0;
      const s_t u_d2_0 = -u_less4_0 + u_less5_0;
      const s_t u_d3_0 = -u_less6_0 + u_less7_0;
      const s_t u_ss0_0 = u_s0_0 + u_s1_0;
      const s_t u_ss1_0 = u_s2_0 + u_s3_0;
      const s_t u_sd0_0 = -u_s0_0 + u_s1_0;
      const s_t u_sd1_0 = -u_s2_0 + u_s3_0;
      const s_t u_ds0_0 = u_d0_0 + u_d1_0;
      const s_t u_ds1_0 = u_d2_0 + u_d3_0;
      const s_t u_dd0_0 = -u_d0_0 + u_d1_0;
      const s_t u_dd1_0 = -u_d2_0 + u_d3_0;
      const s_t u_dss_0 = u_ds0_0 + u_ds1_0;
      const s_t u_sds_0 = u_sd0_0 + u_sd1_0;
      const s_t u_dds_0 = u_dd0_0 + u_dd1_0;
      const s_t u_ssd_0 = -u_ss0_0 + u_ss1_0;
      const s_t u_dsd_0 = -u_ds0_0 + u_ds1_0;
      const s_t u_sdd_0 = -u_sd0_0 + u_sd1_0;
      const s_t u_ddd_0 = -u_dd0_0 + u_dd1_0;
      const s_t u_less0_1 = sfem_less_first(u_streams[1][0], u_streams[1][0]);
      const s_t u_less1_1 = sfem_less_first(u_streams[4][0], u_streams[1][0]);
      const s_t u_less2_1 = sfem_less_first(u_streams[7][0], u_streams[1][0]);
      const s_t u_less3_1 = sfem_less_first(u_streams[10][0], u_streams[1][0]);
      const s_t u_less4_1 = sfem_less_first(u_streams[13][0], u_streams[1][0]);
      const s_t u_less5_1 = sfem_less_first(u_streams[16][0], u_streams[1][0]);
      const s_t u_less6_1 = sfem_less_first(u_streams[19][0], u_streams[1][0]);
      const s_t u_less7_1 = sfem_less_first(u_streams[22][0], u_streams[1][0]);
      const s_t u_s0_1 = u_less0_1 + u_less1_1;
      const s_t u_s1_1 = u_less2_1 + u_less3_1;
      const s_t u_s2_1 = u_less4_1 + u_less5_1;
      const s_t u_s3_1 = u_less6_1 + u_less7_1;
      const s_t u_d0_1 = -u_less0_1 + u_less1_1;
      const s_t u_d1_1 = -u_less2_1 + u_less3_1;
      const s_t u_d2_1 = -u_less4_1 + u_less5_1;
      const s_t u_d3_1 = -u_less6_1 + u_less7_1;
      const s_t u_ss0_1 = u_s0_1 + u_s1_1;
      const s_t u_ss1_1 = u_s2_1 + u_s3_1;
      const s_t u_sd0_1 = -u_s0_1 + u_s1_1;
      const s_t u_sd1_1 = -u_s2_1 + u_s3_1;
      const s_t u_ds0_1 = u_d0_1 + u_d1_1;
      const s_t u_ds1_1 = u_d2_1 + u_d3_1;
      const s_t u_dd0_1 = -u_d0_1 + u_d1_1;
      const s_t u_dd1_1 = -u_d2_1 + u_d3_1;
      const s_t u_dss_1 = u_ds0_1 + u_ds1_1;
      const s_t u_sds_1 = u_sd0_1 + u_sd1_1;
      const s_t u_dds_1 = u_dd0_1 + u_dd1_1;
      const s_t u_ssd_1 = -u_ss0_1 + u_ss1_1;
      const s_t u_dsd_1 = -u_ds0_1 + u_ds1_1;
      const s_t u_sdd_1 = -u_sd0_1 + u_sd1_1;
      const s_t u_ddd_1 = -u_dd0_1 + u_dd1_1;
      const s_t u_less0_2 = sfem_less_first(u_streams[2][0], u_streams[2][0]);
      const s_t u_less1_2 = sfem_less_first(u_streams[5][0], u_streams[2][0]);
      const s_t u_less2_2 = sfem_less_first(u_streams[8][0], u_streams[2][0]);
      const s_t u_less3_2 = sfem_less_first(u_streams[11][0], u_streams[2][0]);
      const s_t u_less4_2 = sfem_less_first(u_streams[14][0], u_streams[2][0]);
      const s_t u_less5_2 = sfem_less_first(u_streams[17][0], u_streams[2][0]);
      const s_t u_less6_2 = sfem_less_first(u_streams[20][0], u_streams[2][0]);
      const s_t u_less7_2 = sfem_less_first(u_streams[23][0], u_streams[2][0]);
      const s_t u_s0_2 = u_less0_2 + u_less1_2;
      const s_t u_s1_2 = u_less2_2 + u_less3_2;
      const s_t u_s2_2 = u_less4_2 + u_less5_2;
      const s_t u_s3_2 = u_less6_2 + u_less7_2;
      const s_t u_d0_2 = -u_less0_2 + u_less1_2;
      const s_t u_d1_2 = -u_less2_2 + u_less3_2;
      const s_t u_d2_2 = -u_less4_2 + u_less5_2;
      const s_t u_d3_2 = -u_less6_2 + u_less7_2;
      const s_t u_ss0_2 = u_s0_2 + u_s1_2;
      const s_t u_ss1_2 = u_s2_2 + u_s3_2;
      const s_t u_sd0_2 = -u_s0_2 + u_s1_2;
      const s_t u_sd1_2 = -u_s2_2 + u_s3_2;
      const s_t u_ds0_2 = u_d0_2 + u_d1_2;
      const s_t u_ds1_2 = u_d2_2 + u_d3_2;
      const s_t u_dd0_2 = -u_d0_2 + u_d1_2;
      const s_t u_dd1_2 = -u_d2_2 + u_d3_2;
      const s_t u_dss_2 = u_ds0_2 + u_ds1_2;
      const s_t u_sds_2 = u_sd0_2 + u_sd1_2;
      const s_t u_dds_2 = u_dd0_2 + u_dd1_2;
      const s_t u_ssd_2 = -u_ss0_2 + u_ss1_2;
      const s_t u_dsd_2 = -u_ds0_2 + u_ds1_2;
      const s_t u_sdd_2 = -u_sd0_2 + u_sd1_2;
      const s_t u_ddd_2 = -u_dd0_2 + u_dd1_2;
      const s_t u_grad0_0 = adj_value0*u_dss_0 + adj_value3*u_sds_0 + adj_value6*u_ssd_0;
      const s_t u_grad0_1 = adj_value1*u_dss_0 + adj_value4*u_sds_0 + adj_value7*u_ssd_0;
      const s_t u_grad0_2 = adj_value2*u_dss_0 + adj_value5*u_sds_0 + adj_value8*u_ssd_0;
      const s_t u_grad0_3 = adj_value0*u_dss_1 + adj_value3*u_sds_1 + adj_value6*u_ssd_1;
      const s_t u_grad0_4 = adj_value1*u_dss_1 + adj_value4*u_sds_1 + adj_value7*u_ssd_1;
      const s_t u_grad0_5 = adj_value2*u_dss_1 + adj_value5*u_sds_1 + adj_value8*u_ssd_1;
      const s_t u_grad0_6 = adj_value0*u_dss_2 + adj_value3*u_sds_2 + adj_value6*u_ssd_2;
      const s_t u_grad0_7 = adj_value1*u_dss_2 + adj_value4*u_sds_2 + adj_value7*u_ssd_2;
      const s_t u_grad0_8 = adj_value2*u_dss_2 + adj_value5*u_sds_2 + adj_value8*u_ssd_2;
      const s_t u_mode0_t0 = s_t(2)*mu_w9;
      const s_t u_mode0_t1 = lmbda_w9*u_grad0_0 + lmbda_w9*u_grad0_4 + lmbda_w9*u_grad0_8;
      const s_t u_mode0_t2 = mu_w9*u_grad0_1 + mu_w9*u_grad0_3;
      const s_t u_mode0_t3 = mu_w9*u_grad0_2 + mu_w9*u_grad0_6;
      const s_t u_mode0_t4 = mu_w9*u_grad0_5 + mu_w9*u_grad0_7;
      const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_1 = u_mode0_t2;
      const s_t u_flux0_2 = u_mode0_t3;
      const s_t u_flux0_3 = u_mode0_t2;
      const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_5 = u_mode0_t4;
      const s_t u_flux0_6 = u_mode0_t3;
      const s_t u_flux0_7 = u_mode0_t4;
      const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
      const s_t u_grad1_0 = adj_value3*u_dds_0 + adj_value6*u_dsd_0;
      const s_t u_grad1_1 = adj_value4*u_dds_0 + adj_value7*u_dsd_0;
      const s_t u_grad1_2 = adj_value5*u_dds_0 + adj_value8*u_dsd_0;
      const s_t u_grad1_3 = adj_value3*u_dds_1 + adj_value6*u_dsd_1;
      const s_t u_grad1_4 = adj_value4*u_dds_1 + adj_value7*u_dsd_1;
      const s_t u_grad1_5 = adj_value5*u_dds_1 + adj_value8*u_dsd_1;
      const s_t u_grad1_6 = adj_value3*u_dds_2 + adj_value6*u_dsd_2;
      const s_t u_grad1_7 = adj_value4*u_dds_2 + adj_value7*u_dsd_2;
      const s_t u_grad1_8 = adj_value5*u_dds_2 + adj_value8*u_dsd_2;
      const s_t u_mode1_t0 = s_t(2)*mu_w3;
      const s_t u_mode1_t1 = lmbda_w3*u_grad1_0 + lmbda_w3*u_grad1_4 + lmbda_w3*u_grad1_8;
      const s_t u_mode1_t2 = mu_w3*u_grad1_1 + mu_w3*u_grad1_3;
      const s_t u_mode1_t3 = mu_w3*u_grad1_2 + mu_w3*u_grad1_6;
      const s_t u_mode1_t4 = mu_w3*u_grad1_5 + mu_w3*u_grad1_7;
      const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
      const s_t u_flux1_1 = u_mode1_t2;
      const s_t u_flux1_2 = u_mode1_t3;
      const s_t u_flux1_3 = u_mode1_t2;
      const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
      const s_t u_flux1_5 = u_mode1_t4;
      const s_t u_flux1_6 = u_mode1_t3;
      const s_t u_flux1_7 = u_mode1_t4;
      const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
      const s_t u_grad2_0 = adj_value0*u_dds_0 + adj_value6*u_sdd_0;
      const s_t u_grad2_1 = adj_value1*u_dds_0 + adj_value7*u_sdd_0;
      const s_t u_grad2_2 = adj_value2*u_dds_0 + adj_value8*u_sdd_0;
      const s_t u_grad2_3 = adj_value0*u_dds_1 + adj_value6*u_sdd_1;
      const s_t u_grad2_4 = adj_value1*u_dds_1 + adj_value7*u_sdd_1;
      const s_t u_grad2_5 = adj_value2*u_dds_1 + adj_value8*u_sdd_1;
      const s_t u_grad2_6 = adj_value0*u_dds_2 + adj_value6*u_sdd_2;
      const s_t u_grad2_7 = adj_value1*u_dds_2 + adj_value7*u_sdd_2;
      const s_t u_grad2_8 = adj_value2*u_dds_2 + adj_value8*u_sdd_2;
      const s_t u_mode2_t0 = s_t(2)*mu_w3;
      const s_t u_mode2_t1 = lmbda_w3*u_grad2_0 + lmbda_w3*u_grad2_4 + lmbda_w3*u_grad2_8;
      const s_t u_mode2_t2 = mu_w3*u_grad2_1 + mu_w3*u_grad2_3;
      const s_t u_mode2_t3 = mu_w3*u_grad2_2 + mu_w3*u_grad2_6;
      const s_t u_mode2_t4 = mu_w3*u_grad2_5 + mu_w3*u_grad2_7;
      const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
      const s_t u_flux2_1 = u_mode2_t2;
      const s_t u_flux2_2 = u_mode2_t3;
      const s_t u_flux2_3 = u_mode2_t2;
      const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
      const s_t u_flux2_5 = u_mode2_t4;
      const s_t u_flux2_6 = u_mode2_t3;
      const s_t u_flux2_7 = u_mode2_t4;
      const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
      const s_t u_grad3_0 = adj_value0*u_dsd_0 + adj_value3*u_sdd_0;
      const s_t u_grad3_1 = adj_value1*u_dsd_0 + adj_value4*u_sdd_0;
      const s_t u_grad3_2 = adj_value2*u_dsd_0 + adj_value5*u_sdd_0;
      const s_t u_grad3_3 = adj_value0*u_dsd_1 + adj_value3*u_sdd_1;
      const s_t u_grad3_4 = adj_value1*u_dsd_1 + adj_value4*u_sdd_1;
      const s_t u_grad3_5 = adj_value2*u_dsd_1 + adj_value5*u_sdd_1;
      const s_t u_grad3_6 = adj_value0*u_dsd_2 + adj_value3*u_sdd_2;
      const s_t u_grad3_7 = adj_value1*u_dsd_2 + adj_value4*u_sdd_2;
      const s_t u_grad3_8 = adj_value2*u_dsd_2 + adj_value5*u_sdd_2;
      const s_t u_mode3_t0 = s_t(2)*mu_w3;
      const s_t u_mode3_t1 = lmbda_w3*u_grad3_0 + lmbda_w3*u_grad3_4 + lmbda_w3*u_grad3_8;
      const s_t u_mode3_t2 = mu_w3*u_grad3_1 + mu_w3*u_grad3_3;
      const s_t u_mode3_t3 = mu_w3*u_grad3_2 + mu_w3*u_grad3_6;
      const s_t u_mode3_t4 = mu_w3*u_grad3_5 + mu_w3*u_grad3_7;
      const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
      const s_t u_flux3_1 = u_mode3_t2;
      const s_t u_flux3_2 = u_mode3_t3;
      const s_t u_flux3_3 = u_mode3_t2;
      const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
      const s_t u_flux3_5 = u_mode3_t4;
      const s_t u_flux3_6 = u_mode3_t3;
      const s_t u_flux3_7 = u_mode3_t4;
      const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
      const s_t u_grad4_0 = adj_value0*u_ddd_0;
      const s_t u_grad4_1 = adj_value1*u_ddd_0;
      const s_t u_grad4_2 = adj_value2*u_ddd_0;
      const s_t u_grad4_3 = adj_value0*u_ddd_1;
      const s_t u_grad4_4 = adj_value1*u_ddd_1;
      const s_t u_grad4_5 = adj_value2*u_ddd_1;
      const s_t u_grad4_6 = adj_value0*u_ddd_2;
      const s_t u_grad4_7 = adj_value1*u_ddd_2;
      const s_t u_grad4_8 = adj_value2*u_ddd_2;
      const s_t u_mode4_t0 = s_t(2)*mu_w1;
      const s_t u_mode4_t1 = lmbda_w1*u_grad4_0 + lmbda_w1*u_grad4_4 + lmbda_w1*u_grad4_8;
      const s_t u_mode4_t2 = mu_w1*u_grad4_1 + mu_w1*u_grad4_3;
      const s_t u_mode4_t3 = mu_w1*u_grad4_2 + mu_w1*u_grad4_6;
      const s_t u_mode4_t4 = mu_w1*u_grad4_5 + mu_w1*u_grad4_7;
      const s_t u_flux4_0 = u_grad4_0*u_mode4_t0 + u_mode4_t1;
      const s_t u_flux4_1 = u_mode4_t2;
      const s_t u_flux4_2 = u_mode4_t3;
      const s_t u_flux4_3 = u_mode4_t2;
      const s_t u_flux4_4 = u_grad4_4*u_mode4_t0 + u_mode4_t1;
      const s_t u_flux4_5 = u_mode4_t4;
      const s_t u_flux4_6 = u_mode4_t3;
      const s_t u_flux4_7 = u_mode4_t4;
      const s_t u_flux4_8 = u_grad4_8*u_mode4_t0 + u_mode4_t1;
      const s_t u_grad5_0 = adj_value3*u_ddd_0;
      const s_t u_grad5_1 = adj_value4*u_ddd_0;
      const s_t u_grad5_2 = adj_value5*u_ddd_0;
      const s_t u_grad5_3 = adj_value3*u_ddd_1;
      const s_t u_grad5_4 = adj_value4*u_ddd_1;
      const s_t u_grad5_5 = adj_value5*u_ddd_1;
      const s_t u_grad5_6 = adj_value3*u_ddd_2;
      const s_t u_grad5_7 = adj_value4*u_ddd_2;
      const s_t u_grad5_8 = adj_value5*u_ddd_2;
      const s_t u_mode5_t0 = s_t(2)*mu_w1;
      const s_t u_mode5_t1 = lmbda_w1*u_grad5_0 + lmbda_w1*u_grad5_4 + lmbda_w1*u_grad5_8;
      const s_t u_mode5_t2 = mu_w1*u_grad5_1 + mu_w1*u_grad5_3;
      const s_t u_mode5_t3 = mu_w1*u_grad5_2 + mu_w1*u_grad5_6;
      const s_t u_mode5_t4 = mu_w1*u_grad5_5 + mu_w1*u_grad5_7;
      const s_t u_flux5_0 = u_grad5_0*u_mode5_t0 + u_mode5_t1;
      const s_t u_flux5_1 = u_mode5_t2;
      const s_t u_flux5_2 = u_mode5_t3;
      const s_t u_flux5_3 = u_mode5_t2;
      const s_t u_flux5_4 = u_grad5_4*u_mode5_t0 + u_mode5_t1;
      const s_t u_flux5_5 = u_mode5_t4;
      const s_t u_flux5_6 = u_mode5_t3;
      const s_t u_flux5_7 = u_mode5_t4;
      const s_t u_flux5_8 = u_grad5_8*u_mode5_t0 + u_mode5_t1;
      const s_t u_grad6_0 = adj_value6*u_ddd_0;
      const s_t u_grad6_1 = adj_value7*u_ddd_0;
      const s_t u_grad6_2 = adj_value8*u_ddd_0;
      const s_t u_grad6_3 = adj_value6*u_ddd_1;
      const s_t u_grad6_4 = adj_value7*u_ddd_1;
      const s_t u_grad6_5 = adj_value8*u_ddd_1;
      const s_t u_grad6_6 = adj_value6*u_ddd_2;
      const s_t u_grad6_7 = adj_value7*u_ddd_2;
      const s_t u_grad6_8 = adj_value8*u_ddd_2;
      const s_t u_mode6_t0 = s_t(2)*mu_w1;
      const s_t u_mode6_t1 = lmbda_w1*u_grad6_0 + lmbda_w1*u_grad6_4 + lmbda_w1*u_grad6_8;
      const s_t u_mode6_t2 = mu_w1*u_grad6_1 + mu_w1*u_grad6_3;
      const s_t u_mode6_t3 = mu_w1*u_grad6_2 + mu_w1*u_grad6_6;
      const s_t u_mode6_t4 = mu_w1*u_grad6_5 + mu_w1*u_grad6_7;
      const s_t u_flux6_0 = u_grad6_0*u_mode6_t0 + u_mode6_t1;
      const s_t u_flux6_1 = u_mode6_t2;
      const s_t u_flux6_2 = u_mode6_t3;
      const s_t u_flux6_3 = u_mode6_t2;
      const s_t u_flux6_4 = u_grad6_4*u_mode6_t0 + u_mode6_t1;
      const s_t u_flux6_5 = u_mode6_t4;
      const s_t u_flux6_6 = u_mode6_t3;
      const s_t u_flux6_7 = u_mode6_t4;
      const s_t u_flux6_8 = u_grad6_8*u_mode6_t0 + u_mode6_t1;
      const s_t ru_dss_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
      const s_t ru_sds_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
      const s_t ru_ssd_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
      const s_t ru_dss_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
      const s_t ru_sds_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
      const s_t ru_ssd_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
      const s_t ru_dss_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
      const s_t ru_sds_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
      const s_t ru_ssd_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
      const s_t ru_dds_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2 + adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
      const s_t ru_dsd_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2 + adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
      const s_t ru_dds_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5 + adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
      const s_t ru_dsd_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5 + adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
      const s_t ru_dds_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8 + adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
      const s_t ru_dsd_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8 + adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
      const s_t ru_sdd_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2 + adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
      const s_t ru_sdd_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5 + adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
      const s_t ru_sdd_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8 + adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
      const s_t ru_ddd_0 = adj_value0*u_flux4_0 + adj_value1*u_flux4_1 + adj_value2*u_flux4_2 + adj_value3*u_flux5_0 + adj_value4*u_flux5_1 + adj_value5*u_flux5_2 + adj_value6*u_flux6_0 + adj_value7*u_flux6_1 + adj_value8*u_flux6_2;
      const s_t ru_ddd_1 = adj_value0*u_flux4_3 + adj_value1*u_flux4_4 + adj_value2*u_flux4_5 + adj_value3*u_flux5_3 + adj_value4*u_flux5_4 + adj_value5*u_flux5_5 + adj_value6*u_flux6_3 + adj_value7*u_flux6_4 + adj_value8*u_flux6_5;
      const s_t ru_ddd_2 = adj_value0*u_flux4_6 + adj_value1*u_flux4_7 + adj_value2*u_flux4_8 + adj_value3*u_flux5_6 + adj_value4*u_flux5_7 + adj_value5*u_flux5_8 + adj_value6*u_flux6_6 + adj_value7*u_flux6_7 + adj_value8*u_flux6_8;
      value[0] += ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_ddd_1*u_ddd_1 + ((s_t(1) / s_t(2)))*ru_ddd_2*u_ddd_2 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dds_1*u_dds_1 + ((s_t(1) / s_t(2)))*ru_dds_2*u_dds_2 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dsd_1*u_dsd_1 + ((s_t(1) / s_t(2)))*ru_dsd_2*u_dsd_2 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_dss_1*u_dss_1 + ((s_t(1) / s_t(2)))*ru_dss_2*u_dss_2 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sdd_1*u_sdd_1 + ((s_t(1) / s_t(2)))*ru_sdd_2*u_sdd_2 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_sds_1*u_sds_1 + ((s_t(1) / s_t(2)))*ru_sds_2*u_sds_2 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0 + ((s_t(1) / s_t(2)))*ru_ssd_1*u_ssd_1 + ((s_t(1) / s_t(2)))*ru_ssd_2*u_ssd_2;
    }
    return;
  }
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t adj_value4 = adj4[0];
    const s_t adj_value5 = adj5[0];
    const s_t adj_value6 = adj6[0];
    const s_t adj_value7 = adj7[0];
    const s_t adj_value8 = adj8[0];
    const s_t weight1 = ((s_t(1) / s_t(144)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight3 = s_t(3)*weight1;
    const s_t lmbda_w3 = lmbda*weight3;
    const s_t mu_w3 = mu*weight3;
    const s_t weight9 = s_t(9)*weight1;
    const s_t lmbda_w9 = lmbda*weight9;
    const s_t mu_w9 = mu*weight9;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
    const s_t u_less1_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
    const s_t u_less2_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
    const s_t u_less3_0 = sfem_less_first(u_streams[9][0], u_streams[0][0]);
    const s_t u_less4_0 = sfem_less_first(u_streams[12][0], u_streams[0][0]);
    const s_t u_less5_0 = sfem_less_first(u_streams[15][0], u_streams[0][0]);
    const s_t u_less6_0 = sfem_less_first(u_streams[18][0], u_streams[0][0]);
    const s_t u_less7_0 = sfem_less_first(u_streams[21][0], u_streams[0][0]);
    const s_t u_s0_0 = u_less0_0 + u_less1_0;
    const s_t u_s1_0 = u_less2_0 + u_less3_0;
    const s_t u_s2_0 = u_less4_0 + u_less5_0;
    const s_t u_s3_0 = u_less6_0 + u_less7_0;
    const s_t u_d0_0 = -u_less0_0 + u_less1_0;
    const s_t u_d1_0 = -u_less2_0 + u_less3_0;
    const s_t u_d2_0 = -u_less4_0 + u_less5_0;
    const s_t u_d3_0 = -u_less6_0 + u_less7_0;
    const s_t u_ss0_0 = u_s0_0 + u_s1_0;
    const s_t u_ss1_0 = u_s2_0 + u_s3_0;
    const s_t u_sd0_0 = -u_s0_0 + u_s1_0;
    const s_t u_sd1_0 = -u_s2_0 + u_s3_0;
    const s_t u_ds0_0 = u_d0_0 + u_d1_0;
    const s_t u_ds1_0 = u_d2_0 + u_d3_0;
    const s_t u_dd0_0 = -u_d0_0 + u_d1_0;
    const s_t u_dd1_0 = -u_d2_0 + u_d3_0;
    const s_t u_dss_0 = u_ds0_0 + u_ds1_0;
    const s_t u_sds_0 = u_sd0_0 + u_sd1_0;
    const s_t u_dds_0 = u_dd0_0 + u_dd1_0;
    const s_t u_ssd_0 = -u_ss0_0 + u_ss1_0;
    const s_t u_dsd_0 = -u_ds0_0 + u_ds1_0;
    const s_t u_sdd_0 = -u_sd0_0 + u_sd1_0;
    const s_t u_ddd_0 = -u_dd0_0 + u_dd1_0;
    const s_t u_less0_1 = sfem_less_first(u_streams[1][0], u_streams[1][0]);
    const s_t u_less1_1 = sfem_less_first(u_streams[4][0], u_streams[1][0]);
    const s_t u_less2_1 = sfem_less_first(u_streams[7][0], u_streams[1][0]);
    const s_t u_less3_1 = sfem_less_first(u_streams[10][0], u_streams[1][0]);
    const s_t u_less4_1 = sfem_less_first(u_streams[13][0], u_streams[1][0]);
    const s_t u_less5_1 = sfem_less_first(u_streams[16][0], u_streams[1][0]);
    const s_t u_less6_1 = sfem_less_first(u_streams[19][0], u_streams[1][0]);
    const s_t u_less7_1 = sfem_less_first(u_streams[22][0], u_streams[1][0]);
    const s_t u_s0_1 = u_less0_1 + u_less1_1;
    const s_t u_s1_1 = u_less2_1 + u_less3_1;
    const s_t u_s2_1 = u_less4_1 + u_less5_1;
    const s_t u_s3_1 = u_less6_1 + u_less7_1;
    const s_t u_d0_1 = -u_less0_1 + u_less1_1;
    const s_t u_d1_1 = -u_less2_1 + u_less3_1;
    const s_t u_d2_1 = -u_less4_1 + u_less5_1;
    const s_t u_d3_1 = -u_less6_1 + u_less7_1;
    const s_t u_ss0_1 = u_s0_1 + u_s1_1;
    const s_t u_ss1_1 = u_s2_1 + u_s3_1;
    const s_t u_sd0_1 = -u_s0_1 + u_s1_1;
    const s_t u_sd1_1 = -u_s2_1 + u_s3_1;
    const s_t u_ds0_1 = u_d0_1 + u_d1_1;
    const s_t u_ds1_1 = u_d2_1 + u_d3_1;
    const s_t u_dd0_1 = -u_d0_1 + u_d1_1;
    const s_t u_dd1_1 = -u_d2_1 + u_d3_1;
    const s_t u_dss_1 = u_ds0_1 + u_ds1_1;
    const s_t u_sds_1 = u_sd0_1 + u_sd1_1;
    const s_t u_dds_1 = u_dd0_1 + u_dd1_1;
    const s_t u_ssd_1 = -u_ss0_1 + u_ss1_1;
    const s_t u_dsd_1 = -u_ds0_1 + u_ds1_1;
    const s_t u_sdd_1 = -u_sd0_1 + u_sd1_1;
    const s_t u_ddd_1 = -u_dd0_1 + u_dd1_1;
    const s_t u_less0_2 = sfem_less_first(u_streams[2][0], u_streams[2][0]);
    const s_t u_less1_2 = sfem_less_first(u_streams[5][0], u_streams[2][0]);
    const s_t u_less2_2 = sfem_less_first(u_streams[8][0], u_streams[2][0]);
    const s_t u_less3_2 = sfem_less_first(u_streams[11][0], u_streams[2][0]);
    const s_t u_less4_2 = sfem_less_first(u_streams[14][0], u_streams[2][0]);
    const s_t u_less5_2 = sfem_less_first(u_streams[17][0], u_streams[2][0]);
    const s_t u_less6_2 = sfem_less_first(u_streams[20][0], u_streams[2][0]);
    const s_t u_less7_2 = sfem_less_first(u_streams[23][0], u_streams[2][0]);
    const s_t u_s0_2 = u_less0_2 + u_less1_2;
    const s_t u_s1_2 = u_less2_2 + u_less3_2;
    const s_t u_s2_2 = u_less4_2 + u_less5_2;
    const s_t u_s3_2 = u_less6_2 + u_less7_2;
    const s_t u_d0_2 = -u_less0_2 + u_less1_2;
    const s_t u_d1_2 = -u_less2_2 + u_less3_2;
    const s_t u_d2_2 = -u_less4_2 + u_less5_2;
    const s_t u_d3_2 = -u_less6_2 + u_less7_2;
    const s_t u_ss0_2 = u_s0_2 + u_s1_2;
    const s_t u_ss1_2 = u_s2_2 + u_s3_2;
    const s_t u_sd0_2 = -u_s0_2 + u_s1_2;
    const s_t u_sd1_2 = -u_s2_2 + u_s3_2;
    const s_t u_ds0_2 = u_d0_2 + u_d1_2;
    const s_t u_ds1_2 = u_d2_2 + u_d3_2;
    const s_t u_dd0_2 = -u_d0_2 + u_d1_2;
    const s_t u_dd1_2 = -u_d2_2 + u_d3_2;
    const s_t u_dss_2 = u_ds0_2 + u_ds1_2;
    const s_t u_sds_2 = u_sd0_2 + u_sd1_2;
    const s_t u_dds_2 = u_dd0_2 + u_dd1_2;
    const s_t u_ssd_2 = -u_ss0_2 + u_ss1_2;
    const s_t u_dsd_2 = -u_ds0_2 + u_ds1_2;
    const s_t u_sdd_2 = -u_sd0_2 + u_sd1_2;
    const s_t u_ddd_2 = -u_dd0_2 + u_dd1_2;
    const s_t h_less0_0 = sfem_less_first(h_streams[0][0], h_streams[0][0]);
    const s_t h_less1_0 = sfem_less_first(h_streams[3][0], h_streams[0][0]);
    const s_t h_less2_0 = sfem_less_first(h_streams[6][0], h_streams[0][0]);
    const s_t h_less3_0 = sfem_less_first(h_streams[9][0], h_streams[0][0]);
    const s_t h_less4_0 = sfem_less_first(h_streams[12][0], h_streams[0][0]);
    const s_t h_less5_0 = sfem_less_first(h_streams[15][0], h_streams[0][0]);
    const s_t h_less6_0 = sfem_less_first(h_streams[18][0], h_streams[0][0]);
    const s_t h_less7_0 = sfem_less_first(h_streams[21][0], h_streams[0][0]);
    const s_t h_s0_0 = h_less0_0 + h_less1_0;
    const s_t h_s1_0 = h_less2_0 + h_less3_0;
    const s_t h_s2_0 = h_less4_0 + h_less5_0;
    const s_t h_s3_0 = h_less6_0 + h_less7_0;
    const s_t h_d0_0 = -h_less0_0 + h_less1_0;
    const s_t h_d1_0 = -h_less2_0 + h_less3_0;
    const s_t h_d2_0 = -h_less4_0 + h_less5_0;
    const s_t h_d3_0 = -h_less6_0 + h_less7_0;
    const s_t h_ss0_0 = h_s0_0 + h_s1_0;
    const s_t h_ss1_0 = h_s2_0 + h_s3_0;
    const s_t h_sd0_0 = -h_s0_0 + h_s1_0;
    const s_t h_sd1_0 = -h_s2_0 + h_s3_0;
    const s_t h_ds0_0 = h_d0_0 + h_d1_0;
    const s_t h_ds1_0 = h_d2_0 + h_d3_0;
    const s_t h_dd0_0 = -h_d0_0 + h_d1_0;
    const s_t h_dd1_0 = -h_d2_0 + h_d3_0;
    const s_t h_dss_0 = h_ds0_0 + h_ds1_0;
    const s_t h_sds_0 = h_sd0_0 + h_sd1_0;
    const s_t h_dds_0 = h_dd0_0 + h_dd1_0;
    const s_t h_ssd_0 = -h_ss0_0 + h_ss1_0;
    const s_t h_dsd_0 = -h_ds0_0 + h_ds1_0;
    const s_t h_sdd_0 = -h_sd0_0 + h_sd1_0;
    const s_t h_ddd_0 = -h_dd0_0 + h_dd1_0;
    const s_t h_less0_1 = sfem_less_first(h_streams[1][0], h_streams[1][0]);
    const s_t h_less1_1 = sfem_less_first(h_streams[4][0], h_streams[1][0]);
    const s_t h_less2_1 = sfem_less_first(h_streams[7][0], h_streams[1][0]);
    const s_t h_less3_1 = sfem_less_first(h_streams[10][0], h_streams[1][0]);
    const s_t h_less4_1 = sfem_less_first(h_streams[13][0], h_streams[1][0]);
    const s_t h_less5_1 = sfem_less_first(h_streams[16][0], h_streams[1][0]);
    const s_t h_less6_1 = sfem_less_first(h_streams[19][0], h_streams[1][0]);
    const s_t h_less7_1 = sfem_less_first(h_streams[22][0], h_streams[1][0]);
    const s_t h_s0_1 = h_less0_1 + h_less1_1;
    const s_t h_s1_1 = h_less2_1 + h_less3_1;
    const s_t h_s2_1 = h_less4_1 + h_less5_1;
    const s_t h_s3_1 = h_less6_1 + h_less7_1;
    const s_t h_d0_1 = -h_less0_1 + h_less1_1;
    const s_t h_d1_1 = -h_less2_1 + h_less3_1;
    const s_t h_d2_1 = -h_less4_1 + h_less5_1;
    const s_t h_d3_1 = -h_less6_1 + h_less7_1;
    const s_t h_ss0_1 = h_s0_1 + h_s1_1;
    const s_t h_ss1_1 = h_s2_1 + h_s3_1;
    const s_t h_sd0_1 = -h_s0_1 + h_s1_1;
    const s_t h_sd1_1 = -h_s2_1 + h_s3_1;
    const s_t h_ds0_1 = h_d0_1 + h_d1_1;
    const s_t h_ds1_1 = h_d2_1 + h_d3_1;
    const s_t h_dd0_1 = -h_d0_1 + h_d1_1;
    const s_t h_dd1_1 = -h_d2_1 + h_d3_1;
    const s_t h_dss_1 = h_ds0_1 + h_ds1_1;
    const s_t h_sds_1 = h_sd0_1 + h_sd1_1;
    const s_t h_dds_1 = h_dd0_1 + h_dd1_1;
    const s_t h_ssd_1 = -h_ss0_1 + h_ss1_1;
    const s_t h_dsd_1 = -h_ds0_1 + h_ds1_1;
    const s_t h_sdd_1 = -h_sd0_1 + h_sd1_1;
    const s_t h_ddd_1 = -h_dd0_1 + h_dd1_1;
    const s_t h_less0_2 = sfem_less_first(h_streams[2][0], h_streams[2][0]);
    const s_t h_less1_2 = sfem_less_first(h_streams[5][0], h_streams[2][0]);
    const s_t h_less2_2 = sfem_less_first(h_streams[8][0], h_streams[2][0]);
    const s_t h_less3_2 = sfem_less_first(h_streams[11][0], h_streams[2][0]);
    const s_t h_less4_2 = sfem_less_first(h_streams[14][0], h_streams[2][0]);
    const s_t h_less5_2 = sfem_less_first(h_streams[17][0], h_streams[2][0]);
    const s_t h_less6_2 = sfem_less_first(h_streams[20][0], h_streams[2][0]);
    const s_t h_less7_2 = sfem_less_first(h_streams[23][0], h_streams[2][0]);
    const s_t h_s0_2 = h_less0_2 + h_less1_2;
    const s_t h_s1_2 = h_less2_2 + h_less3_2;
    const s_t h_s2_2 = h_less4_2 + h_less5_2;
    const s_t h_s3_2 = h_less6_2 + h_less7_2;
    const s_t h_d0_2 = -h_less0_2 + h_less1_2;
    const s_t h_d1_2 = -h_less2_2 + h_less3_2;
    const s_t h_d2_2 = -h_less4_2 + h_less5_2;
    const s_t h_d3_2 = -h_less6_2 + h_less7_2;
    const s_t h_ss0_2 = h_s0_2 + h_s1_2;
    const s_t h_ss1_2 = h_s2_2 + h_s3_2;
    const s_t h_sd0_2 = -h_s0_2 + h_s1_2;
    const s_t h_sd1_2 = -h_s2_2 + h_s3_2;
    const s_t h_ds0_2 = h_d0_2 + h_d1_2;
    const s_t h_ds1_2 = h_d2_2 + h_d3_2;
    const s_t h_dd0_2 = -h_d0_2 + h_d1_2;
    const s_t h_dd1_2 = -h_d2_2 + h_d3_2;
    const s_t h_dss_2 = h_ds0_2 + h_ds1_2;
    const s_t h_sds_2 = h_sd0_2 + h_sd1_2;
    const s_t h_dds_2 = h_dd0_2 + h_dd1_2;
    const s_t h_ssd_2 = -h_ss0_2 + h_ss1_2;
    const s_t h_dsd_2 = -h_ds0_2 + h_ds1_2;
    const s_t h_sdd_2 = -h_sd0_2 + h_sd1_2;
    const s_t h_ddd_2 = -h_dd0_2 + h_dd1_2;
    const s_t u_grad0_0 = adj_value0*u_dss_0 + adj_value3*u_sds_0 + adj_value6*u_ssd_0;
    const s_t u_grad0_1 = adj_value1*u_dss_0 + adj_value4*u_sds_0 + adj_value7*u_ssd_0;
    const s_t u_grad0_2 = adj_value2*u_dss_0 + adj_value5*u_sds_0 + adj_value8*u_ssd_0;
    const s_t u_grad0_3 = adj_value0*u_dss_1 + adj_value3*u_sds_1 + adj_value6*u_ssd_1;
    const s_t u_grad0_4 = adj_value1*u_dss_1 + adj_value4*u_sds_1 + adj_value7*u_ssd_1;
    const s_t u_grad0_5 = adj_value2*u_dss_1 + adj_value5*u_sds_1 + adj_value8*u_ssd_1;
    const s_t u_grad0_6 = adj_value0*u_dss_2 + adj_value3*u_sds_2 + adj_value6*u_ssd_2;
    const s_t u_grad0_7 = adj_value1*u_dss_2 + adj_value4*u_sds_2 + adj_value7*u_ssd_2;
    const s_t u_grad0_8 = adj_value2*u_dss_2 + adj_value5*u_sds_2 + adj_value8*u_ssd_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w9;
    const s_t u_mode0_t1 = lmbda_w9*u_grad0_0 + lmbda_w9*u_grad0_4 + lmbda_w9*u_grad0_8;
    const s_t u_mode0_t2 = mu_w9*u_grad0_1 + mu_w9*u_grad0_3;
    const s_t u_mode0_t3 = mu_w9*u_grad0_2 + mu_w9*u_grad0_6;
    const s_t u_mode0_t4 = mu_w9*u_grad0_5 + mu_w9*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t u_grad1_0 = adj_value3*u_dds_0 + adj_value6*u_dsd_0;
    const s_t u_grad1_1 = adj_value4*u_dds_0 + adj_value7*u_dsd_0;
    const s_t u_grad1_2 = adj_value5*u_dds_0 + adj_value8*u_dsd_0;
    const s_t u_grad1_3 = adj_value3*u_dds_1 + adj_value6*u_dsd_1;
    const s_t u_grad1_4 = adj_value4*u_dds_1 + adj_value7*u_dsd_1;
    const s_t u_grad1_5 = adj_value5*u_dds_1 + adj_value8*u_dsd_1;
    const s_t u_grad1_6 = adj_value3*u_dds_2 + adj_value6*u_dsd_2;
    const s_t u_grad1_7 = adj_value4*u_dds_2 + adj_value7*u_dsd_2;
    const s_t u_grad1_8 = adj_value5*u_dds_2 + adj_value8*u_dsd_2;
    const s_t u_mode1_t0 = s_t(2)*mu_w3;
    const s_t u_mode1_t1 = lmbda_w3*u_grad1_0 + lmbda_w3*u_grad1_4 + lmbda_w3*u_grad1_8;
    const s_t u_mode1_t2 = mu_w3*u_grad1_1 + mu_w3*u_grad1_3;
    const s_t u_mode1_t3 = mu_w3*u_grad1_2 + mu_w3*u_grad1_6;
    const s_t u_mode1_t4 = mu_w3*u_grad1_5 + mu_w3*u_grad1_7;
    const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_1 = u_mode1_t2;
    const s_t u_flux1_2 = u_mode1_t3;
    const s_t u_flux1_3 = u_mode1_t2;
    const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_5 = u_mode1_t4;
    const s_t u_flux1_6 = u_mode1_t3;
    const s_t u_flux1_7 = u_mode1_t4;
    const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
    const s_t u_grad2_0 = adj_value0*u_dds_0 + adj_value6*u_sdd_0;
    const s_t u_grad2_1 = adj_value1*u_dds_0 + adj_value7*u_sdd_0;
    const s_t u_grad2_2 = adj_value2*u_dds_0 + adj_value8*u_sdd_0;
    const s_t u_grad2_3 = adj_value0*u_dds_1 + adj_value6*u_sdd_1;
    const s_t u_grad2_4 = adj_value1*u_dds_1 + adj_value7*u_sdd_1;
    const s_t u_grad2_5 = adj_value2*u_dds_1 + adj_value8*u_sdd_1;
    const s_t u_grad2_6 = adj_value0*u_dds_2 + adj_value6*u_sdd_2;
    const s_t u_grad2_7 = adj_value1*u_dds_2 + adj_value7*u_sdd_2;
    const s_t u_grad2_8 = adj_value2*u_dds_2 + adj_value8*u_sdd_2;
    const s_t u_mode2_t0 = s_t(2)*mu_w3;
    const s_t u_mode2_t1 = lmbda_w3*u_grad2_0 + lmbda_w3*u_grad2_4 + lmbda_w3*u_grad2_8;
    const s_t u_mode2_t2 = mu_w3*u_grad2_1 + mu_w3*u_grad2_3;
    const s_t u_mode2_t3 = mu_w3*u_grad2_2 + mu_w3*u_grad2_6;
    const s_t u_mode2_t4 = mu_w3*u_grad2_5 + mu_w3*u_grad2_7;
    const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_1 = u_mode2_t2;
    const s_t u_flux2_2 = u_mode2_t3;
    const s_t u_flux2_3 = u_mode2_t2;
    const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_5 = u_mode2_t4;
    const s_t u_flux2_6 = u_mode2_t3;
    const s_t u_flux2_7 = u_mode2_t4;
    const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
    const s_t u_grad3_0 = adj_value0*u_dsd_0 + adj_value3*u_sdd_0;
    const s_t u_grad3_1 = adj_value1*u_dsd_0 + adj_value4*u_sdd_0;
    const s_t u_grad3_2 = adj_value2*u_dsd_0 + adj_value5*u_sdd_0;
    const s_t u_grad3_3 = adj_value0*u_dsd_1 + adj_value3*u_sdd_1;
    const s_t u_grad3_4 = adj_value1*u_dsd_1 + adj_value4*u_sdd_1;
    const s_t u_grad3_5 = adj_value2*u_dsd_1 + adj_value5*u_sdd_1;
    const s_t u_grad3_6 = adj_value0*u_dsd_2 + adj_value3*u_sdd_2;
    const s_t u_grad3_7 = adj_value1*u_dsd_2 + adj_value4*u_sdd_2;
    const s_t u_grad3_8 = adj_value2*u_dsd_2 + adj_value5*u_sdd_2;
    const s_t u_mode3_t0 = s_t(2)*mu_w3;
    const s_t u_mode3_t1 = lmbda_w3*u_grad3_0 + lmbda_w3*u_grad3_4 + lmbda_w3*u_grad3_8;
    const s_t u_mode3_t2 = mu_w3*u_grad3_1 + mu_w3*u_grad3_3;
    const s_t u_mode3_t3 = mu_w3*u_grad3_2 + mu_w3*u_grad3_6;
    const s_t u_mode3_t4 = mu_w3*u_grad3_5 + mu_w3*u_grad3_7;
    const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_1 = u_mode3_t2;
    const s_t u_flux3_2 = u_mode3_t3;
    const s_t u_flux3_3 = u_mode3_t2;
    const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_5 = u_mode3_t4;
    const s_t u_flux3_6 = u_mode3_t3;
    const s_t u_flux3_7 = u_mode3_t4;
    const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
    const s_t u_grad4_0 = adj_value0*u_ddd_0;
    const s_t u_grad4_1 = adj_value1*u_ddd_0;
    const s_t u_grad4_2 = adj_value2*u_ddd_0;
    const s_t u_grad4_3 = adj_value0*u_ddd_1;
    const s_t u_grad4_4 = adj_value1*u_ddd_1;
    const s_t u_grad4_5 = adj_value2*u_ddd_1;
    const s_t u_grad4_6 = adj_value0*u_ddd_2;
    const s_t u_grad4_7 = adj_value1*u_ddd_2;
    const s_t u_grad4_8 = adj_value2*u_ddd_2;
    const s_t u_mode4_t0 = s_t(2)*mu_w1;
    const s_t u_mode4_t1 = lmbda_w1*u_grad4_0 + lmbda_w1*u_grad4_4 + lmbda_w1*u_grad4_8;
    const s_t u_mode4_t2 = mu_w1*u_grad4_1 + mu_w1*u_grad4_3;
    const s_t u_mode4_t3 = mu_w1*u_grad4_2 + mu_w1*u_grad4_6;
    const s_t u_mode4_t4 = mu_w1*u_grad4_5 + mu_w1*u_grad4_7;
    const s_t u_flux4_0 = u_grad4_0*u_mode4_t0 + u_mode4_t1;
    const s_t u_flux4_1 = u_mode4_t2;
    const s_t u_flux4_2 = u_mode4_t3;
    const s_t u_flux4_3 = u_mode4_t2;
    const s_t u_flux4_4 = u_grad4_4*u_mode4_t0 + u_mode4_t1;
    const s_t u_flux4_5 = u_mode4_t4;
    const s_t u_flux4_6 = u_mode4_t3;
    const s_t u_flux4_7 = u_mode4_t4;
    const s_t u_flux4_8 = u_grad4_8*u_mode4_t0 + u_mode4_t1;
    const s_t u_grad5_0 = adj_value3*u_ddd_0;
    const s_t u_grad5_1 = adj_value4*u_ddd_0;
    const s_t u_grad5_2 = adj_value5*u_ddd_0;
    const s_t u_grad5_3 = adj_value3*u_ddd_1;
    const s_t u_grad5_4 = adj_value4*u_ddd_1;
    const s_t u_grad5_5 = adj_value5*u_ddd_1;
    const s_t u_grad5_6 = adj_value3*u_ddd_2;
    const s_t u_grad5_7 = adj_value4*u_ddd_2;
    const s_t u_grad5_8 = adj_value5*u_ddd_2;
    const s_t u_mode5_t0 = s_t(2)*mu_w1;
    const s_t u_mode5_t1 = lmbda_w1*u_grad5_0 + lmbda_w1*u_grad5_4 + lmbda_w1*u_grad5_8;
    const s_t u_mode5_t2 = mu_w1*u_grad5_1 + mu_w1*u_grad5_3;
    const s_t u_mode5_t3 = mu_w1*u_grad5_2 + mu_w1*u_grad5_6;
    const s_t u_mode5_t4 = mu_w1*u_grad5_5 + mu_w1*u_grad5_7;
    const s_t u_flux5_0 = u_grad5_0*u_mode5_t0 + u_mode5_t1;
    const s_t u_flux5_1 = u_mode5_t2;
    const s_t u_flux5_2 = u_mode5_t3;
    const s_t u_flux5_3 = u_mode5_t2;
    const s_t u_flux5_4 = u_grad5_4*u_mode5_t0 + u_mode5_t1;
    const s_t u_flux5_5 = u_mode5_t4;
    const s_t u_flux5_6 = u_mode5_t3;
    const s_t u_flux5_7 = u_mode5_t4;
    const s_t u_flux5_8 = u_grad5_8*u_mode5_t0 + u_mode5_t1;
    const s_t u_grad6_0 = adj_value6*u_ddd_0;
    const s_t u_grad6_1 = adj_value7*u_ddd_0;
    const s_t u_grad6_2 = adj_value8*u_ddd_0;
    const s_t u_grad6_3 = adj_value6*u_ddd_1;
    const s_t u_grad6_4 = adj_value7*u_ddd_1;
    const s_t u_grad6_5 = adj_value8*u_ddd_1;
    const s_t u_grad6_6 = adj_value6*u_ddd_2;
    const s_t u_grad6_7 = adj_value7*u_ddd_2;
    const s_t u_grad6_8 = adj_value8*u_ddd_2;
    const s_t u_mode6_t0 = s_t(2)*mu_w1;
    const s_t u_mode6_t1 = lmbda_w1*u_grad6_0 + lmbda_w1*u_grad6_4 + lmbda_w1*u_grad6_8;
    const s_t u_mode6_t2 = mu_w1*u_grad6_1 + mu_w1*u_grad6_3;
    const s_t u_mode6_t3 = mu_w1*u_grad6_2 + mu_w1*u_grad6_6;
    const s_t u_mode6_t4 = mu_w1*u_grad6_5 + mu_w1*u_grad6_7;
    const s_t u_flux6_0 = u_grad6_0*u_mode6_t0 + u_mode6_t1;
    const s_t u_flux6_1 = u_mode6_t2;
    const s_t u_flux6_2 = u_mode6_t3;
    const s_t u_flux6_3 = u_mode6_t2;
    const s_t u_flux6_4 = u_grad6_4*u_mode6_t0 + u_mode6_t1;
    const s_t u_flux6_5 = u_mode6_t4;
    const s_t u_flux6_6 = u_mode6_t3;
    const s_t u_flux6_7 = u_mode6_t4;
    const s_t u_flux6_8 = u_grad6_8*u_mode6_t0 + u_mode6_t1;
    const s_t ru_dss_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t ru_sds_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t ru_ssd_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t ru_dss_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t ru_sds_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t ru_ssd_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t ru_dss_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t ru_sds_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t ru_ssd_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    const s_t ru_dds_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2 + adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
    const s_t ru_dsd_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2 + adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
    const s_t ru_dds_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5 + adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
    const s_t ru_dsd_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5 + adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
    const s_t ru_dds_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8 + adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
    const s_t ru_dsd_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8 + adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
    const s_t ru_sdd_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2 + adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
    const s_t ru_sdd_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5 + adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
    const s_t ru_sdd_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8 + adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
    const s_t ru_ddd_0 = adj_value0*u_flux4_0 + adj_value1*u_flux4_1 + adj_value2*u_flux4_2 + adj_value3*u_flux5_0 + adj_value4*u_flux5_1 + adj_value5*u_flux5_2 + adj_value6*u_flux6_0 + adj_value7*u_flux6_1 + adj_value8*u_flux6_2;
    const s_t ru_ddd_1 = adj_value0*u_flux4_3 + adj_value1*u_flux4_4 + adj_value2*u_flux4_5 + adj_value3*u_flux5_3 + adj_value4*u_flux5_4 + adj_value5*u_flux5_5 + adj_value6*u_flux6_3 + adj_value7*u_flux6_4 + adj_value8*u_flux6_5;
    const s_t ru_ddd_2 = adj_value0*u_flux4_6 + adj_value1*u_flux4_7 + adj_value2*u_flux4_8 + adj_value3*u_flux5_6 + adj_value4*u_flux5_7 + adj_value5*u_flux5_8 + adj_value6*u_flux6_6 + adj_value7*u_flux6_7 + adj_value8*u_flux6_8;
    const s_t h_grad0_0 = adj_value0*h_dss_0 + adj_value3*h_sds_0 + adj_value6*h_ssd_0;
    const s_t h_grad0_1 = adj_value1*h_dss_0 + adj_value4*h_sds_0 + adj_value7*h_ssd_0;
    const s_t h_grad0_2 = adj_value2*h_dss_0 + adj_value5*h_sds_0 + adj_value8*h_ssd_0;
    const s_t h_grad0_3 = adj_value0*h_dss_1 + adj_value3*h_sds_1 + adj_value6*h_ssd_1;
    const s_t h_grad0_4 = adj_value1*h_dss_1 + adj_value4*h_sds_1 + adj_value7*h_ssd_1;
    const s_t h_grad0_5 = adj_value2*h_dss_1 + adj_value5*h_sds_1 + adj_value8*h_ssd_1;
    const s_t h_grad0_6 = adj_value0*h_dss_2 + adj_value3*h_sds_2 + adj_value6*h_ssd_2;
    const s_t h_grad0_7 = adj_value1*h_dss_2 + adj_value4*h_sds_2 + adj_value7*h_ssd_2;
    const s_t h_grad0_8 = adj_value2*h_dss_2 + adj_value5*h_sds_2 + adj_value8*h_ssd_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w9;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w9 + h_grad0_4*lmbda_w9 + h_grad0_8*lmbda_w9;
    const s_t h_mode0_t2 = h_grad0_1*mu_w9 + h_grad0_3*mu_w9;
    const s_t h_mode0_t3 = h_grad0_2*mu_w9 + h_grad0_6*mu_w9;
    const s_t h_mode0_t4 = h_grad0_5*mu_w9 + h_grad0_7*mu_w9;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t h_grad1_0 = adj_value3*h_dds_0 + adj_value6*h_dsd_0;
    const s_t h_grad1_1 = adj_value4*h_dds_0 + adj_value7*h_dsd_0;
    const s_t h_grad1_2 = adj_value5*h_dds_0 + adj_value8*h_dsd_0;
    const s_t h_grad1_3 = adj_value3*h_dds_1 + adj_value6*h_dsd_1;
    const s_t h_grad1_4 = adj_value4*h_dds_1 + adj_value7*h_dsd_1;
    const s_t h_grad1_5 = adj_value5*h_dds_1 + adj_value8*h_dsd_1;
    const s_t h_grad1_6 = adj_value3*h_dds_2 + adj_value6*h_dsd_2;
    const s_t h_grad1_7 = adj_value4*h_dds_2 + adj_value7*h_dsd_2;
    const s_t h_grad1_8 = adj_value5*h_dds_2 + adj_value8*h_dsd_2;
    const s_t h_mode1_t0 = s_t(2)*mu_w3;
    const s_t h_mode1_t1 = h_grad1_0*lmbda_w3 + h_grad1_4*lmbda_w3 + h_grad1_8*lmbda_w3;
    const s_t h_mode1_t2 = h_grad1_1*mu_w3 + h_grad1_3*mu_w3;
    const s_t h_mode1_t3 = h_grad1_2*mu_w3 + h_grad1_6*mu_w3;
    const s_t h_mode1_t4 = h_grad1_5*mu_w3 + h_grad1_7*mu_w3;
    const s_t h_flux1_0 = h_grad1_0*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_1 = h_mode1_t2;
    const s_t h_flux1_2 = h_mode1_t3;
    const s_t h_flux1_3 = h_mode1_t2;
    const s_t h_flux1_4 = h_grad1_4*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_5 = h_mode1_t4;
    const s_t h_flux1_6 = h_mode1_t3;
    const s_t h_flux1_7 = h_mode1_t4;
    const s_t h_flux1_8 = h_grad1_8*h_mode1_t0 + h_mode1_t1;
    const s_t h_grad2_0 = adj_value0*h_dds_0 + adj_value6*h_sdd_0;
    const s_t h_grad2_1 = adj_value1*h_dds_0 + adj_value7*h_sdd_0;
    const s_t h_grad2_2 = adj_value2*h_dds_0 + adj_value8*h_sdd_0;
    const s_t h_grad2_3 = adj_value0*h_dds_1 + adj_value6*h_sdd_1;
    const s_t h_grad2_4 = adj_value1*h_dds_1 + adj_value7*h_sdd_1;
    const s_t h_grad2_5 = adj_value2*h_dds_1 + adj_value8*h_sdd_1;
    const s_t h_grad2_6 = adj_value0*h_dds_2 + adj_value6*h_sdd_2;
    const s_t h_grad2_7 = adj_value1*h_dds_2 + adj_value7*h_sdd_2;
    const s_t h_grad2_8 = adj_value2*h_dds_2 + adj_value8*h_sdd_2;
    const s_t h_mode2_t0 = s_t(2)*mu_w3;
    const s_t h_mode2_t1 = h_grad2_0*lmbda_w3 + h_grad2_4*lmbda_w3 + h_grad2_8*lmbda_w3;
    const s_t h_mode2_t2 = h_grad2_1*mu_w3 + h_grad2_3*mu_w3;
    const s_t h_mode2_t3 = h_grad2_2*mu_w3 + h_grad2_6*mu_w3;
    const s_t h_mode2_t4 = h_grad2_5*mu_w3 + h_grad2_7*mu_w3;
    const s_t h_flux2_0 = h_grad2_0*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_1 = h_mode2_t2;
    const s_t h_flux2_2 = h_mode2_t3;
    const s_t h_flux2_3 = h_mode2_t2;
    const s_t h_flux2_4 = h_grad2_4*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_5 = h_mode2_t4;
    const s_t h_flux2_6 = h_mode2_t3;
    const s_t h_flux2_7 = h_mode2_t4;
    const s_t h_flux2_8 = h_grad2_8*h_mode2_t0 + h_mode2_t1;
    const s_t h_grad3_0 = adj_value0*h_dsd_0 + adj_value3*h_sdd_0;
    const s_t h_grad3_1 = adj_value1*h_dsd_0 + adj_value4*h_sdd_0;
    const s_t h_grad3_2 = adj_value2*h_dsd_0 + adj_value5*h_sdd_0;
    const s_t h_grad3_3 = adj_value0*h_dsd_1 + adj_value3*h_sdd_1;
    const s_t h_grad3_4 = adj_value1*h_dsd_1 + adj_value4*h_sdd_1;
    const s_t h_grad3_5 = adj_value2*h_dsd_1 + adj_value5*h_sdd_1;
    const s_t h_grad3_6 = adj_value0*h_dsd_2 + adj_value3*h_sdd_2;
    const s_t h_grad3_7 = adj_value1*h_dsd_2 + adj_value4*h_sdd_2;
    const s_t h_grad3_8 = adj_value2*h_dsd_2 + adj_value5*h_sdd_2;
    const s_t h_mode3_t0 = s_t(2)*mu_w3;
    const s_t h_mode3_t1 = h_grad3_0*lmbda_w3 + h_grad3_4*lmbda_w3 + h_grad3_8*lmbda_w3;
    const s_t h_mode3_t2 = h_grad3_1*mu_w3 + h_grad3_3*mu_w3;
    const s_t h_mode3_t3 = h_grad3_2*mu_w3 + h_grad3_6*mu_w3;
    const s_t h_mode3_t4 = h_grad3_5*mu_w3 + h_grad3_7*mu_w3;
    const s_t h_flux3_0 = h_grad3_0*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_1 = h_mode3_t2;
    const s_t h_flux3_2 = h_mode3_t3;
    const s_t h_flux3_3 = h_mode3_t2;
    const s_t h_flux3_4 = h_grad3_4*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_5 = h_mode3_t4;
    const s_t h_flux3_6 = h_mode3_t3;
    const s_t h_flux3_7 = h_mode3_t4;
    const s_t h_flux3_8 = h_grad3_8*h_mode3_t0 + h_mode3_t1;
    const s_t h_grad4_0 = adj_value0*h_ddd_0;
    const s_t h_grad4_1 = adj_value1*h_ddd_0;
    const s_t h_grad4_2 = adj_value2*h_ddd_0;
    const s_t h_grad4_3 = adj_value0*h_ddd_1;
    const s_t h_grad4_4 = adj_value1*h_ddd_1;
    const s_t h_grad4_5 = adj_value2*h_ddd_1;
    const s_t h_grad4_6 = adj_value0*h_ddd_2;
    const s_t h_grad4_7 = adj_value1*h_ddd_2;
    const s_t h_grad4_8 = adj_value2*h_ddd_2;
    const s_t h_mode4_t0 = s_t(2)*mu_w1;
    const s_t h_mode4_t1 = h_grad4_0*lmbda_w1 + h_grad4_4*lmbda_w1 + h_grad4_8*lmbda_w1;
    const s_t h_mode4_t2 = h_grad4_1*mu_w1 + h_grad4_3*mu_w1;
    const s_t h_mode4_t3 = h_grad4_2*mu_w1 + h_grad4_6*mu_w1;
    const s_t h_mode4_t4 = h_grad4_5*mu_w1 + h_grad4_7*mu_w1;
    const s_t h_flux4_0 = h_grad4_0*h_mode4_t0 + h_mode4_t1;
    const s_t h_flux4_1 = h_mode4_t2;
    const s_t h_flux4_2 = h_mode4_t3;
    const s_t h_flux4_3 = h_mode4_t2;
    const s_t h_flux4_4 = h_grad4_4*h_mode4_t0 + h_mode4_t1;
    const s_t h_flux4_5 = h_mode4_t4;
    const s_t h_flux4_6 = h_mode4_t3;
    const s_t h_flux4_7 = h_mode4_t4;
    const s_t h_flux4_8 = h_grad4_8*h_mode4_t0 + h_mode4_t1;
    const s_t h_grad5_0 = adj_value3*h_ddd_0;
    const s_t h_grad5_1 = adj_value4*h_ddd_0;
    const s_t h_grad5_2 = adj_value5*h_ddd_0;
    const s_t h_grad5_3 = adj_value3*h_ddd_1;
    const s_t h_grad5_4 = adj_value4*h_ddd_1;
    const s_t h_grad5_5 = adj_value5*h_ddd_1;
    const s_t h_grad5_6 = adj_value3*h_ddd_2;
    const s_t h_grad5_7 = adj_value4*h_ddd_2;
    const s_t h_grad5_8 = adj_value5*h_ddd_2;
    const s_t h_mode5_t0 = s_t(2)*mu_w1;
    const s_t h_mode5_t1 = h_grad5_0*lmbda_w1 + h_grad5_4*lmbda_w1 + h_grad5_8*lmbda_w1;
    const s_t h_mode5_t2 = h_grad5_1*mu_w1 + h_grad5_3*mu_w1;
    const s_t h_mode5_t3 = h_grad5_2*mu_w1 + h_grad5_6*mu_w1;
    const s_t h_mode5_t4 = h_grad5_5*mu_w1 + h_grad5_7*mu_w1;
    const s_t h_flux5_0 = h_grad5_0*h_mode5_t0 + h_mode5_t1;
    const s_t h_flux5_1 = h_mode5_t2;
    const s_t h_flux5_2 = h_mode5_t3;
    const s_t h_flux5_3 = h_mode5_t2;
    const s_t h_flux5_4 = h_grad5_4*h_mode5_t0 + h_mode5_t1;
    const s_t h_flux5_5 = h_mode5_t4;
    const s_t h_flux5_6 = h_mode5_t3;
    const s_t h_flux5_7 = h_mode5_t4;
    const s_t h_flux5_8 = h_grad5_8*h_mode5_t0 + h_mode5_t1;
    const s_t h_grad6_0 = adj_value6*h_ddd_0;
    const s_t h_grad6_1 = adj_value7*h_ddd_0;
    const s_t h_grad6_2 = adj_value8*h_ddd_0;
    const s_t h_grad6_3 = adj_value6*h_ddd_1;
    const s_t h_grad6_4 = adj_value7*h_ddd_1;
    const s_t h_grad6_5 = adj_value8*h_ddd_1;
    const s_t h_grad6_6 = adj_value6*h_ddd_2;
    const s_t h_grad6_7 = adj_value7*h_ddd_2;
    const s_t h_grad6_8 = adj_value8*h_ddd_2;
    const s_t h_mode6_t0 = s_t(2)*mu_w1;
    const s_t h_mode6_t1 = h_grad6_0*lmbda_w1 + h_grad6_4*lmbda_w1 + h_grad6_8*lmbda_w1;
    const s_t h_mode6_t2 = h_grad6_1*mu_w1 + h_grad6_3*mu_w1;
    const s_t h_mode6_t3 = h_grad6_2*mu_w1 + h_grad6_6*mu_w1;
    const s_t h_mode6_t4 = h_grad6_5*mu_w1 + h_grad6_7*mu_w1;
    const s_t h_flux6_0 = h_grad6_0*h_mode6_t0 + h_mode6_t1;
    const s_t h_flux6_1 = h_mode6_t2;
    const s_t h_flux6_2 = h_mode6_t3;
    const s_t h_flux6_3 = h_mode6_t2;
    const s_t h_flux6_4 = h_grad6_4*h_mode6_t0 + h_mode6_t1;
    const s_t h_flux6_5 = h_mode6_t4;
    const s_t h_flux6_6 = h_mode6_t3;
    const s_t h_flux6_7 = h_mode6_t4;
    const s_t h_flux6_8 = h_grad6_8*h_mode6_t0 + h_mode6_t1;
    const s_t rh_dss_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t rh_sds_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t rh_ssd_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t rh_dss_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t rh_sds_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t rh_ssd_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t rh_dss_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t rh_sds_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t rh_ssd_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    const s_t rh_dds_0 = adj_value0*h_flux2_0 + adj_value1*h_flux2_1 + adj_value2*h_flux2_2 + adj_value3*h_flux1_0 + adj_value4*h_flux1_1 + adj_value5*h_flux1_2;
    const s_t rh_dsd_0 = adj_value0*h_flux3_0 + adj_value1*h_flux3_1 + adj_value2*h_flux3_2 + adj_value6*h_flux1_0 + adj_value7*h_flux1_1 + adj_value8*h_flux1_2;
    const s_t rh_dds_1 = adj_value0*h_flux2_3 + adj_value1*h_flux2_4 + adj_value2*h_flux2_5 + adj_value3*h_flux1_3 + adj_value4*h_flux1_4 + adj_value5*h_flux1_5;
    const s_t rh_dsd_1 = adj_value0*h_flux3_3 + adj_value1*h_flux3_4 + adj_value2*h_flux3_5 + adj_value6*h_flux1_3 + adj_value7*h_flux1_4 + adj_value8*h_flux1_5;
    const s_t rh_dds_2 = adj_value0*h_flux2_6 + adj_value1*h_flux2_7 + adj_value2*h_flux2_8 + adj_value3*h_flux1_6 + adj_value4*h_flux1_7 + adj_value5*h_flux1_8;
    const s_t rh_dsd_2 = adj_value0*h_flux3_6 + adj_value1*h_flux3_7 + adj_value2*h_flux3_8 + adj_value6*h_flux1_6 + adj_value7*h_flux1_7 + adj_value8*h_flux1_8;
    const s_t rh_sdd_0 = adj_value3*h_flux3_0 + adj_value4*h_flux3_1 + adj_value5*h_flux3_2 + adj_value6*h_flux2_0 + adj_value7*h_flux2_1 + adj_value8*h_flux2_2;
    const s_t rh_sdd_1 = adj_value3*h_flux3_3 + adj_value4*h_flux3_4 + adj_value5*h_flux3_5 + adj_value6*h_flux2_3 + adj_value7*h_flux2_4 + adj_value8*h_flux2_5;
    const s_t rh_sdd_2 = adj_value3*h_flux3_6 + adj_value4*h_flux3_7 + adj_value5*h_flux3_8 + adj_value6*h_flux2_6 + adj_value7*h_flux2_7 + adj_value8*h_flux2_8;
    const s_t rh_ddd_0 = adj_value0*h_flux4_0 + adj_value1*h_flux4_1 + adj_value2*h_flux4_2 + adj_value3*h_flux5_0 + adj_value4*h_flux5_1 + adj_value5*h_flux5_2 + adj_value6*h_flux6_0 + adj_value7*h_flux6_1 + adj_value8*h_flux6_2;
    const s_t rh_ddd_1 = adj_value0*h_flux4_3 + adj_value1*h_flux4_4 + adj_value2*h_flux4_5 + adj_value3*h_flux5_3 + adj_value4*h_flux5_4 + adj_value5*h_flux5_5 + adj_value6*h_flux6_3 + adj_value7*h_flux6_4 + adj_value8*h_flux6_5;
    const s_t rh_ddd_2 = adj_value0*h_flux4_6 + adj_value1*h_flux4_7 + adj_value2*h_flux4_8 + adj_value3*h_flux5_6 + adj_value4*h_flux5_7 + adj_value5*h_flux5_8 + adj_value6*h_flux6_6 + adj_value7*h_flux6_7 + adj_value8*h_flux6_8;
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_ddd_1*u_ddd_1 + ((s_t(1) / s_t(2)))*ru_ddd_2*u_ddd_2 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dds_1*u_dds_1 + ((s_t(1) / s_t(2)))*ru_dds_2*u_dds_2 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dsd_1*u_dsd_1 + ((s_t(1) / s_t(2)))*ru_dsd_2*u_dsd_2 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_dss_1*u_dss_1 + ((s_t(1) / s_t(2)))*ru_dss_2*u_dss_2 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sdd_1*u_sdd_1 + ((s_t(1) / s_t(2)))*ru_sdd_2*u_sdd_2 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_sds_1*u_sds_1 + ((s_t(1) / s_t(2)))*ru_sds_2*u_sds_2 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0 + ((s_t(1) / s_t(2)))*ru_ssd_1*u_ssd_1 + ((s_t(1) / s_t(2)))*ru_ssd_2*u_ssd_2;
    value[1 * value_stride + 0] += h_ddd_0*ru_ddd_0 + h_ddd_1*ru_ddd_1 + h_ddd_2*ru_ddd_2 + h_dds_0*ru_dds_0 + h_dds_1*ru_dds_1 + h_dds_2*ru_dds_2 + h_dsd_0*ru_dsd_0 + h_dsd_1*ru_dsd_1 + h_dsd_2*ru_dsd_2 + h_dss_0*ru_dss_0 + h_dss_1*ru_dss_1 + h_dss_2*ru_dss_2 + h_sdd_0*ru_sdd_0 + h_sdd_1*ru_sdd_1 + h_sdd_2*ru_sdd_2 + h_sds_0*ru_sds_0 + h_sds_1*ru_sds_1 + h_sds_2*ru_sds_2 + h_ssd_0*ru_ssd_0 + h_ssd_1*ru_ssd_1 + h_ssd_2*ru_ssd_2;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_ddd_0*rh_ddd_0 + ((s_t(1) / s_t(2)))*h_ddd_1*rh_ddd_1 + ((s_t(1) / s_t(2)))*h_ddd_2*rh_ddd_2 + ((s_t(1) / s_t(2)))*h_dds_0*rh_dds_0 + ((s_t(1) / s_t(2)))*h_dds_1*rh_dds_1 + ((s_t(1) / s_t(2)))*h_dds_2*rh_dds_2 + ((s_t(1) / s_t(2)))*h_dsd_0*rh_dsd_0 + ((s_t(1) / s_t(2)))*h_dsd_1*rh_dsd_1 + ((s_t(1) / s_t(2)))*h_dsd_2*rh_dsd_2 + ((s_t(1) / s_t(2)))*h_dss_0*rh_dss_0 + ((s_t(1) / s_t(2)))*h_dss_1*rh_dss_1 + ((s_t(1) / s_t(2)))*h_dss_2*rh_dss_2 + ((s_t(1) / s_t(2)))*h_sdd_0*rh_sdd_0 + ((s_t(1) / s_t(2)))*h_sdd_1*rh_sdd_1 + ((s_t(1) / s_t(2)))*h_sdd_2*rh_sdd_2 + ((s_t(1) / s_t(2)))*h_sds_0*rh_sds_0 + ((s_t(1) / s_t(2)))*h_sds_1*rh_sds_1 + ((s_t(1) / s_t(2)))*h_sds_2*rh_sds_2 + ((s_t(1) / s_t(2)))*h_ssd_0*rh_ssd_0 + ((s_t(1) / s_t(2)))*h_ssd_1*rh_ssd_1 + ((s_t(1) / s_t(2)))*h_ssd_2*rh_ssd_2;
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_gradient_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q))];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1)];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2)];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q))];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1)];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR adj_q4 = adj4 + q * geometry_stride;
    const s_t *const RSTR adj_q5 = adj5 + q * geometry_stride;
    const s_t *const RSTR adj_q6 = adj6 + q * geometry_stride;
    const s_t *const RSTR adj_q7 = adj7 + q * geometry_stride;
    const s_t *const RSTR adj_q8 = adj8 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    {
      const s_t adj_value0 = adj_q0[0];
      const s_t adj_value1 = adj_q1[0];
      const s_t adj_value2 = adj_q2[0];
      const s_t adj_value3 = adj_q3[0];
      const s_t adj_value4 = adj_q4[0];
      const s_t adj_value5 = adj_q5[0];
      const s_t adj_value6 = adj_q6[0];
      const s_t adj_value7 = adj_q7[0];
      const s_t adj_value8 = adj_q8[0];
      const s_t det_value0 = det_q0[0];
      s_t gu[9];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      gu[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      gu[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      gu[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      gu[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      gu[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      gu[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*gu[0];
    const s_t weak_mat_tmp1 = s_t(2)*gu[4];
    const s_t weak_mat_tmp2 = s_t(2)*gu[8];
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(gu[1] + gu[3]);
    const s_t weak_mat_tmp5 = mu*(gu[2] + gu[6]);
    const s_t weak_mat_tmp6 = mu*(gu[5] + gu[7]);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3[0] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4[0] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5[0] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6[0] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7[0] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8[0] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[3 * NQ], out_streams, 1);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[6 * NQ], out_streams, 2);
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_hex8_affine_gradient_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NS == 8, "NS does not match the element");
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t adj_value4 = adj4[0];
    const s_t adj_value5 = adj5[0];
    const s_t adj_value6 = adj6[0];
    const s_t adj_value7 = adj7[0];
    const s_t adj_value8 = adj8[0];
    const s_t weight1 = ((s_t(1) / s_t(144)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight3 = s_t(3)*weight1;
    const s_t lmbda_w3 = lmbda*weight3;
    const s_t mu_w3 = mu*weight3;
    const s_t weight9 = s_t(9)*weight1;
    const s_t lmbda_w9 = lmbda*weight9;
    const s_t mu_w9 = mu*weight9;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
    const s_t u_less1_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
    const s_t u_less2_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
    const s_t u_less3_0 = sfem_less_first(u_streams[9][0], u_streams[0][0]);
    const s_t u_less4_0 = sfem_less_first(u_streams[12][0], u_streams[0][0]);
    const s_t u_less5_0 = sfem_less_first(u_streams[15][0], u_streams[0][0]);
    const s_t u_less6_0 = sfem_less_first(u_streams[18][0], u_streams[0][0]);
    const s_t u_less7_0 = sfem_less_first(u_streams[21][0], u_streams[0][0]);
    const s_t u_s0_0 = u_less0_0 + u_less1_0;
    const s_t u_s1_0 = u_less2_0 + u_less3_0;
    const s_t u_s2_0 = u_less4_0 + u_less5_0;
    const s_t u_s3_0 = u_less6_0 + u_less7_0;
    const s_t u_d0_0 = -u_less0_0 + u_less1_0;
    const s_t u_d1_0 = -u_less2_0 + u_less3_0;
    const s_t u_d2_0 = -u_less4_0 + u_less5_0;
    const s_t u_d3_0 = -u_less6_0 + u_less7_0;
    const s_t u_ss0_0 = u_s0_0 + u_s1_0;
    const s_t u_ss1_0 = u_s2_0 + u_s3_0;
    const s_t u_sd0_0 = -u_s0_0 + u_s1_0;
    const s_t u_sd1_0 = -u_s2_0 + u_s3_0;
    const s_t u_ds0_0 = u_d0_0 + u_d1_0;
    const s_t u_ds1_0 = u_d2_0 + u_d3_0;
    const s_t u_dd0_0 = -u_d0_0 + u_d1_0;
    const s_t u_dd1_0 = -u_d2_0 + u_d3_0;
    const s_t u_dss_0 = u_ds0_0 + u_ds1_0;
    const s_t u_sds_0 = u_sd0_0 + u_sd1_0;
    const s_t u_dds_0 = u_dd0_0 + u_dd1_0;
    const s_t u_ssd_0 = -u_ss0_0 + u_ss1_0;
    const s_t u_dsd_0 = -u_ds0_0 + u_ds1_0;
    const s_t u_sdd_0 = -u_sd0_0 + u_sd1_0;
    const s_t u_ddd_0 = -u_dd0_0 + u_dd1_0;
    const s_t u_less0_1 = sfem_less_first(u_streams[1][0], u_streams[1][0]);
    const s_t u_less1_1 = sfem_less_first(u_streams[4][0], u_streams[1][0]);
    const s_t u_less2_1 = sfem_less_first(u_streams[7][0], u_streams[1][0]);
    const s_t u_less3_1 = sfem_less_first(u_streams[10][0], u_streams[1][0]);
    const s_t u_less4_1 = sfem_less_first(u_streams[13][0], u_streams[1][0]);
    const s_t u_less5_1 = sfem_less_first(u_streams[16][0], u_streams[1][0]);
    const s_t u_less6_1 = sfem_less_first(u_streams[19][0], u_streams[1][0]);
    const s_t u_less7_1 = sfem_less_first(u_streams[22][0], u_streams[1][0]);
    const s_t u_s0_1 = u_less0_1 + u_less1_1;
    const s_t u_s1_1 = u_less2_1 + u_less3_1;
    const s_t u_s2_1 = u_less4_1 + u_less5_1;
    const s_t u_s3_1 = u_less6_1 + u_less7_1;
    const s_t u_d0_1 = -u_less0_1 + u_less1_1;
    const s_t u_d1_1 = -u_less2_1 + u_less3_1;
    const s_t u_d2_1 = -u_less4_1 + u_less5_1;
    const s_t u_d3_1 = -u_less6_1 + u_less7_1;
    const s_t u_ss0_1 = u_s0_1 + u_s1_1;
    const s_t u_ss1_1 = u_s2_1 + u_s3_1;
    const s_t u_sd0_1 = -u_s0_1 + u_s1_1;
    const s_t u_sd1_1 = -u_s2_1 + u_s3_1;
    const s_t u_ds0_1 = u_d0_1 + u_d1_1;
    const s_t u_ds1_1 = u_d2_1 + u_d3_1;
    const s_t u_dd0_1 = -u_d0_1 + u_d1_1;
    const s_t u_dd1_1 = -u_d2_1 + u_d3_1;
    const s_t u_dss_1 = u_ds0_1 + u_ds1_1;
    const s_t u_sds_1 = u_sd0_1 + u_sd1_1;
    const s_t u_dds_1 = u_dd0_1 + u_dd1_1;
    const s_t u_ssd_1 = -u_ss0_1 + u_ss1_1;
    const s_t u_dsd_1 = -u_ds0_1 + u_ds1_1;
    const s_t u_sdd_1 = -u_sd0_1 + u_sd1_1;
    const s_t u_ddd_1 = -u_dd0_1 + u_dd1_1;
    const s_t u_less0_2 = sfem_less_first(u_streams[2][0], u_streams[2][0]);
    const s_t u_less1_2 = sfem_less_first(u_streams[5][0], u_streams[2][0]);
    const s_t u_less2_2 = sfem_less_first(u_streams[8][0], u_streams[2][0]);
    const s_t u_less3_2 = sfem_less_first(u_streams[11][0], u_streams[2][0]);
    const s_t u_less4_2 = sfem_less_first(u_streams[14][0], u_streams[2][0]);
    const s_t u_less5_2 = sfem_less_first(u_streams[17][0], u_streams[2][0]);
    const s_t u_less6_2 = sfem_less_first(u_streams[20][0], u_streams[2][0]);
    const s_t u_less7_2 = sfem_less_first(u_streams[23][0], u_streams[2][0]);
    const s_t u_s0_2 = u_less0_2 + u_less1_2;
    const s_t u_s1_2 = u_less2_2 + u_less3_2;
    const s_t u_s2_2 = u_less4_2 + u_less5_2;
    const s_t u_s3_2 = u_less6_2 + u_less7_2;
    const s_t u_d0_2 = -u_less0_2 + u_less1_2;
    const s_t u_d1_2 = -u_less2_2 + u_less3_2;
    const s_t u_d2_2 = -u_less4_2 + u_less5_2;
    const s_t u_d3_2 = -u_less6_2 + u_less7_2;
    const s_t u_ss0_2 = u_s0_2 + u_s1_2;
    const s_t u_ss1_2 = u_s2_2 + u_s3_2;
    const s_t u_sd0_2 = -u_s0_2 + u_s1_2;
    const s_t u_sd1_2 = -u_s2_2 + u_s3_2;
    const s_t u_ds0_2 = u_d0_2 + u_d1_2;
    const s_t u_ds1_2 = u_d2_2 + u_d3_2;
    const s_t u_dd0_2 = -u_d0_2 + u_d1_2;
    const s_t u_dd1_2 = -u_d2_2 + u_d3_2;
    const s_t u_dss_2 = u_ds0_2 + u_ds1_2;
    const s_t u_sds_2 = u_sd0_2 + u_sd1_2;
    const s_t u_dds_2 = u_dd0_2 + u_dd1_2;
    const s_t u_ssd_2 = -u_ss0_2 + u_ss1_2;
    const s_t u_dsd_2 = -u_ds0_2 + u_ds1_2;
    const s_t u_sdd_2 = -u_sd0_2 + u_sd1_2;
    const s_t u_ddd_2 = -u_dd0_2 + u_dd1_2;
    const s_t u_grad0_0 = adj_value0*u_dss_0 + adj_value3*u_sds_0 + adj_value6*u_ssd_0;
    const s_t u_grad0_1 = adj_value1*u_dss_0 + adj_value4*u_sds_0 + adj_value7*u_ssd_0;
    const s_t u_grad0_2 = adj_value2*u_dss_0 + adj_value5*u_sds_0 + adj_value8*u_ssd_0;
    const s_t u_grad0_3 = adj_value0*u_dss_1 + adj_value3*u_sds_1 + adj_value6*u_ssd_1;
    const s_t u_grad0_4 = adj_value1*u_dss_1 + adj_value4*u_sds_1 + adj_value7*u_ssd_1;
    const s_t u_grad0_5 = adj_value2*u_dss_1 + adj_value5*u_sds_1 + adj_value8*u_ssd_1;
    const s_t u_grad0_6 = adj_value0*u_dss_2 + adj_value3*u_sds_2 + adj_value6*u_ssd_2;
    const s_t u_grad0_7 = adj_value1*u_dss_2 + adj_value4*u_sds_2 + adj_value7*u_ssd_2;
    const s_t u_grad0_8 = adj_value2*u_dss_2 + adj_value5*u_sds_2 + adj_value8*u_ssd_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w9;
    const s_t u_mode0_t1 = lmbda_w9*u_grad0_0 + lmbda_w9*u_grad0_4 + lmbda_w9*u_grad0_8;
    const s_t u_mode0_t2 = mu_w9*u_grad0_1 + mu_w9*u_grad0_3;
    const s_t u_mode0_t3 = mu_w9*u_grad0_2 + mu_w9*u_grad0_6;
    const s_t u_mode0_t4 = mu_w9*u_grad0_5 + mu_w9*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t u_grad1_0 = adj_value3*u_dds_0 + adj_value6*u_dsd_0;
    const s_t u_grad1_1 = adj_value4*u_dds_0 + adj_value7*u_dsd_0;
    const s_t u_grad1_2 = adj_value5*u_dds_0 + adj_value8*u_dsd_0;
    const s_t u_grad1_3 = adj_value3*u_dds_1 + adj_value6*u_dsd_1;
    const s_t u_grad1_4 = adj_value4*u_dds_1 + adj_value7*u_dsd_1;
    const s_t u_grad1_5 = adj_value5*u_dds_1 + adj_value8*u_dsd_1;
    const s_t u_grad1_6 = adj_value3*u_dds_2 + adj_value6*u_dsd_2;
    const s_t u_grad1_7 = adj_value4*u_dds_2 + adj_value7*u_dsd_2;
    const s_t u_grad1_8 = adj_value5*u_dds_2 + adj_value8*u_dsd_2;
    const s_t u_mode1_t0 = s_t(2)*mu_w3;
    const s_t u_mode1_t1 = lmbda_w3*u_grad1_0 + lmbda_w3*u_grad1_4 + lmbda_w3*u_grad1_8;
    const s_t u_mode1_t2 = mu_w3*u_grad1_1 + mu_w3*u_grad1_3;
    const s_t u_mode1_t3 = mu_w3*u_grad1_2 + mu_w3*u_grad1_6;
    const s_t u_mode1_t4 = mu_w3*u_grad1_5 + mu_w3*u_grad1_7;
    const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_1 = u_mode1_t2;
    const s_t u_flux1_2 = u_mode1_t3;
    const s_t u_flux1_3 = u_mode1_t2;
    const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_5 = u_mode1_t4;
    const s_t u_flux1_6 = u_mode1_t3;
    const s_t u_flux1_7 = u_mode1_t4;
    const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
    const s_t u_grad2_0 = adj_value0*u_dds_0 + adj_value6*u_sdd_0;
    const s_t u_grad2_1 = adj_value1*u_dds_0 + adj_value7*u_sdd_0;
    const s_t u_grad2_2 = adj_value2*u_dds_0 + adj_value8*u_sdd_0;
    const s_t u_grad2_3 = adj_value0*u_dds_1 + adj_value6*u_sdd_1;
    const s_t u_grad2_4 = adj_value1*u_dds_1 + adj_value7*u_sdd_1;
    const s_t u_grad2_5 = adj_value2*u_dds_1 + adj_value8*u_sdd_1;
    const s_t u_grad2_6 = adj_value0*u_dds_2 + adj_value6*u_sdd_2;
    const s_t u_grad2_7 = adj_value1*u_dds_2 + adj_value7*u_sdd_2;
    const s_t u_grad2_8 = adj_value2*u_dds_2 + adj_value8*u_sdd_2;
    const s_t u_mode2_t0 = s_t(2)*mu_w3;
    const s_t u_mode2_t1 = lmbda_w3*u_grad2_0 + lmbda_w3*u_grad2_4 + lmbda_w3*u_grad2_8;
    const s_t u_mode2_t2 = mu_w3*u_grad2_1 + mu_w3*u_grad2_3;
    const s_t u_mode2_t3 = mu_w3*u_grad2_2 + mu_w3*u_grad2_6;
    const s_t u_mode2_t4 = mu_w3*u_grad2_5 + mu_w3*u_grad2_7;
    const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_1 = u_mode2_t2;
    const s_t u_flux2_2 = u_mode2_t3;
    const s_t u_flux2_3 = u_mode2_t2;
    const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_5 = u_mode2_t4;
    const s_t u_flux2_6 = u_mode2_t3;
    const s_t u_flux2_7 = u_mode2_t4;
    const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
    const s_t u_grad3_0 = adj_value0*u_dsd_0 + adj_value3*u_sdd_0;
    const s_t u_grad3_1 = adj_value1*u_dsd_0 + adj_value4*u_sdd_0;
    const s_t u_grad3_2 = adj_value2*u_dsd_0 + adj_value5*u_sdd_0;
    const s_t u_grad3_3 = adj_value0*u_dsd_1 + adj_value3*u_sdd_1;
    const s_t u_grad3_4 = adj_value1*u_dsd_1 + adj_value4*u_sdd_1;
    const s_t u_grad3_5 = adj_value2*u_dsd_1 + adj_value5*u_sdd_1;
    const s_t u_grad3_6 = adj_value0*u_dsd_2 + adj_value3*u_sdd_2;
    const s_t u_grad3_7 = adj_value1*u_dsd_2 + adj_value4*u_sdd_2;
    const s_t u_grad3_8 = adj_value2*u_dsd_2 + adj_value5*u_sdd_2;
    const s_t u_mode3_t0 = s_t(2)*mu_w3;
    const s_t u_mode3_t1 = lmbda_w3*u_grad3_0 + lmbda_w3*u_grad3_4 + lmbda_w3*u_grad3_8;
    const s_t u_mode3_t2 = mu_w3*u_grad3_1 + mu_w3*u_grad3_3;
    const s_t u_mode3_t3 = mu_w3*u_grad3_2 + mu_w3*u_grad3_6;
    const s_t u_mode3_t4 = mu_w3*u_grad3_5 + mu_w3*u_grad3_7;
    const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_1 = u_mode3_t2;
    const s_t u_flux3_2 = u_mode3_t3;
    const s_t u_flux3_3 = u_mode3_t2;
    const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_5 = u_mode3_t4;
    const s_t u_flux3_6 = u_mode3_t3;
    const s_t u_flux3_7 = u_mode3_t4;
    const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
    const s_t u_grad4_0 = adj_value0*u_ddd_0;
    const s_t u_grad4_1 = adj_value1*u_ddd_0;
    const s_t u_grad4_2 = adj_value2*u_ddd_0;
    const s_t u_grad4_3 = adj_value0*u_ddd_1;
    const s_t u_grad4_4 = adj_value1*u_ddd_1;
    const s_t u_grad4_5 = adj_value2*u_ddd_1;
    const s_t u_grad4_6 = adj_value0*u_ddd_2;
    const s_t u_grad4_7 = adj_value1*u_ddd_2;
    const s_t u_grad4_8 = adj_value2*u_ddd_2;
    const s_t u_mode4_t0 = s_t(2)*mu_w1;
    const s_t u_mode4_t1 = lmbda_w1*u_grad4_0 + lmbda_w1*u_grad4_4 + lmbda_w1*u_grad4_8;
    const s_t u_mode4_t2 = mu_w1*u_grad4_1 + mu_w1*u_grad4_3;
    const s_t u_mode4_t3 = mu_w1*u_grad4_2 + mu_w1*u_grad4_6;
    const s_t u_mode4_t4 = mu_w1*u_grad4_5 + mu_w1*u_grad4_7;
    const s_t u_flux4_0 = u_grad4_0*u_mode4_t0 + u_mode4_t1;
    const s_t u_flux4_1 = u_mode4_t2;
    const s_t u_flux4_2 = u_mode4_t3;
    const s_t u_flux4_3 = u_mode4_t2;
    const s_t u_flux4_4 = u_grad4_4*u_mode4_t0 + u_mode4_t1;
    const s_t u_flux4_5 = u_mode4_t4;
    const s_t u_flux4_6 = u_mode4_t3;
    const s_t u_flux4_7 = u_mode4_t4;
    const s_t u_flux4_8 = u_grad4_8*u_mode4_t0 + u_mode4_t1;
    const s_t u_grad5_0 = adj_value3*u_ddd_0;
    const s_t u_grad5_1 = adj_value4*u_ddd_0;
    const s_t u_grad5_2 = adj_value5*u_ddd_0;
    const s_t u_grad5_3 = adj_value3*u_ddd_1;
    const s_t u_grad5_4 = adj_value4*u_ddd_1;
    const s_t u_grad5_5 = adj_value5*u_ddd_1;
    const s_t u_grad5_6 = adj_value3*u_ddd_2;
    const s_t u_grad5_7 = adj_value4*u_ddd_2;
    const s_t u_grad5_8 = adj_value5*u_ddd_2;
    const s_t u_mode5_t0 = s_t(2)*mu_w1;
    const s_t u_mode5_t1 = lmbda_w1*u_grad5_0 + lmbda_w1*u_grad5_4 + lmbda_w1*u_grad5_8;
    const s_t u_mode5_t2 = mu_w1*u_grad5_1 + mu_w1*u_grad5_3;
    const s_t u_mode5_t3 = mu_w1*u_grad5_2 + mu_w1*u_grad5_6;
    const s_t u_mode5_t4 = mu_w1*u_grad5_5 + mu_w1*u_grad5_7;
    const s_t u_flux5_0 = u_grad5_0*u_mode5_t0 + u_mode5_t1;
    const s_t u_flux5_1 = u_mode5_t2;
    const s_t u_flux5_2 = u_mode5_t3;
    const s_t u_flux5_3 = u_mode5_t2;
    const s_t u_flux5_4 = u_grad5_4*u_mode5_t0 + u_mode5_t1;
    const s_t u_flux5_5 = u_mode5_t4;
    const s_t u_flux5_6 = u_mode5_t3;
    const s_t u_flux5_7 = u_mode5_t4;
    const s_t u_flux5_8 = u_grad5_8*u_mode5_t0 + u_mode5_t1;
    const s_t u_grad6_0 = adj_value6*u_ddd_0;
    const s_t u_grad6_1 = adj_value7*u_ddd_0;
    const s_t u_grad6_2 = adj_value8*u_ddd_0;
    const s_t u_grad6_3 = adj_value6*u_ddd_1;
    const s_t u_grad6_4 = adj_value7*u_ddd_1;
    const s_t u_grad6_5 = adj_value8*u_ddd_1;
    const s_t u_grad6_6 = adj_value6*u_ddd_2;
    const s_t u_grad6_7 = adj_value7*u_ddd_2;
    const s_t u_grad6_8 = adj_value8*u_ddd_2;
    const s_t u_mode6_t0 = s_t(2)*mu_w1;
    const s_t u_mode6_t1 = lmbda_w1*u_grad6_0 + lmbda_w1*u_grad6_4 + lmbda_w1*u_grad6_8;
    const s_t u_mode6_t2 = mu_w1*u_grad6_1 + mu_w1*u_grad6_3;
    const s_t u_mode6_t3 = mu_w1*u_grad6_2 + mu_w1*u_grad6_6;
    const s_t u_mode6_t4 = mu_w1*u_grad6_5 + mu_w1*u_grad6_7;
    const s_t u_flux6_0 = u_grad6_0*u_mode6_t0 + u_mode6_t1;
    const s_t u_flux6_1 = u_mode6_t2;
    const s_t u_flux6_2 = u_mode6_t3;
    const s_t u_flux6_3 = u_mode6_t2;
    const s_t u_flux6_4 = u_grad6_4*u_mode6_t0 + u_mode6_t1;
    const s_t u_flux6_5 = u_mode6_t4;
    const s_t u_flux6_6 = u_mode6_t3;
    const s_t u_flux6_7 = u_mode6_t4;
    const s_t u_flux6_8 = u_grad6_8*u_mode6_t0 + u_mode6_t1;
    const s_t r_dss_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t r_sds_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t r_ssd_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t r_dss_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t r_sds_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t r_ssd_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t r_dss_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t r_sds_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t r_ssd_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    const s_t r_dds_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2 + adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
    const s_t r_dsd_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2 + adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
    const s_t r_dds_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5 + adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
    const s_t r_dsd_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5 + adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
    const s_t r_dds_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8 + adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
    const s_t r_dsd_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8 + adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
    const s_t r_sdd_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2 + adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
    const s_t r_sdd_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5 + adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
    const s_t r_sdd_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8 + adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
    const s_t r_ddd_0 = adj_value0*u_flux4_0 + adj_value1*u_flux4_1 + adj_value2*u_flux4_2 + adj_value3*u_flux5_0 + adj_value4*u_flux5_1 + adj_value5*u_flux5_2 + adj_value6*u_flux6_0 + adj_value7*u_flux6_1 + adj_value8*u_flux6_2;
    const s_t r_ddd_1 = adj_value0*u_flux4_3 + adj_value1*u_flux4_4 + adj_value2*u_flux4_5 + adj_value3*u_flux5_3 + adj_value4*u_flux5_4 + adj_value5*u_flux5_5 + adj_value6*u_flux6_3 + adj_value7*u_flux6_4 + adj_value8*u_flux6_5;
    const s_t r_ddd_2 = adj_value0*u_flux4_6 + adj_value1*u_flux4_7 + adj_value2*u_flux4_8 + adj_value3*u_flux5_6 + adj_value4*u_flux5_7 + adj_value5*u_flux5_8 + adj_value6*u_flux6_6 + adj_value7*u_flux6_7 + adj_value8*u_flux6_8;
    const s_t r_dd1_0 = r_ddd_0 + r_dds_0;
    const s_t r_dd0_0 = -r_ddd_0 + r_dds_0;
    const s_t r_ds1_0 = r_dsd_0 + r_dss_0;
    const s_t r_ds0_0 = -r_dsd_0 + r_dss_0;
    const s_t r_sd1_0 = r_sdd_0 + r_sds_0;
    const s_t r_sd0_0 = -r_sdd_0 + r_sds_0;
    const s_t r_ss1_0 = r_ssd_0;
    const s_t r_ss0_0 = -r_ssd_0;
    const s_t r_d3_0 = r_dd1_0 + r_ds1_0;
    const s_t r_d2_0 = -r_dd1_0 + r_ds1_0;
    const s_t r_d1_0 = r_dd0_0 + r_ds0_0;
    const s_t r_d0_0 = -r_dd0_0 + r_ds0_0;
    const s_t r_s3_0 = r_sd1_0 + r_ss1_0;
    const s_t r_s2_0 = -r_sd1_0 + r_ss1_0;
    const s_t r_s1_0 = r_sd0_0 + r_ss0_0;
    const s_t r_s0_0 = -r_sd0_0 + r_ss0_0;
    const s_t r_dd1_1 = r_ddd_1 + r_dds_1;
    const s_t r_dd0_1 = -r_ddd_1 + r_dds_1;
    const s_t r_ds1_1 = r_dsd_1 + r_dss_1;
    const s_t r_ds0_1 = -r_dsd_1 + r_dss_1;
    const s_t r_sd1_1 = r_sdd_1 + r_sds_1;
    const s_t r_sd0_1 = -r_sdd_1 + r_sds_1;
    const s_t r_ss1_1 = r_ssd_1;
    const s_t r_ss0_1 = -r_ssd_1;
    const s_t r_d3_1 = r_dd1_1 + r_ds1_1;
    const s_t r_d2_1 = -r_dd1_1 + r_ds1_1;
    const s_t r_d1_1 = r_dd0_1 + r_ds0_1;
    const s_t r_d0_1 = -r_dd0_1 + r_ds0_1;
    const s_t r_s3_1 = r_sd1_1 + r_ss1_1;
    const s_t r_s2_1 = -r_sd1_1 + r_ss1_1;
    const s_t r_s1_1 = r_sd0_1 + r_ss0_1;
    const s_t r_s0_1 = -r_sd0_1 + r_ss0_1;
    const s_t r_dd1_2 = r_ddd_2 + r_dds_2;
    const s_t r_dd0_2 = -r_ddd_2 + r_dds_2;
    const s_t r_ds1_2 = r_dsd_2 + r_dss_2;
    const s_t r_ds0_2 = -r_dsd_2 + r_dss_2;
    const s_t r_sd1_2 = r_sdd_2 + r_sds_2;
    const s_t r_sd0_2 = -r_sdd_2 + r_sds_2;
    const s_t r_ss1_2 = r_ssd_2;
    const s_t r_ss0_2 = -r_ssd_2;
    const s_t r_d3_2 = r_dd1_2 + r_ds1_2;
    const s_t r_d2_2 = -r_dd1_2 + r_ds1_2;
    const s_t r_d1_2 = r_dd0_2 + r_ds0_2;
    const s_t r_d0_2 = -r_dd0_2 + r_ds0_2;
    const s_t r_s3_2 = r_sd1_2 + r_ss1_2;
    const s_t r_s2_2 = -r_sd1_2 + r_ss1_2;
    const s_t r_s1_2 = r_sd0_2 + r_ss0_2;
    const s_t r_s0_2 = -r_sd0_2 + r_ss0_2;
    out_streams[0][0] += -r_d0_0 + r_s0_0;
    out_streams[1][0] += -r_d0_1 + r_s0_1;
    out_streams[2][0] += -r_d0_2 + r_s0_2;
    out_streams[3][0] += r_d0_0 + r_s0_0;
    out_streams[4][0] += r_d0_1 + r_s0_1;
    out_streams[5][0] += r_d0_2 + r_s0_2;
    out_streams[6][0] += -r_d1_0 + r_s1_0;
    out_streams[7][0] += -r_d1_1 + r_s1_1;
    out_streams[8][0] += -r_d1_2 + r_s1_2;
    out_streams[9][0] += r_d1_0 + r_s1_0;
    out_streams[10][0] += r_d1_1 + r_s1_1;
    out_streams[11][0] += r_d1_2 + r_s1_2;
    out_streams[12][0] += -r_d2_0 + r_s2_0;
    out_streams[13][0] += -r_d2_1 + r_s2_1;
    out_streams[14][0] += -r_d2_2 + r_s2_2;
    out_streams[15][0] += r_d2_0 + r_s2_0;
    out_streams[16][0] += r_d2_1 + r_s2_1;
    out_streams[17][0] += r_d2_2 + r_s2_2;
    out_streams[18][0] += -r_d3_0 + r_s3_0;
    out_streams[19][0] += -r_d3_1 + r_s3_1;
    out_streams[20][0] += -r_d3_2 + r_s3_2;
    out_streams[21][0] += r_d3_0 + r_s3_0;
    out_streams[22][0] += r_d3_1 + r_s3_1;
    out_streams[23][0] += r_d3_2 + r_s3_2;
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_apply_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t grad_h_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q))];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1)];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2)];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q))];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1)];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR adj_q4 = adj4 + q * geometry_stride;
    const s_t *const RSTR adj_q5 = adj5 + q * geometry_stride;
    const s_t *const RSTR adj_q6 = adj6 + q * geometry_stride;
    const s_t *const RSTR adj_q7 = adj7 + q * geometry_stride;
    const s_t *const RSTR adj_q8 = adj8 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    {
      const s_t adj_value0 = adj_q0[0];
      const s_t adj_value1 = adj_q1[0];
      const s_t adj_value2 = adj_q2[0];
      const s_t adj_value3 = adj_q3[0];
      const s_t adj_value4 = adj_q4[0];
      const s_t adj_value5 = adj_q5[0];
      const s_t adj_value6 = adj_q6[0];
      const s_t adj_value7 = adj_q7[0];
      const s_t adj_value8 = adj_q8[0];
      const s_t det_value0 = det_q0[0];
      s_t trial_grad[9];
      const s_t idet = s_t(1) / det_value0;
      trial_grad[0] = (grad_h_ref0[0] * adj_value0 + grad_h_ref1[0] * adj_value3 + grad_h_ref2[0] * adj_value6) * idet;
      trial_grad[1] = (grad_h_ref0[0] * adj_value1 + grad_h_ref1[0] * adj_value4 + grad_h_ref2[0] * adj_value7) * idet;
      trial_grad[2] = (grad_h_ref0[0] * adj_value2 + grad_h_ref1[0] * adj_value5 + grad_h_ref2[0] * adj_value8) * idet;
      trial_grad[3] = (grad_h_ref3[0] * adj_value0 + grad_h_ref4[0] * adj_value3 + grad_h_ref5[0] * adj_value6) * idet;
      trial_grad[4] = (grad_h_ref3[0] * adj_value1 + grad_h_ref4[0] * adj_value4 + grad_h_ref5[0] * adj_value7) * idet;
      trial_grad[5] = (grad_h_ref3[0] * adj_value2 + grad_h_ref4[0] * adj_value5 + grad_h_ref5[0] * adj_value8) * idet;
      trial_grad[6] = (grad_h_ref6[0] * adj_value0 + grad_h_ref7[0] * adj_value3 + grad_h_ref8[0] * adj_value6) * idet;
      trial_grad[7] = (grad_h_ref6[0] * adj_value1 + grad_h_ref7[0] * adj_value4 + grad_h_ref8[0] * adj_value7) * idet;
      trial_grad[8] = (grad_h_ref6[0] * adj_value2 + grad_h_ref7[0] * adj_value5 + grad_h_ref8[0] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad[0];
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad[4];
    const s_t weak_mat_tmp2 = s_t(2)*trial_grad[8];
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(trial_grad[1] + trial_grad[3]);
    const s_t weak_mat_tmp5 = mu*(trial_grad[2] + trial_grad[6]);
    const s_t weak_mat_tmp6 = mu*(trial_grad[5] + trial_grad[7]);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3[0] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4[0] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5[0] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6[0] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7[0] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8[0] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[3 * NQ], out_streams, 1);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[6 * NQ], out_streams, 2);
}

#if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
// linear_elasticity_d3_tensor_product_apply_point: the apply at one point, the apply block's point section; the device's apply on the
// FP64 matrix units reads it (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
struct linear_elasticity_d3_tensor_product_apply_point {
  static constexpr int n_parameters = 2;
  static constexpr bool reads_current = false;

  template <typename s_t>
  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,
                                               const s_t *const RSTR grad_h_ref,
                                               const s_t *const RSTR,
                                               const s_t *const RSTR adj,
                                               const s_t det,
                                               const s_t qw,
                                               s_t *const RSTR loperand) {
    const s_t lmbda = parameters[0];
    const s_t mu = parameters[1];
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
    s_t trial_grad[9];
    trial_grad[0] = (grad_h_ref[0] * adj_value0 + grad_h_ref[1] * adj_value3 + grad_h_ref[2] * adj_value6) * idet;
    trial_grad[1] = (grad_h_ref[0] * adj_value1 + grad_h_ref[1] * adj_value4 + grad_h_ref[2] * adj_value7) * idet;
    trial_grad[2] = (grad_h_ref[0] * adj_value2 + grad_h_ref[1] * adj_value5 + grad_h_ref[2] * adj_value8) * idet;
    trial_grad[3] = (grad_h_ref[3] * adj_value0 + grad_h_ref[4] * adj_value3 + grad_h_ref[5] * adj_value6) * idet;
    trial_grad[4] = (grad_h_ref[3] * adj_value1 + grad_h_ref[4] * adj_value4 + grad_h_ref[5] * adj_value7) * idet;
    trial_grad[5] = (grad_h_ref[3] * adj_value2 + grad_h_ref[4] * adj_value5 + grad_h_ref[5] * adj_value8) * idet;
    trial_grad[6] = (grad_h_ref[6] * adj_value0 + grad_h_ref[7] * adj_value3 + grad_h_ref[8] * adj_value6) * idet;
    trial_grad[7] = (grad_h_ref[6] * adj_value1 + grad_h_ref[7] * adj_value4 + grad_h_ref[8] * adj_value7) * idet;
    trial_grad[8] = (grad_h_ref[6] * adj_value2 + grad_h_ref[7] * adj_value5 + grad_h_ref[8] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad[0];
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad[4];
    const s_t weak_mat_tmp2 = s_t(2)*trial_grad[8];
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(trial_grad[1] + trial_grad[3]);
    const s_t weak_mat_tmp5 = mu*(trial_grad[2] + trial_grad[6]);
    const s_t weak_mat_tmp6 = mu*(trial_grad[5] + trial_grad[7]);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
    loperand[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    loperand[1] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    loperand[2] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    loperand[3] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
    loperand[4] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
    loperand[5] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
    loperand[6] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
    loperand[7] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
    loperand[8] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
  }
};
#endif

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_tensor_product_hex8_affine_apply_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NS == 8, "NS does not match the element");
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t adj_value4 = adj4[0];
    const s_t adj_value5 = adj5[0];
    const s_t adj_value6 = adj6[0];
    const s_t adj_value7 = adj7[0];
    const s_t adj_value8 = adj8[0];
    const s_t weight1 = ((s_t(1) / s_t(144)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight3 = s_t(3)*weight1;
    const s_t lmbda_w3 = lmbda*weight3;
    const s_t mu_w3 = mu*weight3;
    const s_t weight9 = s_t(9)*weight1;
    const s_t lmbda_w9 = lmbda*weight9;
    const s_t mu_w9 = mu*weight9;
    const s_t h_less0_0 = sfem_less_first(h_streams[0][0], h_streams[0][0]);
    const s_t h_less1_0 = sfem_less_first(h_streams[3][0], h_streams[0][0]);
    const s_t h_less2_0 = sfem_less_first(h_streams[6][0], h_streams[0][0]);
    const s_t h_less3_0 = sfem_less_first(h_streams[9][0], h_streams[0][0]);
    const s_t h_less4_0 = sfem_less_first(h_streams[12][0], h_streams[0][0]);
    const s_t h_less5_0 = sfem_less_first(h_streams[15][0], h_streams[0][0]);
    const s_t h_less6_0 = sfem_less_first(h_streams[18][0], h_streams[0][0]);
    const s_t h_less7_0 = sfem_less_first(h_streams[21][0], h_streams[0][0]);
    const s_t h_s0_0 = h_less0_0 + h_less1_0;
    const s_t h_s1_0 = h_less2_0 + h_less3_0;
    const s_t h_s2_0 = h_less4_0 + h_less5_0;
    const s_t h_s3_0 = h_less6_0 + h_less7_0;
    const s_t h_d0_0 = -h_less0_0 + h_less1_0;
    const s_t h_d1_0 = -h_less2_0 + h_less3_0;
    const s_t h_d2_0 = -h_less4_0 + h_less5_0;
    const s_t h_d3_0 = -h_less6_0 + h_less7_0;
    const s_t h_ss0_0 = h_s0_0 + h_s1_0;
    const s_t h_ss1_0 = h_s2_0 + h_s3_0;
    const s_t h_sd0_0 = -h_s0_0 + h_s1_0;
    const s_t h_sd1_0 = -h_s2_0 + h_s3_0;
    const s_t h_ds0_0 = h_d0_0 + h_d1_0;
    const s_t h_ds1_0 = h_d2_0 + h_d3_0;
    const s_t h_dd0_0 = -h_d0_0 + h_d1_0;
    const s_t h_dd1_0 = -h_d2_0 + h_d3_0;
    const s_t h_dss_0 = h_ds0_0 + h_ds1_0;
    const s_t h_sds_0 = h_sd0_0 + h_sd1_0;
    const s_t h_dds_0 = h_dd0_0 + h_dd1_0;
    const s_t h_ssd_0 = -h_ss0_0 + h_ss1_0;
    const s_t h_dsd_0 = -h_ds0_0 + h_ds1_0;
    const s_t h_sdd_0 = -h_sd0_0 + h_sd1_0;
    const s_t h_ddd_0 = -h_dd0_0 + h_dd1_0;
    const s_t h_less0_1 = sfem_less_first(h_streams[1][0], h_streams[1][0]);
    const s_t h_less1_1 = sfem_less_first(h_streams[4][0], h_streams[1][0]);
    const s_t h_less2_1 = sfem_less_first(h_streams[7][0], h_streams[1][0]);
    const s_t h_less3_1 = sfem_less_first(h_streams[10][0], h_streams[1][0]);
    const s_t h_less4_1 = sfem_less_first(h_streams[13][0], h_streams[1][0]);
    const s_t h_less5_1 = sfem_less_first(h_streams[16][0], h_streams[1][0]);
    const s_t h_less6_1 = sfem_less_first(h_streams[19][0], h_streams[1][0]);
    const s_t h_less7_1 = sfem_less_first(h_streams[22][0], h_streams[1][0]);
    const s_t h_s0_1 = h_less0_1 + h_less1_1;
    const s_t h_s1_1 = h_less2_1 + h_less3_1;
    const s_t h_s2_1 = h_less4_1 + h_less5_1;
    const s_t h_s3_1 = h_less6_1 + h_less7_1;
    const s_t h_d0_1 = -h_less0_1 + h_less1_1;
    const s_t h_d1_1 = -h_less2_1 + h_less3_1;
    const s_t h_d2_1 = -h_less4_1 + h_less5_1;
    const s_t h_d3_1 = -h_less6_1 + h_less7_1;
    const s_t h_ss0_1 = h_s0_1 + h_s1_1;
    const s_t h_ss1_1 = h_s2_1 + h_s3_1;
    const s_t h_sd0_1 = -h_s0_1 + h_s1_1;
    const s_t h_sd1_1 = -h_s2_1 + h_s3_1;
    const s_t h_ds0_1 = h_d0_1 + h_d1_1;
    const s_t h_ds1_1 = h_d2_1 + h_d3_1;
    const s_t h_dd0_1 = -h_d0_1 + h_d1_1;
    const s_t h_dd1_1 = -h_d2_1 + h_d3_1;
    const s_t h_dss_1 = h_ds0_1 + h_ds1_1;
    const s_t h_sds_1 = h_sd0_1 + h_sd1_1;
    const s_t h_dds_1 = h_dd0_1 + h_dd1_1;
    const s_t h_ssd_1 = -h_ss0_1 + h_ss1_1;
    const s_t h_dsd_1 = -h_ds0_1 + h_ds1_1;
    const s_t h_sdd_1 = -h_sd0_1 + h_sd1_1;
    const s_t h_ddd_1 = -h_dd0_1 + h_dd1_1;
    const s_t h_less0_2 = sfem_less_first(h_streams[2][0], h_streams[2][0]);
    const s_t h_less1_2 = sfem_less_first(h_streams[5][0], h_streams[2][0]);
    const s_t h_less2_2 = sfem_less_first(h_streams[8][0], h_streams[2][0]);
    const s_t h_less3_2 = sfem_less_first(h_streams[11][0], h_streams[2][0]);
    const s_t h_less4_2 = sfem_less_first(h_streams[14][0], h_streams[2][0]);
    const s_t h_less5_2 = sfem_less_first(h_streams[17][0], h_streams[2][0]);
    const s_t h_less6_2 = sfem_less_first(h_streams[20][0], h_streams[2][0]);
    const s_t h_less7_2 = sfem_less_first(h_streams[23][0], h_streams[2][0]);
    const s_t h_s0_2 = h_less0_2 + h_less1_2;
    const s_t h_s1_2 = h_less2_2 + h_less3_2;
    const s_t h_s2_2 = h_less4_2 + h_less5_2;
    const s_t h_s3_2 = h_less6_2 + h_less7_2;
    const s_t h_d0_2 = -h_less0_2 + h_less1_2;
    const s_t h_d1_2 = -h_less2_2 + h_less3_2;
    const s_t h_d2_2 = -h_less4_2 + h_less5_2;
    const s_t h_d3_2 = -h_less6_2 + h_less7_2;
    const s_t h_ss0_2 = h_s0_2 + h_s1_2;
    const s_t h_ss1_2 = h_s2_2 + h_s3_2;
    const s_t h_sd0_2 = -h_s0_2 + h_s1_2;
    const s_t h_sd1_2 = -h_s2_2 + h_s3_2;
    const s_t h_ds0_2 = h_d0_2 + h_d1_2;
    const s_t h_ds1_2 = h_d2_2 + h_d3_2;
    const s_t h_dd0_2 = -h_d0_2 + h_d1_2;
    const s_t h_dd1_2 = -h_d2_2 + h_d3_2;
    const s_t h_dss_2 = h_ds0_2 + h_ds1_2;
    const s_t h_sds_2 = h_sd0_2 + h_sd1_2;
    const s_t h_dds_2 = h_dd0_2 + h_dd1_2;
    const s_t h_ssd_2 = -h_ss0_2 + h_ss1_2;
    const s_t h_dsd_2 = -h_ds0_2 + h_ds1_2;
    const s_t h_sdd_2 = -h_sd0_2 + h_sd1_2;
    const s_t h_ddd_2 = -h_dd0_2 + h_dd1_2;
    const s_t h_grad0_0 = adj_value0*h_dss_0 + adj_value3*h_sds_0 + adj_value6*h_ssd_0;
    const s_t h_grad0_1 = adj_value1*h_dss_0 + adj_value4*h_sds_0 + adj_value7*h_ssd_0;
    const s_t h_grad0_2 = adj_value2*h_dss_0 + adj_value5*h_sds_0 + adj_value8*h_ssd_0;
    const s_t h_grad0_3 = adj_value0*h_dss_1 + adj_value3*h_sds_1 + adj_value6*h_ssd_1;
    const s_t h_grad0_4 = adj_value1*h_dss_1 + adj_value4*h_sds_1 + adj_value7*h_ssd_1;
    const s_t h_grad0_5 = adj_value2*h_dss_1 + adj_value5*h_sds_1 + adj_value8*h_ssd_1;
    const s_t h_grad0_6 = adj_value0*h_dss_2 + adj_value3*h_sds_2 + adj_value6*h_ssd_2;
    const s_t h_grad0_7 = adj_value1*h_dss_2 + adj_value4*h_sds_2 + adj_value7*h_ssd_2;
    const s_t h_grad0_8 = adj_value2*h_dss_2 + adj_value5*h_sds_2 + adj_value8*h_ssd_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w9;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w9 + h_grad0_4*lmbda_w9 + h_grad0_8*lmbda_w9;
    const s_t h_mode0_t2 = h_grad0_1*mu_w9 + h_grad0_3*mu_w9;
    const s_t h_mode0_t3 = h_grad0_2*mu_w9 + h_grad0_6*mu_w9;
    const s_t h_mode0_t4 = h_grad0_5*mu_w9 + h_grad0_7*mu_w9;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t h_grad1_0 = adj_value3*h_dds_0 + adj_value6*h_dsd_0;
    const s_t h_grad1_1 = adj_value4*h_dds_0 + adj_value7*h_dsd_0;
    const s_t h_grad1_2 = adj_value5*h_dds_0 + adj_value8*h_dsd_0;
    const s_t h_grad1_3 = adj_value3*h_dds_1 + adj_value6*h_dsd_1;
    const s_t h_grad1_4 = adj_value4*h_dds_1 + adj_value7*h_dsd_1;
    const s_t h_grad1_5 = adj_value5*h_dds_1 + adj_value8*h_dsd_1;
    const s_t h_grad1_6 = adj_value3*h_dds_2 + adj_value6*h_dsd_2;
    const s_t h_grad1_7 = adj_value4*h_dds_2 + adj_value7*h_dsd_2;
    const s_t h_grad1_8 = adj_value5*h_dds_2 + adj_value8*h_dsd_2;
    const s_t h_mode1_t0 = s_t(2)*mu_w3;
    const s_t h_mode1_t1 = h_grad1_0*lmbda_w3 + h_grad1_4*lmbda_w3 + h_grad1_8*lmbda_w3;
    const s_t h_mode1_t2 = h_grad1_1*mu_w3 + h_grad1_3*mu_w3;
    const s_t h_mode1_t3 = h_grad1_2*mu_w3 + h_grad1_6*mu_w3;
    const s_t h_mode1_t4 = h_grad1_5*mu_w3 + h_grad1_7*mu_w3;
    const s_t h_flux1_0 = h_grad1_0*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_1 = h_mode1_t2;
    const s_t h_flux1_2 = h_mode1_t3;
    const s_t h_flux1_3 = h_mode1_t2;
    const s_t h_flux1_4 = h_grad1_4*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_5 = h_mode1_t4;
    const s_t h_flux1_6 = h_mode1_t3;
    const s_t h_flux1_7 = h_mode1_t4;
    const s_t h_flux1_8 = h_grad1_8*h_mode1_t0 + h_mode1_t1;
    const s_t h_grad2_0 = adj_value0*h_dds_0 + adj_value6*h_sdd_0;
    const s_t h_grad2_1 = adj_value1*h_dds_0 + adj_value7*h_sdd_0;
    const s_t h_grad2_2 = adj_value2*h_dds_0 + adj_value8*h_sdd_0;
    const s_t h_grad2_3 = adj_value0*h_dds_1 + adj_value6*h_sdd_1;
    const s_t h_grad2_4 = adj_value1*h_dds_1 + adj_value7*h_sdd_1;
    const s_t h_grad2_5 = adj_value2*h_dds_1 + adj_value8*h_sdd_1;
    const s_t h_grad2_6 = adj_value0*h_dds_2 + adj_value6*h_sdd_2;
    const s_t h_grad2_7 = adj_value1*h_dds_2 + adj_value7*h_sdd_2;
    const s_t h_grad2_8 = adj_value2*h_dds_2 + adj_value8*h_sdd_2;
    const s_t h_mode2_t0 = s_t(2)*mu_w3;
    const s_t h_mode2_t1 = h_grad2_0*lmbda_w3 + h_grad2_4*lmbda_w3 + h_grad2_8*lmbda_w3;
    const s_t h_mode2_t2 = h_grad2_1*mu_w3 + h_grad2_3*mu_w3;
    const s_t h_mode2_t3 = h_grad2_2*mu_w3 + h_grad2_6*mu_w3;
    const s_t h_mode2_t4 = h_grad2_5*mu_w3 + h_grad2_7*mu_w3;
    const s_t h_flux2_0 = h_grad2_0*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_1 = h_mode2_t2;
    const s_t h_flux2_2 = h_mode2_t3;
    const s_t h_flux2_3 = h_mode2_t2;
    const s_t h_flux2_4 = h_grad2_4*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_5 = h_mode2_t4;
    const s_t h_flux2_6 = h_mode2_t3;
    const s_t h_flux2_7 = h_mode2_t4;
    const s_t h_flux2_8 = h_grad2_8*h_mode2_t0 + h_mode2_t1;
    const s_t h_grad3_0 = adj_value0*h_dsd_0 + adj_value3*h_sdd_0;
    const s_t h_grad3_1 = adj_value1*h_dsd_0 + adj_value4*h_sdd_0;
    const s_t h_grad3_2 = adj_value2*h_dsd_0 + adj_value5*h_sdd_0;
    const s_t h_grad3_3 = adj_value0*h_dsd_1 + adj_value3*h_sdd_1;
    const s_t h_grad3_4 = adj_value1*h_dsd_1 + adj_value4*h_sdd_1;
    const s_t h_grad3_5 = adj_value2*h_dsd_1 + adj_value5*h_sdd_1;
    const s_t h_grad3_6 = adj_value0*h_dsd_2 + adj_value3*h_sdd_2;
    const s_t h_grad3_7 = adj_value1*h_dsd_2 + adj_value4*h_sdd_2;
    const s_t h_grad3_8 = adj_value2*h_dsd_2 + adj_value5*h_sdd_2;
    const s_t h_mode3_t0 = s_t(2)*mu_w3;
    const s_t h_mode3_t1 = h_grad3_0*lmbda_w3 + h_grad3_4*lmbda_w3 + h_grad3_8*lmbda_w3;
    const s_t h_mode3_t2 = h_grad3_1*mu_w3 + h_grad3_3*mu_w3;
    const s_t h_mode3_t3 = h_grad3_2*mu_w3 + h_grad3_6*mu_w3;
    const s_t h_mode3_t4 = h_grad3_5*mu_w3 + h_grad3_7*mu_w3;
    const s_t h_flux3_0 = h_grad3_0*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_1 = h_mode3_t2;
    const s_t h_flux3_2 = h_mode3_t3;
    const s_t h_flux3_3 = h_mode3_t2;
    const s_t h_flux3_4 = h_grad3_4*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_5 = h_mode3_t4;
    const s_t h_flux3_6 = h_mode3_t3;
    const s_t h_flux3_7 = h_mode3_t4;
    const s_t h_flux3_8 = h_grad3_8*h_mode3_t0 + h_mode3_t1;
    const s_t h_grad4_0 = adj_value0*h_ddd_0;
    const s_t h_grad4_1 = adj_value1*h_ddd_0;
    const s_t h_grad4_2 = adj_value2*h_ddd_0;
    const s_t h_grad4_3 = adj_value0*h_ddd_1;
    const s_t h_grad4_4 = adj_value1*h_ddd_1;
    const s_t h_grad4_5 = adj_value2*h_ddd_1;
    const s_t h_grad4_6 = adj_value0*h_ddd_2;
    const s_t h_grad4_7 = adj_value1*h_ddd_2;
    const s_t h_grad4_8 = adj_value2*h_ddd_2;
    const s_t h_mode4_t0 = s_t(2)*mu_w1;
    const s_t h_mode4_t1 = h_grad4_0*lmbda_w1 + h_grad4_4*lmbda_w1 + h_grad4_8*lmbda_w1;
    const s_t h_mode4_t2 = h_grad4_1*mu_w1 + h_grad4_3*mu_w1;
    const s_t h_mode4_t3 = h_grad4_2*mu_w1 + h_grad4_6*mu_w1;
    const s_t h_mode4_t4 = h_grad4_5*mu_w1 + h_grad4_7*mu_w1;
    const s_t h_flux4_0 = h_grad4_0*h_mode4_t0 + h_mode4_t1;
    const s_t h_flux4_1 = h_mode4_t2;
    const s_t h_flux4_2 = h_mode4_t3;
    const s_t h_flux4_3 = h_mode4_t2;
    const s_t h_flux4_4 = h_grad4_4*h_mode4_t0 + h_mode4_t1;
    const s_t h_flux4_5 = h_mode4_t4;
    const s_t h_flux4_6 = h_mode4_t3;
    const s_t h_flux4_7 = h_mode4_t4;
    const s_t h_flux4_8 = h_grad4_8*h_mode4_t0 + h_mode4_t1;
    const s_t h_grad5_0 = adj_value3*h_ddd_0;
    const s_t h_grad5_1 = adj_value4*h_ddd_0;
    const s_t h_grad5_2 = adj_value5*h_ddd_0;
    const s_t h_grad5_3 = adj_value3*h_ddd_1;
    const s_t h_grad5_4 = adj_value4*h_ddd_1;
    const s_t h_grad5_5 = adj_value5*h_ddd_1;
    const s_t h_grad5_6 = adj_value3*h_ddd_2;
    const s_t h_grad5_7 = adj_value4*h_ddd_2;
    const s_t h_grad5_8 = adj_value5*h_ddd_2;
    const s_t h_mode5_t0 = s_t(2)*mu_w1;
    const s_t h_mode5_t1 = h_grad5_0*lmbda_w1 + h_grad5_4*lmbda_w1 + h_grad5_8*lmbda_w1;
    const s_t h_mode5_t2 = h_grad5_1*mu_w1 + h_grad5_3*mu_w1;
    const s_t h_mode5_t3 = h_grad5_2*mu_w1 + h_grad5_6*mu_w1;
    const s_t h_mode5_t4 = h_grad5_5*mu_w1 + h_grad5_7*mu_w1;
    const s_t h_flux5_0 = h_grad5_0*h_mode5_t0 + h_mode5_t1;
    const s_t h_flux5_1 = h_mode5_t2;
    const s_t h_flux5_2 = h_mode5_t3;
    const s_t h_flux5_3 = h_mode5_t2;
    const s_t h_flux5_4 = h_grad5_4*h_mode5_t0 + h_mode5_t1;
    const s_t h_flux5_5 = h_mode5_t4;
    const s_t h_flux5_6 = h_mode5_t3;
    const s_t h_flux5_7 = h_mode5_t4;
    const s_t h_flux5_8 = h_grad5_8*h_mode5_t0 + h_mode5_t1;
    const s_t h_grad6_0 = adj_value6*h_ddd_0;
    const s_t h_grad6_1 = adj_value7*h_ddd_0;
    const s_t h_grad6_2 = adj_value8*h_ddd_0;
    const s_t h_grad6_3 = adj_value6*h_ddd_1;
    const s_t h_grad6_4 = adj_value7*h_ddd_1;
    const s_t h_grad6_5 = adj_value8*h_ddd_1;
    const s_t h_grad6_6 = adj_value6*h_ddd_2;
    const s_t h_grad6_7 = adj_value7*h_ddd_2;
    const s_t h_grad6_8 = adj_value8*h_ddd_2;
    const s_t h_mode6_t0 = s_t(2)*mu_w1;
    const s_t h_mode6_t1 = h_grad6_0*lmbda_w1 + h_grad6_4*lmbda_w1 + h_grad6_8*lmbda_w1;
    const s_t h_mode6_t2 = h_grad6_1*mu_w1 + h_grad6_3*mu_w1;
    const s_t h_mode6_t3 = h_grad6_2*mu_w1 + h_grad6_6*mu_w1;
    const s_t h_mode6_t4 = h_grad6_5*mu_w1 + h_grad6_7*mu_w1;
    const s_t h_flux6_0 = h_grad6_0*h_mode6_t0 + h_mode6_t1;
    const s_t h_flux6_1 = h_mode6_t2;
    const s_t h_flux6_2 = h_mode6_t3;
    const s_t h_flux6_3 = h_mode6_t2;
    const s_t h_flux6_4 = h_grad6_4*h_mode6_t0 + h_mode6_t1;
    const s_t h_flux6_5 = h_mode6_t4;
    const s_t h_flux6_6 = h_mode6_t3;
    const s_t h_flux6_7 = h_mode6_t4;
    const s_t h_flux6_8 = h_grad6_8*h_mode6_t0 + h_mode6_t1;
    const s_t r_dss_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t r_sds_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t r_ssd_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t r_dss_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t r_sds_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t r_ssd_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t r_dss_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t r_sds_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t r_ssd_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    const s_t r_dds_0 = adj_value0*h_flux2_0 + adj_value1*h_flux2_1 + adj_value2*h_flux2_2 + adj_value3*h_flux1_0 + adj_value4*h_flux1_1 + adj_value5*h_flux1_2;
    const s_t r_dsd_0 = adj_value0*h_flux3_0 + adj_value1*h_flux3_1 + adj_value2*h_flux3_2 + adj_value6*h_flux1_0 + adj_value7*h_flux1_1 + adj_value8*h_flux1_2;
    const s_t r_dds_1 = adj_value0*h_flux2_3 + adj_value1*h_flux2_4 + adj_value2*h_flux2_5 + adj_value3*h_flux1_3 + adj_value4*h_flux1_4 + adj_value5*h_flux1_5;
    const s_t r_dsd_1 = adj_value0*h_flux3_3 + adj_value1*h_flux3_4 + adj_value2*h_flux3_5 + adj_value6*h_flux1_3 + adj_value7*h_flux1_4 + adj_value8*h_flux1_5;
    const s_t r_dds_2 = adj_value0*h_flux2_6 + adj_value1*h_flux2_7 + adj_value2*h_flux2_8 + adj_value3*h_flux1_6 + adj_value4*h_flux1_7 + adj_value5*h_flux1_8;
    const s_t r_dsd_2 = adj_value0*h_flux3_6 + adj_value1*h_flux3_7 + adj_value2*h_flux3_8 + adj_value6*h_flux1_6 + adj_value7*h_flux1_7 + adj_value8*h_flux1_8;
    const s_t r_sdd_0 = adj_value3*h_flux3_0 + adj_value4*h_flux3_1 + adj_value5*h_flux3_2 + adj_value6*h_flux2_0 + adj_value7*h_flux2_1 + adj_value8*h_flux2_2;
    const s_t r_sdd_1 = adj_value3*h_flux3_3 + adj_value4*h_flux3_4 + adj_value5*h_flux3_5 + adj_value6*h_flux2_3 + adj_value7*h_flux2_4 + adj_value8*h_flux2_5;
    const s_t r_sdd_2 = adj_value3*h_flux3_6 + adj_value4*h_flux3_7 + adj_value5*h_flux3_8 + adj_value6*h_flux2_6 + adj_value7*h_flux2_7 + adj_value8*h_flux2_8;
    const s_t r_ddd_0 = adj_value0*h_flux4_0 + adj_value1*h_flux4_1 + adj_value2*h_flux4_2 + adj_value3*h_flux5_0 + adj_value4*h_flux5_1 + adj_value5*h_flux5_2 + adj_value6*h_flux6_0 + adj_value7*h_flux6_1 + adj_value8*h_flux6_2;
    const s_t r_ddd_1 = adj_value0*h_flux4_3 + adj_value1*h_flux4_4 + adj_value2*h_flux4_5 + adj_value3*h_flux5_3 + adj_value4*h_flux5_4 + adj_value5*h_flux5_5 + adj_value6*h_flux6_3 + adj_value7*h_flux6_4 + adj_value8*h_flux6_5;
    const s_t r_ddd_2 = adj_value0*h_flux4_6 + adj_value1*h_flux4_7 + adj_value2*h_flux4_8 + adj_value3*h_flux5_6 + adj_value4*h_flux5_7 + adj_value5*h_flux5_8 + adj_value6*h_flux6_6 + adj_value7*h_flux6_7 + adj_value8*h_flux6_8;
    const s_t r_dd1_0 = r_ddd_0 + r_dds_0;
    const s_t r_dd0_0 = -r_ddd_0 + r_dds_0;
    const s_t r_ds1_0 = r_dsd_0 + r_dss_0;
    const s_t r_ds0_0 = -r_dsd_0 + r_dss_0;
    const s_t r_sd1_0 = r_sdd_0 + r_sds_0;
    const s_t r_sd0_0 = -r_sdd_0 + r_sds_0;
    const s_t r_ss1_0 = r_ssd_0;
    const s_t r_ss0_0 = -r_ssd_0;
    const s_t r_d3_0 = r_dd1_0 + r_ds1_0;
    const s_t r_d2_0 = -r_dd1_0 + r_ds1_0;
    const s_t r_d1_0 = r_dd0_0 + r_ds0_0;
    const s_t r_d0_0 = -r_dd0_0 + r_ds0_0;
    const s_t r_s3_0 = r_sd1_0 + r_ss1_0;
    const s_t r_s2_0 = -r_sd1_0 + r_ss1_0;
    const s_t r_s1_0 = r_sd0_0 + r_ss0_0;
    const s_t r_s0_0 = -r_sd0_0 + r_ss0_0;
    const s_t r_dd1_1 = r_ddd_1 + r_dds_1;
    const s_t r_dd0_1 = -r_ddd_1 + r_dds_1;
    const s_t r_ds1_1 = r_dsd_1 + r_dss_1;
    const s_t r_ds0_1 = -r_dsd_1 + r_dss_1;
    const s_t r_sd1_1 = r_sdd_1 + r_sds_1;
    const s_t r_sd0_1 = -r_sdd_1 + r_sds_1;
    const s_t r_ss1_1 = r_ssd_1;
    const s_t r_ss0_1 = -r_ssd_1;
    const s_t r_d3_1 = r_dd1_1 + r_ds1_1;
    const s_t r_d2_1 = -r_dd1_1 + r_ds1_1;
    const s_t r_d1_1 = r_dd0_1 + r_ds0_1;
    const s_t r_d0_1 = -r_dd0_1 + r_ds0_1;
    const s_t r_s3_1 = r_sd1_1 + r_ss1_1;
    const s_t r_s2_1 = -r_sd1_1 + r_ss1_1;
    const s_t r_s1_1 = r_sd0_1 + r_ss0_1;
    const s_t r_s0_1 = -r_sd0_1 + r_ss0_1;
    const s_t r_dd1_2 = r_ddd_2 + r_dds_2;
    const s_t r_dd0_2 = -r_ddd_2 + r_dds_2;
    const s_t r_ds1_2 = r_dsd_2 + r_dss_2;
    const s_t r_ds0_2 = -r_dsd_2 + r_dss_2;
    const s_t r_sd1_2 = r_sdd_2 + r_sds_2;
    const s_t r_sd0_2 = -r_sdd_2 + r_sds_2;
    const s_t r_ss1_2 = r_ssd_2;
    const s_t r_ss0_2 = -r_ssd_2;
    const s_t r_d3_2 = r_dd1_2 + r_ds1_2;
    const s_t r_d2_2 = -r_dd1_2 + r_ds1_2;
    const s_t r_d1_2 = r_dd0_2 + r_ds0_2;
    const s_t r_d0_2 = -r_dd0_2 + r_ds0_2;
    const s_t r_s3_2 = r_sd1_2 + r_ss1_2;
    const s_t r_s2_2 = -r_sd1_2 + r_ss1_2;
    const s_t r_s1_2 = r_sd0_2 + r_ss0_2;
    const s_t r_s0_2 = -r_sd0_2 + r_ss0_2;
    out_streams[0][0] += -r_d0_0 + r_s0_0;
    out_streams[1][0] += -r_d0_1 + r_s0_1;
    out_streams[2][0] += -r_d0_2 + r_s0_2;
    out_streams[3][0] += r_d0_0 + r_s0_0;
    out_streams[4][0] += r_d0_1 + r_s0_1;
    out_streams[5][0] += r_d0_2 + r_s0_2;
    out_streams[6][0] += -r_d1_0 + r_s1_0;
    out_streams[7][0] += -r_d1_1 + r_s1_1;
    out_streams[8][0] += -r_d1_2 + r_s1_2;
    out_streams[9][0] += r_d1_0 + r_s1_0;
    out_streams[10][0] += r_d1_1 + r_s1_1;
    out_streams[11][0] += r_d1_2 + r_s1_2;
    out_streams[12][0] += -r_d2_0 + r_s2_0;
    out_streams[13][0] += -r_d2_1 + r_s2_1;
    out_streams[14][0] += -r_d2_2 + r_s2_2;
    out_streams[15][0] += r_d2_0 + r_s2_0;
    out_streams[16][0] += r_d2_1 + r_s2_1;
    out_streams[17][0] += r_d2_2 + r_s2_2;
    out_streams[18][0] += -r_d3_0 + r_s3_0;
    out_streams[19][0] += -r_d3_1 + r_s3_1;
    out_streams[20][0] += -r_d3_2 + r_s3_2;
    out_streams[21][0] += r_d3_0 + r_s3_0;
    out_streams[22][0] += r_d3_1 + r_s3_1;
    out_streams[23][0] += r_d3_2 + r_s3_2;
  }
}

} // namespace codegen
} // namespace sfem

#endif
