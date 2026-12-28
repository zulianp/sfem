#ifndef LAPLACE_D3_TENSOR_PRODUCT_LOCAL_CUH
#define LAPLACE_D3_TENSOR_PRODUCT_LOCAL_CUH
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
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_objective_at_state_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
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
      s_t gu[3];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu[0]) + pow_2(gu[1]) + pow_2(gu[2])));
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_objective_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        const s_t *const RSTR h_streams[NS * 1],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_tensor_product_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, kappa, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t grad_h_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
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
    s_t gu_base_v[3];
    s_t trial_grad_v[3];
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
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      {
        const s_t det_value0 = det_q0[0];
        s_t gu[3];
        gu[0] = gu_base_v[0] + alpha * trial_grad_v[0];
        gu[1] = gu_base_v[1] + alpha * trial_grad_v[1];
        gu[2] = gu_base_v[2] + alpha * trial_grad_v[2];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu[0]) + pow_2(gu[1]) + pow_2(gu[2])));
      }
    }
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_hex8_affine_objective_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
        const s_t *const RSTR h_streams[NS * 1],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NS == 8, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    {
      const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
      const s_t fff0 = geom_metric0[0]*metric_scale;
      const s_t fff1 = geom_metric1[0]*metric_scale;
      const s_t fff2 = geom_metric2[0]*metric_scale;
      const s_t fff3 = geom_metric3[0]*metric_scale;
      const s_t fff4 = geom_metric4[0]*metric_scale;
      const s_t fff5 = geom_metric5[0]*metric_scale;
      const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
      const s_t u_less1_0 = sfem_less_first(u_streams[1][0], u_streams[0][0]);
      const s_t u_less2_0 = sfem_less_first(u_streams[2][0], u_streams[0][0]);
      const s_t u_less3_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
      const s_t u_less4_0 = sfem_less_first(u_streams[4][0], u_streams[0][0]);
      const s_t u_less5_0 = sfem_less_first(u_streams[5][0], u_streams[0][0]);
      const s_t u_less6_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
      const s_t u_less7_0 = sfem_less_first(u_streams[7][0], u_streams[0][0]);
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
      const s_t ru_t0 = s_t(9)*u_dss_0;
      const s_t ru_t1 = s_t(9)*u_sds_0;
      const s_t ru_t2 = s_t(9)*u_ssd_0;
      const s_t ru_t3 = s_t(3)*u_sdd_0;
      const s_t ru_t4 = s_t(3)*fff4;
      const s_t ru_t5 = fff0 + fff3;
      const s_t ru_t6 = s_t(3)*u_dds_0;
      const s_t ru_t7 = s_t(3)*u_dsd_0;
      const s_t ru_dss_0 = fff0*ru_t0 + fff1*ru_t1 + fff2*ru_t2;
      const s_t ru_sds_0 = fff1*ru_t0 + fff3*ru_t1 + fff4*ru_t2;
      const s_t ru_ssd_0 = fff2*ru_t0 + fff4*ru_t1 + fff5*ru_t2;
      const s_t ru_dds_0 = fff2*ru_t3 + ru_t4*u_dsd_0 + ru_t5*ru_t6;
      const s_t ru_dsd_0 = fff1*ru_t3 + ru_t4*u_dds_0 + ru_t7*(fff0 + fff5);
      const s_t ru_sdd_0 = fff1*ru_t7 + fff2*ru_t6 + ru_t3*(fff3 + fff5);
      const s_t ru_ddd_0 = u_ddd_0*(fff5 + ru_t5);
      value[0] += ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0;
    }
    return;
  }
  {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
    const s_t u_less1_0 = sfem_less_first(u_streams[1][0], u_streams[0][0]);
    const s_t u_less2_0 = sfem_less_first(u_streams[2][0], u_streams[0][0]);
    const s_t u_less3_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
    const s_t u_less4_0 = sfem_less_first(u_streams[4][0], u_streams[0][0]);
    const s_t u_less5_0 = sfem_less_first(u_streams[5][0], u_streams[0][0]);
    const s_t u_less6_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
    const s_t u_less7_0 = sfem_less_first(u_streams[7][0], u_streams[0][0]);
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
    const s_t h_less0_0 = sfem_less_first(h_streams[0][0], h_streams[0][0]);
    const s_t h_less1_0 = sfem_less_first(h_streams[1][0], h_streams[0][0]);
    const s_t h_less2_0 = sfem_less_first(h_streams[2][0], h_streams[0][0]);
    const s_t h_less3_0 = sfem_less_first(h_streams[3][0], h_streams[0][0]);
    const s_t h_less4_0 = sfem_less_first(h_streams[4][0], h_streams[0][0]);
    const s_t h_less5_0 = sfem_less_first(h_streams[5][0], h_streams[0][0]);
    const s_t h_less6_0 = sfem_less_first(h_streams[6][0], h_streams[0][0]);
    const s_t h_less7_0 = sfem_less_first(h_streams[7][0], h_streams[0][0]);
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
    const s_t ru_t0 = s_t(9)*u_dss_0;
    const s_t ru_t1 = s_t(9)*u_sds_0;
    const s_t ru_t2 = s_t(9)*u_ssd_0;
    const s_t ru_t3 = s_t(3)*u_sdd_0;
    const s_t ru_t4 = s_t(3)*fff4;
    const s_t ru_t5 = fff0 + fff3;
    const s_t ru_t6 = s_t(3)*u_dds_0;
    const s_t ru_t7 = s_t(3)*u_dsd_0;
    const s_t ru_dss_0 = fff0*ru_t0 + fff1*ru_t1 + fff2*ru_t2;
    const s_t ru_sds_0 = fff1*ru_t0 + fff3*ru_t1 + fff4*ru_t2;
    const s_t ru_ssd_0 = fff2*ru_t0 + fff4*ru_t1 + fff5*ru_t2;
    const s_t ru_dds_0 = fff2*ru_t3 + ru_t4*u_dsd_0 + ru_t5*ru_t6;
    const s_t ru_dsd_0 = fff1*ru_t3 + ru_t4*u_dds_0 + ru_t7*(fff0 + fff5);
    const s_t ru_sdd_0 = fff1*ru_t7 + fff2*ru_t6 + ru_t3*(fff3 + fff5);
    const s_t ru_ddd_0 = u_ddd_0*(fff5 + ru_t5);
    const s_t rh_t0 = s_t(9)*h_dss_0;
    const s_t rh_t1 = s_t(9)*h_sds_0;
    const s_t rh_t2 = s_t(9)*h_ssd_0;
    const s_t rh_t3 = s_t(3)*h_sdd_0;
    const s_t rh_t4 = s_t(3)*fff4;
    const s_t rh_t5 = fff0 + fff3;
    const s_t rh_t6 = s_t(3)*h_dds_0;
    const s_t rh_t7 = s_t(3)*h_dsd_0;
    const s_t rh_dss_0 = fff0*rh_t0 + fff1*rh_t1 + fff2*rh_t2;
    const s_t rh_sds_0 = fff1*rh_t0 + fff3*rh_t1 + fff4*rh_t2;
    const s_t rh_ssd_0 = fff2*rh_t0 + fff4*rh_t1 + fff5*rh_t2;
    const s_t rh_dds_0 = fff2*rh_t3 + h_dsd_0*rh_t4 + rh_t5*rh_t6;
    const s_t rh_dsd_0 = fff1*rh_t3 + h_dds_0*rh_t4 + rh_t7*(fff0 + fff5);
    const s_t rh_sdd_0 = fff1*rh_t7 + fff2*rh_t6 + rh_t3*(fff3 + fff5);
    const s_t rh_ddd_0 = h_ddd_0*(fff5 + rh_t5);
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0;
    value[1 * value_stride + 0] += h_ddd_0*ru_ddd_0 + h_dds_0*ru_dds_0 + h_dsd_0*ru_dsd_0 + h_dss_0*ru_dss_0 + h_sdd_0*ru_sdd_0 + h_sds_0*ru_sds_0 + h_ssd_0*ru_ssd_0;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_ddd_0*rh_ddd_0 + ((s_t(1) / s_t(2)))*h_dds_0*rh_dds_0 + ((s_t(1) / s_t(2)))*h_dsd_0*rh_dsd_0 + ((s_t(1) / s_t(2)))*h_dss_0*rh_dss_0 + ((s_t(1) / s_t(2)))*h_sdd_0*rh_sdd_0 + ((s_t(1) / s_t(2)))*h_sds_0*rh_sds_0 + ((s_t(1) / s_t(2)))*h_ssd_0*rh_ssd_0;
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_gradient_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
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
      s_t gu[3];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
    const s_t material0 = gu[0]*kappa;
    const s_t material1 = gu[1]*kappa;
    const s_t material2 = gu[2]*kappa;
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_hex8_affine_gradient_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NS == 8, "NS does not match the element");
  {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][0], u_streams[0][0]);
    const s_t u_less1_0 = sfem_less_first(u_streams[1][0], u_streams[0][0]);
    const s_t u_less2_0 = sfem_less_first(u_streams[2][0], u_streams[0][0]);
    const s_t u_less3_0 = sfem_less_first(u_streams[3][0], u_streams[0][0]);
    const s_t u_less4_0 = sfem_less_first(u_streams[4][0], u_streams[0][0]);
    const s_t u_less5_0 = sfem_less_first(u_streams[5][0], u_streams[0][0]);
    const s_t u_less6_0 = sfem_less_first(u_streams[6][0], u_streams[0][0]);
    const s_t u_less7_0 = sfem_less_first(u_streams[7][0], u_streams[0][0]);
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
    const s_t r_t0 = s_t(9)*u_dss_0;
    const s_t r_t1 = s_t(9)*u_sds_0;
    const s_t r_t2 = s_t(9)*u_ssd_0;
    const s_t r_t3 = s_t(3)*u_sdd_0;
    const s_t r_t4 = s_t(3)*fff4;
    const s_t r_t5 = fff0 + fff3;
    const s_t r_t6 = s_t(3)*u_dds_0;
    const s_t r_t7 = s_t(3)*u_dsd_0;
    const s_t r_dss_0 = fff0*r_t0 + fff1*r_t1 + fff2*r_t2;
    const s_t r_sds_0 = fff1*r_t0 + fff3*r_t1 + fff4*r_t2;
    const s_t r_ssd_0 = fff2*r_t0 + fff4*r_t1 + fff5*r_t2;
    const s_t r_dds_0 = fff2*r_t3 + r_t4*u_dsd_0 + r_t5*r_t6;
    const s_t r_dsd_0 = fff1*r_t3 + r_t4*u_dds_0 + r_t7*(fff0 + fff5);
    const s_t r_sdd_0 = fff1*r_t7 + fff2*r_t6 + r_t3*(fff3 + fff5);
    const s_t r_ddd_0 = u_ddd_0*(fff5 + r_t5);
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
    out_streams[0][0] += -r_d0_0 + r_s0_0;
    out_streams[1][0] += r_d0_0 + r_s0_0;
    out_streams[2][0] += -r_d1_0 + r_s1_0;
    out_streams[3][0] += r_d1_0 + r_s1_0;
    out_streams[4][0] += -r_d2_0 + r_s2_0;
    out_streams[5][0] += r_d2_0 + r_s2_0;
    out_streams[6][0] += -r_d3_0 + r_s3_0;
    out_streams[7][0] += r_d3_0 + r_s3_0;
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_apply_block(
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
        const s_t *const RSTR h_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t grad_h_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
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
      s_t trial_grad[3];
      const s_t idet = s_t(1) / det_value0;
      trial_grad[0] = (grad_h_ref0[0] * adj_value0 + grad_h_ref1[0] * adj_value3 + grad_h_ref2[0] * adj_value6) * idet;
      trial_grad[1] = (grad_h_ref0[0] * adj_value1 + grad_h_ref1[0] * adj_value4 + grad_h_ref2[0] * adj_value7) * idet;
      trial_grad[2] = (grad_h_ref0[0] * adj_value2 + grad_h_ref1[0] * adj_value5 + grad_h_ref2[0] * adj_value8) * idet;
    const s_t material0 = kappa*trial_grad[0];
    const s_t material1 = kappa*trial_grad[1];
    const s_t material2 = kappa*trial_grad[2];
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 1>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
}

#if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
// laplace_d3_tensor_product_apply_point: the apply at one point, the apply block's point section; the device's apply on the
// FP64 matrix units reads it (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
struct laplace_d3_tensor_product_apply_point {
  static constexpr int n_parameters = 1;
  static constexpr bool reads_current = false;

  template <typename s_t>
  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,
                                               const s_t *const RSTR grad_h_ref,
                                               const s_t *const RSTR,
                                               const s_t *const RSTR adj,
                                               const s_t det,
                                               const s_t qw,
                                               s_t *const RSTR loperand) {
    const s_t kappa = parameters[0];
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
    s_t trial_grad[3];
    trial_grad[0] = (grad_h_ref[0] * adj_value0 + grad_h_ref[1] * adj_value3 + grad_h_ref[2] * adj_value6) * idet;
    trial_grad[1] = (grad_h_ref[0] * adj_value1 + grad_h_ref[1] * adj_value4 + grad_h_ref[2] * adj_value7) * idet;
    trial_grad[2] = (grad_h_ref[0] * adj_value2 + grad_h_ref[1] * adj_value5 + grad_h_ref[2] * adj_value8) * idet;
    const s_t material0 = kappa*trial_grad[0];
    const s_t material1 = kappa*trial_grad[1];
    const s_t material2 = kappa*trial_grad[2];
    loperand[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    loperand[1] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    loperand[2] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
  }
};
#endif

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_tensor_product_hex8_affine_apply_block(
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        const s_t *const RSTR h_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NS == 8, "NS does not match the element");
  {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t h_less0_0 = sfem_less_first(h_streams[0][0], h_streams[0][0]);
    const s_t h_less1_0 = sfem_less_first(h_streams[1][0], h_streams[0][0]);
    const s_t h_less2_0 = sfem_less_first(h_streams[2][0], h_streams[0][0]);
    const s_t h_less3_0 = sfem_less_first(h_streams[3][0], h_streams[0][0]);
    const s_t h_less4_0 = sfem_less_first(h_streams[4][0], h_streams[0][0]);
    const s_t h_less5_0 = sfem_less_first(h_streams[5][0], h_streams[0][0]);
    const s_t h_less6_0 = sfem_less_first(h_streams[6][0], h_streams[0][0]);
    const s_t h_less7_0 = sfem_less_first(h_streams[7][0], h_streams[0][0]);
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
    const s_t r_t0 = s_t(9)*h_dss_0;
    const s_t r_t1 = s_t(9)*h_sds_0;
    const s_t r_t2 = s_t(9)*h_ssd_0;
    const s_t r_t3 = s_t(3)*h_sdd_0;
    const s_t r_t4 = s_t(3)*fff4;
    const s_t r_t5 = fff0 + fff3;
    const s_t r_t6 = s_t(3)*h_dds_0;
    const s_t r_t7 = s_t(3)*h_dsd_0;
    const s_t r_dss_0 = fff0*r_t0 + fff1*r_t1 + fff2*r_t2;
    const s_t r_sds_0 = fff1*r_t0 + fff3*r_t1 + fff4*r_t2;
    const s_t r_ssd_0 = fff2*r_t0 + fff4*r_t1 + fff5*r_t2;
    const s_t r_dds_0 = fff2*r_t3 + h_dsd_0*r_t4 + r_t5*r_t6;
    const s_t r_dsd_0 = fff1*r_t3 + h_dds_0*r_t4 + r_t7*(fff0 + fff5);
    const s_t r_sdd_0 = fff1*r_t7 + fff2*r_t6 + r_t3*(fff3 + fff5);
    const s_t r_ddd_0 = h_ddd_0*(fff5 + r_t5);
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
    out_streams[0][0] += -r_d0_0 + r_s0_0;
    out_streams[1][0] += r_d0_0 + r_s0_0;
    out_streams[2][0] += -r_d1_0 + r_s1_0;
    out_streams[3][0] += r_d1_0 + r_s1_0;
    out_streams[4][0] += -r_d2_0 + r_s2_0;
    out_streams[5][0] += r_d2_0 + r_s2_0;
    out_streams[6][0] += -r_d3_0 + r_s3_0;
    out_streams[7][0] += r_d3_0 + r_s3_0;
  }
}

} // namespace codegen
} // namespace sfem

#endif
