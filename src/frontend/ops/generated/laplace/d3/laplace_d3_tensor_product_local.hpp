#ifndef LAPLACE_D3_TENSOR_PRODUCT_LOCAL_HPP
#define LAPLACE_D3_TENSOR_PRODUCT_LOCAL_HPP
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

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_objective_at_state_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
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
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t adj_lane4 = adj_q4[lane];
      const s_t adj_lane5 = adj_q5[lane];
      const s_t adj_lane6 = adj_q6[lane];
      const s_t adj_lane7 = adj_q7[lane];
      const s_t adj_lane8 = adj_q8[lane];
      const s_t det_lane0 = det_q0[lane];
      s_t gu[3];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      gu[2] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu[0]) + pow_2(gu[1]) + pow_2(gu[2])));
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_objective_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        const s_t *const RSTR h_streams[NS * 1],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_tensor_product_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, kappa, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  s_t grad_h_ref_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2) * VS];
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
    s_t gu_base_v[3 * VS];
    s_t trial_grad_v[3 * VS];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t adj_lane4 = adj_q4[lane];
      const s_t adj_lane5 = adj_q5[lane];
      const s_t adj_lane6 = adj_q6[lane];
      const s_t adj_lane7 = adj_q7[lane];
      const s_t adj_lane8 = adj_q8[lane];
      const s_t det_lane0 = det_q0[lane];
      const s_t idet = s_t(1) / det_lane0;
      gu_base_v[0 * VS + lane] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      trial_grad_v[0 * VS + lane] = (grad_h_ref0[lane] * adj_lane0 + grad_h_ref1[lane] * adj_lane3 + grad_h_ref2[lane] * adj_lane6) * idet;
      gu_base_v[1 * VS + lane] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      trial_grad_v[1 * VS + lane] = (grad_h_ref0[lane] * adj_lane1 + grad_h_ref1[lane] * adj_lane4 + grad_h_ref2[lane] * adj_lane7) * idet;
      gu_base_v[2 * VS + lane] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
      trial_grad_v[2 * VS + lane] = (grad_h_ref0[lane] * adj_lane2 + grad_h_ref1[lane] * adj_lane5 + grad_h_ref2[lane] * adj_lane8) * idet;
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        const s_t det_lane0 = det_q0[lane];
        s_t gu[3];
        gu[0] = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
        gu[1] = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
        gu[2] = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu[0]) + pow_2(gu[1]) + pow_2(gu[2])));
      }
    }
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_hex8_affine_objective_block(
        const int ne,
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
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 8, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
      const s_t fff0 = geom_metric0[lane]*metric_scale;
      const s_t fff1 = geom_metric1[lane]*metric_scale;
      const s_t fff2 = geom_metric2[lane]*metric_scale;
      const s_t fff3 = geom_metric3[lane]*metric_scale;
      const s_t fff4 = geom_metric4[lane]*metric_scale;
      const s_t fff5 = geom_metric5[lane]*metric_scale;
      const s_t u_less0_0 = sfem_less_first(u_streams[0][lane], u_streams[0][lane]);
      const s_t u_less1_0 = sfem_less_first(u_streams[1][lane], u_streams[0][lane]);
      const s_t u_less2_0 = sfem_less_first(u_streams[2][lane], u_streams[0][lane]);
      const s_t u_less3_0 = sfem_less_first(u_streams[3][lane], u_streams[0][lane]);
      const s_t u_less4_0 = sfem_less_first(u_streams[4][lane], u_streams[0][lane]);
      const s_t u_less5_0 = sfem_less_first(u_streams[5][lane], u_streams[0][lane]);
      const s_t u_less6_0 = sfem_less_first(u_streams[6][lane], u_streams[0][lane]);
      const s_t u_less7_0 = sfem_less_first(u_streams[7][lane], u_streams[0][lane]);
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
      value[lane] += ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0;
    }
    return;
  }
  s_t energy0[VS];
  s_t energy1[VS];
  s_t energy2[VS];
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][lane], u_streams[0][lane]);
    const s_t u_less1_0 = sfem_less_first(u_streams[1][lane], u_streams[0][lane]);
    const s_t u_less2_0 = sfem_less_first(u_streams[2][lane], u_streams[0][lane]);
    const s_t u_less3_0 = sfem_less_first(u_streams[3][lane], u_streams[0][lane]);
    const s_t u_less4_0 = sfem_less_first(u_streams[4][lane], u_streams[0][lane]);
    const s_t u_less5_0 = sfem_less_first(u_streams[5][lane], u_streams[0][lane]);
    const s_t u_less6_0 = sfem_less_first(u_streams[6][lane], u_streams[0][lane]);
    const s_t u_less7_0 = sfem_less_first(u_streams[7][lane], u_streams[0][lane]);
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
    const s_t h_less0_0 = sfem_less_first(h_streams[0][lane], h_streams[0][lane]);
    const s_t h_less1_0 = sfem_less_first(h_streams[1][lane], h_streams[0][lane]);
    const s_t h_less2_0 = sfem_less_first(h_streams[2][lane], h_streams[0][lane]);
    const s_t h_less3_0 = sfem_less_first(h_streams[3][lane], h_streams[0][lane]);
    const s_t h_less4_0 = sfem_less_first(h_streams[4][lane], h_streams[0][lane]);
    const s_t h_less5_0 = sfem_less_first(h_streams[5][lane], h_streams[0][lane]);
    const s_t h_less6_0 = sfem_less_first(h_streams[6][lane], h_streams[0][lane]);
    const s_t h_less7_0 = sfem_less_first(h_streams[7][lane], h_streams[0][lane]);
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
    energy0[lane] = ((s_t(1) / s_t(2)))*ru_ddd_0*u_ddd_0 + ((s_t(1) / s_t(2)))*ru_dds_0*u_dds_0 + ((s_t(1) / s_t(2)))*ru_dsd_0*u_dsd_0 + ((s_t(1) / s_t(2)))*ru_dss_0*u_dss_0 + ((s_t(1) / s_t(2)))*ru_sdd_0*u_sdd_0 + ((s_t(1) / s_t(2)))*ru_sds_0*u_sds_0 + ((s_t(1) / s_t(2)))*ru_ssd_0*u_ssd_0;
    energy1[lane] = h_ddd_0*ru_ddd_0 + h_dds_0*ru_dds_0 + h_dsd_0*ru_dsd_0 + h_dss_0*ru_dss_0 + h_sdd_0*ru_sdd_0 + h_sds_0*ru_sds_0 + h_ssd_0*ru_ssd_0;
    energy2[lane] = ((s_t(1) / s_t(2)))*h_ddd_0*rh_ddd_0 + ((s_t(1) / s_t(2)))*h_dds_0*rh_dds_0 + ((s_t(1) / s_t(2)))*h_dsd_0*rh_dsd_0 + ((s_t(1) / s_t(2)))*h_dss_0*rh_dss_0 + ((s_t(1) / s_t(2)))*h_sdd_0*rh_sdd_0 + ((s_t(1) / s_t(2)))*h_sds_0*rh_sds_0 + ((s_t(1) / s_t(2)))*h_ssd_0*rh_ssd_0;
  }
  for (int step = 0; step < nsteps; ++step) {
    const s_t alpha = steps[step];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      value[step * value_stride + lane] += energy0[lane] + alpha * (energy1[lane] + alpha * energy2[lane]);
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_gradient_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  s_t loperand_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2) * VS];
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
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t adj_lane4 = adj_q4[lane];
      const s_t adj_lane5 = adj_q5[lane];
      const s_t adj_lane6 = adj_q6[lane];
      const s_t adj_lane7 = adj_q7[lane];
      const s_t adj_lane8 = adj_q8[lane];
      const s_t det_lane0 = det_q0[lane];
      s_t gu[3];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      gu[2] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
    const s_t material0 = gu[0]*kappa;
    const s_t material1 = gu[1]*kappa;
    const s_t material2 = gu[2]*kappa;
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_hex8_affine_gradient_block(
        const int ne,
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
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 8, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_less0_0 = sfem_less_first(u_streams[0][lane], u_streams[0][lane]);
    const s_t u_less1_0 = sfem_less_first(u_streams[1][lane], u_streams[0][lane]);
    const s_t u_less2_0 = sfem_less_first(u_streams[2][lane], u_streams[0][lane]);
    const s_t u_less3_0 = sfem_less_first(u_streams[3][lane], u_streams[0][lane]);
    const s_t u_less4_0 = sfem_less_first(u_streams[4][lane], u_streams[0][lane]);
    const s_t u_less5_0 = sfem_less_first(u_streams[5][lane], u_streams[0][lane]);
    const s_t u_less6_0 = sfem_less_first(u_streams[6][lane], u_streams[0][lane]);
    const s_t u_less7_0 = sfem_less_first(u_streams[7][lane], u_streams[0][lane]);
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
    out_streams[0][lane] += -r_d0_0 + r_s0_0;
    out_streams[1][lane] += r_d0_0 + r_s0_0;
    out_streams[2][lane] += -r_d1_0 + r_s1_0;
    out_streams[3][lane] += r_d1_0 + r_s1_0;
    out_streams[4][lane] += -r_d2_0 + r_s2_0;
    out_streams[5][lane] += r_d2_0 + r_s2_0;
    out_streams[6][lane] += -r_d3_0 + r_s3_0;
    out_streams[7][lane] += r_d3_0 + r_s3_0;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_apply_block(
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
        const s_t *const RSTR h_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t grad_h_ref_q[9 * NQ * VS];
  s_t loperand_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2) * VS];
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
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t adj_lane4 = adj_q4[lane];
      const s_t adj_lane5 = adj_q5[lane];
      const s_t adj_lane6 = adj_q6[lane];
      const s_t adj_lane7 = adj_q7[lane];
      const s_t adj_lane8 = adj_q8[lane];
      const s_t det_lane0 = det_q0[lane];
      s_t trial_grad[3];
      const s_t idet = s_t(1) / det_lane0;
      trial_grad[0] = (grad_h_ref0[lane] * adj_lane0 + grad_h_ref1[lane] * adj_lane3 + grad_h_ref2[lane] * adj_lane6) * idet;
      trial_grad[1] = (grad_h_ref0[lane] * adj_lane1 + grad_h_ref1[lane] * adj_lane4 + grad_h_ref2[lane] * adj_lane7) * idet;
      trial_grad[2] = (grad_h_ref0[lane] * adj_lane2 + grad_h_ref1[lane] * adj_lane5 + grad_h_ref2[lane] * adj_lane8) * idet;
    const s_t material0 = kappa*trial_grad[0];
    const s_t material1 = kappa*trial_grad[1];
    const s_t material2 = kappa*trial_grad[2];
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 3, 1>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_tensor_product_hex8_affine_apply_block(
        const int ne,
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
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 8, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(144)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t h_less0_0 = sfem_less_first(h_streams[0][lane], h_streams[0][lane]);
    const s_t h_less1_0 = sfem_less_first(h_streams[1][lane], h_streams[0][lane]);
    const s_t h_less2_0 = sfem_less_first(h_streams[2][lane], h_streams[0][lane]);
    const s_t h_less3_0 = sfem_less_first(h_streams[3][lane], h_streams[0][lane]);
    const s_t h_less4_0 = sfem_less_first(h_streams[4][lane], h_streams[0][lane]);
    const s_t h_less5_0 = sfem_less_first(h_streams[5][lane], h_streams[0][lane]);
    const s_t h_less6_0 = sfem_less_first(h_streams[6][lane], h_streams[0][lane]);
    const s_t h_less7_0 = sfem_less_first(h_streams[7][lane], h_streams[0][lane]);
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
    out_streams[0][lane] += -r_d0_0 + r_s0_0;
    out_streams[1][lane] += r_d0_0 + r_s0_0;
    out_streams[2][lane] += -r_d1_0 + r_s1_0;
    out_streams[3][lane] += r_d1_0 + r_s1_0;
    out_streams[4][lane] += -r_d2_0 + r_s2_0;
    out_streams[5][lane] += r_d2_0 + r_s2_0;
    out_streams[6][lane] += -r_d3_0 + r_s3_0;
    out_streams[7][lane] += r_d3_0 + r_s3_0;
  }
}

} // namespace codegen
} // namespace sfem

#endif
