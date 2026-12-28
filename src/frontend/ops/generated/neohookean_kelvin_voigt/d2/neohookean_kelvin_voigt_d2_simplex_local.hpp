#ifndef NEOHOOKEAN_KELVIN_VOIGT_D2_SIMPLEX_LOCAL_HPP
#define NEOHOOKEAN_KELVIN_VOIGT_D2_SIMPLEX_LOCAL_HPP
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
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_objective_at_state_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t gu_ref3_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape1[lane] * gref0;
          gu_ref3_values[lane] += u_shape1[lane] * gref1;
        }
      }
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane]};
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
    const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
    const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t weak_obj_tmp0 = sfem_log1p(gu0*gu3 + gu0 - gu1*gu2 + gu3);
    const s_t weak_obj_tmp1 = pow_2(gu1);
    const s_t weak_obj_tmp2 = pow_2(gu2);
    const s_t weak_obj_tmp3 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp4 = gu0 + s_t(1);
    const s_t weak_obj_tmp5 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp2*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu3 + s_t(1);
    const s_t weak_obj_tmp7 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp1*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp6);
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp0) - mu*weak_obj_tmp0 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu3) + s_t(2)*gu3 + weak_obj_tmp1 + weak_obj_tmp2) + (eta_s*(pow_2(weak_obj_tmp5) + pow_2(weak_obj_tmp7) + s_t(2)*pow_2(gu1*weak_obj_tmp3*weak_obj_tmp4 + gu2*weak_obj_tmp3*weak_obj_tmp6 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s)*pow_2(weak_obj_tmp5 + weak_obj_tmp7))/kv_shift);
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_objective_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    neohookean_kelvin_voigt_d2_simplex_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, det0, grad_ref_x, grad_ref_y, q_weight, eta_b, eta_s, kv_shift, lmbda, mu, kv_rate_offset, qp_stride, u_streams, value);
    return;
  }
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
      s_t gu_ref0_values[VS];
      s_t grad_h_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t grad_h_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t grad_h_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t grad_h_ref3_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        grad_h_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        grad_h_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        grad_h_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
        grad_h_ref3_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        const s_t *const RSTR h_shape0 = h_streams[2 * shape];
        const s_t *const RSTR h_shape1 = h_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape1[lane] * gref0;
          grad_h_ref2_values[lane] += h_shape1[lane] * gref0;
          gu_ref3_values[lane] += u_shape1[lane] * gref1;
          grad_h_ref3_values[lane] += h_shape1[lane] * gref1;
        }
      }
      s_t gu_base_v[4 * VS];
      s_t trial_grad_v[4 * VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t grad_h_ref0 = grad_h_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t grad_h_ref1 = grad_h_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t grad_h_ref2 = grad_h_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t grad_h_ref3 = grad_h_ref3_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
    trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane2) * idet;
    gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
    trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane3) * idet;
    gu_base_v[2 * VS + lane] = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
    trial_grad_v[2 * VS + lane] = (grad_h_ref2 * adj_lane0 + grad_h_ref3 * adj_lane2) * idet;
    gu_base_v[3 * VS + lane] = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    trial_grad_v[3 * VS + lane] = (grad_h_ref2 * adj_lane1 + grad_h_ref3 * adj_lane3) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t goff = q * geometry_stride + lane;
          const s_t det_lane0 = det0[goff];
          const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane]};
          const s_t gu0 = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
          const s_t gu1 = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
          const s_t gu2 = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
          const s_t gu3 = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
    const s_t weak_obj_tmp0 = sfem_log1p(gu0*gu3 + gu0 - gu1*gu2 + gu3);
    const s_t weak_obj_tmp1 = pow_2(gu1);
    const s_t weak_obj_tmp2 = pow_2(gu2);
    const s_t weak_obj_tmp3 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp4 = gu0 + s_t(1);
    const s_t weak_obj_tmp5 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp2*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu3 + s_t(1);
    const s_t weak_obj_tmp7 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp1*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp6);
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp0) - mu*weak_obj_tmp0 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu3) + s_t(2)*gu3 + weak_obj_tmp1 + weak_obj_tmp2) + (eta_s*(pow_2(weak_obj_tmp5) + pow_2(weak_obj_tmp7) + s_t(2)*pow_2(gu1*weak_obj_tmp3*weak_obj_tmp4 + gu2*weak_obj_tmp3*weak_obj_tmp6 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s)*pow_2(weak_obj_tmp5 + weak_obj_tmp7))/kv_shift);
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_tri3_objective_at_state_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR value
) {
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(2));
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset;
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * qp_stride + lane], kv_rate_offset_q[2 * qp_stride + lane]};
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t weak_obj_tmp0 = sfem_log1p(gu0*gu3 + gu0 - gu1*gu2 + gu3);
    const s_t weak_obj_tmp1 = pow_2(gu1);
    const s_t weak_obj_tmp2 = pow_2(gu2);
    const s_t weak_obj_tmp3 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp4 = gu0 + s_t(1);
    const s_t weak_obj_tmp5 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp2*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu3 + s_t(1);
    const s_t weak_obj_tmp7 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp1*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp6);
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp0) - mu*weak_obj_tmp0 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu3) + s_t(2)*gu3 + weak_obj_tmp1 + weak_obj_tmp2) + (eta_s*(pow_2(weak_obj_tmp5) + pow_2(weak_obj_tmp7) + s_t(2)*pow_2(gu1*weak_obj_tmp3*weak_obj_tmp4 + gu2*weak_obj_tmp3*weak_obj_tmp6 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s)*pow_2(weak_obj_tmp5 + weak_obj_tmp7))/kv_shift);
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_tri3_objective_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    neohookean_kelvin_voigt_d2_simplex_tri3_objective_at_state_block<s_t, NS, VS>(ne, adj0, adj1, adj2, adj3, det0, eta_b, eta_s, kv_shift, lmbda, mu, kv_rate_offset, qp_stride, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(2));
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset;
      s_t gu_base_v[4 * VS];
      s_t trial_grad_v[4 * VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t grad_h_ref2 = -(h_streams[1][lane]) + h_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
      const s_t grad_h_ref3 = -(h_streams[1][lane]) + h_streams[5][lane];
      const s_t idet = s_t(1) / det_lane0;
      gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane2) * idet;
      gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane3) * idet;
      gu_base_v[2 * VS + lane] = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      trial_grad_v[2 * VS + lane] = (grad_h_ref2 * adj_lane0 + grad_h_ref3 * adj_lane2) * idet;
      gu_base_v[3 * VS + lane] = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      trial_grad_v[3 * VS + lane] = (grad_h_ref2 * adj_lane1 + grad_h_ref3 * adj_lane3) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t goff = lane;
          const s_t det_lane0 = det0[goff];
          const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * qp_stride + lane], kv_rate_offset_q[2 * qp_stride + lane]};
          const s_t gu0 = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
          const s_t gu1 = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
          const s_t gu2 = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
          const s_t gu3 = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
    const s_t weak_obj_tmp0 = sfem_log1p(gu0*gu3 + gu0 - gu1*gu2 + gu3);
    const s_t weak_obj_tmp1 = pow_2(gu1);
    const s_t weak_obj_tmp2 = pow_2(gu2);
    const s_t weak_obj_tmp3 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp4 = gu0 + s_t(1);
    const s_t weak_obj_tmp5 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp2*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu3 + s_t(1);
    const s_t weak_obj_tmp7 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp1*weak_obj_tmp3 + weak_obj_tmp3*pow_2(weak_obj_tmp6);
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp0) - mu*weak_obj_tmp0 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu3) + s_t(2)*gu3 + weak_obj_tmp1 + weak_obj_tmp2) + (eta_s*(pow_2(weak_obj_tmp5) + pow_2(weak_obj_tmp7) + s_t(2)*pow_2(gu1*weak_obj_tmp3*weak_obj_tmp4 + gu2*weak_obj_tmp3*weak_obj_tmp6 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s)*pow_2(weak_obj_tmp5 + weak_obj_tmp7))/kv_shift);
        }
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_gradient_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      s_t loperand3_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape1[lane] * gref0;
          gu_ref3_values[lane] += u_shape1[lane] * gref1;
        }
      }
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane]};
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
    const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
    const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = mu*(gu0 - gu3);
    const s_t weak_mat_tmp1 = gu0 + s_t(1);
    const s_t weak_mat_tmp2 = gu3 + s_t(1);
    const s_t weak_mat_tmp3 = eta_s*(kv_rate_offset_qp[2] + kv_shift*(gu1*weak_mat_tmp1 + gu2*weak_mat_tmp2));
    const s_t weak_mat_tmp4 = gu1*gu2;
    const s_t weak_mat_tmp5 = pow_m1(weak_mat_tmp1*weak_mat_tmp2 - weak_mat_tmp4);
    const s_t weak_mat_tmp6 = gu0*weak_mat_tmp2 + gu3 - weak_mat_tmp4;
    const s_t weak_mat_tmp7 = lmbda*sfem_log1p(weak_mat_tmp6) + mu*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = weak_mat_tmp5*weak_mat_tmp7;
    const s_t weak_mat_tmp9 = kv_rate_offset_qp[0] + kv_shift*(pow_2(gu2) + pow_2(weak_mat_tmp1));
    const s_t weak_mat_tmp10 = kv_rate_offset_qp[1] + kv_shift*(pow_2(gu1) + pow_2(weak_mat_tmp2));
    const s_t weak_mat_tmp11 = ((s_t(1) / s_t(2)))*(eta_b - eta_s)*(weak_mat_tmp10 + weak_mat_tmp9);
    const s_t weak_mat_tmp12 = eta_s*weak_mat_tmp9 + weak_mat_tmp11;
    const s_t weak_mat_tmp13 = -mu + weak_mat_tmp5*weak_mat_tmp7;
    const s_t weak_mat_tmp14 = eta_s*weak_mat_tmp10 + weak_mat_tmp11;
    const s_t material0 = gu1*weak_mat_tmp3 + weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp12 + weak_mat_tmp2*weak_mat_tmp8;
    const s_t material1 = gu1*(mu + weak_mat_tmp14) - gu2*weak_mat_tmp13 + weak_mat_tmp1*weak_mat_tmp3;
    const s_t material2 = -gu1*weak_mat_tmp13 + gu2*(mu + weak_mat_tmp12) + weak_mat_tmp2*weak_mat_tmp3;
    const s_t material3 = gu2*weak_mat_tmp3 - weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp8 + weak_mat_tmp14*weak_mat_tmp2;
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1);
      loperand1_values[lane] = qw * (material0 * adj_lane2 + material1 * adj_lane3);
      loperand2_values[lane] = qw * (material2 * adj_lane0 + material3 * adj_lane1);
      loperand3_values[lane] = qw * (material2 * adj_lane2 + material3 * adj_lane3);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[2 * shape];
        s_t *const RSTR out_shape1 = out_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1;
          out_shape1[lane] += loperand2_values[lane] * tref0 + loperand3_values[lane] * tref1;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_tri3_gradient_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(2));
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset;
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * qp_stride + lane], kv_rate_offset_q[2 * qp_stride + lane]};
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = mu*(gu0 - gu3);
    const s_t weak_mat_tmp1 = gu0 + s_t(1);
    const s_t weak_mat_tmp2 = gu3 + s_t(1);
    const s_t weak_mat_tmp3 = eta_s*(kv_rate_offset_qp[2] + kv_shift*(gu1*weak_mat_tmp1 + gu2*weak_mat_tmp2));
    const s_t weak_mat_tmp4 = gu1*gu2;
    const s_t weak_mat_tmp5 = pow_m1(weak_mat_tmp1*weak_mat_tmp2 - weak_mat_tmp4);
    const s_t weak_mat_tmp6 = gu0*weak_mat_tmp2 + gu3 - weak_mat_tmp4;
    const s_t weak_mat_tmp7 = lmbda*sfem_log1p(weak_mat_tmp6) + mu*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = weak_mat_tmp5*weak_mat_tmp7;
    const s_t weak_mat_tmp9 = kv_rate_offset_qp[0] + kv_shift*(pow_2(gu2) + pow_2(weak_mat_tmp1));
    const s_t weak_mat_tmp10 = kv_rate_offset_qp[1] + kv_shift*(pow_2(gu1) + pow_2(weak_mat_tmp2));
    const s_t weak_mat_tmp11 = ((s_t(1) / s_t(2)))*(eta_b - eta_s)*(weak_mat_tmp10 + weak_mat_tmp9);
    const s_t weak_mat_tmp12 = eta_s*weak_mat_tmp9 + weak_mat_tmp11;
    const s_t weak_mat_tmp13 = -mu + weak_mat_tmp5*weak_mat_tmp7;
    const s_t weak_mat_tmp14 = eta_s*weak_mat_tmp10 + weak_mat_tmp11;
    const s_t material0 = gu1*weak_mat_tmp3 + weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp12 + weak_mat_tmp2*weak_mat_tmp8;
    const s_t material1 = gu1*(mu + weak_mat_tmp14) - gu2*weak_mat_tmp13 + weak_mat_tmp1*weak_mat_tmp3;
    const s_t material2 = -gu1*weak_mat_tmp13 + gu2*(mu + weak_mat_tmp12) + weak_mat_tmp2*weak_mat_tmp3;
    const s_t material3 = gu2*weak_mat_tmp3 - weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp8 + weak_mat_tmp14*weak_mat_tmp2;
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1);
    const s_t loperand1 = qw * (material0 * adj_lane2 + material1 * adj_lane3);
    const s_t loperand2 = qw * (material2 * adj_lane0 + material3 * adj_lane1);
    const s_t loperand3 = qw * (material2 * adj_lane2 + material3 * adj_lane3);
      out_streams[0][lane] += -(loperand0) - loperand1;
      out_streams[1][lane] += -(loperand2) - loperand3;
      out_streams[2][lane] += loperand0;
      out_streams[3][lane] += loperand2;
      out_streams[4][lane] += loperand1;
      out_streams[5][lane] += loperand3;
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_apply_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
      s_t gu_ref0_values[VS];
      s_t grad_h_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t grad_h_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t grad_h_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t grad_h_ref3_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      s_t loperand3_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        grad_h_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        grad_h_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        grad_h_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
        grad_h_ref3_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        const s_t *const RSTR h_shape0 = h_streams[2 * shape];
        const s_t *const RSTR h_shape1 = h_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape1[lane] * gref0;
          grad_h_ref2_values[lane] += h_shape1[lane] * gref0;
          gu_ref3_values[lane] += u_shape1[lane] * gref1;
          grad_h_ref3_values[lane] += h_shape1[lane] * gref1;
        }
      }
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane]};
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t grad_h_ref0 = grad_h_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t grad_h_ref1 = grad_h_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t grad_h_ref2 = grad_h_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t grad_h_ref3 = grad_h_ref3_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
    const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane2) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane3) * idet;
    const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
    const s_t trial_grad2 = (grad_h_ref2 * adj_lane0 + grad_h_ref3 * adj_lane2) * idet;
    const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t trial_grad3 = (grad_h_ref2 * adj_lane1 + grad_h_ref3 * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = gu1*gu2;
    const s_t weak_mat_tmp1 = gu0 + s_t(1);
    const s_t weak_mat_tmp2 = gu3 + s_t(1);
    const s_t weak_mat_tmp3 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp4 = pow_m2(weak_mat_tmp3);
    const s_t weak_mat_tmp5 = lmbda*weak_mat_tmp4;
    const s_t weak_mat_tmp6 = gu1*weak_mat_tmp2;
    const s_t weak_mat_tmp7 = mu*weak_mat_tmp4;
    const s_t weak_mat_tmp8 = sfem_log1p(gu0*gu3 + gu0 + gu3 - weak_mat_tmp0);
    const s_t weak_mat_tmp9 = lmbda*weak_mat_tmp8;
    const s_t weak_mat_tmp10 = weak_mat_tmp4*weak_mat_tmp9;
    const s_t weak_mat_tmp11 = pow_m1(kv_shift);
    const s_t weak_mat_tmp12 = ((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s;
    const s_t weak_mat_tmp13 = pow_2(kv_shift);
    const s_t weak_mat_tmp14 = gu2*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = weak_mat_tmp1*weak_mat_tmp14;
    const s_t weak_mat_tmp16 = s_t(2)*weak_mat_tmp15;
    const s_t weak_mat_tmp17 = gu1*weak_mat_tmp13;
    const s_t weak_mat_tmp18 = weak_mat_tmp17*weak_mat_tmp2;
    const s_t weak_mat_tmp19 = weak_mat_tmp10*weak_mat_tmp6 + weak_mat_tmp11*(eta_s*(weak_mat_tmp16 + weak_mat_tmp18) + weak_mat_tmp12*weak_mat_tmp16) - weak_mat_tmp5*weak_mat_tmp6 - weak_mat_tmp6*weak_mat_tmp7;
    const s_t weak_mat_tmp20 = gu2*weak_mat_tmp2;
    const s_t weak_mat_tmp21 = weak_mat_tmp20*weak_mat_tmp4;
    const s_t weak_mat_tmp22 = weak_mat_tmp1*weak_mat_tmp17;
    const s_t weak_mat_tmp23 = s_t(2)*weak_mat_tmp12;
    const s_t weak_mat_tmp24 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_mat_tmp25 = gu1*weak_mat_tmp1;
    const s_t weak_mat_tmp26 = s_t(2)*kv_shift;
    const s_t weak_mat_tmp27 = weak_mat_tmp26*(((s_t(1) / s_t(2)))*kv_rate_offset_qp[2] + weak_mat_tmp20*weak_mat_tmp24 + weak_mat_tmp24*weak_mat_tmp25);
    const s_t weak_mat_tmp28 = -lmbda*weak_mat_tmp21 - mu*weak_mat_tmp21 + weak_mat_tmp11*(eta_s*(weak_mat_tmp22 + weak_mat_tmp27) + weak_mat_tmp22*weak_mat_tmp23) + weak_mat_tmp21*weak_mat_tmp9;
    const s_t weak_mat_tmp29 = pow_m1(weak_mat_tmp3);
    const s_t weak_mat_tmp30 = mu*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp32 = weak_mat_tmp29*weak_mat_tmp9;
    const s_t weak_mat_tmp33 = eta_s*weak_mat_tmp13;
    const s_t weak_mat_tmp34 = weak_mat_tmp13*weak_mat_tmp23;
    const s_t weak_mat_tmp35 = -weak_mat_tmp10*weak_mat_tmp31 + weak_mat_tmp11*(weak_mat_tmp0*weak_mat_tmp33 + weak_mat_tmp31*weak_mat_tmp34) - weak_mat_tmp30 + weak_mat_tmp31*weak_mat_tmp5 + weak_mat_tmp31*weak_mat_tmp7 + weak_mat_tmp32;
    const s_t weak_mat_tmp36 = pow_2(weak_mat_tmp2);
    const s_t weak_mat_tmp37 = weak_mat_tmp36*weak_mat_tmp4;
    const s_t weak_mat_tmp38 = lmbda*weak_mat_tmp37;
    const s_t weak_mat_tmp39 = pow_2(weak_mat_tmp1);
    const s_t weak_mat_tmp40 = weak_mat_tmp13*weak_mat_tmp39;
    const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp40;
    const s_t weak_mat_tmp42 = pow_2(gu1);
    const s_t weak_mat_tmp43 = weak_mat_tmp13*weak_mat_tmp42;
    const s_t weak_mat_tmp44 = pow_2(gu2);
    const s_t weak_mat_tmp45 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_mat_tmp24*weak_mat_tmp39 + weak_mat_tmp24*weak_mat_tmp44;
    const s_t weak_mat_tmp46 = weak_mat_tmp26*weak_mat_tmp45;
    const s_t weak_mat_tmp47 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_mat_tmp24*weak_mat_tmp36 + weak_mat_tmp24*weak_mat_tmp42;
    const s_t weak_mat_tmp48 = weak_mat_tmp12*weak_mat_tmp26*(weak_mat_tmp45 + weak_mat_tmp47);
    const s_t weak_mat_tmp49 = gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp50 = s_t(2)*weak_mat_tmp18;
    const s_t weak_mat_tmp51 = weak_mat_tmp10*weak_mat_tmp49 + weak_mat_tmp11*(eta_s*(weak_mat_tmp15 + weak_mat_tmp50) + weak_mat_tmp12*weak_mat_tmp50) - weak_mat_tmp49*weak_mat_tmp5 - weak_mat_tmp49*weak_mat_tmp7;
    const s_t weak_mat_tmp52 = -weak_mat_tmp0*weak_mat_tmp10 + weak_mat_tmp0*weak_mat_tmp5 + weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp11*(weak_mat_tmp0*weak_mat_tmp34 + weak_mat_tmp31*weak_mat_tmp33) + weak_mat_tmp30 - weak_mat_tmp32;
    const s_t weak_mat_tmp53 = weak_mat_tmp4*weak_mat_tmp44;
    const s_t weak_mat_tmp54 = s_t(2)*weak_mat_tmp43;
    const s_t weak_mat_tmp55 = weak_mat_tmp26*weak_mat_tmp47;
    const s_t weak_mat_tmp56 = weak_mat_tmp14*weak_mat_tmp2;
    const s_t weak_mat_tmp57 = weak_mat_tmp10*weak_mat_tmp25 + weak_mat_tmp11*(eta_s*(weak_mat_tmp27 + weak_mat_tmp56) + weak_mat_tmp23*weak_mat_tmp56) - weak_mat_tmp25*weak_mat_tmp5 - weak_mat_tmp25*weak_mat_tmp7;
    const s_t weak_mat_tmp58 = weak_mat_tmp4*weak_mat_tmp42;
    const s_t weak_mat_tmp59 = weak_mat_tmp13*weak_mat_tmp44;
    const s_t weak_mat_tmp60 = s_t(2)*weak_mat_tmp59;
    const s_t weak_mat_tmp61 = weak_mat_tmp13*weak_mat_tmp36;
    const s_t weak_mat_tmp62 = weak_mat_tmp39*weak_mat_tmp4;
    const s_t weak_mat_tmp63 = s_t(2)*weak_mat_tmp61;
    const s_t material0 = trial_grad0*(mu*weak_mat_tmp37 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp41 + weak_mat_tmp43 + weak_mat_tmp46) + weak_mat_tmp12*weak_mat_tmp41 + weak_mat_tmp48) - weak_mat_tmp38*weak_mat_tmp8 + weak_mat_tmp38) + trial_grad1*weak_mat_tmp28 + trial_grad2*weak_mat_tmp19 + trial_grad3*weak_mat_tmp35;
    const s_t material1 = trial_grad0*weak_mat_tmp28 + trial_grad1*(lmbda*weak_mat_tmp53 + mu*weak_mat_tmp53 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp40 + weak_mat_tmp54 + weak_mat_tmp55) + weak_mat_tmp12*weak_mat_tmp54 + weak_mat_tmp48) - weak_mat_tmp53*weak_mat_tmp9) + trial_grad2*weak_mat_tmp52 + trial_grad3*weak_mat_tmp51;
    const s_t material2 = trial_grad0*weak_mat_tmp19 + trial_grad1*weak_mat_tmp52 + trial_grad2*(lmbda*weak_mat_tmp58 + mu*weak_mat_tmp58 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp46 + weak_mat_tmp60 + weak_mat_tmp61) + weak_mat_tmp12*weak_mat_tmp60 + weak_mat_tmp48) - weak_mat_tmp58*weak_mat_tmp9) + trial_grad3*weak_mat_tmp57;
    const s_t material3 = trial_grad0*weak_mat_tmp35 + trial_grad1*weak_mat_tmp51 + trial_grad2*weak_mat_tmp57 + trial_grad3*(lmbda*weak_mat_tmp62 + mu*weak_mat_tmp62 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp55 + weak_mat_tmp59 + weak_mat_tmp63) + weak_mat_tmp12*weak_mat_tmp63 + weak_mat_tmp48) - weak_mat_tmp62*weak_mat_tmp9);
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1);
      loperand1_values[lane] = qw * (material0 * adj_lane2 + material1 * adj_lane3);
      loperand2_values[lane] = qw * (material2 * adj_lane0 + material3 * adj_lane1);
      loperand3_values[lane] = qw * (material2 * adj_lane2 + material3 * adj_lane3);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[2 * shape];
        s_t *const RSTR out_shape1 = out_streams[2 * shape + 1];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1;
          out_shape1[lane] += loperand2_values[lane] * tref0 + loperand3_values[lane] * tref1;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d2_simplex_tri3_apply_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(2));
      const s_t *const RSTR kv_rate_offset_q = kv_rate_offset;
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t kv_rate_offset_qp[3] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * qp_stride + lane], kv_rate_offset_q[2 * qp_stride + lane]};
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t grad_h_ref2 = -(h_streams[1][lane]) + h_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
      const s_t grad_h_ref3 = -(h_streams[1][lane]) + h_streams[5][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t trial_grad2 = (grad_h_ref2 * adj_lane0 + grad_h_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      const s_t trial_grad3 = (grad_h_ref2 * adj_lane1 + grad_h_ref3 * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = gu1*gu2;
    const s_t weak_mat_tmp1 = gu0 + s_t(1);
    const s_t weak_mat_tmp2 = gu3 + s_t(1);
    const s_t weak_mat_tmp3 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp4 = pow_m2(weak_mat_tmp3);
    const s_t weak_mat_tmp5 = lmbda*weak_mat_tmp4;
    const s_t weak_mat_tmp6 = gu1*weak_mat_tmp2;
    const s_t weak_mat_tmp7 = mu*weak_mat_tmp4;
    const s_t weak_mat_tmp8 = sfem_log1p(gu0*gu3 + gu0 + gu3 - weak_mat_tmp0);
    const s_t weak_mat_tmp9 = lmbda*weak_mat_tmp8;
    const s_t weak_mat_tmp10 = weak_mat_tmp4*weak_mat_tmp9;
    const s_t weak_mat_tmp11 = pow_m1(kv_shift);
    const s_t weak_mat_tmp12 = ((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(2))*eta_s;
    const s_t weak_mat_tmp13 = pow_2(kv_shift);
    const s_t weak_mat_tmp14 = gu2*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = weak_mat_tmp1*weak_mat_tmp14;
    const s_t weak_mat_tmp16 = s_t(2)*weak_mat_tmp15;
    const s_t weak_mat_tmp17 = gu1*weak_mat_tmp13;
    const s_t weak_mat_tmp18 = weak_mat_tmp17*weak_mat_tmp2;
    const s_t weak_mat_tmp19 = weak_mat_tmp10*weak_mat_tmp6 + weak_mat_tmp11*(eta_s*(weak_mat_tmp16 + weak_mat_tmp18) + weak_mat_tmp12*weak_mat_tmp16) - weak_mat_tmp5*weak_mat_tmp6 - weak_mat_tmp6*weak_mat_tmp7;
    const s_t weak_mat_tmp20 = gu2*weak_mat_tmp2;
    const s_t weak_mat_tmp21 = weak_mat_tmp20*weak_mat_tmp4;
    const s_t weak_mat_tmp22 = weak_mat_tmp1*weak_mat_tmp17;
    const s_t weak_mat_tmp23 = s_t(2)*weak_mat_tmp12;
    const s_t weak_mat_tmp24 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_mat_tmp25 = gu1*weak_mat_tmp1;
    const s_t weak_mat_tmp26 = s_t(2)*kv_shift;
    const s_t weak_mat_tmp27 = weak_mat_tmp26*(((s_t(1) / s_t(2)))*kv_rate_offset_qp[2] + weak_mat_tmp20*weak_mat_tmp24 + weak_mat_tmp24*weak_mat_tmp25);
    const s_t weak_mat_tmp28 = -lmbda*weak_mat_tmp21 - mu*weak_mat_tmp21 + weak_mat_tmp11*(eta_s*(weak_mat_tmp22 + weak_mat_tmp27) + weak_mat_tmp22*weak_mat_tmp23) + weak_mat_tmp21*weak_mat_tmp9;
    const s_t weak_mat_tmp29 = pow_m1(weak_mat_tmp3);
    const s_t weak_mat_tmp30 = mu*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp32 = weak_mat_tmp29*weak_mat_tmp9;
    const s_t weak_mat_tmp33 = eta_s*weak_mat_tmp13;
    const s_t weak_mat_tmp34 = weak_mat_tmp13*weak_mat_tmp23;
    const s_t weak_mat_tmp35 = -weak_mat_tmp10*weak_mat_tmp31 + weak_mat_tmp11*(weak_mat_tmp0*weak_mat_tmp33 + weak_mat_tmp31*weak_mat_tmp34) - weak_mat_tmp30 + weak_mat_tmp31*weak_mat_tmp5 + weak_mat_tmp31*weak_mat_tmp7 + weak_mat_tmp32;
    const s_t weak_mat_tmp36 = pow_2(weak_mat_tmp2);
    const s_t weak_mat_tmp37 = weak_mat_tmp36*weak_mat_tmp4;
    const s_t weak_mat_tmp38 = lmbda*weak_mat_tmp37;
    const s_t weak_mat_tmp39 = pow_2(weak_mat_tmp1);
    const s_t weak_mat_tmp40 = weak_mat_tmp13*weak_mat_tmp39;
    const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp40;
    const s_t weak_mat_tmp42 = pow_2(gu1);
    const s_t weak_mat_tmp43 = weak_mat_tmp13*weak_mat_tmp42;
    const s_t weak_mat_tmp44 = pow_2(gu2);
    const s_t weak_mat_tmp45 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_mat_tmp24*weak_mat_tmp39 + weak_mat_tmp24*weak_mat_tmp44;
    const s_t weak_mat_tmp46 = weak_mat_tmp26*weak_mat_tmp45;
    const s_t weak_mat_tmp47 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_mat_tmp24*weak_mat_tmp36 + weak_mat_tmp24*weak_mat_tmp42;
    const s_t weak_mat_tmp48 = weak_mat_tmp12*weak_mat_tmp26*(weak_mat_tmp45 + weak_mat_tmp47);
    const s_t weak_mat_tmp49 = gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp50 = s_t(2)*weak_mat_tmp18;
    const s_t weak_mat_tmp51 = weak_mat_tmp10*weak_mat_tmp49 + weak_mat_tmp11*(eta_s*(weak_mat_tmp15 + weak_mat_tmp50) + weak_mat_tmp12*weak_mat_tmp50) - weak_mat_tmp49*weak_mat_tmp5 - weak_mat_tmp49*weak_mat_tmp7;
    const s_t weak_mat_tmp52 = -weak_mat_tmp0*weak_mat_tmp10 + weak_mat_tmp0*weak_mat_tmp5 + weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp11*(weak_mat_tmp0*weak_mat_tmp34 + weak_mat_tmp31*weak_mat_tmp33) + weak_mat_tmp30 - weak_mat_tmp32;
    const s_t weak_mat_tmp53 = weak_mat_tmp4*weak_mat_tmp44;
    const s_t weak_mat_tmp54 = s_t(2)*weak_mat_tmp43;
    const s_t weak_mat_tmp55 = weak_mat_tmp26*weak_mat_tmp47;
    const s_t weak_mat_tmp56 = weak_mat_tmp14*weak_mat_tmp2;
    const s_t weak_mat_tmp57 = weak_mat_tmp10*weak_mat_tmp25 + weak_mat_tmp11*(eta_s*(weak_mat_tmp27 + weak_mat_tmp56) + weak_mat_tmp23*weak_mat_tmp56) - weak_mat_tmp25*weak_mat_tmp5 - weak_mat_tmp25*weak_mat_tmp7;
    const s_t weak_mat_tmp58 = weak_mat_tmp4*weak_mat_tmp42;
    const s_t weak_mat_tmp59 = weak_mat_tmp13*weak_mat_tmp44;
    const s_t weak_mat_tmp60 = s_t(2)*weak_mat_tmp59;
    const s_t weak_mat_tmp61 = weak_mat_tmp13*weak_mat_tmp36;
    const s_t weak_mat_tmp62 = weak_mat_tmp39*weak_mat_tmp4;
    const s_t weak_mat_tmp63 = s_t(2)*weak_mat_tmp61;
    const s_t material0 = trial_grad0*(mu*weak_mat_tmp37 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp41 + weak_mat_tmp43 + weak_mat_tmp46) + weak_mat_tmp12*weak_mat_tmp41 + weak_mat_tmp48) - weak_mat_tmp38*weak_mat_tmp8 + weak_mat_tmp38) + trial_grad1*weak_mat_tmp28 + trial_grad2*weak_mat_tmp19 + trial_grad3*weak_mat_tmp35;
    const s_t material1 = trial_grad0*weak_mat_tmp28 + trial_grad1*(lmbda*weak_mat_tmp53 + mu*weak_mat_tmp53 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp40 + weak_mat_tmp54 + weak_mat_tmp55) + weak_mat_tmp12*weak_mat_tmp54 + weak_mat_tmp48) - weak_mat_tmp53*weak_mat_tmp9) + trial_grad2*weak_mat_tmp52 + trial_grad3*weak_mat_tmp51;
    const s_t material2 = trial_grad0*weak_mat_tmp19 + trial_grad1*weak_mat_tmp52 + trial_grad2*(lmbda*weak_mat_tmp58 + mu*weak_mat_tmp58 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp46 + weak_mat_tmp60 + weak_mat_tmp61) + weak_mat_tmp12*weak_mat_tmp60 + weak_mat_tmp48) - weak_mat_tmp58*weak_mat_tmp9) + trial_grad3*weak_mat_tmp57;
    const s_t material3 = trial_grad0*weak_mat_tmp35 + trial_grad1*weak_mat_tmp51 + trial_grad2*weak_mat_tmp57 + trial_grad3*(lmbda*weak_mat_tmp62 + mu*weak_mat_tmp62 + mu + weak_mat_tmp11*(eta_s*(weak_mat_tmp55 + weak_mat_tmp59 + weak_mat_tmp63) + weak_mat_tmp12*weak_mat_tmp63 + weak_mat_tmp48) - weak_mat_tmp62*weak_mat_tmp9);
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1);
    const s_t loperand1 = qw * (material0 * adj_lane2 + material1 * adj_lane3);
    const s_t loperand2 = qw * (material2 * adj_lane0 + material3 * adj_lane1);
    const s_t loperand3 = qw * (material2 * adj_lane2 + material3 * adj_lane3);
      out_streams[0][lane] += -(loperand0) - loperand1;
      out_streams[1][lane] += -(loperand2) - loperand3;
      out_streams[2][lane] += loperand0;
      out_streams[3][lane] += loperand2;
      out_streams[4][lane] += loperand1;
      out_streams[5][lane] += loperand3;
      }
    }
}

} // namespace codegen
} // namespace sfem

#endif
