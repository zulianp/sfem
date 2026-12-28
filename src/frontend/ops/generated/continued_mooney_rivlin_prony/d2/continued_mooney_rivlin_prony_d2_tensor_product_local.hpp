#ifndef CONTINUED_MOONEY_RIVLIN_PRONY_D2_TENSOR_PRODUCT_LOCAL_HPP
#define CONTINUED_MOONEY_RIVLIN_PRONY_D2_TENSOR_PRODUCT_LOCAL_HPP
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
static SFEM_INLINE void continued_mooney_rivlin_prony_d2_tensor_product_objective_at_state_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[4 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[2 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(2 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t det_lane0 = det_q0[lane];
      const s_t iso_history_qp[3] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane]};
      s_t gu[4];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane2) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane3) * idet;
      gu[2] = (gu_ref2[lane] * adj_lane0 + gu_ref3[lane] * adj_lane2) * idet;
      gu[3] = (gu_ref2[lane] * adj_lane1 + gu_ref3[lane] * adj_lane3) * idet;
    const s_t weak_obj_tmp0 = pow_2(gu[2]);
    const s_t weak_obj_tmp1 = pow_2(gu[1]);
    const s_t weak_obj_tmp2 = gu[0] + s_t(1);
    const s_t weak_obj_tmp3 = gu[3] + s_t(1);
    const s_t weak_obj_tmp4 = gu[1]*weak_obj_tmp2 + gu[2]*weak_obj_tmp3;
    const s_t weak_obj_tmp5 = gu[1]*gu[2];
    const s_t weak_obj_tmp6 = weak_obj_tmp2*weak_obj_tmp3 - weak_obj_tmp5;
    const s_t weak_obj_tmp7 = weak_obj_tmp1 + pow_2(weak_obj_tmp3);
    const s_t weak_obj_tmp8 = weak_obj_tmp0 + pow_2(weak_obj_tmp2);
    const s_t weak_obj_tmp9 = weak_obj_tmp7 + weak_obj_tmp8;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*K*pow_2(gu[0]*gu[3] + gu[0] + gu[3] - weak_obj_tmp5) + ((s_t(1) / s_t(2)))*iso_history_qp[0]*(pow_2(gu[0]) + s_t(2)*gu[0] + weak_obj_tmp0) + ((s_t(1) / s_t(2)))*iso_history_qp[1]*(pow_2(gu[3]) + s_t(2)*gu[3] + weak_obj_tmp1) + iso_history_qp[2]*weak_obj_tmp4 + iso_relaxation_gamma*(C01*((-pow_2(weak_obj_tmp4) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp7) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp8) + ((s_t(1) / s_t(2)))*pow_2(weak_obj_tmp9) + weak_obj_tmp9)*sfem_continued_power<s_t>(weak_obj_tmp6, (s_t(4) / s_t(3)), Jc, Jmin) + s_t(-3)) + C10*((weak_obj_tmp9 + s_t(1))*sfem_continued_power<s_t>(weak_obj_tmp6, (s_t(2) / s_t(3)), Jc, Jmin) + s_t(-3))));
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void continued_mooney_rivlin_prony_d2_tensor_product_objective_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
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
    continued_mooney_rivlin_prony_d2_tensor_product_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, det0, shape_1d, grad_1d, q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, qp_stride, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[4 * NQ * VS];
  s_t grad_h_ref_q[4 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[2 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[2 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(2 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(2 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    s_t gu_base_v[4 * VS];
    s_t trial_grad_v[4 * VS];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t det_lane0 = det_q0[lane];
      const s_t idet = s_t(1) / det_lane0;
      gu_base_v[0 * VS + lane] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane2) * idet;
      trial_grad_v[0 * VS + lane] = (grad_h_ref0[lane] * adj_lane0 + grad_h_ref1[lane] * adj_lane2) * idet;
      gu_base_v[1 * VS + lane] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane3) * idet;
      trial_grad_v[1 * VS + lane] = (grad_h_ref0[lane] * adj_lane1 + grad_h_ref1[lane] * adj_lane3) * idet;
      gu_base_v[2 * VS + lane] = (gu_ref2[lane] * adj_lane0 + gu_ref3[lane] * adj_lane2) * idet;
      trial_grad_v[2 * VS + lane] = (grad_h_ref2[lane] * adj_lane0 + grad_h_ref3[lane] * adj_lane2) * idet;
      gu_base_v[3 * VS + lane] = (gu_ref2[lane] * adj_lane1 + gu_ref3[lane] * adj_lane3) * idet;
      trial_grad_v[3 * VS + lane] = (grad_h_ref2[lane] * adj_lane1 + grad_h_ref3[lane] * adj_lane3) * idet;
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        const s_t det_lane0 = det_q0[lane];
        const s_t iso_history_qp[3] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane]};
        s_t gu[4];
        gu[0] = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
        gu[1] = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
        gu[2] = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
        gu[3] = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
    const s_t weak_obj_tmp0 = pow_2(gu[2]);
    const s_t weak_obj_tmp1 = pow_2(gu[1]);
    const s_t weak_obj_tmp2 = gu[0] + s_t(1);
    const s_t weak_obj_tmp3 = gu[3] + s_t(1);
    const s_t weak_obj_tmp4 = gu[1]*weak_obj_tmp2 + gu[2]*weak_obj_tmp3;
    const s_t weak_obj_tmp5 = gu[1]*gu[2];
    const s_t weak_obj_tmp6 = weak_obj_tmp2*weak_obj_tmp3 - weak_obj_tmp5;
    const s_t weak_obj_tmp7 = weak_obj_tmp1 + pow_2(weak_obj_tmp3);
    const s_t weak_obj_tmp8 = weak_obj_tmp0 + pow_2(weak_obj_tmp2);
    const s_t weak_obj_tmp9 = weak_obj_tmp7 + weak_obj_tmp8;
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*K*pow_2(gu[0]*gu[3] + gu[0] + gu[3] - weak_obj_tmp5) + ((s_t(1) / s_t(2)))*iso_history_qp[0]*(pow_2(gu[0]) + s_t(2)*gu[0] + weak_obj_tmp0) + ((s_t(1) / s_t(2)))*iso_history_qp[1]*(pow_2(gu[3]) + s_t(2)*gu[3] + weak_obj_tmp1) + iso_history_qp[2]*weak_obj_tmp4 + iso_relaxation_gamma*(C01*((-pow_2(weak_obj_tmp4) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp7) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp8) + ((s_t(1) / s_t(2)))*pow_2(weak_obj_tmp9) + weak_obj_tmp9)*sfem_continued_power<s_t>(weak_obj_tmp6, (s_t(4) / s_t(3)), Jc, Jmin) + s_t(-3)) + C10*((weak_obj_tmp9 + s_t(1))*sfem_continued_power<s_t>(weak_obj_tmp6, (s_t(2) / s_t(3)), Jc, Jmin) + s_t(-3))));
      }
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void continued_mooney_rivlin_prony_d2_tensor_product_gradient_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[4 * NQ * VS];
  s_t loperand_q[4 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[2 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(2 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(2 * (NQ + q) + 1) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(2 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(2 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(2 * (NQ + q)) * VS];
    s_t *const RSTR loperand3 = &loperand_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t det_lane0 = det_q0[lane];
      const s_t iso_history_qp[3] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane]};
      s_t gu[4];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane2) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane3) * idet;
      gu[2] = (gu_ref2[lane] * adj_lane0 + gu_ref3[lane] * adj_lane2) * idet;
      gu[3] = (gu_ref2[lane] * adj_lane1 + gu_ref3[lane] * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = gu[0] + s_t(1);
    const s_t weak_mat_tmp1 = gu[3] + s_t(1);
    const s_t weak_mat_tmp2 = gu[1]*gu[2];
    const s_t weak_mat_tmp3 = K*(gu[0]*gu[3] + gu[0] + gu[3] - weak_mat_tmp2);
    const s_t weak_mat_tmp4 = weak_mat_tmp0*weak_mat_tmp1 - weak_mat_tmp2;
    const s_t weak_mat_tmp5 = sfem_continued_power<s_t>(weak_mat_tmp4, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp6 = s_t(2)*weak_mat_tmp0;
    const s_t weak_mat_tmp7 = pow_2(gu[2]) + pow_2(weak_mat_tmp0);
    const s_t weak_mat_tmp8 = pow_2(gu[1]) + pow_2(weak_mat_tmp1);
    const s_t weak_mat_tmp9 = weak_mat_tmp7 + weak_mat_tmp8;
    const s_t weak_mat_tmp10 = (weak_mat_tmp9 + s_t(1))*sfem_continued_power_d1<s_t>(weak_mat_tmp4, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp11 = sfem_continued_power<s_t>(weak_mat_tmp4, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp12 = gu[1]*weak_mat_tmp0 + gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp13 = s_t(2)*gu[1];
    const s_t weak_mat_tmp14 = (-pow_2(weak_mat_tmp12) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp7) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp8) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp9) + weak_mat_tmp9)*sfem_continued_power_d1<s_t>(weak_mat_tmp4, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp15 = s_t(2)*gu[2];
    const s_t weak_mat_tmp16 = s_t(2)*weak_mat_tmp1;
    const s_t material0 = gu[1]*iso_history_qp[2] + iso_history_qp[0]*weak_mat_tmp0 + iso_relaxation_gamma*(C01*(weak_mat_tmp1*weak_mat_tmp14 + weak_mat_tmp11*(s_t(2)*gu[0] - weak_mat_tmp12*weak_mat_tmp13 - weak_mat_tmp6*weak_mat_tmp7 + weak_mat_tmp6*weak_mat_tmp9 + s_t(2))) + C10*(weak_mat_tmp1*weak_mat_tmp10 + weak_mat_tmp5*weak_mat_tmp6)) + weak_mat_tmp1*weak_mat_tmp3;
    const s_t material1 = gu[1]*iso_history_qp[1] - gu[2]*weak_mat_tmp3 + iso_history_qp[2]*weak_mat_tmp0 + iso_relaxation_gamma*(C01*(-gu[2]*weak_mat_tmp14 + weak_mat_tmp11*(s_t(2)*gu[1]*weak_mat_tmp9 + s_t(2)*gu[1] - weak_mat_tmp12*weak_mat_tmp6 - weak_mat_tmp13*weak_mat_tmp8)) + C10*(-gu[2]*weak_mat_tmp10 + weak_mat_tmp13*weak_mat_tmp5));
    const s_t material2 = -gu[1]*weak_mat_tmp3 + gu[2]*iso_history_qp[0] + iso_history_qp[2]*weak_mat_tmp1 + iso_relaxation_gamma*(C01*(-gu[1]*weak_mat_tmp14 + weak_mat_tmp11*(s_t(2)*gu[2]*weak_mat_tmp9 + s_t(2)*gu[2] - weak_mat_tmp12*weak_mat_tmp16 - weak_mat_tmp15*weak_mat_tmp7)) + C10*(-gu[1]*weak_mat_tmp10 + s_t(2)*gu[2]*weak_mat_tmp5));
    const s_t material3 = gu[2]*iso_history_qp[2] + iso_history_qp[1]*weak_mat_tmp1 + iso_relaxation_gamma*(C01*(weak_mat_tmp0*weak_mat_tmp14 + weak_mat_tmp11*(s_t(2)*gu[3] - weak_mat_tmp12*weak_mat_tmp15 - weak_mat_tmp16*weak_mat_tmp8 + weak_mat_tmp16*weak_mat_tmp9 + s_t(2))) + C10*(weak_mat_tmp0*weak_mat_tmp10 + weak_mat_tmp16*weak_mat_tmp5)) + weak_mat_tmp0*weak_mat_tmp3;
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1);
      loperand1[lane] = qw * (material0 * adj_lane2 + material1 * adj_lane3);
      loperand2[lane] = qw * (material2 * adj_lane0 + material3 * adj_lane1);
      loperand3[lane] = qw * (material2 * adj_lane2 + material3 * adj_lane3);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, &loperand_q[2 * NQ * VS], out_streams, 1);
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void continued_mooney_rivlin_prony_d2_tensor_product_apply_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t *const RSTR q_weight_1d,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[4 * NQ * VS];
  s_t grad_h_ref_q[4 * NQ * VS];
  s_t loperand_q[4 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[2 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[2 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(2 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(2 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(2 * (NQ + q) + 1) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(2 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(2 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(2 * (NQ + q)) * VS];
    s_t *const RSTR loperand3 = &loperand_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t det_lane0 = det_q0[lane];
      const s_t iso_history_qp[3] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane]};
      s_t gu[4];
      s_t trial_grad[4];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane2) * idet;
      trial_grad[0] = (grad_h_ref0[lane] * adj_lane0 + grad_h_ref1[lane] * adj_lane2) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane3) * idet;
      trial_grad[1] = (grad_h_ref0[lane] * adj_lane1 + grad_h_ref1[lane] * adj_lane3) * idet;
      gu[2] = (gu_ref2[lane] * adj_lane0 + gu_ref3[lane] * adj_lane2) * idet;
      trial_grad[2] = (grad_h_ref2[lane] * adj_lane0 + grad_h_ref3[lane] * adj_lane2) * idet;
      gu[3] = (gu_ref2[lane] * adj_lane1 + gu_ref3[lane] * adj_lane3) * idet;
      trial_grad[3] = (grad_h_ref2[lane] * adj_lane1 + grad_h_ref3[lane] * adj_lane3) * idet;
    const s_t weak_mat_tmp0 = gu[3] + s_t(1);
    const s_t weak_mat_tmp1 = pow_2(weak_mat_tmp0);
    const s_t weak_mat_tmp2 = pow_2(gu[1]);
    const s_t weak_mat_tmp3 = weak_mat_tmp1 + weak_mat_tmp2;
    const s_t weak_mat_tmp4 = pow_2(gu[2]);
    const s_t weak_mat_tmp5 = gu[0] + s_t(1);
    const s_t weak_mat_tmp6 = pow_2(weak_mat_tmp5);
    const s_t weak_mat_tmp7 = weak_mat_tmp4 + weak_mat_tmp6;
    const s_t weak_mat_tmp8 = weak_mat_tmp3 + weak_mat_tmp7;
    const s_t weak_mat_tmp9 = weak_mat_tmp8 + s_t(1);
    const s_t weak_mat_tmp10 = gu[1]*gu[2];
    const s_t weak_mat_tmp11 = weak_mat_tmp0*weak_mat_tmp5 - weak_mat_tmp10;
    const s_t weak_mat_tmp12 = sfem_continued_power_d2<s_t>(weak_mat_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp13 = weak_mat_tmp12*weak_mat_tmp9;
    const s_t weak_mat_tmp14 = s_t(2)*sfem_continued_power<s_t>(weak_mat_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp15 = sfem_continued_power_d1<s_t>(weak_mat_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp16 = weak_mat_tmp0*weak_mat_tmp5;
    const s_t weak_mat_tmp17 = weak_mat_tmp14 + s_t(4)*weak_mat_tmp15*weak_mat_tmp16;
    const s_t weak_mat_tmp18 = s_t(2)*weak_mat_tmp1;
    const s_t weak_mat_tmp19 = sfem_continued_power<s_t>(weak_mat_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp20 = gu[1]*weak_mat_tmp5;
    const s_t weak_mat_tmp21 = gu[2]*weak_mat_tmp0;
    const s_t weak_mat_tmp22 = weak_mat_tmp20 + weak_mat_tmp21;
    const s_t weak_mat_tmp23 = s_t(2)*gu[1];
    const s_t weak_mat_tmp24 = s_t(2)*weak_mat_tmp5;
    const s_t weak_mat_tmp25 = s_t(2)*gu[0] - weak_mat_tmp22*weak_mat_tmp23 - weak_mat_tmp24*weak_mat_tmp7 + weak_mat_tmp24*weak_mat_tmp8 + s_t(2);
    const s_t weak_mat_tmp26 = sfem_continued_power_d1<s_t>(weak_mat_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp27 = weak_mat_tmp0*weak_mat_tmp26;
    const s_t weak_mat_tmp28 = -pow_2(weak_mat_tmp22) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp3) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp7) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp8) + weak_mat_tmp8;
    const s_t weak_mat_tmp29 = sfem_continued_power_d2<s_t>(weak_mat_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_mat_tmp30 = weak_mat_tmp28*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = gu[1]*weak_mat_tmp0;
    const s_t weak_mat_tmp32 = s_t(2)*weak_mat_tmp20;
    const s_t weak_mat_tmp33 = weak_mat_tmp15*weak_mat_tmp32;
    const s_t weak_mat_tmp34 = s_t(2)*weak_mat_tmp21;
    const s_t weak_mat_tmp35 = weak_mat_tmp15*weak_mat_tmp34;
    const s_t weak_mat_tmp36 = weak_mat_tmp0*weak_mat_tmp23;
    const s_t weak_mat_tmp37 = weak_mat_tmp25*weak_mat_tmp26;
    const s_t weak_mat_tmp38 = s_t(2)*gu[2];
    const s_t weak_mat_tmp39 = s_t(2)*weak_mat_tmp0;
    const s_t weak_mat_tmp40 = s_t(2)*gu[2]*weak_mat_tmp8 + s_t(2)*gu[2] - weak_mat_tmp22*weak_mat_tmp39 - weak_mat_tmp38*weak_mat_tmp7;
    const s_t weak_mat_tmp41 = -K*weak_mat_tmp31 + iso_relaxation_gamma*(C01*(-gu[1]*weak_mat_tmp37 + weak_mat_tmp0*weak_mat_tmp26*weak_mat_tmp40 - weak_mat_tmp19*weak_mat_tmp36 - weak_mat_tmp30*weak_mat_tmp31) + C10*(-weak_mat_tmp13*weak_mat_tmp31 - weak_mat_tmp33 + weak_mat_tmp35));
    const s_t weak_mat_tmp42 = weak_mat_tmp15*weak_mat_tmp36;
    const s_t weak_mat_tmp43 = weak_mat_tmp38*weak_mat_tmp5;
    const s_t weak_mat_tmp44 = weak_mat_tmp15*weak_mat_tmp43;
    const s_t weak_mat_tmp45 = s_t(2)*gu[1]*weak_mat_tmp8 + s_t(2)*gu[1] - weak_mat_tmp22*weak_mat_tmp24 - weak_mat_tmp23*weak_mat_tmp3;
    const s_t weak_mat_tmp46 = -K*weak_mat_tmp21 + iso_history_qp[2] + iso_relaxation_gamma*(C01*(-gu[2]*weak_mat_tmp37 + weak_mat_tmp0*weak_mat_tmp26*weak_mat_tmp45 - weak_mat_tmp19*weak_mat_tmp34 - weak_mat_tmp21*weak_mat_tmp30) + C10*(-weak_mat_tmp13*weak_mat_tmp21 + weak_mat_tmp42 - weak_mat_tmp44));
    const s_t weak_mat_tmp47 = K*(gu[0]*gu[3] + gu[0] + gu[3] - weak_mat_tmp10);
    const s_t weak_mat_tmp48 = s_t(2)*weak_mat_tmp6;
    const s_t weak_mat_tmp49 = weak_mat_tmp15*weak_mat_tmp9;
    const s_t weak_mat_tmp50 = s_t(2)*gu[3] - weak_mat_tmp22*weak_mat_tmp38 - weak_mat_tmp3*weak_mat_tmp39 + weak_mat_tmp39*weak_mat_tmp8 + s_t(2);
    const s_t weak_mat_tmp51 = weak_mat_tmp26*weak_mat_tmp28;
    const s_t weak_mat_tmp52 = K*weak_mat_tmp16 + iso_relaxation_gamma*(C01*(weak_mat_tmp16*weak_mat_tmp30 + weak_mat_tmp19*(s_t(4)*weak_mat_tmp0*weak_mat_tmp5 - s_t(2)*weak_mat_tmp10) + weak_mat_tmp27*weak_mat_tmp50 + weak_mat_tmp37*weak_mat_tmp5 + weak_mat_tmp51) + C10*(weak_mat_tmp13*weak_mat_tmp16 + weak_mat_tmp15*weak_mat_tmp18 + weak_mat_tmp15*weak_mat_tmp48 + weak_mat_tmp49)) + weak_mat_tmp47;
    const s_t weak_mat_tmp53 = s_t(4)*weak_mat_tmp10;
    const s_t weak_mat_tmp54 = weak_mat_tmp14 - weak_mat_tmp15*weak_mat_tmp53;
    const s_t weak_mat_tmp55 = s_t(2)*weak_mat_tmp4;
    const s_t weak_mat_tmp56 = weak_mat_tmp26*weak_mat_tmp45;
    const s_t weak_mat_tmp57 = gu[2]*weak_mat_tmp5;
    const s_t weak_mat_tmp58 = gu[2]*weak_mat_tmp26;
    const s_t weak_mat_tmp59 = -K*weak_mat_tmp57 + iso_relaxation_gamma*(C01*(-weak_mat_tmp19*weak_mat_tmp43 + weak_mat_tmp26*weak_mat_tmp45*weak_mat_tmp5 - weak_mat_tmp30*weak_mat_tmp57 - weak_mat_tmp50*weak_mat_tmp58) + C10*(-weak_mat_tmp13*weak_mat_tmp57 + weak_mat_tmp33 - weak_mat_tmp35));
    const s_t weak_mat_tmp60 = s_t(2)*weak_mat_tmp2;
    const s_t weak_mat_tmp61 = K*weak_mat_tmp10 + iso_relaxation_gamma*(C01*(gu[1]*gu[2]*weak_mat_tmp28*weak_mat_tmp29 - gu[1]*weak_mat_tmp56 + weak_mat_tmp19*(-s_t(2)*weak_mat_tmp16 + weak_mat_tmp53) - weak_mat_tmp40*weak_mat_tmp58 - weak_mat_tmp51) + C10*(gu[1]*gu[2]*weak_mat_tmp12*weak_mat_tmp9 - weak_mat_tmp15*weak_mat_tmp55 - weak_mat_tmp15*weak_mat_tmp60 - weak_mat_tmp49)) - weak_mat_tmp47;
    const s_t weak_mat_tmp62 = weak_mat_tmp26*weak_mat_tmp50;
    const s_t weak_mat_tmp63 = -K*weak_mat_tmp20 + iso_history_qp[2] + iso_relaxation_gamma*(C01*(-gu[1]*weak_mat_tmp62 - weak_mat_tmp19*weak_mat_tmp32 - weak_mat_tmp20*weak_mat_tmp30 + weak_mat_tmp26*weak_mat_tmp40*weak_mat_tmp5) + C10*(-weak_mat_tmp13*weak_mat_tmp20 - weak_mat_tmp42 + weak_mat_tmp44));
    const s_t material0 = trial_grad[0]*(K*weak_mat_tmp1 + iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_mat_tmp1*weak_mat_tmp30 + weak_mat_tmp19*(weak_mat_tmp18 + s_t(2)) + s_t(2)*weak_mat_tmp25*weak_mat_tmp27) + C10*(weak_mat_tmp1*weak_mat_tmp13 + weak_mat_tmp17))) + trial_grad[1]*weak_mat_tmp46 + trial_grad[2]*weak_mat_tmp41 + trial_grad[3]*weak_mat_tmp52;
    const s_t material1 = trial_grad[0]*weak_mat_tmp46 + trial_grad[1]*(K*weak_mat_tmp4 + iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp19*(weak_mat_tmp55 + s_t(2)) + weak_mat_tmp30*weak_mat_tmp4 - weak_mat_tmp38*weak_mat_tmp56) + C10*(weak_mat_tmp13*weak_mat_tmp4 + weak_mat_tmp54))) + trial_grad[2]*weak_mat_tmp61 + trial_grad[3]*weak_mat_tmp59;
    const s_t material2 = trial_grad[0]*weak_mat_tmp41 + trial_grad[1]*weak_mat_tmp61 + trial_grad[2]*(K*weak_mat_tmp2 + iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_mat_tmp19*(weak_mat_tmp60 + s_t(2)) + weak_mat_tmp2*weak_mat_tmp30 - weak_mat_tmp23*weak_mat_tmp26*weak_mat_tmp40) + C10*(weak_mat_tmp13*weak_mat_tmp2 + weak_mat_tmp54))) + trial_grad[3]*weak_mat_tmp63;
    const s_t material3 = trial_grad[0]*weak_mat_tmp52 + trial_grad[1]*weak_mat_tmp59 + trial_grad[2]*weak_mat_tmp63 + trial_grad[3]*(K*weak_mat_tmp6 + iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp19*(weak_mat_tmp48 + s_t(2)) + weak_mat_tmp24*weak_mat_tmp62 + weak_mat_tmp30*weak_mat_tmp6) + C10*(weak_mat_tmp13*weak_mat_tmp6 + weak_mat_tmp17)));
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1);
      loperand1[lane] = qw * (material0 * adj_lane2 + material1 * adj_lane3);
      loperand2[lane] = qw * (material2 * adj_lane0 + material3 * adj_lane1);
      loperand3[lane] = qw * (material2 * adj_lane2 + material3 * adj_lane3);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, &loperand_q[2 * NQ * VS], out_streams, 1);
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void continued_mooney_rivlin_prony_d2_tensor_product_quadrature_output_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR shape_1d,
        const s_t *const RSTR grad_1d,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        s_t *const RSTR iso_stress,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[4 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[2 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(2 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(2 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(2 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(2 * (NQ + q) + 1) * VS];
    const s_t *const RSTR adj_q0 = adj0 + q * geometry_stride;
    const s_t *const RSTR adj_q1 = adj1 + q * geometry_stride;
    const s_t *const RSTR adj_q2 = adj2 + q * geometry_stride;
    const s_t *const RSTR adj_q3 = adj3 + q * geometry_stride;
    const s_t *const RSTR det_q0 = det0 + q * geometry_stride;
    s_t *const RSTR iso_stress_q = iso_stress + q * qp_stride;
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t adj_lane0 = adj_q0[lane];
      const s_t adj_lane1 = adj_q1[lane];
      const s_t adj_lane2 = adj_q2[lane];
      const s_t adj_lane3 = adj_q3[lane];
      const s_t det_lane0 = det_q0[lane];
      s_t gu[4];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane2) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane3) * idet;
      gu[2] = (gu_ref2[lane] * adj_lane0 + gu_ref3[lane] * adj_lane2) * idet;
      gu[3] = (gu_ref2[lane] * adj_lane1 + gu_ref3[lane] * adj_lane3) * idet;
    const s_t qp_out_tmp0 = gu[0] + s_t(1);
    const s_t qp_out_tmp1 = gu[3] + s_t(1);
    const s_t qp_out_tmp2 = -gu[1]*gu[2] + qp_out_tmp0*qp_out_tmp1;
    const s_t qp_out_tmp3 = pow_m1(qp_out_tmp2);
    const s_t qp_out_tmp4 = sfem_continued_power<s_t>(qp_out_tmp2, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t qp_out_tmp5 = pow_2(gu[2]) + pow_2(qp_out_tmp0);
    const s_t qp_out_tmp6 = pow_2(gu[1]) + pow_2(qp_out_tmp1);
    const s_t qp_out_tmp7 = qp_out_tmp5 + qp_out_tmp6;
    const s_t qp_out_tmp8 = (qp_out_tmp7 + s_t(1))*sfem_continued_power_d1<s_t>(qp_out_tmp2, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t qp_out_tmp9 = sfem_continued_power<s_t>(qp_out_tmp2, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t qp_out_tmp10 = s_t(2)*gu[2];
    const s_t qp_out_tmp11 = gu[1]*qp_out_tmp0 + gu[2]*qp_out_tmp1;
    const s_t qp_out_tmp12 = s_t(2)*qp_out_tmp1;
    const s_t qp_out_tmp13 = (-pow_2(qp_out_tmp11) - (s_t(1) / s_t(2))*pow_2(qp_out_tmp5) - (s_t(1) / s_t(2))*pow_2(qp_out_tmp6) + ((s_t(1) / s_t(2)))*pow_2(qp_out_tmp7) + qp_out_tmp7)*sfem_continued_power_d1<s_t>(qp_out_tmp2, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t qp_out_tmp14 = s_t(2)*qp_out_tmp0;
    const s_t qp_out_tmp15 = s_t(2)*gu[1];
    const s_t qp_out_tmp16 = C01*(-gu[2]*qp_out_tmp13 + qp_out_tmp9*(s_t(2)*gu[1]*qp_out_tmp7 + s_t(2)*gu[1] - qp_out_tmp11*qp_out_tmp14 - qp_out_tmp15*qp_out_tmp6)) + C10*(-gu[2]*qp_out_tmp8 + qp_out_tmp15*qp_out_tmp4);
    const s_t qp_out_tmp17 = C01*(qp_out_tmp0*qp_out_tmp13 + qp_out_tmp9*(s_t(2)*gu[3] - qp_out_tmp10*qp_out_tmp11 - qp_out_tmp12*qp_out_tmp6 + qp_out_tmp12*qp_out_tmp7 + s_t(2))) + C10*(qp_out_tmp0*qp_out_tmp8 + qp_out_tmp12*qp_out_tmp4);
    iso_stress_q[lane] = qp_out_tmp3*(-gu[1]*(C01*(-gu[1]*qp_out_tmp13 + qp_out_tmp9*(s_t(2)*gu[2]*qp_out_tmp7 + s_t(2)*gu[2] - qp_out_tmp10*qp_out_tmp5 - qp_out_tmp11*qp_out_tmp12)) + C10*(-gu[1]*qp_out_tmp8 + s_t(2)*gu[2]*qp_out_tmp4)) + qp_out_tmp1*(C01*(qp_out_tmp1*qp_out_tmp13 + qp_out_tmp9*(s_t(2)*gu[0] - qp_out_tmp11*qp_out_tmp15 - qp_out_tmp14*qp_out_tmp5 + qp_out_tmp14*qp_out_tmp7 + s_t(2))) + C10*(qp_out_tmp1*qp_out_tmp8 + qp_out_tmp14*qp_out_tmp4)));
    iso_stress_q[1 * NQ * qp_stride + lane] = qp_out_tmp3*(-gu[2]*qp_out_tmp16 + qp_out_tmp0*qp_out_tmp17);
    iso_stress_q[2 * NQ * qp_stride + lane] = qp_out_tmp3*(-gu[1]*qp_out_tmp17 + qp_out_tmp1*qp_out_tmp16);
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
