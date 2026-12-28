#ifndef NEOHOOKEAN_KELVIN_VOIGT_D3_TENSOR_PRODUCT_LOCAL_HPP
#define NEOHOOKEAN_KELVIN_VOIGT_D3_TENSOR_PRODUCT_LOCAL_HPP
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
static SFEM_INLINE void neohookean_kelvin_voigt_d3_tensor_product_objective_at_state_block(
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
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2) * VS];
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
    const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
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
      const s_t kv_rate_offset_qp[6] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane], kv_rate_offset_q[3 * NQ * qp_stride + lane], kv_rate_offset_q[4 * NQ * qp_stride + lane], kv_rate_offset_q[5 * NQ * qp_stride + lane]};
      s_t gu[9];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      gu[2] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
      gu[3] = (gu_ref3[lane] * adj_lane0 + gu_ref4[lane] * adj_lane3 + gu_ref5[lane] * adj_lane6) * idet;
      gu[4] = (gu_ref3[lane] * adj_lane1 + gu_ref4[lane] * adj_lane4 + gu_ref5[lane] * adj_lane7) * idet;
      gu[5] = (gu_ref3[lane] * adj_lane2 + gu_ref4[lane] * adj_lane5 + gu_ref5[lane] * adj_lane8) * idet;
      gu[6] = (gu_ref6[lane] * adj_lane0 + gu_ref7[lane] * adj_lane3 + gu_ref8[lane] * adj_lane6) * idet;
      gu[7] = (gu_ref6[lane] * adj_lane1 + gu_ref7[lane] * adj_lane4 + gu_ref8[lane] * adj_lane7) * idet;
      gu[8] = (gu_ref6[lane] * adj_lane2 + gu_ref7[lane] * adj_lane5 + gu_ref8[lane] * adj_lane8) * idet;
    const s_t weak_obj_tmp0 = pow_2(gu[1]);
    const s_t weak_obj_tmp1 = pow_2(gu[2]);
    const s_t weak_obj_tmp2 = pow_2(gu[3]);
    const s_t weak_obj_tmp3 = pow_2(gu[5]);
    const s_t weak_obj_tmp4 = pow_2(gu[6]);
    const s_t weak_obj_tmp5 = pow_2(gu[7]);
    const s_t weak_obj_tmp6 = gu[0]*gu[4];
    const s_t weak_obj_tmp7 = gu[1]*gu[3];
    const s_t weak_obj_tmp8 = gu[2]*gu[6];
    const s_t weak_obj_tmp9 = gu[5]*gu[7];
    const s_t weak_obj_tmp10 = sfem_log1p(gu[0]*gu[8] - gu[0]*weak_obj_tmp9 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp8 + gu[4] + gu[8]*weak_obj_tmp6 - gu[8]*weak_obj_tmp7 + gu[8] + weak_obj_tmp6 - weak_obj_tmp7 - weak_obj_tmp8 - weak_obj_tmp9);
    const s_t weak_obj_tmp11 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp12 = gu[0] + s_t(1);
    const s_t weak_obj_tmp13 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp11*pow_2(weak_obj_tmp12) + weak_obj_tmp11*weak_obj_tmp2 + weak_obj_tmp11*weak_obj_tmp4;
    const s_t weak_obj_tmp14 = gu[4] + s_t(1);
    const s_t weak_obj_tmp15 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp0*weak_obj_tmp11 + weak_obj_tmp11*pow_2(weak_obj_tmp14) + weak_obj_tmp11*weak_obj_tmp5;
    const s_t weak_obj_tmp16 = gu[8] + s_t(1);
    const s_t weak_obj_tmp17 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2] + weak_obj_tmp1*weak_obj_tmp11 + weak_obj_tmp11*pow_2(weak_obj_tmp16) + weak_obj_tmp11*weak_obj_tmp3;
    const s_t weak_obj_tmp18 = gu[6]*weak_obj_tmp11;
    const s_t weak_obj_tmp19 = weak_obj_tmp11*weak_obj_tmp12;
    const s_t weak_obj_tmp20 = gu[3]*weak_obj_tmp11;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp10) - mu*weak_obj_tmp10 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu[0]) + s_t(2)*gu[0] + pow_2(gu[4]) + s_t(2)*gu[4] + pow_2(gu[8]) + s_t(2)*gu[8] + weak_obj_tmp0 + weak_obj_tmp1 + weak_obj_tmp2 + weak_obj_tmp3 + weak_obj_tmp4 + weak_obj_tmp5) + (eta_s*(pow_2(weak_obj_tmp13) + pow_2(weak_obj_tmp15) + pow_2(weak_obj_tmp17) + s_t(2)*pow_2(gu[1]*weak_obj_tmp19 + gu[7]*weak_obj_tmp18 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[3] + weak_obj_tmp14*weak_obj_tmp20) + s_t(2)*pow_2(gu[2]*weak_obj_tmp19 + gu[5]*weak_obj_tmp20 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[4] + weak_obj_tmp16*weak_obj_tmp18) + s_t(2)*pow_2(gu[1]*gu[2]*weak_obj_tmp11 + gu[5]*weak_obj_tmp11*weak_obj_tmp14 + gu[7]*weak_obj_tmp11*weak_obj_tmp16 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[5])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(3))*eta_s)*pow_2(weak_obj_tmp13 + weak_obj_tmp15 + weak_obj_tmp17))/kv_shift);
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d3_tensor_product_objective_block(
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
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    neohookean_kelvin_voigt_d3_tensor_product_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, eta_b, eta_s, kv_shift, lmbda, mu, kv_rate_offset, qp_stride, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  s_t grad_h_ref_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2) * VS];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2) * VS];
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
    const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
    s_t gu_base_v[9 * VS];
    s_t trial_grad_v[9 * VS];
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
      gu_base_v[3 * VS + lane] = (gu_ref3[lane] * adj_lane0 + gu_ref4[lane] * adj_lane3 + gu_ref5[lane] * adj_lane6) * idet;
      trial_grad_v[3 * VS + lane] = (grad_h_ref3[lane] * adj_lane0 + grad_h_ref4[lane] * adj_lane3 + grad_h_ref5[lane] * adj_lane6) * idet;
      gu_base_v[4 * VS + lane] = (gu_ref3[lane] * adj_lane1 + gu_ref4[lane] * adj_lane4 + gu_ref5[lane] * adj_lane7) * idet;
      trial_grad_v[4 * VS + lane] = (grad_h_ref3[lane] * adj_lane1 + grad_h_ref4[lane] * adj_lane4 + grad_h_ref5[lane] * adj_lane7) * idet;
      gu_base_v[5 * VS + lane] = (gu_ref3[lane] * adj_lane2 + gu_ref4[lane] * adj_lane5 + gu_ref5[lane] * adj_lane8) * idet;
      trial_grad_v[5 * VS + lane] = (grad_h_ref3[lane] * adj_lane2 + grad_h_ref4[lane] * adj_lane5 + grad_h_ref5[lane] * adj_lane8) * idet;
      gu_base_v[6 * VS + lane] = (gu_ref6[lane] * adj_lane0 + gu_ref7[lane] * adj_lane3 + gu_ref8[lane] * adj_lane6) * idet;
      trial_grad_v[6 * VS + lane] = (grad_h_ref6[lane] * adj_lane0 + grad_h_ref7[lane] * adj_lane3 + grad_h_ref8[lane] * adj_lane6) * idet;
      gu_base_v[7 * VS + lane] = (gu_ref6[lane] * adj_lane1 + gu_ref7[lane] * adj_lane4 + gu_ref8[lane] * adj_lane7) * idet;
      trial_grad_v[7 * VS + lane] = (grad_h_ref6[lane] * adj_lane1 + grad_h_ref7[lane] * adj_lane4 + grad_h_ref8[lane] * adj_lane7) * idet;
      gu_base_v[8 * VS + lane] = (gu_ref6[lane] * adj_lane2 + gu_ref7[lane] * adj_lane5 + gu_ref8[lane] * adj_lane8) * idet;
      trial_grad_v[8 * VS + lane] = (grad_h_ref6[lane] * adj_lane2 + grad_h_ref7[lane] * adj_lane5 + grad_h_ref8[lane] * adj_lane8) * idet;
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        const s_t det_lane0 = det_q0[lane];
        const s_t kv_rate_offset_qp[6] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane], kv_rate_offset_q[3 * NQ * qp_stride + lane], kv_rate_offset_q[4 * NQ * qp_stride + lane], kv_rate_offset_q[5 * NQ * qp_stride + lane]};
        s_t gu[9];
        gu[0] = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
        gu[1] = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
        gu[2] = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
        gu[3] = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
        gu[4] = gu_base_v[4 * VS + lane] + alpha * trial_grad_v[4 * VS + lane];
        gu[5] = gu_base_v[5 * VS + lane] + alpha * trial_grad_v[5 * VS + lane];
        gu[6] = gu_base_v[6 * VS + lane] + alpha * trial_grad_v[6 * VS + lane];
        gu[7] = gu_base_v[7 * VS + lane] + alpha * trial_grad_v[7 * VS + lane];
        gu[8] = gu_base_v[8 * VS + lane] + alpha * trial_grad_v[8 * VS + lane];
    const s_t weak_obj_tmp0 = pow_2(gu[1]);
    const s_t weak_obj_tmp1 = pow_2(gu[2]);
    const s_t weak_obj_tmp2 = pow_2(gu[3]);
    const s_t weak_obj_tmp3 = pow_2(gu[5]);
    const s_t weak_obj_tmp4 = pow_2(gu[6]);
    const s_t weak_obj_tmp5 = pow_2(gu[7]);
    const s_t weak_obj_tmp6 = gu[0]*gu[4];
    const s_t weak_obj_tmp7 = gu[1]*gu[3];
    const s_t weak_obj_tmp8 = gu[2]*gu[6];
    const s_t weak_obj_tmp9 = gu[5]*gu[7];
    const s_t weak_obj_tmp10 = sfem_log1p(gu[0]*gu[8] - gu[0]*weak_obj_tmp9 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp8 + gu[4] + gu[8]*weak_obj_tmp6 - gu[8]*weak_obj_tmp7 + gu[8] + weak_obj_tmp6 - weak_obj_tmp7 - weak_obj_tmp8 - weak_obj_tmp9);
    const s_t weak_obj_tmp11 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_obj_tmp12 = gu[0] + s_t(1);
    const s_t weak_obj_tmp13 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_obj_tmp11*pow_2(weak_obj_tmp12) + weak_obj_tmp11*weak_obj_tmp2 + weak_obj_tmp11*weak_obj_tmp4;
    const s_t weak_obj_tmp14 = gu[4] + s_t(1);
    const s_t weak_obj_tmp15 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_obj_tmp0*weak_obj_tmp11 + weak_obj_tmp11*pow_2(weak_obj_tmp14) + weak_obj_tmp11*weak_obj_tmp5;
    const s_t weak_obj_tmp16 = gu[8] + s_t(1);
    const s_t weak_obj_tmp17 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2] + weak_obj_tmp1*weak_obj_tmp11 + weak_obj_tmp11*pow_2(weak_obj_tmp16) + weak_obj_tmp11*weak_obj_tmp3;
    const s_t weak_obj_tmp18 = gu[6]*weak_obj_tmp11;
    const s_t weak_obj_tmp19 = weak_obj_tmp11*weak_obj_tmp12;
    const s_t weak_obj_tmp20 = gu[3]*weak_obj_tmp11;
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp10) - mu*weak_obj_tmp10 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu[0]) + s_t(2)*gu[0] + pow_2(gu[4]) + s_t(2)*gu[4] + pow_2(gu[8]) + s_t(2)*gu[8] + weak_obj_tmp0 + weak_obj_tmp1 + weak_obj_tmp2 + weak_obj_tmp3 + weak_obj_tmp4 + weak_obj_tmp5) + (eta_s*(pow_2(weak_obj_tmp13) + pow_2(weak_obj_tmp15) + pow_2(weak_obj_tmp17) + s_t(2)*pow_2(gu[1]*weak_obj_tmp19 + gu[7]*weak_obj_tmp18 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[3] + weak_obj_tmp14*weak_obj_tmp20) + s_t(2)*pow_2(gu[2]*weak_obj_tmp19 + gu[5]*weak_obj_tmp20 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[4] + weak_obj_tmp16*weak_obj_tmp18) + s_t(2)*pow_2(gu[1]*gu[2]*weak_obj_tmp11 + gu[5]*weak_obj_tmp11*weak_obj_tmp14 + gu[7]*weak_obj_tmp11*weak_obj_tmp16 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[5])) + (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(3))*eta_s)*pow_2(weak_obj_tmp13 + weak_obj_tmp15 + weak_obj_tmp17))/kv_shift);
      }
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d3_tensor_product_gradient_block(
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
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  s_t loperand_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2) * VS];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q)) * VS];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1) * VS];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2) * VS];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q)) * VS];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1) * VS];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2) * VS];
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
    const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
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
      const s_t kv_rate_offset_qp[6] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane], kv_rate_offset_q[3 * NQ * qp_stride + lane], kv_rate_offset_q[4 * NQ * qp_stride + lane], kv_rate_offset_q[5 * NQ * qp_stride + lane]};
      s_t gu[9];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      gu[2] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
      gu[3] = (gu_ref3[lane] * adj_lane0 + gu_ref4[lane] * adj_lane3 + gu_ref5[lane] * adj_lane6) * idet;
      gu[4] = (gu_ref3[lane] * adj_lane1 + gu_ref4[lane] * adj_lane4 + gu_ref5[lane] * adj_lane7) * idet;
      gu[5] = (gu_ref3[lane] * adj_lane2 + gu_ref4[lane] * adj_lane5 + gu_ref5[lane] * adj_lane8) * idet;
      gu[6] = (gu_ref6[lane] * adj_lane0 + gu_ref7[lane] * adj_lane3 + gu_ref8[lane] * adj_lane6) * idet;
      gu[7] = (gu_ref6[lane] * adj_lane1 + gu_ref7[lane] * adj_lane4 + gu_ref8[lane] * adj_lane7) * idet;
      gu[8] = (gu_ref6[lane] * adj_lane2 + gu_ref7[lane] * adj_lane5 + gu_ref8[lane] * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = -gu[8];
    const s_t weak_mat_tmp1 = gu[5]*gu[7];
    const s_t weak_mat_tmp2 = gu[8] + s_t(1);
    const s_t weak_mat_tmp3 = gu[0] + s_t(1);
    const s_t weak_mat_tmp4 = kv_rate_offset_qp[0] + kv_shift*(pow_2(gu[3]) + pow_2(gu[6]) + pow_2(weak_mat_tmp3));
    const s_t weak_mat_tmp5 = gu[4] + s_t(1);
    const s_t weak_mat_tmp6 = kv_rate_offset_qp[1] + kv_shift*(pow_2(gu[1]) + pow_2(gu[7]) + pow_2(weak_mat_tmp5));
    const s_t weak_mat_tmp7 = kv_rate_offset_qp[2] + kv_shift*(pow_2(gu[2]) + pow_2(gu[5]) + pow_2(weak_mat_tmp2));
    const s_t weak_mat_tmp8 = (((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(3))*eta_s)*(weak_mat_tmp4 + weak_mat_tmp6 + weak_mat_tmp7);
    const s_t weak_mat_tmp9 = kv_rate_offset_qp[3] + kv_shift*(gu[1]*weak_mat_tmp3 + gu[3]*weak_mat_tmp5 + gu[6]*gu[7]);
    const s_t weak_mat_tmp10 = kv_rate_offset_qp[4] + kv_shift*(gu[2]*weak_mat_tmp3 + gu[3]*gu[5] + gu[6]*weak_mat_tmp2);
    const s_t weak_mat_tmp11 = -weak_mat_tmp1 + weak_mat_tmp2*weak_mat_tmp5;
    const s_t weak_mat_tmp12 = gu[1]*gu[5] - gu[2]*weak_mat_tmp5;
    const s_t weak_mat_tmp13 = gu[2]*gu[3] - gu[5]*weak_mat_tmp3;
    const s_t weak_mat_tmp14 = gu[1]*gu[3];
    const s_t weak_mat_tmp15 = -weak_mat_tmp14 + weak_mat_tmp3*weak_mat_tmp5;
    const s_t weak_mat_tmp16 = pow_m1(gu[6]*weak_mat_tmp12 + gu[7]*weak_mat_tmp13 + weak_mat_tmp15*weak_mat_tmp2);
    const s_t weak_mat_tmp17 = gu[1]*weak_mat_tmp2 - gu[2]*gu[7];
    const s_t weak_mat_tmp18 = -weak_mat_tmp12;
    const s_t weak_mat_tmp19 = -gu[0]*weak_mat_tmp11 + gu[3]*weak_mat_tmp17 - gu[4]*weak_mat_tmp2 + gu[6]*weak_mat_tmp18 - gu[8] + weak_mat_tmp1;
    const s_t weak_mat_tmp20 = lmbda*sfem_log1p(-weak_mat_tmp19) - mu*weak_mat_tmp19;
    const s_t weak_mat_tmp21 = weak_mat_tmp16*weak_mat_tmp20;
    const s_t weak_mat_tmp22 = mu + weak_mat_tmp8;
    const s_t weak_mat_tmp23 = kv_rate_offset_qp[5] + kv_shift*(gu[1]*gu[2] + gu[5]*weak_mat_tmp5 + gu[7]*weak_mat_tmp2);
    const s_t weak_mat_tmp24 = -mu + weak_mat_tmp16*weak_mat_tmp20;
    const s_t weak_mat_tmp25 = gu[2]*gu[6];
    const s_t material0 = eta_s*(gu[1]*weak_mat_tmp9 + gu[2]*weak_mat_tmp10 + weak_mat_tmp3*weak_mat_tmp4) - mu*(-gu[0] + gu[4]*weak_mat_tmp2 - weak_mat_tmp0 - weak_mat_tmp1) + weak_mat_tmp11*weak_mat_tmp21 + weak_mat_tmp3*weak_mat_tmp8;
    const s_t material1 = eta_s*(gu[1]*weak_mat_tmp6 + gu[2]*weak_mat_tmp23 + weak_mat_tmp3*weak_mat_tmp9) + gu[1]*weak_mat_tmp22 - weak_mat_tmp24*(gu[3]*weak_mat_tmp2 - gu[5]*gu[6]);
    const s_t material2 = eta_s*(gu[1]*weak_mat_tmp23 + gu[2]*weak_mat_tmp7 + weak_mat_tmp10*weak_mat_tmp3) + gu[2]*weak_mat_tmp22 - weak_mat_tmp24*(-gu[3]*gu[7] + gu[6]*weak_mat_tmp5);
    const s_t material3 = eta_s*(gu[3]*weak_mat_tmp4 + gu[5]*weak_mat_tmp10 + weak_mat_tmp5*weak_mat_tmp9) + gu[3]*weak_mat_tmp22 - weak_mat_tmp17*weak_mat_tmp24;
    const s_t material4 = eta_s*(gu[3]*weak_mat_tmp9 + gu[5]*weak_mat_tmp23 + weak_mat_tmp5*weak_mat_tmp6) - mu*(gu[0]*weak_mat_tmp2 - gu[4] + gu[8] - weak_mat_tmp25) + weak_mat_tmp21*(weak_mat_tmp2*weak_mat_tmp3 - weak_mat_tmp25) + weak_mat_tmp5*weak_mat_tmp8;
    const s_t material5 = eta_s*(gu[3]*weak_mat_tmp10 + gu[5]*weak_mat_tmp7 + weak_mat_tmp23*weak_mat_tmp5) + gu[5]*weak_mat_tmp22 - weak_mat_tmp24*(-gu[1]*gu[6] + gu[7]*weak_mat_tmp3);
    const s_t material6 = eta_s*(gu[6]*weak_mat_tmp4 + gu[7]*weak_mat_tmp9 + weak_mat_tmp10*weak_mat_tmp2) + gu[6]*weak_mat_tmp22 - weak_mat_tmp18*weak_mat_tmp24;
    const s_t material7 = eta_s*(gu[6]*weak_mat_tmp9 + gu[7]*weak_mat_tmp6 + weak_mat_tmp2*weak_mat_tmp23) + gu[7]*weak_mat_tmp22 + weak_mat_tmp13*weak_mat_tmp24;
    const s_t material8 = eta_s*(gu[6]*weak_mat_tmp10 + gu[7]*weak_mat_tmp23 + weak_mat_tmp2*weak_mat_tmp7) - mu*(gu[0]*weak_mat_tmp5 + gu[4] + weak_mat_tmp0 - weak_mat_tmp14) + weak_mat_tmp15*weak_mat_tmp21 + weak_mat_tmp2*weak_mat_tmp8;
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      loperand3[lane] = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
      loperand4[lane] = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
      loperand5[lane] = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
      loperand6[lane] = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
      loperand7[lane] = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
      loperand8[lane] = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[3 * NQ * VS], out_streams, 1);
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[6 * NQ * VS], out_streams, 2);
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_kelvin_voigt_d3_tensor_product_apply_block(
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
        const s_t eta_b,
        const s_t eta_s,
        const s_t kv_shift,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR kv_rate_offset,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ * VS];
  s_t grad_h_ref_q[9 * NQ * VS];
  s_t loperand_q[9 * NQ * VS];
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ * VS]);
  tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ * VS]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q) * VS];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2) * VS];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q) * VS];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1) * VS];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2) * VS];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2) * VS];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q)) * VS];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1) * VS];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2) * VS];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q) * VS];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1) * VS];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2) * VS];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q)) * VS];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1) * VS];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2) * VS];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q)) * VS];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1) * VS];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2) * VS];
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
    const s_t *const RSTR kv_rate_offset_q = kv_rate_offset + q * qp_stride;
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
      const s_t kv_rate_offset_qp[6] = {kv_rate_offset_q[lane], kv_rate_offset_q[1 * NQ * qp_stride + lane], kv_rate_offset_q[2 * NQ * qp_stride + lane], kv_rate_offset_q[3 * NQ * qp_stride + lane], kv_rate_offset_q[4 * NQ * qp_stride + lane], kv_rate_offset_q[5 * NQ * qp_stride + lane]};
      s_t gu[9];
      s_t trial_grad[9];
      const s_t idet = s_t(1) / det_lane0;
      gu[0] = (gu_ref0[lane] * adj_lane0 + gu_ref1[lane] * adj_lane3 + gu_ref2[lane] * adj_lane6) * idet;
      trial_grad[0] = (grad_h_ref0[lane] * adj_lane0 + grad_h_ref1[lane] * adj_lane3 + grad_h_ref2[lane] * adj_lane6) * idet;
      gu[1] = (gu_ref0[lane] * adj_lane1 + gu_ref1[lane] * adj_lane4 + gu_ref2[lane] * adj_lane7) * idet;
      trial_grad[1] = (grad_h_ref0[lane] * adj_lane1 + grad_h_ref1[lane] * adj_lane4 + grad_h_ref2[lane] * adj_lane7) * idet;
      gu[2] = (gu_ref0[lane] * adj_lane2 + gu_ref1[lane] * adj_lane5 + gu_ref2[lane] * adj_lane8) * idet;
      trial_grad[2] = (grad_h_ref0[lane] * adj_lane2 + grad_h_ref1[lane] * adj_lane5 + grad_h_ref2[lane] * adj_lane8) * idet;
      gu[3] = (gu_ref3[lane] * adj_lane0 + gu_ref4[lane] * adj_lane3 + gu_ref5[lane] * adj_lane6) * idet;
      trial_grad[3] = (grad_h_ref3[lane] * adj_lane0 + grad_h_ref4[lane] * adj_lane3 + grad_h_ref5[lane] * adj_lane6) * idet;
      gu[4] = (gu_ref3[lane] * adj_lane1 + gu_ref4[lane] * adj_lane4 + gu_ref5[lane] * adj_lane7) * idet;
      trial_grad[4] = (grad_h_ref3[lane] * adj_lane1 + grad_h_ref4[lane] * adj_lane4 + grad_h_ref5[lane] * adj_lane7) * idet;
      gu[5] = (gu_ref3[lane] * adj_lane2 + gu_ref4[lane] * adj_lane5 + gu_ref5[lane] * adj_lane8) * idet;
      trial_grad[5] = (grad_h_ref3[lane] * adj_lane2 + grad_h_ref4[lane] * adj_lane5 + grad_h_ref5[lane] * adj_lane8) * idet;
      gu[6] = (gu_ref6[lane] * adj_lane0 + gu_ref7[lane] * adj_lane3 + gu_ref8[lane] * adj_lane6) * idet;
      trial_grad[6] = (grad_h_ref6[lane] * adj_lane0 + grad_h_ref7[lane] * adj_lane3 + grad_h_ref8[lane] * adj_lane6) * idet;
      gu[7] = (gu_ref6[lane] * adj_lane1 + gu_ref7[lane] * adj_lane4 + gu_ref8[lane] * adj_lane7) * idet;
      trial_grad[7] = (grad_h_ref6[lane] * adj_lane1 + grad_h_ref7[lane] * adj_lane4 + grad_h_ref8[lane] * adj_lane7) * idet;
      gu[8] = (gu_ref6[lane] * adj_lane2 + gu_ref7[lane] * adj_lane5 + gu_ref8[lane] * adj_lane8) * idet;
      trial_grad[8] = (grad_h_ref6[lane] * adj_lane2 + grad_h_ref7[lane] * adj_lane5 + grad_h_ref8[lane] * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = gu[8] + s_t(1);
    const s_t weak_mat_tmp1 = gu[1]*weak_mat_tmp0;
    const s_t weak_mat_tmp2 = -gu[2]*gu[7] + weak_mat_tmp1;
    const s_t weak_mat_tmp3 = gu[5]*gu[7];
    const s_t weak_mat_tmp4 = gu[4] + s_t(1);
    const s_t weak_mat_tmp5 = -weak_mat_tmp0*weak_mat_tmp4 + weak_mat_tmp3;
    const s_t weak_mat_tmp6 = -weak_mat_tmp5;
    const s_t weak_mat_tmp7 = gu[1]*gu[3];
    const s_t weak_mat_tmp8 = gu[2]*gu[6];
    const s_t weak_mat_tmp9 = gu[0] + s_t(1);
    const s_t weak_mat_tmp10 = gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + weak_mat_tmp0*weak_mat_tmp4*weak_mat_tmp9 - weak_mat_tmp0*weak_mat_tmp7 - weak_mat_tmp3*weak_mat_tmp9 - weak_mat_tmp4*weak_mat_tmp8;
    const s_t weak_mat_tmp11 = pow_m2(weak_mat_tmp10);
    const s_t weak_mat_tmp12 = mu*weak_mat_tmp11;
    const s_t weak_mat_tmp13 = weak_mat_tmp12*weak_mat_tmp6;
    const s_t weak_mat_tmp14 = gu[0]*gu[4];
    const s_t weak_mat_tmp15 = gu[5]*gu[6];
    const s_t weak_mat_tmp16 = gu[3]*gu[7];
    const s_t weak_mat_tmp17 = sfem_log1p(gu[0]*gu[8] - gu[0]*weak_mat_tmp3 + gu[0] + gu[1]*weak_mat_tmp15 + gu[2]*weak_mat_tmp16 + gu[4]*gu[8] - gu[4]*weak_mat_tmp8 + gu[4] + gu[8]*weak_mat_tmp14 - gu[8]*weak_mat_tmp7 + gu[8] + weak_mat_tmp14 - weak_mat_tmp3 - weak_mat_tmp7 - weak_mat_tmp8);
    const s_t weak_mat_tmp18 = lmbda*weak_mat_tmp11;
    const s_t weak_mat_tmp19 = weak_mat_tmp18*weak_mat_tmp6;
    const s_t weak_mat_tmp20 = weak_mat_tmp17*weak_mat_tmp19;
    const s_t weak_mat_tmp21 = pow_m1(kv_shift);
    const s_t weak_mat_tmp22 = ((s_t(1) / s_t(2)))*eta_b - (s_t(1) / s_t(3))*eta_s;
    const s_t weak_mat_tmp23 = pow_2(kv_shift);
    const s_t weak_mat_tmp24 = weak_mat_tmp23*weak_mat_tmp9;
    const s_t weak_mat_tmp25 = gu[3]*weak_mat_tmp24;
    const s_t weak_mat_tmp26 = s_t(2)*weak_mat_tmp25;
    const s_t weak_mat_tmp27 = gu[2]*weak_mat_tmp23;
    const s_t weak_mat_tmp28 = gu[5]*weak_mat_tmp27;
    const s_t weak_mat_tmp29 = gu[1]*weak_mat_tmp23;
    const s_t weak_mat_tmp30 = weak_mat_tmp29*weak_mat_tmp4;
    const s_t weak_mat_tmp31 = -weak_mat_tmp2;
    const s_t weak_mat_tmp32 = weak_mat_tmp19*weak_mat_tmp31 + weak_mat_tmp21*(eta_s*(weak_mat_tmp26 + weak_mat_tmp28 + weak_mat_tmp30) + weak_mat_tmp22*weak_mat_tmp26);
    const s_t weak_mat_tmp33 = gu[1]*gu[5];
    const s_t weak_mat_tmp34 = gu[2]*weak_mat_tmp4;
    const s_t weak_mat_tmp35 = weak_mat_tmp33 - weak_mat_tmp34;
    const s_t weak_mat_tmp36 = -weak_mat_tmp35;
    const s_t weak_mat_tmp37 = gu[6]*weak_mat_tmp24;
    const s_t weak_mat_tmp38 = s_t(2)*weak_mat_tmp37;
    const s_t weak_mat_tmp39 = gu[7]*weak_mat_tmp29;
    const s_t weak_mat_tmp40 = weak_mat_tmp0*weak_mat_tmp27;
    const s_t weak_mat_tmp41 = weak_mat_tmp19*weak_mat_tmp35 + weak_mat_tmp21*(eta_s*(weak_mat_tmp38 + weak_mat_tmp39 + weak_mat_tmp40) + weak_mat_tmp22*weak_mat_tmp38);
    const s_t weak_mat_tmp42 = gu[3]*weak_mat_tmp0;
    const s_t weak_mat_tmp43 = -gu[5]*gu[6] + weak_mat_tmp42;
    const s_t weak_mat_tmp44 = gu[1]*weak_mat_tmp24;
    const s_t weak_mat_tmp45 = s_t(2)*weak_mat_tmp22;
    const s_t weak_mat_tmp46 = ((s_t(1) / s_t(2)))*kv_shift;
    const s_t weak_mat_tmp47 = gu[7]*weak_mat_tmp46;
    const s_t weak_mat_tmp48 = weak_mat_tmp46*weak_mat_tmp9;
    const s_t weak_mat_tmp49 = gu[3]*weak_mat_tmp46;
    const s_t weak_mat_tmp50 = s_t(2)*kv_shift;
    const s_t weak_mat_tmp51 = weak_mat_tmp50*(gu[1]*weak_mat_tmp48 + gu[6]*weak_mat_tmp47 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[3] + weak_mat_tmp4*weak_mat_tmp49);
    const s_t weak_mat_tmp52 = -weak_mat_tmp43;
    const s_t weak_mat_tmp53 = weak_mat_tmp19*weak_mat_tmp52 + weak_mat_tmp21*(eta_s*(weak_mat_tmp44 + weak_mat_tmp51) + weak_mat_tmp44*weak_mat_tmp45);
    const s_t weak_mat_tmp54 = gu[6]*weak_mat_tmp4;
    const s_t weak_mat_tmp55 = weak_mat_tmp16 - weak_mat_tmp54;
    const s_t weak_mat_tmp56 = -weak_mat_tmp55;
    const s_t weak_mat_tmp57 = gu[2]*weak_mat_tmp24;
    const s_t weak_mat_tmp58 = gu[6]*weak_mat_tmp0;
    const s_t weak_mat_tmp59 = weak_mat_tmp50*(gu[2]*weak_mat_tmp48 + gu[5]*weak_mat_tmp49 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[4] + weak_mat_tmp46*weak_mat_tmp58);
    const s_t weak_mat_tmp60 = weak_mat_tmp19*weak_mat_tmp55 + weak_mat_tmp21*(eta_s*(weak_mat_tmp57 + weak_mat_tmp59) + weak_mat_tmp45*weak_mat_tmp57);
    const s_t weak_mat_tmp61 = weak_mat_tmp5*weak_mat_tmp6;
    const s_t weak_mat_tmp62 = weak_mat_tmp17*weak_mat_tmp18;
    const s_t weak_mat_tmp63 = pow_2(weak_mat_tmp9);
    const s_t weak_mat_tmp64 = weak_mat_tmp23*weak_mat_tmp63;
    const s_t weak_mat_tmp65 = s_t(2)*weak_mat_tmp64;
    const s_t weak_mat_tmp66 = pow_2(gu[1]);
    const s_t weak_mat_tmp67 = weak_mat_tmp23*weak_mat_tmp66;
    const s_t weak_mat_tmp68 = pow_2(gu[2]);
    const s_t weak_mat_tmp69 = weak_mat_tmp23*weak_mat_tmp68;
    const s_t weak_mat_tmp70 = pow_2(gu[3]);
    const s_t weak_mat_tmp71 = pow_2(gu[6]);
    const s_t weak_mat_tmp72 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[0] + weak_mat_tmp46*weak_mat_tmp63 + weak_mat_tmp46*weak_mat_tmp70 + weak_mat_tmp46*weak_mat_tmp71;
    const s_t weak_mat_tmp73 = weak_mat_tmp50*weak_mat_tmp72;
    const s_t weak_mat_tmp74 = pow_2(gu[7]);
    const s_t weak_mat_tmp75 = pow_2(weak_mat_tmp4);
    const s_t weak_mat_tmp76 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[1] + weak_mat_tmp46*weak_mat_tmp66 + weak_mat_tmp46*weak_mat_tmp74 + weak_mat_tmp46*weak_mat_tmp75;
    const s_t weak_mat_tmp77 = pow_2(gu[5]);
    const s_t weak_mat_tmp78 = pow_2(weak_mat_tmp0);
    const s_t weak_mat_tmp79 = ((s_t(1) / s_t(2)))*kv_rate_offset_qp[2] + weak_mat_tmp46*weak_mat_tmp68 + weak_mat_tmp46*weak_mat_tmp77 + weak_mat_tmp46*weak_mat_tmp78;
    const s_t weak_mat_tmp80 = weak_mat_tmp22*weak_mat_tmp50*(weak_mat_tmp72 + weak_mat_tmp76 + weak_mat_tmp79);
    const s_t weak_mat_tmp81 = gu[1]*gu[6];
    const s_t weak_mat_tmp82 = gu[7]*weak_mat_tmp9;
    const s_t weak_mat_tmp83 = weak_mat_tmp81 - weak_mat_tmp82;
    const s_t weak_mat_tmp84 = -weak_mat_tmp83;
    const s_t weak_mat_tmp85 = gu[2]*gu[3];
    const s_t weak_mat_tmp86 = eta_s*weak_mat_tmp23;
    const s_t weak_mat_tmp87 = gu[5]*weak_mat_tmp9;
    const s_t weak_mat_tmp88 = weak_mat_tmp23*weak_mat_tmp45;
    const s_t weak_mat_tmp89 = pow_m1(weak_mat_tmp10);
    const s_t weak_mat_tmp90 = mu*weak_mat_tmp89;
    const s_t weak_mat_tmp91 = gu[7]*weak_mat_tmp90;
    const s_t weak_mat_tmp92 = lmbda*weak_mat_tmp17*weak_mat_tmp89;
    const s_t weak_mat_tmp93 = gu[7]*weak_mat_tmp92;
    const s_t weak_mat_tmp94 = weak_mat_tmp19*weak_mat_tmp83 + weak_mat_tmp21*(weak_mat_tmp85*weak_mat_tmp86 + weak_mat_tmp87*weak_mat_tmp88) + weak_mat_tmp91 - weak_mat_tmp93;
    const s_t weak_mat_tmp95 = weak_mat_tmp85 - weak_mat_tmp87;
    const s_t weak_mat_tmp96 = -weak_mat_tmp95;
    const s_t weak_mat_tmp97 = gu[5]*weak_mat_tmp90;
    const s_t weak_mat_tmp98 = gu[5]*weak_mat_tmp92;
    const s_t weak_mat_tmp99 = weak_mat_tmp19*weak_mat_tmp95 + weak_mat_tmp21*(weak_mat_tmp81*weak_mat_tmp86 + weak_mat_tmp82*weak_mat_tmp88) + weak_mat_tmp97 - weak_mat_tmp98;
    const s_t weak_mat_tmp100 = -weak_mat_tmp0*weak_mat_tmp9 + weak_mat_tmp8;
    const s_t weak_mat_tmp101 = weak_mat_tmp4*weak_mat_tmp9;
    const s_t weak_mat_tmp102 = weak_mat_tmp0*weak_mat_tmp90;
    const s_t weak_mat_tmp103 = weak_mat_tmp0*weak_mat_tmp92;
    const s_t weak_mat_tmp104 = -weak_mat_tmp100;
    const s_t weak_mat_tmp105 = -weak_mat_tmp102 + weak_mat_tmp103 + weak_mat_tmp104*weak_mat_tmp19 + weak_mat_tmp21*(weak_mat_tmp101*weak_mat_tmp88 + weak_mat_tmp7*weak_mat_tmp86);
    const s_t weak_mat_tmp106 = -weak_mat_tmp4*weak_mat_tmp9 + weak_mat_tmp7;
    const s_t weak_mat_tmp107 = weak_mat_tmp0*weak_mat_tmp9;
    const s_t weak_mat_tmp108 = weak_mat_tmp4*weak_mat_tmp90;
    const s_t weak_mat_tmp109 = weak_mat_tmp4*weak_mat_tmp92;
    const s_t weak_mat_tmp110 = -weak_mat_tmp106;
    const s_t weak_mat_tmp111 = -weak_mat_tmp108 + weak_mat_tmp109 + weak_mat_tmp110*weak_mat_tmp19 + weak_mat_tmp21*(weak_mat_tmp107*weak_mat_tmp88 + weak_mat_tmp8*weak_mat_tmp86);
    const s_t weak_mat_tmp112 = weak_mat_tmp12*weak_mat_tmp52;
    const s_t weak_mat_tmp113 = weak_mat_tmp18*weak_mat_tmp52;
    const s_t weak_mat_tmp114 = weak_mat_tmp113*weak_mat_tmp17;
    const s_t weak_mat_tmp115 = s_t(2)*weak_mat_tmp39;
    const s_t weak_mat_tmp116 = weak_mat_tmp113*weak_mat_tmp95 + weak_mat_tmp21*(eta_s*(weak_mat_tmp115 + weak_mat_tmp37 + weak_mat_tmp40) + weak_mat_tmp115*weak_mat_tmp22);
    const s_t weak_mat_tmp117 = s_t(2)*weak_mat_tmp30;
    const s_t weak_mat_tmp118 = weak_mat_tmp104*weak_mat_tmp113 + weak_mat_tmp21*(eta_s*(weak_mat_tmp117 + weak_mat_tmp25 + weak_mat_tmp28) + weak_mat_tmp117*weak_mat_tmp22);
    const s_t weak_mat_tmp119 = gu[2]*weak_mat_tmp29;
    const s_t weak_mat_tmp120 = weak_mat_tmp50*(gu[1]*gu[2]*weak_mat_tmp46 + gu[5]*weak_mat_tmp4*weak_mat_tmp46 + ((s_t(1) / s_t(2)))*kv_rate_offset_qp[5] + weak_mat_tmp0*weak_mat_tmp47);
    const s_t weak_mat_tmp121 = weak_mat_tmp113*weak_mat_tmp55 + weak_mat_tmp21*(eta_s*(weak_mat_tmp119 + weak_mat_tmp120) + weak_mat_tmp119*weak_mat_tmp45);
    const s_t weak_mat_tmp122 = s_t(2)*weak_mat_tmp67;
    const s_t weak_mat_tmp123 = weak_mat_tmp50*weak_mat_tmp76;
    const s_t weak_mat_tmp124 = gu[6]*weak_mat_tmp90;
    const s_t weak_mat_tmp125 = gu[6]*weak_mat_tmp92;
    const s_t weak_mat_tmp126 = weak_mat_tmp113*weak_mat_tmp83 - weak_mat_tmp124 + weak_mat_tmp125 + weak_mat_tmp21*(weak_mat_tmp33*weak_mat_tmp88 + weak_mat_tmp34*weak_mat_tmp86);
    const s_t weak_mat_tmp127 = weak_mat_tmp113*weak_mat_tmp35 + weak_mat_tmp21*(weak_mat_tmp81*weak_mat_tmp88 + weak_mat_tmp82*weak_mat_tmp86) - weak_mat_tmp97 + weak_mat_tmp98;
    const s_t weak_mat_tmp128 = weak_mat_tmp102 - weak_mat_tmp103 + weak_mat_tmp113*weak_mat_tmp31 + weak_mat_tmp21*(weak_mat_tmp101*weak_mat_tmp86 + weak_mat_tmp7*weak_mat_tmp88);
    const s_t weak_mat_tmp129 = gu[2]*gu[7];
    const s_t weak_mat_tmp130 = gu[3]*weak_mat_tmp90;
    const s_t weak_mat_tmp131 = gu[3]*weak_mat_tmp92;
    const s_t weak_mat_tmp132 = weak_mat_tmp110*weak_mat_tmp113 + weak_mat_tmp130 - weak_mat_tmp131 + weak_mat_tmp21*(weak_mat_tmp1*weak_mat_tmp88 + weak_mat_tmp129*weak_mat_tmp86);
    const s_t weak_mat_tmp133 = weak_mat_tmp12*weak_mat_tmp55;
    const s_t weak_mat_tmp134 = weak_mat_tmp18*weak_mat_tmp55;
    const s_t weak_mat_tmp135 = weak_mat_tmp134*weak_mat_tmp17;
    const s_t weak_mat_tmp136 = s_t(2)*weak_mat_tmp28;
    const s_t weak_mat_tmp137 = weak_mat_tmp134*weak_mat_tmp83 + weak_mat_tmp21*(eta_s*(weak_mat_tmp136 + weak_mat_tmp25 + weak_mat_tmp30) + weak_mat_tmp136*weak_mat_tmp22);
    const s_t weak_mat_tmp138 = s_t(2)*weak_mat_tmp40;
    const s_t weak_mat_tmp139 = weak_mat_tmp110*weak_mat_tmp134 + weak_mat_tmp21*(eta_s*(weak_mat_tmp138 + weak_mat_tmp37 + weak_mat_tmp39) + weak_mat_tmp138*weak_mat_tmp22);
    const s_t weak_mat_tmp140 = s_t(2)*weak_mat_tmp69;
    const s_t weak_mat_tmp141 = weak_mat_tmp50*weak_mat_tmp79;
    const s_t weak_mat_tmp142 = weak_mat_tmp134*weak_mat_tmp31 + weak_mat_tmp21*(weak_mat_tmp85*weak_mat_tmp88 + weak_mat_tmp86*weak_mat_tmp87) - weak_mat_tmp91 + weak_mat_tmp93;
    const s_t weak_mat_tmp143 = -weak_mat_tmp130 + weak_mat_tmp131 + weak_mat_tmp134*weak_mat_tmp95 + weak_mat_tmp21*(weak_mat_tmp1*weak_mat_tmp86 + weak_mat_tmp129*weak_mat_tmp88);
    const s_t weak_mat_tmp144 = weak_mat_tmp104*weak_mat_tmp134 + weak_mat_tmp124 - weak_mat_tmp125 + weak_mat_tmp21*(weak_mat_tmp33*weak_mat_tmp86 + weak_mat_tmp34*weak_mat_tmp88);
    const s_t weak_mat_tmp145 = weak_mat_tmp108 - weak_mat_tmp109 + weak_mat_tmp134*weak_mat_tmp35 + weak_mat_tmp21*(weak_mat_tmp107*weak_mat_tmp86 + weak_mat_tmp8*weak_mat_tmp88);
    const s_t weak_mat_tmp146 = weak_mat_tmp12*weak_mat_tmp31;
    const s_t weak_mat_tmp147 = weak_mat_tmp18*weak_mat_tmp31;
    const s_t weak_mat_tmp148 = weak_mat_tmp147*weak_mat_tmp17;
    const s_t weak_mat_tmp149 = gu[3]*weak_mat_tmp23;
    const s_t weak_mat_tmp150 = gu[6]*weak_mat_tmp149;
    const s_t weak_mat_tmp151 = s_t(2)*weak_mat_tmp150;
    const s_t weak_mat_tmp152 = gu[5]*weak_mat_tmp23;
    const s_t weak_mat_tmp153 = weak_mat_tmp0*weak_mat_tmp152;
    const s_t weak_mat_tmp154 = gu[7]*weak_mat_tmp23;
    const s_t weak_mat_tmp155 = weak_mat_tmp154*weak_mat_tmp4;
    const s_t weak_mat_tmp156 = weak_mat_tmp147*weak_mat_tmp35 + weak_mat_tmp21*(eta_s*(weak_mat_tmp151 + weak_mat_tmp153 + weak_mat_tmp155) + weak_mat_tmp151*weak_mat_tmp22);
    const s_t weak_mat_tmp157 = gu[5]*weak_mat_tmp149;
    const s_t weak_mat_tmp158 = weak_mat_tmp147*weak_mat_tmp83 + weak_mat_tmp21*(eta_s*(weak_mat_tmp157 + weak_mat_tmp59) + weak_mat_tmp157*weak_mat_tmp45);
    const s_t weak_mat_tmp159 = weak_mat_tmp149*weak_mat_tmp4;
    const s_t weak_mat_tmp160 = weak_mat_tmp104*weak_mat_tmp147 + weak_mat_tmp21*(eta_s*(weak_mat_tmp159 + weak_mat_tmp51) + weak_mat_tmp159*weak_mat_tmp45);
    const s_t weak_mat_tmp161 = weak_mat_tmp23*weak_mat_tmp70;
    const s_t weak_mat_tmp162 = s_t(2)*weak_mat_tmp161;
    const s_t weak_mat_tmp163 = weak_mat_tmp23*weak_mat_tmp77;
    const s_t weak_mat_tmp164 = weak_mat_tmp23*weak_mat_tmp75;
    const s_t weak_mat_tmp165 = gu[2]*weak_mat_tmp90;
    const s_t weak_mat_tmp166 = gu[2]*weak_mat_tmp92;
    const s_t weak_mat_tmp167 = weak_mat_tmp147*weak_mat_tmp95 - weak_mat_tmp165 + weak_mat_tmp166 + weak_mat_tmp21*(weak_mat_tmp16*weak_mat_tmp88 + weak_mat_tmp54*weak_mat_tmp86);
    const s_t weak_mat_tmp168 = gu[1]*weak_mat_tmp90;
    const s_t weak_mat_tmp169 = gu[1]*weak_mat_tmp92;
    const s_t weak_mat_tmp170 = weak_mat_tmp110*weak_mat_tmp147 + weak_mat_tmp168 - weak_mat_tmp169 + weak_mat_tmp21*(weak_mat_tmp15*weak_mat_tmp86 + weak_mat_tmp42*weak_mat_tmp88);
    const s_t weak_mat_tmp171 = weak_mat_tmp104*weak_mat_tmp12;
    const s_t weak_mat_tmp172 = weak_mat_tmp104*weak_mat_tmp18;
    const s_t weak_mat_tmp173 = weak_mat_tmp17*weak_mat_tmp172;
    const s_t weak_mat_tmp174 = s_t(2)*weak_mat_tmp155;
    const s_t weak_mat_tmp175 = weak_mat_tmp172*weak_mat_tmp95 + weak_mat_tmp21*(eta_s*(weak_mat_tmp150 + weak_mat_tmp153 + weak_mat_tmp174) + weak_mat_tmp174*weak_mat_tmp22);
    const s_t weak_mat_tmp176 = weak_mat_tmp152*weak_mat_tmp4;
    const s_t weak_mat_tmp177 = weak_mat_tmp172*weak_mat_tmp83 + weak_mat_tmp21*(eta_s*(weak_mat_tmp120 + weak_mat_tmp176) + weak_mat_tmp176*weak_mat_tmp45);
    const s_t weak_mat_tmp178 = s_t(2)*weak_mat_tmp164;
    const s_t weak_mat_tmp179 = weak_mat_tmp165 - weak_mat_tmp166 + weak_mat_tmp172*weak_mat_tmp35 + weak_mat_tmp21*(weak_mat_tmp16*weak_mat_tmp86 + weak_mat_tmp54*weak_mat_tmp88);
    const s_t weak_mat_tmp180 = weak_mat_tmp0*weak_mat_tmp4;
    const s_t weak_mat_tmp181 = weak_mat_tmp9*weak_mat_tmp90;
    const s_t weak_mat_tmp182 = weak_mat_tmp9*weak_mat_tmp92;
    const s_t weak_mat_tmp183 = weak_mat_tmp110*weak_mat_tmp172 - weak_mat_tmp181 + weak_mat_tmp182 + weak_mat_tmp21*(weak_mat_tmp180*weak_mat_tmp88 + weak_mat_tmp3*weak_mat_tmp86);
    const s_t weak_mat_tmp184 = weak_mat_tmp12*weak_mat_tmp83;
    const s_t weak_mat_tmp185 = weak_mat_tmp18*weak_mat_tmp83;
    const s_t weak_mat_tmp186 = weak_mat_tmp17*weak_mat_tmp185;
    const s_t weak_mat_tmp187 = s_t(2)*weak_mat_tmp153;
    const s_t weak_mat_tmp188 = weak_mat_tmp110*weak_mat_tmp185 + weak_mat_tmp21*(eta_s*(weak_mat_tmp150 + weak_mat_tmp155 + weak_mat_tmp187) + weak_mat_tmp187*weak_mat_tmp22);
    const s_t weak_mat_tmp189 = s_t(2)*weak_mat_tmp163;
    const s_t weak_mat_tmp190 = -weak_mat_tmp168 + weak_mat_tmp169 + weak_mat_tmp185*weak_mat_tmp35 + weak_mat_tmp21*(weak_mat_tmp15*weak_mat_tmp88 + weak_mat_tmp42*weak_mat_tmp86);
    const s_t weak_mat_tmp191 = weak_mat_tmp181 - weak_mat_tmp182 + weak_mat_tmp185*weak_mat_tmp95 + weak_mat_tmp21*(weak_mat_tmp180*weak_mat_tmp86 + weak_mat_tmp3*weak_mat_tmp88);
    const s_t weak_mat_tmp192 = weak_mat_tmp12*weak_mat_tmp35;
    const s_t weak_mat_tmp193 = weak_mat_tmp18*weak_mat_tmp35;
    const s_t weak_mat_tmp194 = weak_mat_tmp17*weak_mat_tmp193;
    const s_t weak_mat_tmp195 = gu[6]*weak_mat_tmp154;
    const s_t weak_mat_tmp196 = weak_mat_tmp193*weak_mat_tmp95 + weak_mat_tmp21*(eta_s*(weak_mat_tmp195 + weak_mat_tmp51) + weak_mat_tmp195*weak_mat_tmp45);
    const s_t weak_mat_tmp197 = weak_mat_tmp23*weak_mat_tmp58;
    const s_t weak_mat_tmp198 = weak_mat_tmp110*weak_mat_tmp193 + weak_mat_tmp21*(eta_s*(weak_mat_tmp197 + weak_mat_tmp59) + weak_mat_tmp197*weak_mat_tmp45);
    const s_t weak_mat_tmp199 = weak_mat_tmp23*weak_mat_tmp71;
    const s_t weak_mat_tmp200 = s_t(2)*weak_mat_tmp199;
    const s_t weak_mat_tmp201 = weak_mat_tmp23*weak_mat_tmp74;
    const s_t weak_mat_tmp202 = weak_mat_tmp23*weak_mat_tmp78;
    const s_t weak_mat_tmp203 = weak_mat_tmp12*weak_mat_tmp95;
    const s_t weak_mat_tmp204 = weak_mat_tmp18*weak_mat_tmp95;
    const s_t weak_mat_tmp205 = weak_mat_tmp17*weak_mat_tmp204;
    const s_t weak_mat_tmp206 = weak_mat_tmp0*weak_mat_tmp154;
    const s_t weak_mat_tmp207 = weak_mat_tmp110*weak_mat_tmp204 + weak_mat_tmp21*(eta_s*(weak_mat_tmp120 + weak_mat_tmp206) + weak_mat_tmp206*weak_mat_tmp45);
    const s_t weak_mat_tmp208 = s_t(2)*weak_mat_tmp201;
    const s_t weak_mat_tmp209 = weak_mat_tmp110*weak_mat_tmp12;
    const s_t weak_mat_tmp210 = weak_mat_tmp110*weak_mat_tmp62;
    const s_t weak_mat_tmp211 = s_t(2)*weak_mat_tmp202;
    const s_t material0 = trial_grad[0]*(mu - weak_mat_tmp12*weak_mat_tmp61 + weak_mat_tmp18*pow_2(weak_mat_tmp6) + weak_mat_tmp21*(eta_s*(weak_mat_tmp65 + weak_mat_tmp67 + weak_mat_tmp69 + weak_mat_tmp73) + weak_mat_tmp22*weak_mat_tmp65 + weak_mat_tmp80) + weak_mat_tmp61*weak_mat_tmp62) + trial_grad[1]*(-weak_mat_tmp13*weak_mat_tmp43 + weak_mat_tmp20*weak_mat_tmp43 + weak_mat_tmp53) + trial_grad[2]*(-weak_mat_tmp13*weak_mat_tmp56 + weak_mat_tmp20*weak_mat_tmp56 + weak_mat_tmp60) + trial_grad[3]*(-weak_mat_tmp13*weak_mat_tmp2 + weak_mat_tmp2*weak_mat_tmp20 + weak_mat_tmp32) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp13 + weak_mat_tmp100*weak_mat_tmp20 + weak_mat_tmp105) + trial_grad[5]*(-weak_mat_tmp13*weak_mat_tmp84 + weak_mat_tmp20*weak_mat_tmp84 + weak_mat_tmp94) + trial_grad[6]*(-weak_mat_tmp13*weak_mat_tmp36 + weak_mat_tmp20*weak_mat_tmp36 + weak_mat_tmp41) + trial_grad[7]*(-weak_mat_tmp13*weak_mat_tmp96 + weak_mat_tmp20*weak_mat_tmp96 + weak_mat_tmp99) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp13 + weak_mat_tmp106*weak_mat_tmp20 + weak_mat_tmp111);
    const s_t material1 = trial_grad[0]*(-weak_mat_tmp112*weak_mat_tmp5 + weak_mat_tmp114*weak_mat_tmp5 + weak_mat_tmp53) + trial_grad[1]*(mu - weak_mat_tmp112*weak_mat_tmp43 + weak_mat_tmp114*weak_mat_tmp43 + weak_mat_tmp18*pow_2(weak_mat_tmp52) + weak_mat_tmp21*(eta_s*(weak_mat_tmp122 + weak_mat_tmp123 + weak_mat_tmp64 + weak_mat_tmp69) + weak_mat_tmp122*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[2]*(-weak_mat_tmp112*weak_mat_tmp56 + weak_mat_tmp114*weak_mat_tmp56 + weak_mat_tmp121) + trial_grad[3]*(-weak_mat_tmp112*weak_mat_tmp2 + weak_mat_tmp114*weak_mat_tmp2 + weak_mat_tmp128) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp112 + weak_mat_tmp100*weak_mat_tmp114 + weak_mat_tmp118) + trial_grad[5]*(-weak_mat_tmp112*weak_mat_tmp84 + weak_mat_tmp114*weak_mat_tmp84 + weak_mat_tmp126) + trial_grad[6]*(-weak_mat_tmp112*weak_mat_tmp36 + weak_mat_tmp114*weak_mat_tmp36 + weak_mat_tmp127) + trial_grad[7]*(-weak_mat_tmp112*weak_mat_tmp96 + weak_mat_tmp114*weak_mat_tmp96 + weak_mat_tmp116) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp112 + weak_mat_tmp106*weak_mat_tmp114 + weak_mat_tmp132);
    const s_t material2 = trial_grad[0]*(-weak_mat_tmp133*weak_mat_tmp5 + weak_mat_tmp135*weak_mat_tmp5 + weak_mat_tmp60) + trial_grad[1]*(weak_mat_tmp121 - weak_mat_tmp133*weak_mat_tmp43 + weak_mat_tmp135*weak_mat_tmp43) + trial_grad[2]*(mu - weak_mat_tmp133*weak_mat_tmp56 + weak_mat_tmp135*weak_mat_tmp56 + weak_mat_tmp18*pow_2(weak_mat_tmp55) + weak_mat_tmp21*(eta_s*(weak_mat_tmp140 + weak_mat_tmp141 + weak_mat_tmp64 + weak_mat_tmp67) + weak_mat_tmp140*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[3]*(-weak_mat_tmp133*weak_mat_tmp2 + weak_mat_tmp135*weak_mat_tmp2 + weak_mat_tmp142) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp133 + weak_mat_tmp100*weak_mat_tmp135 + weak_mat_tmp144) + trial_grad[5]*(-weak_mat_tmp133*weak_mat_tmp84 + weak_mat_tmp135*weak_mat_tmp84 + weak_mat_tmp137) + trial_grad[6]*(-weak_mat_tmp133*weak_mat_tmp36 + weak_mat_tmp135*weak_mat_tmp36 + weak_mat_tmp145) + trial_grad[7]*(-weak_mat_tmp133*weak_mat_tmp96 + weak_mat_tmp135*weak_mat_tmp96 + weak_mat_tmp143) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp133 + weak_mat_tmp106*weak_mat_tmp135 + weak_mat_tmp139);
    const s_t material3 = trial_grad[0]*(-weak_mat_tmp146*weak_mat_tmp5 + weak_mat_tmp148*weak_mat_tmp5 + weak_mat_tmp32) + trial_grad[1]*(weak_mat_tmp128 - weak_mat_tmp146*weak_mat_tmp43 + weak_mat_tmp148*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp142 - weak_mat_tmp146*weak_mat_tmp56 + weak_mat_tmp148*weak_mat_tmp56) + trial_grad[3]*(mu - weak_mat_tmp146*weak_mat_tmp2 + weak_mat_tmp148*weak_mat_tmp2 + weak_mat_tmp18*pow_2(weak_mat_tmp31) + weak_mat_tmp21*(eta_s*(weak_mat_tmp162 + weak_mat_tmp163 + weak_mat_tmp164 + weak_mat_tmp73) + weak_mat_tmp162*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp146 + weak_mat_tmp100*weak_mat_tmp148 + weak_mat_tmp160) + trial_grad[5]*(-weak_mat_tmp146*weak_mat_tmp84 + weak_mat_tmp148*weak_mat_tmp84 + weak_mat_tmp158) + trial_grad[6]*(-weak_mat_tmp146*weak_mat_tmp36 + weak_mat_tmp148*weak_mat_tmp36 + weak_mat_tmp156) + trial_grad[7]*(-weak_mat_tmp146*weak_mat_tmp96 + weak_mat_tmp148*weak_mat_tmp96 + weak_mat_tmp167) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp146 + weak_mat_tmp106*weak_mat_tmp148 + weak_mat_tmp170);
    const s_t material4 = trial_grad[0]*(weak_mat_tmp105 - weak_mat_tmp171*weak_mat_tmp5 + weak_mat_tmp173*weak_mat_tmp5) + trial_grad[1]*(weak_mat_tmp118 - weak_mat_tmp171*weak_mat_tmp43 + weak_mat_tmp173*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp144 - weak_mat_tmp171*weak_mat_tmp56 + weak_mat_tmp173*weak_mat_tmp56) + trial_grad[3]*(weak_mat_tmp160 - weak_mat_tmp171*weak_mat_tmp2 + weak_mat_tmp173*weak_mat_tmp2) + trial_grad[4]*(mu - weak_mat_tmp100*weak_mat_tmp171 + weak_mat_tmp100*weak_mat_tmp173 + pow_2(weak_mat_tmp104)*weak_mat_tmp18 + weak_mat_tmp21*(eta_s*(weak_mat_tmp123 + weak_mat_tmp161 + weak_mat_tmp163 + weak_mat_tmp178) + weak_mat_tmp178*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[5]*(-weak_mat_tmp171*weak_mat_tmp84 + weak_mat_tmp173*weak_mat_tmp84 + weak_mat_tmp177) + trial_grad[6]*(-weak_mat_tmp171*weak_mat_tmp36 + weak_mat_tmp173*weak_mat_tmp36 + weak_mat_tmp179) + trial_grad[7]*(-weak_mat_tmp171*weak_mat_tmp96 + weak_mat_tmp173*weak_mat_tmp96 + weak_mat_tmp175) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp171 + weak_mat_tmp106*weak_mat_tmp173 + weak_mat_tmp183);
    const s_t material5 = trial_grad[0]*(-weak_mat_tmp184*weak_mat_tmp5 + weak_mat_tmp186*weak_mat_tmp5 + weak_mat_tmp94) + trial_grad[1]*(weak_mat_tmp126 - weak_mat_tmp184*weak_mat_tmp43 + weak_mat_tmp186*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp137 - weak_mat_tmp184*weak_mat_tmp56 + weak_mat_tmp186*weak_mat_tmp56) + trial_grad[3]*(weak_mat_tmp158 - weak_mat_tmp184*weak_mat_tmp2 + weak_mat_tmp186*weak_mat_tmp2) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp184 + weak_mat_tmp100*weak_mat_tmp186 + weak_mat_tmp177) + trial_grad[5]*(mu + weak_mat_tmp18*pow_2(weak_mat_tmp83) - weak_mat_tmp184*weak_mat_tmp84 + weak_mat_tmp186*weak_mat_tmp84 + weak_mat_tmp21*(eta_s*(weak_mat_tmp141 + weak_mat_tmp161 + weak_mat_tmp164 + weak_mat_tmp189) + weak_mat_tmp189*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[6]*(-weak_mat_tmp184*weak_mat_tmp36 + weak_mat_tmp186*weak_mat_tmp36 + weak_mat_tmp190) + trial_grad[7]*(-weak_mat_tmp184*weak_mat_tmp96 + weak_mat_tmp186*weak_mat_tmp96 + weak_mat_tmp191) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp184 + weak_mat_tmp106*weak_mat_tmp186 + weak_mat_tmp188);
    const s_t material6 = trial_grad[0]*(-weak_mat_tmp192*weak_mat_tmp5 + weak_mat_tmp194*weak_mat_tmp5 + weak_mat_tmp41) + trial_grad[1]*(weak_mat_tmp127 - weak_mat_tmp192*weak_mat_tmp43 + weak_mat_tmp194*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp145 - weak_mat_tmp192*weak_mat_tmp56 + weak_mat_tmp194*weak_mat_tmp56) + trial_grad[3]*(weak_mat_tmp156 - weak_mat_tmp192*weak_mat_tmp2 + weak_mat_tmp194*weak_mat_tmp2) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp192 + weak_mat_tmp100*weak_mat_tmp194 + weak_mat_tmp179) + trial_grad[5]*(weak_mat_tmp190 - weak_mat_tmp192*weak_mat_tmp84 + weak_mat_tmp194*weak_mat_tmp84) + trial_grad[6]*(mu + weak_mat_tmp18*pow_2(weak_mat_tmp35) - weak_mat_tmp192*weak_mat_tmp36 + weak_mat_tmp194*weak_mat_tmp36 + weak_mat_tmp21*(eta_s*(weak_mat_tmp200 + weak_mat_tmp201 + weak_mat_tmp202 + weak_mat_tmp73) + weak_mat_tmp200*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[7]*(-weak_mat_tmp192*weak_mat_tmp96 + weak_mat_tmp194*weak_mat_tmp96 + weak_mat_tmp196) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp192 + weak_mat_tmp106*weak_mat_tmp194 + weak_mat_tmp198);
    const s_t material7 = trial_grad[0]*(-weak_mat_tmp203*weak_mat_tmp5 + weak_mat_tmp205*weak_mat_tmp5 + weak_mat_tmp99) + trial_grad[1]*(weak_mat_tmp116 - weak_mat_tmp203*weak_mat_tmp43 + weak_mat_tmp205*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp143 - weak_mat_tmp203*weak_mat_tmp56 + weak_mat_tmp205*weak_mat_tmp56) + trial_grad[3]*(weak_mat_tmp167 - weak_mat_tmp2*weak_mat_tmp203 + weak_mat_tmp2*weak_mat_tmp205) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp203 + weak_mat_tmp100*weak_mat_tmp205 + weak_mat_tmp175) + trial_grad[5]*(weak_mat_tmp191 - weak_mat_tmp203*weak_mat_tmp84 + weak_mat_tmp205*weak_mat_tmp84) + trial_grad[6]*(weak_mat_tmp196 - weak_mat_tmp203*weak_mat_tmp36 + weak_mat_tmp205*weak_mat_tmp36) + trial_grad[7]*(mu + weak_mat_tmp18*pow_2(weak_mat_tmp95) - weak_mat_tmp203*weak_mat_tmp96 + weak_mat_tmp205*weak_mat_tmp96 + weak_mat_tmp21*(eta_s*(weak_mat_tmp123 + weak_mat_tmp199 + weak_mat_tmp202 + weak_mat_tmp208) + weak_mat_tmp208*weak_mat_tmp22 + weak_mat_tmp80)) + trial_grad[8]*(-weak_mat_tmp106*weak_mat_tmp203 + weak_mat_tmp106*weak_mat_tmp205 + weak_mat_tmp207);
    const s_t material8 = trial_grad[0]*(weak_mat_tmp111 - weak_mat_tmp209*weak_mat_tmp5 + weak_mat_tmp210*weak_mat_tmp5) + trial_grad[1]*(weak_mat_tmp132 - weak_mat_tmp209*weak_mat_tmp43 + weak_mat_tmp210*weak_mat_tmp43) + trial_grad[2]*(weak_mat_tmp139 - weak_mat_tmp209*weak_mat_tmp56 + weak_mat_tmp210*weak_mat_tmp56) + trial_grad[3]*(weak_mat_tmp170 - weak_mat_tmp2*weak_mat_tmp209 + weak_mat_tmp2*weak_mat_tmp210) + trial_grad[4]*(-weak_mat_tmp100*weak_mat_tmp209 + weak_mat_tmp100*weak_mat_tmp210 + weak_mat_tmp183) + trial_grad[5]*(weak_mat_tmp188 - weak_mat_tmp209*weak_mat_tmp84 + weak_mat_tmp210*weak_mat_tmp84) + trial_grad[6]*(weak_mat_tmp198 - weak_mat_tmp209*weak_mat_tmp36 + weak_mat_tmp210*weak_mat_tmp36) + trial_grad[7]*(weak_mat_tmp207 - weak_mat_tmp209*weak_mat_tmp96 + weak_mat_tmp210*weak_mat_tmp96) + trial_grad[8]*(mu - weak_mat_tmp106*weak_mat_tmp209 + weak_mat_tmp106*weak_mat_tmp210 + pow_2(weak_mat_tmp110)*weak_mat_tmp18 + weak_mat_tmp21*(eta_s*(weak_mat_tmp141 + weak_mat_tmp199 + weak_mat_tmp201 + weak_mat_tmp211) + weak_mat_tmp211*weak_mat_tmp22 + weak_mat_tmp80));
      loperand0[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      loperand3[lane] = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
      loperand4[lane] = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
      loperand5[lane] = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
      loperand6[lane] = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
      loperand7[lane] = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
      loperand8[lane] = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
    }
  }
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[3 * NQ * VS], out_streams, 1);
  tensor_test<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, &loperand_q[6 * NQ * VS], out_streams, 2);
}

} // namespace codegen
} // namespace sfem

#endif
