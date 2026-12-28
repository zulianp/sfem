#ifndef STABLE_NEOHOOKEAN_D3_SIMPLEX_LOCAL_HPP
#define STABLE_NEOHOOKEAN_D3_SIMPLEX_LOCAL_HPP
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
static SFEM_INLINE void stable_neohookean_d3_simplex_objective_at_state_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t gu_ref4_values[VS];
      s_t gu_ref5_values[VS];
      s_t gu_ref6_values[VS];
      s_t gu_ref7_values[VS];
      s_t gu_ref8_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
        gu_ref4_values[lane] = s_t(0);
        gu_ref5_values[lane] = s_t(0);
        gu_ref6_values[lane] = s_t(0);
        gu_ref7_values[lane] = s_t(0);
        gu_ref8_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
          gu_ref3_values[lane] += u_shape1[lane] * gref0;
          gu_ref4_values[lane] += u_shape1[lane] * gref1;
          gu_ref5_values[lane] += u_shape1[lane] * gref2;
          gu_ref6_values[lane] += u_shape2[lane] * gref0;
          gu_ref7_values[lane] += u_shape2[lane] * gref1;
          gu_ref8_values[lane] += u_shape2[lane] * gref2;
        }
      }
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
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t gu_ref4 = gu_ref4_values[lane];
      const s_t gu_ref5 = gu_ref5_values[lane];
      const s_t gu_ref6 = gu_ref6_values[lane];
      const s_t gu_ref7 = gu_ref7_values[lane];
      const s_t gu_ref8 = gu_ref8_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
    const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
    const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
    const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
    const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
    const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t weak_obj_tmp0 = gu0*gu4;
    const s_t weak_obj_tmp1 = gu1*gu3;
    const s_t weak_obj_tmp2 = gu2*gu6;
    const s_t weak_obj_tmp3 = gu5*gu7;
    const s_t weak_obj_tmp4 = gu0*gu8 - gu0*weak_obj_tmp3 + gu0 + gu1*gu5*gu6 + gu2*gu3*gu7 + gu4*gu8 - gu4*weak_obj_tmp2 + gu4 + gu8*weak_obj_tmp0 - gu8*weak_obj_tmp1 + gu8 + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu1) + pow_2(gu2) + pow_2(gu3) + pow_2(gu4) + s_t(2)*gu4 + pow_2(gu5) + pow_2(gu6) + pow_2(gu7) + pow_2(gu8) + s_t(2)*gu8));
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_objective_block(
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
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    stable_neohookean_d3_simplex_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, grad_ref_x, grad_ref_y, grad_ref_z, q_weight, lmbda, mu, u_streams, value);
    return;
  }
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t grad_h_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t grad_h_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t grad_h_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t grad_h_ref3_values[VS];
      s_t gu_ref4_values[VS];
      s_t grad_h_ref4_values[VS];
      s_t gu_ref5_values[VS];
      s_t grad_h_ref5_values[VS];
      s_t gu_ref6_values[VS];
      s_t grad_h_ref6_values[VS];
      s_t gu_ref7_values[VS];
      s_t grad_h_ref7_values[VS];
      s_t gu_ref8_values[VS];
      s_t grad_h_ref8_values[VS];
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
        gu_ref4_values[lane] = s_t(0);
        grad_h_ref4_values[lane] = s_t(0);
        gu_ref5_values[lane] = s_t(0);
        grad_h_ref5_values[lane] = s_t(0);
        gu_ref6_values[lane] = s_t(0);
        grad_h_ref6_values[lane] = s_t(0);
        gu_ref7_values[lane] = s_t(0);
        grad_h_ref7_values[lane] = s_t(0);
        gu_ref8_values[lane] = s_t(0);
        grad_h_ref8_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        const s_t *const RSTR h_shape0 = h_streams[3 * shape];
        const s_t *const RSTR h_shape1 = h_streams[3 * shape + 1];
        const s_t *const RSTR h_shape2 = h_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
          grad_h_ref2_values[lane] += h_shape0[lane] * gref2;
          gu_ref3_values[lane] += u_shape1[lane] * gref0;
          grad_h_ref3_values[lane] += h_shape1[lane] * gref0;
          gu_ref4_values[lane] += u_shape1[lane] * gref1;
          grad_h_ref4_values[lane] += h_shape1[lane] * gref1;
          gu_ref5_values[lane] += u_shape1[lane] * gref2;
          grad_h_ref5_values[lane] += h_shape1[lane] * gref2;
          gu_ref6_values[lane] += u_shape2[lane] * gref0;
          grad_h_ref6_values[lane] += h_shape2[lane] * gref0;
          gu_ref7_values[lane] += u_shape2[lane] * gref1;
          grad_h_ref7_values[lane] += h_shape2[lane] * gref1;
          gu_ref8_values[lane] += u_shape2[lane] * gref2;
          grad_h_ref8_values[lane] += h_shape2[lane] * gref2;
        }
      }
      s_t gu_base_v[9 * VS];
      s_t trial_grad_v[9 * VS];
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
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t grad_h_ref0 = grad_h_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t grad_h_ref1 = grad_h_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t grad_h_ref2 = grad_h_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t grad_h_ref3 = grad_h_ref3_values[lane];
      const s_t gu_ref4 = gu_ref4_values[lane];
      const s_t grad_h_ref4 = grad_h_ref4_values[lane];
      const s_t gu_ref5 = gu_ref5_values[lane];
      const s_t grad_h_ref5 = grad_h_ref5_values[lane];
      const s_t gu_ref6 = gu_ref6_values[lane];
      const s_t grad_h_ref6 = grad_h_ref6_values[lane];
      const s_t gu_ref7 = gu_ref7_values[lane];
      const s_t grad_h_ref7 = grad_h_ref7_values[lane];
      const s_t gu_ref8 = gu_ref8_values[lane];
      const s_t grad_h_ref8 = grad_h_ref8_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
    gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
    gu_base_v[2 * VS + lane] = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    trial_grad_v[2 * VS + lane] = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
    gu_base_v[3 * VS + lane] = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
    trial_grad_v[3 * VS + lane] = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
    gu_base_v[4 * VS + lane] = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
    trial_grad_v[4 * VS + lane] = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
    gu_base_v[5 * VS + lane] = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
    trial_grad_v[5 * VS + lane] = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
    gu_base_v[6 * VS + lane] = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
    trial_grad_v[6 * VS + lane] = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
    gu_base_v[7 * VS + lane] = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
    trial_grad_v[7 * VS + lane] = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
    gu_base_v[8 * VS + lane] = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    trial_grad_v[8 * VS + lane] = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t goff = q * geometry_stride + lane;
          const s_t det_lane0 = det0[goff];
          const s_t gu0 = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
          const s_t gu1 = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
          const s_t gu2 = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
          const s_t gu3 = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
          const s_t gu4 = gu_base_v[4 * VS + lane] + alpha * trial_grad_v[4 * VS + lane];
          const s_t gu5 = gu_base_v[5 * VS + lane] + alpha * trial_grad_v[5 * VS + lane];
          const s_t gu6 = gu_base_v[6 * VS + lane] + alpha * trial_grad_v[6 * VS + lane];
          const s_t gu7 = gu_base_v[7 * VS + lane] + alpha * trial_grad_v[7 * VS + lane];
          const s_t gu8 = gu_base_v[8 * VS + lane] + alpha * trial_grad_v[8 * VS + lane];
    const s_t weak_obj_tmp0 = gu0*gu4;
    const s_t weak_obj_tmp1 = gu1*gu3;
    const s_t weak_obj_tmp2 = gu2*gu6;
    const s_t weak_obj_tmp3 = gu5*gu7;
    const s_t weak_obj_tmp4 = gu0*gu8 - gu0*weak_obj_tmp3 + gu0 + gu1*gu5*gu6 + gu2*gu3*gu7 + gu4*gu8 - gu4*weak_obj_tmp2 + gu4 + gu8*weak_obj_tmp0 - gu8*weak_obj_tmp1 + gu8 + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu1) + pow_2(gu2) + pow_2(gu3) + pow_2(gu4) + s_t(2)*gu4 + pow_2(gu5) + pow_2(gu6) + pow_2(gu7) + pow_2(gu8) + s_t(2)*gu8));
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_tet4_objective_at_state_block(
        const int ne,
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
        s_t *const RSTR value
) {
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(6));
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t weak_obj_tmp0 = gu0*gu4;
    const s_t weak_obj_tmp1 = gu1*gu3;
    const s_t weak_obj_tmp2 = gu2*gu6;
    const s_t weak_obj_tmp3 = gu5*gu7;
    const s_t weak_obj_tmp4 = gu0*gu8 - gu0*weak_obj_tmp3 + gu0 + gu1*gu5*gu6 + gu2*gu3*gu7 + gu4*gu8 - gu4*weak_obj_tmp2 + gu4 + gu8*weak_obj_tmp0 - gu8*weak_obj_tmp1 + gu8 + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu1) + pow_2(gu2) + pow_2(gu3) + pow_2(gu4) + s_t(2)*gu4 + pow_2(gu5) + pow_2(gu6) + pow_2(gu7) + pow_2(gu8) + s_t(2)*gu8));
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_tet4_objective_block(
        const int ne,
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
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    stable_neohookean_d3_simplex_tet4_objective_at_state_block<s_t, NS, VS>(ne, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, lmbda, mu, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(6));
      s_t gu_base_v[9 * VS];
      s_t trial_grad_v[9 * VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t grad_h_ref2 = -(h_streams[0][lane]) + h_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t grad_h_ref3 = -(h_streams[1][lane]) + h_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t grad_h_ref4 = -(h_streams[1][lane]) + h_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t grad_h_ref5 = -(h_streams[1][lane]) + h_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t grad_h_ref6 = -(h_streams[2][lane]) + h_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t grad_h_ref7 = -(h_streams[2][lane]) + h_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
      const s_t grad_h_ref8 = -(h_streams[2][lane]) + h_streams[11][lane];
      const s_t idet = s_t(1) / det_lane0;
      gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
      gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
      gu_base_v[2 * VS + lane] = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      trial_grad_v[2 * VS + lane] = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
      gu_base_v[3 * VS + lane] = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      trial_grad_v[3 * VS + lane] = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
      gu_base_v[4 * VS + lane] = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      trial_grad_v[4 * VS + lane] = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
      gu_base_v[5 * VS + lane] = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      trial_grad_v[5 * VS + lane] = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
      gu_base_v[6 * VS + lane] = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      trial_grad_v[6 * VS + lane] = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
      gu_base_v[7 * VS + lane] = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      trial_grad_v[7 * VS + lane] = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
      gu_base_v[8 * VS + lane] = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      trial_grad_v[8 * VS + lane] = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t goff = lane;
          const s_t det_lane0 = det0[goff];
          const s_t gu0 = gu_base_v[0 * VS + lane] + alpha * trial_grad_v[0 * VS + lane];
          const s_t gu1 = gu_base_v[1 * VS + lane] + alpha * trial_grad_v[1 * VS + lane];
          const s_t gu2 = gu_base_v[2 * VS + lane] + alpha * trial_grad_v[2 * VS + lane];
          const s_t gu3 = gu_base_v[3 * VS + lane] + alpha * trial_grad_v[3 * VS + lane];
          const s_t gu4 = gu_base_v[4 * VS + lane] + alpha * trial_grad_v[4 * VS + lane];
          const s_t gu5 = gu_base_v[5 * VS + lane] + alpha * trial_grad_v[5 * VS + lane];
          const s_t gu6 = gu_base_v[6 * VS + lane] + alpha * trial_grad_v[6 * VS + lane];
          const s_t gu7 = gu_base_v[7 * VS + lane] + alpha * trial_grad_v[7 * VS + lane];
          const s_t gu8 = gu_base_v[8 * VS + lane] + alpha * trial_grad_v[8 * VS + lane];
    const s_t weak_obj_tmp0 = gu0*gu4;
    const s_t weak_obj_tmp1 = gu1*gu3;
    const s_t weak_obj_tmp2 = gu2*gu6;
    const s_t weak_obj_tmp3 = gu5*gu7;
    const s_t weak_obj_tmp4 = gu0*gu8 - gu0*weak_obj_tmp3 + gu0 + gu1*gu5*gu6 + gu2*gu3*gu7 + gu4*gu8 - gu4*weak_obj_tmp2 + gu4 + gu8*weak_obj_tmp0 - gu8*weak_obj_tmp1 + gu8 + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu0) + s_t(2)*gu0 + pow_2(gu1) + pow_2(gu2) + pow_2(gu3) + pow_2(gu4) + s_t(2)*gu4 + pow_2(gu5) + pow_2(gu6) + pow_2(gu7) + pow_2(gu8) + s_t(2)*gu8));
        }
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_gradient_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t gu_ref4_values[VS];
      s_t gu_ref5_values[VS];
      s_t gu_ref6_values[VS];
      s_t gu_ref7_values[VS];
      s_t gu_ref8_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      s_t loperand3_values[VS];
      s_t loperand4_values[VS];
      s_t loperand5_values[VS];
      s_t loperand6_values[VS];
      s_t loperand7_values[VS];
      s_t loperand8_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        gu_ref3_values[lane] = s_t(0);
        gu_ref4_values[lane] = s_t(0);
        gu_ref5_values[lane] = s_t(0);
        gu_ref6_values[lane] = s_t(0);
        gu_ref7_values[lane] = s_t(0);
        gu_ref8_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
          gu_ref3_values[lane] += u_shape1[lane] * gref0;
          gu_ref4_values[lane] += u_shape1[lane] * gref1;
          gu_ref5_values[lane] += u_shape1[lane] * gref2;
          gu_ref6_values[lane] += u_shape2[lane] * gref0;
          gu_ref7_values[lane] += u_shape2[lane] * gref1;
          gu_ref8_values[lane] += u_shape2[lane] * gref2;
        }
      }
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
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t gu_ref4 = gu_ref4_values[lane];
      const s_t gu_ref5 = gu_ref5_values[lane];
      const s_t gu_ref6 = gu_ref6_values[lane];
      const s_t gu_ref7 = gu_ref7_values[lane];
      const s_t gu_ref8 = gu_ref8_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
    const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
    const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
    const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
    const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
    const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = gu8 + s_t(1);
    const s_t weak_mat_tmp1 = gu4 + s_t(1);
    const s_t weak_mat_tmp2 = -gu1*gu5 + gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp3 = gu0 + s_t(1);
    const s_t weak_mat_tmp4 = -gu2*gu3 + gu5*weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu0*weak_mat_tmp1 + gu4;
    const s_t weak_mat_tmp6 = gu1*gu3;
    const s_t weak_mat_tmp7 = lmbda*(gu6*weak_mat_tmp2 + gu7*weak_mat_tmp4 + gu8*(weak_mat_tmp6 + s_t(-1)) - weak_mat_tmp0*weak_mat_tmp5 + weak_mat_tmp6);
    const s_t weak_mat_tmp8 = mu + weak_mat_tmp7;
    const s_t weak_mat_tmp9 = weak_mat_tmp0*weak_mat_tmp7;
    const s_t material0 = gu5*gu7*weak_mat_tmp8 - mu*(-gu0 + gu4*weak_mat_tmp0 + gu8) - weak_mat_tmp1*weak_mat_tmp9;
    const s_t material1 = gu1*mu + weak_mat_tmp8*(gu3*weak_mat_tmp0 - gu5*gu6);
    const s_t material2 = gu2*mu + weak_mat_tmp8*(-gu3*gu7 + gu6*weak_mat_tmp1);
    const s_t material3 = gu3*mu + weak_mat_tmp8*(gu1*weak_mat_tmp0 - gu2*gu7);
    const s_t material4 = gu2*gu6*weak_mat_tmp8 - mu*(gu0*weak_mat_tmp0 - gu4 + gu8) - weak_mat_tmp3*weak_mat_tmp9;
    const s_t material5 = gu5*mu + weak_mat_tmp8*(-gu1*gu6 + gu7*weak_mat_tmp3);
    const s_t material6 = gu6*mu + weak_mat_tmp2*weak_mat_tmp8;
    const s_t material7 = gu7*mu + weak_mat_tmp4*weak_mat_tmp8;
    const s_t material8 = -mu*(-gu8 + weak_mat_tmp5) - weak_mat_tmp1*weak_mat_tmp3*weak_mat_tmp7 + weak_mat_tmp6*weak_mat_tmp8;
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1_values[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2_values[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      loperand3_values[lane] = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
      loperand4_values[lane] = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
      loperand5_values[lane] = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
      loperand6_values[lane] = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
      loperand7_values[lane] = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
      loperand8_values[lane] = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[3 * shape];
        s_t *const RSTR out_shape1 = out_streams[3 * shape + 1];
        s_t *const RSTR out_shape2 = out_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1 + loperand2_values[lane] * tref2;
          out_shape1[lane] += loperand3_values[lane] * tref0 + loperand4_values[lane] * tref1 + loperand5_values[lane] * tref2;
          out_shape2[lane] += loperand6_values[lane] * tref0 + loperand7_values[lane] * tref1 + loperand8_values[lane] * tref2;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_tet4_gradient_block(
        const int ne,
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
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(6));
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = gu8 + s_t(1);
    const s_t weak_mat_tmp1 = gu4 + s_t(1);
    const s_t weak_mat_tmp2 = -gu1*gu5 + gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp3 = gu0 + s_t(1);
    const s_t weak_mat_tmp4 = -gu2*gu3 + gu5*weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu0*weak_mat_tmp1 + gu4;
    const s_t weak_mat_tmp6 = gu1*gu3;
    const s_t weak_mat_tmp7 = lmbda*(gu6*weak_mat_tmp2 + gu7*weak_mat_tmp4 + gu8*(weak_mat_tmp6 + s_t(-1)) - weak_mat_tmp0*weak_mat_tmp5 + weak_mat_tmp6);
    const s_t weak_mat_tmp8 = mu + weak_mat_tmp7;
    const s_t weak_mat_tmp9 = weak_mat_tmp0*weak_mat_tmp7;
    const s_t material0 = gu5*gu7*weak_mat_tmp8 - mu*(-gu0 + gu4*weak_mat_tmp0 + gu8) - weak_mat_tmp1*weak_mat_tmp9;
    const s_t material1 = gu1*mu + weak_mat_tmp8*(gu3*weak_mat_tmp0 - gu5*gu6);
    const s_t material2 = gu2*mu + weak_mat_tmp8*(-gu3*gu7 + gu6*weak_mat_tmp1);
    const s_t material3 = gu3*mu + weak_mat_tmp8*(gu1*weak_mat_tmp0 - gu2*gu7);
    const s_t material4 = gu2*gu6*weak_mat_tmp8 - mu*(gu0*weak_mat_tmp0 - gu4 + gu8) - weak_mat_tmp3*weak_mat_tmp9;
    const s_t material5 = gu5*mu + weak_mat_tmp8*(-gu1*gu6 + gu7*weak_mat_tmp3);
    const s_t material6 = gu6*mu + weak_mat_tmp2*weak_mat_tmp8;
    const s_t material7 = gu7*mu + weak_mat_tmp4*weak_mat_tmp8;
    const s_t material8 = -mu*(-gu8 + weak_mat_tmp5) - weak_mat_tmp1*weak_mat_tmp3*weak_mat_tmp7 + weak_mat_tmp6*weak_mat_tmp8;
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
    const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
    const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
    const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
    const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
    const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
    const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
    const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
    const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
      out_streams[0][lane] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][lane] += -(loperand3) - loperand4 - loperand5;
      out_streams[2][lane] += -(loperand6) - loperand7 - loperand8;
      out_streams[3][lane] += loperand0;
      out_streams[4][lane] += loperand3;
      out_streams[5][lane] += loperand6;
      out_streams[6][lane] += loperand1;
      out_streams[7][lane] += loperand4;
      out_streams[8][lane] += loperand7;
      out_streams[9][lane] += loperand2;
      out_streams[10][lane] += loperand5;
      out_streams[11][lane] += loperand8;
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_apply_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t grad_h_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t grad_h_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t grad_h_ref2_values[VS];
      s_t gu_ref3_values[VS];
      s_t grad_h_ref3_values[VS];
      s_t gu_ref4_values[VS];
      s_t grad_h_ref4_values[VS];
      s_t gu_ref5_values[VS];
      s_t grad_h_ref5_values[VS];
      s_t gu_ref6_values[VS];
      s_t grad_h_ref6_values[VS];
      s_t gu_ref7_values[VS];
      s_t grad_h_ref7_values[VS];
      s_t gu_ref8_values[VS];
      s_t grad_h_ref8_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      s_t loperand3_values[VS];
      s_t loperand4_values[VS];
      s_t loperand5_values[VS];
      s_t loperand6_values[VS];
      s_t loperand7_values[VS];
      s_t loperand8_values[VS];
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
        gu_ref4_values[lane] = s_t(0);
        grad_h_ref4_values[lane] = s_t(0);
        gu_ref5_values[lane] = s_t(0);
        grad_h_ref5_values[lane] = s_t(0);
        gu_ref6_values[lane] = s_t(0);
        grad_h_ref6_values[lane] = s_t(0);
        gu_ref7_values[lane] = s_t(0);
        grad_h_ref7_values[lane] = s_t(0);
        gu_ref8_values[lane] = s_t(0);
        grad_h_ref8_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        const s_t *const RSTR h_shape0 = h_streams[3 * shape];
        const s_t *const RSTR h_shape1 = h_streams[3 * shape + 1];
        const s_t *const RSTR h_shape2 = h_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
          grad_h_ref2_values[lane] += h_shape0[lane] * gref2;
          gu_ref3_values[lane] += u_shape1[lane] * gref0;
          grad_h_ref3_values[lane] += h_shape1[lane] * gref0;
          gu_ref4_values[lane] += u_shape1[lane] * gref1;
          grad_h_ref4_values[lane] += h_shape1[lane] * gref1;
          gu_ref5_values[lane] += u_shape1[lane] * gref2;
          grad_h_ref5_values[lane] += h_shape1[lane] * gref2;
          gu_ref6_values[lane] += u_shape2[lane] * gref0;
          grad_h_ref6_values[lane] += h_shape2[lane] * gref0;
          gu_ref7_values[lane] += u_shape2[lane] * gref1;
          grad_h_ref7_values[lane] += h_shape2[lane] * gref1;
          gu_ref8_values[lane] += u_shape2[lane] * gref2;
          grad_h_ref8_values[lane] += h_shape2[lane] * gref2;
        }
      }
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
      const s_t gu_ref0 = gu_ref0_values[lane];
      const s_t grad_h_ref0 = grad_h_ref0_values[lane];
      const s_t gu_ref1 = gu_ref1_values[lane];
      const s_t grad_h_ref1 = grad_h_ref1_values[lane];
      const s_t gu_ref2 = gu_ref2_values[lane];
      const s_t grad_h_ref2 = grad_h_ref2_values[lane];
      const s_t gu_ref3 = gu_ref3_values[lane];
      const s_t grad_h_ref3 = grad_h_ref3_values[lane];
      const s_t gu_ref4 = gu_ref4_values[lane];
      const s_t grad_h_ref4 = grad_h_ref4_values[lane];
      const s_t gu_ref5 = gu_ref5_values[lane];
      const s_t grad_h_ref5 = grad_h_ref5_values[lane];
      const s_t gu_ref6 = gu_ref6_values[lane];
      const s_t grad_h_ref6 = grad_h_ref6_values[lane];
      const s_t gu_ref7 = gu_ref7_values[lane];
      const s_t grad_h_ref7 = grad_h_ref7_values[lane];
      const s_t gu_ref8 = gu_ref8_values[lane];
      const s_t grad_h_ref8 = grad_h_ref8_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
    const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
    const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
    const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
    const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
    const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
    const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
    const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
    const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
    const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
    const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
    const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = gu5*gu7;
    const s_t weak_mat_tmp1 = gu4 + s_t(1);
    const s_t weak_mat_tmp2 = gu8 + s_t(1);
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda;
    const s_t weak_mat_tmp4 = weak_mat_tmp3*(-s_t(2)*weak_mat_tmp0 + s_t(2)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp5 = gu3*weak_mat_tmp2;
    const s_t weak_mat_tmp6 = gu5*gu6 - weak_mat_tmp5;
    const s_t weak_mat_tmp7 = trial_grad1*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = gu3*gu7;
    const s_t weak_mat_tmp9 = gu6*weak_mat_tmp1;
    const s_t weak_mat_tmp10 = weak_mat_tmp8 - weak_mat_tmp9;
    const s_t weak_mat_tmp11 = trial_grad2*weak_mat_tmp10;
    const s_t weak_mat_tmp12 = gu1*weak_mat_tmp2;
    const s_t weak_mat_tmp13 = gu2*gu7 - weak_mat_tmp12;
    const s_t weak_mat_tmp14 = trial_grad3*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = gu1*gu5;
    const s_t weak_mat_tmp16 = gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp17 = weak_mat_tmp15 - weak_mat_tmp16;
    const s_t weak_mat_tmp18 = trial_grad6*weak_mat_tmp17;
    const s_t weak_mat_tmp19 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp20 = gu1*gu6;
    const s_t weak_mat_tmp21 = gu0 + s_t(1);
    const s_t weak_mat_tmp22 = gu7*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = weak_mat_tmp20 - weak_mat_tmp22;
    const s_t weak_mat_tmp24 = gu7*mu;
    const s_t weak_mat_tmp25 = gu0*gu4;
    const s_t weak_mat_tmp26 = gu1*gu3;
    const s_t weak_mat_tmp27 = gu2*gu6;
    const s_t weak_mat_tmp28 = gu2*gu3;
    const s_t weak_mat_tmp29 = lmbda*(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu4*gu8 - gu4*weak_mat_tmp27 + gu4 + gu5*weak_mat_tmp20 + gu7*weak_mat_tmp28 + gu8*weak_mat_tmp25 - gu8*weak_mat_tmp26 + gu8 - weak_mat_tmp0 + weak_mat_tmp25 - weak_mat_tmp26 - weak_mat_tmp27);
    const s_t weak_mat_tmp30 = gu7*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp24 - weak_mat_tmp30;
    const s_t weak_mat_tmp32 = gu5*weak_mat_tmp21;
    const s_t weak_mat_tmp33 = weak_mat_tmp28 - weak_mat_tmp32;
    const s_t weak_mat_tmp34 = gu5*mu;
    const s_t weak_mat_tmp35 = gu5*weak_mat_tmp29;
    const s_t weak_mat_tmp36 = weak_mat_tmp34 - weak_mat_tmp35;
    const s_t weak_mat_tmp37 = weak_mat_tmp2*weak_mat_tmp21 - weak_mat_tmp27;
    const s_t weak_mat_tmp38 = mu*weak_mat_tmp2;
    const s_t weak_mat_tmp39 = weak_mat_tmp2*weak_mat_tmp29;
    const s_t weak_mat_tmp40 = -weak_mat_tmp38 + weak_mat_tmp39;
    const s_t weak_mat_tmp41 = weak_mat_tmp1*weak_mat_tmp21 - weak_mat_tmp26;
    const s_t weak_mat_tmp42 = mu*weak_mat_tmp1;
    const s_t weak_mat_tmp43 = weak_mat_tmp1*weak_mat_tmp29;
    const s_t weak_mat_tmp44 = -weak_mat_tmp42 + weak_mat_tmp43;
    const s_t weak_mat_tmp45 = weak_mat_tmp3*(s_t(2)*gu5*gu6 - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp46 = trial_grad7*weak_mat_tmp33;
    const s_t weak_mat_tmp47 = trial_grad0*weak_mat_tmp19;
    const s_t weak_mat_tmp48 = trial_grad4*weak_mat_tmp37;
    const s_t weak_mat_tmp49 = gu6*mu;
    const s_t weak_mat_tmp50 = gu6*weak_mat_tmp29;
    const s_t weak_mat_tmp51 = -weak_mat_tmp49 + weak_mat_tmp50;
    const s_t weak_mat_tmp52 = -weak_mat_tmp34 + weak_mat_tmp35;
    const s_t weak_mat_tmp53 = gu3*mu;
    const s_t weak_mat_tmp54 = gu3*weak_mat_tmp29;
    const s_t weak_mat_tmp55 = weak_mat_tmp53 - weak_mat_tmp54;
    const s_t weak_mat_tmp56 = weak_mat_tmp38 - weak_mat_tmp39;
    const s_t weak_mat_tmp57 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp8 - s_t(2)*weak_mat_tmp9);
    const s_t weak_mat_tmp58 = trial_grad5*weak_mat_tmp23;
    const s_t weak_mat_tmp59 = trial_grad8*weak_mat_tmp41;
    const s_t weak_mat_tmp60 = -weak_mat_tmp24 + weak_mat_tmp30;
    const s_t weak_mat_tmp61 = -weak_mat_tmp53 + weak_mat_tmp54;
    const s_t weak_mat_tmp62 = weak_mat_tmp49 - weak_mat_tmp50;
    const s_t weak_mat_tmp63 = weak_mat_tmp42 - weak_mat_tmp43;
    const s_t weak_mat_tmp64 = weak_mat_tmp3*(s_t(2)*gu2*gu7 - s_t(2)*weak_mat_tmp12);
    const s_t weak_mat_tmp65 = gu2*mu;
    const s_t weak_mat_tmp66 = gu2*weak_mat_tmp29;
    const s_t weak_mat_tmp67 = -weak_mat_tmp65 + weak_mat_tmp66;
    const s_t weak_mat_tmp68 = gu1*mu;
    const s_t weak_mat_tmp69 = gu1*weak_mat_tmp29;
    const s_t weak_mat_tmp70 = weak_mat_tmp68 - weak_mat_tmp69;
    const s_t weak_mat_tmp71 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp2*weak_mat_tmp21 - s_t(2)*weak_mat_tmp27);
    const s_t weak_mat_tmp72 = weak_mat_tmp65 - weak_mat_tmp66;
    const s_t weak_mat_tmp73 = mu*weak_mat_tmp21;
    const s_t weak_mat_tmp74 = weak_mat_tmp21*weak_mat_tmp29;
    const s_t weak_mat_tmp75 = -weak_mat_tmp73 + weak_mat_tmp74;
    const s_t weak_mat_tmp76 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp20 - s_t(2)*weak_mat_tmp22);
    const s_t weak_mat_tmp77 = -weak_mat_tmp68 + weak_mat_tmp69;
    const s_t weak_mat_tmp78 = weak_mat_tmp73 - weak_mat_tmp74;
    const s_t weak_mat_tmp79 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp15 - s_t(2)*weak_mat_tmp16);
    const s_t weak_mat_tmp80 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp28 - s_t(2)*weak_mat_tmp32);
    const s_t weak_mat_tmp81 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp1*weak_mat_tmp21 - s_t(2)*weak_mat_tmp26);
    const s_t material0 = trial_grad0*(mu + weak_mat_tmp19*weak_mat_tmp4) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp4 + weak_mat_tmp40) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp4 + weak_mat_tmp31) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp4 + weak_mat_tmp36) + trial_grad8*(weak_mat_tmp4*weak_mat_tmp41 + weak_mat_tmp44) + weak_mat_tmp11*weak_mat_tmp4 + weak_mat_tmp14*weak_mat_tmp4 + weak_mat_tmp18*weak_mat_tmp4 + weak_mat_tmp4*weak_mat_tmp7;
    const s_t material1 = trial_grad1*(mu + weak_mat_tmp45*weak_mat_tmp6) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp45 + weak_mat_tmp56) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp45 + weak_mat_tmp51) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp45 + weak_mat_tmp52) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp45 + weak_mat_tmp55) + weak_mat_tmp11*weak_mat_tmp45 + weak_mat_tmp45*weak_mat_tmp46 + weak_mat_tmp45*weak_mat_tmp47 + weak_mat_tmp45*weak_mat_tmp48;
    const s_t material2 = trial_grad2*(mu + weak_mat_tmp10*weak_mat_tmp57) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp57 + weak_mat_tmp60) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp57 + weak_mat_tmp62) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp57 + weak_mat_tmp63) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp57 + weak_mat_tmp61) + weak_mat_tmp47*weak_mat_tmp57 + weak_mat_tmp57*weak_mat_tmp58 + weak_mat_tmp57*weak_mat_tmp59 + weak_mat_tmp57*weak_mat_tmp7;
    const s_t material3 = trial_grad1*(weak_mat_tmp56 + weak_mat_tmp6*weak_mat_tmp64) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp64 + weak_mat_tmp60) + trial_grad3*(mu + weak_mat_tmp13*weak_mat_tmp64) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp64 + weak_mat_tmp67) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp64 + weak_mat_tmp70) + weak_mat_tmp18*weak_mat_tmp64 + weak_mat_tmp47*weak_mat_tmp64 + weak_mat_tmp48*weak_mat_tmp64 + weak_mat_tmp58*weak_mat_tmp64;
    const s_t material4 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp71 + weak_mat_tmp40) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp71 + weak_mat_tmp62) + trial_grad4*(mu + weak_mat_tmp37*weak_mat_tmp71) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp71 + weak_mat_tmp72) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp71 + weak_mat_tmp75) + weak_mat_tmp14*weak_mat_tmp71 + weak_mat_tmp46*weak_mat_tmp71 + weak_mat_tmp58*weak_mat_tmp71 + weak_mat_tmp7*weak_mat_tmp71;
    const s_t material5 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp76 + weak_mat_tmp31) + trial_grad1*(weak_mat_tmp51 + weak_mat_tmp6*weak_mat_tmp76) + trial_grad5*(mu + weak_mat_tmp23*weak_mat_tmp76) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp76 + weak_mat_tmp77) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp76 + weak_mat_tmp78) + weak_mat_tmp11*weak_mat_tmp76 + weak_mat_tmp14*weak_mat_tmp76 + weak_mat_tmp48*weak_mat_tmp76 + weak_mat_tmp59*weak_mat_tmp76;
    const s_t material6 = trial_grad1*(weak_mat_tmp52 + weak_mat_tmp6*weak_mat_tmp79) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp79 + weak_mat_tmp63) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp79 + weak_mat_tmp72) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp79 + weak_mat_tmp77) + trial_grad6*(mu + weak_mat_tmp17*weak_mat_tmp79) + weak_mat_tmp14*weak_mat_tmp79 + weak_mat_tmp46*weak_mat_tmp79 + weak_mat_tmp47*weak_mat_tmp79 + weak_mat_tmp59*weak_mat_tmp79;
    const s_t material7 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp80 + weak_mat_tmp36) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp80 + weak_mat_tmp61) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp80 + weak_mat_tmp67) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp80 + weak_mat_tmp78) + trial_grad7*(mu + weak_mat_tmp33*weak_mat_tmp80) + weak_mat_tmp18*weak_mat_tmp80 + weak_mat_tmp48*weak_mat_tmp80 + weak_mat_tmp59*weak_mat_tmp80 + weak_mat_tmp7*weak_mat_tmp80;
    const s_t material8 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp81 + weak_mat_tmp44) + trial_grad1*(weak_mat_tmp55 + weak_mat_tmp6*weak_mat_tmp81) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp81 + weak_mat_tmp70) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp81 + weak_mat_tmp75) + trial_grad8*(mu + weak_mat_tmp41*weak_mat_tmp81) + weak_mat_tmp11*weak_mat_tmp81 + weak_mat_tmp18*weak_mat_tmp81 + weak_mat_tmp46*weak_mat_tmp81 + weak_mat_tmp58*weak_mat_tmp81;
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1_values[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2_values[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      loperand3_values[lane] = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
      loperand4_values[lane] = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
      loperand5_values[lane] = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
      loperand6_values[lane] = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
      loperand7_values[lane] = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
      loperand8_values[lane] = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[3 * shape];
        s_t *const RSTR out_shape1 = out_streams[3 * shape + 1];
        s_t *const RSTR out_shape2 = out_streams[3 * shape + 2];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1 + loperand2_values[lane] * tref2;
          out_shape1[lane] += loperand3_values[lane] * tref0 + loperand4_values[lane] * tref1 + loperand5_values[lane] * tref2;
          out_shape2[lane] += loperand6_values[lane] * tref0 + loperand7_values[lane] * tref1 + loperand8_values[lane] * tref2;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void stable_neohookean_d3_simplex_tet4_apply_block(
        const int ne,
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
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(VS > 0, "VS must be positive");
    {
      const s_t qw = (s_t(1) / s_t(6));
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t grad_h_ref2 = -(h_streams[0][lane]) + h_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t grad_h_ref3 = -(h_streams[1][lane]) + h_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t grad_h_ref4 = -(h_streams[1][lane]) + h_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t grad_h_ref5 = -(h_streams[1][lane]) + h_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t grad_h_ref6 = -(h_streams[2][lane]) + h_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t grad_h_ref7 = -(h_streams[2][lane]) + h_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
      const s_t grad_h_ref8 = -(h_streams[2][lane]) + h_streams[11][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
    const s_t weak_mat_tmp0 = gu5*gu7;
    const s_t weak_mat_tmp1 = gu4 + s_t(1);
    const s_t weak_mat_tmp2 = gu8 + s_t(1);
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda;
    const s_t weak_mat_tmp4 = weak_mat_tmp3*(-s_t(2)*weak_mat_tmp0 + s_t(2)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp5 = gu3*weak_mat_tmp2;
    const s_t weak_mat_tmp6 = gu5*gu6 - weak_mat_tmp5;
    const s_t weak_mat_tmp7 = trial_grad1*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = gu3*gu7;
    const s_t weak_mat_tmp9 = gu6*weak_mat_tmp1;
    const s_t weak_mat_tmp10 = weak_mat_tmp8 - weak_mat_tmp9;
    const s_t weak_mat_tmp11 = trial_grad2*weak_mat_tmp10;
    const s_t weak_mat_tmp12 = gu1*weak_mat_tmp2;
    const s_t weak_mat_tmp13 = gu2*gu7 - weak_mat_tmp12;
    const s_t weak_mat_tmp14 = trial_grad3*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = gu1*gu5;
    const s_t weak_mat_tmp16 = gu2*weak_mat_tmp1;
    const s_t weak_mat_tmp17 = weak_mat_tmp15 - weak_mat_tmp16;
    const s_t weak_mat_tmp18 = trial_grad6*weak_mat_tmp17;
    const s_t weak_mat_tmp19 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp20 = gu1*gu6;
    const s_t weak_mat_tmp21 = gu0 + s_t(1);
    const s_t weak_mat_tmp22 = gu7*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = weak_mat_tmp20 - weak_mat_tmp22;
    const s_t weak_mat_tmp24 = gu7*mu;
    const s_t weak_mat_tmp25 = gu0*gu4;
    const s_t weak_mat_tmp26 = gu1*gu3;
    const s_t weak_mat_tmp27 = gu2*gu6;
    const s_t weak_mat_tmp28 = gu2*gu3;
    const s_t weak_mat_tmp29 = lmbda*(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu4*gu8 - gu4*weak_mat_tmp27 + gu4 + gu5*weak_mat_tmp20 + gu7*weak_mat_tmp28 + gu8*weak_mat_tmp25 - gu8*weak_mat_tmp26 + gu8 - weak_mat_tmp0 + weak_mat_tmp25 - weak_mat_tmp26 - weak_mat_tmp27);
    const s_t weak_mat_tmp30 = gu7*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp24 - weak_mat_tmp30;
    const s_t weak_mat_tmp32 = gu5*weak_mat_tmp21;
    const s_t weak_mat_tmp33 = weak_mat_tmp28 - weak_mat_tmp32;
    const s_t weak_mat_tmp34 = gu5*mu;
    const s_t weak_mat_tmp35 = gu5*weak_mat_tmp29;
    const s_t weak_mat_tmp36 = weak_mat_tmp34 - weak_mat_tmp35;
    const s_t weak_mat_tmp37 = weak_mat_tmp2*weak_mat_tmp21 - weak_mat_tmp27;
    const s_t weak_mat_tmp38 = mu*weak_mat_tmp2;
    const s_t weak_mat_tmp39 = weak_mat_tmp2*weak_mat_tmp29;
    const s_t weak_mat_tmp40 = -weak_mat_tmp38 + weak_mat_tmp39;
    const s_t weak_mat_tmp41 = weak_mat_tmp1*weak_mat_tmp21 - weak_mat_tmp26;
    const s_t weak_mat_tmp42 = mu*weak_mat_tmp1;
    const s_t weak_mat_tmp43 = weak_mat_tmp1*weak_mat_tmp29;
    const s_t weak_mat_tmp44 = -weak_mat_tmp42 + weak_mat_tmp43;
    const s_t weak_mat_tmp45 = weak_mat_tmp3*(s_t(2)*gu5*gu6 - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp46 = trial_grad7*weak_mat_tmp33;
    const s_t weak_mat_tmp47 = trial_grad0*weak_mat_tmp19;
    const s_t weak_mat_tmp48 = trial_grad4*weak_mat_tmp37;
    const s_t weak_mat_tmp49 = gu6*mu;
    const s_t weak_mat_tmp50 = gu6*weak_mat_tmp29;
    const s_t weak_mat_tmp51 = -weak_mat_tmp49 + weak_mat_tmp50;
    const s_t weak_mat_tmp52 = -weak_mat_tmp34 + weak_mat_tmp35;
    const s_t weak_mat_tmp53 = gu3*mu;
    const s_t weak_mat_tmp54 = gu3*weak_mat_tmp29;
    const s_t weak_mat_tmp55 = weak_mat_tmp53 - weak_mat_tmp54;
    const s_t weak_mat_tmp56 = weak_mat_tmp38 - weak_mat_tmp39;
    const s_t weak_mat_tmp57 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp8 - s_t(2)*weak_mat_tmp9);
    const s_t weak_mat_tmp58 = trial_grad5*weak_mat_tmp23;
    const s_t weak_mat_tmp59 = trial_grad8*weak_mat_tmp41;
    const s_t weak_mat_tmp60 = -weak_mat_tmp24 + weak_mat_tmp30;
    const s_t weak_mat_tmp61 = -weak_mat_tmp53 + weak_mat_tmp54;
    const s_t weak_mat_tmp62 = weak_mat_tmp49 - weak_mat_tmp50;
    const s_t weak_mat_tmp63 = weak_mat_tmp42 - weak_mat_tmp43;
    const s_t weak_mat_tmp64 = weak_mat_tmp3*(s_t(2)*gu2*gu7 - s_t(2)*weak_mat_tmp12);
    const s_t weak_mat_tmp65 = gu2*mu;
    const s_t weak_mat_tmp66 = gu2*weak_mat_tmp29;
    const s_t weak_mat_tmp67 = -weak_mat_tmp65 + weak_mat_tmp66;
    const s_t weak_mat_tmp68 = gu1*mu;
    const s_t weak_mat_tmp69 = gu1*weak_mat_tmp29;
    const s_t weak_mat_tmp70 = weak_mat_tmp68 - weak_mat_tmp69;
    const s_t weak_mat_tmp71 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp2*weak_mat_tmp21 - s_t(2)*weak_mat_tmp27);
    const s_t weak_mat_tmp72 = weak_mat_tmp65 - weak_mat_tmp66;
    const s_t weak_mat_tmp73 = mu*weak_mat_tmp21;
    const s_t weak_mat_tmp74 = weak_mat_tmp21*weak_mat_tmp29;
    const s_t weak_mat_tmp75 = -weak_mat_tmp73 + weak_mat_tmp74;
    const s_t weak_mat_tmp76 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp20 - s_t(2)*weak_mat_tmp22);
    const s_t weak_mat_tmp77 = -weak_mat_tmp68 + weak_mat_tmp69;
    const s_t weak_mat_tmp78 = weak_mat_tmp73 - weak_mat_tmp74;
    const s_t weak_mat_tmp79 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp15 - s_t(2)*weak_mat_tmp16);
    const s_t weak_mat_tmp80 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp28 - s_t(2)*weak_mat_tmp32);
    const s_t weak_mat_tmp81 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp1*weak_mat_tmp21 - s_t(2)*weak_mat_tmp26);
    const s_t material0 = trial_grad0*(mu + weak_mat_tmp19*weak_mat_tmp4) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp4 + weak_mat_tmp40) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp4 + weak_mat_tmp31) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp4 + weak_mat_tmp36) + trial_grad8*(weak_mat_tmp4*weak_mat_tmp41 + weak_mat_tmp44) + weak_mat_tmp11*weak_mat_tmp4 + weak_mat_tmp14*weak_mat_tmp4 + weak_mat_tmp18*weak_mat_tmp4 + weak_mat_tmp4*weak_mat_tmp7;
    const s_t material1 = trial_grad1*(mu + weak_mat_tmp45*weak_mat_tmp6) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp45 + weak_mat_tmp56) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp45 + weak_mat_tmp51) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp45 + weak_mat_tmp52) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp45 + weak_mat_tmp55) + weak_mat_tmp11*weak_mat_tmp45 + weak_mat_tmp45*weak_mat_tmp46 + weak_mat_tmp45*weak_mat_tmp47 + weak_mat_tmp45*weak_mat_tmp48;
    const s_t material2 = trial_grad2*(mu + weak_mat_tmp10*weak_mat_tmp57) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp57 + weak_mat_tmp60) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp57 + weak_mat_tmp62) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp57 + weak_mat_tmp63) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp57 + weak_mat_tmp61) + weak_mat_tmp47*weak_mat_tmp57 + weak_mat_tmp57*weak_mat_tmp58 + weak_mat_tmp57*weak_mat_tmp59 + weak_mat_tmp57*weak_mat_tmp7;
    const s_t material3 = trial_grad1*(weak_mat_tmp56 + weak_mat_tmp6*weak_mat_tmp64) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp64 + weak_mat_tmp60) + trial_grad3*(mu + weak_mat_tmp13*weak_mat_tmp64) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp64 + weak_mat_tmp67) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp64 + weak_mat_tmp70) + weak_mat_tmp18*weak_mat_tmp64 + weak_mat_tmp47*weak_mat_tmp64 + weak_mat_tmp48*weak_mat_tmp64 + weak_mat_tmp58*weak_mat_tmp64;
    const s_t material4 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp71 + weak_mat_tmp40) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp71 + weak_mat_tmp62) + trial_grad4*(mu + weak_mat_tmp37*weak_mat_tmp71) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp71 + weak_mat_tmp72) + trial_grad8*(weak_mat_tmp41*weak_mat_tmp71 + weak_mat_tmp75) + weak_mat_tmp14*weak_mat_tmp71 + weak_mat_tmp46*weak_mat_tmp71 + weak_mat_tmp58*weak_mat_tmp71 + weak_mat_tmp7*weak_mat_tmp71;
    const s_t material5 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp76 + weak_mat_tmp31) + trial_grad1*(weak_mat_tmp51 + weak_mat_tmp6*weak_mat_tmp76) + trial_grad5*(mu + weak_mat_tmp23*weak_mat_tmp76) + trial_grad6*(weak_mat_tmp17*weak_mat_tmp76 + weak_mat_tmp77) + trial_grad7*(weak_mat_tmp33*weak_mat_tmp76 + weak_mat_tmp78) + weak_mat_tmp11*weak_mat_tmp76 + weak_mat_tmp14*weak_mat_tmp76 + weak_mat_tmp48*weak_mat_tmp76 + weak_mat_tmp59*weak_mat_tmp76;
    const s_t material6 = trial_grad1*(weak_mat_tmp52 + weak_mat_tmp6*weak_mat_tmp79) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp79 + weak_mat_tmp63) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp79 + weak_mat_tmp72) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp79 + weak_mat_tmp77) + trial_grad6*(mu + weak_mat_tmp17*weak_mat_tmp79) + weak_mat_tmp14*weak_mat_tmp79 + weak_mat_tmp46*weak_mat_tmp79 + weak_mat_tmp47*weak_mat_tmp79 + weak_mat_tmp59*weak_mat_tmp79;
    const s_t material7 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp80 + weak_mat_tmp36) + trial_grad2*(weak_mat_tmp10*weak_mat_tmp80 + weak_mat_tmp61) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp80 + weak_mat_tmp67) + trial_grad5*(weak_mat_tmp23*weak_mat_tmp80 + weak_mat_tmp78) + trial_grad7*(mu + weak_mat_tmp33*weak_mat_tmp80) + weak_mat_tmp18*weak_mat_tmp80 + weak_mat_tmp48*weak_mat_tmp80 + weak_mat_tmp59*weak_mat_tmp80 + weak_mat_tmp7*weak_mat_tmp80;
    const s_t material8 = trial_grad0*(weak_mat_tmp19*weak_mat_tmp81 + weak_mat_tmp44) + trial_grad1*(weak_mat_tmp55 + weak_mat_tmp6*weak_mat_tmp81) + trial_grad3*(weak_mat_tmp13*weak_mat_tmp81 + weak_mat_tmp70) + trial_grad4*(weak_mat_tmp37*weak_mat_tmp81 + weak_mat_tmp75) + trial_grad8*(mu + weak_mat_tmp41*weak_mat_tmp81) + weak_mat_tmp11*weak_mat_tmp81 + weak_mat_tmp18*weak_mat_tmp81 + weak_mat_tmp46*weak_mat_tmp81 + weak_mat_tmp58*weak_mat_tmp81;
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
    const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
    const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
    const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
    const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
    const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
    const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
    const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
    const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
      out_streams[0][lane] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][lane] += -(loperand3) - loperand4 - loperand5;
      out_streams[2][lane] += -(loperand6) - loperand7 - loperand8;
      out_streams[3][lane] += loperand0;
      out_streams[4][lane] += loperand3;
      out_streams[5][lane] += loperand6;
      out_streams[6][lane] += loperand1;
      out_streams[7][lane] += loperand4;
      out_streams[8][lane] += loperand7;
      out_streams[9][lane] += loperand2;
      out_streams[10][lane] += loperand5;
      out_streams[11][lane] += loperand8;
      }
    }
}

} // namespace codegen
} // namespace sfem

#endif
