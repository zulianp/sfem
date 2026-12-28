#ifndef LAPLACE_D3_SIMPLEX_LOCAL_HPP
#define LAPLACE_D3_SIMPLEX_LOCAL_HPP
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
static SFEM_INLINE void laplace_d3_simplex_objective_at_state_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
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
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
      }
    }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_objective_block(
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
    laplace_d3_simplex_objective_at_state_block<s_t, NQ, NS, VS>(ne, geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, grad_ref_x, grad_ref_y, grad_ref_z, q_weight, kappa, u_streams, value);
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
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        grad_h_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        grad_h_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
        grad_h_ref2_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        const s_t *const RSTR h_shape0 = h_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
          grad_h_ref2_values[lane] += h_shape0[lane] * gref2;
        }
      }
      s_t gu_base_v[3 * VS];
      s_t trial_grad_v[3 * VS];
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
    const s_t idet = s_t(1) / det_lane0;
    gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
    gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
    gu_base_v[2 * VS + lane] = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    trial_grad_v[2 * VS + lane] = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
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
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_objective_at_state_block(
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
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[1][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    value[lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_objective_block(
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
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
        const s_t *const RSTR h_streams[NS * 1],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(VS > 0, "VS must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_simplex_tet4_objective_at_state_block<s_t, NS, VS>(ne, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, kappa, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(6));
      s_t gu_base_v[3 * VS];
      s_t trial_grad_v[3 * VS];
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[1][lane];
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[1][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[2][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t grad_h_ref2 = -(h_streams[0][lane]) + h_streams[3][lane];
      const s_t idet = s_t(1) / det_lane0;
      gu_base_v[0 * VS + lane] = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      trial_grad_v[0 * VS + lane] = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
      gu_base_v[1 * VS + lane] = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      trial_grad_v[1 * VS + lane] = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
      gu_base_v[2 * VS + lane] = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      trial_grad_v[2 * VS + lane] = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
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
    value[step * value_stride + lane] += qw * det_lane0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_metric_objective_at_state_block(
        const int ne,
        const s_t *const RSTR geom_metric0,
        const s_t *const RSTR geom_metric1,
        const s_t *const RSTR geom_metric2,
        const s_t *const RSTR geom_metric3,
        const s_t *const RSTR geom_metric4,
        const s_t *const RSTR geom_metric5,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR value
) {
  static_assert(VS > 0, "VS must be positive");
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t geom_metric_lane0 = geom_metric0[goff];
      const s_t geom_metric_lane1 = geom_metric1[goff];
      const s_t geom_metric_lane2 = geom_metric2[goff];
      const s_t geom_metric_lane3 = geom_metric3[goff];
      const s_t geom_metric_lane4 = geom_metric4[goff];
      const s_t geom_metric_lane5 = geom_metric5[goff];
      const s_t t0 = -u_streams[0][lane] + u_streams[1][lane];
      const s_t t1 = -u_streams[0][lane] + u_streams[2][lane];
      const s_t t2 = -u_streams[0][lane] + u_streams[3][lane];
      const s_t t3 = geom_metric_lane0*t0 + geom_metric_lane1*t1 + geom_metric_lane2*t2;
      const s_t t4 = geom_metric_lane1*t0 + geom_metric_lane3*t1 + geom_metric_lane4*t2;
      const s_t t5 = geom_metric_lane2*t0 + geom_metric_lane4*t1 + geom_metric_lane5*t2;
      value[lane] += ((s_t(1) / s_t(2)))*kappa*(t3*(-u_streams[0][lane] + u_streams[1][lane]) + t4*(-u_streams[0][lane] + u_streams[2][lane]) + t5*(-u_streams[0][lane] + u_streams[3][lane]));
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_metric_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_simplex_tet4_metric_objective_at_state_block<s_t, NS, VS>(ne, geom_metric0, geom_metric1, geom_metric2, geom_metric3, geom_metric4, geom_metric5, kappa, u_streams, value);
    return;
  }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        const ptrdiff_t goff = lane;
        const s_t geom_metric_lane0 = geom_metric0[goff];
        const s_t geom_metric_lane1 = geom_metric1[goff];
        const s_t geom_metric_lane2 = geom_metric2[goff];
        const s_t geom_metric_lane3 = geom_metric3[goff];
        const s_t geom_metric_lane4 = geom_metric4[goff];
        const s_t geom_metric_lane5 = geom_metric5[goff];
        const s_t u_step0 = u_streams[0][lane] + alpha * h_streams[0][lane];
        const s_t u_step1 = u_streams[1][lane] + alpha * h_streams[1][lane];
        const s_t u_step2 = u_streams[2][lane] + alpha * h_streams[2][lane];
        const s_t u_step3 = u_streams[3][lane] + alpha * h_streams[3][lane];
        const s_t t0 = -u_step0 + u_step1;
        const s_t t1 = -u_step0 + u_step2;
        const s_t t2 = -u_step0 + u_step3;
        const s_t t3 = geom_metric_lane0*t0 + geom_metric_lane1*t1 + geom_metric_lane2*t2;
        const s_t t4 = geom_metric_lane1*t0 + geom_metric_lane3*t1 + geom_metric_lane4*t2;
        const s_t t5 = geom_metric_lane2*t0 + geom_metric_lane4*t1 + geom_metric_lane5*t2;
        value[step * value_stride + lane] += ((s_t(1) / s_t(2)))*kappa*(t3*(-u_step0 + u_step1) + t4*(-u_step0 + u_step2) + t5*(-u_step0 + u_step3));
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_affine_objective_block(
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
  static_assert(NS == 4, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t metric_scale = kappa;
      const s_t fff0 = geom_metric0[lane]*metric_scale;
      const s_t fff1 = geom_metric1[lane]*metric_scale;
      const s_t fff2 = geom_metric2[lane]*metric_scale;
      const s_t fff3 = geom_metric3[lane]*metric_scale;
      const s_t fff4 = geom_metric4[lane]*metric_scale;
      const s_t fff5 = geom_metric5[lane]*metric_scale;
      const s_t u_g_0_0 = -u_streams[0][lane] + u_streams[1][lane];
      const s_t u_g_1_0 = -u_streams[0][lane] + u_streams[2][lane];
      const s_t u_g_2_0 = -u_streams[0][lane] + u_streams[3][lane];
      const s_t ru_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
      const s_t ru_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
      const s_t ru_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
      value[lane] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0;
    }
    return;
  }
  s_t energy0[VS];
  s_t energy1[VS];
  s_t energy2[VS];
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_g_0_0 = -u_streams[0][lane] + u_streams[1][lane];
    const s_t u_g_1_0 = -u_streams[0][lane] + u_streams[2][lane];
    const s_t u_g_2_0 = -u_streams[0][lane] + u_streams[3][lane];
    const s_t h_g_0_0 = -h_streams[0][lane] + h_streams[1][lane];
    const s_t h_g_1_0 = -h_streams[0][lane] + h_streams[2][lane];
    const s_t h_g_2_0 = -h_streams[0][lane] + h_streams[3][lane];
    const s_t ru_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
    const s_t ru_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
    const s_t ru_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
    const s_t rh_g_0_0 = fff0*h_g_0_0 + fff1*h_g_1_0 + fff2*h_g_2_0;
    const s_t rh_g_1_0 = fff1*h_g_0_0 + fff3*h_g_1_0 + fff4*h_g_2_0;
    const s_t rh_g_2_0 = fff2*h_g_0_0 + fff4*h_g_1_0 + fff5*h_g_2_0;
    energy0[lane] = ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0;
    energy1[lane] = h_g_0_0*ru_g_0_0 + h_g_1_0*ru_g_1_0 + h_g_2_0*ru_g_2_0;
    energy2[lane] = ((s_t(1) / s_t(2)))*h_g_0_0*rh_g_0_0 + ((s_t(1) / s_t(2)))*h_g_1_0*rh_g_1_0 + ((s_t(1) / s_t(2)))*h_g_2_0*rh_g_2_0;
  }
  for (int step = 0; step < nsteps; ++step) {
    const s_t alpha = steps[step];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      value[step * value_stride + lane] += energy0[lane] + alpha * (energy1[lane] + alpha * energy2[lane]);
    }
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet10_affine_objective_block(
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
  static_assert(NS == 10, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
      const s_t fff0 = geom_metric0[lane]*metric_scale;
      const s_t fff1 = geom_metric1[lane]*metric_scale;
      const s_t fff2 = geom_metric2[lane]*metric_scale;
      const s_t fff3 = geom_metric3[lane]*metric_scale;
      const s_t fff4 = geom_metric4[lane]*metric_scale;
      const s_t fff5 = geom_metric5[lane]*metric_scale;
      const s_t u_e0_0_0 = -u_streams[0][lane] + u_streams[4][lane];
      const s_t u_e1_0_0 = u_streams[1][lane] - u_streams[4][lane];
      const s_t u_e2_0_0 = u_streams[5][lane] - u_streams[6][lane];
      const s_t u_e3_0_0 = -u_streams[7][lane] + u_streams[8][lane];
      const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
      const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
      const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
      const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
      const s_t u_g0_0_0 = u_far_0_0;
      const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
      const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
      const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
      const s_t u_e0_1_0 = -u_streams[0][lane] + u_streams[6][lane];
      const s_t u_e1_1_0 = u_streams[2][lane] - u_streams[6][lane];
      const s_t u_e2_1_0 = -u_streams[4][lane] + u_streams[5][lane];
      const s_t u_e3_1_0 = -u_streams[7][lane] + u_streams[9][lane];
      const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
      const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
      const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
      const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
      const s_t u_g0_1_0 = u_far_1_0;
      const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
      const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
      const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
      const s_t u_e0_2_0 = -u_streams[0][lane] + u_streams[7][lane];
      const s_t u_e1_2_0 = u_streams[3][lane] - u_streams[7][lane];
      const s_t u_e2_2_0 = -u_streams[4][lane] + u_streams[8][lane];
      const s_t u_e3_2_0 = -u_streams[6][lane] + u_streams[9][lane];
      const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
      const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
      const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
      const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
      const s_t u_g0_2_0 = u_far_2_0;
      const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
      const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
      const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
      const s_t ru_t0 = s_t(5)*u_g0_0_0;
      const s_t ru_t1 = s_t(5)*u_g0_1_0;
      const s_t ru_t2 = s_t(5)*u_g0_2_0;
      const s_t ru_g0_0_0 = fff0*ru_t0 + fff1*ru_t1 + fff2*ru_t2;
      const s_t ru_g0_1_0 = fff1*ru_t0 + fff3*ru_t1 + fff4*ru_t2;
      const s_t ru_g0_2_0 = fff2*ru_t0 + fff4*ru_t1 + fff5*ru_t2;
      const s_t ru_g1_0_0 = fff0*u_g1_0_0 + fff1*u_g1_1_0 + fff2*u_g1_2_0;
      const s_t ru_g1_1_0 = fff1*u_g1_0_0 + fff3*u_g1_1_0 + fff4*u_g1_2_0;
      const s_t ru_g1_2_0 = fff2*u_g1_0_0 + fff4*u_g1_1_0 + fff5*u_g1_2_0;
      const s_t ru_g2_0_0 = fff0*u_g2_0_0 + fff1*u_g2_1_0 + fff2*u_g2_2_0;
      const s_t ru_g2_1_0 = fff1*u_g2_0_0 + fff3*u_g2_1_0 + fff4*u_g2_2_0;
      const s_t ru_g2_2_0 = fff2*u_g2_0_0 + fff4*u_g2_1_0 + fff5*u_g2_2_0;
      const s_t ru_g3_0_0 = fff0*u_g3_0_0 + fff1*u_g3_1_0 + fff2*u_g3_2_0;
      const s_t ru_g3_1_0 = fff1*u_g3_0_0 + fff3*u_g3_1_0 + fff4*u_g3_2_0;
      const s_t ru_g3_2_0 = fff2*u_g3_0_0 + fff4*u_g3_1_0 + fff5*u_g3_2_0;
      value[lane] += ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0;
    }
    return;
  }
  s_t energy0[VS];
  s_t energy1[VS];
  s_t energy2[VS];
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_e0_0_0 = -u_streams[0][lane] + u_streams[4][lane];
    const s_t u_e1_0_0 = u_streams[1][lane] - u_streams[4][lane];
    const s_t u_e2_0_0 = u_streams[5][lane] - u_streams[6][lane];
    const s_t u_e3_0_0 = -u_streams[7][lane] + u_streams[8][lane];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][lane] + u_streams[6][lane];
    const s_t u_e1_1_0 = u_streams[2][lane] - u_streams[6][lane];
    const s_t u_e2_1_0 = -u_streams[4][lane] + u_streams[5][lane];
    const s_t u_e3_1_0 = -u_streams[7][lane] + u_streams[9][lane];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][lane] + u_streams[7][lane];
    const s_t u_e1_2_0 = u_streams[3][lane] - u_streams[7][lane];
    const s_t u_e2_2_0 = -u_streams[4][lane] + u_streams[8][lane];
    const s_t u_e3_2_0 = -u_streams[6][lane] + u_streams[9][lane];
    const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
    const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
    const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
    const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
    const s_t u_g0_2_0 = u_far_2_0;
    const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
    const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
    const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
    const s_t h_e0_0_0 = -h_streams[0][lane] + h_streams[4][lane];
    const s_t h_e1_0_0 = h_streams[1][lane] - h_streams[4][lane];
    const s_t h_e2_0_0 = h_streams[5][lane] - h_streams[6][lane];
    const s_t h_e3_0_0 = -h_streams[7][lane] + h_streams[8][lane];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][lane] + h_streams[6][lane];
    const s_t h_e1_1_0 = h_streams[2][lane] - h_streams[6][lane];
    const s_t h_e2_1_0 = -h_streams[4][lane] + h_streams[5][lane];
    const s_t h_e3_1_0 = -h_streams[7][lane] + h_streams[9][lane];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][lane] + h_streams[7][lane];
    const s_t h_e1_2_0 = h_streams[3][lane] - h_streams[7][lane];
    const s_t h_e2_2_0 = -h_streams[4][lane] + h_streams[8][lane];
    const s_t h_e3_2_0 = -h_streams[6][lane] + h_streams[9][lane];
    const s_t h_near_2_0 = h_e0_2_0 + h_e1_2_0;
    const s_t h_far_2_0 = h_e2_2_0 + h_e3_2_0;
    const s_t h_across_2_0 = h_e0_2_0 - h_e1_2_0;
    const s_t h_along_2_0 = h_e2_2_0 - h_e3_2_0;
    const s_t h_g0_2_0 = h_far_2_0;
    const s_t h_g3_2_0 = -h_far_2_0 + h_near_2_0;
    const s_t h_g1_2_0 = h_across_2_0 + h_along_2_0;
    const s_t h_g2_2_0 = h_across_2_0 - h_along_2_0;
    const s_t ru_t0 = s_t(5)*u_g0_0_0;
    const s_t ru_t1 = s_t(5)*u_g0_1_0;
    const s_t ru_t2 = s_t(5)*u_g0_2_0;
    const s_t ru_g0_0_0 = fff0*ru_t0 + fff1*ru_t1 + fff2*ru_t2;
    const s_t ru_g0_1_0 = fff1*ru_t0 + fff3*ru_t1 + fff4*ru_t2;
    const s_t ru_g0_2_0 = fff2*ru_t0 + fff4*ru_t1 + fff5*ru_t2;
    const s_t ru_g1_0_0 = fff0*u_g1_0_0 + fff1*u_g1_1_0 + fff2*u_g1_2_0;
    const s_t ru_g1_1_0 = fff1*u_g1_0_0 + fff3*u_g1_1_0 + fff4*u_g1_2_0;
    const s_t ru_g1_2_0 = fff2*u_g1_0_0 + fff4*u_g1_1_0 + fff5*u_g1_2_0;
    const s_t ru_g2_0_0 = fff0*u_g2_0_0 + fff1*u_g2_1_0 + fff2*u_g2_2_0;
    const s_t ru_g2_1_0 = fff1*u_g2_0_0 + fff3*u_g2_1_0 + fff4*u_g2_2_0;
    const s_t ru_g2_2_0 = fff2*u_g2_0_0 + fff4*u_g2_1_0 + fff5*u_g2_2_0;
    const s_t ru_g3_0_0 = fff0*u_g3_0_0 + fff1*u_g3_1_0 + fff2*u_g3_2_0;
    const s_t ru_g3_1_0 = fff1*u_g3_0_0 + fff3*u_g3_1_0 + fff4*u_g3_2_0;
    const s_t ru_g3_2_0 = fff2*u_g3_0_0 + fff4*u_g3_1_0 + fff5*u_g3_2_0;
    const s_t rh_t0 = s_t(5)*h_g0_0_0;
    const s_t rh_t1 = s_t(5)*h_g0_1_0;
    const s_t rh_t2 = s_t(5)*h_g0_2_0;
    const s_t rh_g0_0_0 = fff0*rh_t0 + fff1*rh_t1 + fff2*rh_t2;
    const s_t rh_g0_1_0 = fff1*rh_t0 + fff3*rh_t1 + fff4*rh_t2;
    const s_t rh_g0_2_0 = fff2*rh_t0 + fff4*rh_t1 + fff5*rh_t2;
    const s_t rh_g1_0_0 = fff0*h_g1_0_0 + fff1*h_g1_1_0 + fff2*h_g1_2_0;
    const s_t rh_g1_1_0 = fff1*h_g1_0_0 + fff3*h_g1_1_0 + fff4*h_g1_2_0;
    const s_t rh_g1_2_0 = fff2*h_g1_0_0 + fff4*h_g1_1_0 + fff5*h_g1_2_0;
    const s_t rh_g2_0_0 = fff0*h_g2_0_0 + fff1*h_g2_1_0 + fff2*h_g2_2_0;
    const s_t rh_g2_1_0 = fff1*h_g2_0_0 + fff3*h_g2_1_0 + fff4*h_g2_2_0;
    const s_t rh_g2_2_0 = fff2*h_g2_0_0 + fff4*h_g2_1_0 + fff5*h_g2_2_0;
    const s_t rh_g3_0_0 = fff0*h_g3_0_0 + fff1*h_g3_1_0 + fff2*h_g3_2_0;
    const s_t rh_g3_1_0 = fff1*h_g3_0_0 + fff3*h_g3_1_0 + fff4*h_g3_2_0;
    const s_t rh_g3_2_0 = fff2*h_g3_0_0 + fff4*h_g3_1_0 + fff5*h_g3_2_0;
    energy0[lane] = ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0;
    energy1[lane] = h_g0_0_0*ru_g0_0_0 + h_g0_1_0*ru_g0_1_0 + h_g0_2_0*ru_g0_2_0 + h_g1_0_0*ru_g1_0_0 + h_g1_1_0*ru_g1_1_0 + h_g1_2_0*ru_g1_2_0 + h_g2_0_0*ru_g2_0_0 + h_g2_1_0*ru_g2_1_0 + h_g2_2_0*ru_g2_2_0 + h_g3_0_0*ru_g3_0_0 + h_g3_1_0*ru_g3_1_0 + h_g3_2_0*ru_g3_2_0;
    energy2[lane] = ((s_t(1) / s_t(2)))*h_g0_0_0*rh_g0_0_0 + ((s_t(1) / s_t(2)))*h_g0_1_0*rh_g0_1_0 + ((s_t(1) / s_t(2)))*h_g0_2_0*rh_g0_2_0 + ((s_t(1) / s_t(2)))*h_g1_0_0*rh_g1_0_0 + ((s_t(1) / s_t(2)))*h_g1_1_0*rh_g1_1_0 + ((s_t(1) / s_t(2)))*h_g1_2_0*rh_g1_2_0 + ((s_t(1) / s_t(2)))*h_g2_0_0*rh_g2_0_0 + ((s_t(1) / s_t(2)))*h_g2_1_0*rh_g2_1_0 + ((s_t(1) / s_t(2)))*h_g2_2_0*rh_g2_2_0 + ((s_t(1) / s_t(2)))*h_g3_0_0*rh_g3_0_0 + ((s_t(1) / s_t(2)))*h_g3_1_0*rh_g3_1_0 + ((s_t(1) / s_t(2)))*h_g3_2_0*rh_g3_2_0;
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
static SFEM_INLINE void laplace_d3_simplex_gradient_block(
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
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values[VS];
      s_t gu_ref1_values[VS];
      s_t gu_ref2_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref0_values[lane] = s_t(0);
        gu_ref1_values[lane] = s_t(0);
        gu_ref2_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          gu_ref0_values[lane] += u_shape0[lane] * gref0;
          gu_ref1_values[lane] += u_shape0[lane] * gref1;
          gu_ref2_values[lane] += u_shape0[lane] * gref2;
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
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t material0 = gu0*kappa;
    const s_t material1 = gu1*kappa;
    const s_t material2 = gu2*kappa;
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1_values[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2_values[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1 + loperand2_values[lane] * tref2;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_gradient_block(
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
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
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
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[1][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t material0 = gu0*kappa;
    const s_t material1 = gu1*kappa;
    const s_t material2 = gu2*kappa;
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
    const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
    const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      out_streams[0][lane] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][lane] += loperand0;
      out_streams[2][lane] += loperand1;
      out_streams[3][lane] += loperand2;
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_metric_gradient_block(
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
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t geom_metric_lane0 = geom_metric0[goff];
      const s_t geom_metric_lane1 = geom_metric1[goff];
      const s_t geom_metric_lane2 = geom_metric2[goff];
      const s_t geom_metric_lane3 = geom_metric3[goff];
      const s_t geom_metric_lane4 = geom_metric4[goff];
      const s_t geom_metric_lane5 = geom_metric5[goff];
      const s_t t0 = -u_streams[0][lane] + u_streams[1][lane];
      const s_t t1 = -u_streams[0][lane] + u_streams[2][lane];
      const s_t t2 = -u_streams[0][lane] + u_streams[3][lane];
      const s_t t3 = geom_metric_lane0*t0 + geom_metric_lane1*t1 + geom_metric_lane2*t2;
      const s_t t4 = geom_metric_lane1*t0 + geom_metric_lane3*t1 + geom_metric_lane4*t2;
      const s_t t5 = geom_metric_lane2*t0 + geom_metric_lane4*t1 + geom_metric_lane5*t2;
      out_streams[0][lane] += kappa*(-t3 - t4 - t5);
      out_streams[1][lane] += kappa*t3;
      out_streams[2][lane] += kappa*t4;
      out_streams[3][lane] += kappa*t5;
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_affine_gradient_block(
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
  static_assert(NS == 4, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_g_0_0 = -u_streams[0][lane] + u_streams[1][lane];
    const s_t u_g_1_0 = -u_streams[0][lane] + u_streams[2][lane];
    const s_t u_g_2_0 = -u_streams[0][lane] + u_streams[3][lane];
    const s_t r_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
    const s_t r_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
    const s_t r_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
    out_streams[0][lane] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][lane] += r_g_0_0;
    out_streams[2][lane] += r_g_1_0;
    out_streams[3][lane] += r_g_2_0;
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet10_affine_gradient_block(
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
  static_assert(NS == 10, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t u_e0_0_0 = -u_streams[0][lane] + u_streams[4][lane];
    const s_t u_e1_0_0 = u_streams[1][lane] - u_streams[4][lane];
    const s_t u_e2_0_0 = u_streams[5][lane] - u_streams[6][lane];
    const s_t u_e3_0_0 = -u_streams[7][lane] + u_streams[8][lane];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][lane] + u_streams[6][lane];
    const s_t u_e1_1_0 = u_streams[2][lane] - u_streams[6][lane];
    const s_t u_e2_1_0 = -u_streams[4][lane] + u_streams[5][lane];
    const s_t u_e3_1_0 = -u_streams[7][lane] + u_streams[9][lane];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][lane] + u_streams[7][lane];
    const s_t u_e1_2_0 = u_streams[3][lane] - u_streams[7][lane];
    const s_t u_e2_2_0 = -u_streams[4][lane] + u_streams[8][lane];
    const s_t u_e3_2_0 = -u_streams[6][lane] + u_streams[9][lane];
    const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
    const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
    const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
    const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
    const s_t u_g0_2_0 = u_far_2_0;
    const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
    const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
    const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
    const s_t r_t0 = s_t(5)*u_g0_0_0;
    const s_t r_t1 = s_t(5)*u_g0_1_0;
    const s_t r_t2 = s_t(5)*u_g0_2_0;
    const s_t r_g0_0_0 = fff0*r_t0 + fff1*r_t1 + fff2*r_t2;
    const s_t r_g0_1_0 = fff1*r_t0 + fff3*r_t1 + fff4*r_t2;
    const s_t r_g0_2_0 = fff2*r_t0 + fff4*r_t1 + fff5*r_t2;
    const s_t r_g1_0_0 = fff0*u_g1_0_0 + fff1*u_g1_1_0 + fff2*u_g1_2_0;
    const s_t r_g1_1_0 = fff1*u_g1_0_0 + fff3*u_g1_1_0 + fff4*u_g1_2_0;
    const s_t r_g1_2_0 = fff2*u_g1_0_0 + fff4*u_g1_1_0 + fff5*u_g1_2_0;
    const s_t r_g2_0_0 = fff0*u_g2_0_0 + fff1*u_g2_1_0 + fff2*u_g2_2_0;
    const s_t r_g2_1_0 = fff1*u_g2_0_0 + fff3*u_g2_1_0 + fff4*u_g2_2_0;
    const s_t r_g2_2_0 = fff2*u_g2_0_0 + fff4*u_g2_1_0 + fff5*u_g2_2_0;
    const s_t r_g3_0_0 = fff0*u_g3_0_0 + fff1*u_g3_1_0 + fff2*u_g3_2_0;
    const s_t r_g3_1_0 = fff1*u_g3_0_0 + fff3*u_g3_1_0 + fff4*u_g3_2_0;
    const s_t r_g3_2_0 = fff2*u_g3_0_0 + fff4*u_g3_1_0 + fff5*u_g3_2_0;
    const s_t r_along_2_0 = r_g1_2_0 - r_g2_2_0;
    const s_t r_across_2_0 = r_g1_2_0 + r_g2_2_0;
    const s_t r_far_2_0 = r_g0_2_0 - r_g3_2_0;
    const s_t r_near_2_0 = r_g3_2_0;
    const s_t r_e3_2_0 = -r_along_2_0 + r_far_2_0;
    const s_t r_e2_2_0 = r_along_2_0 + r_far_2_0;
    const s_t r_e1_2_0 = -r_across_2_0 + r_near_2_0;
    const s_t r_e0_2_0 = r_across_2_0 + r_near_2_0;
    const s_t r_along_1_0 = r_g1_1_0 - r_g3_1_0;
    const s_t r_across_1_0 = r_g1_1_0 + r_g3_1_0;
    const s_t r_far_1_0 = r_g0_1_0 - r_g2_1_0;
    const s_t r_near_1_0 = r_g2_1_0;
    const s_t r_e3_1_0 = -r_along_1_0 + r_far_1_0;
    const s_t r_e2_1_0 = r_along_1_0 + r_far_1_0;
    const s_t r_e1_1_0 = -r_across_1_0 + r_near_1_0;
    const s_t r_e0_1_0 = r_across_1_0 + r_near_1_0;
    const s_t r_along_0_0 = r_g2_0_0 - r_g3_0_0;
    const s_t r_across_0_0 = r_g2_0_0 + r_g3_0_0;
    const s_t r_far_0_0 = r_g0_0_0 - r_g1_0_0;
    const s_t r_near_0_0 = r_g1_0_0;
    const s_t r_e3_0_0 = -r_along_0_0 + r_far_0_0;
    const s_t r_e2_0_0 = r_along_0_0 + r_far_0_0;
    const s_t r_e1_0_0 = -r_across_0_0 + r_near_0_0;
    const s_t r_e0_0_0 = r_across_0_0 + r_near_0_0;
    out_streams[0][lane] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][lane] += r_e1_0_0;
    out_streams[2][lane] += r_e1_1_0;
    out_streams[3][lane] += r_e1_2_0;
    out_streams[4][lane] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[5][lane] += r_e2_0_0 + r_e2_1_0;
    out_streams[6][lane] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[7][lane] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[8][lane] += r_e2_2_0 + r_e3_0_0;
    out_streams[9][lane] += r_e3_1_0 + r_e3_2_0;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_apply_block(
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
        const s_t *const RSTR h_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t grad_h_ref0_values[VS];
      s_t grad_h_ref1_values[VS];
      s_t grad_h_ref2_values[VS];
      s_t loperand0_values[VS];
      s_t loperand1_values[VS];
      s_t loperand2_values[VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        grad_h_ref0_values[lane] = s_t(0);
        grad_h_ref1_values[lane] = s_t(0);
        grad_h_ref2_values[lane] = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR h_shape0 = h_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          grad_h_ref0_values[lane] += h_shape0[lane] * gref0;
          grad_h_ref1_values[lane] += h_shape0[lane] * gref1;
          grad_h_ref2_values[lane] += h_shape0[lane] * gref2;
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
      const s_t grad_h_ref0 = grad_h_ref0_values[lane];
      const s_t grad_h_ref1 = grad_h_ref1_values[lane];
      const s_t grad_h_ref2 = grad_h_ref2_values[lane];
    const s_t idet = s_t(1) / det_lane0;
    const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
    const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
    const s_t material0 = kappa*trial_grad0;
    const s_t material1 = kappa*trial_grad1;
    const s_t material2 = kappa*trial_grad2;
      loperand0_values[lane] = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
      loperand1_values[lane] = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
      loperand2_values[lane] = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[shape];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out_shape0[lane] += loperand0_values[lane] * tref0 + loperand1_values[lane] * tref1 + loperand2_values[lane] * tref2;
        }
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_apply_block(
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
        const s_t kappa,
        const s_t *const RSTR h_streams[NS * 1],
        s_t *const RSTR out_streams[NS * 1]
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
      const s_t grad_h_ref0 = -(h_streams[0][lane]) + h_streams[1][lane];
      const s_t grad_h_ref1 = -(h_streams[0][lane]) + h_streams[2][lane];
      const s_t grad_h_ref2 = -(h_streams[0][lane]) + h_streams[3][lane];
      const s_t idet = s_t(1) / det_lane0;
      const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
      const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
    const s_t material0 = kappa*trial_grad0;
    const s_t material1 = kappa*trial_grad1;
    const s_t material2 = kappa*trial_grad2;
    const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
    const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
    const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
      out_streams[0][lane] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][lane] += loperand0;
      out_streams[2][lane] += loperand1;
      out_streams[3][lane] += loperand2;
      }
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_metric_apply_block(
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
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t geom_metric_lane0 = geom_metric0[goff];
      const s_t geom_metric_lane1 = geom_metric1[goff];
      const s_t geom_metric_lane2 = geom_metric2[goff];
      const s_t geom_metric_lane3 = geom_metric3[goff];
      const s_t geom_metric_lane4 = geom_metric4[goff];
      const s_t geom_metric_lane5 = geom_metric5[goff];
      const s_t t0 = -h_streams[0][lane] + h_streams[1][lane];
      const s_t t1 = -h_streams[0][lane] + h_streams[2][lane];
      const s_t t2 = -h_streams[0][lane] + h_streams[3][lane];
      const s_t t3 = geom_metric_lane0*t0 + geom_metric_lane1*t1 + geom_metric_lane2*t2;
      const s_t t4 = geom_metric_lane1*t0 + geom_metric_lane3*t1 + geom_metric_lane4*t2;
      const s_t t5 = geom_metric_lane2*t0 + geom_metric_lane4*t1 + geom_metric_lane5*t2;
      out_streams[0][lane] += kappa*(-t3 - t4 - t5);
      out_streams[1][lane] += kappa*t3;
      out_streams[2][lane] += kappa*t4;
      out_streams[3][lane] += kappa*t5;
    }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet4_affine_apply_block(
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
  static_assert(NS == 4, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t h_g_0_0 = -h_streams[0][lane] + h_streams[1][lane];
    const s_t h_g_1_0 = -h_streams[0][lane] + h_streams[2][lane];
    const s_t h_g_2_0 = -h_streams[0][lane] + h_streams[3][lane];
    const s_t r_g_0_0 = fff0*h_g_0_0 + fff1*h_g_1_0 + fff2*h_g_2_0;
    const s_t r_g_1_0 = fff1*h_g_0_0 + fff3*h_g_1_0 + fff4*h_g_2_0;
    const s_t r_g_2_0 = fff2*h_g_0_0 + fff4*h_g_1_0 + fff5*h_g_2_0;
    out_streams[0][lane] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][lane] += r_g_0_0;
    out_streams[2][lane] += r_g_1_0;
    out_streams[3][lane] += r_g_2_0;
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void laplace_d3_simplex_tet10_affine_apply_block(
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
  static_assert(NS == 10, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[lane]*metric_scale;
    const s_t fff1 = geom_metric1[lane]*metric_scale;
    const s_t fff2 = geom_metric2[lane]*metric_scale;
    const s_t fff3 = geom_metric3[lane]*metric_scale;
    const s_t fff4 = geom_metric4[lane]*metric_scale;
    const s_t fff5 = geom_metric5[lane]*metric_scale;
    const s_t h_e0_0_0 = -h_streams[0][lane] + h_streams[4][lane];
    const s_t h_e1_0_0 = h_streams[1][lane] - h_streams[4][lane];
    const s_t h_e2_0_0 = h_streams[5][lane] - h_streams[6][lane];
    const s_t h_e3_0_0 = -h_streams[7][lane] + h_streams[8][lane];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][lane] + h_streams[6][lane];
    const s_t h_e1_1_0 = h_streams[2][lane] - h_streams[6][lane];
    const s_t h_e2_1_0 = -h_streams[4][lane] + h_streams[5][lane];
    const s_t h_e3_1_0 = -h_streams[7][lane] + h_streams[9][lane];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][lane] + h_streams[7][lane];
    const s_t h_e1_2_0 = h_streams[3][lane] - h_streams[7][lane];
    const s_t h_e2_2_0 = -h_streams[4][lane] + h_streams[8][lane];
    const s_t h_e3_2_0 = -h_streams[6][lane] + h_streams[9][lane];
    const s_t h_near_2_0 = h_e0_2_0 + h_e1_2_0;
    const s_t h_far_2_0 = h_e2_2_0 + h_e3_2_0;
    const s_t h_across_2_0 = h_e0_2_0 - h_e1_2_0;
    const s_t h_along_2_0 = h_e2_2_0 - h_e3_2_0;
    const s_t h_g0_2_0 = h_far_2_0;
    const s_t h_g3_2_0 = -h_far_2_0 + h_near_2_0;
    const s_t h_g1_2_0 = h_across_2_0 + h_along_2_0;
    const s_t h_g2_2_0 = h_across_2_0 - h_along_2_0;
    const s_t r_t0 = s_t(5)*h_g0_0_0;
    const s_t r_t1 = s_t(5)*h_g0_1_0;
    const s_t r_t2 = s_t(5)*h_g0_2_0;
    const s_t r_g0_0_0 = fff0*r_t0 + fff1*r_t1 + fff2*r_t2;
    const s_t r_g0_1_0 = fff1*r_t0 + fff3*r_t1 + fff4*r_t2;
    const s_t r_g0_2_0 = fff2*r_t0 + fff4*r_t1 + fff5*r_t2;
    const s_t r_g1_0_0 = fff0*h_g1_0_0 + fff1*h_g1_1_0 + fff2*h_g1_2_0;
    const s_t r_g1_1_0 = fff1*h_g1_0_0 + fff3*h_g1_1_0 + fff4*h_g1_2_0;
    const s_t r_g1_2_0 = fff2*h_g1_0_0 + fff4*h_g1_1_0 + fff5*h_g1_2_0;
    const s_t r_g2_0_0 = fff0*h_g2_0_0 + fff1*h_g2_1_0 + fff2*h_g2_2_0;
    const s_t r_g2_1_0 = fff1*h_g2_0_0 + fff3*h_g2_1_0 + fff4*h_g2_2_0;
    const s_t r_g2_2_0 = fff2*h_g2_0_0 + fff4*h_g2_1_0 + fff5*h_g2_2_0;
    const s_t r_g3_0_0 = fff0*h_g3_0_0 + fff1*h_g3_1_0 + fff2*h_g3_2_0;
    const s_t r_g3_1_0 = fff1*h_g3_0_0 + fff3*h_g3_1_0 + fff4*h_g3_2_0;
    const s_t r_g3_2_0 = fff2*h_g3_0_0 + fff4*h_g3_1_0 + fff5*h_g3_2_0;
    const s_t r_along_2_0 = r_g1_2_0 - r_g2_2_0;
    const s_t r_across_2_0 = r_g1_2_0 + r_g2_2_0;
    const s_t r_far_2_0 = r_g0_2_0 - r_g3_2_0;
    const s_t r_near_2_0 = r_g3_2_0;
    const s_t r_e3_2_0 = -r_along_2_0 + r_far_2_0;
    const s_t r_e2_2_0 = r_along_2_0 + r_far_2_0;
    const s_t r_e1_2_0 = -r_across_2_0 + r_near_2_0;
    const s_t r_e0_2_0 = r_across_2_0 + r_near_2_0;
    const s_t r_along_1_0 = r_g1_1_0 - r_g3_1_0;
    const s_t r_across_1_0 = r_g1_1_0 + r_g3_1_0;
    const s_t r_far_1_0 = r_g0_1_0 - r_g2_1_0;
    const s_t r_near_1_0 = r_g2_1_0;
    const s_t r_e3_1_0 = -r_along_1_0 + r_far_1_0;
    const s_t r_e2_1_0 = r_along_1_0 + r_far_1_0;
    const s_t r_e1_1_0 = -r_across_1_0 + r_near_1_0;
    const s_t r_e0_1_0 = r_across_1_0 + r_near_1_0;
    const s_t r_along_0_0 = r_g2_0_0 - r_g3_0_0;
    const s_t r_across_0_0 = r_g2_0_0 + r_g3_0_0;
    const s_t r_far_0_0 = r_g0_0_0 - r_g1_0_0;
    const s_t r_near_0_0 = r_g1_0_0;
    const s_t r_e3_0_0 = -r_along_0_0 + r_far_0_0;
    const s_t r_e2_0_0 = r_along_0_0 + r_far_0_0;
    const s_t r_e1_0_0 = -r_across_0_0 + r_near_0_0;
    const s_t r_e0_0_0 = r_across_0_0 + r_near_0_0;
    out_streams[0][lane] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][lane] += r_e1_0_0;
    out_streams[2][lane] += r_e1_1_0;
    out_streams[3][lane] += r_e1_2_0;
    out_streams[4][lane] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[5][lane] += r_e2_0_0 + r_e2_1_0;
    out_streams[6][lane] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[7][lane] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[8][lane] += r_e2_2_0 + r_e3_0_0;
    out_streams[9][lane] += r_e3_1_0 + r_e3_2_0;
  }
}

} // namespace codegen
} // namespace sfem

#endif
