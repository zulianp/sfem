#ifndef LAPLACE_D3_SIMPLEX_LOCAL_CUH
#define LAPLACE_D3_SIMPLEX_LOCAL_CUH
#include <math.h>
#include <stddef.h>
#if defined(__has_include)
#if __has_include("sfem_base.hpp")
#include "sfem_base.hpp"
#define SFEM_GENERATED_SCALAR_T
#endif
#endif
#include "kernel_math.cuh"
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
static __host__ __device__ __forceinline__ void laplace_d3_simplex_objective_at_state_block(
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
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
        }
      }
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
      const s_t gu_ref0 = gu_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
      }
    }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_simplex_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, grad_ref_x, grad_ref_y, grad_ref_z, q_weight, kappa, u_streams, value);
    return;
  }
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t grad_h_ref0_values;
      s_t gu_ref1_values;
      s_t grad_h_ref1_values;
      s_t gu_ref2_values;
      s_t grad_h_ref2_values;
      {
        gu_ref0_values = s_t(0);
        grad_h_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        grad_h_ref2_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        const s_t *const RSTR h_shape0 = h_streams[shape];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          grad_h_ref0_values += h_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          grad_h_ref1_values += h_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
          grad_h_ref2_values += h_shape0[0] * gref2;
        }
      }
      s_t gu_base_v[3];
      s_t trial_grad_v[3];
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
      const s_t gu_ref0 = gu_ref0_values;
      const s_t grad_h_ref0 = grad_h_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t grad_h_ref1 = grad_h_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
      const s_t grad_h_ref2 = grad_h_ref2_values;
    const s_t idet = s_t(1) / det_value0;
    gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
    gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
    gu_base_v[2] = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    trial_grad_v[2] = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        {
          const ptrdiff_t goff = q * geometry_stride + 0;
          const s_t det_value0 = det0[goff];
          const s_t gu0 = gu_base_v[0] + alpha * trial_grad_v[0];
          const s_t gu1 = gu_base_v[1] + alpha * trial_grad_v[1];
          const s_t gu2 = gu_base_v[2] + alpha * trial_grad_v[2];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_objective_at_state_block(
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
    {
      const s_t qw = (s_t(1) / s_t(6));
      {
      const ptrdiff_t goff = 0;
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[1][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_simplex_tet4_objective_at_state_block<s_t, NS>(adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, kappa, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(6));
      s_t gu_base_v[3];
      s_t trial_grad_v[3];
      {
      const ptrdiff_t goff = 0;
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[1][0];
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[1][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[2][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t grad_h_ref2 = -(h_streams[0][0]) + h_streams[3][0];
      const s_t idet = s_t(1) / det_value0;
      gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
      gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
      gu_base_v[2] = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
      trial_grad_v[2] = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        {
          const ptrdiff_t goff = 0;
          const s_t det_value0 = det0[goff];
          const s_t gu0 = gu_base_v[0] + alpha * trial_grad_v[0];
          const s_t gu1 = gu_base_v[1] + alpha * trial_grad_v[1];
          const s_t gu2 = gu_base_v[2] + alpha * trial_grad_v[2];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*kappa*(pow_2(gu0) + pow_2(gu1) + pow_2(gu2)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_metric_objective_at_state_block(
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
    {
      const ptrdiff_t goff = 0;
      const s_t geom_metric_value0 = geom_metric0[goff];
      const s_t geom_metric_value1 = geom_metric1[goff];
      const s_t geom_metric_value2 = geom_metric2[goff];
      const s_t geom_metric_value3 = geom_metric3[goff];
      const s_t geom_metric_value4 = geom_metric4[goff];
      const s_t geom_metric_value5 = geom_metric5[goff];
      const s_t t0 = -u_streams[0][0] + u_streams[1][0];
      const s_t t1 = -u_streams[0][0] + u_streams[2][0];
      const s_t t2 = -u_streams[0][0] + u_streams[3][0];
      const s_t t3 = geom_metric_value0*t0 + geom_metric_value1*t1 + geom_metric_value2*t2;
      const s_t t4 = geom_metric_value1*t0 + geom_metric_value3*t1 + geom_metric_value4*t2;
      const s_t t5 = geom_metric_value2*t0 + geom_metric_value4*t1 + geom_metric_value5*t2;
      value[0] += ((s_t(1) / s_t(2)))*kappa*(t3*(-u_streams[0][0] + u_streams[1][0]) + t4*(-u_streams[0][0] + u_streams[2][0]) + t5*(-u_streams[0][0] + u_streams[3][0]));
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_metric_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    laplace_d3_simplex_tet4_metric_objective_at_state_block<s_t, NS>(geom_metric0, geom_metric1, geom_metric2, geom_metric3, geom_metric4, geom_metric5, kappa, u_streams, value);
    return;
  }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      {
        const ptrdiff_t goff = 0;
        const s_t geom_metric_value0 = geom_metric0[goff];
        const s_t geom_metric_value1 = geom_metric1[goff];
        const s_t geom_metric_value2 = geom_metric2[goff];
        const s_t geom_metric_value3 = geom_metric3[goff];
        const s_t geom_metric_value4 = geom_metric4[goff];
        const s_t geom_metric_value5 = geom_metric5[goff];
        const s_t u_step0 = u_streams[0][0] + alpha * h_streams[0][0];
        const s_t u_step1 = u_streams[1][0] + alpha * h_streams[1][0];
        const s_t u_step2 = u_streams[2][0] + alpha * h_streams[2][0];
        const s_t u_step3 = u_streams[3][0] + alpha * h_streams[3][0];
        const s_t t0 = -u_step0 + u_step1;
        const s_t t1 = -u_step0 + u_step2;
        const s_t t2 = -u_step0 + u_step3;
        const s_t t3 = geom_metric_value0*t0 + geom_metric_value1*t1 + geom_metric_value2*t2;
        const s_t t4 = geom_metric_value1*t0 + geom_metric_value3*t1 + geom_metric_value4*t2;
        const s_t t5 = geom_metric_value2*t0 + geom_metric_value4*t1 + geom_metric_value5*t2;
        value[step * value_stride + 0] += ((s_t(1) / s_t(2)))*kappa*(t3*(-u_step0 + u_step1) + t4*(-u_step0 + u_step2) + t5*(-u_step0 + u_step3));
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_affine_objective_block(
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
  static_assert(NS == 4, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    {
      const s_t metric_scale = kappa;
      const s_t fff0 = geom_metric0[0]*metric_scale;
      const s_t fff1 = geom_metric1[0]*metric_scale;
      const s_t fff2 = geom_metric2[0]*metric_scale;
      const s_t fff3 = geom_metric3[0]*metric_scale;
      const s_t fff4 = geom_metric4[0]*metric_scale;
      const s_t fff5 = geom_metric5[0]*metric_scale;
      const s_t u_g_0_0 = -u_streams[0][0] + u_streams[1][0];
      const s_t u_g_1_0 = -u_streams[0][0] + u_streams[2][0];
      const s_t u_g_2_0 = -u_streams[0][0] + u_streams[3][0];
      const s_t ru_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
      const s_t ru_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
      const s_t ru_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
      value[0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0;
    }
    return;
  }
  {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[1][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[2][0];
    const s_t u_g_2_0 = -u_streams[0][0] + u_streams[3][0];
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[1][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[2][0];
    const s_t h_g_2_0 = -h_streams[0][0] + h_streams[3][0];
    const s_t ru_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
    const s_t ru_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
    const s_t ru_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
    const s_t rh_g_0_0 = fff0*h_g_0_0 + fff1*h_g_1_0 + fff2*h_g_2_0;
    const s_t rh_g_1_0 = fff1*h_g_0_0 + fff3*h_g_1_0 + fff4*h_g_2_0;
    const s_t rh_g_2_0 = fff2*h_g_0_0 + fff4*h_g_1_0 + fff5*h_g_2_0;
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0;
    value[1 * value_stride + 0] += h_g_0_0*ru_g_0_0 + h_g_1_0*ru_g_1_0 + h_g_2_0*ru_g_2_0;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_g_0_0*rh_g_0_0 + ((s_t(1) / s_t(2)))*h_g_1_0*rh_g_1_0 + ((s_t(1) / s_t(2)))*h_g_2_0*rh_g_2_0;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet10_affine_objective_block(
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
  static_assert(NS == 10, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    {
      const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
      const s_t fff0 = geom_metric0[0]*metric_scale;
      const s_t fff1 = geom_metric1[0]*metric_scale;
      const s_t fff2 = geom_metric2[0]*metric_scale;
      const s_t fff3 = geom_metric3[0]*metric_scale;
      const s_t fff4 = geom_metric4[0]*metric_scale;
      const s_t fff5 = geom_metric5[0]*metric_scale;
      const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[4][0];
      const s_t u_e1_0_0 = u_streams[1][0] - u_streams[4][0];
      const s_t u_e2_0_0 = u_streams[5][0] - u_streams[6][0];
      const s_t u_e3_0_0 = -u_streams[7][0] + u_streams[8][0];
      const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
      const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
      const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
      const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
      const s_t u_g0_0_0 = u_far_0_0;
      const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
      const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
      const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
      const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[6][0];
      const s_t u_e1_1_0 = u_streams[2][0] - u_streams[6][0];
      const s_t u_e2_1_0 = -u_streams[4][0] + u_streams[5][0];
      const s_t u_e3_1_0 = -u_streams[7][0] + u_streams[9][0];
      const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
      const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
      const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
      const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
      const s_t u_g0_1_0 = u_far_1_0;
      const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
      const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
      const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
      const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[7][0];
      const s_t u_e1_2_0 = u_streams[3][0] - u_streams[7][0];
      const s_t u_e2_2_0 = -u_streams[4][0] + u_streams[8][0];
      const s_t u_e3_2_0 = -u_streams[6][0] + u_streams[9][0];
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
      value[0] += ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0;
    }
    return;
  }
  {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[4][0];
    const s_t u_e1_0_0 = u_streams[1][0] - u_streams[4][0];
    const s_t u_e2_0_0 = u_streams[5][0] - u_streams[6][0];
    const s_t u_e3_0_0 = -u_streams[7][0] + u_streams[8][0];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[6][0];
    const s_t u_e1_1_0 = u_streams[2][0] - u_streams[6][0];
    const s_t u_e2_1_0 = -u_streams[4][0] + u_streams[5][0];
    const s_t u_e3_1_0 = -u_streams[7][0] + u_streams[9][0];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[7][0];
    const s_t u_e1_2_0 = u_streams[3][0] - u_streams[7][0];
    const s_t u_e2_2_0 = -u_streams[4][0] + u_streams[8][0];
    const s_t u_e3_2_0 = -u_streams[6][0] + u_streams[9][0];
    const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
    const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
    const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
    const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
    const s_t u_g0_2_0 = u_far_2_0;
    const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
    const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
    const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
    const s_t h_e0_0_0 = -h_streams[0][0] + h_streams[4][0];
    const s_t h_e1_0_0 = h_streams[1][0] - h_streams[4][0];
    const s_t h_e2_0_0 = h_streams[5][0] - h_streams[6][0];
    const s_t h_e3_0_0 = -h_streams[7][0] + h_streams[8][0];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][0] + h_streams[6][0];
    const s_t h_e1_1_0 = h_streams[2][0] - h_streams[6][0];
    const s_t h_e2_1_0 = -h_streams[4][0] + h_streams[5][0];
    const s_t h_e3_1_0 = -h_streams[7][0] + h_streams[9][0];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][0] + h_streams[7][0];
    const s_t h_e1_2_0 = h_streams[3][0] - h_streams[7][0];
    const s_t h_e2_2_0 = -h_streams[4][0] + h_streams[8][0];
    const s_t h_e3_2_0 = -h_streams[6][0] + h_streams[9][0];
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
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0;
    value[1 * value_stride + 0] += h_g0_0_0*ru_g0_0_0 + h_g0_1_0*ru_g0_1_0 + h_g0_2_0*ru_g0_2_0 + h_g1_0_0*ru_g1_0_0 + h_g1_1_0*ru_g1_1_0 + h_g1_2_0*ru_g1_2_0 + h_g2_0_0*ru_g2_0_0 + h_g2_1_0*ru_g2_1_0 + h_g2_2_0*ru_g2_2_0 + h_g3_0_0*ru_g3_0_0 + h_g3_1_0*ru_g3_1_0 + h_g3_2_0*ru_g3_2_0;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_g0_0_0*rh_g0_0_0 + ((s_t(1) / s_t(2)))*h_g0_1_0*rh_g0_1_0 + ((s_t(1) / s_t(2)))*h_g0_2_0*rh_g0_2_0 + ((s_t(1) / s_t(2)))*h_g1_0_0*rh_g1_0_0 + ((s_t(1) / s_t(2)))*h_g1_1_0*rh_g1_1_0 + ((s_t(1) / s_t(2)))*h_g1_2_0*rh_g1_2_0 + ((s_t(1) / s_t(2)))*h_g2_0_0*rh_g2_0_0 + ((s_t(1) / s_t(2)))*h_g2_1_0*rh_g2_1_0 + ((s_t(1) / s_t(2)))*h_g2_2_0*rh_g2_2_0 + ((s_t(1) / s_t(2)))*h_g3_0_0*rh_g3_0_0 + ((s_t(1) / s_t(2)))*h_g3_1_0*rh_g3_1_0 + ((s_t(1) / s_t(2)))*h_g3_2_0*rh_g3_2_0;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_gradient_block(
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
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[shape];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
        }
      }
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
      const s_t gu_ref0 = gu_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    const s_t material0 = gu0*kappa;
    const s_t material1 = gu1*kappa;
    const s_t material2 = gu2*kappa;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1_values = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2_values = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[shape];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1 + loperand2_values * tref2;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_gradient_block(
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
    {
      const s_t qw = (s_t(1) / s_t(6));
      {
      const ptrdiff_t goff = 0;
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[1][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    const s_t material0 = gu0*kappa;
    const s_t material1 = gu1*kappa;
    const s_t material2 = gu2*kappa;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    const s_t loperand1 = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    const s_t loperand2 = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      out_streams[0][0] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][0] += loperand0;
      out_streams[2][0] += loperand1;
      out_streams[3][0] += loperand2;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_metric_gradient_block(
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
    {
      const ptrdiff_t goff = 0;
      const s_t geom_metric_value0 = geom_metric0[goff];
      const s_t geom_metric_value1 = geom_metric1[goff];
      const s_t geom_metric_value2 = geom_metric2[goff];
      const s_t geom_metric_value3 = geom_metric3[goff];
      const s_t geom_metric_value4 = geom_metric4[goff];
      const s_t geom_metric_value5 = geom_metric5[goff];
      const s_t t0 = -u_streams[0][0] + u_streams[1][0];
      const s_t t1 = -u_streams[0][0] + u_streams[2][0];
      const s_t t2 = -u_streams[0][0] + u_streams[3][0];
      const s_t t3 = geom_metric_value0*t0 + geom_metric_value1*t1 + geom_metric_value2*t2;
      const s_t t4 = geom_metric_value1*t0 + geom_metric_value3*t1 + geom_metric_value4*t2;
      const s_t t5 = geom_metric_value2*t0 + geom_metric_value4*t1 + geom_metric_value5*t2;
      out_streams[0][0] += kappa*(-t3 - t4 - t5);
      out_streams[1][0] += kappa*t3;
      out_streams[2][0] += kappa*t4;
      out_streams[3][0] += kappa*t5;
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_affine_gradient_block(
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
  static_assert(NS == 4, "NS does not match the element");
  {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[1][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[2][0];
    const s_t u_g_2_0 = -u_streams[0][0] + u_streams[3][0];
    const s_t r_g_0_0 = fff0*u_g_0_0 + fff1*u_g_1_0 + fff2*u_g_2_0;
    const s_t r_g_1_0 = fff1*u_g_0_0 + fff3*u_g_1_0 + fff4*u_g_2_0;
    const s_t r_g_2_0 = fff2*u_g_0_0 + fff4*u_g_1_0 + fff5*u_g_2_0;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][0] += r_g_0_0;
    out_streams[2][0] += r_g_1_0;
    out_streams[3][0] += r_g_2_0;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet10_affine_gradient_block(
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
  static_assert(NS == 10, "NS does not match the element");
  {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[4][0];
    const s_t u_e1_0_0 = u_streams[1][0] - u_streams[4][0];
    const s_t u_e2_0_0 = u_streams[5][0] - u_streams[6][0];
    const s_t u_e3_0_0 = -u_streams[7][0] + u_streams[8][0];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[6][0];
    const s_t u_e1_1_0 = u_streams[2][0] - u_streams[6][0];
    const s_t u_e2_1_0 = -u_streams[4][0] + u_streams[5][0];
    const s_t u_e3_1_0 = -u_streams[7][0] + u_streams[9][0];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[7][0];
    const s_t u_e1_2_0 = u_streams[3][0] - u_streams[7][0];
    const s_t u_e2_2_0 = -u_streams[4][0] + u_streams[8][0];
    const s_t u_e3_2_0 = -u_streams[6][0] + u_streams[9][0];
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
    out_streams[0][0] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][0] += r_e1_0_0;
    out_streams[2][0] += r_e1_1_0;
    out_streams[3][0] += r_e1_2_0;
    out_streams[4][0] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[5][0] += r_e2_0_0 + r_e2_1_0;
    out_streams[6][0] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[7][0] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[8][0] += r_e2_2_0 + r_e3_0_0;
    out_streams[9][0] += r_e3_1_0 + r_e3_2_0;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_apply_block(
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
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t grad_h_ref0_values;
      s_t grad_h_ref1_values;
      s_t grad_h_ref2_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      {
        grad_h_ref0_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        grad_h_ref2_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR h_shape0 = h_streams[shape];
        {
          grad_h_ref0_values += h_shape0[0] * gref0;
          grad_h_ref1_values += h_shape0[0] * gref1;
          grad_h_ref2_values += h_shape0[0] * gref2;
        }
      }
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
      const s_t grad_h_ref0 = grad_h_ref0_values;
      const s_t grad_h_ref1 = grad_h_ref1_values;
      const s_t grad_h_ref2 = grad_h_ref2_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
    const s_t trial_grad2 = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
    const s_t material0 = kappa*trial_grad0;
    const s_t material1 = kappa*trial_grad1;
    const s_t material2 = kappa*trial_grad2;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1_values = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2_values = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[shape];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1 + loperand2_values * tref2;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_apply_block(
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
    {
      const s_t qw = (s_t(1) / s_t(6));
      {
      const ptrdiff_t goff = 0;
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
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[1][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[2][0];
      const s_t grad_h_ref2 = -(h_streams[0][0]) + h_streams[3][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
      const s_t trial_grad2 = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
    const s_t material0 = kappa*trial_grad0;
    const s_t material1 = kappa*trial_grad1;
    const s_t material2 = kappa*trial_grad2;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    const s_t loperand1 = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    const s_t loperand2 = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      out_streams[0][0] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][0] += loperand0;
      out_streams[2][0] += loperand1;
      out_streams[3][0] += loperand2;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_metric_apply_block(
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
    {
      const ptrdiff_t goff = 0;
      const s_t geom_metric_value0 = geom_metric0[goff];
      const s_t geom_metric_value1 = geom_metric1[goff];
      const s_t geom_metric_value2 = geom_metric2[goff];
      const s_t geom_metric_value3 = geom_metric3[goff];
      const s_t geom_metric_value4 = geom_metric4[goff];
      const s_t geom_metric_value5 = geom_metric5[goff];
      const s_t t0 = -h_streams[0][0] + h_streams[1][0];
      const s_t t1 = -h_streams[0][0] + h_streams[2][0];
      const s_t t2 = -h_streams[0][0] + h_streams[3][0];
      const s_t t3 = geom_metric_value0*t0 + geom_metric_value1*t1 + geom_metric_value2*t2;
      const s_t t4 = geom_metric_value1*t0 + geom_metric_value3*t1 + geom_metric_value4*t2;
      const s_t t5 = geom_metric_value2*t0 + geom_metric_value4*t1 + geom_metric_value5*t2;
      out_streams[0][0] += kappa*(-t3 - t4 - t5);
      out_streams[1][0] += kappa*t3;
      out_streams[2][0] += kappa*t4;
      out_streams[3][0] += kappa*t5;
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet4_affine_apply_block(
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
  static_assert(NS == 4, "NS does not match the element");
  {
    const s_t metric_scale = kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[1][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[2][0];
    const s_t h_g_2_0 = -h_streams[0][0] + h_streams[3][0];
    const s_t r_g_0_0 = fff0*h_g_0_0 + fff1*h_g_1_0 + fff2*h_g_2_0;
    const s_t r_g_1_0 = fff1*h_g_0_0 + fff3*h_g_1_0 + fff4*h_g_2_0;
    const s_t r_g_2_0 = fff2*h_g_0_0 + fff4*h_g_1_0 + fff5*h_g_2_0;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][0] += r_g_0_0;
    out_streams[2][0] += r_g_1_0;
    out_streams[3][0] += r_g_2_0;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void laplace_d3_simplex_tet10_affine_apply_block(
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
  static_assert(NS == 10, "NS does not match the element");
  {
    const s_t metric_scale = ((s_t(1) / s_t(5)))*kappa;
    const s_t fff0 = geom_metric0[0]*metric_scale;
    const s_t fff1 = geom_metric1[0]*metric_scale;
    const s_t fff2 = geom_metric2[0]*metric_scale;
    const s_t fff3 = geom_metric3[0]*metric_scale;
    const s_t fff4 = geom_metric4[0]*metric_scale;
    const s_t fff5 = geom_metric5[0]*metric_scale;
    const s_t h_e0_0_0 = -h_streams[0][0] + h_streams[4][0];
    const s_t h_e1_0_0 = h_streams[1][0] - h_streams[4][0];
    const s_t h_e2_0_0 = h_streams[5][0] - h_streams[6][0];
    const s_t h_e3_0_0 = -h_streams[7][0] + h_streams[8][0];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][0] + h_streams[6][0];
    const s_t h_e1_1_0 = h_streams[2][0] - h_streams[6][0];
    const s_t h_e2_1_0 = -h_streams[4][0] + h_streams[5][0];
    const s_t h_e3_1_0 = -h_streams[7][0] + h_streams[9][0];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][0] + h_streams[7][0];
    const s_t h_e1_2_0 = h_streams[3][0] - h_streams[7][0];
    const s_t h_e2_2_0 = -h_streams[4][0] + h_streams[8][0];
    const s_t h_e3_2_0 = -h_streams[6][0] + h_streams[9][0];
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
    out_streams[0][0] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][0] += r_e1_0_0;
    out_streams[2][0] += r_e1_1_0;
    out_streams[3][0] += r_e1_2_0;
    out_streams[4][0] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[5][0] += r_e2_0_0 + r_e2_1_0;
    out_streams[6][0] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[7][0] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[8][0] += r_e2_2_0 + r_e3_0_0;
    out_streams[9][0] += r_e3_1_0 + r_e3_2_0;
  }
}

} // namespace codegen
} // namespace sfem

#endif
