#ifndef LINEAR_ELASTICITY_D2_SIMPLEX_LOCAL_CUH
#define LINEAR_ELASTICITY_D2_SIMPLEX_LOCAL_CUH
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
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_objective_at_state_block(
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      s_t gu_ref3_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape1[0] * gref0;
          gu_ref3_values += u_shape1[0] * gref1;
        }
      }
      {
      const ptrdiff_t goff = q * geometry_stride + 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = gu_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
      const s_t gu_ref3 = gu_ref3_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
    const s_t gu2 = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
    const s_t gu3 = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu3) + mu*(pow_2(gu0) + pow_2(gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu2)));
      }
    }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_objective_block(
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    linear_elasticity_d2_simplex_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, det0, grad_ref_x, grad_ref_y, q_weight, lmbda, mu, u_streams, value);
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
      s_t gu_ref3_values;
      s_t grad_h_ref3_values;
      {
        gu_ref0_values = s_t(0);
        grad_h_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        grad_h_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
        grad_h_ref3_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        const s_t *const RSTR h_shape0 = h_streams[2 * shape];
        const s_t *const RSTR h_shape1 = h_streams[2 * shape + 1];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          grad_h_ref0_values += h_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          grad_h_ref1_values += h_shape0[0] * gref1;
          gu_ref2_values += u_shape1[0] * gref0;
          grad_h_ref2_values += h_shape1[0] * gref0;
          gu_ref3_values += u_shape1[0] * gref1;
          grad_h_ref3_values += h_shape1[0] * gref1;
        }
      }
      s_t gu_base_v[4];
      s_t trial_grad_v[4];
      {
      const ptrdiff_t goff = q * geometry_stride + 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = gu_ref0_values;
      const s_t grad_h_ref0 = grad_h_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t grad_h_ref1 = grad_h_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
      const s_t grad_h_ref2 = grad_h_ref2_values;
      const s_t gu_ref3 = gu_ref3_values;
      const s_t grad_h_ref3 = grad_h_ref3_values;
    const s_t idet = s_t(1) / det_value0;
    gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
    trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value2) * idet;
    gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
    trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value3) * idet;
    gu_base_v[2] = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
    trial_grad_v[2] = (grad_h_ref2 * adj_value0 + grad_h_ref3 * adj_value2) * idet;
    gu_base_v[3] = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
    trial_grad_v[3] = (grad_h_ref2 * adj_value1 + grad_h_ref3 * adj_value3) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        {
          const ptrdiff_t goff = q * geometry_stride + 0;
          const s_t det_value0 = det0[goff];
          const s_t gu0 = gu_base_v[0] + alpha * trial_grad_v[0];
          const s_t gu1 = gu_base_v[1] + alpha * trial_grad_v[1];
          const s_t gu2 = gu_base_v[2] + alpha * trial_grad_v[2];
          const s_t gu3 = gu_base_v[3] + alpha * trial_grad_v[3];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu3) + mu*(pow_2(gu0) + pow_2(gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu2)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_objective_at_state_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR value
) {
    {
      const s_t qw = (s_t(1) / s_t(2));
      {
      const ptrdiff_t goff = 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[4][0];
      const s_t gu_ref2 = -(u_streams[1][0]) + u_streams[3][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[5][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
      const s_t gu2 = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
      const s_t gu3 = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu3) + mu*(pow_2(gu0) + pow_2(gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu2)));
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_objective_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  if (nsteps == 1 && steps[0] == s_t(0)) {
    linear_elasticity_d2_simplex_tri3_objective_at_state_block<s_t, NS>(adj0, adj1, adj2, adj3, det0, lmbda, mu, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(2));
      s_t gu_base_v[4];
      s_t trial_grad_v[4];
      {
      const ptrdiff_t goff = 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[2][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[4][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[4][0];
      const s_t gu_ref2 = -(u_streams[1][0]) + u_streams[3][0];
      const s_t grad_h_ref2 = -(h_streams[1][0]) + h_streams[3][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[5][0];
      const s_t grad_h_ref3 = -(h_streams[1][0]) + h_streams[5][0];
      const s_t idet = s_t(1) / det_value0;
      gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
      trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value2) * idet;
      gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
      trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value3) * idet;
      gu_base_v[2] = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
      trial_grad_v[2] = (grad_h_ref2 * adj_value0 + grad_h_ref3 * adj_value2) * idet;
      gu_base_v[3] = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
      trial_grad_v[3] = (grad_h_ref2 * adj_value1 + grad_h_ref3 * adj_value3) * idet;
      }
      for (int step = 0; step < nsteps; ++step) {
        const s_t alpha = steps[step];
        {
          const ptrdiff_t goff = 0;
          const s_t det_value0 = det0[goff];
          const s_t gu0 = gu_base_v[0] + alpha * trial_grad_v[0];
          const s_t gu1 = gu_base_v[1] + alpha * trial_grad_v[1];
          const s_t gu2 = gu_base_v[2] + alpha * trial_grad_v[2];
          const s_t gu3 = gu_base_v[3] + alpha * trial_grad_v[3];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu3) + mu*(pow_2(gu0) + pow_2(gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu2)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_affine_objective_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        const s_t *const RSTR h_streams[NS * 2],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NS == 3, "NS does not match the element");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    {
      const s_t adj_value0 = adj0[0];
      const s_t adj_value1 = adj1[0];
      const s_t adj_value2 = adj2[0];
      const s_t adj_value3 = adj3[0];
      const s_t weight1 = ((s_t(1) / s_t(2)))/det0[0];
      const s_t lmbda_w1 = lmbda*weight1;
      const s_t mu_w1 = mu*weight1;
      const s_t u_g_0_0 = -u_streams[0][0] + u_streams[2][0];
      const s_t u_g_1_0 = -u_streams[0][0] + u_streams[4][0];
      const s_t u_g_0_1 = -u_streams[1][0] + u_streams[3][0];
      const s_t u_g_1_1 = -u_streams[1][0] + u_streams[5][0];
      const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value2*u_g_1_0;
      const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value3*u_g_1_0;
      const s_t u_grad0_2 = adj_value0*u_g_0_1 + adj_value2*u_g_1_1;
      const s_t u_grad0_3 = adj_value1*u_g_0_1 + adj_value3*u_g_1_1;
      const s_t u_mode0_t0 = s_t(2)*mu_w1;
      const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_3;
      const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_2;
      const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_1 = u_mode0_t2;
      const s_t u_flux0_2 = u_mode0_t2;
      const s_t u_flux0_3 = u_grad0_3*u_mode0_t0 + u_mode0_t1;
      const s_t ru_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1;
      const s_t ru_g_1_0 = adj_value2*u_flux0_0 + adj_value3*u_flux0_1;
      const s_t ru_g_0_1 = adj_value0*u_flux0_2 + adj_value1*u_flux0_3;
      const s_t ru_g_1_1 = adj_value2*u_flux0_2 + adj_value3*u_flux0_3;
      value[0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_0_1*u_g_0_1 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_1_1*u_g_1_1;
    }
    return;
  }
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t weight1 = ((s_t(1) / s_t(2)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[2][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[4][0];
    const s_t u_g_0_1 = -u_streams[1][0] + u_streams[3][0];
    const s_t u_g_1_1 = -u_streams[1][0] + u_streams[5][0];
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[2][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[4][0];
    const s_t h_g_0_1 = -h_streams[1][0] + h_streams[3][0];
    const s_t h_g_1_1 = -h_streams[1][0] + h_streams[5][0];
    const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value2*u_g_1_0;
    const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value3*u_g_1_0;
    const s_t u_grad0_2 = adj_value0*u_g_0_1 + adj_value2*u_g_1_1;
    const s_t u_grad0_3 = adj_value1*u_g_0_1 + adj_value3*u_g_1_1;
    const s_t u_mode0_t0 = s_t(2)*mu_w1;
    const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_3;
    const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_2;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t2;
    const s_t u_flux0_3 = u_grad0_3*u_mode0_t0 + u_mode0_t1;
    const s_t ru_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1;
    const s_t ru_g_1_0 = adj_value2*u_flux0_0 + adj_value3*u_flux0_1;
    const s_t ru_g_0_1 = adj_value0*u_flux0_2 + adj_value1*u_flux0_3;
    const s_t ru_g_1_1 = adj_value2*u_flux0_2 + adj_value3*u_flux0_3;
    const s_t h_grad0_0 = adj_value0*h_g_0_0 + adj_value2*h_g_1_0;
    const s_t h_grad0_1 = adj_value1*h_g_0_0 + adj_value3*h_g_1_0;
    const s_t h_grad0_2 = adj_value0*h_g_0_1 + adj_value2*h_g_1_1;
    const s_t h_grad0_3 = adj_value1*h_g_0_1 + adj_value3*h_g_1_1;
    const s_t h_mode0_t0 = s_t(2)*mu_w1;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w1 + h_grad0_3*lmbda_w1;
    const s_t h_mode0_t2 = h_grad0_1*mu_w1 + h_grad0_2*mu_w1;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t2;
    const s_t h_flux0_3 = h_grad0_3*h_mode0_t0 + h_mode0_t1;
    const s_t rh_g_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1;
    const s_t rh_g_1_0 = adj_value2*h_flux0_0 + adj_value3*h_flux0_1;
    const s_t rh_g_0_1 = adj_value0*h_flux0_2 + adj_value1*h_flux0_3;
    const s_t rh_g_1_1 = adj_value2*h_flux0_2 + adj_value3*h_flux0_3;
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_0_1*u_g_0_1 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_1_1*u_g_1_1;
    value[1 * value_stride + 0] += h_g_0_0*ru_g_0_0 + h_g_0_1*ru_g_0_1 + h_g_1_0*ru_g_1_0 + h_g_1_1*ru_g_1_1;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_g_0_0*rh_g_0_0 + ((s_t(1) / s_t(2)))*h_g_0_1*rh_g_0_1 + ((s_t(1) / s_t(2)))*h_g_1_0*rh_g_1_0 + ((s_t(1) / s_t(2)))*h_g_1_1*rh_g_1_1;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_gradient_block(
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      s_t gu_ref3_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      s_t loperand3_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[2 * shape];
        const s_t *const RSTR u_shape1 = u_streams[2 * shape + 1];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape1[0] * gref0;
          gu_ref3_values += u_shape1[0] * gref1;
        }
      }
      {
      const ptrdiff_t goff = q * geometry_stride + 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = gu_ref0_values;
      const s_t gu_ref1 = gu_ref1_values;
      const s_t gu_ref2 = gu_ref2_values;
      const s_t gu_ref3 = gu_ref3_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
    const s_t gu2 = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
    const s_t gu3 = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*gu0;
    const s_t weak_mat_tmp1 = s_t(2)*gu3;
    const s_t weak_mat_tmp2 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1);
    const s_t weak_mat_tmp3 = mu*(gu1 + gu2);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp2;
    const s_t material1 = weak_mat_tmp3;
    const s_t material2 = weak_mat_tmp3;
    const s_t material3 = mu*weak_mat_tmp1 + weak_mat_tmp2;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1);
      loperand1_values = qw * (material0 * adj_value2 + material1 * adj_value3);
      loperand2_values = qw * (material2 * adj_value0 + material3 * adj_value1);
      loperand3_values = qw * (material2 * adj_value2 + material3 * adj_value3);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[2 * shape];
        s_t *const RSTR out_shape1 = out_streams[2 * shape + 1];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1;
          out_shape1[0] += loperand2_values * tref0 + loperand3_values * tref1;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_gradient_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
    {
      const s_t qw = (s_t(1) / s_t(2));
      {
      const ptrdiff_t goff = 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[2][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[4][0];
      const s_t gu_ref2 = -(u_streams[1][0]) + u_streams[3][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[5][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value2) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value3) * idet;
      const s_t gu2 = (gu_ref2 * adj_value0 + gu_ref3 * adj_value2) * idet;
      const s_t gu3 = (gu_ref2 * adj_value1 + gu_ref3 * adj_value3) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*gu0;
    const s_t weak_mat_tmp1 = s_t(2)*gu3;
    const s_t weak_mat_tmp2 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1);
    const s_t weak_mat_tmp3 = mu*(gu1 + gu2);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp2;
    const s_t material1 = weak_mat_tmp3;
    const s_t material2 = weak_mat_tmp3;
    const s_t material3 = mu*weak_mat_tmp1 + weak_mat_tmp2;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1);
    const s_t loperand1 = qw * (material0 * adj_value2 + material1 * adj_value3);
    const s_t loperand2 = qw * (material2 * adj_value0 + material3 * adj_value1);
    const s_t loperand3 = qw * (material2 * adj_value2 + material3 * adj_value3);
      out_streams[0][0] += -(loperand0) - loperand1;
      out_streams[1][0] += -(loperand2) - loperand3;
      out_streams[2][0] += loperand0;
      out_streams[3][0] += loperand2;
      out_streams[4][0] += loperand1;
      out_streams[5][0] += loperand3;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_affine_gradient_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NS == 3, "NS does not match the element");
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t weight1 = ((s_t(1) / s_t(2)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[2][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[4][0];
    const s_t u_g_0_1 = -u_streams[1][0] + u_streams[3][0];
    const s_t u_g_1_1 = -u_streams[1][0] + u_streams[5][0];
    const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value2*u_g_1_0;
    const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value3*u_g_1_0;
    const s_t u_grad0_2 = adj_value0*u_g_0_1 + adj_value2*u_g_1_1;
    const s_t u_grad0_3 = adj_value1*u_g_0_1 + adj_value3*u_g_1_1;
    const s_t u_mode0_t0 = s_t(2)*mu_w1;
    const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_3;
    const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_2;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t2;
    const s_t u_flux0_3 = u_grad0_3*u_mode0_t0 + u_mode0_t1;
    const s_t r_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1;
    const s_t r_g_1_0 = adj_value2*u_flux0_0 + adj_value3*u_flux0_1;
    const s_t r_g_0_1 = adj_value0*u_flux0_2 + adj_value1*u_flux0_3;
    const s_t r_g_1_1 = adj_value2*u_flux0_2 + adj_value3*u_flux0_3;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0;
    out_streams[1][0] += -r_g_0_1 - r_g_1_1;
    out_streams[2][0] += r_g_0_0;
    out_streams[3][0] += r_g_0_1;
    out_streams[4][0] += r_g_1_0;
    out_streams[5][0] += r_g_1_1;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_apply_block(
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t grad_h_ref0_values;
      s_t grad_h_ref1_values;
      s_t grad_h_ref2_values;
      s_t grad_h_ref3_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      s_t loperand3_values;
      {
        grad_h_ref0_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        grad_h_ref2_values = s_t(0);
        grad_h_ref3_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t *const RSTR h_shape0 = h_streams[2 * shape];
        const s_t *const RSTR h_shape1 = h_streams[2 * shape + 1];
        {
          grad_h_ref0_values += h_shape0[0] * gref0;
          grad_h_ref1_values += h_shape0[0] * gref1;
          grad_h_ref2_values += h_shape1[0] * gref0;
          grad_h_ref3_values += h_shape1[0] * gref1;
        }
      }
      {
      const ptrdiff_t goff = q * geometry_stride + 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t grad_h_ref0 = grad_h_ref0_values;
      const s_t grad_h_ref1 = grad_h_ref1_values;
      const s_t grad_h_ref2 = grad_h_ref2_values;
      const s_t grad_h_ref3 = grad_h_ref3_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value2) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value3) * idet;
    const s_t trial_grad2 = (grad_h_ref2 * adj_value0 + grad_h_ref3 * adj_value2) * idet;
    const s_t trial_grad3 = (grad_h_ref2 * adj_value1 + grad_h_ref3 * adj_value3) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad3;
    const s_t weak_mat_tmp2 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1);
    const s_t weak_mat_tmp3 = mu*(trial_grad1 + trial_grad2);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp2;
    const s_t material1 = weak_mat_tmp3;
    const s_t material2 = weak_mat_tmp3;
    const s_t material3 = mu*weak_mat_tmp1 + weak_mat_tmp2;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1);
      loperand1_values = qw * (material0 * adj_value2 + material1 * adj_value3);
      loperand2_values = qw * (material2 * adj_value0 + material3 * adj_value1);
      loperand3_values = qw * (material2 * adj_value2 + material3 * adj_value3);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[2 * shape];
        s_t *const RSTR out_shape1 = out_streams[2 * shape + 1];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1;
          out_shape1[0] += loperand2_values * tref0 + loperand3_values * tref1;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_apply_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
    {
      const s_t qw = (s_t(1) / s_t(2));
      {
      const ptrdiff_t goff = 0;
      const s_t adj_value0 = adj0[goff];
      const s_t adj_value1 = adj1[goff];
      const s_t adj_value2 = adj2[goff];
      const s_t adj_value3 = adj3[goff];
      const s_t det_value0 = det0[goff];
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[2][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[4][0];
      const s_t grad_h_ref2 = -(h_streams[1][0]) + h_streams[3][0];
      const s_t grad_h_ref3 = -(h_streams[1][0]) + h_streams[5][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value2) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value3) * idet;
      const s_t trial_grad2 = (grad_h_ref2 * adj_value0 + grad_h_ref3 * adj_value2) * idet;
      const s_t trial_grad3 = (grad_h_ref2 * adj_value1 + grad_h_ref3 * adj_value3) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad3;
    const s_t weak_mat_tmp2 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1);
    const s_t weak_mat_tmp3 = mu*(trial_grad1 + trial_grad2);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp2;
    const s_t material1 = weak_mat_tmp3;
    const s_t material2 = weak_mat_tmp3;
    const s_t material3 = mu*weak_mat_tmp1 + weak_mat_tmp2;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1);
    const s_t loperand1 = qw * (material0 * adj_value2 + material1 * adj_value3);
    const s_t loperand2 = qw * (material2 * adj_value0 + material3 * adj_value1);
    const s_t loperand3 = qw * (material2 * adj_value2 + material3 * adj_value3);
      out_streams[0][0] += -(loperand0) - loperand1;
      out_streams[1][0] += -(loperand2) - loperand3;
      out_streams[2][0] += loperand0;
      out_streams[3][0] += loperand2;
      out_streams[4][0] += loperand1;
      out_streams[5][0] += loperand3;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d2_simplex_tri3_affine_apply_block(
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR h_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NS == 3, "NS does not match the element");
  {
    const s_t adj_value0 = adj0[0];
    const s_t adj_value1 = adj1[0];
    const s_t adj_value2 = adj2[0];
    const s_t adj_value3 = adj3[0];
    const s_t weight1 = ((s_t(1) / s_t(2)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[2][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[4][0];
    const s_t h_g_0_1 = -h_streams[1][0] + h_streams[3][0];
    const s_t h_g_1_1 = -h_streams[1][0] + h_streams[5][0];
    const s_t h_grad0_0 = adj_value0*h_g_0_0 + adj_value2*h_g_1_0;
    const s_t h_grad0_1 = adj_value1*h_g_0_0 + adj_value3*h_g_1_0;
    const s_t h_grad0_2 = adj_value0*h_g_0_1 + adj_value2*h_g_1_1;
    const s_t h_grad0_3 = adj_value1*h_g_0_1 + adj_value3*h_g_1_1;
    const s_t h_mode0_t0 = s_t(2)*mu_w1;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w1 + h_grad0_3*lmbda_w1;
    const s_t h_mode0_t2 = h_grad0_1*mu_w1 + h_grad0_2*mu_w1;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t2;
    const s_t h_flux0_3 = h_grad0_3*h_mode0_t0 + h_mode0_t1;
    const s_t r_g_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1;
    const s_t r_g_1_0 = adj_value2*h_flux0_0 + adj_value3*h_flux0_1;
    const s_t r_g_0_1 = adj_value0*h_flux0_2 + adj_value1*h_flux0_3;
    const s_t r_g_1_1 = adj_value2*h_flux0_2 + adj_value3*h_flux0_3;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0;
    out_streams[1][0] += -r_g_0_1 - r_g_1_1;
    out_streams[2][0] += r_g_0_0;
    out_streams[3][0] += r_g_0_1;
    out_streams[4][0] += r_g_1_0;
    out_streams[5][0] += r_g_1_1;
  }
}

} // namespace codegen
} // namespace sfem

#endif
