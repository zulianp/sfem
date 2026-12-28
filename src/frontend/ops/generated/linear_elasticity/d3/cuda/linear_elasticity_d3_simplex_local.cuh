#ifndef LINEAR_ELASTICITY_D3_SIMPLEX_LOCAL_CUH
#define LINEAR_ELASTICITY_D3_SIMPLEX_LOCAL_CUH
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
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_objective_at_state_block(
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
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      s_t gu_ref3_values;
      s_t gu_ref4_values;
      s_t gu_ref5_values;
      s_t gu_ref6_values;
      s_t gu_ref7_values;
      s_t gu_ref8_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
        gu_ref4_values = s_t(0);
        gu_ref5_values = s_t(0);
        gu_ref6_values = s_t(0);
        gu_ref7_values = s_t(0);
        gu_ref8_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
          gu_ref3_values += u_shape1[0] * gref0;
          gu_ref4_values += u_shape1[0] * gref1;
          gu_ref5_values += u_shape1[0] * gref2;
          gu_ref6_values += u_shape2[0] * gref0;
          gu_ref7_values += u_shape2[0] * gref1;
          gu_ref8_values += u_shape2[0] * gref2;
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
      const s_t gu_ref3 = gu_ref3_values;
      const s_t gu_ref4 = gu_ref4_values;
      const s_t gu_ref5 = gu_ref5_values;
      const s_t gu_ref6 = gu_ref6_values;
      const s_t gu_ref7 = gu_ref7_values;
      const s_t gu_ref8 = gu_ref8_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    const s_t gu3 = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
    const s_t gu4 = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
    const s_t gu5 = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
    const s_t gu6 = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
    const s_t gu7 = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
    const s_t gu8 = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu4 + gu8) + mu*(pow_2(gu0) + pow_2(gu4) + pow_2(gu8) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu2 + ((s_t(1) / s_t(2)))*gu6) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu5 + ((s_t(1) / s_t(2)))*gu7)));
      }
    }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    linear_elasticity_d3_simplex_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, grad_ref_x, grad_ref_y, grad_ref_z, q_weight, lmbda, mu, u_streams, value);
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
      s_t gu_ref4_values;
      s_t grad_h_ref4_values;
      s_t gu_ref5_values;
      s_t grad_h_ref5_values;
      s_t gu_ref6_values;
      s_t grad_h_ref6_values;
      s_t gu_ref7_values;
      s_t grad_h_ref7_values;
      s_t gu_ref8_values;
      s_t grad_h_ref8_values;
      {
        gu_ref0_values = s_t(0);
        grad_h_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        grad_h_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
        grad_h_ref3_values = s_t(0);
        gu_ref4_values = s_t(0);
        grad_h_ref4_values = s_t(0);
        gu_ref5_values = s_t(0);
        grad_h_ref5_values = s_t(0);
        gu_ref6_values = s_t(0);
        grad_h_ref6_values = s_t(0);
        gu_ref7_values = s_t(0);
        grad_h_ref7_values = s_t(0);
        gu_ref8_values = s_t(0);
        grad_h_ref8_values = s_t(0);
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
        {
          gu_ref0_values += u_shape0[0] * gref0;
          grad_h_ref0_values += h_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          grad_h_ref1_values += h_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
          grad_h_ref2_values += h_shape0[0] * gref2;
          gu_ref3_values += u_shape1[0] * gref0;
          grad_h_ref3_values += h_shape1[0] * gref0;
          gu_ref4_values += u_shape1[0] * gref1;
          grad_h_ref4_values += h_shape1[0] * gref1;
          gu_ref5_values += u_shape1[0] * gref2;
          grad_h_ref5_values += h_shape1[0] * gref2;
          gu_ref6_values += u_shape2[0] * gref0;
          grad_h_ref6_values += h_shape2[0] * gref0;
          gu_ref7_values += u_shape2[0] * gref1;
          grad_h_ref7_values += h_shape2[0] * gref1;
          gu_ref8_values += u_shape2[0] * gref2;
          grad_h_ref8_values += h_shape2[0] * gref2;
        }
      }
      s_t gu_base_v[9];
      s_t trial_grad_v[9];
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
      const s_t gu_ref3 = gu_ref3_values;
      const s_t grad_h_ref3 = grad_h_ref3_values;
      const s_t gu_ref4 = gu_ref4_values;
      const s_t grad_h_ref4 = grad_h_ref4_values;
      const s_t gu_ref5 = gu_ref5_values;
      const s_t grad_h_ref5 = grad_h_ref5_values;
      const s_t gu_ref6 = gu_ref6_values;
      const s_t grad_h_ref6 = grad_h_ref6_values;
      const s_t gu_ref7 = gu_ref7_values;
      const s_t grad_h_ref7 = grad_h_ref7_values;
      const s_t gu_ref8 = gu_ref8_values;
      const s_t grad_h_ref8 = grad_h_ref8_values;
    const s_t idet = s_t(1) / det_value0;
    gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
    gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
    gu_base_v[2] = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    trial_grad_v[2] = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
    gu_base_v[3] = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
    trial_grad_v[3] = (grad_h_ref3 * adj_value0 + grad_h_ref4 * adj_value3 + grad_h_ref5 * adj_value6) * idet;
    gu_base_v[4] = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
    trial_grad_v[4] = (grad_h_ref3 * adj_value1 + grad_h_ref4 * adj_value4 + grad_h_ref5 * adj_value7) * idet;
    gu_base_v[5] = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
    trial_grad_v[5] = (grad_h_ref3 * adj_value2 + grad_h_ref4 * adj_value5 + grad_h_ref5 * adj_value8) * idet;
    gu_base_v[6] = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
    trial_grad_v[6] = (grad_h_ref6 * adj_value0 + grad_h_ref7 * adj_value3 + grad_h_ref8 * adj_value6) * idet;
    gu_base_v[7] = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
    trial_grad_v[7] = (grad_h_ref6 * adj_value1 + grad_h_ref7 * adj_value4 + grad_h_ref8 * adj_value7) * idet;
    gu_base_v[8] = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
    trial_grad_v[8] = (grad_h_ref6 * adj_value2 + grad_h_ref7 * adj_value5 + grad_h_ref8 * adj_value8) * idet;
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
          const s_t gu4 = gu_base_v[4] + alpha * trial_grad_v[4];
          const s_t gu5 = gu_base_v[5] + alpha * trial_grad_v[5];
          const s_t gu6 = gu_base_v[6] + alpha * trial_grad_v[6];
          const s_t gu7 = gu_base_v[7] + alpha * trial_grad_v[7];
          const s_t gu8 = gu_base_v[8] + alpha * trial_grad_v[8];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu4 + gu8) + mu*(pow_2(gu0) + pow_2(gu4) + pow_2(gu8) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu2 + ((s_t(1) / s_t(2)))*gu6) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu5 + ((s_t(1) / s_t(2)))*gu7)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_objective_at_state_block(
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[6][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[9][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[4][0];
      const s_t gu_ref4 = -(u_streams[1][0]) + u_streams[7][0];
      const s_t gu_ref5 = -(u_streams[1][0]) + u_streams[10][0];
      const s_t gu_ref6 = -(u_streams[2][0]) + u_streams[5][0];
      const s_t gu_ref7 = -(u_streams[2][0]) + u_streams[8][0];
      const s_t gu_ref8 = -(u_streams[2][0]) + u_streams[11][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
      const s_t gu3 = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
      const s_t gu4 = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
      const s_t gu5 = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
      const s_t gu6 = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
      const s_t gu7 = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
      const s_t gu8 = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu4 + gu8) + mu*(pow_2(gu0) + pow_2(gu4) + pow_2(gu8) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu2 + ((s_t(1) / s_t(2)))*gu6) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu5 + ((s_t(1) / s_t(2)))*gu7)));
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_objective_block(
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
  if (nsteps == 1 && steps[0] == s_t(0)) {
    linear_elasticity_d3_simplex_tet4_objective_at_state_block<s_t, NS>(adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, lmbda, mu, u_streams, value);
    return;
  }
    {
      const s_t qw = (s_t(1) / s_t(6));
      s_t gu_base_v[9];
      s_t trial_grad_v[9];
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[3][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[6][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[6][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[9][0];
      const s_t grad_h_ref2 = -(h_streams[0][0]) + h_streams[9][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[4][0];
      const s_t grad_h_ref3 = -(h_streams[1][0]) + h_streams[4][0];
      const s_t gu_ref4 = -(u_streams[1][0]) + u_streams[7][0];
      const s_t grad_h_ref4 = -(h_streams[1][0]) + h_streams[7][0];
      const s_t gu_ref5 = -(u_streams[1][0]) + u_streams[10][0];
      const s_t grad_h_ref5 = -(h_streams[1][0]) + h_streams[10][0];
      const s_t gu_ref6 = -(u_streams[2][0]) + u_streams[5][0];
      const s_t grad_h_ref6 = -(h_streams[2][0]) + h_streams[5][0];
      const s_t gu_ref7 = -(u_streams[2][0]) + u_streams[8][0];
      const s_t grad_h_ref7 = -(h_streams[2][0]) + h_streams[8][0];
      const s_t gu_ref8 = -(u_streams[2][0]) + u_streams[11][0];
      const s_t grad_h_ref8 = -(h_streams[2][0]) + h_streams[11][0];
      const s_t idet = s_t(1) / det_value0;
      gu_base_v[0] = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      trial_grad_v[0] = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
      gu_base_v[1] = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      trial_grad_v[1] = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
      gu_base_v[2] = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
      trial_grad_v[2] = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
      gu_base_v[3] = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
      trial_grad_v[3] = (grad_h_ref3 * adj_value0 + grad_h_ref4 * adj_value3 + grad_h_ref5 * adj_value6) * idet;
      gu_base_v[4] = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
      trial_grad_v[4] = (grad_h_ref3 * adj_value1 + grad_h_ref4 * adj_value4 + grad_h_ref5 * adj_value7) * idet;
      gu_base_v[5] = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
      trial_grad_v[5] = (grad_h_ref3 * adj_value2 + grad_h_ref4 * adj_value5 + grad_h_ref5 * adj_value8) * idet;
      gu_base_v[6] = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
      trial_grad_v[6] = (grad_h_ref6 * adj_value0 + grad_h_ref7 * adj_value3 + grad_h_ref8 * adj_value6) * idet;
      gu_base_v[7] = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
      trial_grad_v[7] = (grad_h_ref6 * adj_value1 + grad_h_ref7 * adj_value4 + grad_h_ref8 * adj_value7) * idet;
      gu_base_v[8] = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
      trial_grad_v[8] = (grad_h_ref6 * adj_value2 + grad_h_ref7 * adj_value5 + grad_h_ref8 * adj_value8) * idet;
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
          const s_t gu4 = gu_base_v[4] + alpha * trial_grad_v[4];
          const s_t gu5 = gu_base_v[5] + alpha * trial_grad_v[5];
          const s_t gu6 = gu_base_v[6] + alpha * trial_grad_v[6];
          const s_t gu7 = gu_base_v[7] + alpha * trial_grad_v[7];
          const s_t gu8 = gu_base_v[8] + alpha * trial_grad_v[8];
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(gu0 + gu4 + gu8) + mu*(pow_2(gu0) + pow_2(gu4) + pow_2(gu8) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu1 + ((s_t(1) / s_t(2)))*gu3) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu2 + ((s_t(1) / s_t(2)))*gu6) + s_t(2)*pow_2(((s_t(1) / s_t(2)))*gu5 + ((s_t(1) / s_t(2)))*gu7)));
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_affine_objective_block(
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
  static_assert(NS == 4, "NS does not match the element");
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
      const s_t weight1 = ((s_t(1) / s_t(6)))/det0[0];
      const s_t lmbda_w1 = lmbda*weight1;
      const s_t mu_w1 = mu*weight1;
      const s_t u_g_0_0 = -u_streams[0][0] + u_streams[3][0];
      const s_t u_g_1_0 = -u_streams[0][0] + u_streams[6][0];
      const s_t u_g_2_0 = -u_streams[0][0] + u_streams[9][0];
      const s_t u_g_0_1 = -u_streams[1][0] + u_streams[4][0];
      const s_t u_g_1_1 = -u_streams[1][0] + u_streams[7][0];
      const s_t u_g_2_1 = u_streams[10][0] - u_streams[1][0];
      const s_t u_g_0_2 = -u_streams[2][0] + u_streams[5][0];
      const s_t u_g_1_2 = -u_streams[2][0] + u_streams[8][0];
      const s_t u_g_2_2 = u_streams[11][0] - u_streams[2][0];
      const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value3*u_g_1_0 + adj_value6*u_g_2_0;
      const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value4*u_g_1_0 + adj_value7*u_g_2_0;
      const s_t u_grad0_2 = adj_value2*u_g_0_0 + adj_value5*u_g_1_0 + adj_value8*u_g_2_0;
      const s_t u_grad0_3 = adj_value0*u_g_0_1 + adj_value3*u_g_1_1 + adj_value6*u_g_2_1;
      const s_t u_grad0_4 = adj_value1*u_g_0_1 + adj_value4*u_g_1_1 + adj_value7*u_g_2_1;
      const s_t u_grad0_5 = adj_value2*u_g_0_1 + adj_value5*u_g_1_1 + adj_value8*u_g_2_1;
      const s_t u_grad0_6 = adj_value0*u_g_0_2 + adj_value3*u_g_1_2 + adj_value6*u_g_2_2;
      const s_t u_grad0_7 = adj_value1*u_g_0_2 + adj_value4*u_g_1_2 + adj_value7*u_g_2_2;
      const s_t u_grad0_8 = adj_value2*u_g_0_2 + adj_value5*u_g_1_2 + adj_value8*u_g_2_2;
      const s_t u_mode0_t0 = s_t(2)*mu_w1;
      const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_4 + lmbda_w1*u_grad0_8;
      const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_3;
      const s_t u_mode0_t3 = mu_w1*u_grad0_2 + mu_w1*u_grad0_6;
      const s_t u_mode0_t4 = mu_w1*u_grad0_5 + mu_w1*u_grad0_7;
      const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_1 = u_mode0_t2;
      const s_t u_flux0_2 = u_mode0_t3;
      const s_t u_flux0_3 = u_mode0_t2;
      const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_5 = u_mode0_t4;
      const s_t u_flux0_6 = u_mode0_t3;
      const s_t u_flux0_7 = u_mode0_t4;
      const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
      const s_t ru_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
      const s_t ru_g_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
      const s_t ru_g_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
      const s_t ru_g_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
      const s_t ru_g_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
      const s_t ru_g_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
      const s_t ru_g_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
      const s_t ru_g_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
      const s_t ru_g_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
      value[0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_0_1*u_g_0_1 + ((s_t(1) / s_t(2)))*ru_g_0_2*u_g_0_2 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_1_1*u_g_1_1 + ((s_t(1) / s_t(2)))*ru_g_1_2*u_g_1_2 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0 + ((s_t(1) / s_t(2)))*ru_g_2_1*u_g_2_1 + ((s_t(1) / s_t(2)))*ru_g_2_2*u_g_2_2;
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
    const s_t weight1 = ((s_t(1) / s_t(6)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[3][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[6][0];
    const s_t u_g_2_0 = -u_streams[0][0] + u_streams[9][0];
    const s_t u_g_0_1 = -u_streams[1][0] + u_streams[4][0];
    const s_t u_g_1_1 = -u_streams[1][0] + u_streams[7][0];
    const s_t u_g_2_1 = u_streams[10][0] - u_streams[1][0];
    const s_t u_g_0_2 = -u_streams[2][0] + u_streams[5][0];
    const s_t u_g_1_2 = -u_streams[2][0] + u_streams[8][0];
    const s_t u_g_2_2 = u_streams[11][0] - u_streams[2][0];
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[3][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[6][0];
    const s_t h_g_2_0 = -h_streams[0][0] + h_streams[9][0];
    const s_t h_g_0_1 = -h_streams[1][0] + h_streams[4][0];
    const s_t h_g_1_1 = -h_streams[1][0] + h_streams[7][0];
    const s_t h_g_2_1 = h_streams[10][0] - h_streams[1][0];
    const s_t h_g_0_2 = -h_streams[2][0] + h_streams[5][0];
    const s_t h_g_1_2 = -h_streams[2][0] + h_streams[8][0];
    const s_t h_g_2_2 = h_streams[11][0] - h_streams[2][0];
    const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value3*u_g_1_0 + adj_value6*u_g_2_0;
    const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value4*u_g_1_0 + adj_value7*u_g_2_0;
    const s_t u_grad0_2 = adj_value2*u_g_0_0 + adj_value5*u_g_1_0 + adj_value8*u_g_2_0;
    const s_t u_grad0_3 = adj_value0*u_g_0_1 + adj_value3*u_g_1_1 + adj_value6*u_g_2_1;
    const s_t u_grad0_4 = adj_value1*u_g_0_1 + adj_value4*u_g_1_1 + adj_value7*u_g_2_1;
    const s_t u_grad0_5 = adj_value2*u_g_0_1 + adj_value5*u_g_1_1 + adj_value8*u_g_2_1;
    const s_t u_grad0_6 = adj_value0*u_g_0_2 + adj_value3*u_g_1_2 + adj_value6*u_g_2_2;
    const s_t u_grad0_7 = adj_value1*u_g_0_2 + adj_value4*u_g_1_2 + adj_value7*u_g_2_2;
    const s_t u_grad0_8 = adj_value2*u_g_0_2 + adj_value5*u_g_1_2 + adj_value8*u_g_2_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w1;
    const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_4 + lmbda_w1*u_grad0_8;
    const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_3;
    const s_t u_mode0_t3 = mu_w1*u_grad0_2 + mu_w1*u_grad0_6;
    const s_t u_mode0_t4 = mu_w1*u_grad0_5 + mu_w1*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t ru_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t ru_g_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t ru_g_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t ru_g_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t ru_g_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t ru_g_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t ru_g_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t ru_g_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t ru_g_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    const s_t h_grad0_0 = adj_value0*h_g_0_0 + adj_value3*h_g_1_0 + adj_value6*h_g_2_0;
    const s_t h_grad0_1 = adj_value1*h_g_0_0 + adj_value4*h_g_1_0 + adj_value7*h_g_2_0;
    const s_t h_grad0_2 = adj_value2*h_g_0_0 + adj_value5*h_g_1_0 + adj_value8*h_g_2_0;
    const s_t h_grad0_3 = adj_value0*h_g_0_1 + adj_value3*h_g_1_1 + adj_value6*h_g_2_1;
    const s_t h_grad0_4 = adj_value1*h_g_0_1 + adj_value4*h_g_1_1 + adj_value7*h_g_2_1;
    const s_t h_grad0_5 = adj_value2*h_g_0_1 + adj_value5*h_g_1_1 + adj_value8*h_g_2_1;
    const s_t h_grad0_6 = adj_value0*h_g_0_2 + adj_value3*h_g_1_2 + adj_value6*h_g_2_2;
    const s_t h_grad0_7 = adj_value1*h_g_0_2 + adj_value4*h_g_1_2 + adj_value7*h_g_2_2;
    const s_t h_grad0_8 = adj_value2*h_g_0_2 + adj_value5*h_g_1_2 + adj_value8*h_g_2_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w1;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w1 + h_grad0_4*lmbda_w1 + h_grad0_8*lmbda_w1;
    const s_t h_mode0_t2 = h_grad0_1*mu_w1 + h_grad0_3*mu_w1;
    const s_t h_mode0_t3 = h_grad0_2*mu_w1 + h_grad0_6*mu_w1;
    const s_t h_mode0_t4 = h_grad0_5*mu_w1 + h_grad0_7*mu_w1;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t rh_g_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t rh_g_1_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t rh_g_2_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t rh_g_0_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t rh_g_1_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t rh_g_2_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t rh_g_0_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t rh_g_1_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t rh_g_2_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_g_0_0*u_g_0_0 + ((s_t(1) / s_t(2)))*ru_g_0_1*u_g_0_1 + ((s_t(1) / s_t(2)))*ru_g_0_2*u_g_0_2 + ((s_t(1) / s_t(2)))*ru_g_1_0*u_g_1_0 + ((s_t(1) / s_t(2)))*ru_g_1_1*u_g_1_1 + ((s_t(1) / s_t(2)))*ru_g_1_2*u_g_1_2 + ((s_t(1) / s_t(2)))*ru_g_2_0*u_g_2_0 + ((s_t(1) / s_t(2)))*ru_g_2_1*u_g_2_1 + ((s_t(1) / s_t(2)))*ru_g_2_2*u_g_2_2;
    value[1 * value_stride + 0] += h_g_0_0*ru_g_0_0 + h_g_0_1*ru_g_0_1 + h_g_0_2*ru_g_0_2 + h_g_1_0*ru_g_1_0 + h_g_1_1*ru_g_1_1 + h_g_1_2*ru_g_1_2 + h_g_2_0*ru_g_2_0 + h_g_2_1*ru_g_2_1 + h_g_2_2*ru_g_2_2;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_g_0_0*rh_g_0_0 + ((s_t(1) / s_t(2)))*h_g_0_1*rh_g_0_1 + ((s_t(1) / s_t(2)))*h_g_0_2*rh_g_0_2 + ((s_t(1) / s_t(2)))*h_g_1_0*rh_g_1_0 + ((s_t(1) / s_t(2)))*h_g_1_1*rh_g_1_1 + ((s_t(1) / s_t(2)))*h_g_1_2*rh_g_1_2 + ((s_t(1) / s_t(2)))*h_g_2_0*rh_g_2_0 + ((s_t(1) / s_t(2)))*h_g_2_1*rh_g_2_1 + ((s_t(1) / s_t(2)))*h_g_2_2*rh_g_2_2;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet10_affine_objective_block(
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
  static_assert(NS == 10, "NS does not match the element");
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
      const s_t weight1 = ((s_t(1) / s_t(30)))/det0[0];
      const s_t lmbda_w1 = lmbda*weight1;
      const s_t mu_w1 = mu*weight1;
      const s_t weight5 = s_t(5)*weight1;
      const s_t lmbda_w5 = lmbda*weight5;
      const s_t mu_w5 = mu*weight5;
      const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[12][0];
      const s_t u_e1_0_0 = -u_streams[12][0] + u_streams[3][0];
      const s_t u_e2_0_0 = u_streams[15][0] - u_streams[18][0];
      const s_t u_e3_0_0 = -u_streams[21][0] + u_streams[24][0];
      const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
      const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
      const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
      const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
      const s_t u_g0_0_0 = u_far_0_0;
      const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
      const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
      const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
      const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[18][0];
      const s_t u_e1_1_0 = -u_streams[18][0] + u_streams[6][0];
      const s_t u_e2_1_0 = -u_streams[12][0] + u_streams[15][0];
      const s_t u_e3_1_0 = -u_streams[21][0] + u_streams[27][0];
      const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
      const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
      const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
      const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
      const s_t u_g0_1_0 = u_far_1_0;
      const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
      const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
      const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
      const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[21][0];
      const s_t u_e1_2_0 = -u_streams[21][0] + u_streams[9][0];
      const s_t u_e2_2_0 = -u_streams[12][0] + u_streams[24][0];
      const s_t u_e3_2_0 = -u_streams[18][0] + u_streams[27][0];
      const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
      const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
      const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
      const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
      const s_t u_g0_2_0 = u_far_2_0;
      const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
      const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
      const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
      const s_t u_e0_0_1 = u_streams[13][0] - u_streams[1][0];
      const s_t u_e1_0_1 = -u_streams[13][0] + u_streams[4][0];
      const s_t u_e2_0_1 = u_streams[16][0] - u_streams[19][0];
      const s_t u_e3_0_1 = -u_streams[22][0] + u_streams[25][0];
      const s_t u_near_0_1 = u_e0_0_1 + u_e1_0_1;
      const s_t u_far_0_1 = u_e2_0_1 + u_e3_0_1;
      const s_t u_across_0_1 = u_e0_0_1 - u_e1_0_1;
      const s_t u_along_0_1 = u_e2_0_1 - u_e3_0_1;
      const s_t u_g0_0_1 = u_far_0_1;
      const s_t u_g1_0_1 = -u_far_0_1 + u_near_0_1;
      const s_t u_g2_0_1 = u_across_0_1 + u_along_0_1;
      const s_t u_g3_0_1 = u_across_0_1 - u_along_0_1;
      const s_t u_e0_1_1 = u_streams[19][0] - u_streams[1][0];
      const s_t u_e1_1_1 = -u_streams[19][0] + u_streams[7][0];
      const s_t u_e2_1_1 = -u_streams[13][0] + u_streams[16][0];
      const s_t u_e3_1_1 = -u_streams[22][0] + u_streams[28][0];
      const s_t u_near_1_1 = u_e0_1_1 + u_e1_1_1;
      const s_t u_far_1_1 = u_e2_1_1 + u_e3_1_1;
      const s_t u_across_1_1 = u_e0_1_1 - u_e1_1_1;
      const s_t u_along_1_1 = u_e2_1_1 - u_e3_1_1;
      const s_t u_g0_1_1 = u_far_1_1;
      const s_t u_g2_1_1 = -u_far_1_1 + u_near_1_1;
      const s_t u_g1_1_1 = u_across_1_1 + u_along_1_1;
      const s_t u_g3_1_1 = u_across_1_1 - u_along_1_1;
      const s_t u_e0_2_1 = -u_streams[1][0] + u_streams[22][0];
      const s_t u_e1_2_1 = u_streams[10][0] - u_streams[22][0];
      const s_t u_e2_2_1 = -u_streams[13][0] + u_streams[25][0];
      const s_t u_e3_2_1 = -u_streams[19][0] + u_streams[28][0];
      const s_t u_near_2_1 = u_e0_2_1 + u_e1_2_1;
      const s_t u_far_2_1 = u_e2_2_1 + u_e3_2_1;
      const s_t u_across_2_1 = u_e0_2_1 - u_e1_2_1;
      const s_t u_along_2_1 = u_e2_2_1 - u_e3_2_1;
      const s_t u_g0_2_1 = u_far_2_1;
      const s_t u_g3_2_1 = -u_far_2_1 + u_near_2_1;
      const s_t u_g1_2_1 = u_across_2_1 + u_along_2_1;
      const s_t u_g2_2_1 = u_across_2_1 - u_along_2_1;
      const s_t u_e0_0_2 = u_streams[14][0] - u_streams[2][0];
      const s_t u_e1_0_2 = -u_streams[14][0] + u_streams[5][0];
      const s_t u_e2_0_2 = u_streams[17][0] - u_streams[20][0];
      const s_t u_e3_0_2 = -u_streams[23][0] + u_streams[26][0];
      const s_t u_near_0_2 = u_e0_0_2 + u_e1_0_2;
      const s_t u_far_0_2 = u_e2_0_2 + u_e3_0_2;
      const s_t u_across_0_2 = u_e0_0_2 - u_e1_0_2;
      const s_t u_along_0_2 = u_e2_0_2 - u_e3_0_2;
      const s_t u_g0_0_2 = u_far_0_2;
      const s_t u_g1_0_2 = -u_far_0_2 + u_near_0_2;
      const s_t u_g2_0_2 = u_across_0_2 + u_along_0_2;
      const s_t u_g3_0_2 = u_across_0_2 - u_along_0_2;
      const s_t u_e0_1_2 = u_streams[20][0] - u_streams[2][0];
      const s_t u_e1_1_2 = -u_streams[20][0] + u_streams[8][0];
      const s_t u_e2_1_2 = -u_streams[14][0] + u_streams[17][0];
      const s_t u_e3_1_2 = -u_streams[23][0] + u_streams[29][0];
      const s_t u_near_1_2 = u_e0_1_2 + u_e1_1_2;
      const s_t u_far_1_2 = u_e2_1_2 + u_e3_1_2;
      const s_t u_across_1_2 = u_e0_1_2 - u_e1_1_2;
      const s_t u_along_1_2 = u_e2_1_2 - u_e3_1_2;
      const s_t u_g0_1_2 = u_far_1_2;
      const s_t u_g2_1_2 = -u_far_1_2 + u_near_1_2;
      const s_t u_g1_1_2 = u_across_1_2 + u_along_1_2;
      const s_t u_g3_1_2 = u_across_1_2 - u_along_1_2;
      const s_t u_e0_2_2 = u_streams[23][0] - u_streams[2][0];
      const s_t u_e1_2_2 = u_streams[11][0] - u_streams[23][0];
      const s_t u_e2_2_2 = -u_streams[14][0] + u_streams[26][0];
      const s_t u_e3_2_2 = -u_streams[20][0] + u_streams[29][0];
      const s_t u_near_2_2 = u_e0_2_2 + u_e1_2_2;
      const s_t u_far_2_2 = u_e2_2_2 + u_e3_2_2;
      const s_t u_across_2_2 = u_e0_2_2 - u_e1_2_2;
      const s_t u_along_2_2 = u_e2_2_2 - u_e3_2_2;
      const s_t u_g0_2_2 = u_far_2_2;
      const s_t u_g3_2_2 = -u_far_2_2 + u_near_2_2;
      const s_t u_g1_2_2 = u_across_2_2 + u_along_2_2;
      const s_t u_g2_2_2 = u_across_2_2 - u_along_2_2;
      const s_t u_grad0_0 = adj_value0*u_g0_0_0 + adj_value3*u_g0_1_0 + adj_value6*u_g0_2_0;
      const s_t u_grad0_1 = adj_value1*u_g0_0_0 + adj_value4*u_g0_1_0 + adj_value7*u_g0_2_0;
      const s_t u_grad0_2 = adj_value2*u_g0_0_0 + adj_value5*u_g0_1_0 + adj_value8*u_g0_2_0;
      const s_t u_grad0_3 = adj_value0*u_g0_0_1 + adj_value3*u_g0_1_1 + adj_value6*u_g0_2_1;
      const s_t u_grad0_4 = adj_value1*u_g0_0_1 + adj_value4*u_g0_1_1 + adj_value7*u_g0_2_1;
      const s_t u_grad0_5 = adj_value2*u_g0_0_1 + adj_value5*u_g0_1_1 + adj_value8*u_g0_2_1;
      const s_t u_grad0_6 = adj_value0*u_g0_0_2 + adj_value3*u_g0_1_2 + adj_value6*u_g0_2_2;
      const s_t u_grad0_7 = adj_value1*u_g0_0_2 + adj_value4*u_g0_1_2 + adj_value7*u_g0_2_2;
      const s_t u_grad0_8 = adj_value2*u_g0_0_2 + adj_value5*u_g0_1_2 + adj_value8*u_g0_2_2;
      const s_t u_mode0_t0 = s_t(2)*mu_w5;
      const s_t u_mode0_t1 = lmbda_w5*u_grad0_0 + lmbda_w5*u_grad0_4 + lmbda_w5*u_grad0_8;
      const s_t u_mode0_t2 = mu_w5*u_grad0_1 + mu_w5*u_grad0_3;
      const s_t u_mode0_t3 = mu_w5*u_grad0_2 + mu_w5*u_grad0_6;
      const s_t u_mode0_t4 = mu_w5*u_grad0_5 + mu_w5*u_grad0_7;
      const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_1 = u_mode0_t2;
      const s_t u_flux0_2 = u_mode0_t3;
      const s_t u_flux0_3 = u_mode0_t2;
      const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
      const s_t u_flux0_5 = u_mode0_t4;
      const s_t u_flux0_6 = u_mode0_t3;
      const s_t u_flux0_7 = u_mode0_t4;
      const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
      const s_t u_grad1_0 = adj_value0*u_g1_0_0 + adj_value3*u_g1_1_0 + adj_value6*u_g1_2_0;
      const s_t u_grad1_1 = adj_value1*u_g1_0_0 + adj_value4*u_g1_1_0 + adj_value7*u_g1_2_0;
      const s_t u_grad1_2 = adj_value2*u_g1_0_0 + adj_value5*u_g1_1_0 + adj_value8*u_g1_2_0;
      const s_t u_grad1_3 = adj_value0*u_g1_0_1 + adj_value3*u_g1_1_1 + adj_value6*u_g1_2_1;
      const s_t u_grad1_4 = adj_value1*u_g1_0_1 + adj_value4*u_g1_1_1 + adj_value7*u_g1_2_1;
      const s_t u_grad1_5 = adj_value2*u_g1_0_1 + adj_value5*u_g1_1_1 + adj_value8*u_g1_2_1;
      const s_t u_grad1_6 = adj_value0*u_g1_0_2 + adj_value3*u_g1_1_2 + adj_value6*u_g1_2_2;
      const s_t u_grad1_7 = adj_value1*u_g1_0_2 + adj_value4*u_g1_1_2 + adj_value7*u_g1_2_2;
      const s_t u_grad1_8 = adj_value2*u_g1_0_2 + adj_value5*u_g1_1_2 + adj_value8*u_g1_2_2;
      const s_t u_mode1_t0 = s_t(2)*mu_w1;
      const s_t u_mode1_t1 = lmbda_w1*u_grad1_0 + lmbda_w1*u_grad1_4 + lmbda_w1*u_grad1_8;
      const s_t u_mode1_t2 = mu_w1*u_grad1_1 + mu_w1*u_grad1_3;
      const s_t u_mode1_t3 = mu_w1*u_grad1_2 + mu_w1*u_grad1_6;
      const s_t u_mode1_t4 = mu_w1*u_grad1_5 + mu_w1*u_grad1_7;
      const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
      const s_t u_flux1_1 = u_mode1_t2;
      const s_t u_flux1_2 = u_mode1_t3;
      const s_t u_flux1_3 = u_mode1_t2;
      const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
      const s_t u_flux1_5 = u_mode1_t4;
      const s_t u_flux1_6 = u_mode1_t3;
      const s_t u_flux1_7 = u_mode1_t4;
      const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
      const s_t u_grad2_0 = adj_value0*u_g2_0_0 + adj_value3*u_g2_1_0 + adj_value6*u_g2_2_0;
      const s_t u_grad2_1 = adj_value1*u_g2_0_0 + adj_value4*u_g2_1_0 + adj_value7*u_g2_2_0;
      const s_t u_grad2_2 = adj_value2*u_g2_0_0 + adj_value5*u_g2_1_0 + adj_value8*u_g2_2_0;
      const s_t u_grad2_3 = adj_value0*u_g2_0_1 + adj_value3*u_g2_1_1 + adj_value6*u_g2_2_1;
      const s_t u_grad2_4 = adj_value1*u_g2_0_1 + adj_value4*u_g2_1_1 + adj_value7*u_g2_2_1;
      const s_t u_grad2_5 = adj_value2*u_g2_0_1 + adj_value5*u_g2_1_1 + adj_value8*u_g2_2_1;
      const s_t u_grad2_6 = adj_value0*u_g2_0_2 + adj_value3*u_g2_1_2 + adj_value6*u_g2_2_2;
      const s_t u_grad2_7 = adj_value1*u_g2_0_2 + adj_value4*u_g2_1_2 + adj_value7*u_g2_2_2;
      const s_t u_grad2_8 = adj_value2*u_g2_0_2 + adj_value5*u_g2_1_2 + adj_value8*u_g2_2_2;
      const s_t u_mode2_t0 = s_t(2)*mu_w1;
      const s_t u_mode2_t1 = lmbda_w1*u_grad2_0 + lmbda_w1*u_grad2_4 + lmbda_w1*u_grad2_8;
      const s_t u_mode2_t2 = mu_w1*u_grad2_1 + mu_w1*u_grad2_3;
      const s_t u_mode2_t3 = mu_w1*u_grad2_2 + mu_w1*u_grad2_6;
      const s_t u_mode2_t4 = mu_w1*u_grad2_5 + mu_w1*u_grad2_7;
      const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
      const s_t u_flux2_1 = u_mode2_t2;
      const s_t u_flux2_2 = u_mode2_t3;
      const s_t u_flux2_3 = u_mode2_t2;
      const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
      const s_t u_flux2_5 = u_mode2_t4;
      const s_t u_flux2_6 = u_mode2_t3;
      const s_t u_flux2_7 = u_mode2_t4;
      const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
      const s_t u_grad3_0 = adj_value0*u_g3_0_0 + adj_value3*u_g3_1_0 + adj_value6*u_g3_2_0;
      const s_t u_grad3_1 = adj_value1*u_g3_0_0 + adj_value4*u_g3_1_0 + adj_value7*u_g3_2_0;
      const s_t u_grad3_2 = adj_value2*u_g3_0_0 + adj_value5*u_g3_1_0 + adj_value8*u_g3_2_0;
      const s_t u_grad3_3 = adj_value0*u_g3_0_1 + adj_value3*u_g3_1_1 + adj_value6*u_g3_2_1;
      const s_t u_grad3_4 = adj_value1*u_g3_0_1 + adj_value4*u_g3_1_1 + adj_value7*u_g3_2_1;
      const s_t u_grad3_5 = adj_value2*u_g3_0_1 + adj_value5*u_g3_1_1 + adj_value8*u_g3_2_1;
      const s_t u_grad3_6 = adj_value0*u_g3_0_2 + adj_value3*u_g3_1_2 + adj_value6*u_g3_2_2;
      const s_t u_grad3_7 = adj_value1*u_g3_0_2 + adj_value4*u_g3_1_2 + adj_value7*u_g3_2_2;
      const s_t u_grad3_8 = adj_value2*u_g3_0_2 + adj_value5*u_g3_1_2 + adj_value8*u_g3_2_2;
      const s_t u_mode3_t0 = s_t(2)*mu_w1;
      const s_t u_mode3_t1 = lmbda_w1*u_grad3_0 + lmbda_w1*u_grad3_4 + lmbda_w1*u_grad3_8;
      const s_t u_mode3_t2 = mu_w1*u_grad3_1 + mu_w1*u_grad3_3;
      const s_t u_mode3_t3 = mu_w1*u_grad3_2 + mu_w1*u_grad3_6;
      const s_t u_mode3_t4 = mu_w1*u_grad3_5 + mu_w1*u_grad3_7;
      const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
      const s_t u_flux3_1 = u_mode3_t2;
      const s_t u_flux3_2 = u_mode3_t3;
      const s_t u_flux3_3 = u_mode3_t2;
      const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
      const s_t u_flux3_5 = u_mode3_t4;
      const s_t u_flux3_6 = u_mode3_t3;
      const s_t u_flux3_7 = u_mode3_t4;
      const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
      const s_t ru_g0_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
      const s_t ru_g0_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
      const s_t ru_g0_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
      const s_t ru_g0_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
      const s_t ru_g0_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
      const s_t ru_g0_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
      const s_t ru_g0_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
      const s_t ru_g0_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
      const s_t ru_g0_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
      const s_t ru_g1_0_0 = adj_value0*u_flux1_0 + adj_value1*u_flux1_1 + adj_value2*u_flux1_2;
      const s_t ru_g1_1_0 = adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
      const s_t ru_g1_2_0 = adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
      const s_t ru_g1_0_1 = adj_value0*u_flux1_3 + adj_value1*u_flux1_4 + adj_value2*u_flux1_5;
      const s_t ru_g1_1_1 = adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
      const s_t ru_g1_2_1 = adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
      const s_t ru_g1_0_2 = adj_value0*u_flux1_6 + adj_value1*u_flux1_7 + adj_value2*u_flux1_8;
      const s_t ru_g1_1_2 = adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
      const s_t ru_g1_2_2 = adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
      const s_t ru_g2_0_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2;
      const s_t ru_g2_1_0 = adj_value3*u_flux2_0 + adj_value4*u_flux2_1 + adj_value5*u_flux2_2;
      const s_t ru_g2_2_0 = adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
      const s_t ru_g2_0_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5;
      const s_t ru_g2_1_1 = adj_value3*u_flux2_3 + adj_value4*u_flux2_4 + adj_value5*u_flux2_5;
      const s_t ru_g2_2_1 = adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
      const s_t ru_g2_0_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8;
      const s_t ru_g2_1_2 = adj_value3*u_flux2_6 + adj_value4*u_flux2_7 + adj_value5*u_flux2_8;
      const s_t ru_g2_2_2 = adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
      const s_t ru_g3_0_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2;
      const s_t ru_g3_1_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2;
      const s_t ru_g3_2_0 = adj_value6*u_flux3_0 + adj_value7*u_flux3_1 + adj_value8*u_flux3_2;
      const s_t ru_g3_0_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5;
      const s_t ru_g3_1_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5;
      const s_t ru_g3_2_1 = adj_value6*u_flux3_3 + adj_value7*u_flux3_4 + adj_value8*u_flux3_5;
      const s_t ru_g3_0_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8;
      const s_t ru_g3_1_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8;
      const s_t ru_g3_2_2 = adj_value6*u_flux3_6 + adj_value7*u_flux3_7 + adj_value8*u_flux3_8;
      value[0] += ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_0_1*u_g0_0_1 + ((s_t(1) / s_t(2)))*ru_g0_0_2*u_g0_0_2 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_1_1*u_g0_1_1 + ((s_t(1) / s_t(2)))*ru_g0_1_2*u_g0_1_2 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g0_2_1*u_g0_2_1 + ((s_t(1) / s_t(2)))*ru_g0_2_2*u_g0_2_2 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_0_1*u_g1_0_1 + ((s_t(1) / s_t(2)))*ru_g1_0_2*u_g1_0_2 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_1_1*u_g1_1_1 + ((s_t(1) / s_t(2)))*ru_g1_1_2*u_g1_1_2 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g1_2_1*u_g1_2_1 + ((s_t(1) / s_t(2)))*ru_g1_2_2*u_g1_2_2 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_0_1*u_g2_0_1 + ((s_t(1) / s_t(2)))*ru_g2_0_2*u_g2_0_2 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_1_1*u_g2_1_1 + ((s_t(1) / s_t(2)))*ru_g2_1_2*u_g2_1_2 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g2_2_1*u_g2_2_1 + ((s_t(1) / s_t(2)))*ru_g2_2_2*u_g2_2_2 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_0_1*u_g3_0_1 + ((s_t(1) / s_t(2)))*ru_g3_0_2*u_g3_0_2 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_1_1*u_g3_1_1 + ((s_t(1) / s_t(2)))*ru_g3_1_2*u_g3_1_2 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0 + ((s_t(1) / s_t(2)))*ru_g3_2_1*u_g3_2_1 + ((s_t(1) / s_t(2)))*ru_g3_2_2*u_g3_2_2;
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
    const s_t weight1 = ((s_t(1) / s_t(30)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight5 = s_t(5)*weight1;
    const s_t lmbda_w5 = lmbda*weight5;
    const s_t mu_w5 = mu*weight5;
    const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[12][0];
    const s_t u_e1_0_0 = -u_streams[12][0] + u_streams[3][0];
    const s_t u_e2_0_0 = u_streams[15][0] - u_streams[18][0];
    const s_t u_e3_0_0 = -u_streams[21][0] + u_streams[24][0];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[18][0];
    const s_t u_e1_1_0 = -u_streams[18][0] + u_streams[6][0];
    const s_t u_e2_1_0 = -u_streams[12][0] + u_streams[15][0];
    const s_t u_e3_1_0 = -u_streams[21][0] + u_streams[27][0];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[21][0];
    const s_t u_e1_2_0 = -u_streams[21][0] + u_streams[9][0];
    const s_t u_e2_2_0 = -u_streams[12][0] + u_streams[24][0];
    const s_t u_e3_2_0 = -u_streams[18][0] + u_streams[27][0];
    const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
    const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
    const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
    const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
    const s_t u_g0_2_0 = u_far_2_0;
    const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
    const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
    const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
    const s_t u_e0_0_1 = u_streams[13][0] - u_streams[1][0];
    const s_t u_e1_0_1 = -u_streams[13][0] + u_streams[4][0];
    const s_t u_e2_0_1 = u_streams[16][0] - u_streams[19][0];
    const s_t u_e3_0_1 = -u_streams[22][0] + u_streams[25][0];
    const s_t u_near_0_1 = u_e0_0_1 + u_e1_0_1;
    const s_t u_far_0_1 = u_e2_0_1 + u_e3_0_1;
    const s_t u_across_0_1 = u_e0_0_1 - u_e1_0_1;
    const s_t u_along_0_1 = u_e2_0_1 - u_e3_0_1;
    const s_t u_g0_0_1 = u_far_0_1;
    const s_t u_g1_0_1 = -u_far_0_1 + u_near_0_1;
    const s_t u_g2_0_1 = u_across_0_1 + u_along_0_1;
    const s_t u_g3_0_1 = u_across_0_1 - u_along_0_1;
    const s_t u_e0_1_1 = u_streams[19][0] - u_streams[1][0];
    const s_t u_e1_1_1 = -u_streams[19][0] + u_streams[7][0];
    const s_t u_e2_1_1 = -u_streams[13][0] + u_streams[16][0];
    const s_t u_e3_1_1 = -u_streams[22][0] + u_streams[28][0];
    const s_t u_near_1_1 = u_e0_1_1 + u_e1_1_1;
    const s_t u_far_1_1 = u_e2_1_1 + u_e3_1_1;
    const s_t u_across_1_1 = u_e0_1_1 - u_e1_1_1;
    const s_t u_along_1_1 = u_e2_1_1 - u_e3_1_1;
    const s_t u_g0_1_1 = u_far_1_1;
    const s_t u_g2_1_1 = -u_far_1_1 + u_near_1_1;
    const s_t u_g1_1_1 = u_across_1_1 + u_along_1_1;
    const s_t u_g3_1_1 = u_across_1_1 - u_along_1_1;
    const s_t u_e0_2_1 = -u_streams[1][0] + u_streams[22][0];
    const s_t u_e1_2_1 = u_streams[10][0] - u_streams[22][0];
    const s_t u_e2_2_1 = -u_streams[13][0] + u_streams[25][0];
    const s_t u_e3_2_1 = -u_streams[19][0] + u_streams[28][0];
    const s_t u_near_2_1 = u_e0_2_1 + u_e1_2_1;
    const s_t u_far_2_1 = u_e2_2_1 + u_e3_2_1;
    const s_t u_across_2_1 = u_e0_2_1 - u_e1_2_1;
    const s_t u_along_2_1 = u_e2_2_1 - u_e3_2_1;
    const s_t u_g0_2_1 = u_far_2_1;
    const s_t u_g3_2_1 = -u_far_2_1 + u_near_2_1;
    const s_t u_g1_2_1 = u_across_2_1 + u_along_2_1;
    const s_t u_g2_2_1 = u_across_2_1 - u_along_2_1;
    const s_t u_e0_0_2 = u_streams[14][0] - u_streams[2][0];
    const s_t u_e1_0_2 = -u_streams[14][0] + u_streams[5][0];
    const s_t u_e2_0_2 = u_streams[17][0] - u_streams[20][0];
    const s_t u_e3_0_2 = -u_streams[23][0] + u_streams[26][0];
    const s_t u_near_0_2 = u_e0_0_2 + u_e1_0_2;
    const s_t u_far_0_2 = u_e2_0_2 + u_e3_0_2;
    const s_t u_across_0_2 = u_e0_0_2 - u_e1_0_2;
    const s_t u_along_0_2 = u_e2_0_2 - u_e3_0_2;
    const s_t u_g0_0_2 = u_far_0_2;
    const s_t u_g1_0_2 = -u_far_0_2 + u_near_0_2;
    const s_t u_g2_0_2 = u_across_0_2 + u_along_0_2;
    const s_t u_g3_0_2 = u_across_0_2 - u_along_0_2;
    const s_t u_e0_1_2 = u_streams[20][0] - u_streams[2][0];
    const s_t u_e1_1_2 = -u_streams[20][0] + u_streams[8][0];
    const s_t u_e2_1_2 = -u_streams[14][0] + u_streams[17][0];
    const s_t u_e3_1_2 = -u_streams[23][0] + u_streams[29][0];
    const s_t u_near_1_2 = u_e0_1_2 + u_e1_1_2;
    const s_t u_far_1_2 = u_e2_1_2 + u_e3_1_2;
    const s_t u_across_1_2 = u_e0_1_2 - u_e1_1_2;
    const s_t u_along_1_2 = u_e2_1_2 - u_e3_1_2;
    const s_t u_g0_1_2 = u_far_1_2;
    const s_t u_g2_1_2 = -u_far_1_2 + u_near_1_2;
    const s_t u_g1_1_2 = u_across_1_2 + u_along_1_2;
    const s_t u_g3_1_2 = u_across_1_2 - u_along_1_2;
    const s_t u_e0_2_2 = u_streams[23][0] - u_streams[2][0];
    const s_t u_e1_2_2 = u_streams[11][0] - u_streams[23][0];
    const s_t u_e2_2_2 = -u_streams[14][0] + u_streams[26][0];
    const s_t u_e3_2_2 = -u_streams[20][0] + u_streams[29][0];
    const s_t u_near_2_2 = u_e0_2_2 + u_e1_2_2;
    const s_t u_far_2_2 = u_e2_2_2 + u_e3_2_2;
    const s_t u_across_2_2 = u_e0_2_2 - u_e1_2_2;
    const s_t u_along_2_2 = u_e2_2_2 - u_e3_2_2;
    const s_t u_g0_2_2 = u_far_2_2;
    const s_t u_g3_2_2 = -u_far_2_2 + u_near_2_2;
    const s_t u_g1_2_2 = u_across_2_2 + u_along_2_2;
    const s_t u_g2_2_2 = u_across_2_2 - u_along_2_2;
    const s_t h_e0_0_0 = -h_streams[0][0] + h_streams[12][0];
    const s_t h_e1_0_0 = -h_streams[12][0] + h_streams[3][0];
    const s_t h_e2_0_0 = h_streams[15][0] - h_streams[18][0];
    const s_t h_e3_0_0 = -h_streams[21][0] + h_streams[24][0];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][0] + h_streams[18][0];
    const s_t h_e1_1_0 = -h_streams[18][0] + h_streams[6][0];
    const s_t h_e2_1_0 = -h_streams[12][0] + h_streams[15][0];
    const s_t h_e3_1_0 = -h_streams[21][0] + h_streams[27][0];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][0] + h_streams[21][0];
    const s_t h_e1_2_0 = -h_streams[21][0] + h_streams[9][0];
    const s_t h_e2_2_0 = -h_streams[12][0] + h_streams[24][0];
    const s_t h_e3_2_0 = -h_streams[18][0] + h_streams[27][0];
    const s_t h_near_2_0 = h_e0_2_0 + h_e1_2_0;
    const s_t h_far_2_0 = h_e2_2_0 + h_e3_2_0;
    const s_t h_across_2_0 = h_e0_2_0 - h_e1_2_0;
    const s_t h_along_2_0 = h_e2_2_0 - h_e3_2_0;
    const s_t h_g0_2_0 = h_far_2_0;
    const s_t h_g3_2_0 = -h_far_2_0 + h_near_2_0;
    const s_t h_g1_2_0 = h_across_2_0 + h_along_2_0;
    const s_t h_g2_2_0 = h_across_2_0 - h_along_2_0;
    const s_t h_e0_0_1 = h_streams[13][0] - h_streams[1][0];
    const s_t h_e1_0_1 = -h_streams[13][0] + h_streams[4][0];
    const s_t h_e2_0_1 = h_streams[16][0] - h_streams[19][0];
    const s_t h_e3_0_1 = -h_streams[22][0] + h_streams[25][0];
    const s_t h_near_0_1 = h_e0_0_1 + h_e1_0_1;
    const s_t h_far_0_1 = h_e2_0_1 + h_e3_0_1;
    const s_t h_across_0_1 = h_e0_0_1 - h_e1_0_1;
    const s_t h_along_0_1 = h_e2_0_1 - h_e3_0_1;
    const s_t h_g0_0_1 = h_far_0_1;
    const s_t h_g1_0_1 = -h_far_0_1 + h_near_0_1;
    const s_t h_g2_0_1 = h_across_0_1 + h_along_0_1;
    const s_t h_g3_0_1 = h_across_0_1 - h_along_0_1;
    const s_t h_e0_1_1 = h_streams[19][0] - h_streams[1][0];
    const s_t h_e1_1_1 = -h_streams[19][0] + h_streams[7][0];
    const s_t h_e2_1_1 = -h_streams[13][0] + h_streams[16][0];
    const s_t h_e3_1_1 = -h_streams[22][0] + h_streams[28][0];
    const s_t h_near_1_1 = h_e0_1_1 + h_e1_1_1;
    const s_t h_far_1_1 = h_e2_1_1 + h_e3_1_1;
    const s_t h_across_1_1 = h_e0_1_1 - h_e1_1_1;
    const s_t h_along_1_1 = h_e2_1_1 - h_e3_1_1;
    const s_t h_g0_1_1 = h_far_1_1;
    const s_t h_g2_1_1 = -h_far_1_1 + h_near_1_1;
    const s_t h_g1_1_1 = h_across_1_1 + h_along_1_1;
    const s_t h_g3_1_1 = h_across_1_1 - h_along_1_1;
    const s_t h_e0_2_1 = -h_streams[1][0] + h_streams[22][0];
    const s_t h_e1_2_1 = h_streams[10][0] - h_streams[22][0];
    const s_t h_e2_2_1 = -h_streams[13][0] + h_streams[25][0];
    const s_t h_e3_2_1 = -h_streams[19][0] + h_streams[28][0];
    const s_t h_near_2_1 = h_e0_2_1 + h_e1_2_1;
    const s_t h_far_2_1 = h_e2_2_1 + h_e3_2_1;
    const s_t h_across_2_1 = h_e0_2_1 - h_e1_2_1;
    const s_t h_along_2_1 = h_e2_2_1 - h_e3_2_1;
    const s_t h_g0_2_1 = h_far_2_1;
    const s_t h_g3_2_1 = -h_far_2_1 + h_near_2_1;
    const s_t h_g1_2_1 = h_across_2_1 + h_along_2_1;
    const s_t h_g2_2_1 = h_across_2_1 - h_along_2_1;
    const s_t h_e0_0_2 = h_streams[14][0] - h_streams[2][0];
    const s_t h_e1_0_2 = -h_streams[14][0] + h_streams[5][0];
    const s_t h_e2_0_2 = h_streams[17][0] - h_streams[20][0];
    const s_t h_e3_0_2 = -h_streams[23][0] + h_streams[26][0];
    const s_t h_near_0_2 = h_e0_0_2 + h_e1_0_2;
    const s_t h_far_0_2 = h_e2_0_2 + h_e3_0_2;
    const s_t h_across_0_2 = h_e0_0_2 - h_e1_0_2;
    const s_t h_along_0_2 = h_e2_0_2 - h_e3_0_2;
    const s_t h_g0_0_2 = h_far_0_2;
    const s_t h_g1_0_2 = -h_far_0_2 + h_near_0_2;
    const s_t h_g2_0_2 = h_across_0_2 + h_along_0_2;
    const s_t h_g3_0_2 = h_across_0_2 - h_along_0_2;
    const s_t h_e0_1_2 = h_streams[20][0] - h_streams[2][0];
    const s_t h_e1_1_2 = -h_streams[20][0] + h_streams[8][0];
    const s_t h_e2_1_2 = -h_streams[14][0] + h_streams[17][0];
    const s_t h_e3_1_2 = -h_streams[23][0] + h_streams[29][0];
    const s_t h_near_1_2 = h_e0_1_2 + h_e1_1_2;
    const s_t h_far_1_2 = h_e2_1_2 + h_e3_1_2;
    const s_t h_across_1_2 = h_e0_1_2 - h_e1_1_2;
    const s_t h_along_1_2 = h_e2_1_2 - h_e3_1_2;
    const s_t h_g0_1_2 = h_far_1_2;
    const s_t h_g2_1_2 = -h_far_1_2 + h_near_1_2;
    const s_t h_g1_1_2 = h_across_1_2 + h_along_1_2;
    const s_t h_g3_1_2 = h_across_1_2 - h_along_1_2;
    const s_t h_e0_2_2 = h_streams[23][0] - h_streams[2][0];
    const s_t h_e1_2_2 = h_streams[11][0] - h_streams[23][0];
    const s_t h_e2_2_2 = -h_streams[14][0] + h_streams[26][0];
    const s_t h_e3_2_2 = -h_streams[20][0] + h_streams[29][0];
    const s_t h_near_2_2 = h_e0_2_2 + h_e1_2_2;
    const s_t h_far_2_2 = h_e2_2_2 + h_e3_2_2;
    const s_t h_across_2_2 = h_e0_2_2 - h_e1_2_2;
    const s_t h_along_2_2 = h_e2_2_2 - h_e3_2_2;
    const s_t h_g0_2_2 = h_far_2_2;
    const s_t h_g3_2_2 = -h_far_2_2 + h_near_2_2;
    const s_t h_g1_2_2 = h_across_2_2 + h_along_2_2;
    const s_t h_g2_2_2 = h_across_2_2 - h_along_2_2;
    const s_t u_grad0_0 = adj_value0*u_g0_0_0 + adj_value3*u_g0_1_0 + adj_value6*u_g0_2_0;
    const s_t u_grad0_1 = adj_value1*u_g0_0_0 + adj_value4*u_g0_1_0 + adj_value7*u_g0_2_0;
    const s_t u_grad0_2 = adj_value2*u_g0_0_0 + adj_value5*u_g0_1_0 + adj_value8*u_g0_2_0;
    const s_t u_grad0_3 = adj_value0*u_g0_0_1 + adj_value3*u_g0_1_1 + adj_value6*u_g0_2_1;
    const s_t u_grad0_4 = adj_value1*u_g0_0_1 + adj_value4*u_g0_1_1 + adj_value7*u_g0_2_1;
    const s_t u_grad0_5 = adj_value2*u_g0_0_1 + adj_value5*u_g0_1_1 + adj_value8*u_g0_2_1;
    const s_t u_grad0_6 = adj_value0*u_g0_0_2 + adj_value3*u_g0_1_2 + adj_value6*u_g0_2_2;
    const s_t u_grad0_7 = adj_value1*u_g0_0_2 + adj_value4*u_g0_1_2 + adj_value7*u_g0_2_2;
    const s_t u_grad0_8 = adj_value2*u_g0_0_2 + adj_value5*u_g0_1_2 + adj_value8*u_g0_2_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w5;
    const s_t u_mode0_t1 = lmbda_w5*u_grad0_0 + lmbda_w5*u_grad0_4 + lmbda_w5*u_grad0_8;
    const s_t u_mode0_t2 = mu_w5*u_grad0_1 + mu_w5*u_grad0_3;
    const s_t u_mode0_t3 = mu_w5*u_grad0_2 + mu_w5*u_grad0_6;
    const s_t u_mode0_t4 = mu_w5*u_grad0_5 + mu_w5*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t u_grad1_0 = adj_value0*u_g1_0_0 + adj_value3*u_g1_1_0 + adj_value6*u_g1_2_0;
    const s_t u_grad1_1 = adj_value1*u_g1_0_0 + adj_value4*u_g1_1_0 + adj_value7*u_g1_2_0;
    const s_t u_grad1_2 = adj_value2*u_g1_0_0 + adj_value5*u_g1_1_0 + adj_value8*u_g1_2_0;
    const s_t u_grad1_3 = adj_value0*u_g1_0_1 + adj_value3*u_g1_1_1 + adj_value6*u_g1_2_1;
    const s_t u_grad1_4 = adj_value1*u_g1_0_1 + adj_value4*u_g1_1_1 + adj_value7*u_g1_2_1;
    const s_t u_grad1_5 = adj_value2*u_g1_0_1 + adj_value5*u_g1_1_1 + adj_value8*u_g1_2_1;
    const s_t u_grad1_6 = adj_value0*u_g1_0_2 + adj_value3*u_g1_1_2 + adj_value6*u_g1_2_2;
    const s_t u_grad1_7 = adj_value1*u_g1_0_2 + adj_value4*u_g1_1_2 + adj_value7*u_g1_2_2;
    const s_t u_grad1_8 = adj_value2*u_g1_0_2 + adj_value5*u_g1_1_2 + adj_value8*u_g1_2_2;
    const s_t u_mode1_t0 = s_t(2)*mu_w1;
    const s_t u_mode1_t1 = lmbda_w1*u_grad1_0 + lmbda_w1*u_grad1_4 + lmbda_w1*u_grad1_8;
    const s_t u_mode1_t2 = mu_w1*u_grad1_1 + mu_w1*u_grad1_3;
    const s_t u_mode1_t3 = mu_w1*u_grad1_2 + mu_w1*u_grad1_6;
    const s_t u_mode1_t4 = mu_w1*u_grad1_5 + mu_w1*u_grad1_7;
    const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_1 = u_mode1_t2;
    const s_t u_flux1_2 = u_mode1_t3;
    const s_t u_flux1_3 = u_mode1_t2;
    const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_5 = u_mode1_t4;
    const s_t u_flux1_6 = u_mode1_t3;
    const s_t u_flux1_7 = u_mode1_t4;
    const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
    const s_t u_grad2_0 = adj_value0*u_g2_0_0 + adj_value3*u_g2_1_0 + adj_value6*u_g2_2_0;
    const s_t u_grad2_1 = adj_value1*u_g2_0_0 + adj_value4*u_g2_1_0 + adj_value7*u_g2_2_0;
    const s_t u_grad2_2 = adj_value2*u_g2_0_0 + adj_value5*u_g2_1_0 + adj_value8*u_g2_2_0;
    const s_t u_grad2_3 = adj_value0*u_g2_0_1 + adj_value3*u_g2_1_1 + adj_value6*u_g2_2_1;
    const s_t u_grad2_4 = adj_value1*u_g2_0_1 + adj_value4*u_g2_1_1 + adj_value7*u_g2_2_1;
    const s_t u_grad2_5 = adj_value2*u_g2_0_1 + adj_value5*u_g2_1_1 + adj_value8*u_g2_2_1;
    const s_t u_grad2_6 = adj_value0*u_g2_0_2 + adj_value3*u_g2_1_2 + adj_value6*u_g2_2_2;
    const s_t u_grad2_7 = adj_value1*u_g2_0_2 + adj_value4*u_g2_1_2 + adj_value7*u_g2_2_2;
    const s_t u_grad2_8 = adj_value2*u_g2_0_2 + adj_value5*u_g2_1_2 + adj_value8*u_g2_2_2;
    const s_t u_mode2_t0 = s_t(2)*mu_w1;
    const s_t u_mode2_t1 = lmbda_w1*u_grad2_0 + lmbda_w1*u_grad2_4 + lmbda_w1*u_grad2_8;
    const s_t u_mode2_t2 = mu_w1*u_grad2_1 + mu_w1*u_grad2_3;
    const s_t u_mode2_t3 = mu_w1*u_grad2_2 + mu_w1*u_grad2_6;
    const s_t u_mode2_t4 = mu_w1*u_grad2_5 + mu_w1*u_grad2_7;
    const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_1 = u_mode2_t2;
    const s_t u_flux2_2 = u_mode2_t3;
    const s_t u_flux2_3 = u_mode2_t2;
    const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_5 = u_mode2_t4;
    const s_t u_flux2_6 = u_mode2_t3;
    const s_t u_flux2_7 = u_mode2_t4;
    const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
    const s_t u_grad3_0 = adj_value0*u_g3_0_0 + adj_value3*u_g3_1_0 + adj_value6*u_g3_2_0;
    const s_t u_grad3_1 = adj_value1*u_g3_0_0 + adj_value4*u_g3_1_0 + adj_value7*u_g3_2_0;
    const s_t u_grad3_2 = adj_value2*u_g3_0_0 + adj_value5*u_g3_1_0 + adj_value8*u_g3_2_0;
    const s_t u_grad3_3 = adj_value0*u_g3_0_1 + adj_value3*u_g3_1_1 + adj_value6*u_g3_2_1;
    const s_t u_grad3_4 = adj_value1*u_g3_0_1 + adj_value4*u_g3_1_1 + adj_value7*u_g3_2_1;
    const s_t u_grad3_5 = adj_value2*u_g3_0_1 + adj_value5*u_g3_1_1 + adj_value8*u_g3_2_1;
    const s_t u_grad3_6 = adj_value0*u_g3_0_2 + adj_value3*u_g3_1_2 + adj_value6*u_g3_2_2;
    const s_t u_grad3_7 = adj_value1*u_g3_0_2 + adj_value4*u_g3_1_2 + adj_value7*u_g3_2_2;
    const s_t u_grad3_8 = adj_value2*u_g3_0_2 + adj_value5*u_g3_1_2 + adj_value8*u_g3_2_2;
    const s_t u_mode3_t0 = s_t(2)*mu_w1;
    const s_t u_mode3_t1 = lmbda_w1*u_grad3_0 + lmbda_w1*u_grad3_4 + lmbda_w1*u_grad3_8;
    const s_t u_mode3_t2 = mu_w1*u_grad3_1 + mu_w1*u_grad3_3;
    const s_t u_mode3_t3 = mu_w1*u_grad3_2 + mu_w1*u_grad3_6;
    const s_t u_mode3_t4 = mu_w1*u_grad3_5 + mu_w1*u_grad3_7;
    const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_1 = u_mode3_t2;
    const s_t u_flux3_2 = u_mode3_t3;
    const s_t u_flux3_3 = u_mode3_t2;
    const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_5 = u_mode3_t4;
    const s_t u_flux3_6 = u_mode3_t3;
    const s_t u_flux3_7 = u_mode3_t4;
    const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
    const s_t ru_g0_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t ru_g0_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t ru_g0_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t ru_g0_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t ru_g0_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t ru_g0_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t ru_g0_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t ru_g0_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t ru_g0_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    const s_t ru_g1_0_0 = adj_value0*u_flux1_0 + adj_value1*u_flux1_1 + adj_value2*u_flux1_2;
    const s_t ru_g1_1_0 = adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
    const s_t ru_g1_2_0 = adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
    const s_t ru_g1_0_1 = adj_value0*u_flux1_3 + adj_value1*u_flux1_4 + adj_value2*u_flux1_5;
    const s_t ru_g1_1_1 = adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
    const s_t ru_g1_2_1 = adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
    const s_t ru_g1_0_2 = adj_value0*u_flux1_6 + adj_value1*u_flux1_7 + adj_value2*u_flux1_8;
    const s_t ru_g1_1_2 = adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
    const s_t ru_g1_2_2 = adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
    const s_t ru_g2_0_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2;
    const s_t ru_g2_1_0 = adj_value3*u_flux2_0 + adj_value4*u_flux2_1 + adj_value5*u_flux2_2;
    const s_t ru_g2_2_0 = adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
    const s_t ru_g2_0_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5;
    const s_t ru_g2_1_1 = adj_value3*u_flux2_3 + adj_value4*u_flux2_4 + adj_value5*u_flux2_5;
    const s_t ru_g2_2_1 = adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
    const s_t ru_g2_0_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8;
    const s_t ru_g2_1_2 = adj_value3*u_flux2_6 + adj_value4*u_flux2_7 + adj_value5*u_flux2_8;
    const s_t ru_g2_2_2 = adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
    const s_t ru_g3_0_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2;
    const s_t ru_g3_1_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2;
    const s_t ru_g3_2_0 = adj_value6*u_flux3_0 + adj_value7*u_flux3_1 + adj_value8*u_flux3_2;
    const s_t ru_g3_0_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5;
    const s_t ru_g3_1_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5;
    const s_t ru_g3_2_1 = adj_value6*u_flux3_3 + adj_value7*u_flux3_4 + adj_value8*u_flux3_5;
    const s_t ru_g3_0_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8;
    const s_t ru_g3_1_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8;
    const s_t ru_g3_2_2 = adj_value6*u_flux3_6 + adj_value7*u_flux3_7 + adj_value8*u_flux3_8;
    const s_t h_grad0_0 = adj_value0*h_g0_0_0 + adj_value3*h_g0_1_0 + adj_value6*h_g0_2_0;
    const s_t h_grad0_1 = adj_value1*h_g0_0_0 + adj_value4*h_g0_1_0 + adj_value7*h_g0_2_0;
    const s_t h_grad0_2 = adj_value2*h_g0_0_0 + adj_value5*h_g0_1_0 + adj_value8*h_g0_2_0;
    const s_t h_grad0_3 = adj_value0*h_g0_0_1 + adj_value3*h_g0_1_1 + adj_value6*h_g0_2_1;
    const s_t h_grad0_4 = adj_value1*h_g0_0_1 + adj_value4*h_g0_1_1 + adj_value7*h_g0_2_1;
    const s_t h_grad0_5 = adj_value2*h_g0_0_1 + adj_value5*h_g0_1_1 + adj_value8*h_g0_2_1;
    const s_t h_grad0_6 = adj_value0*h_g0_0_2 + adj_value3*h_g0_1_2 + adj_value6*h_g0_2_2;
    const s_t h_grad0_7 = adj_value1*h_g0_0_2 + adj_value4*h_g0_1_2 + adj_value7*h_g0_2_2;
    const s_t h_grad0_8 = adj_value2*h_g0_0_2 + adj_value5*h_g0_1_2 + adj_value8*h_g0_2_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w5;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w5 + h_grad0_4*lmbda_w5 + h_grad0_8*lmbda_w5;
    const s_t h_mode0_t2 = h_grad0_1*mu_w5 + h_grad0_3*mu_w5;
    const s_t h_mode0_t3 = h_grad0_2*mu_w5 + h_grad0_6*mu_w5;
    const s_t h_mode0_t4 = h_grad0_5*mu_w5 + h_grad0_7*mu_w5;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t h_grad1_0 = adj_value0*h_g1_0_0 + adj_value3*h_g1_1_0 + adj_value6*h_g1_2_0;
    const s_t h_grad1_1 = adj_value1*h_g1_0_0 + adj_value4*h_g1_1_0 + adj_value7*h_g1_2_0;
    const s_t h_grad1_2 = adj_value2*h_g1_0_0 + adj_value5*h_g1_1_0 + adj_value8*h_g1_2_0;
    const s_t h_grad1_3 = adj_value0*h_g1_0_1 + adj_value3*h_g1_1_1 + adj_value6*h_g1_2_1;
    const s_t h_grad1_4 = adj_value1*h_g1_0_1 + adj_value4*h_g1_1_1 + adj_value7*h_g1_2_1;
    const s_t h_grad1_5 = adj_value2*h_g1_0_1 + adj_value5*h_g1_1_1 + adj_value8*h_g1_2_1;
    const s_t h_grad1_6 = adj_value0*h_g1_0_2 + adj_value3*h_g1_1_2 + adj_value6*h_g1_2_2;
    const s_t h_grad1_7 = adj_value1*h_g1_0_2 + adj_value4*h_g1_1_2 + adj_value7*h_g1_2_2;
    const s_t h_grad1_8 = adj_value2*h_g1_0_2 + adj_value5*h_g1_1_2 + adj_value8*h_g1_2_2;
    const s_t h_mode1_t0 = s_t(2)*mu_w1;
    const s_t h_mode1_t1 = h_grad1_0*lmbda_w1 + h_grad1_4*lmbda_w1 + h_grad1_8*lmbda_w1;
    const s_t h_mode1_t2 = h_grad1_1*mu_w1 + h_grad1_3*mu_w1;
    const s_t h_mode1_t3 = h_grad1_2*mu_w1 + h_grad1_6*mu_w1;
    const s_t h_mode1_t4 = h_grad1_5*mu_w1 + h_grad1_7*mu_w1;
    const s_t h_flux1_0 = h_grad1_0*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_1 = h_mode1_t2;
    const s_t h_flux1_2 = h_mode1_t3;
    const s_t h_flux1_3 = h_mode1_t2;
    const s_t h_flux1_4 = h_grad1_4*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_5 = h_mode1_t4;
    const s_t h_flux1_6 = h_mode1_t3;
    const s_t h_flux1_7 = h_mode1_t4;
    const s_t h_flux1_8 = h_grad1_8*h_mode1_t0 + h_mode1_t1;
    const s_t h_grad2_0 = adj_value0*h_g2_0_0 + adj_value3*h_g2_1_0 + adj_value6*h_g2_2_0;
    const s_t h_grad2_1 = adj_value1*h_g2_0_0 + adj_value4*h_g2_1_0 + adj_value7*h_g2_2_0;
    const s_t h_grad2_2 = adj_value2*h_g2_0_0 + adj_value5*h_g2_1_0 + adj_value8*h_g2_2_0;
    const s_t h_grad2_3 = adj_value0*h_g2_0_1 + adj_value3*h_g2_1_1 + adj_value6*h_g2_2_1;
    const s_t h_grad2_4 = adj_value1*h_g2_0_1 + adj_value4*h_g2_1_1 + adj_value7*h_g2_2_1;
    const s_t h_grad2_5 = adj_value2*h_g2_0_1 + adj_value5*h_g2_1_1 + adj_value8*h_g2_2_1;
    const s_t h_grad2_6 = adj_value0*h_g2_0_2 + adj_value3*h_g2_1_2 + adj_value6*h_g2_2_2;
    const s_t h_grad2_7 = adj_value1*h_g2_0_2 + adj_value4*h_g2_1_2 + adj_value7*h_g2_2_2;
    const s_t h_grad2_8 = adj_value2*h_g2_0_2 + adj_value5*h_g2_1_2 + adj_value8*h_g2_2_2;
    const s_t h_mode2_t0 = s_t(2)*mu_w1;
    const s_t h_mode2_t1 = h_grad2_0*lmbda_w1 + h_grad2_4*lmbda_w1 + h_grad2_8*lmbda_w1;
    const s_t h_mode2_t2 = h_grad2_1*mu_w1 + h_grad2_3*mu_w1;
    const s_t h_mode2_t3 = h_grad2_2*mu_w1 + h_grad2_6*mu_w1;
    const s_t h_mode2_t4 = h_grad2_5*mu_w1 + h_grad2_7*mu_w1;
    const s_t h_flux2_0 = h_grad2_0*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_1 = h_mode2_t2;
    const s_t h_flux2_2 = h_mode2_t3;
    const s_t h_flux2_3 = h_mode2_t2;
    const s_t h_flux2_4 = h_grad2_4*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_5 = h_mode2_t4;
    const s_t h_flux2_6 = h_mode2_t3;
    const s_t h_flux2_7 = h_mode2_t4;
    const s_t h_flux2_8 = h_grad2_8*h_mode2_t0 + h_mode2_t1;
    const s_t h_grad3_0 = adj_value0*h_g3_0_0 + adj_value3*h_g3_1_0 + adj_value6*h_g3_2_0;
    const s_t h_grad3_1 = adj_value1*h_g3_0_0 + adj_value4*h_g3_1_0 + adj_value7*h_g3_2_0;
    const s_t h_grad3_2 = adj_value2*h_g3_0_0 + adj_value5*h_g3_1_0 + adj_value8*h_g3_2_0;
    const s_t h_grad3_3 = adj_value0*h_g3_0_1 + adj_value3*h_g3_1_1 + adj_value6*h_g3_2_1;
    const s_t h_grad3_4 = adj_value1*h_g3_0_1 + adj_value4*h_g3_1_1 + adj_value7*h_g3_2_1;
    const s_t h_grad3_5 = adj_value2*h_g3_0_1 + adj_value5*h_g3_1_1 + adj_value8*h_g3_2_1;
    const s_t h_grad3_6 = adj_value0*h_g3_0_2 + adj_value3*h_g3_1_2 + adj_value6*h_g3_2_2;
    const s_t h_grad3_7 = adj_value1*h_g3_0_2 + adj_value4*h_g3_1_2 + adj_value7*h_g3_2_2;
    const s_t h_grad3_8 = adj_value2*h_g3_0_2 + adj_value5*h_g3_1_2 + adj_value8*h_g3_2_2;
    const s_t h_mode3_t0 = s_t(2)*mu_w1;
    const s_t h_mode3_t1 = h_grad3_0*lmbda_w1 + h_grad3_4*lmbda_w1 + h_grad3_8*lmbda_w1;
    const s_t h_mode3_t2 = h_grad3_1*mu_w1 + h_grad3_3*mu_w1;
    const s_t h_mode3_t3 = h_grad3_2*mu_w1 + h_grad3_6*mu_w1;
    const s_t h_mode3_t4 = h_grad3_5*mu_w1 + h_grad3_7*mu_w1;
    const s_t h_flux3_0 = h_grad3_0*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_1 = h_mode3_t2;
    const s_t h_flux3_2 = h_mode3_t3;
    const s_t h_flux3_3 = h_mode3_t2;
    const s_t h_flux3_4 = h_grad3_4*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_5 = h_mode3_t4;
    const s_t h_flux3_6 = h_mode3_t3;
    const s_t h_flux3_7 = h_mode3_t4;
    const s_t h_flux3_8 = h_grad3_8*h_mode3_t0 + h_mode3_t1;
    const s_t rh_g0_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t rh_g0_1_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t rh_g0_2_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t rh_g0_0_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t rh_g0_1_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t rh_g0_2_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t rh_g0_0_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t rh_g0_1_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t rh_g0_2_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    const s_t rh_g1_0_0 = adj_value0*h_flux1_0 + adj_value1*h_flux1_1 + adj_value2*h_flux1_2;
    const s_t rh_g1_1_0 = adj_value3*h_flux1_0 + adj_value4*h_flux1_1 + adj_value5*h_flux1_2;
    const s_t rh_g1_2_0 = adj_value6*h_flux1_0 + adj_value7*h_flux1_1 + adj_value8*h_flux1_2;
    const s_t rh_g1_0_1 = adj_value0*h_flux1_3 + adj_value1*h_flux1_4 + adj_value2*h_flux1_5;
    const s_t rh_g1_1_1 = adj_value3*h_flux1_3 + adj_value4*h_flux1_4 + adj_value5*h_flux1_5;
    const s_t rh_g1_2_1 = adj_value6*h_flux1_3 + adj_value7*h_flux1_4 + adj_value8*h_flux1_5;
    const s_t rh_g1_0_2 = adj_value0*h_flux1_6 + adj_value1*h_flux1_7 + adj_value2*h_flux1_8;
    const s_t rh_g1_1_2 = adj_value3*h_flux1_6 + adj_value4*h_flux1_7 + adj_value5*h_flux1_8;
    const s_t rh_g1_2_2 = adj_value6*h_flux1_6 + adj_value7*h_flux1_7 + adj_value8*h_flux1_8;
    const s_t rh_g2_0_0 = adj_value0*h_flux2_0 + adj_value1*h_flux2_1 + adj_value2*h_flux2_2;
    const s_t rh_g2_1_0 = adj_value3*h_flux2_0 + adj_value4*h_flux2_1 + adj_value5*h_flux2_2;
    const s_t rh_g2_2_0 = adj_value6*h_flux2_0 + adj_value7*h_flux2_1 + adj_value8*h_flux2_2;
    const s_t rh_g2_0_1 = adj_value0*h_flux2_3 + adj_value1*h_flux2_4 + adj_value2*h_flux2_5;
    const s_t rh_g2_1_1 = adj_value3*h_flux2_3 + adj_value4*h_flux2_4 + adj_value5*h_flux2_5;
    const s_t rh_g2_2_1 = adj_value6*h_flux2_3 + adj_value7*h_flux2_4 + adj_value8*h_flux2_5;
    const s_t rh_g2_0_2 = adj_value0*h_flux2_6 + adj_value1*h_flux2_7 + adj_value2*h_flux2_8;
    const s_t rh_g2_1_2 = adj_value3*h_flux2_6 + adj_value4*h_flux2_7 + adj_value5*h_flux2_8;
    const s_t rh_g2_2_2 = adj_value6*h_flux2_6 + adj_value7*h_flux2_7 + adj_value8*h_flux2_8;
    const s_t rh_g3_0_0 = adj_value0*h_flux3_0 + adj_value1*h_flux3_1 + adj_value2*h_flux3_2;
    const s_t rh_g3_1_0 = adj_value3*h_flux3_0 + adj_value4*h_flux3_1 + adj_value5*h_flux3_2;
    const s_t rh_g3_2_0 = adj_value6*h_flux3_0 + adj_value7*h_flux3_1 + adj_value8*h_flux3_2;
    const s_t rh_g3_0_1 = adj_value0*h_flux3_3 + adj_value1*h_flux3_4 + adj_value2*h_flux3_5;
    const s_t rh_g3_1_1 = adj_value3*h_flux3_3 + adj_value4*h_flux3_4 + adj_value5*h_flux3_5;
    const s_t rh_g3_2_1 = adj_value6*h_flux3_3 + adj_value7*h_flux3_4 + adj_value8*h_flux3_5;
    const s_t rh_g3_0_2 = adj_value0*h_flux3_6 + adj_value1*h_flux3_7 + adj_value2*h_flux3_8;
    const s_t rh_g3_1_2 = adj_value3*h_flux3_6 + adj_value4*h_flux3_7 + adj_value5*h_flux3_8;
    const s_t rh_g3_2_2 = adj_value6*h_flux3_6 + adj_value7*h_flux3_7 + adj_value8*h_flux3_8;
    value[0 * value_stride + 0] += ((s_t(1) / s_t(2)))*ru_g0_0_0*u_g0_0_0 + ((s_t(1) / s_t(2)))*ru_g0_0_1*u_g0_0_1 + ((s_t(1) / s_t(2)))*ru_g0_0_2*u_g0_0_2 + ((s_t(1) / s_t(2)))*ru_g0_1_0*u_g0_1_0 + ((s_t(1) / s_t(2)))*ru_g0_1_1*u_g0_1_1 + ((s_t(1) / s_t(2)))*ru_g0_1_2*u_g0_1_2 + ((s_t(1) / s_t(2)))*ru_g0_2_0*u_g0_2_0 + ((s_t(1) / s_t(2)))*ru_g0_2_1*u_g0_2_1 + ((s_t(1) / s_t(2)))*ru_g0_2_2*u_g0_2_2 + ((s_t(1) / s_t(2)))*ru_g1_0_0*u_g1_0_0 + ((s_t(1) / s_t(2)))*ru_g1_0_1*u_g1_0_1 + ((s_t(1) / s_t(2)))*ru_g1_0_2*u_g1_0_2 + ((s_t(1) / s_t(2)))*ru_g1_1_0*u_g1_1_0 + ((s_t(1) / s_t(2)))*ru_g1_1_1*u_g1_1_1 + ((s_t(1) / s_t(2)))*ru_g1_1_2*u_g1_1_2 + ((s_t(1) / s_t(2)))*ru_g1_2_0*u_g1_2_0 + ((s_t(1) / s_t(2)))*ru_g1_2_1*u_g1_2_1 + ((s_t(1) / s_t(2)))*ru_g1_2_2*u_g1_2_2 + ((s_t(1) / s_t(2)))*ru_g2_0_0*u_g2_0_0 + ((s_t(1) / s_t(2)))*ru_g2_0_1*u_g2_0_1 + ((s_t(1) / s_t(2)))*ru_g2_0_2*u_g2_0_2 + ((s_t(1) / s_t(2)))*ru_g2_1_0*u_g2_1_0 + ((s_t(1) / s_t(2)))*ru_g2_1_1*u_g2_1_1 + ((s_t(1) / s_t(2)))*ru_g2_1_2*u_g2_1_2 + ((s_t(1) / s_t(2)))*ru_g2_2_0*u_g2_2_0 + ((s_t(1) / s_t(2)))*ru_g2_2_1*u_g2_2_1 + ((s_t(1) / s_t(2)))*ru_g2_2_2*u_g2_2_2 + ((s_t(1) / s_t(2)))*ru_g3_0_0*u_g3_0_0 + ((s_t(1) / s_t(2)))*ru_g3_0_1*u_g3_0_1 + ((s_t(1) / s_t(2)))*ru_g3_0_2*u_g3_0_2 + ((s_t(1) / s_t(2)))*ru_g3_1_0*u_g3_1_0 + ((s_t(1) / s_t(2)))*ru_g3_1_1*u_g3_1_1 + ((s_t(1) / s_t(2)))*ru_g3_1_2*u_g3_1_2 + ((s_t(1) / s_t(2)))*ru_g3_2_0*u_g3_2_0 + ((s_t(1) / s_t(2)))*ru_g3_2_1*u_g3_2_1 + ((s_t(1) / s_t(2)))*ru_g3_2_2*u_g3_2_2;
    value[1 * value_stride + 0] += h_g0_0_0*ru_g0_0_0 + h_g0_0_1*ru_g0_0_1 + h_g0_0_2*ru_g0_0_2 + h_g0_1_0*ru_g0_1_0 + h_g0_1_1*ru_g0_1_1 + h_g0_1_2*ru_g0_1_2 + h_g0_2_0*ru_g0_2_0 + h_g0_2_1*ru_g0_2_1 + h_g0_2_2*ru_g0_2_2 + h_g1_0_0*ru_g1_0_0 + h_g1_0_1*ru_g1_0_1 + h_g1_0_2*ru_g1_0_2 + h_g1_1_0*ru_g1_1_0 + h_g1_1_1*ru_g1_1_1 + h_g1_1_2*ru_g1_1_2 + h_g1_2_0*ru_g1_2_0 + h_g1_2_1*ru_g1_2_1 + h_g1_2_2*ru_g1_2_2 + h_g2_0_0*ru_g2_0_0 + h_g2_0_1*ru_g2_0_1 + h_g2_0_2*ru_g2_0_2 + h_g2_1_0*ru_g2_1_0 + h_g2_1_1*ru_g2_1_1 + h_g2_1_2*ru_g2_1_2 + h_g2_2_0*ru_g2_2_0 + h_g2_2_1*ru_g2_2_1 + h_g2_2_2*ru_g2_2_2 + h_g3_0_0*ru_g3_0_0 + h_g3_0_1*ru_g3_0_1 + h_g3_0_2*ru_g3_0_2 + h_g3_1_0*ru_g3_1_0 + h_g3_1_1*ru_g3_1_1 + h_g3_1_2*ru_g3_1_2 + h_g3_2_0*ru_g3_2_0 + h_g3_2_1*ru_g3_2_1 + h_g3_2_2*ru_g3_2_2;
    value[2 * value_stride + 0] += ((s_t(1) / s_t(2)))*h_g0_0_0*rh_g0_0_0 + ((s_t(1) / s_t(2)))*h_g0_0_1*rh_g0_0_1 + ((s_t(1) / s_t(2)))*h_g0_0_2*rh_g0_0_2 + ((s_t(1) / s_t(2)))*h_g0_1_0*rh_g0_1_0 + ((s_t(1) / s_t(2)))*h_g0_1_1*rh_g0_1_1 + ((s_t(1) / s_t(2)))*h_g0_1_2*rh_g0_1_2 + ((s_t(1) / s_t(2)))*h_g0_2_0*rh_g0_2_0 + ((s_t(1) / s_t(2)))*h_g0_2_1*rh_g0_2_1 + ((s_t(1) / s_t(2)))*h_g0_2_2*rh_g0_2_2 + ((s_t(1) / s_t(2)))*h_g1_0_0*rh_g1_0_0 + ((s_t(1) / s_t(2)))*h_g1_0_1*rh_g1_0_1 + ((s_t(1) / s_t(2)))*h_g1_0_2*rh_g1_0_2 + ((s_t(1) / s_t(2)))*h_g1_1_0*rh_g1_1_0 + ((s_t(1) / s_t(2)))*h_g1_1_1*rh_g1_1_1 + ((s_t(1) / s_t(2)))*h_g1_1_2*rh_g1_1_2 + ((s_t(1) / s_t(2)))*h_g1_2_0*rh_g1_2_0 + ((s_t(1) / s_t(2)))*h_g1_2_1*rh_g1_2_1 + ((s_t(1) / s_t(2)))*h_g1_2_2*rh_g1_2_2 + ((s_t(1) / s_t(2)))*h_g2_0_0*rh_g2_0_0 + ((s_t(1) / s_t(2)))*h_g2_0_1*rh_g2_0_1 + ((s_t(1) / s_t(2)))*h_g2_0_2*rh_g2_0_2 + ((s_t(1) / s_t(2)))*h_g2_1_0*rh_g2_1_0 + ((s_t(1) / s_t(2)))*h_g2_1_1*rh_g2_1_1 + ((s_t(1) / s_t(2)))*h_g2_1_2*rh_g2_1_2 + ((s_t(1) / s_t(2)))*h_g2_2_0*rh_g2_2_0 + ((s_t(1) / s_t(2)))*h_g2_2_1*rh_g2_2_1 + ((s_t(1) / s_t(2)))*h_g2_2_2*rh_g2_2_2 + ((s_t(1) / s_t(2)))*h_g3_0_0*rh_g3_0_0 + ((s_t(1) / s_t(2)))*h_g3_0_1*rh_g3_0_1 + ((s_t(1) / s_t(2)))*h_g3_0_2*rh_g3_0_2 + ((s_t(1) / s_t(2)))*h_g3_1_0*rh_g3_1_0 + ((s_t(1) / s_t(2)))*h_g3_1_1*rh_g3_1_1 + ((s_t(1) / s_t(2)))*h_g3_1_2*rh_g3_1_2 + ((s_t(1) / s_t(2)))*h_g3_2_0*rh_g3_2_0 + ((s_t(1) / s_t(2)))*h_g3_2_1*rh_g3_2_1 + ((s_t(1) / s_t(2)))*h_g3_2_2*rh_g3_2_2;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_gradient_block(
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
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t gu_ref0_values;
      s_t gu_ref1_values;
      s_t gu_ref2_values;
      s_t gu_ref3_values;
      s_t gu_ref4_values;
      s_t gu_ref5_values;
      s_t gu_ref6_values;
      s_t gu_ref7_values;
      s_t gu_ref8_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      s_t loperand3_values;
      s_t loperand4_values;
      s_t loperand5_values;
      s_t loperand6_values;
      s_t loperand7_values;
      s_t loperand8_values;
      {
        gu_ref0_values = s_t(0);
        gu_ref1_values = s_t(0);
        gu_ref2_values = s_t(0);
        gu_ref3_values = s_t(0);
        gu_ref4_values = s_t(0);
        gu_ref5_values = s_t(0);
        gu_ref6_values = s_t(0);
        gu_ref7_values = s_t(0);
        gu_ref8_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR u_shape0 = u_streams[3 * shape];
        const s_t *const RSTR u_shape1 = u_streams[3 * shape + 1];
        const s_t *const RSTR u_shape2 = u_streams[3 * shape + 2];
        {
          gu_ref0_values += u_shape0[0] * gref0;
          gu_ref1_values += u_shape0[0] * gref1;
          gu_ref2_values += u_shape0[0] * gref2;
          gu_ref3_values += u_shape1[0] * gref0;
          gu_ref4_values += u_shape1[0] * gref1;
          gu_ref5_values += u_shape1[0] * gref2;
          gu_ref6_values += u_shape2[0] * gref0;
          gu_ref7_values += u_shape2[0] * gref1;
          gu_ref8_values += u_shape2[0] * gref2;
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
      const s_t gu_ref3 = gu_ref3_values;
      const s_t gu_ref4 = gu_ref4_values;
      const s_t gu_ref5 = gu_ref5_values;
      const s_t gu_ref6 = gu_ref6_values;
      const s_t gu_ref7 = gu_ref7_values;
      const s_t gu_ref8 = gu_ref8_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
    const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
    const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
    const s_t gu3 = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
    const s_t gu4 = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
    const s_t gu5 = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
    const s_t gu6 = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
    const s_t gu7 = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
    const s_t gu8 = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*gu0;
    const s_t weak_mat_tmp1 = s_t(2)*gu4;
    const s_t weak_mat_tmp2 = s_t(2)*gu8;
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(gu1 + gu3);
    const s_t weak_mat_tmp5 = mu*(gu2 + gu6);
    const s_t weak_mat_tmp6 = mu*(gu5 + gu7);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1_values = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2_values = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3_values = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4_values = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5_values = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6_values = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7_values = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8_values = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[3 * shape];
        s_t *const RSTR out_shape1 = out_streams[3 * shape + 1];
        s_t *const RSTR out_shape2 = out_streams[3 * shape + 2];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1 + loperand2_values * tref2;
          out_shape1[0] += loperand3_values * tref0 + loperand4_values * tref1 + loperand5_values * tref2;
          out_shape2[0] += loperand6_values * tref0 + loperand7_values * tref1 + loperand8_values * tref2;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_gradient_block(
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
      const s_t gu_ref0 = -(u_streams[0][0]) + u_streams[3][0];
      const s_t gu_ref1 = -(u_streams[0][0]) + u_streams[6][0];
      const s_t gu_ref2 = -(u_streams[0][0]) + u_streams[9][0];
      const s_t gu_ref3 = -(u_streams[1][0]) + u_streams[4][0];
      const s_t gu_ref4 = -(u_streams[1][0]) + u_streams[7][0];
      const s_t gu_ref5 = -(u_streams[1][0]) + u_streams[10][0];
      const s_t gu_ref6 = -(u_streams[2][0]) + u_streams[5][0];
      const s_t gu_ref7 = -(u_streams[2][0]) + u_streams[8][0];
      const s_t gu_ref8 = -(u_streams[2][0]) + u_streams[11][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t gu0 = (gu_ref0 * adj_value0 + gu_ref1 * adj_value3 + gu_ref2 * adj_value6) * idet;
      const s_t gu1 = (gu_ref0 * adj_value1 + gu_ref1 * adj_value4 + gu_ref2 * adj_value7) * idet;
      const s_t gu2 = (gu_ref0 * adj_value2 + gu_ref1 * adj_value5 + gu_ref2 * adj_value8) * idet;
      const s_t gu3 = (gu_ref3 * adj_value0 + gu_ref4 * adj_value3 + gu_ref5 * adj_value6) * idet;
      const s_t gu4 = (gu_ref3 * adj_value1 + gu_ref4 * adj_value4 + gu_ref5 * adj_value7) * idet;
      const s_t gu5 = (gu_ref3 * adj_value2 + gu_ref4 * adj_value5 + gu_ref5 * adj_value8) * idet;
      const s_t gu6 = (gu_ref6 * adj_value0 + gu_ref7 * adj_value3 + gu_ref8 * adj_value6) * idet;
      const s_t gu7 = (gu_ref6 * adj_value1 + gu_ref7 * adj_value4 + gu_ref8 * adj_value7) * idet;
      const s_t gu8 = (gu_ref6 * adj_value2 + gu_ref7 * adj_value5 + gu_ref8 * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*gu0;
    const s_t weak_mat_tmp1 = s_t(2)*gu4;
    const s_t weak_mat_tmp2 = s_t(2)*gu8;
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(gu1 + gu3);
    const s_t weak_mat_tmp5 = mu*(gu2 + gu6);
    const s_t weak_mat_tmp6 = mu*(gu5 + gu7);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    const s_t loperand1 = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    const s_t loperand2 = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    const s_t loperand3 = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
    const s_t loperand4 = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
    const s_t loperand5 = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
    const s_t loperand6 = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
    const s_t loperand7 = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
    const s_t loperand8 = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
      out_streams[0][0] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][0] += -(loperand3) - loperand4 - loperand5;
      out_streams[2][0] += -(loperand6) - loperand7 - loperand8;
      out_streams[3][0] += loperand0;
      out_streams[4][0] += loperand3;
      out_streams[5][0] += loperand6;
      out_streams[6][0] += loperand1;
      out_streams[7][0] += loperand4;
      out_streams[8][0] += loperand7;
      out_streams[9][0] += loperand2;
      out_streams[10][0] += loperand5;
      out_streams[11][0] += loperand8;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_affine_gradient_block(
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
  static_assert(NS == 4, "NS does not match the element");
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
    const s_t weight1 = ((s_t(1) / s_t(6)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t u_g_0_0 = -u_streams[0][0] + u_streams[3][0];
    const s_t u_g_1_0 = -u_streams[0][0] + u_streams[6][0];
    const s_t u_g_2_0 = -u_streams[0][0] + u_streams[9][0];
    const s_t u_g_0_1 = -u_streams[1][0] + u_streams[4][0];
    const s_t u_g_1_1 = -u_streams[1][0] + u_streams[7][0];
    const s_t u_g_2_1 = u_streams[10][0] - u_streams[1][0];
    const s_t u_g_0_2 = -u_streams[2][0] + u_streams[5][0];
    const s_t u_g_1_2 = -u_streams[2][0] + u_streams[8][0];
    const s_t u_g_2_2 = u_streams[11][0] - u_streams[2][0];
    const s_t u_grad0_0 = adj_value0*u_g_0_0 + adj_value3*u_g_1_0 + adj_value6*u_g_2_0;
    const s_t u_grad0_1 = adj_value1*u_g_0_0 + adj_value4*u_g_1_0 + adj_value7*u_g_2_0;
    const s_t u_grad0_2 = adj_value2*u_g_0_0 + adj_value5*u_g_1_0 + adj_value8*u_g_2_0;
    const s_t u_grad0_3 = adj_value0*u_g_0_1 + adj_value3*u_g_1_1 + adj_value6*u_g_2_1;
    const s_t u_grad0_4 = adj_value1*u_g_0_1 + adj_value4*u_g_1_1 + adj_value7*u_g_2_1;
    const s_t u_grad0_5 = adj_value2*u_g_0_1 + adj_value5*u_g_1_1 + adj_value8*u_g_2_1;
    const s_t u_grad0_6 = adj_value0*u_g_0_2 + adj_value3*u_g_1_2 + adj_value6*u_g_2_2;
    const s_t u_grad0_7 = adj_value1*u_g_0_2 + adj_value4*u_g_1_2 + adj_value7*u_g_2_2;
    const s_t u_grad0_8 = adj_value2*u_g_0_2 + adj_value5*u_g_1_2 + adj_value8*u_g_2_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w1;
    const s_t u_mode0_t1 = lmbda_w1*u_grad0_0 + lmbda_w1*u_grad0_4 + lmbda_w1*u_grad0_8;
    const s_t u_mode0_t2 = mu_w1*u_grad0_1 + mu_w1*u_grad0_3;
    const s_t u_mode0_t3 = mu_w1*u_grad0_2 + mu_w1*u_grad0_6;
    const s_t u_mode0_t4 = mu_w1*u_grad0_5 + mu_w1*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t r_g_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t r_g_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t r_g_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t r_g_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t r_g_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t r_g_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t r_g_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t r_g_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t r_g_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][0] += -r_g_0_1 - r_g_1_1 - r_g_2_1;
    out_streams[2][0] += -r_g_0_2 - r_g_1_2 - r_g_2_2;
    out_streams[3][0] += r_g_0_0;
    out_streams[4][0] += r_g_0_1;
    out_streams[5][0] += r_g_0_2;
    out_streams[6][0] += r_g_1_0;
    out_streams[7][0] += r_g_1_1;
    out_streams[8][0] += r_g_1_2;
    out_streams[9][0] += r_g_2_0;
    out_streams[10][0] += r_g_2_1;
    out_streams[11][0] += r_g_2_2;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet10_affine_gradient_block(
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
  static_assert(NS == 10, "NS does not match the element");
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
    const s_t weight1 = ((s_t(1) / s_t(30)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight5 = s_t(5)*weight1;
    const s_t lmbda_w5 = lmbda*weight5;
    const s_t mu_w5 = mu*weight5;
    const s_t u_e0_0_0 = -u_streams[0][0] + u_streams[12][0];
    const s_t u_e1_0_0 = -u_streams[12][0] + u_streams[3][0];
    const s_t u_e2_0_0 = u_streams[15][0] - u_streams[18][0];
    const s_t u_e3_0_0 = -u_streams[21][0] + u_streams[24][0];
    const s_t u_near_0_0 = u_e0_0_0 + u_e1_0_0;
    const s_t u_far_0_0 = u_e2_0_0 + u_e3_0_0;
    const s_t u_across_0_0 = u_e0_0_0 - u_e1_0_0;
    const s_t u_along_0_0 = u_e2_0_0 - u_e3_0_0;
    const s_t u_g0_0_0 = u_far_0_0;
    const s_t u_g1_0_0 = -u_far_0_0 + u_near_0_0;
    const s_t u_g2_0_0 = u_across_0_0 + u_along_0_0;
    const s_t u_g3_0_0 = u_across_0_0 - u_along_0_0;
    const s_t u_e0_1_0 = -u_streams[0][0] + u_streams[18][0];
    const s_t u_e1_1_0 = -u_streams[18][0] + u_streams[6][0];
    const s_t u_e2_1_0 = -u_streams[12][0] + u_streams[15][0];
    const s_t u_e3_1_0 = -u_streams[21][0] + u_streams[27][0];
    const s_t u_near_1_0 = u_e0_1_0 + u_e1_1_0;
    const s_t u_far_1_0 = u_e2_1_0 + u_e3_1_0;
    const s_t u_across_1_0 = u_e0_1_0 - u_e1_1_0;
    const s_t u_along_1_0 = u_e2_1_0 - u_e3_1_0;
    const s_t u_g0_1_0 = u_far_1_0;
    const s_t u_g2_1_0 = -u_far_1_0 + u_near_1_0;
    const s_t u_g1_1_0 = u_across_1_0 + u_along_1_0;
    const s_t u_g3_1_0 = u_across_1_0 - u_along_1_0;
    const s_t u_e0_2_0 = -u_streams[0][0] + u_streams[21][0];
    const s_t u_e1_2_0 = -u_streams[21][0] + u_streams[9][0];
    const s_t u_e2_2_0 = -u_streams[12][0] + u_streams[24][0];
    const s_t u_e3_2_0 = -u_streams[18][0] + u_streams[27][0];
    const s_t u_near_2_0 = u_e0_2_0 + u_e1_2_0;
    const s_t u_far_2_0 = u_e2_2_0 + u_e3_2_0;
    const s_t u_across_2_0 = u_e0_2_0 - u_e1_2_0;
    const s_t u_along_2_0 = u_e2_2_0 - u_e3_2_0;
    const s_t u_g0_2_0 = u_far_2_0;
    const s_t u_g3_2_0 = -u_far_2_0 + u_near_2_0;
    const s_t u_g1_2_0 = u_across_2_0 + u_along_2_0;
    const s_t u_g2_2_0 = u_across_2_0 - u_along_2_0;
    const s_t u_e0_0_1 = u_streams[13][0] - u_streams[1][0];
    const s_t u_e1_0_1 = -u_streams[13][0] + u_streams[4][0];
    const s_t u_e2_0_1 = u_streams[16][0] - u_streams[19][0];
    const s_t u_e3_0_1 = -u_streams[22][0] + u_streams[25][0];
    const s_t u_near_0_1 = u_e0_0_1 + u_e1_0_1;
    const s_t u_far_0_1 = u_e2_0_1 + u_e3_0_1;
    const s_t u_across_0_1 = u_e0_0_1 - u_e1_0_1;
    const s_t u_along_0_1 = u_e2_0_1 - u_e3_0_1;
    const s_t u_g0_0_1 = u_far_0_1;
    const s_t u_g1_0_1 = -u_far_0_1 + u_near_0_1;
    const s_t u_g2_0_1 = u_across_0_1 + u_along_0_1;
    const s_t u_g3_0_1 = u_across_0_1 - u_along_0_1;
    const s_t u_e0_1_1 = u_streams[19][0] - u_streams[1][0];
    const s_t u_e1_1_1 = -u_streams[19][0] + u_streams[7][0];
    const s_t u_e2_1_1 = -u_streams[13][0] + u_streams[16][0];
    const s_t u_e3_1_1 = -u_streams[22][0] + u_streams[28][0];
    const s_t u_near_1_1 = u_e0_1_1 + u_e1_1_1;
    const s_t u_far_1_1 = u_e2_1_1 + u_e3_1_1;
    const s_t u_across_1_1 = u_e0_1_1 - u_e1_1_1;
    const s_t u_along_1_1 = u_e2_1_1 - u_e3_1_1;
    const s_t u_g0_1_1 = u_far_1_1;
    const s_t u_g2_1_1 = -u_far_1_1 + u_near_1_1;
    const s_t u_g1_1_1 = u_across_1_1 + u_along_1_1;
    const s_t u_g3_1_1 = u_across_1_1 - u_along_1_1;
    const s_t u_e0_2_1 = -u_streams[1][0] + u_streams[22][0];
    const s_t u_e1_2_1 = u_streams[10][0] - u_streams[22][0];
    const s_t u_e2_2_1 = -u_streams[13][0] + u_streams[25][0];
    const s_t u_e3_2_1 = -u_streams[19][0] + u_streams[28][0];
    const s_t u_near_2_1 = u_e0_2_1 + u_e1_2_1;
    const s_t u_far_2_1 = u_e2_2_1 + u_e3_2_1;
    const s_t u_across_2_1 = u_e0_2_1 - u_e1_2_1;
    const s_t u_along_2_1 = u_e2_2_1 - u_e3_2_1;
    const s_t u_g0_2_1 = u_far_2_1;
    const s_t u_g3_2_1 = -u_far_2_1 + u_near_2_1;
    const s_t u_g1_2_1 = u_across_2_1 + u_along_2_1;
    const s_t u_g2_2_1 = u_across_2_1 - u_along_2_1;
    const s_t u_e0_0_2 = u_streams[14][0] - u_streams[2][0];
    const s_t u_e1_0_2 = -u_streams[14][0] + u_streams[5][0];
    const s_t u_e2_0_2 = u_streams[17][0] - u_streams[20][0];
    const s_t u_e3_0_2 = -u_streams[23][0] + u_streams[26][0];
    const s_t u_near_0_2 = u_e0_0_2 + u_e1_0_2;
    const s_t u_far_0_2 = u_e2_0_2 + u_e3_0_2;
    const s_t u_across_0_2 = u_e0_0_2 - u_e1_0_2;
    const s_t u_along_0_2 = u_e2_0_2 - u_e3_0_2;
    const s_t u_g0_0_2 = u_far_0_2;
    const s_t u_g1_0_2 = -u_far_0_2 + u_near_0_2;
    const s_t u_g2_0_2 = u_across_0_2 + u_along_0_2;
    const s_t u_g3_0_2 = u_across_0_2 - u_along_0_2;
    const s_t u_e0_1_2 = u_streams[20][0] - u_streams[2][0];
    const s_t u_e1_1_2 = -u_streams[20][0] + u_streams[8][0];
    const s_t u_e2_1_2 = -u_streams[14][0] + u_streams[17][0];
    const s_t u_e3_1_2 = -u_streams[23][0] + u_streams[29][0];
    const s_t u_near_1_2 = u_e0_1_2 + u_e1_1_2;
    const s_t u_far_1_2 = u_e2_1_2 + u_e3_1_2;
    const s_t u_across_1_2 = u_e0_1_2 - u_e1_1_2;
    const s_t u_along_1_2 = u_e2_1_2 - u_e3_1_2;
    const s_t u_g0_1_2 = u_far_1_2;
    const s_t u_g2_1_2 = -u_far_1_2 + u_near_1_2;
    const s_t u_g1_1_2 = u_across_1_2 + u_along_1_2;
    const s_t u_g3_1_2 = u_across_1_2 - u_along_1_2;
    const s_t u_e0_2_2 = u_streams[23][0] - u_streams[2][0];
    const s_t u_e1_2_2 = u_streams[11][0] - u_streams[23][0];
    const s_t u_e2_2_2 = -u_streams[14][0] + u_streams[26][0];
    const s_t u_e3_2_2 = -u_streams[20][0] + u_streams[29][0];
    const s_t u_near_2_2 = u_e0_2_2 + u_e1_2_2;
    const s_t u_far_2_2 = u_e2_2_2 + u_e3_2_2;
    const s_t u_across_2_2 = u_e0_2_2 - u_e1_2_2;
    const s_t u_along_2_2 = u_e2_2_2 - u_e3_2_2;
    const s_t u_g0_2_2 = u_far_2_2;
    const s_t u_g3_2_2 = -u_far_2_2 + u_near_2_2;
    const s_t u_g1_2_2 = u_across_2_2 + u_along_2_2;
    const s_t u_g2_2_2 = u_across_2_2 - u_along_2_2;
    const s_t u_grad0_0 = adj_value0*u_g0_0_0 + adj_value3*u_g0_1_0 + adj_value6*u_g0_2_0;
    const s_t u_grad0_1 = adj_value1*u_g0_0_0 + adj_value4*u_g0_1_0 + adj_value7*u_g0_2_0;
    const s_t u_grad0_2 = adj_value2*u_g0_0_0 + adj_value5*u_g0_1_0 + adj_value8*u_g0_2_0;
    const s_t u_grad0_3 = adj_value0*u_g0_0_1 + adj_value3*u_g0_1_1 + adj_value6*u_g0_2_1;
    const s_t u_grad0_4 = adj_value1*u_g0_0_1 + adj_value4*u_g0_1_1 + adj_value7*u_g0_2_1;
    const s_t u_grad0_5 = adj_value2*u_g0_0_1 + adj_value5*u_g0_1_1 + adj_value8*u_g0_2_1;
    const s_t u_grad0_6 = adj_value0*u_g0_0_2 + adj_value3*u_g0_1_2 + adj_value6*u_g0_2_2;
    const s_t u_grad0_7 = adj_value1*u_g0_0_2 + adj_value4*u_g0_1_2 + adj_value7*u_g0_2_2;
    const s_t u_grad0_8 = adj_value2*u_g0_0_2 + adj_value5*u_g0_1_2 + adj_value8*u_g0_2_2;
    const s_t u_mode0_t0 = s_t(2)*mu_w5;
    const s_t u_mode0_t1 = lmbda_w5*u_grad0_0 + lmbda_w5*u_grad0_4 + lmbda_w5*u_grad0_8;
    const s_t u_mode0_t2 = mu_w5*u_grad0_1 + mu_w5*u_grad0_3;
    const s_t u_mode0_t3 = mu_w5*u_grad0_2 + mu_w5*u_grad0_6;
    const s_t u_mode0_t4 = mu_w5*u_grad0_5 + mu_w5*u_grad0_7;
    const s_t u_flux0_0 = u_grad0_0*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_1 = u_mode0_t2;
    const s_t u_flux0_2 = u_mode0_t3;
    const s_t u_flux0_3 = u_mode0_t2;
    const s_t u_flux0_4 = u_grad0_4*u_mode0_t0 + u_mode0_t1;
    const s_t u_flux0_5 = u_mode0_t4;
    const s_t u_flux0_6 = u_mode0_t3;
    const s_t u_flux0_7 = u_mode0_t4;
    const s_t u_flux0_8 = u_grad0_8*u_mode0_t0 + u_mode0_t1;
    const s_t u_grad1_0 = adj_value0*u_g1_0_0 + adj_value3*u_g1_1_0 + adj_value6*u_g1_2_0;
    const s_t u_grad1_1 = adj_value1*u_g1_0_0 + adj_value4*u_g1_1_0 + adj_value7*u_g1_2_0;
    const s_t u_grad1_2 = adj_value2*u_g1_0_0 + adj_value5*u_g1_1_0 + adj_value8*u_g1_2_0;
    const s_t u_grad1_3 = adj_value0*u_g1_0_1 + adj_value3*u_g1_1_1 + adj_value6*u_g1_2_1;
    const s_t u_grad1_4 = adj_value1*u_g1_0_1 + adj_value4*u_g1_1_1 + adj_value7*u_g1_2_1;
    const s_t u_grad1_5 = adj_value2*u_g1_0_1 + adj_value5*u_g1_1_1 + adj_value8*u_g1_2_1;
    const s_t u_grad1_6 = adj_value0*u_g1_0_2 + adj_value3*u_g1_1_2 + adj_value6*u_g1_2_2;
    const s_t u_grad1_7 = adj_value1*u_g1_0_2 + adj_value4*u_g1_1_2 + adj_value7*u_g1_2_2;
    const s_t u_grad1_8 = adj_value2*u_g1_0_2 + adj_value5*u_g1_1_2 + adj_value8*u_g1_2_2;
    const s_t u_mode1_t0 = s_t(2)*mu_w1;
    const s_t u_mode1_t1 = lmbda_w1*u_grad1_0 + lmbda_w1*u_grad1_4 + lmbda_w1*u_grad1_8;
    const s_t u_mode1_t2 = mu_w1*u_grad1_1 + mu_w1*u_grad1_3;
    const s_t u_mode1_t3 = mu_w1*u_grad1_2 + mu_w1*u_grad1_6;
    const s_t u_mode1_t4 = mu_w1*u_grad1_5 + mu_w1*u_grad1_7;
    const s_t u_flux1_0 = u_grad1_0*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_1 = u_mode1_t2;
    const s_t u_flux1_2 = u_mode1_t3;
    const s_t u_flux1_3 = u_mode1_t2;
    const s_t u_flux1_4 = u_grad1_4*u_mode1_t0 + u_mode1_t1;
    const s_t u_flux1_5 = u_mode1_t4;
    const s_t u_flux1_6 = u_mode1_t3;
    const s_t u_flux1_7 = u_mode1_t4;
    const s_t u_flux1_8 = u_grad1_8*u_mode1_t0 + u_mode1_t1;
    const s_t u_grad2_0 = adj_value0*u_g2_0_0 + adj_value3*u_g2_1_0 + adj_value6*u_g2_2_0;
    const s_t u_grad2_1 = adj_value1*u_g2_0_0 + adj_value4*u_g2_1_0 + adj_value7*u_g2_2_0;
    const s_t u_grad2_2 = adj_value2*u_g2_0_0 + adj_value5*u_g2_1_0 + adj_value8*u_g2_2_0;
    const s_t u_grad2_3 = adj_value0*u_g2_0_1 + adj_value3*u_g2_1_1 + adj_value6*u_g2_2_1;
    const s_t u_grad2_4 = adj_value1*u_g2_0_1 + adj_value4*u_g2_1_1 + adj_value7*u_g2_2_1;
    const s_t u_grad2_5 = adj_value2*u_g2_0_1 + adj_value5*u_g2_1_1 + adj_value8*u_g2_2_1;
    const s_t u_grad2_6 = adj_value0*u_g2_0_2 + adj_value3*u_g2_1_2 + adj_value6*u_g2_2_2;
    const s_t u_grad2_7 = adj_value1*u_g2_0_2 + adj_value4*u_g2_1_2 + adj_value7*u_g2_2_2;
    const s_t u_grad2_8 = adj_value2*u_g2_0_2 + adj_value5*u_g2_1_2 + adj_value8*u_g2_2_2;
    const s_t u_mode2_t0 = s_t(2)*mu_w1;
    const s_t u_mode2_t1 = lmbda_w1*u_grad2_0 + lmbda_w1*u_grad2_4 + lmbda_w1*u_grad2_8;
    const s_t u_mode2_t2 = mu_w1*u_grad2_1 + mu_w1*u_grad2_3;
    const s_t u_mode2_t3 = mu_w1*u_grad2_2 + mu_w1*u_grad2_6;
    const s_t u_mode2_t4 = mu_w1*u_grad2_5 + mu_w1*u_grad2_7;
    const s_t u_flux2_0 = u_grad2_0*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_1 = u_mode2_t2;
    const s_t u_flux2_2 = u_mode2_t3;
    const s_t u_flux2_3 = u_mode2_t2;
    const s_t u_flux2_4 = u_grad2_4*u_mode2_t0 + u_mode2_t1;
    const s_t u_flux2_5 = u_mode2_t4;
    const s_t u_flux2_6 = u_mode2_t3;
    const s_t u_flux2_7 = u_mode2_t4;
    const s_t u_flux2_8 = u_grad2_8*u_mode2_t0 + u_mode2_t1;
    const s_t u_grad3_0 = adj_value0*u_g3_0_0 + adj_value3*u_g3_1_0 + adj_value6*u_g3_2_0;
    const s_t u_grad3_1 = adj_value1*u_g3_0_0 + adj_value4*u_g3_1_0 + adj_value7*u_g3_2_0;
    const s_t u_grad3_2 = adj_value2*u_g3_0_0 + adj_value5*u_g3_1_0 + adj_value8*u_g3_2_0;
    const s_t u_grad3_3 = adj_value0*u_g3_0_1 + adj_value3*u_g3_1_1 + adj_value6*u_g3_2_1;
    const s_t u_grad3_4 = adj_value1*u_g3_0_1 + adj_value4*u_g3_1_1 + adj_value7*u_g3_2_1;
    const s_t u_grad3_5 = adj_value2*u_g3_0_1 + adj_value5*u_g3_1_1 + adj_value8*u_g3_2_1;
    const s_t u_grad3_6 = adj_value0*u_g3_0_2 + adj_value3*u_g3_1_2 + adj_value6*u_g3_2_2;
    const s_t u_grad3_7 = adj_value1*u_g3_0_2 + adj_value4*u_g3_1_2 + adj_value7*u_g3_2_2;
    const s_t u_grad3_8 = adj_value2*u_g3_0_2 + adj_value5*u_g3_1_2 + adj_value8*u_g3_2_2;
    const s_t u_mode3_t0 = s_t(2)*mu_w1;
    const s_t u_mode3_t1 = lmbda_w1*u_grad3_0 + lmbda_w1*u_grad3_4 + lmbda_w1*u_grad3_8;
    const s_t u_mode3_t2 = mu_w1*u_grad3_1 + mu_w1*u_grad3_3;
    const s_t u_mode3_t3 = mu_w1*u_grad3_2 + mu_w1*u_grad3_6;
    const s_t u_mode3_t4 = mu_w1*u_grad3_5 + mu_w1*u_grad3_7;
    const s_t u_flux3_0 = u_grad3_0*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_1 = u_mode3_t2;
    const s_t u_flux3_2 = u_mode3_t3;
    const s_t u_flux3_3 = u_mode3_t2;
    const s_t u_flux3_4 = u_grad3_4*u_mode3_t0 + u_mode3_t1;
    const s_t u_flux3_5 = u_mode3_t4;
    const s_t u_flux3_6 = u_mode3_t3;
    const s_t u_flux3_7 = u_mode3_t4;
    const s_t u_flux3_8 = u_grad3_8*u_mode3_t0 + u_mode3_t1;
    const s_t r_g0_0_0 = adj_value0*u_flux0_0 + adj_value1*u_flux0_1 + adj_value2*u_flux0_2;
    const s_t r_g0_1_0 = adj_value3*u_flux0_0 + adj_value4*u_flux0_1 + adj_value5*u_flux0_2;
    const s_t r_g0_2_0 = adj_value6*u_flux0_0 + adj_value7*u_flux0_1 + adj_value8*u_flux0_2;
    const s_t r_g0_0_1 = adj_value0*u_flux0_3 + adj_value1*u_flux0_4 + adj_value2*u_flux0_5;
    const s_t r_g0_1_1 = adj_value3*u_flux0_3 + adj_value4*u_flux0_4 + adj_value5*u_flux0_5;
    const s_t r_g0_2_1 = adj_value6*u_flux0_3 + adj_value7*u_flux0_4 + adj_value8*u_flux0_5;
    const s_t r_g0_0_2 = adj_value0*u_flux0_6 + adj_value1*u_flux0_7 + adj_value2*u_flux0_8;
    const s_t r_g0_1_2 = adj_value3*u_flux0_6 + adj_value4*u_flux0_7 + adj_value5*u_flux0_8;
    const s_t r_g0_2_2 = adj_value6*u_flux0_6 + adj_value7*u_flux0_7 + adj_value8*u_flux0_8;
    const s_t r_g1_0_0 = adj_value0*u_flux1_0 + adj_value1*u_flux1_1 + adj_value2*u_flux1_2;
    const s_t r_g1_1_0 = adj_value3*u_flux1_0 + adj_value4*u_flux1_1 + adj_value5*u_flux1_2;
    const s_t r_g1_2_0 = adj_value6*u_flux1_0 + adj_value7*u_flux1_1 + adj_value8*u_flux1_2;
    const s_t r_g1_0_1 = adj_value0*u_flux1_3 + adj_value1*u_flux1_4 + adj_value2*u_flux1_5;
    const s_t r_g1_1_1 = adj_value3*u_flux1_3 + adj_value4*u_flux1_4 + adj_value5*u_flux1_5;
    const s_t r_g1_2_1 = adj_value6*u_flux1_3 + adj_value7*u_flux1_4 + adj_value8*u_flux1_5;
    const s_t r_g1_0_2 = adj_value0*u_flux1_6 + adj_value1*u_flux1_7 + adj_value2*u_flux1_8;
    const s_t r_g1_1_2 = adj_value3*u_flux1_6 + adj_value4*u_flux1_7 + adj_value5*u_flux1_8;
    const s_t r_g1_2_2 = adj_value6*u_flux1_6 + adj_value7*u_flux1_7 + adj_value8*u_flux1_8;
    const s_t r_g2_0_0 = adj_value0*u_flux2_0 + adj_value1*u_flux2_1 + adj_value2*u_flux2_2;
    const s_t r_g2_1_0 = adj_value3*u_flux2_0 + adj_value4*u_flux2_1 + adj_value5*u_flux2_2;
    const s_t r_g2_2_0 = adj_value6*u_flux2_0 + adj_value7*u_flux2_1 + adj_value8*u_flux2_2;
    const s_t r_g2_0_1 = adj_value0*u_flux2_3 + adj_value1*u_flux2_4 + adj_value2*u_flux2_5;
    const s_t r_g2_1_1 = adj_value3*u_flux2_3 + adj_value4*u_flux2_4 + adj_value5*u_flux2_5;
    const s_t r_g2_2_1 = adj_value6*u_flux2_3 + adj_value7*u_flux2_4 + adj_value8*u_flux2_5;
    const s_t r_g2_0_2 = adj_value0*u_flux2_6 + adj_value1*u_flux2_7 + adj_value2*u_flux2_8;
    const s_t r_g2_1_2 = adj_value3*u_flux2_6 + adj_value4*u_flux2_7 + adj_value5*u_flux2_8;
    const s_t r_g2_2_2 = adj_value6*u_flux2_6 + adj_value7*u_flux2_7 + adj_value8*u_flux2_8;
    const s_t r_g3_0_0 = adj_value0*u_flux3_0 + adj_value1*u_flux3_1 + adj_value2*u_flux3_2;
    const s_t r_g3_1_0 = adj_value3*u_flux3_0 + adj_value4*u_flux3_1 + adj_value5*u_flux3_2;
    const s_t r_g3_2_0 = adj_value6*u_flux3_0 + adj_value7*u_flux3_1 + adj_value8*u_flux3_2;
    const s_t r_g3_0_1 = adj_value0*u_flux3_3 + adj_value1*u_flux3_4 + adj_value2*u_flux3_5;
    const s_t r_g3_1_1 = adj_value3*u_flux3_3 + adj_value4*u_flux3_4 + adj_value5*u_flux3_5;
    const s_t r_g3_2_1 = adj_value6*u_flux3_3 + adj_value7*u_flux3_4 + adj_value8*u_flux3_5;
    const s_t r_g3_0_2 = adj_value0*u_flux3_6 + adj_value1*u_flux3_7 + adj_value2*u_flux3_8;
    const s_t r_g3_1_2 = adj_value3*u_flux3_6 + adj_value4*u_flux3_7 + adj_value5*u_flux3_8;
    const s_t r_g3_2_2 = adj_value6*u_flux3_6 + adj_value7*u_flux3_7 + adj_value8*u_flux3_8;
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
    const s_t r_along_2_1 = r_g1_2_1 - r_g2_2_1;
    const s_t r_across_2_1 = r_g1_2_1 + r_g2_2_1;
    const s_t r_far_2_1 = r_g0_2_1 - r_g3_2_1;
    const s_t r_near_2_1 = r_g3_2_1;
    const s_t r_e3_2_1 = -r_along_2_1 + r_far_2_1;
    const s_t r_e2_2_1 = r_along_2_1 + r_far_2_1;
    const s_t r_e1_2_1 = -r_across_2_1 + r_near_2_1;
    const s_t r_e0_2_1 = r_across_2_1 + r_near_2_1;
    const s_t r_along_1_1 = r_g1_1_1 - r_g3_1_1;
    const s_t r_across_1_1 = r_g1_1_1 + r_g3_1_1;
    const s_t r_far_1_1 = r_g0_1_1 - r_g2_1_1;
    const s_t r_near_1_1 = r_g2_1_1;
    const s_t r_e3_1_1 = -r_along_1_1 + r_far_1_1;
    const s_t r_e2_1_1 = r_along_1_1 + r_far_1_1;
    const s_t r_e1_1_1 = -r_across_1_1 + r_near_1_1;
    const s_t r_e0_1_1 = r_across_1_1 + r_near_1_1;
    const s_t r_along_0_1 = r_g2_0_1 - r_g3_0_1;
    const s_t r_across_0_1 = r_g2_0_1 + r_g3_0_1;
    const s_t r_far_0_1 = r_g0_0_1 - r_g1_0_1;
    const s_t r_near_0_1 = r_g1_0_1;
    const s_t r_e3_0_1 = -r_along_0_1 + r_far_0_1;
    const s_t r_e2_0_1 = r_along_0_1 + r_far_0_1;
    const s_t r_e1_0_1 = -r_across_0_1 + r_near_0_1;
    const s_t r_e0_0_1 = r_across_0_1 + r_near_0_1;
    const s_t r_along_2_2 = r_g1_2_2 - r_g2_2_2;
    const s_t r_across_2_2 = r_g1_2_2 + r_g2_2_2;
    const s_t r_far_2_2 = r_g0_2_2 - r_g3_2_2;
    const s_t r_near_2_2 = r_g3_2_2;
    const s_t r_e3_2_2 = -r_along_2_2 + r_far_2_2;
    const s_t r_e2_2_2 = r_along_2_2 + r_far_2_2;
    const s_t r_e1_2_2 = -r_across_2_2 + r_near_2_2;
    const s_t r_e0_2_2 = r_across_2_2 + r_near_2_2;
    const s_t r_along_1_2 = r_g1_1_2 - r_g3_1_2;
    const s_t r_across_1_2 = r_g1_1_2 + r_g3_1_2;
    const s_t r_far_1_2 = r_g0_1_2 - r_g2_1_2;
    const s_t r_near_1_2 = r_g2_1_2;
    const s_t r_e3_1_2 = -r_along_1_2 + r_far_1_2;
    const s_t r_e2_1_2 = r_along_1_2 + r_far_1_2;
    const s_t r_e1_1_2 = -r_across_1_2 + r_near_1_2;
    const s_t r_e0_1_2 = r_across_1_2 + r_near_1_2;
    const s_t r_along_0_2 = r_g2_0_2 - r_g3_0_2;
    const s_t r_across_0_2 = r_g2_0_2 + r_g3_0_2;
    const s_t r_far_0_2 = r_g0_0_2 - r_g1_0_2;
    const s_t r_near_0_2 = r_g1_0_2;
    const s_t r_e3_0_2 = -r_along_0_2 + r_far_0_2;
    const s_t r_e2_0_2 = r_along_0_2 + r_far_0_2;
    const s_t r_e1_0_2 = -r_across_0_2 + r_near_0_2;
    const s_t r_e0_0_2 = r_across_0_2 + r_near_0_2;
    out_streams[0][0] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][0] += -r_e0_0_1 - r_e0_1_1 - r_e0_2_1;
    out_streams[2][0] += -r_e0_0_2 - r_e0_1_2 - r_e0_2_2;
    out_streams[3][0] += r_e1_0_0;
    out_streams[4][0] += r_e1_0_1;
    out_streams[5][0] += r_e1_0_2;
    out_streams[6][0] += r_e1_1_0;
    out_streams[7][0] += r_e1_1_1;
    out_streams[8][0] += r_e1_1_2;
    out_streams[9][0] += r_e1_2_0;
    out_streams[10][0] += r_e1_2_1;
    out_streams[11][0] += r_e1_2_2;
    out_streams[12][0] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[13][0] += r_e0_0_1 - r_e1_0_1 - r_e2_1_1 - r_e2_2_1;
    out_streams[14][0] += r_e0_0_2 - r_e1_0_2 - r_e2_1_2 - r_e2_2_2;
    out_streams[15][0] += r_e2_0_0 + r_e2_1_0;
    out_streams[16][0] += r_e2_0_1 + r_e2_1_1;
    out_streams[17][0] += r_e2_0_2 + r_e2_1_2;
    out_streams[18][0] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[19][0] += r_e0_1_1 - r_e1_1_1 - r_e2_0_1 - r_e3_2_1;
    out_streams[20][0] += r_e0_1_2 - r_e1_1_2 - r_e2_0_2 - r_e3_2_2;
    out_streams[21][0] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[22][0] += r_e0_2_1 - r_e1_2_1 - r_e3_0_1 - r_e3_1_1;
    out_streams[23][0] += r_e0_2_2 - r_e1_2_2 - r_e3_0_2 - r_e3_1_2;
    out_streams[24][0] += r_e2_2_0 + r_e3_0_0;
    out_streams[25][0] += r_e2_2_1 + r_e3_0_1;
    out_streams[26][0] += r_e2_2_2 + r_e3_0_2;
    out_streams[27][0] += r_e3_1_0 + r_e3_2_0;
    out_streams[28][0] += r_e3_1_1 + r_e3_2_1;
    out_streams[29][0] += r_e3_1_2 + r_e3_2_2;
  }
}

template <typename s_t, int NQ, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_apply_block(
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
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      s_t grad_h_ref0_values;
      s_t grad_h_ref1_values;
      s_t grad_h_ref2_values;
      s_t grad_h_ref3_values;
      s_t grad_h_ref4_values;
      s_t grad_h_ref5_values;
      s_t grad_h_ref6_values;
      s_t grad_h_ref7_values;
      s_t grad_h_ref8_values;
      s_t loperand0_values;
      s_t loperand1_values;
      s_t loperand2_values;
      s_t loperand3_values;
      s_t loperand4_values;
      s_t loperand5_values;
      s_t loperand6_values;
      s_t loperand7_values;
      s_t loperand8_values;
      {
        grad_h_ref0_values = s_t(0);
        grad_h_ref1_values = s_t(0);
        grad_h_ref2_values = s_t(0);
        grad_h_ref3_values = s_t(0);
        grad_h_ref4_values = s_t(0);
        grad_h_ref5_values = s_t(0);
        grad_h_ref6_values = s_t(0);
        grad_h_ref7_values = s_t(0);
        grad_h_ref8_values = s_t(0);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t gref0 = grad_ref_x[q * NS + shape];
        const s_t gref1 = grad_ref_y[q * NS + shape];
        const s_t gref2 = grad_ref_z[q * NS + shape];
        const s_t *const RSTR h_shape0 = h_streams[3 * shape];
        const s_t *const RSTR h_shape1 = h_streams[3 * shape + 1];
        const s_t *const RSTR h_shape2 = h_streams[3 * shape + 2];
        {
          grad_h_ref0_values += h_shape0[0] * gref0;
          grad_h_ref1_values += h_shape0[0] * gref1;
          grad_h_ref2_values += h_shape0[0] * gref2;
          grad_h_ref3_values += h_shape1[0] * gref0;
          grad_h_ref4_values += h_shape1[0] * gref1;
          grad_h_ref5_values += h_shape1[0] * gref2;
          grad_h_ref6_values += h_shape2[0] * gref0;
          grad_h_ref7_values += h_shape2[0] * gref1;
          grad_h_ref8_values += h_shape2[0] * gref2;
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
      const s_t grad_h_ref3 = grad_h_ref3_values;
      const s_t grad_h_ref4 = grad_h_ref4_values;
      const s_t grad_h_ref5 = grad_h_ref5_values;
      const s_t grad_h_ref6 = grad_h_ref6_values;
      const s_t grad_h_ref7 = grad_h_ref7_values;
      const s_t grad_h_ref8 = grad_h_ref8_values;
    const s_t idet = s_t(1) / det_value0;
    const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
    const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
    const s_t trial_grad2 = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
    const s_t trial_grad3 = (grad_h_ref3 * adj_value0 + grad_h_ref4 * adj_value3 + grad_h_ref5 * adj_value6) * idet;
    const s_t trial_grad4 = (grad_h_ref3 * adj_value1 + grad_h_ref4 * adj_value4 + grad_h_ref5 * adj_value7) * idet;
    const s_t trial_grad5 = (grad_h_ref3 * adj_value2 + grad_h_ref4 * adj_value5 + grad_h_ref5 * adj_value8) * idet;
    const s_t trial_grad6 = (grad_h_ref6 * adj_value0 + grad_h_ref7 * adj_value3 + grad_h_ref8 * adj_value6) * idet;
    const s_t trial_grad7 = (grad_h_ref6 * adj_value1 + grad_h_ref7 * adj_value4 + grad_h_ref8 * adj_value7) * idet;
    const s_t trial_grad8 = (grad_h_ref6 * adj_value2 + grad_h_ref7 * adj_value5 + grad_h_ref8 * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad4;
    const s_t weak_mat_tmp2 = s_t(2)*trial_grad8;
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(trial_grad1 + trial_grad3);
    const s_t weak_mat_tmp5 = mu*(trial_grad2 + trial_grad6);
    const s_t weak_mat_tmp6 = mu*(trial_grad5 + trial_grad7);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
      loperand0_values = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1_values = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2_values = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3_values = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4_values = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5_values = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6_values = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7_values = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8_values = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
      }
      for (int shape = 0; shape < NS; ++shape) {
        const s_t tref0 = grad_ref_x[q * NS + shape];
        const s_t tref1 = grad_ref_y[q * NS + shape];
        const s_t tref2 = grad_ref_z[q * NS + shape];
        s_t *const RSTR out_shape0 = out_streams[3 * shape];
        s_t *const RSTR out_shape1 = out_streams[3 * shape + 1];
        s_t *const RSTR out_shape2 = out_streams[3 * shape + 2];
        {
          out_shape0[0] += loperand0_values * tref0 + loperand1_values * tref1 + loperand2_values * tref2;
          out_shape1[0] += loperand3_values * tref0 + loperand4_values * tref1 + loperand5_values * tref2;
          out_shape2[0] += loperand6_values * tref0 + loperand7_values * tref1 + loperand8_values * tref2;
        }
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_apply_block(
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
      const s_t grad_h_ref0 = -(h_streams[0][0]) + h_streams[3][0];
      const s_t grad_h_ref1 = -(h_streams[0][0]) + h_streams[6][0];
      const s_t grad_h_ref2 = -(h_streams[0][0]) + h_streams[9][0];
      const s_t grad_h_ref3 = -(h_streams[1][0]) + h_streams[4][0];
      const s_t grad_h_ref4 = -(h_streams[1][0]) + h_streams[7][0];
      const s_t grad_h_ref5 = -(h_streams[1][0]) + h_streams[10][0];
      const s_t grad_h_ref6 = -(h_streams[2][0]) + h_streams[5][0];
      const s_t grad_h_ref7 = -(h_streams[2][0]) + h_streams[8][0];
      const s_t grad_h_ref8 = -(h_streams[2][0]) + h_streams[11][0];
      const s_t idet = s_t(1) / det_value0;
      const s_t trial_grad0 = (grad_h_ref0 * adj_value0 + grad_h_ref1 * adj_value3 + grad_h_ref2 * adj_value6) * idet;
      const s_t trial_grad1 = (grad_h_ref0 * adj_value1 + grad_h_ref1 * adj_value4 + grad_h_ref2 * adj_value7) * idet;
      const s_t trial_grad2 = (grad_h_ref0 * adj_value2 + grad_h_ref1 * adj_value5 + grad_h_ref2 * adj_value8) * idet;
      const s_t trial_grad3 = (grad_h_ref3 * adj_value0 + grad_h_ref4 * adj_value3 + grad_h_ref5 * adj_value6) * idet;
      const s_t trial_grad4 = (grad_h_ref3 * adj_value1 + grad_h_ref4 * adj_value4 + grad_h_ref5 * adj_value7) * idet;
      const s_t trial_grad5 = (grad_h_ref3 * adj_value2 + grad_h_ref4 * adj_value5 + grad_h_ref5 * adj_value8) * idet;
      const s_t trial_grad6 = (grad_h_ref6 * adj_value0 + grad_h_ref7 * adj_value3 + grad_h_ref8 * adj_value6) * idet;
      const s_t trial_grad7 = (grad_h_ref6 * adj_value1 + grad_h_ref7 * adj_value4 + grad_h_ref8 * adj_value7) * idet;
      const s_t trial_grad8 = (grad_h_ref6 * adj_value2 + grad_h_ref7 * adj_value5 + grad_h_ref8 * adj_value8) * idet;
    const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
    const s_t weak_mat_tmp1 = s_t(2)*trial_grad4;
    const s_t weak_mat_tmp2 = s_t(2)*trial_grad8;
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
    const s_t weak_mat_tmp4 = mu*(trial_grad1 + trial_grad3);
    const s_t weak_mat_tmp5 = mu*(trial_grad2 + trial_grad6);
    const s_t weak_mat_tmp6 = mu*(trial_grad5 + trial_grad7);
    const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
    const s_t material1 = weak_mat_tmp4;
    const s_t material2 = weak_mat_tmp5;
    const s_t material3 = weak_mat_tmp4;
    const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
    const s_t material5 = weak_mat_tmp6;
    const s_t material6 = weak_mat_tmp5;
    const s_t material7 = weak_mat_tmp6;
    const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
    const s_t loperand0 = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    const s_t loperand1 = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    const s_t loperand2 = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    const s_t loperand3 = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
    const s_t loperand4 = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
    const s_t loperand5 = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
    const s_t loperand6 = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
    const s_t loperand7 = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
    const s_t loperand8 = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
      out_streams[0][0] += -(loperand0) - loperand1 - loperand2;
      out_streams[1][0] += -(loperand3) - loperand4 - loperand5;
      out_streams[2][0] += -(loperand6) - loperand7 - loperand8;
      out_streams[3][0] += loperand0;
      out_streams[4][0] += loperand3;
      out_streams[5][0] += loperand6;
      out_streams[6][0] += loperand1;
      out_streams[7][0] += loperand4;
      out_streams[8][0] += loperand7;
      out_streams[9][0] += loperand2;
      out_streams[10][0] += loperand5;
      out_streams[11][0] += loperand8;
      }
    }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet4_affine_apply_block(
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
  static_assert(NS == 4, "NS does not match the element");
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
    const s_t weight1 = ((s_t(1) / s_t(6)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t h_g_0_0 = -h_streams[0][0] + h_streams[3][0];
    const s_t h_g_1_0 = -h_streams[0][0] + h_streams[6][0];
    const s_t h_g_2_0 = -h_streams[0][0] + h_streams[9][0];
    const s_t h_g_0_1 = -h_streams[1][0] + h_streams[4][0];
    const s_t h_g_1_1 = -h_streams[1][0] + h_streams[7][0];
    const s_t h_g_2_1 = h_streams[10][0] - h_streams[1][0];
    const s_t h_g_0_2 = -h_streams[2][0] + h_streams[5][0];
    const s_t h_g_1_2 = -h_streams[2][0] + h_streams[8][0];
    const s_t h_g_2_2 = h_streams[11][0] - h_streams[2][0];
    const s_t h_grad0_0 = adj_value0*h_g_0_0 + adj_value3*h_g_1_0 + adj_value6*h_g_2_0;
    const s_t h_grad0_1 = adj_value1*h_g_0_0 + adj_value4*h_g_1_0 + adj_value7*h_g_2_0;
    const s_t h_grad0_2 = adj_value2*h_g_0_0 + adj_value5*h_g_1_0 + adj_value8*h_g_2_0;
    const s_t h_grad0_3 = adj_value0*h_g_0_1 + adj_value3*h_g_1_1 + adj_value6*h_g_2_1;
    const s_t h_grad0_4 = adj_value1*h_g_0_1 + adj_value4*h_g_1_1 + adj_value7*h_g_2_1;
    const s_t h_grad0_5 = adj_value2*h_g_0_1 + adj_value5*h_g_1_1 + adj_value8*h_g_2_1;
    const s_t h_grad0_6 = adj_value0*h_g_0_2 + adj_value3*h_g_1_2 + adj_value6*h_g_2_2;
    const s_t h_grad0_7 = adj_value1*h_g_0_2 + adj_value4*h_g_1_2 + adj_value7*h_g_2_2;
    const s_t h_grad0_8 = adj_value2*h_g_0_2 + adj_value5*h_g_1_2 + adj_value8*h_g_2_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w1;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w1 + h_grad0_4*lmbda_w1 + h_grad0_8*lmbda_w1;
    const s_t h_mode0_t2 = h_grad0_1*mu_w1 + h_grad0_3*mu_w1;
    const s_t h_mode0_t3 = h_grad0_2*mu_w1 + h_grad0_6*mu_w1;
    const s_t h_mode0_t4 = h_grad0_5*mu_w1 + h_grad0_7*mu_w1;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t r_g_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t r_g_1_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t r_g_2_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t r_g_0_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t r_g_1_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t r_g_2_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t r_g_0_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t r_g_1_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t r_g_2_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    out_streams[0][0] += -r_g_0_0 - r_g_1_0 - r_g_2_0;
    out_streams[1][0] += -r_g_0_1 - r_g_1_1 - r_g_2_1;
    out_streams[2][0] += -r_g_0_2 - r_g_1_2 - r_g_2_2;
    out_streams[3][0] += r_g_0_0;
    out_streams[4][0] += r_g_0_1;
    out_streams[5][0] += r_g_0_2;
    out_streams[6][0] += r_g_1_0;
    out_streams[7][0] += r_g_1_1;
    out_streams[8][0] += r_g_1_2;
    out_streams[9][0] += r_g_2_0;
    out_streams[10][0] += r_g_2_1;
    out_streams[11][0] += r_g_2_2;
  }
}

template <typename s_t, int NS>
static __host__ __device__ __forceinline__ void linear_elasticity_d3_simplex_tet10_affine_apply_block(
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
  static_assert(NS == 10, "NS does not match the element");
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
    const s_t weight1 = ((s_t(1) / s_t(30)))/det0[0];
    const s_t lmbda_w1 = lmbda*weight1;
    const s_t mu_w1 = mu*weight1;
    const s_t weight5 = s_t(5)*weight1;
    const s_t lmbda_w5 = lmbda*weight5;
    const s_t mu_w5 = mu*weight5;
    const s_t h_e0_0_0 = -h_streams[0][0] + h_streams[12][0];
    const s_t h_e1_0_0 = -h_streams[12][0] + h_streams[3][0];
    const s_t h_e2_0_0 = h_streams[15][0] - h_streams[18][0];
    const s_t h_e3_0_0 = -h_streams[21][0] + h_streams[24][0];
    const s_t h_near_0_0 = h_e0_0_0 + h_e1_0_0;
    const s_t h_far_0_0 = h_e2_0_0 + h_e3_0_0;
    const s_t h_across_0_0 = h_e0_0_0 - h_e1_0_0;
    const s_t h_along_0_0 = h_e2_0_0 - h_e3_0_0;
    const s_t h_g0_0_0 = h_far_0_0;
    const s_t h_g1_0_0 = -h_far_0_0 + h_near_0_0;
    const s_t h_g2_0_0 = h_across_0_0 + h_along_0_0;
    const s_t h_g3_0_0 = h_across_0_0 - h_along_0_0;
    const s_t h_e0_1_0 = -h_streams[0][0] + h_streams[18][0];
    const s_t h_e1_1_0 = -h_streams[18][0] + h_streams[6][0];
    const s_t h_e2_1_0 = -h_streams[12][0] + h_streams[15][0];
    const s_t h_e3_1_0 = -h_streams[21][0] + h_streams[27][0];
    const s_t h_near_1_0 = h_e0_1_0 + h_e1_1_0;
    const s_t h_far_1_0 = h_e2_1_0 + h_e3_1_0;
    const s_t h_across_1_0 = h_e0_1_0 - h_e1_1_0;
    const s_t h_along_1_0 = h_e2_1_0 - h_e3_1_0;
    const s_t h_g0_1_0 = h_far_1_0;
    const s_t h_g2_1_0 = -h_far_1_0 + h_near_1_0;
    const s_t h_g1_1_0 = h_across_1_0 + h_along_1_0;
    const s_t h_g3_1_0 = h_across_1_0 - h_along_1_0;
    const s_t h_e0_2_0 = -h_streams[0][0] + h_streams[21][0];
    const s_t h_e1_2_0 = -h_streams[21][0] + h_streams[9][0];
    const s_t h_e2_2_0 = -h_streams[12][0] + h_streams[24][0];
    const s_t h_e3_2_0 = -h_streams[18][0] + h_streams[27][0];
    const s_t h_near_2_0 = h_e0_2_0 + h_e1_2_0;
    const s_t h_far_2_0 = h_e2_2_0 + h_e3_2_0;
    const s_t h_across_2_0 = h_e0_2_0 - h_e1_2_0;
    const s_t h_along_2_0 = h_e2_2_0 - h_e3_2_0;
    const s_t h_g0_2_0 = h_far_2_0;
    const s_t h_g3_2_0 = -h_far_2_0 + h_near_2_0;
    const s_t h_g1_2_0 = h_across_2_0 + h_along_2_0;
    const s_t h_g2_2_0 = h_across_2_0 - h_along_2_0;
    const s_t h_e0_0_1 = h_streams[13][0] - h_streams[1][0];
    const s_t h_e1_0_1 = -h_streams[13][0] + h_streams[4][0];
    const s_t h_e2_0_1 = h_streams[16][0] - h_streams[19][0];
    const s_t h_e3_0_1 = -h_streams[22][0] + h_streams[25][0];
    const s_t h_near_0_1 = h_e0_0_1 + h_e1_0_1;
    const s_t h_far_0_1 = h_e2_0_1 + h_e3_0_1;
    const s_t h_across_0_1 = h_e0_0_1 - h_e1_0_1;
    const s_t h_along_0_1 = h_e2_0_1 - h_e3_0_1;
    const s_t h_g0_0_1 = h_far_0_1;
    const s_t h_g1_0_1 = -h_far_0_1 + h_near_0_1;
    const s_t h_g2_0_1 = h_across_0_1 + h_along_0_1;
    const s_t h_g3_0_1 = h_across_0_1 - h_along_0_1;
    const s_t h_e0_1_1 = h_streams[19][0] - h_streams[1][0];
    const s_t h_e1_1_1 = -h_streams[19][0] + h_streams[7][0];
    const s_t h_e2_1_1 = -h_streams[13][0] + h_streams[16][0];
    const s_t h_e3_1_1 = -h_streams[22][0] + h_streams[28][0];
    const s_t h_near_1_1 = h_e0_1_1 + h_e1_1_1;
    const s_t h_far_1_1 = h_e2_1_1 + h_e3_1_1;
    const s_t h_across_1_1 = h_e0_1_1 - h_e1_1_1;
    const s_t h_along_1_1 = h_e2_1_1 - h_e3_1_1;
    const s_t h_g0_1_1 = h_far_1_1;
    const s_t h_g2_1_1 = -h_far_1_1 + h_near_1_1;
    const s_t h_g1_1_1 = h_across_1_1 + h_along_1_1;
    const s_t h_g3_1_1 = h_across_1_1 - h_along_1_1;
    const s_t h_e0_2_1 = -h_streams[1][0] + h_streams[22][0];
    const s_t h_e1_2_1 = h_streams[10][0] - h_streams[22][0];
    const s_t h_e2_2_1 = -h_streams[13][0] + h_streams[25][0];
    const s_t h_e3_2_1 = -h_streams[19][0] + h_streams[28][0];
    const s_t h_near_2_1 = h_e0_2_1 + h_e1_2_1;
    const s_t h_far_2_1 = h_e2_2_1 + h_e3_2_1;
    const s_t h_across_2_1 = h_e0_2_1 - h_e1_2_1;
    const s_t h_along_2_1 = h_e2_2_1 - h_e3_2_1;
    const s_t h_g0_2_1 = h_far_2_1;
    const s_t h_g3_2_1 = -h_far_2_1 + h_near_2_1;
    const s_t h_g1_2_1 = h_across_2_1 + h_along_2_1;
    const s_t h_g2_2_1 = h_across_2_1 - h_along_2_1;
    const s_t h_e0_0_2 = h_streams[14][0] - h_streams[2][0];
    const s_t h_e1_0_2 = -h_streams[14][0] + h_streams[5][0];
    const s_t h_e2_0_2 = h_streams[17][0] - h_streams[20][0];
    const s_t h_e3_0_2 = -h_streams[23][0] + h_streams[26][0];
    const s_t h_near_0_2 = h_e0_0_2 + h_e1_0_2;
    const s_t h_far_0_2 = h_e2_0_2 + h_e3_0_2;
    const s_t h_across_0_2 = h_e0_0_2 - h_e1_0_2;
    const s_t h_along_0_2 = h_e2_0_2 - h_e3_0_2;
    const s_t h_g0_0_2 = h_far_0_2;
    const s_t h_g1_0_2 = -h_far_0_2 + h_near_0_2;
    const s_t h_g2_0_2 = h_across_0_2 + h_along_0_2;
    const s_t h_g3_0_2 = h_across_0_2 - h_along_0_2;
    const s_t h_e0_1_2 = h_streams[20][0] - h_streams[2][0];
    const s_t h_e1_1_2 = -h_streams[20][0] + h_streams[8][0];
    const s_t h_e2_1_2 = -h_streams[14][0] + h_streams[17][0];
    const s_t h_e3_1_2 = -h_streams[23][0] + h_streams[29][0];
    const s_t h_near_1_2 = h_e0_1_2 + h_e1_1_2;
    const s_t h_far_1_2 = h_e2_1_2 + h_e3_1_2;
    const s_t h_across_1_2 = h_e0_1_2 - h_e1_1_2;
    const s_t h_along_1_2 = h_e2_1_2 - h_e3_1_2;
    const s_t h_g0_1_2 = h_far_1_2;
    const s_t h_g2_1_2 = -h_far_1_2 + h_near_1_2;
    const s_t h_g1_1_2 = h_across_1_2 + h_along_1_2;
    const s_t h_g3_1_2 = h_across_1_2 - h_along_1_2;
    const s_t h_e0_2_2 = h_streams[23][0] - h_streams[2][0];
    const s_t h_e1_2_2 = h_streams[11][0] - h_streams[23][0];
    const s_t h_e2_2_2 = -h_streams[14][0] + h_streams[26][0];
    const s_t h_e3_2_2 = -h_streams[20][0] + h_streams[29][0];
    const s_t h_near_2_2 = h_e0_2_2 + h_e1_2_2;
    const s_t h_far_2_2 = h_e2_2_2 + h_e3_2_2;
    const s_t h_across_2_2 = h_e0_2_2 - h_e1_2_2;
    const s_t h_along_2_2 = h_e2_2_2 - h_e3_2_2;
    const s_t h_g0_2_2 = h_far_2_2;
    const s_t h_g3_2_2 = -h_far_2_2 + h_near_2_2;
    const s_t h_g1_2_2 = h_across_2_2 + h_along_2_2;
    const s_t h_g2_2_2 = h_across_2_2 - h_along_2_2;
    const s_t h_grad0_0 = adj_value0*h_g0_0_0 + adj_value3*h_g0_1_0 + adj_value6*h_g0_2_0;
    const s_t h_grad0_1 = adj_value1*h_g0_0_0 + adj_value4*h_g0_1_0 + adj_value7*h_g0_2_0;
    const s_t h_grad0_2 = adj_value2*h_g0_0_0 + adj_value5*h_g0_1_0 + adj_value8*h_g0_2_0;
    const s_t h_grad0_3 = adj_value0*h_g0_0_1 + adj_value3*h_g0_1_1 + adj_value6*h_g0_2_1;
    const s_t h_grad0_4 = adj_value1*h_g0_0_1 + adj_value4*h_g0_1_1 + adj_value7*h_g0_2_1;
    const s_t h_grad0_5 = adj_value2*h_g0_0_1 + adj_value5*h_g0_1_1 + adj_value8*h_g0_2_1;
    const s_t h_grad0_6 = adj_value0*h_g0_0_2 + adj_value3*h_g0_1_2 + adj_value6*h_g0_2_2;
    const s_t h_grad0_7 = adj_value1*h_g0_0_2 + adj_value4*h_g0_1_2 + adj_value7*h_g0_2_2;
    const s_t h_grad0_8 = adj_value2*h_g0_0_2 + adj_value5*h_g0_1_2 + adj_value8*h_g0_2_2;
    const s_t h_mode0_t0 = s_t(2)*mu_w5;
    const s_t h_mode0_t1 = h_grad0_0*lmbda_w5 + h_grad0_4*lmbda_w5 + h_grad0_8*lmbda_w5;
    const s_t h_mode0_t2 = h_grad0_1*mu_w5 + h_grad0_3*mu_w5;
    const s_t h_mode0_t3 = h_grad0_2*mu_w5 + h_grad0_6*mu_w5;
    const s_t h_mode0_t4 = h_grad0_5*mu_w5 + h_grad0_7*mu_w5;
    const s_t h_flux0_0 = h_grad0_0*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_1 = h_mode0_t2;
    const s_t h_flux0_2 = h_mode0_t3;
    const s_t h_flux0_3 = h_mode0_t2;
    const s_t h_flux0_4 = h_grad0_4*h_mode0_t0 + h_mode0_t1;
    const s_t h_flux0_5 = h_mode0_t4;
    const s_t h_flux0_6 = h_mode0_t3;
    const s_t h_flux0_7 = h_mode0_t4;
    const s_t h_flux0_8 = h_grad0_8*h_mode0_t0 + h_mode0_t1;
    const s_t h_grad1_0 = adj_value0*h_g1_0_0 + adj_value3*h_g1_1_0 + adj_value6*h_g1_2_0;
    const s_t h_grad1_1 = adj_value1*h_g1_0_0 + adj_value4*h_g1_1_0 + adj_value7*h_g1_2_0;
    const s_t h_grad1_2 = adj_value2*h_g1_0_0 + adj_value5*h_g1_1_0 + adj_value8*h_g1_2_0;
    const s_t h_grad1_3 = adj_value0*h_g1_0_1 + adj_value3*h_g1_1_1 + adj_value6*h_g1_2_1;
    const s_t h_grad1_4 = adj_value1*h_g1_0_1 + adj_value4*h_g1_1_1 + adj_value7*h_g1_2_1;
    const s_t h_grad1_5 = adj_value2*h_g1_0_1 + adj_value5*h_g1_1_1 + adj_value8*h_g1_2_1;
    const s_t h_grad1_6 = adj_value0*h_g1_0_2 + adj_value3*h_g1_1_2 + adj_value6*h_g1_2_2;
    const s_t h_grad1_7 = adj_value1*h_g1_0_2 + adj_value4*h_g1_1_2 + adj_value7*h_g1_2_2;
    const s_t h_grad1_8 = adj_value2*h_g1_0_2 + adj_value5*h_g1_1_2 + adj_value8*h_g1_2_2;
    const s_t h_mode1_t0 = s_t(2)*mu_w1;
    const s_t h_mode1_t1 = h_grad1_0*lmbda_w1 + h_grad1_4*lmbda_w1 + h_grad1_8*lmbda_w1;
    const s_t h_mode1_t2 = h_grad1_1*mu_w1 + h_grad1_3*mu_w1;
    const s_t h_mode1_t3 = h_grad1_2*mu_w1 + h_grad1_6*mu_w1;
    const s_t h_mode1_t4 = h_grad1_5*mu_w1 + h_grad1_7*mu_w1;
    const s_t h_flux1_0 = h_grad1_0*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_1 = h_mode1_t2;
    const s_t h_flux1_2 = h_mode1_t3;
    const s_t h_flux1_3 = h_mode1_t2;
    const s_t h_flux1_4 = h_grad1_4*h_mode1_t0 + h_mode1_t1;
    const s_t h_flux1_5 = h_mode1_t4;
    const s_t h_flux1_6 = h_mode1_t3;
    const s_t h_flux1_7 = h_mode1_t4;
    const s_t h_flux1_8 = h_grad1_8*h_mode1_t0 + h_mode1_t1;
    const s_t h_grad2_0 = adj_value0*h_g2_0_0 + adj_value3*h_g2_1_0 + adj_value6*h_g2_2_0;
    const s_t h_grad2_1 = adj_value1*h_g2_0_0 + adj_value4*h_g2_1_0 + adj_value7*h_g2_2_0;
    const s_t h_grad2_2 = adj_value2*h_g2_0_0 + adj_value5*h_g2_1_0 + adj_value8*h_g2_2_0;
    const s_t h_grad2_3 = adj_value0*h_g2_0_1 + adj_value3*h_g2_1_1 + adj_value6*h_g2_2_1;
    const s_t h_grad2_4 = adj_value1*h_g2_0_1 + adj_value4*h_g2_1_1 + adj_value7*h_g2_2_1;
    const s_t h_grad2_5 = adj_value2*h_g2_0_1 + adj_value5*h_g2_1_1 + adj_value8*h_g2_2_1;
    const s_t h_grad2_6 = adj_value0*h_g2_0_2 + adj_value3*h_g2_1_2 + adj_value6*h_g2_2_2;
    const s_t h_grad2_7 = adj_value1*h_g2_0_2 + adj_value4*h_g2_1_2 + adj_value7*h_g2_2_2;
    const s_t h_grad2_8 = adj_value2*h_g2_0_2 + adj_value5*h_g2_1_2 + adj_value8*h_g2_2_2;
    const s_t h_mode2_t0 = s_t(2)*mu_w1;
    const s_t h_mode2_t1 = h_grad2_0*lmbda_w1 + h_grad2_4*lmbda_w1 + h_grad2_8*lmbda_w1;
    const s_t h_mode2_t2 = h_grad2_1*mu_w1 + h_grad2_3*mu_w1;
    const s_t h_mode2_t3 = h_grad2_2*mu_w1 + h_grad2_6*mu_w1;
    const s_t h_mode2_t4 = h_grad2_5*mu_w1 + h_grad2_7*mu_w1;
    const s_t h_flux2_0 = h_grad2_0*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_1 = h_mode2_t2;
    const s_t h_flux2_2 = h_mode2_t3;
    const s_t h_flux2_3 = h_mode2_t2;
    const s_t h_flux2_4 = h_grad2_4*h_mode2_t0 + h_mode2_t1;
    const s_t h_flux2_5 = h_mode2_t4;
    const s_t h_flux2_6 = h_mode2_t3;
    const s_t h_flux2_7 = h_mode2_t4;
    const s_t h_flux2_8 = h_grad2_8*h_mode2_t0 + h_mode2_t1;
    const s_t h_grad3_0 = adj_value0*h_g3_0_0 + adj_value3*h_g3_1_0 + adj_value6*h_g3_2_0;
    const s_t h_grad3_1 = adj_value1*h_g3_0_0 + adj_value4*h_g3_1_0 + adj_value7*h_g3_2_0;
    const s_t h_grad3_2 = adj_value2*h_g3_0_0 + adj_value5*h_g3_1_0 + adj_value8*h_g3_2_0;
    const s_t h_grad3_3 = adj_value0*h_g3_0_1 + adj_value3*h_g3_1_1 + adj_value6*h_g3_2_1;
    const s_t h_grad3_4 = adj_value1*h_g3_0_1 + adj_value4*h_g3_1_1 + adj_value7*h_g3_2_1;
    const s_t h_grad3_5 = adj_value2*h_g3_0_1 + adj_value5*h_g3_1_1 + adj_value8*h_g3_2_1;
    const s_t h_grad3_6 = adj_value0*h_g3_0_2 + adj_value3*h_g3_1_2 + adj_value6*h_g3_2_2;
    const s_t h_grad3_7 = adj_value1*h_g3_0_2 + adj_value4*h_g3_1_2 + adj_value7*h_g3_2_2;
    const s_t h_grad3_8 = adj_value2*h_g3_0_2 + adj_value5*h_g3_1_2 + adj_value8*h_g3_2_2;
    const s_t h_mode3_t0 = s_t(2)*mu_w1;
    const s_t h_mode3_t1 = h_grad3_0*lmbda_w1 + h_grad3_4*lmbda_w1 + h_grad3_8*lmbda_w1;
    const s_t h_mode3_t2 = h_grad3_1*mu_w1 + h_grad3_3*mu_w1;
    const s_t h_mode3_t3 = h_grad3_2*mu_w1 + h_grad3_6*mu_w1;
    const s_t h_mode3_t4 = h_grad3_5*mu_w1 + h_grad3_7*mu_w1;
    const s_t h_flux3_0 = h_grad3_0*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_1 = h_mode3_t2;
    const s_t h_flux3_2 = h_mode3_t3;
    const s_t h_flux3_3 = h_mode3_t2;
    const s_t h_flux3_4 = h_grad3_4*h_mode3_t0 + h_mode3_t1;
    const s_t h_flux3_5 = h_mode3_t4;
    const s_t h_flux3_6 = h_mode3_t3;
    const s_t h_flux3_7 = h_mode3_t4;
    const s_t h_flux3_8 = h_grad3_8*h_mode3_t0 + h_mode3_t1;
    const s_t r_g0_0_0 = adj_value0*h_flux0_0 + adj_value1*h_flux0_1 + adj_value2*h_flux0_2;
    const s_t r_g0_1_0 = adj_value3*h_flux0_0 + adj_value4*h_flux0_1 + adj_value5*h_flux0_2;
    const s_t r_g0_2_0 = adj_value6*h_flux0_0 + adj_value7*h_flux0_1 + adj_value8*h_flux0_2;
    const s_t r_g0_0_1 = adj_value0*h_flux0_3 + adj_value1*h_flux0_4 + adj_value2*h_flux0_5;
    const s_t r_g0_1_1 = adj_value3*h_flux0_3 + adj_value4*h_flux0_4 + adj_value5*h_flux0_5;
    const s_t r_g0_2_1 = adj_value6*h_flux0_3 + adj_value7*h_flux0_4 + adj_value8*h_flux0_5;
    const s_t r_g0_0_2 = adj_value0*h_flux0_6 + adj_value1*h_flux0_7 + adj_value2*h_flux0_8;
    const s_t r_g0_1_2 = adj_value3*h_flux0_6 + adj_value4*h_flux0_7 + adj_value5*h_flux0_8;
    const s_t r_g0_2_2 = adj_value6*h_flux0_6 + adj_value7*h_flux0_7 + adj_value8*h_flux0_8;
    const s_t r_g1_0_0 = adj_value0*h_flux1_0 + adj_value1*h_flux1_1 + adj_value2*h_flux1_2;
    const s_t r_g1_1_0 = adj_value3*h_flux1_0 + adj_value4*h_flux1_1 + adj_value5*h_flux1_2;
    const s_t r_g1_2_0 = adj_value6*h_flux1_0 + adj_value7*h_flux1_1 + adj_value8*h_flux1_2;
    const s_t r_g1_0_1 = adj_value0*h_flux1_3 + adj_value1*h_flux1_4 + adj_value2*h_flux1_5;
    const s_t r_g1_1_1 = adj_value3*h_flux1_3 + adj_value4*h_flux1_4 + adj_value5*h_flux1_5;
    const s_t r_g1_2_1 = adj_value6*h_flux1_3 + adj_value7*h_flux1_4 + adj_value8*h_flux1_5;
    const s_t r_g1_0_2 = adj_value0*h_flux1_6 + adj_value1*h_flux1_7 + adj_value2*h_flux1_8;
    const s_t r_g1_1_2 = adj_value3*h_flux1_6 + adj_value4*h_flux1_7 + adj_value5*h_flux1_8;
    const s_t r_g1_2_2 = adj_value6*h_flux1_6 + adj_value7*h_flux1_7 + adj_value8*h_flux1_8;
    const s_t r_g2_0_0 = adj_value0*h_flux2_0 + adj_value1*h_flux2_1 + adj_value2*h_flux2_2;
    const s_t r_g2_1_0 = adj_value3*h_flux2_0 + adj_value4*h_flux2_1 + adj_value5*h_flux2_2;
    const s_t r_g2_2_0 = adj_value6*h_flux2_0 + adj_value7*h_flux2_1 + adj_value8*h_flux2_2;
    const s_t r_g2_0_1 = adj_value0*h_flux2_3 + adj_value1*h_flux2_4 + adj_value2*h_flux2_5;
    const s_t r_g2_1_1 = adj_value3*h_flux2_3 + adj_value4*h_flux2_4 + adj_value5*h_flux2_5;
    const s_t r_g2_2_1 = adj_value6*h_flux2_3 + adj_value7*h_flux2_4 + adj_value8*h_flux2_5;
    const s_t r_g2_0_2 = adj_value0*h_flux2_6 + adj_value1*h_flux2_7 + adj_value2*h_flux2_8;
    const s_t r_g2_1_2 = adj_value3*h_flux2_6 + adj_value4*h_flux2_7 + adj_value5*h_flux2_8;
    const s_t r_g2_2_2 = adj_value6*h_flux2_6 + adj_value7*h_flux2_7 + adj_value8*h_flux2_8;
    const s_t r_g3_0_0 = adj_value0*h_flux3_0 + adj_value1*h_flux3_1 + adj_value2*h_flux3_2;
    const s_t r_g3_1_0 = adj_value3*h_flux3_0 + adj_value4*h_flux3_1 + adj_value5*h_flux3_2;
    const s_t r_g3_2_0 = adj_value6*h_flux3_0 + adj_value7*h_flux3_1 + adj_value8*h_flux3_2;
    const s_t r_g3_0_1 = adj_value0*h_flux3_3 + adj_value1*h_flux3_4 + adj_value2*h_flux3_5;
    const s_t r_g3_1_1 = adj_value3*h_flux3_3 + adj_value4*h_flux3_4 + adj_value5*h_flux3_5;
    const s_t r_g3_2_1 = adj_value6*h_flux3_3 + adj_value7*h_flux3_4 + adj_value8*h_flux3_5;
    const s_t r_g3_0_2 = adj_value0*h_flux3_6 + adj_value1*h_flux3_7 + adj_value2*h_flux3_8;
    const s_t r_g3_1_2 = adj_value3*h_flux3_6 + adj_value4*h_flux3_7 + adj_value5*h_flux3_8;
    const s_t r_g3_2_2 = adj_value6*h_flux3_6 + adj_value7*h_flux3_7 + adj_value8*h_flux3_8;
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
    const s_t r_along_2_1 = r_g1_2_1 - r_g2_2_1;
    const s_t r_across_2_1 = r_g1_2_1 + r_g2_2_1;
    const s_t r_far_2_1 = r_g0_2_1 - r_g3_2_1;
    const s_t r_near_2_1 = r_g3_2_1;
    const s_t r_e3_2_1 = -r_along_2_1 + r_far_2_1;
    const s_t r_e2_2_1 = r_along_2_1 + r_far_2_1;
    const s_t r_e1_2_1 = -r_across_2_1 + r_near_2_1;
    const s_t r_e0_2_1 = r_across_2_1 + r_near_2_1;
    const s_t r_along_1_1 = r_g1_1_1 - r_g3_1_1;
    const s_t r_across_1_1 = r_g1_1_1 + r_g3_1_1;
    const s_t r_far_1_1 = r_g0_1_1 - r_g2_1_1;
    const s_t r_near_1_1 = r_g2_1_1;
    const s_t r_e3_1_1 = -r_along_1_1 + r_far_1_1;
    const s_t r_e2_1_1 = r_along_1_1 + r_far_1_1;
    const s_t r_e1_1_1 = -r_across_1_1 + r_near_1_1;
    const s_t r_e0_1_1 = r_across_1_1 + r_near_1_1;
    const s_t r_along_0_1 = r_g2_0_1 - r_g3_0_1;
    const s_t r_across_0_1 = r_g2_0_1 + r_g3_0_1;
    const s_t r_far_0_1 = r_g0_0_1 - r_g1_0_1;
    const s_t r_near_0_1 = r_g1_0_1;
    const s_t r_e3_0_1 = -r_along_0_1 + r_far_0_1;
    const s_t r_e2_0_1 = r_along_0_1 + r_far_0_1;
    const s_t r_e1_0_1 = -r_across_0_1 + r_near_0_1;
    const s_t r_e0_0_1 = r_across_0_1 + r_near_0_1;
    const s_t r_along_2_2 = r_g1_2_2 - r_g2_2_2;
    const s_t r_across_2_2 = r_g1_2_2 + r_g2_2_2;
    const s_t r_far_2_2 = r_g0_2_2 - r_g3_2_2;
    const s_t r_near_2_2 = r_g3_2_2;
    const s_t r_e3_2_2 = -r_along_2_2 + r_far_2_2;
    const s_t r_e2_2_2 = r_along_2_2 + r_far_2_2;
    const s_t r_e1_2_2 = -r_across_2_2 + r_near_2_2;
    const s_t r_e0_2_2 = r_across_2_2 + r_near_2_2;
    const s_t r_along_1_2 = r_g1_1_2 - r_g3_1_2;
    const s_t r_across_1_2 = r_g1_1_2 + r_g3_1_2;
    const s_t r_far_1_2 = r_g0_1_2 - r_g2_1_2;
    const s_t r_near_1_2 = r_g2_1_2;
    const s_t r_e3_1_2 = -r_along_1_2 + r_far_1_2;
    const s_t r_e2_1_2 = r_along_1_2 + r_far_1_2;
    const s_t r_e1_1_2 = -r_across_1_2 + r_near_1_2;
    const s_t r_e0_1_2 = r_across_1_2 + r_near_1_2;
    const s_t r_along_0_2 = r_g2_0_2 - r_g3_0_2;
    const s_t r_across_0_2 = r_g2_0_2 + r_g3_0_2;
    const s_t r_far_0_2 = r_g0_0_2 - r_g1_0_2;
    const s_t r_near_0_2 = r_g1_0_2;
    const s_t r_e3_0_2 = -r_along_0_2 + r_far_0_2;
    const s_t r_e2_0_2 = r_along_0_2 + r_far_0_2;
    const s_t r_e1_0_2 = -r_across_0_2 + r_near_0_2;
    const s_t r_e0_0_2 = r_across_0_2 + r_near_0_2;
    out_streams[0][0] += -r_e0_0_0 - r_e0_1_0 - r_e0_2_0;
    out_streams[1][0] += -r_e0_0_1 - r_e0_1_1 - r_e0_2_1;
    out_streams[2][0] += -r_e0_0_2 - r_e0_1_2 - r_e0_2_2;
    out_streams[3][0] += r_e1_0_0;
    out_streams[4][0] += r_e1_0_1;
    out_streams[5][0] += r_e1_0_2;
    out_streams[6][0] += r_e1_1_0;
    out_streams[7][0] += r_e1_1_1;
    out_streams[8][0] += r_e1_1_2;
    out_streams[9][0] += r_e1_2_0;
    out_streams[10][0] += r_e1_2_1;
    out_streams[11][0] += r_e1_2_2;
    out_streams[12][0] += r_e0_0_0 - r_e1_0_0 - r_e2_1_0 - r_e2_2_0;
    out_streams[13][0] += r_e0_0_1 - r_e1_0_1 - r_e2_1_1 - r_e2_2_1;
    out_streams[14][0] += r_e0_0_2 - r_e1_0_2 - r_e2_1_2 - r_e2_2_2;
    out_streams[15][0] += r_e2_0_0 + r_e2_1_0;
    out_streams[16][0] += r_e2_0_1 + r_e2_1_1;
    out_streams[17][0] += r_e2_0_2 + r_e2_1_2;
    out_streams[18][0] += r_e0_1_0 - r_e1_1_0 - r_e2_0_0 - r_e3_2_0;
    out_streams[19][0] += r_e0_1_1 - r_e1_1_1 - r_e2_0_1 - r_e3_2_1;
    out_streams[20][0] += r_e0_1_2 - r_e1_1_2 - r_e2_0_2 - r_e3_2_2;
    out_streams[21][0] += r_e0_2_0 - r_e1_2_0 - r_e3_0_0 - r_e3_1_0;
    out_streams[22][0] += r_e0_2_1 - r_e1_2_1 - r_e3_0_1 - r_e3_1_1;
    out_streams[23][0] += r_e0_2_2 - r_e1_2_2 - r_e3_0_2 - r_e3_1_2;
    out_streams[24][0] += r_e2_2_0 + r_e3_0_0;
    out_streams[25][0] += r_e2_2_1 + r_e3_0_1;
    out_streams[26][0] += r_e2_2_2 + r_e3_0_2;
    out_streams[27][0] += r_e3_1_0 + r_e3_2_0;
    out_streams[28][0] += r_e3_1_1 + r_e3_2_1;
    out_streams[29][0] += r_e3_1_2 + r_e3_2_2;
  }
}

} // namespace codegen
} // namespace sfem

#endif
