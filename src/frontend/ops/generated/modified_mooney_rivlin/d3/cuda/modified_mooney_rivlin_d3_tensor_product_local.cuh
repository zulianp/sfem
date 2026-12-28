#ifndef MODIFIED_MOONEY_RIVLIN_D3_TENSOR_PRODUCT_LOCAL_CUH
#define MODIFIED_MOONEY_RIVLIN_D3_TENSOR_PRODUCT_LOCAL_CUH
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
static __host__ __device__ __forceinline__ void modified_mooney_rivlin_d3_tensor_product_objective_at_state_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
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
      s_t gu[9];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      gu[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      gu[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      gu[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      gu[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      gu[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      gu[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
    const s_t weak_obj_tmp0 = gu[0]*gu[4];
    const s_t weak_obj_tmp1 = gu[1]*gu[3];
    const s_t weak_obj_tmp2 = gu[2]*gu[6];
    const s_t weak_obj_tmp3 = gu[5]*gu[7];
    const s_t weak_obj_tmp4 = gu[4] + s_t(1);
    const s_t weak_obj_tmp5 = pow_2(gu[1]) + pow_2(gu[7]) + pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu[8] + s_t(1);
    const s_t weak_obj_tmp7 = pow_2(gu[2]) + pow_2(gu[5]) + pow_2(weak_obj_tmp6);
    const s_t weak_obj_tmp8 = gu[0] + s_t(1);
    const s_t weak_obj_tmp9 = pow_2(gu[3]) + pow_2(gu[6]) + pow_2(weak_obj_tmp8);
    const s_t weak_obj_tmp10 = weak_obj_tmp5 + weak_obj_tmp7 + weak_obj_tmp9;
    const s_t weak_obj_tmp11 = gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] - weak_obj_tmp1*weak_obj_tmp6 - weak_obj_tmp2*weak_obj_tmp4 - weak_obj_tmp3*weak_obj_tmp8 + weak_obj_tmp4*weak_obj_tmp6*weak_obj_tmp8;
    const s_t weak_obj_tmp12 = sfem_rcbrt(weak_obj_tmp11);
    value[0] += qw * det_value0 * (c1*(weak_obj_tmp10*pow_2(weak_obj_tmp12) + s_t(-3)) + c2*(s_t(-3) + weak_obj_tmp12*(((s_t(1) / s_t(2)))*pow_2(weak_obj_tmp10) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp5) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp7) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp9) - pow_2(gu[1]*gu[2] + gu[5]*weak_obj_tmp4 + gu[7]*weak_obj_tmp6) - pow_2(gu[1]*weak_obj_tmp8 + gu[3]*weak_obj_tmp4 + gu[6]*gu[7]) - pow_2(gu[2]*weak_obj_tmp8 + gu[3]*gu[5] + gu[6]*weak_obj_tmp6))/weak_obj_tmp11) + ((s_t(1) / s_t(2)))*kappa*pow_2(sfem_log1p(gu[0]*gu[8] - gu[0]*weak_obj_tmp3 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp2 + gu[4] + gu[8]*weak_obj_tmp0 - gu[8]*weak_obj_tmp1 + gu[8] + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3)));
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void modified_mooney_rivlin_d3_tensor_product_objective_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        const int nsteps,
        const s_t *const RSTR steps,
        const ptrdiff_t value_stride,
        s_t *const RSTR value
) {
  static_assert(NQ > 0, "NQ must be positive");
  if (nsteps == 1 && steps[0] == s_t(0)) {
    modified_mooney_rivlin_d3_tensor_product_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, c1, c2, kappa, u_streams, value);
    return;
  }
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t grad_h_ref_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2)];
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
    s_t gu_base_v[9];
    s_t trial_grad_v[9];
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
      gu_base_v[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      trial_grad_v[3] = (grad_h_ref3[0] * adj_value0 + grad_h_ref4[0] * adj_value3 + grad_h_ref5[0] * adj_value6) * idet;
      gu_base_v[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      trial_grad_v[4] = (grad_h_ref3[0] * adj_value1 + grad_h_ref4[0] * adj_value4 + grad_h_ref5[0] * adj_value7) * idet;
      gu_base_v[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      trial_grad_v[5] = (grad_h_ref3[0] * adj_value2 + grad_h_ref4[0] * adj_value5 + grad_h_ref5[0] * adj_value8) * idet;
      gu_base_v[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      trial_grad_v[6] = (grad_h_ref6[0] * adj_value0 + grad_h_ref7[0] * adj_value3 + grad_h_ref8[0] * adj_value6) * idet;
      gu_base_v[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      trial_grad_v[7] = (grad_h_ref6[0] * adj_value1 + grad_h_ref7[0] * adj_value4 + grad_h_ref8[0] * adj_value7) * idet;
      gu_base_v[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
      trial_grad_v[8] = (grad_h_ref6[0] * adj_value2 + grad_h_ref7[0] * adj_value5 + grad_h_ref8[0] * adj_value8) * idet;
    }
    for (int step = 0; step < nsteps; ++step) {
      const s_t alpha = steps[step];
      {
        const s_t det_value0 = det_q0[0];
        s_t gu[9];
        gu[0] = gu_base_v[0] + alpha * trial_grad_v[0];
        gu[1] = gu_base_v[1] + alpha * trial_grad_v[1];
        gu[2] = gu_base_v[2] + alpha * trial_grad_v[2];
        gu[3] = gu_base_v[3] + alpha * trial_grad_v[3];
        gu[4] = gu_base_v[4] + alpha * trial_grad_v[4];
        gu[5] = gu_base_v[5] + alpha * trial_grad_v[5];
        gu[6] = gu_base_v[6] + alpha * trial_grad_v[6];
        gu[7] = gu_base_v[7] + alpha * trial_grad_v[7];
        gu[8] = gu_base_v[8] + alpha * trial_grad_v[8];
    const s_t weak_obj_tmp0 = gu[0]*gu[4];
    const s_t weak_obj_tmp1 = gu[1]*gu[3];
    const s_t weak_obj_tmp2 = gu[2]*gu[6];
    const s_t weak_obj_tmp3 = gu[5]*gu[7];
    const s_t weak_obj_tmp4 = gu[4] + s_t(1);
    const s_t weak_obj_tmp5 = pow_2(gu[1]) + pow_2(gu[7]) + pow_2(weak_obj_tmp4);
    const s_t weak_obj_tmp6 = gu[8] + s_t(1);
    const s_t weak_obj_tmp7 = pow_2(gu[2]) + pow_2(gu[5]) + pow_2(weak_obj_tmp6);
    const s_t weak_obj_tmp8 = gu[0] + s_t(1);
    const s_t weak_obj_tmp9 = pow_2(gu[3]) + pow_2(gu[6]) + pow_2(weak_obj_tmp8);
    const s_t weak_obj_tmp10 = weak_obj_tmp5 + weak_obj_tmp7 + weak_obj_tmp9;
    const s_t weak_obj_tmp11 = gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] - weak_obj_tmp1*weak_obj_tmp6 - weak_obj_tmp2*weak_obj_tmp4 - weak_obj_tmp3*weak_obj_tmp8 + weak_obj_tmp4*weak_obj_tmp6*weak_obj_tmp8;
    const s_t weak_obj_tmp12 = sfem_rcbrt(weak_obj_tmp11);
    value[step * value_stride + 0] += qw * det_value0 * (c1*(weak_obj_tmp10*pow_2(weak_obj_tmp12) + s_t(-3)) + c2*(s_t(-3) + weak_obj_tmp12*(((s_t(1) / s_t(2)))*pow_2(weak_obj_tmp10) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp5) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp7) - (s_t(1) / s_t(2))*pow_2(weak_obj_tmp9) - pow_2(gu[1]*gu[2] + gu[5]*weak_obj_tmp4 + gu[7]*weak_obj_tmp6) - pow_2(gu[1]*weak_obj_tmp8 + gu[3]*weak_obj_tmp4 + gu[6]*gu[7]) - pow_2(gu[2]*weak_obj_tmp8 + gu[3]*gu[5] + gu[6]*weak_obj_tmp6))/weak_obj_tmp11) + ((s_t(1) / s_t(2)))*kappa*pow_2(sfem_log1p(gu[0]*gu[8] - gu[0]*weak_obj_tmp3 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp2 + gu[4] + gu[8]*weak_obj_tmp0 - gu[8]*weak_obj_tmp1 + gu[8] + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3)));
      }
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void modified_mooney_rivlin_d3_tensor_product_gradient_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q))];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1)];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2)];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q))];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1)];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2)];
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
      s_t gu[9];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      gu[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      gu[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      gu[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      gu[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      gu[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      gu[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = -gu[8];
    const s_t weak_mat_tmp1 = gu[5]*gu[7];
    const s_t weak_mat_tmp2 = gu[8] + s_t(1);
    const s_t weak_mat_tmp3 = gu[4] + s_t(1);
    const s_t weak_mat_tmp4 = gu[1]*gu[5] - gu[2]*weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu[0] + s_t(1);
    const s_t weak_mat_tmp6 = gu[2]*gu[3] - gu[5]*weak_mat_tmp5;
    const s_t weak_mat_tmp7 = gu[1]*gu[3];
    const s_t weak_mat_tmp8 = weak_mat_tmp3*weak_mat_tmp5 - weak_mat_tmp7;
    const s_t weak_mat_tmp9 = gu[6]*weak_mat_tmp4 + gu[7]*weak_mat_tmp6 + weak_mat_tmp2*weak_mat_tmp8;
    const s_t weak_mat_tmp10 = sfem_rcbrt(weak_mat_tmp9);
    const s_t weak_mat_tmp11 = c1*pow_2(weak_mat_tmp10);
    const s_t weak_mat_tmp12 = pow_m1(weak_mat_tmp9);
    const s_t weak_mat_tmp13 = c2*weak_mat_tmp10*weak_mat_tmp12;
    const s_t weak_mat_tmp14 = s_t(2)*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = s_t(2)*weak_mat_tmp11 + s_t(2)*weak_mat_tmp14;
    const s_t weak_mat_tmp16 = pow_2(gu[1]) + gu[4]*(gu[4] + s_t(2)) + pow_2(gu[7]);
    const s_t weak_mat_tmp17 = pow_2(gu[2]) + pow_2(gu[5]) + gu[8]*(gu[8] + s_t(2));
    const s_t weak_mat_tmp18 = weak_mat_tmp16 + weak_mat_tmp17;
    const s_t weak_mat_tmp19 = gu[1]*weak_mat_tmp5 + gu[3]*weak_mat_tmp3 + gu[6]*gu[7];
    const s_t weak_mat_tmp20 = gu[2]*weak_mat_tmp5 + gu[3]*gu[5] + gu[6]*weak_mat_tmp2;
    const s_t weak_mat_tmp21 = -weak_mat_tmp1 + weak_mat_tmp2*weak_mat_tmp3;
    const s_t weak_mat_tmp22 = gu[1]*weak_mat_tmp2 - gu[2]*gu[7];
    const s_t weak_mat_tmp23 = -weak_mat_tmp4;
    const s_t weak_mat_tmp24 = -gu[0]*weak_mat_tmp21 + gu[3]*weak_mat_tmp22 - gu[4]*weak_mat_tmp2 + gu[6]*weak_mat_tmp23 - gu[8] + weak_mat_tmp1;
    const s_t weak_mat_tmp25 = gu[0]*(gu[0] + s_t(2)) + pow_2(gu[3]) + pow_2(gu[6]);
    const s_t weak_mat_tmp26 = weak_mat_tmp18 + weak_mat_tmp25;
    const s_t weak_mat_tmp27 = gu[1]*gu[2] + gu[5]*weak_mat_tmp3 + gu[7]*weak_mat_tmp2;
    const s_t weak_mat_tmp28 = kappa*sfem_log1p(-weak_mat_tmp24) - (s_t(2) / s_t(3))*weak_mat_tmp11*weak_mat_tmp26 - (s_t(4) / s_t(3))*weak_mat_tmp13*(weak_mat_tmp16*weak_mat_tmp17 + weak_mat_tmp18*weak_mat_tmp25 - pow_2(weak_mat_tmp19) - pow_2(weak_mat_tmp20) + s_t(2)*weak_mat_tmp26 - pow_2(weak_mat_tmp27)) - weak_mat_tmp15*weak_mat_tmp24;
    const s_t weak_mat_tmp29 = weak_mat_tmp12*weak_mat_tmp28;
    const s_t weak_mat_tmp30 = weak_mat_tmp17 + weak_mat_tmp25;
    const s_t weak_mat_tmp31 = -s_t(2)*weak_mat_tmp11 + weak_mat_tmp12*weak_mat_tmp28 - s_t(4)*weak_mat_tmp13;
    const s_t weak_mat_tmp32 = weak_mat_tmp16 + weak_mat_tmp25;
    const s_t weak_mat_tmp33 = gu[2]*gu[6];
    const s_t material0 = weak_mat_tmp14*(-gu[1]*weak_mat_tmp19 - gu[2]*weak_mat_tmp20 + weak_mat_tmp18*weak_mat_tmp5) - weak_mat_tmp15*(-gu[0] + gu[4]*weak_mat_tmp2 - weak_mat_tmp0 - weak_mat_tmp1) + weak_mat_tmp21*weak_mat_tmp29;
    const s_t material1 = gu[1]*weak_mat_tmp15 + weak_mat_tmp14*(gu[1]*weak_mat_tmp30 - gu[2]*weak_mat_tmp27 - weak_mat_tmp19*weak_mat_tmp5) - weak_mat_tmp31*(gu[3]*weak_mat_tmp2 - gu[5]*gu[6]);
    const s_t material2 = gu[2]*weak_mat_tmp15 + weak_mat_tmp14*(-gu[1]*weak_mat_tmp27 + gu[2]*weak_mat_tmp32 - weak_mat_tmp20*weak_mat_tmp5) - weak_mat_tmp31*(-gu[3]*gu[7] + gu[6]*weak_mat_tmp3);
    const s_t material3 = gu[3]*weak_mat_tmp15 + weak_mat_tmp14*(gu[3]*weak_mat_tmp18 - gu[5]*weak_mat_tmp20 - weak_mat_tmp19*weak_mat_tmp3) - weak_mat_tmp22*weak_mat_tmp31;
    const s_t material4 = weak_mat_tmp14*(-gu[3]*weak_mat_tmp19 - gu[5]*weak_mat_tmp27 + weak_mat_tmp3*weak_mat_tmp30) - weak_mat_tmp15*(gu[0]*weak_mat_tmp2 - gu[4] + gu[8] - weak_mat_tmp33) + weak_mat_tmp29*(weak_mat_tmp2*weak_mat_tmp5 - weak_mat_tmp33);
    const s_t material5 = gu[5]*weak_mat_tmp15 + weak_mat_tmp14*(-gu[3]*weak_mat_tmp20 + gu[5]*weak_mat_tmp32 - weak_mat_tmp27*weak_mat_tmp3) - weak_mat_tmp31*(-gu[1]*gu[6] + gu[7]*weak_mat_tmp5);
    const s_t material6 = gu[6]*weak_mat_tmp15 + weak_mat_tmp14*(gu[6]*weak_mat_tmp18 - gu[7]*weak_mat_tmp19 - weak_mat_tmp2*weak_mat_tmp20) - weak_mat_tmp23*weak_mat_tmp31;
    const s_t material7 = gu[7]*weak_mat_tmp15 + weak_mat_tmp14*(-gu[6]*weak_mat_tmp19 + gu[7]*weak_mat_tmp30 - weak_mat_tmp2*weak_mat_tmp27) + weak_mat_tmp31*weak_mat_tmp6;
    const s_t material8 = weak_mat_tmp14*(-gu[6]*weak_mat_tmp20 - gu[7]*weak_mat_tmp27 + weak_mat_tmp2*weak_mat_tmp32) - weak_mat_tmp15*(gu[0]*weak_mat_tmp3 + gu[4] + weak_mat_tmp0 - weak_mat_tmp7) + weak_mat_tmp29*weak_mat_tmp8;
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3[0] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4[0] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5[0] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6[0] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7[0] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8[0] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[3 * NQ], out_streams, 1);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[6 * NQ], out_streams, 2);
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void modified_mooney_rivlin_d3_tensor_product_apply_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 3],
        const s_t *const RSTR h_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  s_t gu_ref_q[9 * NQ];
  s_t grad_h_ref_q[9 * NQ];
  s_t loperand_q[9 * NQ];
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 0, &gu_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 0, &grad_h_ref_q[0]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 1, &gu_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 1, &grad_h_ref_q[3 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, u_streams, 2, &gu_ref_q[6 * NQ]);
  tensor_gradient_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, h_streams, 2, &grad_h_ref_q[6 * NQ]);
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR gu_ref0 = &gu_ref_q[(3 * q)];
    const s_t *const RSTR gu_ref1 = &gu_ref_q[(3 * q + 1)];
    const s_t *const RSTR gu_ref2 = &gu_ref_q[(3 * q + 2)];
    const s_t *const RSTR gu_ref3 = &gu_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR gu_ref4 = &gu_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR gu_ref5 = &gu_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR gu_ref6 = &gu_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR gu_ref7 = &gu_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR gu_ref8 = &gu_ref_q[(3 * (2 * NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref0 = &grad_h_ref_q[(3 * q)];
    const s_t *const RSTR grad_h_ref1 = &grad_h_ref_q[(3 * q + 1)];
    const s_t *const RSTR grad_h_ref2 = &grad_h_ref_q[(3 * q + 2)];
    const s_t *const RSTR grad_h_ref3 = &grad_h_ref_q[(3 * (NQ + q))];
    const s_t *const RSTR grad_h_ref4 = &grad_h_ref_q[(3 * (NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref5 = &grad_h_ref_q[(3 * (NQ + q) + 2)];
    const s_t *const RSTR grad_h_ref6 = &grad_h_ref_q[(3 * (2 * NQ + q))];
    const s_t *const RSTR grad_h_ref7 = &grad_h_ref_q[(3 * (2 * NQ + q) + 1)];
    const s_t *const RSTR grad_h_ref8 = &grad_h_ref_q[(3 * (2 * NQ + q) + 2)];
    s_t *const RSTR loperand0 = &loperand_q[(3 * q)];
    s_t *const RSTR loperand1 = &loperand_q[(3 * q + 1)];
    s_t *const RSTR loperand2 = &loperand_q[(3 * q + 2)];
    s_t *const RSTR loperand3 = &loperand_q[(3 * (NQ + q))];
    s_t *const RSTR loperand4 = &loperand_q[(3 * (NQ + q) + 1)];
    s_t *const RSTR loperand5 = &loperand_q[(3 * (NQ + q) + 2)];
    s_t *const RSTR loperand6 = &loperand_q[(3 * (2 * NQ + q))];
    s_t *const RSTR loperand7 = &loperand_q[(3 * (2 * NQ + q) + 1)];
    s_t *const RSTR loperand8 = &loperand_q[(3 * (2 * NQ + q) + 2)];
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
      s_t gu[9];
      s_t trial_grad[9];
      const s_t idet = s_t(1) / det_value0;
      gu[0] = (gu_ref0[0] * adj_value0 + gu_ref1[0] * adj_value3 + gu_ref2[0] * adj_value6) * idet;
      trial_grad[0] = (grad_h_ref0[0] * adj_value0 + grad_h_ref1[0] * adj_value3 + grad_h_ref2[0] * adj_value6) * idet;
      gu[1] = (gu_ref0[0] * adj_value1 + gu_ref1[0] * adj_value4 + gu_ref2[0] * adj_value7) * idet;
      trial_grad[1] = (grad_h_ref0[0] * adj_value1 + grad_h_ref1[0] * adj_value4 + grad_h_ref2[0] * adj_value7) * idet;
      gu[2] = (gu_ref0[0] * adj_value2 + gu_ref1[0] * adj_value5 + gu_ref2[0] * adj_value8) * idet;
      trial_grad[2] = (grad_h_ref0[0] * adj_value2 + grad_h_ref1[0] * adj_value5 + grad_h_ref2[0] * adj_value8) * idet;
      gu[3] = (gu_ref3[0] * adj_value0 + gu_ref4[0] * adj_value3 + gu_ref5[0] * adj_value6) * idet;
      trial_grad[3] = (grad_h_ref3[0] * adj_value0 + grad_h_ref4[0] * adj_value3 + grad_h_ref5[0] * adj_value6) * idet;
      gu[4] = (gu_ref3[0] * adj_value1 + gu_ref4[0] * adj_value4 + gu_ref5[0] * adj_value7) * idet;
      trial_grad[4] = (grad_h_ref3[0] * adj_value1 + grad_h_ref4[0] * adj_value4 + grad_h_ref5[0] * adj_value7) * idet;
      gu[5] = (gu_ref3[0] * adj_value2 + gu_ref4[0] * adj_value5 + gu_ref5[0] * adj_value8) * idet;
      trial_grad[5] = (grad_h_ref3[0] * adj_value2 + grad_h_ref4[0] * adj_value5 + grad_h_ref5[0] * adj_value8) * idet;
      gu[6] = (gu_ref6[0] * adj_value0 + gu_ref7[0] * adj_value3 + gu_ref8[0] * adj_value6) * idet;
      trial_grad[6] = (grad_h_ref6[0] * adj_value0 + grad_h_ref7[0] * adj_value3 + grad_h_ref8[0] * adj_value6) * idet;
      gu[7] = (gu_ref6[0] * adj_value1 + gu_ref7[0] * adj_value4 + gu_ref8[0] * adj_value7) * idet;
      trial_grad[7] = (grad_h_ref6[0] * adj_value1 + grad_h_ref7[0] * adj_value4 + grad_h_ref8[0] * adj_value7) * idet;
      gu[8] = (gu_ref6[0] * adj_value2 + gu_ref7[0] * adj_value5 + gu_ref8[0] * adj_value8) * idet;
      trial_grad[8] = (grad_h_ref6[0] * adj_value2 + grad_h_ref7[0] * adj_value5 + grad_h_ref8[0] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = gu[5]*gu[7];
    const s_t weak_mat_tmp1 = gu[4] + s_t(1);
    const s_t weak_mat_tmp2 = gu[8] + s_t(1);
    const s_t weak_mat_tmp3 = weak_mat_tmp0 - weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp4 = -weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu[1]*gu[3];
    const s_t weak_mat_tmp6 = gu[2]*gu[6];
    const s_t weak_mat_tmp7 = gu[0] + s_t(1);
    const s_t weak_mat_tmp8 = gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] - weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp1*weak_mat_tmp2*weak_mat_tmp7 - weak_mat_tmp1*weak_mat_tmp6 - weak_mat_tmp2*weak_mat_tmp5;
    const s_t weak_mat_tmp9 = pow_m2(weak_mat_tmp8);
    const s_t weak_mat_tmp10 = kappa*weak_mat_tmp9;
    const s_t weak_mat_tmp11 = gu[0]*gu[4];
    const s_t weak_mat_tmp12 = gu[5]*gu[6];
    const s_t weak_mat_tmp13 = gu[3]*gu[7];
    const s_t weak_mat_tmp14 = sfem_log1p(gu[0]*gu[8] - gu[0]*weak_mat_tmp0 + gu[0] + gu[1]*weak_mat_tmp12 + gu[2]*weak_mat_tmp13 + gu[4]*gu[8] - gu[4]*weak_mat_tmp6 + gu[4] + gu[8]*weak_mat_tmp11 - gu[8]*weak_mat_tmp5 + gu[8] - weak_mat_tmp0 + weak_mat_tmp11 - weak_mat_tmp5 - weak_mat_tmp6);
    const s_t weak_mat_tmp15 = weak_mat_tmp10*weak_mat_tmp4;
    const s_t weak_mat_tmp16 = weak_mat_tmp14*weak_mat_tmp15;
    const s_t weak_mat_tmp17 = sfem_rcbrt(weak_mat_tmp8);
    const s_t weak_mat_tmp18 = pow_2(weak_mat_tmp17);
    const s_t weak_mat_tmp19 = s_t(2)*weak_mat_tmp18;
    const s_t weak_mat_tmp20 = weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp21 = ((s_t(2) / s_t(3)))*weak_mat_tmp0 - (s_t(2) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp22 = weak_mat_tmp18*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = pow_m1(weak_mat_tmp8);
    const s_t weak_mat_tmp24 = weak_mat_tmp23*weak_mat_tmp7;
    const s_t weak_mat_tmp25 = ((s_t(5) / s_t(3)))*weak_mat_tmp0 - (s_t(5) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp26 = pow_2(gu[3]);
    const s_t weak_mat_tmp27 = pow_2(gu[6]);
    const s_t weak_mat_tmp28 = pow_2(weak_mat_tmp7);
    const s_t weak_mat_tmp29 = weak_mat_tmp26 + weak_mat_tmp27 + weak_mat_tmp28;
    const s_t weak_mat_tmp30 = pow_2(gu[1]);
    const s_t weak_mat_tmp31 = pow_2(gu[7]);
    const s_t weak_mat_tmp32 = pow_2(weak_mat_tmp1);
    const s_t weak_mat_tmp33 = weak_mat_tmp30 + weak_mat_tmp31 + weak_mat_tmp32;
    const s_t weak_mat_tmp34 = pow_2(gu[2]);
    const s_t weak_mat_tmp35 = pow_2(gu[5]);
    const s_t weak_mat_tmp36 = pow_2(weak_mat_tmp2);
    const s_t weak_mat_tmp37 = weak_mat_tmp34 + weak_mat_tmp35 + weak_mat_tmp36;
    const s_t weak_mat_tmp38 = weak_mat_tmp29 + weak_mat_tmp33 + weak_mat_tmp37;
    const s_t weak_mat_tmp39 = weak_mat_tmp38*weak_mat_tmp9;
    const s_t weak_mat_tmp40 = weak_mat_tmp22*weak_mat_tmp39;
    const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp35;
    const s_t weak_mat_tmp42 = s_t(2)*weak_mat_tmp36;
    const s_t weak_mat_tmp43 = weak_mat_tmp41 + weak_mat_tmp42;
    const s_t weak_mat_tmp44 = s_t(2)*weak_mat_tmp31;
    const s_t weak_mat_tmp45 = s_t(2)*weak_mat_tmp32;
    const s_t weak_mat_tmp46 = weak_mat_tmp44 + weak_mat_tmp45;
    const s_t weak_mat_tmp47 = weak_mat_tmp17*weak_mat_tmp23;
    const s_t weak_mat_tmp48 = ((s_t(4) / s_t(3)))*weak_mat_tmp0 - (s_t(4) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp49 = gu[6]*gu[7];
    const s_t weak_mat_tmp50 = gu[1]*weak_mat_tmp7;
    const s_t weak_mat_tmp51 = gu[3]*weak_mat_tmp1;
    const s_t weak_mat_tmp52 = weak_mat_tmp49 + weak_mat_tmp50 + weak_mat_tmp51;
    const s_t weak_mat_tmp53 = s_t(2)*gu[1];
    const s_t weak_mat_tmp54 = gu[3]*gu[5];
    const s_t weak_mat_tmp55 = gu[2]*weak_mat_tmp7;
    const s_t weak_mat_tmp56 = gu[6]*weak_mat_tmp2;
    const s_t weak_mat_tmp57 = weak_mat_tmp54 + weak_mat_tmp55 + weak_mat_tmp56;
    const s_t weak_mat_tmp58 = s_t(2)*gu[2];
    const s_t weak_mat_tmp59 = s_t(2)*weak_mat_tmp7;
    const s_t weak_mat_tmp60 = weak_mat_tmp17*weak_mat_tmp9;
    const s_t weak_mat_tmp61 = weak_mat_tmp60*(-weak_mat_tmp29*weak_mat_tmp59 + s_t(2)*weak_mat_tmp38*weak_mat_tmp7 - weak_mat_tmp52*weak_mat_tmp53 - weak_mat_tmp57*weak_mat_tmp58);
    const s_t weak_mat_tmp62 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp63 = gu[1]*gu[2];
    const s_t weak_mat_tmp64 = gu[5]*weak_mat_tmp1;
    const s_t weak_mat_tmp65 = gu[7]*weak_mat_tmp2;
    const s_t weak_mat_tmp66 = weak_mat_tmp63 + weak_mat_tmp64 + weak_mat_tmp65;
    const s_t weak_mat_tmp67 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp29) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp33) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp37) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp38) - pow_2(weak_mat_tmp52) - pow_2(weak_mat_tmp57) - pow_2(weak_mat_tmp66);
    const s_t weak_mat_tmp68 = weak_mat_tmp17*weak_mat_tmp67/pow_3(weak_mat_tmp8);
    const s_t weak_mat_tmp69 = weak_mat_tmp48*weak_mat_tmp68;
    const s_t weak_mat_tmp70 = gu[3]*weak_mat_tmp2;
    const s_t weak_mat_tmp71 = -gu[5]*gu[6] + weak_mat_tmp70;
    const s_t weak_mat_tmp72 = -weak_mat_tmp71;
    const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp72;
    const s_t weak_mat_tmp74 = -(s_t(5) / s_t(3))*weak_mat_tmp12 + ((s_t(5) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp75 = weak_mat_tmp19*weak_mat_tmp21;
    const s_t weak_mat_tmp76 = gu[1]*weak_mat_tmp23;
    const s_t weak_mat_tmp77 = -(s_t(2) / s_t(3))*weak_mat_tmp12 + ((s_t(2) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp78 = weak_mat_tmp19*weak_mat_tmp24;
    const s_t weak_mat_tmp79 = weak_mat_tmp75*weak_mat_tmp76 + weak_mat_tmp77*weak_mat_tmp78;
    const s_t weak_mat_tmp80 = -(s_t(7) / s_t(3))*weak_mat_tmp12 + ((s_t(7) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp49;
    const s_t weak_mat_tmp82 = s_t(2)*weak_mat_tmp51;
    const s_t weak_mat_tmp83 = -(s_t(4) / s_t(3))*weak_mat_tmp12 + ((s_t(4) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp84 = s_t(2)*gu[1]*weak_mat_tmp38 - weak_mat_tmp33*weak_mat_tmp53 - weak_mat_tmp52*weak_mat_tmp59 - weak_mat_tmp58*weak_mat_tmp66;
    const s_t weak_mat_tmp85 = weak_mat_tmp48*weak_mat_tmp60;
    const s_t weak_mat_tmp86 = weak_mat_tmp47*(-weak_mat_tmp81 - weak_mat_tmp82) + weak_mat_tmp61*weak_mat_tmp83 + weak_mat_tmp84*weak_mat_tmp85;
    const s_t weak_mat_tmp87 = gu[6]*weak_mat_tmp1;
    const s_t weak_mat_tmp88 = weak_mat_tmp13 - weak_mat_tmp87;
    const s_t weak_mat_tmp89 = weak_mat_tmp15*weak_mat_tmp88;
    const s_t weak_mat_tmp90 = -weak_mat_tmp88;
    const s_t weak_mat_tmp91 = ((s_t(5) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp92 = weak_mat_tmp23*weak_mat_tmp75;
    const s_t weak_mat_tmp93 = ((s_t(2) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp94 = gu[2]*weak_mat_tmp92 + weak_mat_tmp78*weak_mat_tmp93;
    const s_t weak_mat_tmp95 = ((s_t(7) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp96 = s_t(2)*weak_mat_tmp54;
    const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp56;
    const s_t weak_mat_tmp98 = ((s_t(4) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp99 = s_t(2)*gu[2]*weak_mat_tmp38 - weak_mat_tmp37*weak_mat_tmp58 - weak_mat_tmp53*weak_mat_tmp66 - weak_mat_tmp57*weak_mat_tmp59;
    const s_t weak_mat_tmp100 = weak_mat_tmp47*(-weak_mat_tmp96 - weak_mat_tmp97) + weak_mat_tmp61*weak_mat_tmp98 + weak_mat_tmp85*weak_mat_tmp99;
    const s_t weak_mat_tmp101 = gu[1]*weak_mat_tmp2;
    const s_t weak_mat_tmp102 = -gu[2]*gu[7] + weak_mat_tmp101;
    const s_t weak_mat_tmp103 = -weak_mat_tmp102;
    const s_t weak_mat_tmp104 = weak_mat_tmp103*weak_mat_tmp15;
    const s_t weak_mat_tmp105 = gu[2]*gu[7];
    const s_t weak_mat_tmp106 = ((s_t(5) / s_t(3)))*weak_mat_tmp101 - (s_t(5) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp107 = ((s_t(2) / s_t(3)))*weak_mat_tmp101 - (s_t(2) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp108 = gu[3]*weak_mat_tmp92 + weak_mat_tmp107*weak_mat_tmp78;
    const s_t weak_mat_tmp109 = ((s_t(7) / s_t(3)))*weak_mat_tmp101 - (s_t(7) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp110 = gu[5]*weak_mat_tmp58;
    const s_t weak_mat_tmp111 = weak_mat_tmp1*weak_mat_tmp53;
    const s_t weak_mat_tmp112 = ((s_t(4) / s_t(3)))*weak_mat_tmp101 - (s_t(4) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp113 = s_t(2)*gu[3];
    const s_t weak_mat_tmp114 = s_t(2)*gu[5];
    const s_t weak_mat_tmp115 = s_t(2)*weak_mat_tmp1;
    const s_t weak_mat_tmp116 = s_t(2)*gu[3]*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp29 - weak_mat_tmp114*weak_mat_tmp57 - weak_mat_tmp115*weak_mat_tmp52;
    const s_t weak_mat_tmp117 = weak_mat_tmp112*weak_mat_tmp61 + weak_mat_tmp116*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp111);
    const s_t weak_mat_tmp118 = gu[1]*gu[5];
    const s_t weak_mat_tmp119 = gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp120 = weak_mat_tmp118 - weak_mat_tmp119;
    const s_t weak_mat_tmp121 = weak_mat_tmp120*weak_mat_tmp15;
    const s_t weak_mat_tmp122 = -weak_mat_tmp120;
    const s_t weak_mat_tmp123 = ((s_t(5) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp124 = ((s_t(2) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp125 = gu[6]*weak_mat_tmp92 + weak_mat_tmp124*weak_mat_tmp78;
    const s_t weak_mat_tmp126 = ((s_t(7) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp127 = gu[7]*weak_mat_tmp53;
    const s_t weak_mat_tmp128 = weak_mat_tmp2*weak_mat_tmp58;
    const s_t weak_mat_tmp129 = ((s_t(4) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp130 = s_t(2)*gu[6];
    const s_t weak_mat_tmp131 = s_t(2)*gu[7];
    const s_t weak_mat_tmp132 = s_t(2)*weak_mat_tmp2;
    const s_t weak_mat_tmp133 = s_t(2)*gu[6]*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp29 - weak_mat_tmp131*weak_mat_tmp52 - weak_mat_tmp132*weak_mat_tmp57;
    const s_t weak_mat_tmp134 = weak_mat_tmp129*weak_mat_tmp61 + weak_mat_tmp133*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp128);
    const s_t weak_mat_tmp135 = gu[1]*gu[6];
    const s_t weak_mat_tmp136 = ((s_t(5) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp137 = ((s_t(2) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp138 = gu[7]*weak_mat_tmp23;
    const s_t weak_mat_tmp139 = ((s_t(2) / s_t(3)))*weak_mat_tmp38;
    const s_t weak_mat_tmp140 = weak_mat_tmp139*weak_mat_tmp18;
    const s_t weak_mat_tmp141 = weak_mat_tmp138*weak_mat_tmp140;
    const s_t weak_mat_tmp142 = gu[5]*weak_mat_tmp92 + weak_mat_tmp137*weak_mat_tmp78 + weak_mat_tmp141;
    const s_t weak_mat_tmp143 = ((s_t(7) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp144 = gu[2]*gu[3];
    const s_t weak_mat_tmp145 = ((s_t(4) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp146 = s_t(2)*gu[5]*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp57 - weak_mat_tmp114*weak_mat_tmp37 - weak_mat_tmp115*weak_mat_tmp66;
    const s_t weak_mat_tmp147 = ((s_t(4) / s_t(3)))*weak_mat_tmp60*weak_mat_tmp67;
    const s_t weak_mat_tmp148 = gu[7]*weak_mat_tmp147;
    const s_t weak_mat_tmp149 = weak_mat_tmp145*weak_mat_tmp61 + weak_mat_tmp146*weak_mat_tmp85 + weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*gu[5]*weak_mat_tmp7 - s_t(2)*weak_mat_tmp144);
    const s_t weak_mat_tmp150 = gu[7]*weak_mat_tmp7;
    const s_t weak_mat_tmp151 = weak_mat_tmp135 - weak_mat_tmp150;
    const s_t weak_mat_tmp152 = -weak_mat_tmp151;
    const s_t weak_mat_tmp153 = kappa*weak_mat_tmp14;
    const s_t weak_mat_tmp154 = weak_mat_tmp153*weak_mat_tmp23;
    const s_t weak_mat_tmp155 = gu[7]*weak_mat_tmp154;
    const s_t weak_mat_tmp156 = weak_mat_tmp15*weak_mat_tmp151 - weak_mat_tmp155;
    const s_t weak_mat_tmp157 = ((s_t(5) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp158 = ((s_t(2) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp159 = weak_mat_tmp140*weak_mat_tmp23;
    const s_t weak_mat_tmp160 = gu[5]*weak_mat_tmp159;
    const s_t weak_mat_tmp161 = gu[7]*weak_mat_tmp92 + weak_mat_tmp158*weak_mat_tmp78 + weak_mat_tmp160;
    const s_t weak_mat_tmp162 = ((s_t(7) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp163 = ((s_t(4) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp164 = s_t(2)*gu[7]*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp52 - weak_mat_tmp131*weak_mat_tmp33 - weak_mat_tmp132*weak_mat_tmp66;
    const s_t weak_mat_tmp165 = gu[5]*weak_mat_tmp147;
    const s_t weak_mat_tmp166 = weak_mat_tmp163*weak_mat_tmp61 + weak_mat_tmp164*weak_mat_tmp85 + weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*gu[7]*weak_mat_tmp7 - s_t(2)*weak_mat_tmp135);
    const s_t weak_mat_tmp167 = gu[5]*weak_mat_tmp7;
    const s_t weak_mat_tmp168 = weak_mat_tmp144 - weak_mat_tmp167;
    const s_t weak_mat_tmp169 = -weak_mat_tmp168;
    const s_t weak_mat_tmp170 = gu[5]*weak_mat_tmp154;
    const s_t weak_mat_tmp171 = weak_mat_tmp15*weak_mat_tmp168 - weak_mat_tmp170;
    const s_t weak_mat_tmp172 = weak_mat_tmp2*weak_mat_tmp7;
    const s_t weak_mat_tmp173 = -(s_t(5) / s_t(3))*weak_mat_tmp172 + ((s_t(5) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp174 = -(s_t(2) / s_t(3))*weak_mat_tmp172 + ((s_t(2) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp175 = weak_mat_tmp2*weak_mat_tmp23;
    const s_t weak_mat_tmp176 = weak_mat_tmp175*weak_mat_tmp18;
    const s_t weak_mat_tmp177 = weak_mat_tmp139*weak_mat_tmp176;
    const s_t weak_mat_tmp178 = weak_mat_tmp1*weak_mat_tmp92 + weak_mat_tmp174*weak_mat_tmp78 - weak_mat_tmp177;
    const s_t weak_mat_tmp179 = -(s_t(7) / s_t(3))*weak_mat_tmp172 + ((s_t(7) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp180 = -(s_t(4) / s_t(3))*weak_mat_tmp172 + ((s_t(4) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp181 = s_t(2)*weak_mat_tmp1*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp52 - weak_mat_tmp114*weak_mat_tmp66 - weak_mat_tmp115*weak_mat_tmp33;
    const s_t weak_mat_tmp182 = weak_mat_tmp147*weak_mat_tmp2;
    const s_t weak_mat_tmp183 = weak_mat_tmp180*weak_mat_tmp61 + weak_mat_tmp181*weak_mat_tmp85 - weak_mat_tmp182 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp1*weak_mat_tmp7 - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp184 = -weak_mat_tmp2*weak_mat_tmp7 + weak_mat_tmp6;
    const s_t weak_mat_tmp185 = weak_mat_tmp153*weak_mat_tmp175;
    const s_t weak_mat_tmp186 = -weak_mat_tmp184;
    const s_t weak_mat_tmp187 = weak_mat_tmp15*weak_mat_tmp186 + weak_mat_tmp185;
    const s_t weak_mat_tmp188 = weak_mat_tmp1*weak_mat_tmp7;
    const s_t weak_mat_tmp189 = -(s_t(5) / s_t(3))*weak_mat_tmp188 + ((s_t(5) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp190 = -(s_t(2) / s_t(3))*weak_mat_tmp188 + ((s_t(2) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp191 = weak_mat_tmp1*weak_mat_tmp159;
    const s_t weak_mat_tmp192 = weak_mat_tmp175*weak_mat_tmp75 + weak_mat_tmp190*weak_mat_tmp78 - weak_mat_tmp191;
    const s_t weak_mat_tmp193 = -(s_t(7) / s_t(3))*weak_mat_tmp188 + ((s_t(7) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp194 = -(s_t(4) / s_t(3))*weak_mat_tmp188 + ((s_t(4) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp195 = -weak_mat_tmp130*weak_mat_tmp57 - weak_mat_tmp131*weak_mat_tmp66 - weak_mat_tmp132*weak_mat_tmp37 + s_t(2)*weak_mat_tmp2*weak_mat_tmp38;
    const s_t weak_mat_tmp196 = weak_mat_tmp1*weak_mat_tmp147;
    const s_t weak_mat_tmp197 = weak_mat_tmp194*weak_mat_tmp61 + weak_mat_tmp195*weak_mat_tmp85 - weak_mat_tmp196 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp2*weak_mat_tmp7 - s_t(2)*weak_mat_tmp6);
    const s_t weak_mat_tmp198 = -weak_mat_tmp1*weak_mat_tmp7 + weak_mat_tmp5;
    const s_t weak_mat_tmp199 = weak_mat_tmp1*weak_mat_tmp154;
    const s_t weak_mat_tmp200 = -weak_mat_tmp198;
    const s_t weak_mat_tmp201 = weak_mat_tmp15*weak_mat_tmp200 + weak_mat_tmp199;
    const s_t weak_mat_tmp202 = weak_mat_tmp10*weak_mat_tmp72;
    const s_t weak_mat_tmp203 = weak_mat_tmp14*weak_mat_tmp202;
    const s_t weak_mat_tmp204 = weak_mat_tmp18*weak_mat_tmp77;
    const s_t weak_mat_tmp205 = weak_mat_tmp204*weak_mat_tmp39;
    const s_t weak_mat_tmp206 = s_t(2)*weak_mat_tmp26;
    const s_t weak_mat_tmp207 = s_t(2)*weak_mat_tmp27;
    const s_t weak_mat_tmp208 = weak_mat_tmp206 + weak_mat_tmp207;
    const s_t weak_mat_tmp209 = weak_mat_tmp60*weak_mat_tmp84;
    const s_t weak_mat_tmp210 = weak_mat_tmp68*weak_mat_tmp83;
    const s_t weak_mat_tmp211 = weak_mat_tmp202*weak_mat_tmp88;
    const s_t weak_mat_tmp212 = weak_mat_tmp19*weak_mat_tmp76;
    const s_t weak_mat_tmp213 = weak_mat_tmp19*weak_mat_tmp77;
    const s_t weak_mat_tmp214 = gu[2]*weak_mat_tmp23;
    const s_t weak_mat_tmp215 = weak_mat_tmp212*weak_mat_tmp93 + weak_mat_tmp213*weak_mat_tmp214;
    const s_t weak_mat_tmp216 = s_t(2)*weak_mat_tmp64;
    const s_t weak_mat_tmp217 = s_t(2)*weak_mat_tmp65;
    const s_t weak_mat_tmp218 = weak_mat_tmp60*weak_mat_tmp83;
    const s_t weak_mat_tmp219 = weak_mat_tmp209*weak_mat_tmp98 + weak_mat_tmp218*weak_mat_tmp99 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp217);
    const s_t weak_mat_tmp220 = weak_mat_tmp168*weak_mat_tmp202;
    const s_t weak_mat_tmp221 = weak_mat_tmp138*weak_mat_tmp213 + weak_mat_tmp158*weak_mat_tmp212;
    const s_t weak_mat_tmp222 = gu[6]*weak_mat_tmp59;
    const s_t weak_mat_tmp223 = weak_mat_tmp163*weak_mat_tmp209 + weak_mat_tmp164*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp128 - weak_mat_tmp222);
    const s_t weak_mat_tmp224 = weak_mat_tmp186*weak_mat_tmp202;
    const s_t weak_mat_tmp225 = weak_mat_tmp213*weak_mat_tmp23;
    const s_t weak_mat_tmp226 = weak_mat_tmp1*weak_mat_tmp225 + weak_mat_tmp174*weak_mat_tmp212;
    const s_t weak_mat_tmp227 = gu[3]*weak_mat_tmp59;
    const s_t weak_mat_tmp228 = weak_mat_tmp180*weak_mat_tmp209 + weak_mat_tmp181*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp227);
    const s_t weak_mat_tmp229 = gu[6]*weak_mat_tmp159;
    const s_t weak_mat_tmp230 = gu[5]*weak_mat_tmp225 + weak_mat_tmp137*weak_mat_tmp212 - weak_mat_tmp229;
    const s_t weak_mat_tmp231 = gu[6]*weak_mat_tmp147;
    const s_t weak_mat_tmp232 = weak_mat_tmp145*weak_mat_tmp209 + weak_mat_tmp146*weak_mat_tmp218 - weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp118 - s_t(2)*weak_mat_tmp119);
    const s_t weak_mat_tmp233 = gu[6]*weak_mat_tmp154;
    const s_t weak_mat_tmp234 = weak_mat_tmp151*weak_mat_tmp202 + weak_mat_tmp233;
    const s_t weak_mat_tmp235 = gu[6]*weak_mat_tmp225 + weak_mat_tmp124*weak_mat_tmp212 - weak_mat_tmp160;
    const s_t weak_mat_tmp236 = weak_mat_tmp129*weak_mat_tmp209 + weak_mat_tmp133*weak_mat_tmp218 - weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp135 - s_t(2)*weak_mat_tmp150);
    const s_t weak_mat_tmp237 = weak_mat_tmp120*weak_mat_tmp202 + weak_mat_tmp170;
    const s_t weak_mat_tmp238 = gu[3]*weak_mat_tmp225 + weak_mat_tmp107*weak_mat_tmp212 + weak_mat_tmp177;
    const s_t weak_mat_tmp239 = weak_mat_tmp112*weak_mat_tmp209 + weak_mat_tmp116*weak_mat_tmp218 + weak_mat_tmp182 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp188 + s_t(4)*weak_mat_tmp5);
    const s_t weak_mat_tmp240 = weak_mat_tmp103*weak_mat_tmp202 - weak_mat_tmp185;
    const s_t weak_mat_tmp241 = gu[3]*weak_mat_tmp159;
    const s_t weak_mat_tmp242 = weak_mat_tmp175*weak_mat_tmp213 + weak_mat_tmp190*weak_mat_tmp212 + weak_mat_tmp241;
    const s_t weak_mat_tmp243 = gu[3]*weak_mat_tmp147;
    const s_t weak_mat_tmp244 = weak_mat_tmp194*weak_mat_tmp209 + weak_mat_tmp195*weak_mat_tmp218 + weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp101 - s_t(2)*weak_mat_tmp105);
    const s_t weak_mat_tmp245 = gu[3]*weak_mat_tmp154;
    const s_t weak_mat_tmp246 = weak_mat_tmp200*weak_mat_tmp202 - weak_mat_tmp245;
    const s_t weak_mat_tmp247 = weak_mat_tmp10*weak_mat_tmp88;
    const s_t weak_mat_tmp248 = weak_mat_tmp14*weak_mat_tmp247;
    const s_t weak_mat_tmp249 = weak_mat_tmp18*weak_mat_tmp93;
    const s_t weak_mat_tmp250 = weak_mat_tmp249*weak_mat_tmp39;
    const s_t weak_mat_tmp251 = weak_mat_tmp60*weak_mat_tmp99;
    const s_t weak_mat_tmp252 = weak_mat_tmp68*weak_mat_tmp98;
    const s_t weak_mat_tmp253 = weak_mat_tmp151*weak_mat_tmp247;
    const s_t weak_mat_tmp254 = weak_mat_tmp19*weak_mat_tmp214;
    const s_t weak_mat_tmp255 = weak_mat_tmp19*weak_mat_tmp93;
    const s_t weak_mat_tmp256 = weak_mat_tmp23*weak_mat_tmp255;
    const s_t weak_mat_tmp257 = gu[5]*weak_mat_tmp256 + weak_mat_tmp137*weak_mat_tmp254;
    const s_t weak_mat_tmp258 = weak_mat_tmp60*weak_mat_tmp98;
    const s_t weak_mat_tmp259 = weak_mat_tmp145*weak_mat_tmp251 + weak_mat_tmp146*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp111 - weak_mat_tmp227);
    const s_t weak_mat_tmp260 = weak_mat_tmp200*weak_mat_tmp247;
    const s_t weak_mat_tmp261 = weak_mat_tmp175*weak_mat_tmp255 + weak_mat_tmp190*weak_mat_tmp254;
    const s_t weak_mat_tmp262 = weak_mat_tmp194*weak_mat_tmp251 + weak_mat_tmp195*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp222);
    const s_t weak_mat_tmp263 = gu[3]*weak_mat_tmp23;
    const s_t weak_mat_tmp264 = weak_mat_tmp107*weak_mat_tmp254 - weak_mat_tmp141 + weak_mat_tmp255*weak_mat_tmp263;
    const s_t weak_mat_tmp265 = weak_mat_tmp112*weak_mat_tmp251 + weak_mat_tmp116*weak_mat_tmp258 - weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp144 - s_t(2)*weak_mat_tmp167);
    const s_t weak_mat_tmp266 = weak_mat_tmp103*weak_mat_tmp247 + weak_mat_tmp155;
    const s_t weak_mat_tmp267 = weak_mat_tmp138*weak_mat_tmp255 + weak_mat_tmp158*weak_mat_tmp254 - weak_mat_tmp241;
    const s_t weak_mat_tmp268 = weak_mat_tmp163*weak_mat_tmp251 + weak_mat_tmp164*weak_mat_tmp258 - weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*gu[2]*gu[7] - s_t(2)*weak_mat_tmp101);
    const s_t weak_mat_tmp269 = weak_mat_tmp168*weak_mat_tmp247 + weak_mat_tmp245;
    const s_t weak_mat_tmp270 = gu[6]*weak_mat_tmp256 + weak_mat_tmp124*weak_mat_tmp254 + weak_mat_tmp191;
    const s_t weak_mat_tmp271 = weak_mat_tmp129*weak_mat_tmp251 + weak_mat_tmp133*weak_mat_tmp258 + weak_mat_tmp196 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp172 + s_t(4)*weak_mat_tmp6);
    const s_t weak_mat_tmp272 = weak_mat_tmp120*weak_mat_tmp247 - weak_mat_tmp199;
    const s_t weak_mat_tmp273 = weak_mat_tmp1*weak_mat_tmp256 + weak_mat_tmp174*weak_mat_tmp254 + weak_mat_tmp229;
    const s_t weak_mat_tmp274 = weak_mat_tmp180*weak_mat_tmp251 + weak_mat_tmp181*weak_mat_tmp258 + weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*gu[2]*weak_mat_tmp1 - s_t(2)*weak_mat_tmp118);
    const s_t weak_mat_tmp275 = weak_mat_tmp186*weak_mat_tmp247 - weak_mat_tmp233;
    const s_t weak_mat_tmp276 = weak_mat_tmp10*weak_mat_tmp103;
    const s_t weak_mat_tmp277 = weak_mat_tmp14*weak_mat_tmp276;
    const s_t weak_mat_tmp278 = weak_mat_tmp107*weak_mat_tmp18;
    const s_t weak_mat_tmp279 = weak_mat_tmp278*weak_mat_tmp39;
    const s_t weak_mat_tmp280 = s_t(2)*weak_mat_tmp34;
    const s_t weak_mat_tmp281 = weak_mat_tmp280 + weak_mat_tmp42;
    const s_t weak_mat_tmp282 = s_t(2)*weak_mat_tmp30;
    const s_t weak_mat_tmp283 = weak_mat_tmp282 + weak_mat_tmp44;
    const s_t weak_mat_tmp284 = weak_mat_tmp112*weak_mat_tmp60;
    const s_t weak_mat_tmp285 = weak_mat_tmp112*weak_mat_tmp68;
    const s_t weak_mat_tmp286 = weak_mat_tmp151*weak_mat_tmp276;
    const s_t weak_mat_tmp287 = weak_mat_tmp19*weak_mat_tmp263;
    const s_t weak_mat_tmp288 = weak_mat_tmp107*weak_mat_tmp19;
    const s_t weak_mat_tmp289 = weak_mat_tmp23*weak_mat_tmp288;
    const s_t weak_mat_tmp290 = gu[5]*weak_mat_tmp289 + weak_mat_tmp137*weak_mat_tmp287;
    const s_t weak_mat_tmp291 = s_t(2)*weak_mat_tmp55;
    const s_t weak_mat_tmp292 = weak_mat_tmp116*weak_mat_tmp60;
    const s_t weak_mat_tmp293 = weak_mat_tmp145*weak_mat_tmp292 + weak_mat_tmp146*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp97);
    const s_t weak_mat_tmp294 = weak_mat_tmp120*weak_mat_tmp276;
    const s_t weak_mat_tmp295 = gu[6]*weak_mat_tmp289 + weak_mat_tmp124*weak_mat_tmp287;
    const s_t weak_mat_tmp296 = weak_mat_tmp114*weak_mat_tmp2;
    const s_t weak_mat_tmp297 = gu[7]*weak_mat_tmp115;
    const s_t weak_mat_tmp298 = weak_mat_tmp129*weak_mat_tmp292 + weak_mat_tmp133*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp297);
    const s_t weak_mat_tmp299 = weak_mat_tmp186*weak_mat_tmp276;
    const s_t weak_mat_tmp300 = weak_mat_tmp1*weak_mat_tmp23;
    const s_t weak_mat_tmp301 = weak_mat_tmp174*weak_mat_tmp287 + weak_mat_tmp288*weak_mat_tmp300;
    const s_t weak_mat_tmp302 = s_t(2)*weak_mat_tmp50;
    const s_t weak_mat_tmp303 = weak_mat_tmp180*weak_mat_tmp292 + weak_mat_tmp181*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp81);
    const s_t weak_mat_tmp304 = gu[2]*weak_mat_tmp159;
    const s_t weak_mat_tmp305 = weak_mat_tmp138*weak_mat_tmp288 + weak_mat_tmp158*weak_mat_tmp287 - weak_mat_tmp304;
    const s_t weak_mat_tmp306 = gu[2]*weak_mat_tmp147;
    const s_t weak_mat_tmp307 = weak_mat_tmp163*weak_mat_tmp292 + weak_mat_tmp164*weak_mat_tmp284 - weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp13 - s_t(2)*weak_mat_tmp87);
    const s_t weak_mat_tmp308 = gu[2]*weak_mat_tmp154;
    const s_t weak_mat_tmp309 = weak_mat_tmp168*weak_mat_tmp276 + weak_mat_tmp308;
    const s_t weak_mat_tmp310 = weak_mat_tmp140*weak_mat_tmp76;
    const s_t weak_mat_tmp311 = weak_mat_tmp175*weak_mat_tmp288 + weak_mat_tmp190*weak_mat_tmp287 + weak_mat_tmp310;
    const s_t weak_mat_tmp312 = gu[1]*weak_mat_tmp147;
    const s_t weak_mat_tmp313 = weak_mat_tmp194*weak_mat_tmp292 + weak_mat_tmp195*weak_mat_tmp284 + weak_mat_tmp312 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp12 + s_t(4)*weak_mat_tmp70);
    const s_t weak_mat_tmp314 = gu[1]*weak_mat_tmp154;
    const s_t weak_mat_tmp315 = weak_mat_tmp200*weak_mat_tmp276 - weak_mat_tmp314;
    const s_t weak_mat_tmp316 = weak_mat_tmp10*weak_mat_tmp186;
    const s_t weak_mat_tmp317 = weak_mat_tmp14*weak_mat_tmp316;
    const s_t weak_mat_tmp318 = weak_mat_tmp174*weak_mat_tmp18;
    const s_t weak_mat_tmp319 = weak_mat_tmp318*weak_mat_tmp39;
    const s_t weak_mat_tmp320 = s_t(2)*weak_mat_tmp28;
    const s_t weak_mat_tmp321 = weak_mat_tmp207 + weak_mat_tmp320;
    const s_t weak_mat_tmp322 = weak_mat_tmp181*weak_mat_tmp60;
    const s_t weak_mat_tmp323 = weak_mat_tmp180*weak_mat_tmp68;
    const s_t weak_mat_tmp324 = weak_mat_tmp151*weak_mat_tmp316;
    const s_t weak_mat_tmp325 = weak_mat_tmp174*weak_mat_tmp19;
    const s_t weak_mat_tmp326 = gu[5]*weak_mat_tmp23;
    const s_t weak_mat_tmp327 = weak_mat_tmp19*weak_mat_tmp300;
    const s_t weak_mat_tmp328 = weak_mat_tmp137*weak_mat_tmp327 + weak_mat_tmp325*weak_mat_tmp326;
    const s_t weak_mat_tmp329 = s_t(2)*weak_mat_tmp63;
    const s_t weak_mat_tmp330 = weak_mat_tmp180*weak_mat_tmp60;
    const s_t weak_mat_tmp331 = weak_mat_tmp145*weak_mat_tmp322 + weak_mat_tmp146*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp217 - weak_mat_tmp329);
    const s_t weak_mat_tmp332 = weak_mat_tmp168*weak_mat_tmp316;
    const s_t weak_mat_tmp333 = weak_mat_tmp138*weak_mat_tmp325 + weak_mat_tmp158*weak_mat_tmp327;
    const s_t weak_mat_tmp334 = gu[6]*weak_mat_tmp113;
    const s_t weak_mat_tmp335 = weak_mat_tmp163*weak_mat_tmp322 + weak_mat_tmp164*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp334);
    const s_t weak_mat_tmp336 = gu[6]*weak_mat_tmp23;
    const s_t weak_mat_tmp337 = weak_mat_tmp124*weak_mat_tmp327 + weak_mat_tmp304 + weak_mat_tmp325*weak_mat_tmp336;
    const s_t weak_mat_tmp338 = weak_mat_tmp129*weak_mat_tmp322 + weak_mat_tmp133*weak_mat_tmp330 + weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*gu[6]*weak_mat_tmp1 - s_t(2)*weak_mat_tmp13);
    const s_t weak_mat_tmp339 = weak_mat_tmp120*weak_mat_tmp316 - weak_mat_tmp308;
    const s_t weak_mat_tmp340 = weak_mat_tmp140*weak_mat_tmp24;
    const s_t weak_mat_tmp341 = weak_mat_tmp175*weak_mat_tmp325 + weak_mat_tmp190*weak_mat_tmp327 - weak_mat_tmp340;
    const s_t weak_mat_tmp342 = weak_mat_tmp147*weak_mat_tmp7;
    const s_t weak_mat_tmp343 = weak_mat_tmp194*weak_mat_tmp322 + weak_mat_tmp195*weak_mat_tmp330 - weak_mat_tmp342 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp0 + s_t(4)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp344 = weak_mat_tmp154*weak_mat_tmp7;
    const s_t weak_mat_tmp345 = weak_mat_tmp200*weak_mat_tmp316 + weak_mat_tmp344;
    const s_t weak_mat_tmp346 = weak_mat_tmp10*weak_mat_tmp151;
    const s_t weak_mat_tmp347 = weak_mat_tmp14*weak_mat_tmp346;
    const s_t weak_mat_tmp348 = weak_mat_tmp137*weak_mat_tmp18;
    const s_t weak_mat_tmp349 = weak_mat_tmp348*weak_mat_tmp39;
    const s_t weak_mat_tmp350 = weak_mat_tmp146*weak_mat_tmp60;
    const s_t weak_mat_tmp351 = weak_mat_tmp145*weak_mat_tmp68;
    const s_t weak_mat_tmp352 = weak_mat_tmp200*weak_mat_tmp346;
    const s_t weak_mat_tmp353 = weak_mat_tmp19*weak_mat_tmp326;
    const s_t weak_mat_tmp354 = weak_mat_tmp137*weak_mat_tmp19;
    const s_t weak_mat_tmp355 = weak_mat_tmp175*weak_mat_tmp354 + weak_mat_tmp190*weak_mat_tmp353;
    const s_t weak_mat_tmp356 = weak_mat_tmp145*weak_mat_tmp60;
    const s_t weak_mat_tmp357 = weak_mat_tmp194*weak_mat_tmp350 + weak_mat_tmp195*weak_mat_tmp356 + weak_mat_tmp47*(-weak_mat_tmp297 - weak_mat_tmp334);
    const s_t weak_mat_tmp358 = weak_mat_tmp124*weak_mat_tmp353 - weak_mat_tmp310 + weak_mat_tmp336*weak_mat_tmp354;
    const s_t weak_mat_tmp359 = weak_mat_tmp129*weak_mat_tmp350 + weak_mat_tmp133*weak_mat_tmp356 - weak_mat_tmp312 + weak_mat_tmp47*(s_t(4)*gu[5]*gu[6] - s_t(2)*weak_mat_tmp70);
    const s_t weak_mat_tmp360 = weak_mat_tmp120*weak_mat_tmp346 + weak_mat_tmp314;
    const s_t weak_mat_tmp361 = weak_mat_tmp138*weak_mat_tmp354 + weak_mat_tmp158*weak_mat_tmp353 + weak_mat_tmp340;
    const s_t weak_mat_tmp362 = weak_mat_tmp163*weak_mat_tmp350 + weak_mat_tmp164*weak_mat_tmp356 + weak_mat_tmp342 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp0 - s_t(2)*weak_mat_tmp20);
    const s_t weak_mat_tmp363 = weak_mat_tmp168*weak_mat_tmp346 - weak_mat_tmp344;
    const s_t weak_mat_tmp364 = weak_mat_tmp10*weak_mat_tmp120;
    const s_t weak_mat_tmp365 = weak_mat_tmp14*weak_mat_tmp364;
    const s_t weak_mat_tmp366 = weak_mat_tmp124*weak_mat_tmp18;
    const s_t weak_mat_tmp367 = weak_mat_tmp366*weak_mat_tmp39;
    const s_t weak_mat_tmp368 = weak_mat_tmp280 + weak_mat_tmp41;
    const s_t weak_mat_tmp369 = weak_mat_tmp282 + weak_mat_tmp45;
    const s_t weak_mat_tmp370 = weak_mat_tmp129*weak_mat_tmp60;
    const s_t weak_mat_tmp371 = weak_mat_tmp129*weak_mat_tmp68;
    const s_t weak_mat_tmp372 = weak_mat_tmp168*weak_mat_tmp364;
    const s_t weak_mat_tmp373 = weak_mat_tmp19*weak_mat_tmp336;
    const s_t weak_mat_tmp374 = weak_mat_tmp124*weak_mat_tmp19;
    const s_t weak_mat_tmp375 = weak_mat_tmp138*weak_mat_tmp374 + weak_mat_tmp158*weak_mat_tmp373;
    const s_t weak_mat_tmp376 = weak_mat_tmp133*weak_mat_tmp60;
    const s_t weak_mat_tmp377 = weak_mat_tmp163*weak_mat_tmp376 + weak_mat_tmp164*weak_mat_tmp370 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp82);
    const s_t weak_mat_tmp378 = weak_mat_tmp200*weak_mat_tmp364;
    const s_t weak_mat_tmp379 = weak_mat_tmp175*weak_mat_tmp374 + weak_mat_tmp190*weak_mat_tmp373;
    const s_t weak_mat_tmp380 = weak_mat_tmp194*weak_mat_tmp376 + weak_mat_tmp195*weak_mat_tmp370 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp96);
    const s_t weak_mat_tmp381 = weak_mat_tmp10*weak_mat_tmp168;
    const s_t weak_mat_tmp382 = weak_mat_tmp14*weak_mat_tmp381;
    const s_t weak_mat_tmp383 = weak_mat_tmp158*weak_mat_tmp18;
    const s_t weak_mat_tmp384 = weak_mat_tmp383*weak_mat_tmp39;
    const s_t weak_mat_tmp385 = weak_mat_tmp206 + weak_mat_tmp320;
    const s_t weak_mat_tmp386 = weak_mat_tmp163*weak_mat_tmp60;
    const s_t weak_mat_tmp387 = weak_mat_tmp163*weak_mat_tmp68;
    const s_t weak_mat_tmp388 = weak_mat_tmp200*weak_mat_tmp381;
    const s_t weak_mat_tmp389 = weak_mat_tmp138*weak_mat_tmp19*weak_mat_tmp190 + weak_mat_tmp158*weak_mat_tmp175*weak_mat_tmp19;
    const s_t weak_mat_tmp390 = weak_mat_tmp194*weak_mat_tmp60;
    const s_t weak_mat_tmp391 = weak_mat_tmp164*weak_mat_tmp390 + weak_mat_tmp195*weak_mat_tmp386 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp329);
    const s_t weak_mat_tmp392 = weak_mat_tmp10*weak_mat_tmp14*weak_mat_tmp200;
    const s_t weak_mat_tmp393 = weak_mat_tmp18*weak_mat_tmp190*weak_mat_tmp39;
    const s_t weak_mat_tmp394 = weak_mat_tmp194*weak_mat_tmp68;
    const s_t material0 = trial_grad[0]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp22*weak_mat_tmp24 + weak_mat_tmp25*weak_mat_tmp40) + c2*(weak_mat_tmp47*(weak_mat_tmp43 + weak_mat_tmp46) + s_t(2)*weak_mat_tmp48*weak_mat_tmp61 + weak_mat_tmp62*weak_mat_tmp69) + weak_mat_tmp10*pow_2(weak_mat_tmp4) + weak_mat_tmp16*weak_mat_tmp3) + trial_grad[1]*(c1*(weak_mat_tmp40*weak_mat_tmp74 + weak_mat_tmp79) + c2*(weak_mat_tmp69*weak_mat_tmp80 + weak_mat_tmp86) + weak_mat_tmp16*weak_mat_tmp71 + weak_mat_tmp73) + trial_grad[2]*(c1*(weak_mat_tmp40*weak_mat_tmp91 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp69*weak_mat_tmp95) + weak_mat_tmp16*weak_mat_tmp90 + weak_mat_tmp89) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp40 + weak_mat_tmp108) + c2*(weak_mat_tmp109*weak_mat_tmp69 + weak_mat_tmp117) + weak_mat_tmp102*weak_mat_tmp16 + weak_mat_tmp104) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp40 + weak_mat_tmp178) + c2*(weak_mat_tmp179*weak_mat_tmp69 + weak_mat_tmp183) + weak_mat_tmp16*weak_mat_tmp184 + weak_mat_tmp187) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp40 + weak_mat_tmp142) + c2*(weak_mat_tmp143*weak_mat_tmp69 + weak_mat_tmp149) + weak_mat_tmp152*weak_mat_tmp16 + weak_mat_tmp156) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp40 + weak_mat_tmp125) + c2*(weak_mat_tmp126*weak_mat_tmp69 + weak_mat_tmp134) + weak_mat_tmp121 + weak_mat_tmp122*weak_mat_tmp16) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp40 + weak_mat_tmp161) + c2*(weak_mat_tmp162*weak_mat_tmp69 + weak_mat_tmp166) + weak_mat_tmp16*weak_mat_tmp169 + weak_mat_tmp171) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp40 + weak_mat_tmp192) + c2*(weak_mat_tmp193*weak_mat_tmp69 + weak_mat_tmp197) + weak_mat_tmp16*weak_mat_tmp198 + weak_mat_tmp201);
    const s_t material1 = trial_grad[0]*(c1*(weak_mat_tmp205*weak_mat_tmp25 + weak_mat_tmp79) + c2*(weak_mat_tmp210*weak_mat_tmp62 + weak_mat_tmp86) + weak_mat_tmp203*weak_mat_tmp3 + weak_mat_tmp73) + trial_grad[1]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp204*weak_mat_tmp76 + weak_mat_tmp205*weak_mat_tmp74) + c2*(s_t(2)*weak_mat_tmp209*weak_mat_tmp83 + weak_mat_tmp210*weak_mat_tmp80 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp43)) + weak_mat_tmp10*pow_2(weak_mat_tmp72) + weak_mat_tmp203*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp205*weak_mat_tmp91 + weak_mat_tmp215) + c2*(weak_mat_tmp210*weak_mat_tmp95 + weak_mat_tmp219) + weak_mat_tmp203*weak_mat_tmp90 + weak_mat_tmp211) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp205 + weak_mat_tmp238) + c2*(weak_mat_tmp109*weak_mat_tmp210 + weak_mat_tmp239) + weak_mat_tmp102*weak_mat_tmp203 + weak_mat_tmp240) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp205 + weak_mat_tmp226) + c2*(weak_mat_tmp179*weak_mat_tmp210 + weak_mat_tmp228) + weak_mat_tmp184*weak_mat_tmp203 + weak_mat_tmp224) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp205 + weak_mat_tmp230) + c2*(weak_mat_tmp143*weak_mat_tmp210 + weak_mat_tmp232) + weak_mat_tmp152*weak_mat_tmp203 + weak_mat_tmp234) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp205 + weak_mat_tmp235) + c2*(weak_mat_tmp126*weak_mat_tmp210 + weak_mat_tmp236) + weak_mat_tmp122*weak_mat_tmp203 + weak_mat_tmp237) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp205 + weak_mat_tmp221) + c2*(weak_mat_tmp162*weak_mat_tmp210 + weak_mat_tmp223) + weak_mat_tmp169*weak_mat_tmp203 + weak_mat_tmp220) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp205 + weak_mat_tmp242) + c2*(weak_mat_tmp193*weak_mat_tmp210 + weak_mat_tmp244) + weak_mat_tmp198*weak_mat_tmp203 + weak_mat_tmp246);
    const s_t material2 = trial_grad[0]*(c1*(weak_mat_tmp25*weak_mat_tmp250 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp252*weak_mat_tmp62) + weak_mat_tmp248*weak_mat_tmp3 + weak_mat_tmp89) + trial_grad[1]*(c1*(weak_mat_tmp215 + weak_mat_tmp250*weak_mat_tmp74) + c2*(weak_mat_tmp219 + weak_mat_tmp252*weak_mat_tmp80) + weak_mat_tmp211 + weak_mat_tmp248*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp214*weak_mat_tmp249 + weak_mat_tmp250*weak_mat_tmp91) + c2*(s_t(2)*weak_mat_tmp251*weak_mat_tmp98 + weak_mat_tmp252*weak_mat_tmp95 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp46)) + weak_mat_tmp10*pow_2(weak_mat_tmp88) + weak_mat_tmp248*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp250 + weak_mat_tmp264) + c2*(weak_mat_tmp109*weak_mat_tmp252 + weak_mat_tmp265) + weak_mat_tmp102*weak_mat_tmp248 + weak_mat_tmp266) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp250 + weak_mat_tmp273) + c2*(weak_mat_tmp179*weak_mat_tmp252 + weak_mat_tmp274) + weak_mat_tmp184*weak_mat_tmp248 + weak_mat_tmp275) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp250 + weak_mat_tmp257) + c2*(weak_mat_tmp143*weak_mat_tmp252 + weak_mat_tmp259) + weak_mat_tmp152*weak_mat_tmp248 + weak_mat_tmp253) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp250 + weak_mat_tmp270) + c2*(weak_mat_tmp126*weak_mat_tmp252 + weak_mat_tmp271) + weak_mat_tmp122*weak_mat_tmp248 + weak_mat_tmp272) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp250 + weak_mat_tmp267) + c2*(weak_mat_tmp162*weak_mat_tmp252 + weak_mat_tmp268) + weak_mat_tmp169*weak_mat_tmp248 + weak_mat_tmp269) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp250 + weak_mat_tmp261) + c2*(weak_mat_tmp193*weak_mat_tmp252 + weak_mat_tmp262) + weak_mat_tmp198*weak_mat_tmp248 + weak_mat_tmp260);
    const s_t material3 = trial_grad[0]*(c1*(weak_mat_tmp108 + weak_mat_tmp25*weak_mat_tmp279) + c2*(weak_mat_tmp117 + weak_mat_tmp285*weak_mat_tmp62) + weak_mat_tmp104 + weak_mat_tmp277*weak_mat_tmp3) + trial_grad[1]*(c1*(weak_mat_tmp238 + weak_mat_tmp279*weak_mat_tmp74) + c2*(weak_mat_tmp239 + weak_mat_tmp285*weak_mat_tmp80) + weak_mat_tmp240 + weak_mat_tmp277*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp264 + weak_mat_tmp279*weak_mat_tmp91) + c2*(weak_mat_tmp265 + weak_mat_tmp285*weak_mat_tmp95) + weak_mat_tmp266 + weak_mat_tmp277*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp279 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp263*weak_mat_tmp278) + c2*(weak_mat_tmp109*weak_mat_tmp285 + s_t(2)*weak_mat_tmp116*weak_mat_tmp284 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp283)) + weak_mat_tmp10*pow_2(weak_mat_tmp103) + weak_mat_tmp102*weak_mat_tmp277) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp279 + weak_mat_tmp301) + c2*(weak_mat_tmp179*weak_mat_tmp285 + weak_mat_tmp303) + weak_mat_tmp184*weak_mat_tmp277 + weak_mat_tmp299) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp279 + weak_mat_tmp290) + c2*(weak_mat_tmp143*weak_mat_tmp285 + weak_mat_tmp293) + weak_mat_tmp152*weak_mat_tmp277 + weak_mat_tmp286) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp279 + weak_mat_tmp295) + c2*(weak_mat_tmp126*weak_mat_tmp285 + weak_mat_tmp298) + weak_mat_tmp122*weak_mat_tmp277 + weak_mat_tmp294) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp279 + weak_mat_tmp305) + c2*(weak_mat_tmp162*weak_mat_tmp285 + weak_mat_tmp307) + weak_mat_tmp169*weak_mat_tmp277 + weak_mat_tmp309) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp279 + weak_mat_tmp311) + c2*(weak_mat_tmp193*weak_mat_tmp285 + weak_mat_tmp313) + weak_mat_tmp198*weak_mat_tmp277 + weak_mat_tmp315);
    const s_t material4 = trial_grad[0]*(c1*(weak_mat_tmp178 + weak_mat_tmp25*weak_mat_tmp319) + c2*(weak_mat_tmp183 + weak_mat_tmp323*weak_mat_tmp62) + weak_mat_tmp187 + weak_mat_tmp3*weak_mat_tmp317) + trial_grad[1]*(c1*(weak_mat_tmp226 + weak_mat_tmp319*weak_mat_tmp74) + c2*(weak_mat_tmp228 + weak_mat_tmp323*weak_mat_tmp80) + weak_mat_tmp224 + weak_mat_tmp317*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp273 + weak_mat_tmp319*weak_mat_tmp91) + c2*(weak_mat_tmp274 + weak_mat_tmp323*weak_mat_tmp95) + weak_mat_tmp275 + weak_mat_tmp317*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp319 + weak_mat_tmp301) + c2*(weak_mat_tmp109*weak_mat_tmp323 + weak_mat_tmp303) + weak_mat_tmp102*weak_mat_tmp317 + weak_mat_tmp299) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp319 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp300*weak_mat_tmp318) + c2*(weak_mat_tmp179*weak_mat_tmp323 + s_t(2)*weak_mat_tmp180*weak_mat_tmp322 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp186) + weak_mat_tmp184*weak_mat_tmp317) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp319 + weak_mat_tmp328) + c2*(weak_mat_tmp143*weak_mat_tmp323 + weak_mat_tmp331) + weak_mat_tmp152*weak_mat_tmp317 + weak_mat_tmp324) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp319 + weak_mat_tmp337) + c2*(weak_mat_tmp126*weak_mat_tmp323 + weak_mat_tmp338) + weak_mat_tmp122*weak_mat_tmp317 + weak_mat_tmp339) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp319 + weak_mat_tmp333) + c2*(weak_mat_tmp162*weak_mat_tmp323 + weak_mat_tmp335) + weak_mat_tmp169*weak_mat_tmp317 + weak_mat_tmp332) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp319 + weak_mat_tmp341) + c2*(weak_mat_tmp193*weak_mat_tmp323 + weak_mat_tmp343) + weak_mat_tmp198*weak_mat_tmp317 + weak_mat_tmp345);
    const s_t material5 = trial_grad[0]*(c1*(weak_mat_tmp142 + weak_mat_tmp25*weak_mat_tmp349) + c2*(weak_mat_tmp149 + weak_mat_tmp351*weak_mat_tmp62) + weak_mat_tmp156 + weak_mat_tmp3*weak_mat_tmp347) + trial_grad[1]*(c1*(weak_mat_tmp230 + weak_mat_tmp349*weak_mat_tmp74) + c2*(weak_mat_tmp232 + weak_mat_tmp351*weak_mat_tmp80) + weak_mat_tmp234 + weak_mat_tmp347*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp257 + weak_mat_tmp349*weak_mat_tmp91) + c2*(weak_mat_tmp259 + weak_mat_tmp351*weak_mat_tmp95) + weak_mat_tmp253 + weak_mat_tmp347*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp349 + weak_mat_tmp290) + c2*(weak_mat_tmp109*weak_mat_tmp351 + weak_mat_tmp293) + weak_mat_tmp102*weak_mat_tmp347 + weak_mat_tmp286) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp349 + weak_mat_tmp328) + c2*(weak_mat_tmp179*weak_mat_tmp351 + weak_mat_tmp331) + weak_mat_tmp184*weak_mat_tmp347 + weak_mat_tmp324) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp349 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp326*weak_mat_tmp348) + c2*(weak_mat_tmp143*weak_mat_tmp351 + s_t(2)*weak_mat_tmp145*weak_mat_tmp350 + weak_mat_tmp47*(weak_mat_tmp283 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp151) + weak_mat_tmp152*weak_mat_tmp347) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp349 + weak_mat_tmp358) + c2*(weak_mat_tmp126*weak_mat_tmp351 + weak_mat_tmp359) + weak_mat_tmp122*weak_mat_tmp347 + weak_mat_tmp360) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp349 + weak_mat_tmp361) + c2*(weak_mat_tmp162*weak_mat_tmp351 + weak_mat_tmp362) + weak_mat_tmp169*weak_mat_tmp347 + weak_mat_tmp363) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp349 + weak_mat_tmp355) + c2*(weak_mat_tmp193*weak_mat_tmp351 + weak_mat_tmp357) + weak_mat_tmp198*weak_mat_tmp347 + weak_mat_tmp352);
    const s_t material6 = trial_grad[0]*(c1*(weak_mat_tmp125 + weak_mat_tmp25*weak_mat_tmp367) + c2*(weak_mat_tmp134 + weak_mat_tmp371*weak_mat_tmp62) + weak_mat_tmp121 + weak_mat_tmp3*weak_mat_tmp365) + trial_grad[1]*(c1*(weak_mat_tmp235 + weak_mat_tmp367*weak_mat_tmp74) + c2*(weak_mat_tmp236 + weak_mat_tmp371*weak_mat_tmp80) + weak_mat_tmp237 + weak_mat_tmp365*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp270 + weak_mat_tmp367*weak_mat_tmp91) + c2*(weak_mat_tmp271 + weak_mat_tmp371*weak_mat_tmp95) + weak_mat_tmp272 + weak_mat_tmp365*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp367 + weak_mat_tmp295) + c2*(weak_mat_tmp109*weak_mat_tmp371 + weak_mat_tmp298) + weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp294) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp367 + weak_mat_tmp337) + c2*(weak_mat_tmp179*weak_mat_tmp371 + weak_mat_tmp338) + weak_mat_tmp184*weak_mat_tmp365 + weak_mat_tmp339) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp367 + weak_mat_tmp358) + c2*(weak_mat_tmp143*weak_mat_tmp371 + weak_mat_tmp359) + weak_mat_tmp152*weak_mat_tmp365 + weak_mat_tmp360) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp367 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp336*weak_mat_tmp366) + c2*(weak_mat_tmp126*weak_mat_tmp371 + s_t(2)*weak_mat_tmp133*weak_mat_tmp370 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp369)) + weak_mat_tmp10*pow_2(weak_mat_tmp120) + weak_mat_tmp122*weak_mat_tmp365) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp367 + weak_mat_tmp375) + c2*(weak_mat_tmp162*weak_mat_tmp371 + weak_mat_tmp377) + weak_mat_tmp169*weak_mat_tmp365 + weak_mat_tmp372) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp367 + weak_mat_tmp379) + c2*(weak_mat_tmp193*weak_mat_tmp371 + weak_mat_tmp380) + weak_mat_tmp198*weak_mat_tmp365 + weak_mat_tmp378);
    const s_t material7 = trial_grad[0]*(c1*(weak_mat_tmp161 + weak_mat_tmp25*weak_mat_tmp384) + c2*(weak_mat_tmp166 + weak_mat_tmp387*weak_mat_tmp62) + weak_mat_tmp171 + weak_mat_tmp3*weak_mat_tmp382) + trial_grad[1]*(c1*(weak_mat_tmp221 + weak_mat_tmp384*weak_mat_tmp74) + c2*(weak_mat_tmp223 + weak_mat_tmp387*weak_mat_tmp80) + weak_mat_tmp220 + weak_mat_tmp382*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp267 + weak_mat_tmp384*weak_mat_tmp91) + c2*(weak_mat_tmp268 + weak_mat_tmp387*weak_mat_tmp95) + weak_mat_tmp269 + weak_mat_tmp382*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp384 + weak_mat_tmp305) + c2*(weak_mat_tmp109*weak_mat_tmp387 + weak_mat_tmp307) + weak_mat_tmp102*weak_mat_tmp382 + weak_mat_tmp309) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp384 + weak_mat_tmp333) + c2*(weak_mat_tmp179*weak_mat_tmp387 + weak_mat_tmp335) + weak_mat_tmp184*weak_mat_tmp382 + weak_mat_tmp332) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp384 + weak_mat_tmp361) + c2*(weak_mat_tmp143*weak_mat_tmp387 + weak_mat_tmp362) + weak_mat_tmp152*weak_mat_tmp382 + weak_mat_tmp363) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp384 + weak_mat_tmp375) + c2*(weak_mat_tmp126*weak_mat_tmp387 + weak_mat_tmp377) + weak_mat_tmp122*weak_mat_tmp382 + weak_mat_tmp372) + trial_grad[7]*(c1*(s_t(4)*weak_mat_tmp138*weak_mat_tmp383 + weak_mat_tmp157*weak_mat_tmp384 + weak_mat_tmp19) + c2*(weak_mat_tmp162*weak_mat_tmp387 + s_t(2)*weak_mat_tmp164*weak_mat_tmp386 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp168) + weak_mat_tmp169*weak_mat_tmp382) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp384 + weak_mat_tmp389) + c2*(weak_mat_tmp193*weak_mat_tmp387 + weak_mat_tmp391) + weak_mat_tmp198*weak_mat_tmp382 + weak_mat_tmp388);
    const s_t material8 = trial_grad[0]*(c1*(weak_mat_tmp192 + weak_mat_tmp25*weak_mat_tmp393) + c2*(weak_mat_tmp197 + weak_mat_tmp394*weak_mat_tmp62) + weak_mat_tmp201 + weak_mat_tmp3*weak_mat_tmp392) + trial_grad[1]*(c1*(weak_mat_tmp242 + weak_mat_tmp393*weak_mat_tmp74) + c2*(weak_mat_tmp244 + weak_mat_tmp394*weak_mat_tmp80) + weak_mat_tmp246 + weak_mat_tmp392*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp261 + weak_mat_tmp393*weak_mat_tmp91) + c2*(weak_mat_tmp262 + weak_mat_tmp394*weak_mat_tmp95) + weak_mat_tmp260 + weak_mat_tmp392*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp393 + weak_mat_tmp311) + c2*(weak_mat_tmp109*weak_mat_tmp394 + weak_mat_tmp313) + weak_mat_tmp102*weak_mat_tmp392 + weak_mat_tmp315) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp393 + weak_mat_tmp341) + c2*(weak_mat_tmp179*weak_mat_tmp394 + weak_mat_tmp343) + weak_mat_tmp184*weak_mat_tmp392 + weak_mat_tmp345) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp393 + weak_mat_tmp355) + c2*(weak_mat_tmp143*weak_mat_tmp394 + weak_mat_tmp357) + weak_mat_tmp152*weak_mat_tmp392 + weak_mat_tmp352) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp393 + weak_mat_tmp379) + c2*(weak_mat_tmp126*weak_mat_tmp394 + weak_mat_tmp380) + weak_mat_tmp122*weak_mat_tmp392 + weak_mat_tmp378) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp393 + weak_mat_tmp389) + c2*(weak_mat_tmp162*weak_mat_tmp394 + weak_mat_tmp391) + weak_mat_tmp169*weak_mat_tmp392 + weak_mat_tmp388) + trial_grad[8]*(c1*(s_t(4)*weak_mat_tmp176*weak_mat_tmp190 + weak_mat_tmp189*weak_mat_tmp393 + weak_mat_tmp19) + c2*(weak_mat_tmp193*weak_mat_tmp394 + s_t(2)*weak_mat_tmp195*weak_mat_tmp390 + weak_mat_tmp47*(weak_mat_tmp369 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp200) + weak_mat_tmp198*weak_mat_tmp392);
      loperand0[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
      loperand1[0] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
      loperand2[0] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
      loperand3[0] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
      loperand4[0] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
      loperand5[0] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
      loperand6[0] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
      loperand7[0] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
      loperand8[0] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
    }
  }
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[0], out_streams, 0);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[3 * NQ], out_streams, 1);
  tensor_test_scalar<s_t, NQ, NS, 3, 3>(shape_1d, grad_1d, &loperand_q[6 * NQ], out_streams, 2);
}

#if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
// modified_mooney_rivlin_d3_tensor_product_apply_point: the apply at one point, the apply block's point section; the device's apply on the
// FP64 matrix units reads it (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
struct modified_mooney_rivlin_d3_tensor_product_apply_point {
  static constexpr int n_parameters = 3;
  static constexpr bool reads_current = true;

  template <typename s_t>
  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,
                                               const s_t *const RSTR grad_h_ref,
                                               const s_t *const RSTR gu_ref,
                                               const s_t *const RSTR adj,
                                               const s_t det,
                                               const s_t qw,
                                               s_t *const RSTR loperand) {
    const s_t c1 = parameters[0];
    const s_t c2 = parameters[1];
    const s_t kappa = parameters[2];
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
    s_t gu[9];
    s_t trial_grad[9];
    gu[0] = (gu_ref[0] * adj_value0 + gu_ref[1] * adj_value3 + gu_ref[2] * adj_value6) * idet;
    trial_grad[0] = (grad_h_ref[0] * adj_value0 + grad_h_ref[1] * adj_value3 + grad_h_ref[2] * adj_value6) * idet;
    gu[1] = (gu_ref[0] * adj_value1 + gu_ref[1] * adj_value4 + gu_ref[2] * adj_value7) * idet;
    trial_grad[1] = (grad_h_ref[0] * adj_value1 + grad_h_ref[1] * adj_value4 + grad_h_ref[2] * adj_value7) * idet;
    gu[2] = (gu_ref[0] * adj_value2 + gu_ref[1] * adj_value5 + gu_ref[2] * adj_value8) * idet;
    trial_grad[2] = (grad_h_ref[0] * adj_value2 + grad_h_ref[1] * adj_value5 + grad_h_ref[2] * adj_value8) * idet;
    gu[3] = (gu_ref[3] * adj_value0 + gu_ref[4] * adj_value3 + gu_ref[5] * adj_value6) * idet;
    trial_grad[3] = (grad_h_ref[3] * adj_value0 + grad_h_ref[4] * adj_value3 + grad_h_ref[5] * adj_value6) * idet;
    gu[4] = (gu_ref[3] * adj_value1 + gu_ref[4] * adj_value4 + gu_ref[5] * adj_value7) * idet;
    trial_grad[4] = (grad_h_ref[3] * adj_value1 + grad_h_ref[4] * adj_value4 + grad_h_ref[5] * adj_value7) * idet;
    gu[5] = (gu_ref[3] * adj_value2 + gu_ref[4] * adj_value5 + gu_ref[5] * adj_value8) * idet;
    trial_grad[5] = (grad_h_ref[3] * adj_value2 + grad_h_ref[4] * adj_value5 + grad_h_ref[5] * adj_value8) * idet;
    gu[6] = (gu_ref[6] * adj_value0 + gu_ref[7] * adj_value3 + gu_ref[8] * adj_value6) * idet;
    trial_grad[6] = (grad_h_ref[6] * adj_value0 + grad_h_ref[7] * adj_value3 + grad_h_ref[8] * adj_value6) * idet;
    gu[7] = (gu_ref[6] * adj_value1 + gu_ref[7] * adj_value4 + gu_ref[8] * adj_value7) * idet;
    trial_grad[7] = (grad_h_ref[6] * adj_value1 + grad_h_ref[7] * adj_value4 + grad_h_ref[8] * adj_value7) * idet;
    gu[8] = (gu_ref[6] * adj_value2 + gu_ref[7] * adj_value5 + gu_ref[8] * adj_value8) * idet;
    trial_grad[8] = (grad_h_ref[6] * adj_value2 + grad_h_ref[7] * adj_value5 + grad_h_ref[8] * adj_value8) * idet;
    const s_t weak_mat_tmp0 = gu[5]*gu[7];
    const s_t weak_mat_tmp1 = gu[4] + s_t(1);
    const s_t weak_mat_tmp2 = gu[8] + s_t(1);
    const s_t weak_mat_tmp3 = weak_mat_tmp0 - weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp4 = -weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu[1]*gu[3];
    const s_t weak_mat_tmp6 = gu[2]*gu[6];
    const s_t weak_mat_tmp7 = gu[0] + s_t(1);
    const s_t weak_mat_tmp8 = gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] - weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp1*weak_mat_tmp2*weak_mat_tmp7 - weak_mat_tmp1*weak_mat_tmp6 - weak_mat_tmp2*weak_mat_tmp5;
    const s_t weak_mat_tmp9 = pow_m2(weak_mat_tmp8);
    const s_t weak_mat_tmp10 = kappa*weak_mat_tmp9;
    const s_t weak_mat_tmp11 = gu[0]*gu[4];
    const s_t weak_mat_tmp12 = gu[5]*gu[6];
    const s_t weak_mat_tmp13 = gu[3]*gu[7];
    const s_t weak_mat_tmp14 = sfem_log1p(gu[0]*gu[8] - gu[0]*weak_mat_tmp0 + gu[0] + gu[1]*weak_mat_tmp12 + gu[2]*weak_mat_tmp13 + gu[4]*gu[8] - gu[4]*weak_mat_tmp6 + gu[4] + gu[8]*weak_mat_tmp11 - gu[8]*weak_mat_tmp5 + gu[8] - weak_mat_tmp0 + weak_mat_tmp11 - weak_mat_tmp5 - weak_mat_tmp6);
    const s_t weak_mat_tmp15 = weak_mat_tmp10*weak_mat_tmp4;
    const s_t weak_mat_tmp16 = weak_mat_tmp14*weak_mat_tmp15;
    const s_t weak_mat_tmp17 = sfem_rcbrt(weak_mat_tmp8);
    const s_t weak_mat_tmp18 = pow_2(weak_mat_tmp17);
    const s_t weak_mat_tmp19 = s_t(2)*weak_mat_tmp18;
    const s_t weak_mat_tmp20 = weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp21 = ((s_t(2) / s_t(3)))*weak_mat_tmp0 - (s_t(2) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp22 = weak_mat_tmp18*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = pow_m1(weak_mat_tmp8);
    const s_t weak_mat_tmp24 = weak_mat_tmp23*weak_mat_tmp7;
    const s_t weak_mat_tmp25 = ((s_t(5) / s_t(3)))*weak_mat_tmp0 - (s_t(5) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp26 = pow_2(gu[3]);
    const s_t weak_mat_tmp27 = pow_2(gu[6]);
    const s_t weak_mat_tmp28 = pow_2(weak_mat_tmp7);
    const s_t weak_mat_tmp29 = weak_mat_tmp26 + weak_mat_tmp27 + weak_mat_tmp28;
    const s_t weak_mat_tmp30 = pow_2(gu[1]);
    const s_t weak_mat_tmp31 = pow_2(gu[7]);
    const s_t weak_mat_tmp32 = pow_2(weak_mat_tmp1);
    const s_t weak_mat_tmp33 = weak_mat_tmp30 + weak_mat_tmp31 + weak_mat_tmp32;
    const s_t weak_mat_tmp34 = pow_2(gu[2]);
    const s_t weak_mat_tmp35 = pow_2(gu[5]);
    const s_t weak_mat_tmp36 = pow_2(weak_mat_tmp2);
    const s_t weak_mat_tmp37 = weak_mat_tmp34 + weak_mat_tmp35 + weak_mat_tmp36;
    const s_t weak_mat_tmp38 = weak_mat_tmp29 + weak_mat_tmp33 + weak_mat_tmp37;
    const s_t weak_mat_tmp39 = weak_mat_tmp38*weak_mat_tmp9;
    const s_t weak_mat_tmp40 = weak_mat_tmp22*weak_mat_tmp39;
    const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp35;
    const s_t weak_mat_tmp42 = s_t(2)*weak_mat_tmp36;
    const s_t weak_mat_tmp43 = weak_mat_tmp41 + weak_mat_tmp42;
    const s_t weak_mat_tmp44 = s_t(2)*weak_mat_tmp31;
    const s_t weak_mat_tmp45 = s_t(2)*weak_mat_tmp32;
    const s_t weak_mat_tmp46 = weak_mat_tmp44 + weak_mat_tmp45;
    const s_t weak_mat_tmp47 = weak_mat_tmp17*weak_mat_tmp23;
    const s_t weak_mat_tmp48 = ((s_t(4) / s_t(3)))*weak_mat_tmp0 - (s_t(4) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp49 = gu[6]*gu[7];
    const s_t weak_mat_tmp50 = gu[1]*weak_mat_tmp7;
    const s_t weak_mat_tmp51 = gu[3]*weak_mat_tmp1;
    const s_t weak_mat_tmp52 = weak_mat_tmp49 + weak_mat_tmp50 + weak_mat_tmp51;
    const s_t weak_mat_tmp53 = s_t(2)*gu[1];
    const s_t weak_mat_tmp54 = gu[3]*gu[5];
    const s_t weak_mat_tmp55 = gu[2]*weak_mat_tmp7;
    const s_t weak_mat_tmp56 = gu[6]*weak_mat_tmp2;
    const s_t weak_mat_tmp57 = weak_mat_tmp54 + weak_mat_tmp55 + weak_mat_tmp56;
    const s_t weak_mat_tmp58 = s_t(2)*gu[2];
    const s_t weak_mat_tmp59 = s_t(2)*weak_mat_tmp7;
    const s_t weak_mat_tmp60 = weak_mat_tmp17*weak_mat_tmp9;
    const s_t weak_mat_tmp61 = weak_mat_tmp60*(-weak_mat_tmp29*weak_mat_tmp59 + s_t(2)*weak_mat_tmp38*weak_mat_tmp7 - weak_mat_tmp52*weak_mat_tmp53 - weak_mat_tmp57*weak_mat_tmp58);
    const s_t weak_mat_tmp62 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp20;
    const s_t weak_mat_tmp63 = gu[1]*gu[2];
    const s_t weak_mat_tmp64 = gu[5]*weak_mat_tmp1;
    const s_t weak_mat_tmp65 = gu[7]*weak_mat_tmp2;
    const s_t weak_mat_tmp66 = weak_mat_tmp63 + weak_mat_tmp64 + weak_mat_tmp65;
    const s_t weak_mat_tmp67 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp29) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp33) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp37) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp38) - pow_2(weak_mat_tmp52) - pow_2(weak_mat_tmp57) - pow_2(weak_mat_tmp66);
    const s_t weak_mat_tmp68 = weak_mat_tmp17*weak_mat_tmp67/pow_3(weak_mat_tmp8);
    const s_t weak_mat_tmp69 = weak_mat_tmp48*weak_mat_tmp68;
    const s_t weak_mat_tmp70 = gu[3]*weak_mat_tmp2;
    const s_t weak_mat_tmp71 = -gu[5]*gu[6] + weak_mat_tmp70;
    const s_t weak_mat_tmp72 = -weak_mat_tmp71;
    const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp72;
    const s_t weak_mat_tmp74 = -(s_t(5) / s_t(3))*weak_mat_tmp12 + ((s_t(5) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp75 = weak_mat_tmp19*weak_mat_tmp21;
    const s_t weak_mat_tmp76 = gu[1]*weak_mat_tmp23;
    const s_t weak_mat_tmp77 = -(s_t(2) / s_t(3))*weak_mat_tmp12 + ((s_t(2) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp78 = weak_mat_tmp19*weak_mat_tmp24;
    const s_t weak_mat_tmp79 = weak_mat_tmp75*weak_mat_tmp76 + weak_mat_tmp77*weak_mat_tmp78;
    const s_t weak_mat_tmp80 = -(s_t(7) / s_t(3))*weak_mat_tmp12 + ((s_t(7) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp49;
    const s_t weak_mat_tmp82 = s_t(2)*weak_mat_tmp51;
    const s_t weak_mat_tmp83 = -(s_t(4) / s_t(3))*weak_mat_tmp12 + ((s_t(4) / s_t(3)))*weak_mat_tmp70;
    const s_t weak_mat_tmp84 = s_t(2)*gu[1]*weak_mat_tmp38 - weak_mat_tmp33*weak_mat_tmp53 - weak_mat_tmp52*weak_mat_tmp59 - weak_mat_tmp58*weak_mat_tmp66;
    const s_t weak_mat_tmp85 = weak_mat_tmp48*weak_mat_tmp60;
    const s_t weak_mat_tmp86 = weak_mat_tmp47*(-weak_mat_tmp81 - weak_mat_tmp82) + weak_mat_tmp61*weak_mat_tmp83 + weak_mat_tmp84*weak_mat_tmp85;
    const s_t weak_mat_tmp87 = gu[6]*weak_mat_tmp1;
    const s_t weak_mat_tmp88 = weak_mat_tmp13 - weak_mat_tmp87;
    const s_t weak_mat_tmp89 = weak_mat_tmp15*weak_mat_tmp88;
    const s_t weak_mat_tmp90 = -weak_mat_tmp88;
    const s_t weak_mat_tmp91 = ((s_t(5) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp92 = weak_mat_tmp23*weak_mat_tmp75;
    const s_t weak_mat_tmp93 = ((s_t(2) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp94 = gu[2]*weak_mat_tmp92 + weak_mat_tmp78*weak_mat_tmp93;
    const s_t weak_mat_tmp95 = ((s_t(7) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp96 = s_t(2)*weak_mat_tmp54;
    const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp56;
    const s_t weak_mat_tmp98 = ((s_t(4) / s_t(3)))*gu[6]*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp13;
    const s_t weak_mat_tmp99 = s_t(2)*gu[2]*weak_mat_tmp38 - weak_mat_tmp37*weak_mat_tmp58 - weak_mat_tmp53*weak_mat_tmp66 - weak_mat_tmp57*weak_mat_tmp59;
    const s_t weak_mat_tmp100 = weak_mat_tmp47*(-weak_mat_tmp96 - weak_mat_tmp97) + weak_mat_tmp61*weak_mat_tmp98 + weak_mat_tmp85*weak_mat_tmp99;
    const s_t weak_mat_tmp101 = gu[1]*weak_mat_tmp2;
    const s_t weak_mat_tmp102 = -gu[2]*gu[7] + weak_mat_tmp101;
    const s_t weak_mat_tmp103 = -weak_mat_tmp102;
    const s_t weak_mat_tmp104 = weak_mat_tmp103*weak_mat_tmp15;
    const s_t weak_mat_tmp105 = gu[2]*gu[7];
    const s_t weak_mat_tmp106 = ((s_t(5) / s_t(3)))*weak_mat_tmp101 - (s_t(5) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp107 = ((s_t(2) / s_t(3)))*weak_mat_tmp101 - (s_t(2) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp108 = gu[3]*weak_mat_tmp92 + weak_mat_tmp107*weak_mat_tmp78;
    const s_t weak_mat_tmp109 = ((s_t(7) / s_t(3)))*weak_mat_tmp101 - (s_t(7) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp110 = gu[5]*weak_mat_tmp58;
    const s_t weak_mat_tmp111 = weak_mat_tmp1*weak_mat_tmp53;
    const s_t weak_mat_tmp112 = ((s_t(4) / s_t(3)))*weak_mat_tmp101 - (s_t(4) / s_t(3))*weak_mat_tmp105;
    const s_t weak_mat_tmp113 = s_t(2)*gu[3];
    const s_t weak_mat_tmp114 = s_t(2)*gu[5];
    const s_t weak_mat_tmp115 = s_t(2)*weak_mat_tmp1;
    const s_t weak_mat_tmp116 = s_t(2)*gu[3]*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp29 - weak_mat_tmp114*weak_mat_tmp57 - weak_mat_tmp115*weak_mat_tmp52;
    const s_t weak_mat_tmp117 = weak_mat_tmp112*weak_mat_tmp61 + weak_mat_tmp116*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp111);
    const s_t weak_mat_tmp118 = gu[1]*gu[5];
    const s_t weak_mat_tmp119 = gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp120 = weak_mat_tmp118 - weak_mat_tmp119;
    const s_t weak_mat_tmp121 = weak_mat_tmp120*weak_mat_tmp15;
    const s_t weak_mat_tmp122 = -weak_mat_tmp120;
    const s_t weak_mat_tmp123 = ((s_t(5) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp124 = ((s_t(2) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp125 = gu[6]*weak_mat_tmp92 + weak_mat_tmp124*weak_mat_tmp78;
    const s_t weak_mat_tmp126 = ((s_t(7) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp127 = gu[7]*weak_mat_tmp53;
    const s_t weak_mat_tmp128 = weak_mat_tmp2*weak_mat_tmp58;
    const s_t weak_mat_tmp129 = ((s_t(4) / s_t(3)))*gu[2]*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp118;
    const s_t weak_mat_tmp130 = s_t(2)*gu[6];
    const s_t weak_mat_tmp131 = s_t(2)*gu[7];
    const s_t weak_mat_tmp132 = s_t(2)*weak_mat_tmp2;
    const s_t weak_mat_tmp133 = s_t(2)*gu[6]*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp29 - weak_mat_tmp131*weak_mat_tmp52 - weak_mat_tmp132*weak_mat_tmp57;
    const s_t weak_mat_tmp134 = weak_mat_tmp129*weak_mat_tmp61 + weak_mat_tmp133*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp128);
    const s_t weak_mat_tmp135 = gu[1]*gu[6];
    const s_t weak_mat_tmp136 = ((s_t(5) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp137 = ((s_t(2) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp138 = gu[7]*weak_mat_tmp23;
    const s_t weak_mat_tmp139 = ((s_t(2) / s_t(3)))*weak_mat_tmp38;
    const s_t weak_mat_tmp140 = weak_mat_tmp139*weak_mat_tmp18;
    const s_t weak_mat_tmp141 = weak_mat_tmp138*weak_mat_tmp140;
    const s_t weak_mat_tmp142 = gu[5]*weak_mat_tmp92 + weak_mat_tmp137*weak_mat_tmp78 + weak_mat_tmp141;
    const s_t weak_mat_tmp143 = ((s_t(7) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp144 = gu[2]*gu[3];
    const s_t weak_mat_tmp145 = ((s_t(4) / s_t(3)))*gu[7]*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp135;
    const s_t weak_mat_tmp146 = s_t(2)*gu[5]*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp57 - weak_mat_tmp114*weak_mat_tmp37 - weak_mat_tmp115*weak_mat_tmp66;
    const s_t weak_mat_tmp147 = ((s_t(4) / s_t(3)))*weak_mat_tmp60*weak_mat_tmp67;
    const s_t weak_mat_tmp148 = gu[7]*weak_mat_tmp147;
    const s_t weak_mat_tmp149 = weak_mat_tmp145*weak_mat_tmp61 + weak_mat_tmp146*weak_mat_tmp85 + weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*gu[5]*weak_mat_tmp7 - s_t(2)*weak_mat_tmp144);
    const s_t weak_mat_tmp150 = gu[7]*weak_mat_tmp7;
    const s_t weak_mat_tmp151 = weak_mat_tmp135 - weak_mat_tmp150;
    const s_t weak_mat_tmp152 = -weak_mat_tmp151;
    const s_t weak_mat_tmp153 = kappa*weak_mat_tmp14;
    const s_t weak_mat_tmp154 = weak_mat_tmp153*weak_mat_tmp23;
    const s_t weak_mat_tmp155 = gu[7]*weak_mat_tmp154;
    const s_t weak_mat_tmp156 = weak_mat_tmp15*weak_mat_tmp151 - weak_mat_tmp155;
    const s_t weak_mat_tmp157 = ((s_t(5) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp158 = ((s_t(2) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp159 = weak_mat_tmp140*weak_mat_tmp23;
    const s_t weak_mat_tmp160 = gu[5]*weak_mat_tmp159;
    const s_t weak_mat_tmp161 = gu[7]*weak_mat_tmp92 + weak_mat_tmp158*weak_mat_tmp78 + weak_mat_tmp160;
    const s_t weak_mat_tmp162 = ((s_t(7) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp163 = ((s_t(4) / s_t(3)))*gu[5]*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp144;
    const s_t weak_mat_tmp164 = s_t(2)*gu[7]*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp52 - weak_mat_tmp131*weak_mat_tmp33 - weak_mat_tmp132*weak_mat_tmp66;
    const s_t weak_mat_tmp165 = gu[5]*weak_mat_tmp147;
    const s_t weak_mat_tmp166 = weak_mat_tmp163*weak_mat_tmp61 + weak_mat_tmp164*weak_mat_tmp85 + weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*gu[7]*weak_mat_tmp7 - s_t(2)*weak_mat_tmp135);
    const s_t weak_mat_tmp167 = gu[5]*weak_mat_tmp7;
    const s_t weak_mat_tmp168 = weak_mat_tmp144 - weak_mat_tmp167;
    const s_t weak_mat_tmp169 = -weak_mat_tmp168;
    const s_t weak_mat_tmp170 = gu[5]*weak_mat_tmp154;
    const s_t weak_mat_tmp171 = weak_mat_tmp15*weak_mat_tmp168 - weak_mat_tmp170;
    const s_t weak_mat_tmp172 = weak_mat_tmp2*weak_mat_tmp7;
    const s_t weak_mat_tmp173 = -(s_t(5) / s_t(3))*weak_mat_tmp172 + ((s_t(5) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp174 = -(s_t(2) / s_t(3))*weak_mat_tmp172 + ((s_t(2) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp175 = weak_mat_tmp2*weak_mat_tmp23;
    const s_t weak_mat_tmp176 = weak_mat_tmp175*weak_mat_tmp18;
    const s_t weak_mat_tmp177 = weak_mat_tmp139*weak_mat_tmp176;
    const s_t weak_mat_tmp178 = weak_mat_tmp1*weak_mat_tmp92 + weak_mat_tmp174*weak_mat_tmp78 - weak_mat_tmp177;
    const s_t weak_mat_tmp179 = -(s_t(7) / s_t(3))*weak_mat_tmp172 + ((s_t(7) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp180 = -(s_t(4) / s_t(3))*weak_mat_tmp172 + ((s_t(4) / s_t(3)))*weak_mat_tmp6;
    const s_t weak_mat_tmp181 = s_t(2)*weak_mat_tmp1*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp52 - weak_mat_tmp114*weak_mat_tmp66 - weak_mat_tmp115*weak_mat_tmp33;
    const s_t weak_mat_tmp182 = weak_mat_tmp147*weak_mat_tmp2;
    const s_t weak_mat_tmp183 = weak_mat_tmp180*weak_mat_tmp61 + weak_mat_tmp181*weak_mat_tmp85 - weak_mat_tmp182 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp1*weak_mat_tmp7 - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp184 = -weak_mat_tmp2*weak_mat_tmp7 + weak_mat_tmp6;
    const s_t weak_mat_tmp185 = weak_mat_tmp153*weak_mat_tmp175;
    const s_t weak_mat_tmp186 = -weak_mat_tmp184;
    const s_t weak_mat_tmp187 = weak_mat_tmp15*weak_mat_tmp186 + weak_mat_tmp185;
    const s_t weak_mat_tmp188 = weak_mat_tmp1*weak_mat_tmp7;
    const s_t weak_mat_tmp189 = -(s_t(5) / s_t(3))*weak_mat_tmp188 + ((s_t(5) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp190 = -(s_t(2) / s_t(3))*weak_mat_tmp188 + ((s_t(2) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp191 = weak_mat_tmp1*weak_mat_tmp159;
    const s_t weak_mat_tmp192 = weak_mat_tmp175*weak_mat_tmp75 + weak_mat_tmp190*weak_mat_tmp78 - weak_mat_tmp191;
    const s_t weak_mat_tmp193 = -(s_t(7) / s_t(3))*weak_mat_tmp188 + ((s_t(7) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp194 = -(s_t(4) / s_t(3))*weak_mat_tmp188 + ((s_t(4) / s_t(3)))*weak_mat_tmp5;
    const s_t weak_mat_tmp195 = -weak_mat_tmp130*weak_mat_tmp57 - weak_mat_tmp131*weak_mat_tmp66 - weak_mat_tmp132*weak_mat_tmp37 + s_t(2)*weak_mat_tmp2*weak_mat_tmp38;
    const s_t weak_mat_tmp196 = weak_mat_tmp1*weak_mat_tmp147;
    const s_t weak_mat_tmp197 = weak_mat_tmp194*weak_mat_tmp61 + weak_mat_tmp195*weak_mat_tmp85 - weak_mat_tmp196 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp2*weak_mat_tmp7 - s_t(2)*weak_mat_tmp6);
    const s_t weak_mat_tmp198 = -weak_mat_tmp1*weak_mat_tmp7 + weak_mat_tmp5;
    const s_t weak_mat_tmp199 = weak_mat_tmp1*weak_mat_tmp154;
    const s_t weak_mat_tmp200 = -weak_mat_tmp198;
    const s_t weak_mat_tmp201 = weak_mat_tmp15*weak_mat_tmp200 + weak_mat_tmp199;
    const s_t weak_mat_tmp202 = weak_mat_tmp10*weak_mat_tmp72;
    const s_t weak_mat_tmp203 = weak_mat_tmp14*weak_mat_tmp202;
    const s_t weak_mat_tmp204 = weak_mat_tmp18*weak_mat_tmp77;
    const s_t weak_mat_tmp205 = weak_mat_tmp204*weak_mat_tmp39;
    const s_t weak_mat_tmp206 = s_t(2)*weak_mat_tmp26;
    const s_t weak_mat_tmp207 = s_t(2)*weak_mat_tmp27;
    const s_t weak_mat_tmp208 = weak_mat_tmp206 + weak_mat_tmp207;
    const s_t weak_mat_tmp209 = weak_mat_tmp60*weak_mat_tmp84;
    const s_t weak_mat_tmp210 = weak_mat_tmp68*weak_mat_tmp83;
    const s_t weak_mat_tmp211 = weak_mat_tmp202*weak_mat_tmp88;
    const s_t weak_mat_tmp212 = weak_mat_tmp19*weak_mat_tmp76;
    const s_t weak_mat_tmp213 = weak_mat_tmp19*weak_mat_tmp77;
    const s_t weak_mat_tmp214 = gu[2]*weak_mat_tmp23;
    const s_t weak_mat_tmp215 = weak_mat_tmp212*weak_mat_tmp93 + weak_mat_tmp213*weak_mat_tmp214;
    const s_t weak_mat_tmp216 = s_t(2)*weak_mat_tmp64;
    const s_t weak_mat_tmp217 = s_t(2)*weak_mat_tmp65;
    const s_t weak_mat_tmp218 = weak_mat_tmp60*weak_mat_tmp83;
    const s_t weak_mat_tmp219 = weak_mat_tmp209*weak_mat_tmp98 + weak_mat_tmp218*weak_mat_tmp99 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp217);
    const s_t weak_mat_tmp220 = weak_mat_tmp168*weak_mat_tmp202;
    const s_t weak_mat_tmp221 = weak_mat_tmp138*weak_mat_tmp213 + weak_mat_tmp158*weak_mat_tmp212;
    const s_t weak_mat_tmp222 = gu[6]*weak_mat_tmp59;
    const s_t weak_mat_tmp223 = weak_mat_tmp163*weak_mat_tmp209 + weak_mat_tmp164*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp128 - weak_mat_tmp222);
    const s_t weak_mat_tmp224 = weak_mat_tmp186*weak_mat_tmp202;
    const s_t weak_mat_tmp225 = weak_mat_tmp213*weak_mat_tmp23;
    const s_t weak_mat_tmp226 = weak_mat_tmp1*weak_mat_tmp225 + weak_mat_tmp174*weak_mat_tmp212;
    const s_t weak_mat_tmp227 = gu[3]*weak_mat_tmp59;
    const s_t weak_mat_tmp228 = weak_mat_tmp180*weak_mat_tmp209 + weak_mat_tmp181*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp227);
    const s_t weak_mat_tmp229 = gu[6]*weak_mat_tmp159;
    const s_t weak_mat_tmp230 = gu[5]*weak_mat_tmp225 + weak_mat_tmp137*weak_mat_tmp212 - weak_mat_tmp229;
    const s_t weak_mat_tmp231 = gu[6]*weak_mat_tmp147;
    const s_t weak_mat_tmp232 = weak_mat_tmp145*weak_mat_tmp209 + weak_mat_tmp146*weak_mat_tmp218 - weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp118 - s_t(2)*weak_mat_tmp119);
    const s_t weak_mat_tmp233 = gu[6]*weak_mat_tmp154;
    const s_t weak_mat_tmp234 = weak_mat_tmp151*weak_mat_tmp202 + weak_mat_tmp233;
    const s_t weak_mat_tmp235 = gu[6]*weak_mat_tmp225 + weak_mat_tmp124*weak_mat_tmp212 - weak_mat_tmp160;
    const s_t weak_mat_tmp236 = weak_mat_tmp129*weak_mat_tmp209 + weak_mat_tmp133*weak_mat_tmp218 - weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp135 - s_t(2)*weak_mat_tmp150);
    const s_t weak_mat_tmp237 = weak_mat_tmp120*weak_mat_tmp202 + weak_mat_tmp170;
    const s_t weak_mat_tmp238 = gu[3]*weak_mat_tmp225 + weak_mat_tmp107*weak_mat_tmp212 + weak_mat_tmp177;
    const s_t weak_mat_tmp239 = weak_mat_tmp112*weak_mat_tmp209 + weak_mat_tmp116*weak_mat_tmp218 + weak_mat_tmp182 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp188 + s_t(4)*weak_mat_tmp5);
    const s_t weak_mat_tmp240 = weak_mat_tmp103*weak_mat_tmp202 - weak_mat_tmp185;
    const s_t weak_mat_tmp241 = gu[3]*weak_mat_tmp159;
    const s_t weak_mat_tmp242 = weak_mat_tmp175*weak_mat_tmp213 + weak_mat_tmp190*weak_mat_tmp212 + weak_mat_tmp241;
    const s_t weak_mat_tmp243 = gu[3]*weak_mat_tmp147;
    const s_t weak_mat_tmp244 = weak_mat_tmp194*weak_mat_tmp209 + weak_mat_tmp195*weak_mat_tmp218 + weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp101 - s_t(2)*weak_mat_tmp105);
    const s_t weak_mat_tmp245 = gu[3]*weak_mat_tmp154;
    const s_t weak_mat_tmp246 = weak_mat_tmp200*weak_mat_tmp202 - weak_mat_tmp245;
    const s_t weak_mat_tmp247 = weak_mat_tmp10*weak_mat_tmp88;
    const s_t weak_mat_tmp248 = weak_mat_tmp14*weak_mat_tmp247;
    const s_t weak_mat_tmp249 = weak_mat_tmp18*weak_mat_tmp93;
    const s_t weak_mat_tmp250 = weak_mat_tmp249*weak_mat_tmp39;
    const s_t weak_mat_tmp251 = weak_mat_tmp60*weak_mat_tmp99;
    const s_t weak_mat_tmp252 = weak_mat_tmp68*weak_mat_tmp98;
    const s_t weak_mat_tmp253 = weak_mat_tmp151*weak_mat_tmp247;
    const s_t weak_mat_tmp254 = weak_mat_tmp19*weak_mat_tmp214;
    const s_t weak_mat_tmp255 = weak_mat_tmp19*weak_mat_tmp93;
    const s_t weak_mat_tmp256 = weak_mat_tmp23*weak_mat_tmp255;
    const s_t weak_mat_tmp257 = gu[5]*weak_mat_tmp256 + weak_mat_tmp137*weak_mat_tmp254;
    const s_t weak_mat_tmp258 = weak_mat_tmp60*weak_mat_tmp98;
    const s_t weak_mat_tmp259 = weak_mat_tmp145*weak_mat_tmp251 + weak_mat_tmp146*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp111 - weak_mat_tmp227);
    const s_t weak_mat_tmp260 = weak_mat_tmp200*weak_mat_tmp247;
    const s_t weak_mat_tmp261 = weak_mat_tmp175*weak_mat_tmp255 + weak_mat_tmp190*weak_mat_tmp254;
    const s_t weak_mat_tmp262 = weak_mat_tmp194*weak_mat_tmp251 + weak_mat_tmp195*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp222);
    const s_t weak_mat_tmp263 = gu[3]*weak_mat_tmp23;
    const s_t weak_mat_tmp264 = weak_mat_tmp107*weak_mat_tmp254 - weak_mat_tmp141 + weak_mat_tmp255*weak_mat_tmp263;
    const s_t weak_mat_tmp265 = weak_mat_tmp112*weak_mat_tmp251 + weak_mat_tmp116*weak_mat_tmp258 - weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp144 - s_t(2)*weak_mat_tmp167);
    const s_t weak_mat_tmp266 = weak_mat_tmp103*weak_mat_tmp247 + weak_mat_tmp155;
    const s_t weak_mat_tmp267 = weak_mat_tmp138*weak_mat_tmp255 + weak_mat_tmp158*weak_mat_tmp254 - weak_mat_tmp241;
    const s_t weak_mat_tmp268 = weak_mat_tmp163*weak_mat_tmp251 + weak_mat_tmp164*weak_mat_tmp258 - weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*gu[2]*gu[7] - s_t(2)*weak_mat_tmp101);
    const s_t weak_mat_tmp269 = weak_mat_tmp168*weak_mat_tmp247 + weak_mat_tmp245;
    const s_t weak_mat_tmp270 = gu[6]*weak_mat_tmp256 + weak_mat_tmp124*weak_mat_tmp254 + weak_mat_tmp191;
    const s_t weak_mat_tmp271 = weak_mat_tmp129*weak_mat_tmp251 + weak_mat_tmp133*weak_mat_tmp258 + weak_mat_tmp196 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp172 + s_t(4)*weak_mat_tmp6);
    const s_t weak_mat_tmp272 = weak_mat_tmp120*weak_mat_tmp247 - weak_mat_tmp199;
    const s_t weak_mat_tmp273 = weak_mat_tmp1*weak_mat_tmp256 + weak_mat_tmp174*weak_mat_tmp254 + weak_mat_tmp229;
    const s_t weak_mat_tmp274 = weak_mat_tmp180*weak_mat_tmp251 + weak_mat_tmp181*weak_mat_tmp258 + weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*gu[2]*weak_mat_tmp1 - s_t(2)*weak_mat_tmp118);
    const s_t weak_mat_tmp275 = weak_mat_tmp186*weak_mat_tmp247 - weak_mat_tmp233;
    const s_t weak_mat_tmp276 = weak_mat_tmp10*weak_mat_tmp103;
    const s_t weak_mat_tmp277 = weak_mat_tmp14*weak_mat_tmp276;
    const s_t weak_mat_tmp278 = weak_mat_tmp107*weak_mat_tmp18;
    const s_t weak_mat_tmp279 = weak_mat_tmp278*weak_mat_tmp39;
    const s_t weak_mat_tmp280 = s_t(2)*weak_mat_tmp34;
    const s_t weak_mat_tmp281 = weak_mat_tmp280 + weak_mat_tmp42;
    const s_t weak_mat_tmp282 = s_t(2)*weak_mat_tmp30;
    const s_t weak_mat_tmp283 = weak_mat_tmp282 + weak_mat_tmp44;
    const s_t weak_mat_tmp284 = weak_mat_tmp112*weak_mat_tmp60;
    const s_t weak_mat_tmp285 = weak_mat_tmp112*weak_mat_tmp68;
    const s_t weak_mat_tmp286 = weak_mat_tmp151*weak_mat_tmp276;
    const s_t weak_mat_tmp287 = weak_mat_tmp19*weak_mat_tmp263;
    const s_t weak_mat_tmp288 = weak_mat_tmp107*weak_mat_tmp19;
    const s_t weak_mat_tmp289 = weak_mat_tmp23*weak_mat_tmp288;
    const s_t weak_mat_tmp290 = gu[5]*weak_mat_tmp289 + weak_mat_tmp137*weak_mat_tmp287;
    const s_t weak_mat_tmp291 = s_t(2)*weak_mat_tmp55;
    const s_t weak_mat_tmp292 = weak_mat_tmp116*weak_mat_tmp60;
    const s_t weak_mat_tmp293 = weak_mat_tmp145*weak_mat_tmp292 + weak_mat_tmp146*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp97);
    const s_t weak_mat_tmp294 = weak_mat_tmp120*weak_mat_tmp276;
    const s_t weak_mat_tmp295 = gu[6]*weak_mat_tmp289 + weak_mat_tmp124*weak_mat_tmp287;
    const s_t weak_mat_tmp296 = weak_mat_tmp114*weak_mat_tmp2;
    const s_t weak_mat_tmp297 = gu[7]*weak_mat_tmp115;
    const s_t weak_mat_tmp298 = weak_mat_tmp129*weak_mat_tmp292 + weak_mat_tmp133*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp297);
    const s_t weak_mat_tmp299 = weak_mat_tmp186*weak_mat_tmp276;
    const s_t weak_mat_tmp300 = weak_mat_tmp1*weak_mat_tmp23;
    const s_t weak_mat_tmp301 = weak_mat_tmp174*weak_mat_tmp287 + weak_mat_tmp288*weak_mat_tmp300;
    const s_t weak_mat_tmp302 = s_t(2)*weak_mat_tmp50;
    const s_t weak_mat_tmp303 = weak_mat_tmp180*weak_mat_tmp292 + weak_mat_tmp181*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp81);
    const s_t weak_mat_tmp304 = gu[2]*weak_mat_tmp159;
    const s_t weak_mat_tmp305 = weak_mat_tmp138*weak_mat_tmp288 + weak_mat_tmp158*weak_mat_tmp287 - weak_mat_tmp304;
    const s_t weak_mat_tmp306 = gu[2]*weak_mat_tmp147;
    const s_t weak_mat_tmp307 = weak_mat_tmp163*weak_mat_tmp292 + weak_mat_tmp164*weak_mat_tmp284 - weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp13 - s_t(2)*weak_mat_tmp87);
    const s_t weak_mat_tmp308 = gu[2]*weak_mat_tmp154;
    const s_t weak_mat_tmp309 = weak_mat_tmp168*weak_mat_tmp276 + weak_mat_tmp308;
    const s_t weak_mat_tmp310 = weak_mat_tmp140*weak_mat_tmp76;
    const s_t weak_mat_tmp311 = weak_mat_tmp175*weak_mat_tmp288 + weak_mat_tmp190*weak_mat_tmp287 + weak_mat_tmp310;
    const s_t weak_mat_tmp312 = gu[1]*weak_mat_tmp147;
    const s_t weak_mat_tmp313 = weak_mat_tmp194*weak_mat_tmp292 + weak_mat_tmp195*weak_mat_tmp284 + weak_mat_tmp312 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp12 + s_t(4)*weak_mat_tmp70);
    const s_t weak_mat_tmp314 = gu[1]*weak_mat_tmp154;
    const s_t weak_mat_tmp315 = weak_mat_tmp200*weak_mat_tmp276 - weak_mat_tmp314;
    const s_t weak_mat_tmp316 = weak_mat_tmp10*weak_mat_tmp186;
    const s_t weak_mat_tmp317 = weak_mat_tmp14*weak_mat_tmp316;
    const s_t weak_mat_tmp318 = weak_mat_tmp174*weak_mat_tmp18;
    const s_t weak_mat_tmp319 = weak_mat_tmp318*weak_mat_tmp39;
    const s_t weak_mat_tmp320 = s_t(2)*weak_mat_tmp28;
    const s_t weak_mat_tmp321 = weak_mat_tmp207 + weak_mat_tmp320;
    const s_t weak_mat_tmp322 = weak_mat_tmp181*weak_mat_tmp60;
    const s_t weak_mat_tmp323 = weak_mat_tmp180*weak_mat_tmp68;
    const s_t weak_mat_tmp324 = weak_mat_tmp151*weak_mat_tmp316;
    const s_t weak_mat_tmp325 = weak_mat_tmp174*weak_mat_tmp19;
    const s_t weak_mat_tmp326 = gu[5]*weak_mat_tmp23;
    const s_t weak_mat_tmp327 = weak_mat_tmp19*weak_mat_tmp300;
    const s_t weak_mat_tmp328 = weak_mat_tmp137*weak_mat_tmp327 + weak_mat_tmp325*weak_mat_tmp326;
    const s_t weak_mat_tmp329 = s_t(2)*weak_mat_tmp63;
    const s_t weak_mat_tmp330 = weak_mat_tmp180*weak_mat_tmp60;
    const s_t weak_mat_tmp331 = weak_mat_tmp145*weak_mat_tmp322 + weak_mat_tmp146*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp217 - weak_mat_tmp329);
    const s_t weak_mat_tmp332 = weak_mat_tmp168*weak_mat_tmp316;
    const s_t weak_mat_tmp333 = weak_mat_tmp138*weak_mat_tmp325 + weak_mat_tmp158*weak_mat_tmp327;
    const s_t weak_mat_tmp334 = gu[6]*weak_mat_tmp113;
    const s_t weak_mat_tmp335 = weak_mat_tmp163*weak_mat_tmp322 + weak_mat_tmp164*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp334);
    const s_t weak_mat_tmp336 = gu[6]*weak_mat_tmp23;
    const s_t weak_mat_tmp337 = weak_mat_tmp124*weak_mat_tmp327 + weak_mat_tmp304 + weak_mat_tmp325*weak_mat_tmp336;
    const s_t weak_mat_tmp338 = weak_mat_tmp129*weak_mat_tmp322 + weak_mat_tmp133*weak_mat_tmp330 + weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*gu[6]*weak_mat_tmp1 - s_t(2)*weak_mat_tmp13);
    const s_t weak_mat_tmp339 = weak_mat_tmp120*weak_mat_tmp316 - weak_mat_tmp308;
    const s_t weak_mat_tmp340 = weak_mat_tmp140*weak_mat_tmp24;
    const s_t weak_mat_tmp341 = weak_mat_tmp175*weak_mat_tmp325 + weak_mat_tmp190*weak_mat_tmp327 - weak_mat_tmp340;
    const s_t weak_mat_tmp342 = weak_mat_tmp147*weak_mat_tmp7;
    const s_t weak_mat_tmp343 = weak_mat_tmp194*weak_mat_tmp322 + weak_mat_tmp195*weak_mat_tmp330 - weak_mat_tmp342 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp0 + s_t(4)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp344 = weak_mat_tmp154*weak_mat_tmp7;
    const s_t weak_mat_tmp345 = weak_mat_tmp200*weak_mat_tmp316 + weak_mat_tmp344;
    const s_t weak_mat_tmp346 = weak_mat_tmp10*weak_mat_tmp151;
    const s_t weak_mat_tmp347 = weak_mat_tmp14*weak_mat_tmp346;
    const s_t weak_mat_tmp348 = weak_mat_tmp137*weak_mat_tmp18;
    const s_t weak_mat_tmp349 = weak_mat_tmp348*weak_mat_tmp39;
    const s_t weak_mat_tmp350 = weak_mat_tmp146*weak_mat_tmp60;
    const s_t weak_mat_tmp351 = weak_mat_tmp145*weak_mat_tmp68;
    const s_t weak_mat_tmp352 = weak_mat_tmp200*weak_mat_tmp346;
    const s_t weak_mat_tmp353 = weak_mat_tmp19*weak_mat_tmp326;
    const s_t weak_mat_tmp354 = weak_mat_tmp137*weak_mat_tmp19;
    const s_t weak_mat_tmp355 = weak_mat_tmp175*weak_mat_tmp354 + weak_mat_tmp190*weak_mat_tmp353;
    const s_t weak_mat_tmp356 = weak_mat_tmp145*weak_mat_tmp60;
    const s_t weak_mat_tmp357 = weak_mat_tmp194*weak_mat_tmp350 + weak_mat_tmp195*weak_mat_tmp356 + weak_mat_tmp47*(-weak_mat_tmp297 - weak_mat_tmp334);
    const s_t weak_mat_tmp358 = weak_mat_tmp124*weak_mat_tmp353 - weak_mat_tmp310 + weak_mat_tmp336*weak_mat_tmp354;
    const s_t weak_mat_tmp359 = weak_mat_tmp129*weak_mat_tmp350 + weak_mat_tmp133*weak_mat_tmp356 - weak_mat_tmp312 + weak_mat_tmp47*(s_t(4)*gu[5]*gu[6] - s_t(2)*weak_mat_tmp70);
    const s_t weak_mat_tmp360 = weak_mat_tmp120*weak_mat_tmp346 + weak_mat_tmp314;
    const s_t weak_mat_tmp361 = weak_mat_tmp138*weak_mat_tmp354 + weak_mat_tmp158*weak_mat_tmp353 + weak_mat_tmp340;
    const s_t weak_mat_tmp362 = weak_mat_tmp163*weak_mat_tmp350 + weak_mat_tmp164*weak_mat_tmp356 + weak_mat_tmp342 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp0 - s_t(2)*weak_mat_tmp20);
    const s_t weak_mat_tmp363 = weak_mat_tmp168*weak_mat_tmp346 - weak_mat_tmp344;
    const s_t weak_mat_tmp364 = weak_mat_tmp10*weak_mat_tmp120;
    const s_t weak_mat_tmp365 = weak_mat_tmp14*weak_mat_tmp364;
    const s_t weak_mat_tmp366 = weak_mat_tmp124*weak_mat_tmp18;
    const s_t weak_mat_tmp367 = weak_mat_tmp366*weak_mat_tmp39;
    const s_t weak_mat_tmp368 = weak_mat_tmp280 + weak_mat_tmp41;
    const s_t weak_mat_tmp369 = weak_mat_tmp282 + weak_mat_tmp45;
    const s_t weak_mat_tmp370 = weak_mat_tmp129*weak_mat_tmp60;
    const s_t weak_mat_tmp371 = weak_mat_tmp129*weak_mat_tmp68;
    const s_t weak_mat_tmp372 = weak_mat_tmp168*weak_mat_tmp364;
    const s_t weak_mat_tmp373 = weak_mat_tmp19*weak_mat_tmp336;
    const s_t weak_mat_tmp374 = weak_mat_tmp124*weak_mat_tmp19;
    const s_t weak_mat_tmp375 = weak_mat_tmp138*weak_mat_tmp374 + weak_mat_tmp158*weak_mat_tmp373;
    const s_t weak_mat_tmp376 = weak_mat_tmp133*weak_mat_tmp60;
    const s_t weak_mat_tmp377 = weak_mat_tmp163*weak_mat_tmp376 + weak_mat_tmp164*weak_mat_tmp370 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp82);
    const s_t weak_mat_tmp378 = weak_mat_tmp200*weak_mat_tmp364;
    const s_t weak_mat_tmp379 = weak_mat_tmp175*weak_mat_tmp374 + weak_mat_tmp190*weak_mat_tmp373;
    const s_t weak_mat_tmp380 = weak_mat_tmp194*weak_mat_tmp376 + weak_mat_tmp195*weak_mat_tmp370 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp96);
    const s_t weak_mat_tmp381 = weak_mat_tmp10*weak_mat_tmp168;
    const s_t weak_mat_tmp382 = weak_mat_tmp14*weak_mat_tmp381;
    const s_t weak_mat_tmp383 = weak_mat_tmp158*weak_mat_tmp18;
    const s_t weak_mat_tmp384 = weak_mat_tmp383*weak_mat_tmp39;
    const s_t weak_mat_tmp385 = weak_mat_tmp206 + weak_mat_tmp320;
    const s_t weak_mat_tmp386 = weak_mat_tmp163*weak_mat_tmp60;
    const s_t weak_mat_tmp387 = weak_mat_tmp163*weak_mat_tmp68;
    const s_t weak_mat_tmp388 = weak_mat_tmp200*weak_mat_tmp381;
    const s_t weak_mat_tmp389 = weak_mat_tmp138*weak_mat_tmp19*weak_mat_tmp190 + weak_mat_tmp158*weak_mat_tmp175*weak_mat_tmp19;
    const s_t weak_mat_tmp390 = weak_mat_tmp194*weak_mat_tmp60;
    const s_t weak_mat_tmp391 = weak_mat_tmp164*weak_mat_tmp390 + weak_mat_tmp195*weak_mat_tmp386 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp329);
    const s_t weak_mat_tmp392 = weak_mat_tmp10*weak_mat_tmp14*weak_mat_tmp200;
    const s_t weak_mat_tmp393 = weak_mat_tmp18*weak_mat_tmp190*weak_mat_tmp39;
    const s_t weak_mat_tmp394 = weak_mat_tmp194*weak_mat_tmp68;
    const s_t material0 = trial_grad[0]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp22*weak_mat_tmp24 + weak_mat_tmp25*weak_mat_tmp40) + c2*(weak_mat_tmp47*(weak_mat_tmp43 + weak_mat_tmp46) + s_t(2)*weak_mat_tmp48*weak_mat_tmp61 + weak_mat_tmp62*weak_mat_tmp69) + weak_mat_tmp10*pow_2(weak_mat_tmp4) + weak_mat_tmp16*weak_mat_tmp3) + trial_grad[1]*(c1*(weak_mat_tmp40*weak_mat_tmp74 + weak_mat_tmp79) + c2*(weak_mat_tmp69*weak_mat_tmp80 + weak_mat_tmp86) + weak_mat_tmp16*weak_mat_tmp71 + weak_mat_tmp73) + trial_grad[2]*(c1*(weak_mat_tmp40*weak_mat_tmp91 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp69*weak_mat_tmp95) + weak_mat_tmp16*weak_mat_tmp90 + weak_mat_tmp89) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp40 + weak_mat_tmp108) + c2*(weak_mat_tmp109*weak_mat_tmp69 + weak_mat_tmp117) + weak_mat_tmp102*weak_mat_tmp16 + weak_mat_tmp104) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp40 + weak_mat_tmp178) + c2*(weak_mat_tmp179*weak_mat_tmp69 + weak_mat_tmp183) + weak_mat_tmp16*weak_mat_tmp184 + weak_mat_tmp187) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp40 + weak_mat_tmp142) + c2*(weak_mat_tmp143*weak_mat_tmp69 + weak_mat_tmp149) + weak_mat_tmp152*weak_mat_tmp16 + weak_mat_tmp156) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp40 + weak_mat_tmp125) + c2*(weak_mat_tmp126*weak_mat_tmp69 + weak_mat_tmp134) + weak_mat_tmp121 + weak_mat_tmp122*weak_mat_tmp16) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp40 + weak_mat_tmp161) + c2*(weak_mat_tmp162*weak_mat_tmp69 + weak_mat_tmp166) + weak_mat_tmp16*weak_mat_tmp169 + weak_mat_tmp171) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp40 + weak_mat_tmp192) + c2*(weak_mat_tmp193*weak_mat_tmp69 + weak_mat_tmp197) + weak_mat_tmp16*weak_mat_tmp198 + weak_mat_tmp201);
    const s_t material1 = trial_grad[0]*(c1*(weak_mat_tmp205*weak_mat_tmp25 + weak_mat_tmp79) + c2*(weak_mat_tmp210*weak_mat_tmp62 + weak_mat_tmp86) + weak_mat_tmp203*weak_mat_tmp3 + weak_mat_tmp73) + trial_grad[1]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp204*weak_mat_tmp76 + weak_mat_tmp205*weak_mat_tmp74) + c2*(s_t(2)*weak_mat_tmp209*weak_mat_tmp83 + weak_mat_tmp210*weak_mat_tmp80 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp43)) + weak_mat_tmp10*pow_2(weak_mat_tmp72) + weak_mat_tmp203*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp205*weak_mat_tmp91 + weak_mat_tmp215) + c2*(weak_mat_tmp210*weak_mat_tmp95 + weak_mat_tmp219) + weak_mat_tmp203*weak_mat_tmp90 + weak_mat_tmp211) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp205 + weak_mat_tmp238) + c2*(weak_mat_tmp109*weak_mat_tmp210 + weak_mat_tmp239) + weak_mat_tmp102*weak_mat_tmp203 + weak_mat_tmp240) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp205 + weak_mat_tmp226) + c2*(weak_mat_tmp179*weak_mat_tmp210 + weak_mat_tmp228) + weak_mat_tmp184*weak_mat_tmp203 + weak_mat_tmp224) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp205 + weak_mat_tmp230) + c2*(weak_mat_tmp143*weak_mat_tmp210 + weak_mat_tmp232) + weak_mat_tmp152*weak_mat_tmp203 + weak_mat_tmp234) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp205 + weak_mat_tmp235) + c2*(weak_mat_tmp126*weak_mat_tmp210 + weak_mat_tmp236) + weak_mat_tmp122*weak_mat_tmp203 + weak_mat_tmp237) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp205 + weak_mat_tmp221) + c2*(weak_mat_tmp162*weak_mat_tmp210 + weak_mat_tmp223) + weak_mat_tmp169*weak_mat_tmp203 + weak_mat_tmp220) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp205 + weak_mat_tmp242) + c2*(weak_mat_tmp193*weak_mat_tmp210 + weak_mat_tmp244) + weak_mat_tmp198*weak_mat_tmp203 + weak_mat_tmp246);
    const s_t material2 = trial_grad[0]*(c1*(weak_mat_tmp25*weak_mat_tmp250 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp252*weak_mat_tmp62) + weak_mat_tmp248*weak_mat_tmp3 + weak_mat_tmp89) + trial_grad[1]*(c1*(weak_mat_tmp215 + weak_mat_tmp250*weak_mat_tmp74) + c2*(weak_mat_tmp219 + weak_mat_tmp252*weak_mat_tmp80) + weak_mat_tmp211 + weak_mat_tmp248*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp214*weak_mat_tmp249 + weak_mat_tmp250*weak_mat_tmp91) + c2*(s_t(2)*weak_mat_tmp251*weak_mat_tmp98 + weak_mat_tmp252*weak_mat_tmp95 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp46)) + weak_mat_tmp10*pow_2(weak_mat_tmp88) + weak_mat_tmp248*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp250 + weak_mat_tmp264) + c2*(weak_mat_tmp109*weak_mat_tmp252 + weak_mat_tmp265) + weak_mat_tmp102*weak_mat_tmp248 + weak_mat_tmp266) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp250 + weak_mat_tmp273) + c2*(weak_mat_tmp179*weak_mat_tmp252 + weak_mat_tmp274) + weak_mat_tmp184*weak_mat_tmp248 + weak_mat_tmp275) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp250 + weak_mat_tmp257) + c2*(weak_mat_tmp143*weak_mat_tmp252 + weak_mat_tmp259) + weak_mat_tmp152*weak_mat_tmp248 + weak_mat_tmp253) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp250 + weak_mat_tmp270) + c2*(weak_mat_tmp126*weak_mat_tmp252 + weak_mat_tmp271) + weak_mat_tmp122*weak_mat_tmp248 + weak_mat_tmp272) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp250 + weak_mat_tmp267) + c2*(weak_mat_tmp162*weak_mat_tmp252 + weak_mat_tmp268) + weak_mat_tmp169*weak_mat_tmp248 + weak_mat_tmp269) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp250 + weak_mat_tmp261) + c2*(weak_mat_tmp193*weak_mat_tmp252 + weak_mat_tmp262) + weak_mat_tmp198*weak_mat_tmp248 + weak_mat_tmp260);
    const s_t material3 = trial_grad[0]*(c1*(weak_mat_tmp108 + weak_mat_tmp25*weak_mat_tmp279) + c2*(weak_mat_tmp117 + weak_mat_tmp285*weak_mat_tmp62) + weak_mat_tmp104 + weak_mat_tmp277*weak_mat_tmp3) + trial_grad[1]*(c1*(weak_mat_tmp238 + weak_mat_tmp279*weak_mat_tmp74) + c2*(weak_mat_tmp239 + weak_mat_tmp285*weak_mat_tmp80) + weak_mat_tmp240 + weak_mat_tmp277*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp264 + weak_mat_tmp279*weak_mat_tmp91) + c2*(weak_mat_tmp265 + weak_mat_tmp285*weak_mat_tmp95) + weak_mat_tmp266 + weak_mat_tmp277*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp279 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp263*weak_mat_tmp278) + c2*(weak_mat_tmp109*weak_mat_tmp285 + s_t(2)*weak_mat_tmp116*weak_mat_tmp284 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp283)) + weak_mat_tmp10*pow_2(weak_mat_tmp103) + weak_mat_tmp102*weak_mat_tmp277) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp279 + weak_mat_tmp301) + c2*(weak_mat_tmp179*weak_mat_tmp285 + weak_mat_tmp303) + weak_mat_tmp184*weak_mat_tmp277 + weak_mat_tmp299) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp279 + weak_mat_tmp290) + c2*(weak_mat_tmp143*weak_mat_tmp285 + weak_mat_tmp293) + weak_mat_tmp152*weak_mat_tmp277 + weak_mat_tmp286) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp279 + weak_mat_tmp295) + c2*(weak_mat_tmp126*weak_mat_tmp285 + weak_mat_tmp298) + weak_mat_tmp122*weak_mat_tmp277 + weak_mat_tmp294) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp279 + weak_mat_tmp305) + c2*(weak_mat_tmp162*weak_mat_tmp285 + weak_mat_tmp307) + weak_mat_tmp169*weak_mat_tmp277 + weak_mat_tmp309) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp279 + weak_mat_tmp311) + c2*(weak_mat_tmp193*weak_mat_tmp285 + weak_mat_tmp313) + weak_mat_tmp198*weak_mat_tmp277 + weak_mat_tmp315);
    const s_t material4 = trial_grad[0]*(c1*(weak_mat_tmp178 + weak_mat_tmp25*weak_mat_tmp319) + c2*(weak_mat_tmp183 + weak_mat_tmp323*weak_mat_tmp62) + weak_mat_tmp187 + weak_mat_tmp3*weak_mat_tmp317) + trial_grad[1]*(c1*(weak_mat_tmp226 + weak_mat_tmp319*weak_mat_tmp74) + c2*(weak_mat_tmp228 + weak_mat_tmp323*weak_mat_tmp80) + weak_mat_tmp224 + weak_mat_tmp317*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp273 + weak_mat_tmp319*weak_mat_tmp91) + c2*(weak_mat_tmp274 + weak_mat_tmp323*weak_mat_tmp95) + weak_mat_tmp275 + weak_mat_tmp317*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp319 + weak_mat_tmp301) + c2*(weak_mat_tmp109*weak_mat_tmp323 + weak_mat_tmp303) + weak_mat_tmp102*weak_mat_tmp317 + weak_mat_tmp299) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp319 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp300*weak_mat_tmp318) + c2*(weak_mat_tmp179*weak_mat_tmp323 + s_t(2)*weak_mat_tmp180*weak_mat_tmp322 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp186) + weak_mat_tmp184*weak_mat_tmp317) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp319 + weak_mat_tmp328) + c2*(weak_mat_tmp143*weak_mat_tmp323 + weak_mat_tmp331) + weak_mat_tmp152*weak_mat_tmp317 + weak_mat_tmp324) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp319 + weak_mat_tmp337) + c2*(weak_mat_tmp126*weak_mat_tmp323 + weak_mat_tmp338) + weak_mat_tmp122*weak_mat_tmp317 + weak_mat_tmp339) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp319 + weak_mat_tmp333) + c2*(weak_mat_tmp162*weak_mat_tmp323 + weak_mat_tmp335) + weak_mat_tmp169*weak_mat_tmp317 + weak_mat_tmp332) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp319 + weak_mat_tmp341) + c2*(weak_mat_tmp193*weak_mat_tmp323 + weak_mat_tmp343) + weak_mat_tmp198*weak_mat_tmp317 + weak_mat_tmp345);
    const s_t material5 = trial_grad[0]*(c1*(weak_mat_tmp142 + weak_mat_tmp25*weak_mat_tmp349) + c2*(weak_mat_tmp149 + weak_mat_tmp351*weak_mat_tmp62) + weak_mat_tmp156 + weak_mat_tmp3*weak_mat_tmp347) + trial_grad[1]*(c1*(weak_mat_tmp230 + weak_mat_tmp349*weak_mat_tmp74) + c2*(weak_mat_tmp232 + weak_mat_tmp351*weak_mat_tmp80) + weak_mat_tmp234 + weak_mat_tmp347*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp257 + weak_mat_tmp349*weak_mat_tmp91) + c2*(weak_mat_tmp259 + weak_mat_tmp351*weak_mat_tmp95) + weak_mat_tmp253 + weak_mat_tmp347*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp349 + weak_mat_tmp290) + c2*(weak_mat_tmp109*weak_mat_tmp351 + weak_mat_tmp293) + weak_mat_tmp102*weak_mat_tmp347 + weak_mat_tmp286) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp349 + weak_mat_tmp328) + c2*(weak_mat_tmp179*weak_mat_tmp351 + weak_mat_tmp331) + weak_mat_tmp184*weak_mat_tmp347 + weak_mat_tmp324) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp349 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp326*weak_mat_tmp348) + c2*(weak_mat_tmp143*weak_mat_tmp351 + s_t(2)*weak_mat_tmp145*weak_mat_tmp350 + weak_mat_tmp47*(weak_mat_tmp283 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp151) + weak_mat_tmp152*weak_mat_tmp347) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp349 + weak_mat_tmp358) + c2*(weak_mat_tmp126*weak_mat_tmp351 + weak_mat_tmp359) + weak_mat_tmp122*weak_mat_tmp347 + weak_mat_tmp360) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp349 + weak_mat_tmp361) + c2*(weak_mat_tmp162*weak_mat_tmp351 + weak_mat_tmp362) + weak_mat_tmp169*weak_mat_tmp347 + weak_mat_tmp363) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp349 + weak_mat_tmp355) + c2*(weak_mat_tmp193*weak_mat_tmp351 + weak_mat_tmp357) + weak_mat_tmp198*weak_mat_tmp347 + weak_mat_tmp352);
    const s_t material6 = trial_grad[0]*(c1*(weak_mat_tmp125 + weak_mat_tmp25*weak_mat_tmp367) + c2*(weak_mat_tmp134 + weak_mat_tmp371*weak_mat_tmp62) + weak_mat_tmp121 + weak_mat_tmp3*weak_mat_tmp365) + trial_grad[1]*(c1*(weak_mat_tmp235 + weak_mat_tmp367*weak_mat_tmp74) + c2*(weak_mat_tmp236 + weak_mat_tmp371*weak_mat_tmp80) + weak_mat_tmp237 + weak_mat_tmp365*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp270 + weak_mat_tmp367*weak_mat_tmp91) + c2*(weak_mat_tmp271 + weak_mat_tmp371*weak_mat_tmp95) + weak_mat_tmp272 + weak_mat_tmp365*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp367 + weak_mat_tmp295) + c2*(weak_mat_tmp109*weak_mat_tmp371 + weak_mat_tmp298) + weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp294) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp367 + weak_mat_tmp337) + c2*(weak_mat_tmp179*weak_mat_tmp371 + weak_mat_tmp338) + weak_mat_tmp184*weak_mat_tmp365 + weak_mat_tmp339) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp367 + weak_mat_tmp358) + c2*(weak_mat_tmp143*weak_mat_tmp371 + weak_mat_tmp359) + weak_mat_tmp152*weak_mat_tmp365 + weak_mat_tmp360) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp367 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp336*weak_mat_tmp366) + c2*(weak_mat_tmp126*weak_mat_tmp371 + s_t(2)*weak_mat_tmp133*weak_mat_tmp370 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp369)) + weak_mat_tmp10*pow_2(weak_mat_tmp120) + weak_mat_tmp122*weak_mat_tmp365) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp367 + weak_mat_tmp375) + c2*(weak_mat_tmp162*weak_mat_tmp371 + weak_mat_tmp377) + weak_mat_tmp169*weak_mat_tmp365 + weak_mat_tmp372) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp367 + weak_mat_tmp379) + c2*(weak_mat_tmp193*weak_mat_tmp371 + weak_mat_tmp380) + weak_mat_tmp198*weak_mat_tmp365 + weak_mat_tmp378);
    const s_t material7 = trial_grad[0]*(c1*(weak_mat_tmp161 + weak_mat_tmp25*weak_mat_tmp384) + c2*(weak_mat_tmp166 + weak_mat_tmp387*weak_mat_tmp62) + weak_mat_tmp171 + weak_mat_tmp3*weak_mat_tmp382) + trial_grad[1]*(c1*(weak_mat_tmp221 + weak_mat_tmp384*weak_mat_tmp74) + c2*(weak_mat_tmp223 + weak_mat_tmp387*weak_mat_tmp80) + weak_mat_tmp220 + weak_mat_tmp382*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp267 + weak_mat_tmp384*weak_mat_tmp91) + c2*(weak_mat_tmp268 + weak_mat_tmp387*weak_mat_tmp95) + weak_mat_tmp269 + weak_mat_tmp382*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp384 + weak_mat_tmp305) + c2*(weak_mat_tmp109*weak_mat_tmp387 + weak_mat_tmp307) + weak_mat_tmp102*weak_mat_tmp382 + weak_mat_tmp309) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp384 + weak_mat_tmp333) + c2*(weak_mat_tmp179*weak_mat_tmp387 + weak_mat_tmp335) + weak_mat_tmp184*weak_mat_tmp382 + weak_mat_tmp332) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp384 + weak_mat_tmp361) + c2*(weak_mat_tmp143*weak_mat_tmp387 + weak_mat_tmp362) + weak_mat_tmp152*weak_mat_tmp382 + weak_mat_tmp363) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp384 + weak_mat_tmp375) + c2*(weak_mat_tmp126*weak_mat_tmp387 + weak_mat_tmp377) + weak_mat_tmp122*weak_mat_tmp382 + weak_mat_tmp372) + trial_grad[7]*(c1*(s_t(4)*weak_mat_tmp138*weak_mat_tmp383 + weak_mat_tmp157*weak_mat_tmp384 + weak_mat_tmp19) + c2*(weak_mat_tmp162*weak_mat_tmp387 + s_t(2)*weak_mat_tmp164*weak_mat_tmp386 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp168) + weak_mat_tmp169*weak_mat_tmp382) + trial_grad[8]*(c1*(weak_mat_tmp189*weak_mat_tmp384 + weak_mat_tmp389) + c2*(weak_mat_tmp193*weak_mat_tmp387 + weak_mat_tmp391) + weak_mat_tmp198*weak_mat_tmp382 + weak_mat_tmp388);
    const s_t material8 = trial_grad[0]*(c1*(weak_mat_tmp192 + weak_mat_tmp25*weak_mat_tmp393) + c2*(weak_mat_tmp197 + weak_mat_tmp394*weak_mat_tmp62) + weak_mat_tmp201 + weak_mat_tmp3*weak_mat_tmp392) + trial_grad[1]*(c1*(weak_mat_tmp242 + weak_mat_tmp393*weak_mat_tmp74) + c2*(weak_mat_tmp244 + weak_mat_tmp394*weak_mat_tmp80) + weak_mat_tmp246 + weak_mat_tmp392*weak_mat_tmp71) + trial_grad[2]*(c1*(weak_mat_tmp261 + weak_mat_tmp393*weak_mat_tmp91) + c2*(weak_mat_tmp262 + weak_mat_tmp394*weak_mat_tmp95) + weak_mat_tmp260 + weak_mat_tmp392*weak_mat_tmp90) + trial_grad[3]*(c1*(weak_mat_tmp106*weak_mat_tmp393 + weak_mat_tmp311) + c2*(weak_mat_tmp109*weak_mat_tmp394 + weak_mat_tmp313) + weak_mat_tmp102*weak_mat_tmp392 + weak_mat_tmp315) + trial_grad[4]*(c1*(weak_mat_tmp173*weak_mat_tmp393 + weak_mat_tmp341) + c2*(weak_mat_tmp179*weak_mat_tmp394 + weak_mat_tmp343) + weak_mat_tmp184*weak_mat_tmp392 + weak_mat_tmp345) + trial_grad[5]*(c1*(weak_mat_tmp136*weak_mat_tmp393 + weak_mat_tmp355) + c2*(weak_mat_tmp143*weak_mat_tmp394 + weak_mat_tmp357) + weak_mat_tmp152*weak_mat_tmp392 + weak_mat_tmp352) + trial_grad[6]*(c1*(weak_mat_tmp123*weak_mat_tmp393 + weak_mat_tmp379) + c2*(weak_mat_tmp126*weak_mat_tmp394 + weak_mat_tmp380) + weak_mat_tmp122*weak_mat_tmp392 + weak_mat_tmp378) + trial_grad[7]*(c1*(weak_mat_tmp157*weak_mat_tmp393 + weak_mat_tmp389) + c2*(weak_mat_tmp162*weak_mat_tmp394 + weak_mat_tmp391) + weak_mat_tmp169*weak_mat_tmp392 + weak_mat_tmp388) + trial_grad[8]*(c1*(s_t(4)*weak_mat_tmp176*weak_mat_tmp190 + weak_mat_tmp189*weak_mat_tmp393 + weak_mat_tmp19) + c2*(weak_mat_tmp193*weak_mat_tmp394 + s_t(2)*weak_mat_tmp195*weak_mat_tmp390 + weak_mat_tmp47*(weak_mat_tmp369 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp200) + weak_mat_tmp198*weak_mat_tmp392);
    loperand[0] = qw * (material0 * adj_value0 + material1 * adj_value1 + material2 * adj_value2);
    loperand[1] = qw * (material0 * adj_value3 + material1 * adj_value4 + material2 * adj_value5);
    loperand[2] = qw * (material0 * adj_value6 + material1 * adj_value7 + material2 * adj_value8);
    loperand[3] = qw * (material3 * adj_value0 + material4 * adj_value1 + material5 * adj_value2);
    loperand[4] = qw * (material3 * adj_value3 + material4 * adj_value4 + material5 * adj_value5);
    loperand[5] = qw * (material3 * adj_value6 + material4 * adj_value7 + material5 * adj_value8);
    loperand[6] = qw * (material6 * adj_value0 + material7 * adj_value1 + material8 * adj_value2);
    loperand[7] = qw * (material6 * adj_value3 + material7 * adj_value4 + material8 * adj_value5);
    loperand[8] = qw * (material6 * adj_value6 + material7 * adj_value7 + material8 * adj_value8);
  }
};
#endif

} // namespace codegen
} // namespace sfem

#endif
