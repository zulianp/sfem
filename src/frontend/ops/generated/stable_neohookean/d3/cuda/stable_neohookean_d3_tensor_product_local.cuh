#ifndef STABLE_NEOHOOKEAN_D3_TENSOR_PRODUCT_LOCAL_CUH
#define STABLE_NEOHOOKEAN_D3_TENSOR_PRODUCT_LOCAL_CUH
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
static __host__ __device__ __forceinline__ void stable_neohookean_d3_tensor_product_objective_at_state_block(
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
        const s_t lmbda,
        const s_t mu,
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
    const s_t weak_obj_tmp4 = gu[0]*gu[8] - gu[0]*weak_obj_tmp3 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp2 + gu[4] + gu[8]*weak_obj_tmp0 - gu[8]*weak_obj_tmp1 + gu[8] + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu[0]) + s_t(2)*gu[0] + pow_2(gu[1]) + pow_2(gu[2]) + pow_2(gu[3]) + pow_2(gu[4]) + s_t(2)*gu[4] + pow_2(gu[5]) + pow_2(gu[6]) + pow_2(gu[7]) + pow_2(gu[8]) + s_t(2)*gu[8]));
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void stable_neohookean_d3_tensor_product_objective_block(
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
    stable_neohookean_d3_tensor_product_objective_at_state_block<s_t, NQ, NS>(geometry_stride, adj0, adj1, adj2, adj3, adj4, adj5, adj6, adj7, adj8, det0, shape_1d, grad_1d, q_weight_1d, lmbda, mu, u_streams, value);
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
    const s_t weak_obj_tmp4 = gu[0]*gu[8] - gu[0]*weak_obj_tmp3 + gu[0] + gu[1]*gu[5]*gu[6] + gu[2]*gu[3]*gu[7] + gu[4]*gu[8] - gu[4]*weak_obj_tmp2 + gu[4] + gu[8]*weak_obj_tmp0 - gu[8]*weak_obj_tmp1 + gu[8] + weak_obj_tmp0 - weak_obj_tmp1 - weak_obj_tmp2 - weak_obj_tmp3;
    value[step * value_stride + 0] += qw * det_value0 * (((s_t(1) / s_t(2)))*lmbda*pow_2(weak_obj_tmp4) - mu*weak_obj_tmp4 + ((s_t(1) / s_t(2)))*mu*(pow_2(gu[0]) + s_t(2)*gu[0] + pow_2(gu[1]) + pow_2(gu[2]) + pow_2(gu[3]) + pow_2(gu[4]) + s_t(2)*gu[4] + pow_2(gu[5]) + pow_2(gu[6]) + pow_2(gu[7]) + pow_2(gu[8]) + s_t(2)*gu[8]));
      }
    }
  }
}

template <typename s_t, int NQ, int NS, typename B>
static __host__ __device__ __forceinline__ void stable_neohookean_d3_tensor_product_gradient_block(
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
        const s_t lmbda,
        const s_t mu,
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
    const s_t weak_mat_tmp0 = gu[8] + s_t(1);
    const s_t weak_mat_tmp1 = gu[4] + s_t(1);
    const s_t weak_mat_tmp2 = -gu[1]*gu[5] + gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp3 = gu[0] + s_t(1);
    const s_t weak_mat_tmp4 = -gu[2]*gu[3] + gu[5]*weak_mat_tmp3;
    const s_t weak_mat_tmp5 = gu[0]*weak_mat_tmp1 + gu[4];
    const s_t weak_mat_tmp6 = gu[1]*gu[3];
    const s_t weak_mat_tmp7 = lmbda*(gu[6]*weak_mat_tmp2 + gu[7]*weak_mat_tmp4 + gu[8]*(weak_mat_tmp6 + s_t(-1)) - weak_mat_tmp0*weak_mat_tmp5 + weak_mat_tmp6);
    const s_t weak_mat_tmp8 = mu + weak_mat_tmp7;
    const s_t weak_mat_tmp9 = weak_mat_tmp0*weak_mat_tmp7;
    const s_t material0 = gu[5]*gu[7]*weak_mat_tmp8 - mu*(-gu[0] + gu[4]*weak_mat_tmp0 + gu[8]) - weak_mat_tmp1*weak_mat_tmp9;
    const s_t material1 = gu[1]*mu + weak_mat_tmp8*(gu[3]*weak_mat_tmp0 - gu[5]*gu[6]);
    const s_t material2 = gu[2]*mu + weak_mat_tmp8*(-gu[3]*gu[7] + gu[6]*weak_mat_tmp1);
    const s_t material3 = gu[3]*mu + weak_mat_tmp8*(gu[1]*weak_mat_tmp0 - gu[2]*gu[7]);
    const s_t material4 = gu[2]*gu[6]*weak_mat_tmp8 - mu*(gu[0]*weak_mat_tmp0 - gu[4] + gu[8]) - weak_mat_tmp3*weak_mat_tmp9;
    const s_t material5 = gu[5]*mu + weak_mat_tmp8*(-gu[1]*gu[6] + gu[7]*weak_mat_tmp3);
    const s_t material6 = gu[6]*mu + weak_mat_tmp2*weak_mat_tmp8;
    const s_t material7 = gu[7]*mu + weak_mat_tmp4*weak_mat_tmp8;
    const s_t material8 = -mu*(-gu[8] + weak_mat_tmp5) - weak_mat_tmp1*weak_mat_tmp3*weak_mat_tmp7 + weak_mat_tmp6*weak_mat_tmp8;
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
static __host__ __device__ __forceinline__ void stable_neohookean_d3_tensor_product_apply_block(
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
        const s_t lmbda,
        const s_t mu,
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
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda;
    const s_t weak_mat_tmp4 = weak_mat_tmp3*(-s_t(2)*weak_mat_tmp0 + s_t(2)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp5 = gu[3]*weak_mat_tmp2;
    const s_t weak_mat_tmp6 = gu[5]*gu[6] - weak_mat_tmp5;
    const s_t weak_mat_tmp7 = trial_grad[1]*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = gu[3]*gu[7];
    const s_t weak_mat_tmp9 = gu[6]*weak_mat_tmp1;
    const s_t weak_mat_tmp10 = weak_mat_tmp8 - weak_mat_tmp9;
    const s_t weak_mat_tmp11 = trial_grad[2]*weak_mat_tmp10;
    const s_t weak_mat_tmp12 = gu[1]*weak_mat_tmp2;
    const s_t weak_mat_tmp13 = gu[2]*gu[7] - weak_mat_tmp12;
    const s_t weak_mat_tmp14 = trial_grad[3]*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = gu[1]*gu[5];
    const s_t weak_mat_tmp16 = gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp17 = weak_mat_tmp15 - weak_mat_tmp16;
    const s_t weak_mat_tmp18 = trial_grad[6]*weak_mat_tmp17;
    const s_t weak_mat_tmp19 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp20 = gu[1]*gu[6];
    const s_t weak_mat_tmp21 = gu[0] + s_t(1);
    const s_t weak_mat_tmp22 = gu[7]*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = weak_mat_tmp20 - weak_mat_tmp22;
    const s_t weak_mat_tmp24 = gu[7]*mu;
    const s_t weak_mat_tmp25 = gu[0]*gu[4];
    const s_t weak_mat_tmp26 = gu[1]*gu[3];
    const s_t weak_mat_tmp27 = gu[2]*gu[6];
    const s_t weak_mat_tmp28 = gu[2]*gu[3];
    const s_t weak_mat_tmp29 = lmbda*(gu[0]*gu[8] - gu[0]*weak_mat_tmp0 + gu[0] + gu[4]*gu[8] - gu[4]*weak_mat_tmp27 + gu[4] + gu[5]*weak_mat_tmp20 + gu[7]*weak_mat_tmp28 + gu[8]*weak_mat_tmp25 - gu[8]*weak_mat_tmp26 + gu[8] - weak_mat_tmp0 + weak_mat_tmp25 - weak_mat_tmp26 - weak_mat_tmp27);
    const s_t weak_mat_tmp30 = gu[7]*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp24 - weak_mat_tmp30;
    const s_t weak_mat_tmp32 = gu[5]*weak_mat_tmp21;
    const s_t weak_mat_tmp33 = weak_mat_tmp28 - weak_mat_tmp32;
    const s_t weak_mat_tmp34 = gu[5]*mu;
    const s_t weak_mat_tmp35 = gu[5]*weak_mat_tmp29;
    const s_t weak_mat_tmp36 = weak_mat_tmp34 - weak_mat_tmp35;
    const s_t weak_mat_tmp37 = weak_mat_tmp2*weak_mat_tmp21 - weak_mat_tmp27;
    const s_t weak_mat_tmp38 = mu*weak_mat_tmp2;
    const s_t weak_mat_tmp39 = weak_mat_tmp2*weak_mat_tmp29;
    const s_t weak_mat_tmp40 = -weak_mat_tmp38 + weak_mat_tmp39;
    const s_t weak_mat_tmp41 = weak_mat_tmp1*weak_mat_tmp21 - weak_mat_tmp26;
    const s_t weak_mat_tmp42 = mu*weak_mat_tmp1;
    const s_t weak_mat_tmp43 = weak_mat_tmp1*weak_mat_tmp29;
    const s_t weak_mat_tmp44 = -weak_mat_tmp42 + weak_mat_tmp43;
    const s_t weak_mat_tmp45 = weak_mat_tmp3*(s_t(2)*gu[5]*gu[6] - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp46 = trial_grad[7]*weak_mat_tmp33;
    const s_t weak_mat_tmp47 = trial_grad[0]*weak_mat_tmp19;
    const s_t weak_mat_tmp48 = trial_grad[4]*weak_mat_tmp37;
    const s_t weak_mat_tmp49 = gu[6]*mu;
    const s_t weak_mat_tmp50 = gu[6]*weak_mat_tmp29;
    const s_t weak_mat_tmp51 = -weak_mat_tmp49 + weak_mat_tmp50;
    const s_t weak_mat_tmp52 = -weak_mat_tmp34 + weak_mat_tmp35;
    const s_t weak_mat_tmp53 = gu[3]*mu;
    const s_t weak_mat_tmp54 = gu[3]*weak_mat_tmp29;
    const s_t weak_mat_tmp55 = weak_mat_tmp53 - weak_mat_tmp54;
    const s_t weak_mat_tmp56 = weak_mat_tmp38 - weak_mat_tmp39;
    const s_t weak_mat_tmp57 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp8 - s_t(2)*weak_mat_tmp9);
    const s_t weak_mat_tmp58 = trial_grad[5]*weak_mat_tmp23;
    const s_t weak_mat_tmp59 = trial_grad[8]*weak_mat_tmp41;
    const s_t weak_mat_tmp60 = -weak_mat_tmp24 + weak_mat_tmp30;
    const s_t weak_mat_tmp61 = -weak_mat_tmp53 + weak_mat_tmp54;
    const s_t weak_mat_tmp62 = weak_mat_tmp49 - weak_mat_tmp50;
    const s_t weak_mat_tmp63 = weak_mat_tmp42 - weak_mat_tmp43;
    const s_t weak_mat_tmp64 = weak_mat_tmp3*(s_t(2)*gu[2]*gu[7] - s_t(2)*weak_mat_tmp12);
    const s_t weak_mat_tmp65 = gu[2]*mu;
    const s_t weak_mat_tmp66 = gu[2]*weak_mat_tmp29;
    const s_t weak_mat_tmp67 = -weak_mat_tmp65 + weak_mat_tmp66;
    const s_t weak_mat_tmp68 = gu[1]*mu;
    const s_t weak_mat_tmp69 = gu[1]*weak_mat_tmp29;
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
    const s_t material0 = trial_grad[0]*(mu + weak_mat_tmp19*weak_mat_tmp4) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp4 + weak_mat_tmp40) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp4 + weak_mat_tmp31) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp4 + weak_mat_tmp36) + trial_grad[8]*(weak_mat_tmp4*weak_mat_tmp41 + weak_mat_tmp44) + weak_mat_tmp11*weak_mat_tmp4 + weak_mat_tmp14*weak_mat_tmp4 + weak_mat_tmp18*weak_mat_tmp4 + weak_mat_tmp4*weak_mat_tmp7;
    const s_t material1 = trial_grad[1]*(mu + weak_mat_tmp45*weak_mat_tmp6) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp45 + weak_mat_tmp56) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp45 + weak_mat_tmp51) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp45 + weak_mat_tmp52) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp45 + weak_mat_tmp55) + weak_mat_tmp11*weak_mat_tmp45 + weak_mat_tmp45*weak_mat_tmp46 + weak_mat_tmp45*weak_mat_tmp47 + weak_mat_tmp45*weak_mat_tmp48;
    const s_t material2 = trial_grad[2]*(mu + weak_mat_tmp10*weak_mat_tmp57) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp57 + weak_mat_tmp60) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp57 + weak_mat_tmp62) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp57 + weak_mat_tmp63) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp57 + weak_mat_tmp61) + weak_mat_tmp47*weak_mat_tmp57 + weak_mat_tmp57*weak_mat_tmp58 + weak_mat_tmp57*weak_mat_tmp59 + weak_mat_tmp57*weak_mat_tmp7;
    const s_t material3 = trial_grad[1]*(weak_mat_tmp56 + weak_mat_tmp6*weak_mat_tmp64) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp64 + weak_mat_tmp60) + trial_grad[3]*(mu + weak_mat_tmp13*weak_mat_tmp64) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp64 + weak_mat_tmp67) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp64 + weak_mat_tmp70) + weak_mat_tmp18*weak_mat_tmp64 + weak_mat_tmp47*weak_mat_tmp64 + weak_mat_tmp48*weak_mat_tmp64 + weak_mat_tmp58*weak_mat_tmp64;
    const s_t material4 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp71 + weak_mat_tmp40) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp71 + weak_mat_tmp62) + trial_grad[4]*(mu + weak_mat_tmp37*weak_mat_tmp71) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp71 + weak_mat_tmp72) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp71 + weak_mat_tmp75) + weak_mat_tmp14*weak_mat_tmp71 + weak_mat_tmp46*weak_mat_tmp71 + weak_mat_tmp58*weak_mat_tmp71 + weak_mat_tmp7*weak_mat_tmp71;
    const s_t material5 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp76 + weak_mat_tmp31) + trial_grad[1]*(weak_mat_tmp51 + weak_mat_tmp6*weak_mat_tmp76) + trial_grad[5]*(mu + weak_mat_tmp23*weak_mat_tmp76) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp76 + weak_mat_tmp77) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp76 + weak_mat_tmp78) + weak_mat_tmp11*weak_mat_tmp76 + weak_mat_tmp14*weak_mat_tmp76 + weak_mat_tmp48*weak_mat_tmp76 + weak_mat_tmp59*weak_mat_tmp76;
    const s_t material6 = trial_grad[1]*(weak_mat_tmp52 + weak_mat_tmp6*weak_mat_tmp79) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp79 + weak_mat_tmp63) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp79 + weak_mat_tmp72) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp79 + weak_mat_tmp77) + trial_grad[6]*(mu + weak_mat_tmp17*weak_mat_tmp79) + weak_mat_tmp14*weak_mat_tmp79 + weak_mat_tmp46*weak_mat_tmp79 + weak_mat_tmp47*weak_mat_tmp79 + weak_mat_tmp59*weak_mat_tmp79;
    const s_t material7 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp80 + weak_mat_tmp36) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp80 + weak_mat_tmp61) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp80 + weak_mat_tmp67) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp80 + weak_mat_tmp78) + trial_grad[7]*(mu + weak_mat_tmp33*weak_mat_tmp80) + weak_mat_tmp18*weak_mat_tmp80 + weak_mat_tmp48*weak_mat_tmp80 + weak_mat_tmp59*weak_mat_tmp80 + weak_mat_tmp7*weak_mat_tmp80;
    const s_t material8 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp81 + weak_mat_tmp44) + trial_grad[1]*(weak_mat_tmp55 + weak_mat_tmp6*weak_mat_tmp81) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp81 + weak_mat_tmp70) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp81 + weak_mat_tmp75) + trial_grad[8]*(mu + weak_mat_tmp41*weak_mat_tmp81) + weak_mat_tmp11*weak_mat_tmp81 + weak_mat_tmp18*weak_mat_tmp81 + weak_mat_tmp46*weak_mat_tmp81 + weak_mat_tmp58*weak_mat_tmp81;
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
// stable_neohookean_d3_tensor_product_apply_point: the apply at one point, the apply block's point section; the device's apply on the
// FP64 matrix units reads it (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
struct stable_neohookean_d3_tensor_product_apply_point {
  static constexpr int n_parameters = 2;
  static constexpr bool reads_current = true;

  template <typename s_t>
  static __device__ __forceinline__ void point(const s_t *const RSTR parameters,
                                               const s_t *const RSTR grad_h_ref,
                                               const s_t *const RSTR gu_ref,
                                               const s_t *const RSTR adj,
                                               const s_t det,
                                               const s_t qw,
                                               s_t *const RSTR loperand) {
    const s_t lmbda = parameters[0];
    const s_t mu = parameters[1];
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
    const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda;
    const s_t weak_mat_tmp4 = weak_mat_tmp3*(-s_t(2)*weak_mat_tmp0 + s_t(2)*weak_mat_tmp1*weak_mat_tmp2);
    const s_t weak_mat_tmp5 = gu[3]*weak_mat_tmp2;
    const s_t weak_mat_tmp6 = gu[5]*gu[6] - weak_mat_tmp5;
    const s_t weak_mat_tmp7 = trial_grad[1]*weak_mat_tmp6;
    const s_t weak_mat_tmp8 = gu[3]*gu[7];
    const s_t weak_mat_tmp9 = gu[6]*weak_mat_tmp1;
    const s_t weak_mat_tmp10 = weak_mat_tmp8 - weak_mat_tmp9;
    const s_t weak_mat_tmp11 = trial_grad[2]*weak_mat_tmp10;
    const s_t weak_mat_tmp12 = gu[1]*weak_mat_tmp2;
    const s_t weak_mat_tmp13 = gu[2]*gu[7] - weak_mat_tmp12;
    const s_t weak_mat_tmp14 = trial_grad[3]*weak_mat_tmp13;
    const s_t weak_mat_tmp15 = gu[1]*gu[5];
    const s_t weak_mat_tmp16 = gu[2]*weak_mat_tmp1;
    const s_t weak_mat_tmp17 = weak_mat_tmp15 - weak_mat_tmp16;
    const s_t weak_mat_tmp18 = trial_grad[6]*weak_mat_tmp17;
    const s_t weak_mat_tmp19 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
    const s_t weak_mat_tmp20 = gu[1]*gu[6];
    const s_t weak_mat_tmp21 = gu[0] + s_t(1);
    const s_t weak_mat_tmp22 = gu[7]*weak_mat_tmp21;
    const s_t weak_mat_tmp23 = weak_mat_tmp20 - weak_mat_tmp22;
    const s_t weak_mat_tmp24 = gu[7]*mu;
    const s_t weak_mat_tmp25 = gu[0]*gu[4];
    const s_t weak_mat_tmp26 = gu[1]*gu[3];
    const s_t weak_mat_tmp27 = gu[2]*gu[6];
    const s_t weak_mat_tmp28 = gu[2]*gu[3];
    const s_t weak_mat_tmp29 = lmbda*(gu[0]*gu[8] - gu[0]*weak_mat_tmp0 + gu[0] + gu[4]*gu[8] - gu[4]*weak_mat_tmp27 + gu[4] + gu[5]*weak_mat_tmp20 + gu[7]*weak_mat_tmp28 + gu[8]*weak_mat_tmp25 - gu[8]*weak_mat_tmp26 + gu[8] - weak_mat_tmp0 + weak_mat_tmp25 - weak_mat_tmp26 - weak_mat_tmp27);
    const s_t weak_mat_tmp30 = gu[7]*weak_mat_tmp29;
    const s_t weak_mat_tmp31 = weak_mat_tmp24 - weak_mat_tmp30;
    const s_t weak_mat_tmp32 = gu[5]*weak_mat_tmp21;
    const s_t weak_mat_tmp33 = weak_mat_tmp28 - weak_mat_tmp32;
    const s_t weak_mat_tmp34 = gu[5]*mu;
    const s_t weak_mat_tmp35 = gu[5]*weak_mat_tmp29;
    const s_t weak_mat_tmp36 = weak_mat_tmp34 - weak_mat_tmp35;
    const s_t weak_mat_tmp37 = weak_mat_tmp2*weak_mat_tmp21 - weak_mat_tmp27;
    const s_t weak_mat_tmp38 = mu*weak_mat_tmp2;
    const s_t weak_mat_tmp39 = weak_mat_tmp2*weak_mat_tmp29;
    const s_t weak_mat_tmp40 = -weak_mat_tmp38 + weak_mat_tmp39;
    const s_t weak_mat_tmp41 = weak_mat_tmp1*weak_mat_tmp21 - weak_mat_tmp26;
    const s_t weak_mat_tmp42 = mu*weak_mat_tmp1;
    const s_t weak_mat_tmp43 = weak_mat_tmp1*weak_mat_tmp29;
    const s_t weak_mat_tmp44 = -weak_mat_tmp42 + weak_mat_tmp43;
    const s_t weak_mat_tmp45 = weak_mat_tmp3*(s_t(2)*gu[5]*gu[6] - s_t(2)*weak_mat_tmp5);
    const s_t weak_mat_tmp46 = trial_grad[7]*weak_mat_tmp33;
    const s_t weak_mat_tmp47 = trial_grad[0]*weak_mat_tmp19;
    const s_t weak_mat_tmp48 = trial_grad[4]*weak_mat_tmp37;
    const s_t weak_mat_tmp49 = gu[6]*mu;
    const s_t weak_mat_tmp50 = gu[6]*weak_mat_tmp29;
    const s_t weak_mat_tmp51 = -weak_mat_tmp49 + weak_mat_tmp50;
    const s_t weak_mat_tmp52 = -weak_mat_tmp34 + weak_mat_tmp35;
    const s_t weak_mat_tmp53 = gu[3]*mu;
    const s_t weak_mat_tmp54 = gu[3]*weak_mat_tmp29;
    const s_t weak_mat_tmp55 = weak_mat_tmp53 - weak_mat_tmp54;
    const s_t weak_mat_tmp56 = weak_mat_tmp38 - weak_mat_tmp39;
    const s_t weak_mat_tmp57 = weak_mat_tmp3*(s_t(2)*weak_mat_tmp8 - s_t(2)*weak_mat_tmp9);
    const s_t weak_mat_tmp58 = trial_grad[5]*weak_mat_tmp23;
    const s_t weak_mat_tmp59 = trial_grad[8]*weak_mat_tmp41;
    const s_t weak_mat_tmp60 = -weak_mat_tmp24 + weak_mat_tmp30;
    const s_t weak_mat_tmp61 = -weak_mat_tmp53 + weak_mat_tmp54;
    const s_t weak_mat_tmp62 = weak_mat_tmp49 - weak_mat_tmp50;
    const s_t weak_mat_tmp63 = weak_mat_tmp42 - weak_mat_tmp43;
    const s_t weak_mat_tmp64 = weak_mat_tmp3*(s_t(2)*gu[2]*gu[7] - s_t(2)*weak_mat_tmp12);
    const s_t weak_mat_tmp65 = gu[2]*mu;
    const s_t weak_mat_tmp66 = gu[2]*weak_mat_tmp29;
    const s_t weak_mat_tmp67 = -weak_mat_tmp65 + weak_mat_tmp66;
    const s_t weak_mat_tmp68 = gu[1]*mu;
    const s_t weak_mat_tmp69 = gu[1]*weak_mat_tmp29;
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
    const s_t material0 = trial_grad[0]*(mu + weak_mat_tmp19*weak_mat_tmp4) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp4 + weak_mat_tmp40) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp4 + weak_mat_tmp31) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp4 + weak_mat_tmp36) + trial_grad[8]*(weak_mat_tmp4*weak_mat_tmp41 + weak_mat_tmp44) + weak_mat_tmp11*weak_mat_tmp4 + weak_mat_tmp14*weak_mat_tmp4 + weak_mat_tmp18*weak_mat_tmp4 + weak_mat_tmp4*weak_mat_tmp7;
    const s_t material1 = trial_grad[1]*(mu + weak_mat_tmp45*weak_mat_tmp6) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp45 + weak_mat_tmp56) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp45 + weak_mat_tmp51) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp45 + weak_mat_tmp52) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp45 + weak_mat_tmp55) + weak_mat_tmp11*weak_mat_tmp45 + weak_mat_tmp45*weak_mat_tmp46 + weak_mat_tmp45*weak_mat_tmp47 + weak_mat_tmp45*weak_mat_tmp48;
    const s_t material2 = trial_grad[2]*(mu + weak_mat_tmp10*weak_mat_tmp57) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp57 + weak_mat_tmp60) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp57 + weak_mat_tmp62) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp57 + weak_mat_tmp63) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp57 + weak_mat_tmp61) + weak_mat_tmp47*weak_mat_tmp57 + weak_mat_tmp57*weak_mat_tmp58 + weak_mat_tmp57*weak_mat_tmp59 + weak_mat_tmp57*weak_mat_tmp7;
    const s_t material3 = trial_grad[1]*(weak_mat_tmp56 + weak_mat_tmp6*weak_mat_tmp64) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp64 + weak_mat_tmp60) + trial_grad[3]*(mu + weak_mat_tmp13*weak_mat_tmp64) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp64 + weak_mat_tmp67) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp64 + weak_mat_tmp70) + weak_mat_tmp18*weak_mat_tmp64 + weak_mat_tmp47*weak_mat_tmp64 + weak_mat_tmp48*weak_mat_tmp64 + weak_mat_tmp58*weak_mat_tmp64;
    const s_t material4 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp71 + weak_mat_tmp40) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp71 + weak_mat_tmp62) + trial_grad[4]*(mu + weak_mat_tmp37*weak_mat_tmp71) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp71 + weak_mat_tmp72) + trial_grad[8]*(weak_mat_tmp41*weak_mat_tmp71 + weak_mat_tmp75) + weak_mat_tmp14*weak_mat_tmp71 + weak_mat_tmp46*weak_mat_tmp71 + weak_mat_tmp58*weak_mat_tmp71 + weak_mat_tmp7*weak_mat_tmp71;
    const s_t material5 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp76 + weak_mat_tmp31) + trial_grad[1]*(weak_mat_tmp51 + weak_mat_tmp6*weak_mat_tmp76) + trial_grad[5]*(mu + weak_mat_tmp23*weak_mat_tmp76) + trial_grad[6]*(weak_mat_tmp17*weak_mat_tmp76 + weak_mat_tmp77) + trial_grad[7]*(weak_mat_tmp33*weak_mat_tmp76 + weak_mat_tmp78) + weak_mat_tmp11*weak_mat_tmp76 + weak_mat_tmp14*weak_mat_tmp76 + weak_mat_tmp48*weak_mat_tmp76 + weak_mat_tmp59*weak_mat_tmp76;
    const s_t material6 = trial_grad[1]*(weak_mat_tmp52 + weak_mat_tmp6*weak_mat_tmp79) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp79 + weak_mat_tmp63) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp79 + weak_mat_tmp72) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp79 + weak_mat_tmp77) + trial_grad[6]*(mu + weak_mat_tmp17*weak_mat_tmp79) + weak_mat_tmp14*weak_mat_tmp79 + weak_mat_tmp46*weak_mat_tmp79 + weak_mat_tmp47*weak_mat_tmp79 + weak_mat_tmp59*weak_mat_tmp79;
    const s_t material7 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp80 + weak_mat_tmp36) + trial_grad[2]*(weak_mat_tmp10*weak_mat_tmp80 + weak_mat_tmp61) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp80 + weak_mat_tmp67) + trial_grad[5]*(weak_mat_tmp23*weak_mat_tmp80 + weak_mat_tmp78) + trial_grad[7]*(mu + weak_mat_tmp33*weak_mat_tmp80) + weak_mat_tmp18*weak_mat_tmp80 + weak_mat_tmp48*weak_mat_tmp80 + weak_mat_tmp59*weak_mat_tmp80 + weak_mat_tmp7*weak_mat_tmp80;
    const s_t material8 = trial_grad[0]*(weak_mat_tmp19*weak_mat_tmp81 + weak_mat_tmp44) + trial_grad[1]*(weak_mat_tmp55 + weak_mat_tmp6*weak_mat_tmp81) + trial_grad[3]*(weak_mat_tmp13*weak_mat_tmp81 + weak_mat_tmp70) + trial_grad[4]*(weak_mat_tmp37*weak_mat_tmp81 + weak_mat_tmp75) + trial_grad[8]*(mu + weak_mat_tmp41*weak_mat_tmp81) + weak_mat_tmp11*weak_mat_tmp81 + weak_mat_tmp18*weak_mat_tmp81 + weak_mat_tmp46*weak_mat_tmp81 + weak_mat_tmp58*weak_mat_tmp81;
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
