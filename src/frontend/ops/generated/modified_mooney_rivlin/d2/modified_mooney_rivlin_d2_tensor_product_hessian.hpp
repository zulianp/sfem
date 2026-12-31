#ifndef MODIFIED_MOONEY_RIVLIN_D2_TENSOR_PRODUCT_HESSIAN_HPP
#define MODIFIED_MOONEY_RIVLIN_D2_TENSOR_PRODUCT_HESSIAN_HPP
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
#include "tensor_product_diagonal.hpp"
#include "sfem_TangentProjection.hpp"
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

template <typename s_t, int NQ, int NS, bool PROJECT = false>
static SFEM_INLINE void modified_mooney_rivlin_d2_tensor_product_direct_hessian_tensor_product_element_matrix(
    const s_t *const RSTR badj0,
    const s_t *const RSTR badj1,
    const s_t *const RSTR badj2,
    const s_t *const RSTR badj3,
    const s_t *const RSTR bdet0,
    const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t *const RSTR q_weight_1d,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const s_t bu_data[NS * 2],
    s_t *const RSTR element_matrix
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(NS > 0, "NS must be positive");
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NDOFS = NC * NS;
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NS1 = integer_root(NS, 2);
  static_assert(ipow(NQ1, 2) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 2) == NS, "NS must be tensor-product compatible");
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  s_t state_gradient_ref[NC * NQ * ND];
  for (int component = 0; component < NC; ++component) {
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2, NC>(
        shape_1d, grad_1d, bu_data, component,
        state_gradient_ref + component * NQ * ND);
  }
  auto point_tangent = [&](const int q, s_t *const RSTR D, s_t *const RSTR adj_q, s_t &weight) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const ptrdiff_t goff = q;
    const s_t adj_lane0 = badj0[goff];
    const s_t adj_lane1 = badj1[goff];
    const s_t adj_lane2 = badj2[goff];
    const s_t adj_lane3 = badj3[goff];
    const s_t det_lane0 = bdet0[goff];
    const s_t idet = s_t(1) / det_lane0;
    const s_t gu_ref0 = state_gradient_ref[q * ND];
    const s_t gu_ref1 = state_gradient_ref[q * ND + 1];
    const s_t gu_ref2 = state_gradient_ref[NQ * ND + q * ND];
    const s_t gu_ref3 = state_gradient_ref[NQ * ND + q * ND + 1];
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
    const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
    const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
    const s_t weak_hess_tmp0 = gu3 + s_t(1);
    const s_t weak_hess_tmp1 = pow_2(weak_hess_tmp0);
    const s_t weak_hess_tmp2 = gu1*gu2;
    const s_t weak_hess_tmp3 = gu0 + s_t(1);
    const s_t weak_hess_tmp4 = weak_hess_tmp0*weak_hess_tmp3 - weak_hess_tmp2;
    const s_t weak_hess_tmp5 = pow_m2(weak_hess_tmp4);
    const s_t weak_hess_tmp6 = kappa*weak_hess_tmp5;
    const s_t weak_hess_tmp7 = weak_hess_tmp1*weak_hess_tmp6;
    const s_t weak_hess_tmp8 = sfem_log1p_scalar(gu0*gu3 + gu0 + gu3 - weak_hess_tmp2);
    const s_t weak_hess_tmp9 = sfem_rcbrt(weak_hess_tmp4);
    const s_t weak_hess_tmp10 = pow_2(weak_hess_tmp9);
    const s_t weak_hess_tmp11 = pow_2(gu2);
    const s_t weak_hess_tmp12 = pow_2(weak_hess_tmp3);
    const s_t weak_hess_tmp13 = weak_hess_tmp11 + weak_hess_tmp12;
    const s_t weak_hess_tmp14 = pow_2(gu1);
    const s_t weak_hess_tmp15 = weak_hess_tmp1 + weak_hess_tmp14;
    const s_t weak_hess_tmp16 = weak_hess_tmp13 + weak_hess_tmp15;
    const s_t weak_hess_tmp17 = weak_hess_tmp16 + s_t(1);
    const s_t weak_hess_tmp18 = ((s_t(10) / s_t(9)))*weak_hess_tmp10*weak_hess_tmp17*weak_hess_tmp5;
    const s_t weak_hess_tmp19 = s_t(2)*weak_hess_tmp10;
    const s_t weak_hess_tmp20 = weak_hess_tmp0*weak_hess_tmp3;
    const s_t weak_hess_tmp21 = pow_m1(weak_hess_tmp4);
    const s_t weak_hess_tmp22 = weak_hess_tmp10*weak_hess_tmp21;
    const s_t weak_hess_tmp23 = ((s_t(8) / s_t(3)))*weak_hess_tmp22;
    const s_t weak_hess_tmp24 = weak_hess_tmp19 - weak_hess_tmp20*weak_hess_tmp23;
    const s_t weak_hess_tmp25 = weak_hess_tmp21*weak_hess_tmp9;
    const s_t weak_hess_tmp26 = gu1*weak_hess_tmp3;
    const s_t weak_hess_tmp27 = gu2*weak_hess_tmp0;
    const s_t weak_hess_tmp28 = weak_hess_tmp26 + weak_hess_tmp27;
    const s_t weak_hess_tmp29 = s_t(2)*gu1;
    const s_t weak_hess_tmp30 = s_t(2)*weak_hess_tmp3;
    const s_t weak_hess_tmp31 = s_t(2)*gu0 - weak_hess_tmp13*weak_hess_tmp30 + weak_hess_tmp16*weak_hess_tmp30 - weak_hess_tmp28*weak_hess_tmp29 + s_t(2);
    const s_t weak_hess_tmp32 = weak_hess_tmp5*weak_hess_tmp9;
    const s_t weak_hess_tmp33 = ((s_t(8) / s_t(3)))*weak_hess_tmp32;
    const s_t weak_hess_tmp34 = -(s_t(1) / s_t(2))*pow_2(weak_hess_tmp13) - (s_t(1) / s_t(2))*pow_2(weak_hess_tmp15) + ((s_t(1) / s_t(2)))*pow_2(weak_hess_tmp16) + weak_hess_tmp16 - pow_2(weak_hess_tmp28);
    const s_t weak_hess_tmp35 = pow_m3(weak_hess_tmp4);
    const s_t weak_hess_tmp36 = ((s_t(28) / s_t(9)))*weak_hess_tmp34*weak_hess_tmp35*weak_hess_tmp9;
    const s_t weak_hess_tmp37 = weak_hess_tmp27*weak_hess_tmp6;
    const s_t weak_hess_tmp38 = gu1*weak_hess_tmp0;
    const s_t weak_hess_tmp39 = ((s_t(4) / s_t(3)))*weak_hess_tmp22;
    const s_t weak_hess_tmp40 = weak_hess_tmp38*weak_hess_tmp39;
    const s_t weak_hess_tmp41 = gu2*weak_hess_tmp3;
    const s_t weak_hess_tmp42 = weak_hess_tmp39*weak_hess_tmp41;
    const s_t weak_hess_tmp43 = s_t(2)*weak_hess_tmp25;
    const s_t weak_hess_tmp44 = s_t(2)*gu1*weak_hess_tmp16 + s_t(2)*gu1 - weak_hess_tmp15*weak_hess_tmp29 - weak_hess_tmp28*weak_hess_tmp30;
    const s_t weak_hess_tmp45 = ((s_t(4) / s_t(3)))*weak_hess_tmp32;
    const s_t weak_hess_tmp46 = weak_hess_tmp0*weak_hess_tmp45;
    const s_t weak_hess_tmp47 = weak_hess_tmp38*weak_hess_tmp6;
    const s_t weak_hess_tmp48 = weak_hess_tmp26*weak_hess_tmp39;
    const s_t weak_hess_tmp49 = weak_hess_tmp27*weak_hess_tmp39;
    const s_t weak_hess_tmp50 = s_t(2)*gu2;
    const s_t weak_hess_tmp51 = s_t(2)*weak_hess_tmp0;
    const s_t weak_hess_tmp52 = s_t(2)*gu2*weak_hess_tmp16 + s_t(2)*gu2 - weak_hess_tmp13*weak_hess_tmp50 - weak_hess_tmp28*weak_hess_tmp51;
    const s_t weak_hess_tmp53 = weak_hess_tmp20*weak_hess_tmp6;
    const s_t weak_hess_tmp54 = kappa*weak_hess_tmp21*weak_hess_tmp8;
    const s_t weak_hess_tmp55 = ((s_t(2) / s_t(3)))*weak_hess_tmp17*weak_hess_tmp22;
    const s_t weak_hess_tmp56 = s_t(2)*gu3 - weak_hess_tmp15*weak_hess_tmp51 + weak_hess_tmp16*weak_hess_tmp51 - weak_hess_tmp28*weak_hess_tmp50 + s_t(2);
    const s_t weak_hess_tmp57 = weak_hess_tmp34*weak_hess_tmp45;
    const s_t weak_hess_tmp58 = weak_hess_tmp11*weak_hess_tmp6;
    const s_t weak_hess_tmp59 = weak_hess_tmp19 + weak_hess_tmp2*weak_hess_tmp23;
    const s_t weak_hess_tmp60 = weak_hess_tmp2*weak_hess_tmp6;
    const s_t weak_hess_tmp61 = weak_hess_tmp44*weak_hess_tmp45;
    const s_t weak_hess_tmp62 = weak_hess_tmp41*weak_hess_tmp6;
    const s_t weak_hess_tmp63 = weak_hess_tmp14*weak_hess_tmp6;
    const s_t weak_hess_tmp64 = weak_hess_tmp26*weak_hess_tmp6;
    const s_t weak_hess_tmp65 = weak_hess_tmp12*weak_hess_tmp6;
    D[0] = c1*(weak_hess_tmp1*weak_hess_tmp18 + weak_hess_tmp24) + c2*(-weak_hess_tmp0*weak_hess_tmp31*weak_hess_tmp33 + weak_hess_tmp1*weak_hess_tmp36 + weak_hess_tmp25*(s_t(2)*weak_hess_tmp1 + s_t(2))) - weak_hess_tmp7*weak_hess_tmp8 + weak_hess_tmp7;
    D[1] = c1*(-weak_hess_tmp18*weak_hess_tmp27 - weak_hess_tmp40 + weak_hess_tmp42) + c2*(((s_t(4) / s_t(3)))*gu2*weak_hess_tmp31*weak_hess_tmp5*weak_hess_tmp9 - weak_hess_tmp27*weak_hess_tmp36 - weak_hess_tmp27*weak_hess_tmp43 - weak_hess_tmp44*weak_hess_tmp46) + weak_hess_tmp37*weak_hess_tmp8 - weak_hess_tmp37;
    D[2] = c1*(-weak_hess_tmp18*weak_hess_tmp38 + weak_hess_tmp48 - weak_hess_tmp49) + c2*(((s_t(4) / s_t(3)))*gu1*weak_hess_tmp31*weak_hess_tmp5*weak_hess_tmp9 - weak_hess_tmp0*weak_hess_tmp25*weak_hess_tmp29 - weak_hess_tmp36*weak_hess_tmp38 - weak_hess_tmp46*weak_hess_tmp52) + weak_hess_tmp47*weak_hess_tmp8 - weak_hess_tmp47;
    D[3] = c1*(((s_t(10) / s_t(9)))*weak_hess_tmp0*weak_hess_tmp10*weak_hess_tmp17*weak_hess_tmp3*weak_hess_tmp5 - weak_hess_tmp1*weak_hess_tmp39 - weak_hess_tmp12*weak_hess_tmp39 - weak_hess_tmp55) + c2*(((s_t(28) / s_t(9)))*weak_hess_tmp0*weak_hess_tmp3*weak_hess_tmp34*weak_hess_tmp35*weak_hess_tmp9 + weak_hess_tmp21*weak_hess_tmp9*(s_t(4)*weak_hess_tmp0*weak_hess_tmp3 - s_t(2)*weak_hess_tmp2) - weak_hess_tmp3*weak_hess_tmp31*weak_hess_tmp45 - weak_hess_tmp46*weak_hess_tmp56 - weak_hess_tmp57) - weak_hess_tmp53*weak_hess_tmp8 + weak_hess_tmp53 + weak_hess_tmp54;
    D[5] = c1*(weak_hess_tmp11*weak_hess_tmp18 + weak_hess_tmp59) + c2*(gu2*weak_hess_tmp33*weak_hess_tmp44 + weak_hess_tmp11*weak_hess_tmp36 + weak_hess_tmp25*(s_t(2)*weak_hess_tmp11 + s_t(2))) - weak_hess_tmp58*weak_hess_tmp8 + weak_hess_tmp58;
    D[6] = c1*(weak_hess_tmp11*weak_hess_tmp39 + weak_hess_tmp14*weak_hess_tmp39 + weak_hess_tmp18*weak_hess_tmp2 + weak_hess_tmp55) + c2*(gu1*weak_hess_tmp61 + gu2*weak_hess_tmp45*weak_hess_tmp52 + weak_hess_tmp2*weak_hess_tmp36 + weak_hess_tmp25*(s_t(4)*weak_hess_tmp2 - s_t(2)*weak_hess_tmp20) + weak_hess_tmp57) - weak_hess_tmp54 - weak_hess_tmp60*weak_hess_tmp8 + weak_hess_tmp60;
    D[7] = c1*(-weak_hess_tmp18*weak_hess_tmp41 - weak_hess_tmp48 + weak_hess_tmp49) + c2*(((s_t(4) / s_t(3)))*gu2*weak_hess_tmp5*weak_hess_tmp56*weak_hess_tmp9 - weak_hess_tmp25*weak_hess_tmp3*weak_hess_tmp50 - weak_hess_tmp3*weak_hess_tmp61 - weak_hess_tmp36*weak_hess_tmp41) + weak_hess_tmp62*weak_hess_tmp8 - weak_hess_tmp62;
    D[10] = c1*(weak_hess_tmp14*weak_hess_tmp18 + weak_hess_tmp59) + c2*(gu1*weak_hess_tmp33*weak_hess_tmp52 + weak_hess_tmp14*weak_hess_tmp36 + weak_hess_tmp25*(s_t(2)*weak_hess_tmp14 + s_t(2))) - weak_hess_tmp63*weak_hess_tmp8 + weak_hess_tmp63;
    D[11] = c1*(-weak_hess_tmp18*weak_hess_tmp26 + weak_hess_tmp40 - weak_hess_tmp42) + c2*(((s_t(4) / s_t(3)))*gu1*weak_hess_tmp5*weak_hess_tmp56*weak_hess_tmp9 - weak_hess_tmp26*weak_hess_tmp36 - weak_hess_tmp26*weak_hess_tmp43 - weak_hess_tmp3*weak_hess_tmp45*weak_hess_tmp52) + weak_hess_tmp64*weak_hess_tmp8 - weak_hess_tmp64;
    D[15] = c1*(weak_hess_tmp12*weak_hess_tmp18 + weak_hess_tmp24) + c2*(weak_hess_tmp12*weak_hess_tmp36 + weak_hess_tmp25*(s_t(2)*weak_hess_tmp12 + s_t(2)) - weak_hess_tmp3*weak_hess_tmp33*weak_hess_tmp56) - weak_hess_tmp65*weak_hess_tmp8 + weak_hess_tmp65;
    D[4] = D[1];
    D[8] = D[2];
    D[12] = D[3];
    D[9] = D[6];
    D[13] = D[7];
    D[14] = D[11];
    adj_q[0] = adj_lane0;
    adj_q[1] = adj_lane1;
    adj_q[2] = adj_lane2;
    adj_q[3] = adj_lane3;
    weight = qw * idet;
  };
  if constexpr (NS1 == 2) {
    if constexpr (PROJECT) {
      s_t Dq[NQ * 16], adjq[NQ * ND * ND], weights[NQ];
      for (int q = 0; q < NQ; ++q) {
        point_tangent(q, &Dq[q * 16], &adjq[q * ND * ND], weights[q]);
      }
      project_abs_symmetric_lanes<s_t, 4, NQ>(Dq);
      for (int q = 0; q < NQ; ++q) {
        s_t g_ref[ND * NS];
        tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
        point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, &adjq[q * ND * ND], weights[q], &Dq[q * 16], element_matrix);
      }
    } else {
      for (int q = 0; q < NQ; ++q) {
        s_t D[16], adj_q[ND * ND], weight;
        point_tangent(q, D, adj_q, weight);
        s_t g_ref[ND * NS];
        tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
        point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, weight, D, element_matrix);
      }
    }
    mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
  } else {
    static constexpr int NP = NQ1;
    s_t slab_tangent[NP * 16];
    s_t flux[NC * ND * NP];
    for (int q_last = 0; q_last < NQ1; ++q_last) {
      if constexpr (PROJECT) {
        s_t Dp[NP * 16], adjp[NP * ND * ND], wp[NP];
        for (int p = 0; p < NP; ++p) {
          point_tangent(p + NP * q_last, &Dp[p * 16], &adjp[p * ND * ND], wp[p]);
        }
        project_abs_symmetric_lanes<s_t, 4, NP>(Dp);
        for (int p = 0; p < NP; ++p) {
          const s_t *const RSTR D = &Dp[p * 16];
          const s_t *const RSTR adj_q = &adjp[p * ND * ND];
          const s_t weight = wp[p];
          const s_t pullback_weight = weight;
          const s_t pullback_0_0_0_0 = adj_q[0] * D[0] + adj_q[1] * D[4];
          const s_t pullback_0_0_0_1 = adj_q[0] * D[1] + adj_q[1] * D[5];
          const s_t pullback_0_0_1_0 = adj_q[2] * D[0] + adj_q[3] * D[4];
          const s_t pullback_0_0_1_1 = adj_q[2] * D[1] + adj_q[3] * D[5];
          slab_tangent[p * 16 + 0] = pullback_weight * (pullback_0_0_0_0 * adj_q[0] + pullback_0_0_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 1] = pullback_weight * (pullback_0_0_0_0 * adj_q[2] + pullback_0_0_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 4] = pullback_weight * (pullback_0_0_1_0 * adj_q[0] + pullback_0_0_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 5] = pullback_weight * (pullback_0_0_1_0 * adj_q[2] + pullback_0_0_1_1 * adj_q[3]);
          const s_t pullback_0_1_0_0 = adj_q[0] * D[2] + adj_q[1] * D[6];
          const s_t pullback_0_1_0_1 = adj_q[0] * D[3] + adj_q[1] * D[7];
          const s_t pullback_0_1_1_0 = adj_q[2] * D[2] + adj_q[3] * D[6];
          const s_t pullback_0_1_1_1 = adj_q[2] * D[3] + adj_q[3] * D[7];
          slab_tangent[p * 16 + 2] = pullback_weight * (pullback_0_1_0_0 * adj_q[0] + pullback_0_1_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 3] = pullback_weight * (pullback_0_1_0_0 * adj_q[2] + pullback_0_1_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 6] = pullback_weight * (pullback_0_1_1_0 * adj_q[0] + pullback_0_1_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 7] = pullback_weight * (pullback_0_1_1_0 * adj_q[2] + pullback_0_1_1_1 * adj_q[3]);
          const s_t pullback_1_0_0_0 = adj_q[0] * D[8] + adj_q[1] * D[12];
          const s_t pullback_1_0_0_1 = adj_q[0] * D[9] + adj_q[1] * D[13];
          const s_t pullback_1_0_1_0 = adj_q[2] * D[8] + adj_q[3] * D[12];
          const s_t pullback_1_0_1_1 = adj_q[2] * D[9] + adj_q[3] * D[13];
          slab_tangent[p * 16 + 8] = pullback_weight * (pullback_1_0_0_0 * adj_q[0] + pullback_1_0_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 9] = pullback_weight * (pullback_1_0_0_0 * adj_q[2] + pullback_1_0_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 12] = pullback_weight * (pullback_1_0_1_0 * adj_q[0] + pullback_1_0_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 13] = pullback_weight * (pullback_1_0_1_0 * adj_q[2] + pullback_1_0_1_1 * adj_q[3]);
          const s_t pullback_1_1_0_0 = adj_q[0] * D[10] + adj_q[1] * D[14];
          const s_t pullback_1_1_0_1 = adj_q[0] * D[11] + adj_q[1] * D[15];
          const s_t pullback_1_1_1_0 = adj_q[2] * D[10] + adj_q[3] * D[14];
          const s_t pullback_1_1_1_1 = adj_q[2] * D[11] + adj_q[3] * D[15];
          slab_tangent[p * 16 + 10] = pullback_weight * (pullback_1_1_0_0 * adj_q[0] + pullback_1_1_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 11] = pullback_weight * (pullback_1_1_0_0 * adj_q[2] + pullback_1_1_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 14] = pullback_weight * (pullback_1_1_1_0 * adj_q[0] + pullback_1_1_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 15] = pullback_weight * (pullback_1_1_1_0 * adj_q[2] + pullback_1_1_1_1 * adj_q[3]);
        }
      } else {
        for (int p = 0; p < NP; ++p) {
          s_t D[16], adj_q[ND * ND], weight;
          point_tangent(p + NP * q_last, D, adj_q, weight);
          const s_t pullback_weight = weight;
          const s_t pullback_0_0_0_0 = adj_q[0] * D[0] + adj_q[1] * D[4];
          const s_t pullback_0_0_0_1 = adj_q[0] * D[1] + adj_q[1] * D[5];
          const s_t pullback_0_0_1_0 = adj_q[2] * D[0] + adj_q[3] * D[4];
          const s_t pullback_0_0_1_1 = adj_q[2] * D[1] + adj_q[3] * D[5];
          slab_tangent[p * 16 + 0] = pullback_weight * (pullback_0_0_0_0 * adj_q[0] + pullback_0_0_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 1] = pullback_weight * (pullback_0_0_0_0 * adj_q[2] + pullback_0_0_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 4] = pullback_weight * (pullback_0_0_1_0 * adj_q[0] + pullback_0_0_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 5] = pullback_weight * (pullback_0_0_1_0 * adj_q[2] + pullback_0_0_1_1 * adj_q[3]);
          const s_t pullback_0_1_0_0 = adj_q[0] * D[2] + adj_q[1] * D[6];
          const s_t pullback_0_1_0_1 = adj_q[0] * D[3] + adj_q[1] * D[7];
          const s_t pullback_0_1_1_0 = adj_q[2] * D[2] + adj_q[3] * D[6];
          const s_t pullback_0_1_1_1 = adj_q[2] * D[3] + adj_q[3] * D[7];
          slab_tangent[p * 16 + 2] = pullback_weight * (pullback_0_1_0_0 * adj_q[0] + pullback_0_1_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 3] = pullback_weight * (pullback_0_1_0_0 * adj_q[2] + pullback_0_1_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 6] = pullback_weight * (pullback_0_1_1_0 * adj_q[0] + pullback_0_1_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 7] = pullback_weight * (pullback_0_1_1_0 * adj_q[2] + pullback_0_1_1_1 * adj_q[3]);
          const s_t pullback_1_0_0_0 = adj_q[0] * D[8] + adj_q[1] * D[12];
          const s_t pullback_1_0_0_1 = adj_q[0] * D[9] + adj_q[1] * D[13];
          const s_t pullback_1_0_1_0 = adj_q[2] * D[8] + adj_q[3] * D[12];
          const s_t pullback_1_0_1_1 = adj_q[2] * D[9] + adj_q[3] * D[13];
          slab_tangent[p * 16 + 8] = pullback_weight * (pullback_1_0_0_0 * adj_q[0] + pullback_1_0_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 9] = pullback_weight * (pullback_1_0_0_0 * adj_q[2] + pullback_1_0_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 12] = pullback_weight * (pullback_1_0_1_0 * adj_q[0] + pullback_1_0_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 13] = pullback_weight * (pullback_1_0_1_0 * adj_q[2] + pullback_1_0_1_1 * adj_q[3]);
          const s_t pullback_1_1_0_0 = adj_q[0] * D[10] + adj_q[1] * D[14];
          const s_t pullback_1_1_0_1 = adj_q[0] * D[11] + adj_q[1] * D[15];
          const s_t pullback_1_1_1_0 = adj_q[2] * D[10] + adj_q[3] * D[14];
          const s_t pullback_1_1_1_1 = adj_q[2] * D[11] + adj_q[3] * D[15];
          slab_tangent[p * 16 + 10] = pullback_weight * (pullback_1_1_0_0 * adj_q[0] + pullback_1_1_0_1 * adj_q[1]);
          slab_tangent[p * 16 + 11] = pullback_weight * (pullback_1_1_0_0 * adj_q[2] + pullback_1_1_0_1 * adj_q[3]);
          slab_tangent[p * 16 + 14] = pullback_weight * (pullback_1_1_1_0 * adj_q[0] + pullback_1_1_1_1 * adj_q[1]);
          slab_tangent[p * 16 + 15] = pullback_weight * (pullback_1_1_1_0 * adj_q[2] + pullback_1_1_1_1 * adj_q[3]);
        }
      }
      for (int trial_component = 0; trial_component < NC; ++trial_component) {
        for (int trial_shape = 0; trial_shape < NS; ++trial_shape) {
          const int trial_sx = trial_shape % NS1;
          const int trial_sy = trial_shape / NS1;
          const s_t b_last = shape_1d[q_last * NS1 + trial_sy], g_last = grad_1d[q_last * NS1 + trial_sy];
          for (int p = 0; p < NP; ++p) {
            const int qx = p;
            const s_t bx = shape_1d[qx * NS1 + trial_sx], gx = grad_1d[qx * NS1 + trial_sx];
            const s_t r0 = gx * b_last, r1 = bx * g_last;
            const s_t *const RSTR tangent_p = &slab_tangent[p * 16 + trial_component * ND];
            for (int row = 0; row < NC * ND; ++row) {
              flux[row * NP + p] = tangent_p[row * NC * ND + 0] * r0 + tangent_p[row * NC * ND + 1] * r1;
            }
          }
          for (int component = 0; component < NC; ++component) {
            tensor_slab_test_scalar<s_t, NQ1, NS1, ND>(shape_1d, grad_1d, q_last, &flux[component * ND * NP],
                &element_matrix[(trial_component * NS + trial_shape) * NDOFS + component * NS]);
          }
        }
      }
    }
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_tensor_product_hessian_diag_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NO = 2;
  static constexpr int NP = 3;
  s_t gu_ref_q[NC * NQ * ND][VS];
  for (int c = 0; c < NC; ++c) {
    tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, c, reinterpret_cast<s_t *>(gu_ref_q + c * NQ * ND));
  }
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const int gu_at0 = ND * (0 * NQ + q) + 0;
    const int gu_at1 = ND * (0 * NQ + q) + 1;
    const int gu_at2 = ND * (1 * NQ + q) + 0;
    const int gu_at3 = ND * (1 * NQ + q) + 1;
    s_t (*const RSTR to)[VS] = &pulled_back[q * NO * NP];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_q[gu_at0][lane];
      const s_t gu_ref1 = gu_ref_q[gu_at1][lane];
      const s_t gu_ref2 = gu_ref_q[gu_at2][lane];
      const s_t gu_ref3 = gu_ref_q[gu_at3][lane];
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      const s_t tangent_tmp0 = gu3 + s_t(1);
      const s_t tangent_tmp1 = pow_2(tangent_tmp0);
      const s_t tangent_tmp2 = gu1*gu2;
      const s_t tangent_tmp3 = gu0 + s_t(1);
      const s_t tangent_tmp4 = tangent_tmp0*tangent_tmp3 - tangent_tmp2;
      const s_t tangent_tmp5 = pow_m2(tangent_tmp4);
      const s_t tangent_tmp6 = kappa*tangent_tmp5;
      const s_t tangent_tmp7 = tangent_tmp1*tangent_tmp6;
      const s_t tangent_tmp8 = sfem_log1p(gu0*gu3 + gu0 + gu3 - tangent_tmp2);
      const s_t tangent_tmp9 = sfem_rcbrt(tangent_tmp4);
      const s_t tangent_tmp10 = pow_2(tangent_tmp9);
      const s_t tangent_tmp11 = pow_2(gu2);
      const s_t tangent_tmp12 = pow_2(tangent_tmp3);
      const s_t tangent_tmp13 = tangent_tmp11 + tangent_tmp12;
      const s_t tangent_tmp14 = pow_2(gu1);
      const s_t tangent_tmp15 = tangent_tmp1 + tangent_tmp14;
      const s_t tangent_tmp16 = tangent_tmp13 + tangent_tmp15;
      const s_t tangent_tmp17 = ((s_t(10) / s_t(9)))*tangent_tmp10*tangent_tmp5*(tangent_tmp16 + s_t(1));
      const s_t tangent_tmp18 = s_t(2)*tangent_tmp10;
      const s_t tangent_tmp19 = pow_m1(tangent_tmp4);
      const s_t tangent_tmp20 = tangent_tmp10*tangent_tmp19;
      const s_t tangent_tmp21 = ((s_t(8) / s_t(3)))*tangent_tmp20;
      const s_t tangent_tmp22 = -tangent_tmp0*tangent_tmp21*tangent_tmp3 + tangent_tmp18;
      const s_t tangent_tmp23 = tangent_tmp19*tangent_tmp9;
      const s_t tangent_tmp24 = gu1*tangent_tmp3;
      const s_t tangent_tmp25 = gu2*tangent_tmp0;
      const s_t tangent_tmp26 = tangent_tmp24 + tangent_tmp25;
      const s_t tangent_tmp27 = s_t(2)*gu1;
      const s_t tangent_tmp28 = s_t(2)*tangent_tmp3;
      const s_t tangent_tmp29 = s_t(2)*gu0 - tangent_tmp13*tangent_tmp28 + tangent_tmp16*tangent_tmp28 - tangent_tmp26*tangent_tmp27 + s_t(2);
      const s_t tangent_tmp30 = tangent_tmp5*tangent_tmp9;
      const s_t tangent_tmp31 = tangent_tmp0*tangent_tmp30;
      const s_t tangent_tmp32 = ((s_t(28) / s_t(9)))*tangent_tmp9*(-(s_t(1) / s_t(2))*pow_2(tangent_tmp13) - (s_t(1) / s_t(2))*pow_2(tangent_tmp15) + ((s_t(1) / s_t(2)))*pow_2(tangent_tmp16) + tangent_tmp16 - pow_2(tangent_tmp26))/pow_3(tangent_tmp4);
      const s_t tangent_tmp33 = tangent_tmp25*tangent_tmp6;
      const s_t tangent_tmp34 = ((s_t(4) / s_t(3)))*tangent_tmp20;
      const s_t tangent_tmp35 = gu1*tangent_tmp0*tangent_tmp34;
      const s_t tangent_tmp36 = gu2*tangent_tmp3*tangent_tmp34;
      const s_t tangent_tmp37 = s_t(2)*tangent_tmp23;
      const s_t tangent_tmp38 = s_t(2)*gu1*tangent_tmp16 + s_t(2)*gu1 - tangent_tmp15*tangent_tmp27 - tangent_tmp26*tangent_tmp28;
      const s_t tangent_tmp39 = tangent_tmp11*tangent_tmp6;
      const s_t tangent_tmp40 = tangent_tmp18 + tangent_tmp2*tangent_tmp21;
      const s_t tangent_tmp41 = tangent_tmp14*tangent_tmp6;
      const s_t tangent_tmp42 = s_t(2)*gu2;
      const s_t tangent_tmp43 = s_t(2)*tangent_tmp0;
      const s_t tangent_tmp44 = tangent_tmp30*(s_t(2)*gu2*tangent_tmp16 + s_t(2)*gu2 - tangent_tmp13*tangent_tmp42 - tangent_tmp26*tangent_tmp43);
      const s_t tangent_tmp45 = tangent_tmp24*tangent_tmp6;
      const s_t tangent_tmp46 = s_t(2)*gu3 - tangent_tmp15*tangent_tmp43 + tangent_tmp16*tangent_tmp43 - tangent_tmp26*tangent_tmp42 + s_t(2);
      const s_t tangent_tmp47 = tangent_tmp12*tangent_tmp6;
      const s_t tangent0_0 = c1*(tangent_tmp1*tangent_tmp17 + tangent_tmp22) + c2*(tangent_tmp1*tangent_tmp32 + tangent_tmp23*(s_t(2)*tangent_tmp1 + s_t(2)) - (s_t(8) / s_t(3))*tangent_tmp29*tangent_tmp31) - tangent_tmp7*tangent_tmp8 + tangent_tmp7;
      const s_t tangent0_1 = c1*(-tangent_tmp17*tangent_tmp25 - tangent_tmp35 + tangent_tmp36) + c2*(((s_t(4) / s_t(3)))*gu2*tangent_tmp29*tangent_tmp5*tangent_tmp9 - tangent_tmp25*tangent_tmp32 - tangent_tmp25*tangent_tmp37 - (s_t(4) / s_t(3))*tangent_tmp31*tangent_tmp38) + tangent_tmp33*tangent_tmp8 - tangent_tmp33;
      const s_t tangent1_1 = c1*(tangent_tmp11*tangent_tmp17 + tangent_tmp40) + c2*(((s_t(8) / s_t(3)))*gu2*tangent_tmp30*tangent_tmp38 + tangent_tmp11*tangent_tmp32 + tangent_tmp23*(s_t(2)*tangent_tmp11 + s_t(2))) - tangent_tmp39*tangent_tmp8 + tangent_tmp39;
      const s_t tangent2_2 = c1*(tangent_tmp14*tangent_tmp17 + tangent_tmp40) + c2*(((s_t(8) / s_t(3)))*gu1*tangent_tmp44 + tangent_tmp14*tangent_tmp32 + tangent_tmp23*(s_t(2)*tangent_tmp14 + s_t(2))) - tangent_tmp41*tangent_tmp8 + tangent_tmp41;
      const s_t tangent2_3 = c1*(-tangent_tmp17*tangent_tmp24 + tangent_tmp35 - tangent_tmp36) + c2*(((s_t(4) / s_t(3)))*gu1*tangent_tmp46*tangent_tmp5*tangent_tmp9 - tangent_tmp24*tangent_tmp32 - tangent_tmp24*tangent_tmp37 - (s_t(4) / s_t(3))*tangent_tmp3*tangent_tmp44) + tangent_tmp45*tangent_tmp8 - tangent_tmp45;
      const s_t tangent3_3 = c1*(tangent_tmp12*tangent_tmp17 + tangent_tmp22) + c2*(tangent_tmp12*tangent_tmp32 + tangent_tmp23*(s_t(2)*tangent_tmp12 + s_t(2)) - (s_t(8) / s_t(3))*tangent_tmp3*tangent_tmp30*tangent_tmp46) - tangent_tmp47*tangent_tmp8 + tangent_tmp47;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0 + adj_lane1*tangent0_1;
      const s_t half_00_01 = adj_lane0*tangent0_1 + adj_lane1*tangent1_1;
      const s_t half_00_10 = adj_lane2*tangent0_0 + adj_lane3*tangent0_1;
      const s_t half_00_11 = adj_lane2*tangent0_1 + adj_lane3*tangent1_1;
      const s_t half_11_00 = adj_lane0*tangent2_2 + adj_lane1*tangent2_3;
      const s_t half_11_01 = adj_lane0*tangent2_3 + adj_lane1*tangent3_3;
      const s_t half_11_10 = adj_lane2*tangent2_2 + adj_lane3*tangent2_3;
      const s_t half_11_11 = adj_lane2*tangent2_3 + adj_lane3*tangent3_3;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01);
      to[1][lane] = weight2 * (adj_lane2*half_00_00 + adj_lane3*half_00_01);
      to[2][lane] = weight1 * (adj_lane2*half_00_10 + adj_lane3*half_00_11);
      to[3][lane] = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01);
      to[4][lane] = weight2 * (adj_lane2*half_11_00 + adj_lane3*half_11_01);
      to[5][lane] = weight1 * (adj_lane2*half_11_10 + adj_lane3*half_11_11);
    }
  }
  tensor_diagonal_2d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_tensor_product_hessian_block_diag_sym_block(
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
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ1 = integer_root(NQ, 2);
  static constexpr int NO = 3;
  static constexpr int NP = 3;
  s_t gu_ref_q[NC * NQ * ND][VS];
  for (int c = 0; c < NC; ++c) {
    tensor_gradient<s_t, NQ, NS, VS, 2, 2>(ne, shape_1d, grad_1d, u_streams, c, reinterpret_cast<s_t *>(gu_ref_q + c * NQ * ND));
  }
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = q / NQ1;
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy];
    const int gu_at0 = ND * (0 * NQ + q) + 0;
    const int gu_at1 = ND * (0 * NQ + q) + 1;
    const int gu_at2 = ND * (1 * NQ + q) + 0;
    const int gu_at3 = ND * (1 * NQ + q) + 1;
    s_t (*const RSTR to)[VS] = &pulled_back[q * NO * NP];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_q[gu_at0][lane];
      const s_t gu_ref1 = gu_ref_q[gu_at1][lane];
      const s_t gu_ref2 = gu_ref_q[gu_at2][lane];
      const s_t gu_ref3 = gu_ref_q[gu_at3][lane];
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      const s_t tangent_tmp0 = gu3 + s_t(1);
      const s_t tangent_tmp1 = pow_2(tangent_tmp0);
      const s_t tangent_tmp2 = gu1*gu2;
      const s_t tangent_tmp3 = gu0 + s_t(1);
      const s_t tangent_tmp4 = tangent_tmp0*tangent_tmp3 - tangent_tmp2;
      const s_t tangent_tmp5 = pow_m2(tangent_tmp4);
      const s_t tangent_tmp6 = kappa*tangent_tmp5;
      const s_t tangent_tmp7 = tangent_tmp1*tangent_tmp6;
      const s_t tangent_tmp8 = sfem_log1p(gu0*gu3 + gu0 + gu3 - tangent_tmp2);
      const s_t tangent_tmp9 = sfem_rcbrt(tangent_tmp4);
      const s_t tangent_tmp10 = pow_2(tangent_tmp9);
      const s_t tangent_tmp11 = pow_2(gu2);
      const s_t tangent_tmp12 = pow_2(tangent_tmp3);
      const s_t tangent_tmp13 = tangent_tmp11 + tangent_tmp12;
      const s_t tangent_tmp14 = pow_2(gu1);
      const s_t tangent_tmp15 = tangent_tmp1 + tangent_tmp14;
      const s_t tangent_tmp16 = tangent_tmp13 + tangent_tmp15;
      const s_t tangent_tmp17 = tangent_tmp16 + s_t(1);
      const s_t tangent_tmp18 = ((s_t(10) / s_t(9)))*tangent_tmp10*tangent_tmp17*tangent_tmp5;
      const s_t tangent_tmp19 = s_t(2)*tangent_tmp10;
      const s_t tangent_tmp20 = tangent_tmp0*tangent_tmp3;
      const s_t tangent_tmp21 = pow_m1(tangent_tmp4);
      const s_t tangent_tmp22 = tangent_tmp10*tangent_tmp21;
      const s_t tangent_tmp23 = ((s_t(8) / s_t(3)))*tangent_tmp22;
      const s_t tangent_tmp24 = tangent_tmp19 - tangent_tmp20*tangent_tmp23;
      const s_t tangent_tmp25 = tangent_tmp21*tangent_tmp9;
      const s_t tangent_tmp26 = gu1*tangent_tmp3;
      const s_t tangent_tmp27 = gu2*tangent_tmp0;
      const s_t tangent_tmp28 = tangent_tmp26 + tangent_tmp27;
      const s_t tangent_tmp29 = s_t(2)*gu1;
      const s_t tangent_tmp30 = s_t(2)*tangent_tmp3;
      const s_t tangent_tmp31 = s_t(2)*gu0 - tangent_tmp13*tangent_tmp30 + tangent_tmp16*tangent_tmp30 - tangent_tmp28*tangent_tmp29 + s_t(2);
      const s_t tangent_tmp32 = tangent_tmp5*tangent_tmp9;
      const s_t tangent_tmp33 = ((s_t(8) / s_t(3)))*tangent_tmp32;
      const s_t tangent_tmp34 = -(s_t(1) / s_t(2))*pow_2(tangent_tmp13) - (s_t(1) / s_t(2))*pow_2(tangent_tmp15) + ((s_t(1) / s_t(2)))*pow_2(tangent_tmp16) + tangent_tmp16 - pow_2(tangent_tmp28);
      const s_t tangent_tmp35 = pow_m3(tangent_tmp4);
      const s_t tangent_tmp36 = ((s_t(28) / s_t(9)))*tangent_tmp34*tangent_tmp35*tangent_tmp9;
      const s_t tangent_tmp37 = tangent_tmp27*tangent_tmp6;
      const s_t tangent_tmp38 = gu1*tangent_tmp0;
      const s_t tangent_tmp39 = ((s_t(4) / s_t(3)))*tangent_tmp22;
      const s_t tangent_tmp40 = tangent_tmp38*tangent_tmp39;
      const s_t tangent_tmp41 = gu2*tangent_tmp3;
      const s_t tangent_tmp42 = tangent_tmp39*tangent_tmp41;
      const s_t tangent_tmp43 = s_t(2)*tangent_tmp25;
      const s_t tangent_tmp44 = s_t(2)*gu1*tangent_tmp16 + s_t(2)*gu1 - tangent_tmp15*tangent_tmp29 - tangent_tmp28*tangent_tmp30;
      const s_t tangent_tmp45 = ((s_t(4) / s_t(3)))*tangent_tmp32;
      const s_t tangent_tmp46 = tangent_tmp0*tangent_tmp45;
      const s_t tangent_tmp47 = tangent_tmp11*tangent_tmp6;
      const s_t tangent_tmp48 = tangent_tmp19 + tangent_tmp2*tangent_tmp23;
      const s_t tangent_tmp49 = tangent_tmp38*tangent_tmp6;
      const s_t tangent_tmp50 = tangent_tmp26*tangent_tmp39;
      const s_t tangent_tmp51 = tangent_tmp27*tangent_tmp39;
      const s_t tangent_tmp52 = s_t(2)*gu2;
      const s_t tangent_tmp53 = s_t(2)*tangent_tmp0;
      const s_t tangent_tmp54 = s_t(2)*gu2*tangent_tmp16 + s_t(2)*gu2 - tangent_tmp13*tangent_tmp52 - tangent_tmp28*tangent_tmp53;
      const s_t tangent_tmp55 = tangent_tmp20*tangent_tmp6;
      const s_t tangent_tmp56 = kappa*tangent_tmp21*tangent_tmp8;
      const s_t tangent_tmp57 = ((s_t(2) / s_t(3)))*tangent_tmp17*tangent_tmp22;
      const s_t tangent_tmp58 = s_t(2)*gu3 - tangent_tmp15*tangent_tmp53 + tangent_tmp16*tangent_tmp53 - tangent_tmp28*tangent_tmp52 + s_t(2);
      const s_t tangent_tmp59 = tangent_tmp34*tangent_tmp45;
      const s_t tangent_tmp60 = tangent_tmp2*tangent_tmp6;
      const s_t tangent_tmp61 = tangent_tmp44*tangent_tmp45;
      const s_t tangent_tmp62 = tangent_tmp41*tangent_tmp6;
      const s_t tangent_tmp63 = tangent_tmp14*tangent_tmp6;
      const s_t tangent_tmp64 = tangent_tmp26*tangent_tmp6;
      const s_t tangent_tmp65 = tangent_tmp12*tangent_tmp6;
      const s_t tangent0_0 = c1*(tangent_tmp1*tangent_tmp18 + tangent_tmp24) + c2*(-tangent_tmp0*tangent_tmp31*tangent_tmp33 + tangent_tmp1*tangent_tmp36 + tangent_tmp25*(s_t(2)*tangent_tmp1 + s_t(2))) - tangent_tmp7*tangent_tmp8 + tangent_tmp7;
      const s_t tangent0_1 = c1*(-tangent_tmp18*tangent_tmp27 - tangent_tmp40 + tangent_tmp42) + c2*(((s_t(4) / s_t(3)))*gu2*tangent_tmp31*tangent_tmp5*tangent_tmp9 - tangent_tmp27*tangent_tmp36 - tangent_tmp27*tangent_tmp43 - tangent_tmp44*tangent_tmp46) + tangent_tmp37*tangent_tmp8 - tangent_tmp37;
      const s_t tangent1_1 = c1*(tangent_tmp11*tangent_tmp18 + tangent_tmp48) + c2*(gu2*tangent_tmp33*tangent_tmp44 + tangent_tmp11*tangent_tmp36 + tangent_tmp25*(s_t(2)*tangent_tmp11 + s_t(2))) - tangent_tmp47*tangent_tmp8 + tangent_tmp47;
      const s_t tangent0_2 = c1*(-tangent_tmp18*tangent_tmp38 + tangent_tmp50 - tangent_tmp51) + c2*(((s_t(4) / s_t(3)))*gu1*tangent_tmp31*tangent_tmp5*tangent_tmp9 - tangent_tmp0*tangent_tmp25*tangent_tmp29 - tangent_tmp36*tangent_tmp38 - tangent_tmp46*tangent_tmp54) + tangent_tmp49*tangent_tmp8 - tangent_tmp49;
      const s_t tangent0_3 = c1*(((s_t(10) / s_t(9)))*tangent_tmp0*tangent_tmp10*tangent_tmp17*tangent_tmp3*tangent_tmp5 - tangent_tmp1*tangent_tmp39 - tangent_tmp12*tangent_tmp39 - tangent_tmp57) + c2*(((s_t(28) / s_t(9)))*tangent_tmp0*tangent_tmp3*tangent_tmp34*tangent_tmp35*tangent_tmp9 + tangent_tmp21*tangent_tmp9*(s_t(4)*tangent_tmp0*tangent_tmp3 - s_t(2)*tangent_tmp2) - tangent_tmp3*tangent_tmp31*tangent_tmp45 - tangent_tmp46*tangent_tmp58 - tangent_tmp59) - tangent_tmp55*tangent_tmp8 + tangent_tmp55 + tangent_tmp56;
      const s_t tangent1_2 = c1*(tangent_tmp11*tangent_tmp39 + tangent_tmp14*tangent_tmp39 + tangent_tmp18*tangent_tmp2 + tangent_tmp57) + c2*(gu1*tangent_tmp61 + gu2*tangent_tmp45*tangent_tmp54 + tangent_tmp2*tangent_tmp36 + tangent_tmp25*(s_t(4)*tangent_tmp2 - s_t(2)*tangent_tmp20) + tangent_tmp59) - tangent_tmp56 - tangent_tmp60*tangent_tmp8 + tangent_tmp60;
      const s_t tangent1_3 = c1*(-tangent_tmp18*tangent_tmp41 - tangent_tmp50 + tangent_tmp51) + c2*(((s_t(4) / s_t(3)))*gu2*tangent_tmp5*tangent_tmp58*tangent_tmp9 - tangent_tmp25*tangent_tmp3*tangent_tmp52 - tangent_tmp3*tangent_tmp61 - tangent_tmp36*tangent_tmp41) + tangent_tmp62*tangent_tmp8 - tangent_tmp62;
      const s_t tangent2_2 = c1*(tangent_tmp14*tangent_tmp18 + tangent_tmp48) + c2*(gu1*tangent_tmp33*tangent_tmp54 + tangent_tmp14*tangent_tmp36 + tangent_tmp25*(s_t(2)*tangent_tmp14 + s_t(2))) - tangent_tmp63*tangent_tmp8 + tangent_tmp63;
      const s_t tangent2_3 = c1*(-tangent_tmp18*tangent_tmp26 + tangent_tmp40 - tangent_tmp42) + c2*(((s_t(4) / s_t(3)))*gu1*tangent_tmp5*tangent_tmp58*tangent_tmp9 - tangent_tmp26*tangent_tmp36 - tangent_tmp26*tangent_tmp43 - tangent_tmp3*tangent_tmp45*tangent_tmp54) + tangent_tmp64*tangent_tmp8 - tangent_tmp64;
      const s_t tangent3_3 = c1*(tangent_tmp12*tangent_tmp18 + tangent_tmp24) + c2*(tangent_tmp12*tangent_tmp36 + tangent_tmp25*(s_t(2)*tangent_tmp12 + s_t(2)) - tangent_tmp3*tangent_tmp33*tangent_tmp58) - tangent_tmp65*tangent_tmp8 + tangent_tmp65;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0 + adj_lane1*tangent0_1;
      const s_t half_00_01 = adj_lane0*tangent0_1 + adj_lane1*tangent1_1;
      const s_t half_00_10 = adj_lane2*tangent0_0 + adj_lane3*tangent0_1;
      const s_t half_00_11 = adj_lane2*tangent0_1 + adj_lane3*tangent1_1;
      const s_t half_01_00 = adj_lane0*tangent0_2 + adj_lane1*tangent1_2;
      const s_t half_01_01 = adj_lane0*tangent0_3 + adj_lane1*tangent1_3;
      const s_t half_01_10 = adj_lane2*tangent0_2 + adj_lane3*tangent1_2;
      const s_t half_01_11 = adj_lane2*tangent0_3 + adj_lane3*tangent1_3;
      const s_t half_11_00 = adj_lane0*tangent2_2 + adj_lane1*tangent2_3;
      const s_t half_11_01 = adj_lane0*tangent2_3 + adj_lane1*tangent3_3;
      const s_t half_11_10 = adj_lane2*tangent2_2 + adj_lane3*tangent2_3;
      const s_t half_11_11 = adj_lane2*tangent2_3 + adj_lane3*tangent3_3;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01);
      to[1][lane] = weight2 * (adj_lane2*half_00_00 + adj_lane3*half_00_01);
      to[2][lane] = weight1 * (adj_lane2*half_00_10 + adj_lane3*half_00_11);
      to[3][lane] = weight1 * (adj_lane0*half_01_00 + adj_lane1*half_01_01);
      to[4][lane] = weight1 * (adj_lane0*half_01_10 + adj_lane1*half_01_11 + adj_lane2*half_01_00 + adj_lane3*half_01_01);
      to[5][lane] = weight1 * (adj_lane2*half_01_10 + adj_lane3*half_01_11);
      to[6][lane] = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01);
      to[7][lane] = weight2 * (adj_lane2*half_11_00 + adj_lane3*half_11_01);
      to[8][lane] = weight1 * (adj_lane2*half_11_10 + adj_lane3*half_11_11);
    }
  }
  tensor_diagonal_2d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

} // namespace codegen
} // namespace sfem

#endif
