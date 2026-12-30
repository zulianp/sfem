#ifndef MODIFIED_MOONEY_RIVLIN_D2_SIMPLEX_HESSIAN_HPP
#define MODIFIED_MOONEY_RIVLIN_D2_SIMPLEX_HESSIAN_HPP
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
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_direct_hessian_reference_element_matrix(
    const s_t *const RSTR badj0,
    const s_t *const RSTR badj1,
    const s_t *const RSTR badj2,
    const s_t *const RSTR badj3,
    const s_t *const RSTR bdet0,
    const s_t *const RSTR grad_ref_x,
    const s_t *const RSTR grad_ref_y,
    const s_t *const RSTR q_weight,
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
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  if constexpr (PROJECT) {
    s_t Dq[NQ * 16];
    for (int q = 0; q < NQ; ++q) {
      const ptrdiff_t goff = q;
      const s_t adj_lane0 = badj0[goff];
      const s_t adj_lane1 = badj1[goff];
      const s_t adj_lane2 = badj2[goff];
      const s_t adj_lane3 = badj3[goff];
      const s_t det_lane0 = bdet0[goff];
      const s_t idet = s_t(1) / det_lane0;
      s_t gu_ref0 = s_t(0);
      s_t gu_ref1 = s_t(0);
      s_t gu_ref2 = s_t(0);
      s_t gu_ref3 = s_t(0);
      for (int shape = 0; shape < NS; ++shape) {
        const s_t state_grad_ref0 = grad_ref_x[q * NS + shape];
        const s_t state_grad_ref1 = grad_ref_y[q * NS + shape];
        const s_t state_u0 = bu_data[shape * NC];
        gu_ref0 += state_u0 * state_grad_ref0;
        gu_ref1 += state_u0 * state_grad_ref1;
        const s_t state_u1 = bu_data[shape * NC + 1];
        gu_ref2 += state_u1 * state_grad_ref0;
        gu_ref3 += state_u1 * state_grad_ref1;
      }
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      s_t *const RSTR D = &Dq[q * 16];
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
    }
    project_abs_symmetric_lanes<s_t, 4, NQ>(Dq);
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const ptrdiff_t goff = q;
      const s_t adj_lane0 = badj0[goff];
      const s_t adj_lane1 = badj1[goff];
      const s_t adj_lane2 = badj2[goff];
      const s_t adj_lane3 = badj3[goff];
      const s_t det_lane0 = bdet0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t *const RSTR D = &Dq[q * 16];
      s_t g_ref[ND * NS];
      for (int shape = 0; shape < NS; ++shape) {
        g_ref[0 * NS + shape] = grad_ref_x[q * NS + shape];
        g_ref[1 * NS + shape] = grad_ref_y[q * NS + shape];
      }
      const s_t adj_q[ND * ND] = {adj_lane0, adj_lane1, adj_lane2, adj_lane3};
      point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);
    }
  } else {
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
      const ptrdiff_t goff = q;
      const s_t adj_lane0 = badj0[goff];
      const s_t adj_lane1 = badj1[goff];
      const s_t adj_lane2 = badj2[goff];
      const s_t adj_lane3 = badj3[goff];
      const s_t det_lane0 = bdet0[goff];
      const s_t idet = s_t(1) / det_lane0;
      s_t gu_ref0 = s_t(0);
      s_t gu_ref1 = s_t(0);
      s_t gu_ref2 = s_t(0);
      s_t gu_ref3 = s_t(0);
      for (int shape = 0; shape < NS; ++shape) {
        const s_t state_grad_ref0 = grad_ref_x[q * NS + shape];
        const s_t state_grad_ref1 = grad_ref_y[q * NS + shape];
        const s_t state_u0 = bu_data[shape * NC];
        gu_ref0 += state_u0 * state_grad_ref0;
        gu_ref1 += state_u0 * state_grad_ref1;
        const s_t state_u1 = bu_data[shape * NC + 1];
        gu_ref2 += state_u1 * state_grad_ref0;
        gu_ref3 += state_u1 * state_grad_ref1;
      }
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
      const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
      const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
      s_t D[16];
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
      s_t g_ref[ND * NS];
      for (int shape = 0; shape < NS; ++shape) {
        g_ref[0 * NS + shape] = grad_ref_x[q * NS + shape];
        g_ref[1 * NS + shape] = grad_ref_y[q * NS + shape];
      }
      const s_t adj_q[ND * ND] = {adj_lane0, adj_lane1, adj_lane2, adj_lane3};
      point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);
    }
  }
  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
}

template <typename s_t, int NS>
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_tri3_direct_hessian_element_matrix(
    const s_t *const RSTR badj0,
    const s_t *const RSTR badj1,
    const s_t *const RSTR badj2,
    const s_t *const RSTR badj3,
    const s_t *const RSTR bdet0,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const s_t bu_data[NS * 2],
    s_t *const RSTR element_matrix
) {
  static_assert(NS > 0, "NS must be positive");
  const ptrdiff_t goff = 0;
  const s_t adj_lane0 = badj0[goff];
  const s_t adj_lane1 = badj1[goff];
  const s_t adj_lane2 = badj2[goff];
  const s_t adj_lane3 = badj3[goff];
  const s_t det_lane0 = bdet0[goff];
  const s_t idet = s_t(1) / det_lane0;
  const s_t gu_ref0 = -bu_data[0] + bu_data[2];
  const s_t gu_ref1 = -bu_data[0] + bu_data[4];
  const s_t gu_ref2 = -bu_data[1] + bu_data[3];
  const s_t gu_ref3 = -bu_data[1] + bu_data[5];
  const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane2) * idet;
  const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane3) * idet;
  const s_t gu2 = (gu_ref2 * adj_lane0 + gu_ref3 * adj_lane2) * idet;
  const s_t gu3 = (gu_ref2 * adj_lane1 + gu_ref3 * adj_lane3) * idet;
  const s_t hessian_tmp0 = pow_2(gu2);
  const s_t hessian_tmp1 = gu1*gu2;
  const s_t hessian_tmp2 = gu0 + s_t(1);
  const s_t hessian_tmp3 = gu3 + s_t(1);
  const s_t hessian_tmp4 = -hessian_tmp1 + hessian_tmp2*hessian_tmp3;
  const s_t hessian_tmp5 = pow_m2(hessian_tmp4);
  const s_t hessian_tmp6 = hessian_tmp5*kappa;
  const s_t hessian_tmp7 = hessian_tmp0*hessian_tmp6;
  const s_t hessian_tmp8 = sfem_log1p_scalar(gu0*gu3 + gu0 + gu3 - hessian_tmp1);
  const s_t hessian_tmp9 = sfem_rcbrt(hessian_tmp4);
  const s_t hessian_tmp10 = pow_2(hessian_tmp9);
  const s_t hessian_tmp11 = pow_2(hessian_tmp2);
  const s_t hessian_tmp12 = hessian_tmp0 + hessian_tmp11;
  const s_t hessian_tmp13 = pow_2(gu1);
  const s_t hessian_tmp14 = pow_2(hessian_tmp3);
  const s_t hessian_tmp15 = hessian_tmp13 + hessian_tmp14;
  const s_t hessian_tmp16 = hessian_tmp12 + hessian_tmp15;
  const s_t hessian_tmp17 = hessian_tmp16 + s_t(1);
  const s_t hessian_tmp18 = ((s_t(10) / s_t(9)))*hessian_tmp10*hessian_tmp17*hessian_tmp5;
  const s_t hessian_tmp19 = s_t(2)*hessian_tmp10;
  const s_t hessian_tmp20 = pow_m1(hessian_tmp4);
  const s_t hessian_tmp21 = hessian_tmp10*hessian_tmp20;
  const s_t hessian_tmp22 = ((s_t(8) / s_t(3)))*hessian_tmp21;
  const s_t hessian_tmp23 = hessian_tmp1*hessian_tmp22 + hessian_tmp19;
  const s_t hessian_tmp24 = hessian_tmp20*hessian_tmp9;
  const s_t hessian_tmp25 = s_t(2)*gu1;
  const s_t hessian_tmp26 = gu1*hessian_tmp2;
  const s_t hessian_tmp27 = gu2*hessian_tmp3;
  const s_t hessian_tmp28 = hessian_tmp26 + hessian_tmp27;
  const s_t hessian_tmp29 = s_t(2)*hessian_tmp2;
  const s_t hessian_tmp30 = s_t(2)*gu1*hessian_tmp16 + s_t(2)*gu1 - hessian_tmp15*hessian_tmp25 - hessian_tmp28*hessian_tmp29;
  const s_t hessian_tmp31 = hessian_tmp5*hessian_tmp9;
  const s_t hessian_tmp32 = ((s_t(8) / s_t(3)))*hessian_tmp31;
  const s_t hessian_tmp33 = -(s_t(1) / s_t(2))*pow_2(hessian_tmp12) - (s_t(1) / s_t(2))*pow_2(hessian_tmp15) + ((s_t(1) / s_t(2)))*pow_2(hessian_tmp16) + hessian_tmp16 - pow_2(hessian_tmp28);
  const s_t hessian_tmp34 = pow_m3(hessian_tmp4);
  const s_t hessian_tmp35 = ((s_t(28) / s_t(9)))*hessian_tmp33*hessian_tmp34*hessian_tmp9;
  const s_t hessian_tmp36 = c1*(hessian_tmp0*hessian_tmp18 + hessian_tmp23) + c2*(gu2*hessian_tmp30*hessian_tmp32 + hessian_tmp0*hessian_tmp35 + hessian_tmp24*(s_t(2)*hessian_tmp0 + s_t(2))) - hessian_tmp7*hessian_tmp8 + hessian_tmp7;
  const s_t hessian_tmp37 = idet*(-adj_lane1 - adj_lane3);
  const s_t hessian_tmp38 = hessian_tmp27*hessian_tmp6;
  const s_t hessian_tmp39 = gu1*hessian_tmp3;
  const s_t hessian_tmp40 = ((s_t(4) / s_t(3)))*hessian_tmp21;
  const s_t hessian_tmp41 = hessian_tmp39*hessian_tmp40;
  const s_t hessian_tmp42 = gu2*hessian_tmp2;
  const s_t hessian_tmp43 = hessian_tmp40*hessian_tmp42;
  const s_t hessian_tmp44 = s_t(2)*hessian_tmp24;
  const s_t hessian_tmp45 = ((s_t(4) / s_t(3)))*hessian_tmp31;
  const s_t hessian_tmp46 = hessian_tmp3*hessian_tmp45;
  const s_t hessian_tmp47 = s_t(2)*gu0 - hessian_tmp12*hessian_tmp29 + hessian_tmp16*hessian_tmp29 - hessian_tmp25*hessian_tmp28 + s_t(2);
  const s_t hessian_tmp48 = c1*(-hessian_tmp18*hessian_tmp27 - hessian_tmp41 + hessian_tmp43) + c2*(((s_t(4) / s_t(3)))*gu2*hessian_tmp47*hessian_tmp5*hessian_tmp9 - hessian_tmp27*hessian_tmp35 - hessian_tmp27*hessian_tmp44 - hessian_tmp30*hessian_tmp46) + hessian_tmp38*hessian_tmp8 - hessian_tmp38;
  const s_t hessian_tmp49 = idet*(-adj_lane0 - adj_lane2);
  const s_t hessian_tmp50 = ((s_t(1) / s_t(2)))*hessian_tmp36*hessian_tmp37 + ((s_t(1) / s_t(2)))*hessian_tmp48*hessian_tmp49;
  const s_t hessian_tmp51 = hessian_tmp14*hessian_tmp6;
  const s_t hessian_tmp52 = hessian_tmp2*hessian_tmp3;
  const s_t hessian_tmp53 = hessian_tmp19 - hessian_tmp22*hessian_tmp52;
  const s_t hessian_tmp54 = c1*(hessian_tmp14*hessian_tmp18 + hessian_tmp53) + c2*(hessian_tmp14*hessian_tmp35 + hessian_tmp24*(s_t(2)*hessian_tmp14 + s_t(2)) - hessian_tmp3*hessian_tmp32*hessian_tmp47) - hessian_tmp51*hessian_tmp8 + hessian_tmp51;
  const s_t hessian_tmp55 = ((s_t(1) / s_t(2)))*hessian_tmp37*hessian_tmp48 + ((s_t(1) / s_t(2)))*hessian_tmp49*hessian_tmp54;
  const s_t hessian_tmp56 = adj_lane0*hessian_tmp55 + adj_lane1*hessian_tmp50;
  const s_t hessian_tmp57 = adj_lane2*hessian_tmp55 + adj_lane3*hessian_tmp50;
  const s_t hessian_tmp58 = hessian_tmp39*hessian_tmp6;
  const s_t hessian_tmp59 = hessian_tmp26*hessian_tmp40;
  const s_t hessian_tmp60 = hessian_tmp27*hessian_tmp40;
  const s_t hessian_tmp61 = s_t(2)*gu2;
  const s_t hessian_tmp62 = s_t(2)*hessian_tmp3;
  const s_t hessian_tmp63 = s_t(2)*gu2*hessian_tmp16 + s_t(2)*gu2 - hessian_tmp12*hessian_tmp61 - hessian_tmp28*hessian_tmp62;
  const s_t hessian_tmp64 = c1*(-hessian_tmp18*hessian_tmp39 + hessian_tmp59 - hessian_tmp60) + c2*(((s_t(4) / s_t(3)))*gu1*hessian_tmp47*hessian_tmp5*hessian_tmp9 - hessian_tmp24*hessian_tmp25*hessian_tmp3 - hessian_tmp35*hessian_tmp39 - hessian_tmp46*hessian_tmp63) + hessian_tmp58*hessian_tmp8 - hessian_tmp58;
  const s_t hessian_tmp65 = hessian_tmp49*hessian_tmp64;
  const s_t hessian_tmp66 = hessian_tmp1*hessian_tmp6;
  const s_t hessian_tmp67 = hessian_tmp20*hessian_tmp8*kappa;
  const s_t hessian_tmp68 = ((s_t(2) / s_t(3)))*hessian_tmp17*hessian_tmp21;
  const s_t hessian_tmp69 = hessian_tmp30*hessian_tmp45;
  const s_t hessian_tmp70 = hessian_tmp33*hessian_tmp45;
  const s_t hessian_tmp71 = c1*(hessian_tmp0*hessian_tmp40 + hessian_tmp1*hessian_tmp18 + hessian_tmp13*hessian_tmp40 + hessian_tmp68) + c2*(gu1*hessian_tmp69 + gu2*hessian_tmp45*hessian_tmp63 + hessian_tmp1*hessian_tmp35 + hessian_tmp24*(s_t(4)*hessian_tmp1 - s_t(2)*hessian_tmp52) + hessian_tmp70) - hessian_tmp66*hessian_tmp8 + hessian_tmp66 - hessian_tmp67;
  const s_t hessian_tmp72 = ((s_t(1) / s_t(2)))*hessian_tmp37*hessian_tmp71 + ((s_t(1) / s_t(2)))*hessian_tmp65;
  const s_t hessian_tmp73 = hessian_tmp42*hessian_tmp6;
  const s_t hessian_tmp74 = s_t(2)*gu3 - hessian_tmp15*hessian_tmp62 + hessian_tmp16*hessian_tmp62 - hessian_tmp28*hessian_tmp61 + s_t(2);
  const s_t hessian_tmp75 = c1*(-hessian_tmp18*hessian_tmp42 - hessian_tmp59 + hessian_tmp60) + c2*(((s_t(4) / s_t(3)))*gu2*hessian_tmp5*hessian_tmp74*hessian_tmp9 - hessian_tmp2*hessian_tmp24*hessian_tmp61 - hessian_tmp2*hessian_tmp69 - hessian_tmp35*hessian_tmp42) + hessian_tmp73*hessian_tmp8 - hessian_tmp73;
  const s_t hessian_tmp76 = hessian_tmp37*hessian_tmp75;
  const s_t hessian_tmp77 = hessian_tmp52*hessian_tmp6;
  const s_t hessian_tmp78 = c1*(((s_t(10) / s_t(9)))*hessian_tmp10*hessian_tmp17*hessian_tmp2*hessian_tmp3*hessian_tmp5 - hessian_tmp11*hessian_tmp40 - hessian_tmp14*hessian_tmp40 - hessian_tmp68) + c2*(((s_t(28) / s_t(9)))*hessian_tmp2*hessian_tmp3*hessian_tmp33*hessian_tmp34*hessian_tmp9 - hessian_tmp2*hessian_tmp45*hessian_tmp47 + hessian_tmp20*hessian_tmp9*(-s_t(2)*hessian_tmp1 + s_t(4)*hessian_tmp2*hessian_tmp3) - hessian_tmp46*hessian_tmp74 - hessian_tmp70) + hessian_tmp67 - hessian_tmp77*hessian_tmp8 + hessian_tmp77;
  const s_t hessian_tmp79 = ((s_t(1) / s_t(2)))*hessian_tmp49*hessian_tmp78 + ((s_t(1) / s_t(2)))*hessian_tmp76;
  const s_t hessian_tmp80 = adj_lane0*hessian_tmp72 + adj_lane1*hessian_tmp79;
  const s_t hessian_tmp81 = adj_lane2*hessian_tmp72 + adj_lane3*hessian_tmp79;
  const s_t hessian_tmp82 = adj_lane1*idet;
  const s_t hessian_tmp83 = adj_lane0*idet;
  const s_t hessian_tmp84 = ((s_t(1) / s_t(2)))*hessian_tmp36*hessian_tmp82 + ((s_t(1) / s_t(2)))*hessian_tmp48*hessian_tmp83;
  const s_t hessian_tmp85 = ((s_t(1) / s_t(2)))*hessian_tmp48*hessian_tmp82 + ((s_t(1) / s_t(2)))*hessian_tmp54*hessian_tmp83;
  const s_t hessian_tmp86 = adj_lane0*hessian_tmp85 + adj_lane1*hessian_tmp84;
  const s_t hessian_tmp87 = adj_lane2*hessian_tmp85 + adj_lane3*hessian_tmp84;
  const s_t hessian_tmp88 = hessian_tmp64*hessian_tmp83;
  const s_t hessian_tmp89 = ((s_t(1) / s_t(2)))*hessian_tmp71*hessian_tmp82 + ((s_t(1) / s_t(2)))*hessian_tmp88;
  const s_t hessian_tmp90 = hessian_tmp75*hessian_tmp82;
  const s_t hessian_tmp91 = ((s_t(1) / s_t(2)))*hessian_tmp78*hessian_tmp83 + ((s_t(1) / s_t(2)))*hessian_tmp90;
  const s_t hessian_tmp92 = adj_lane0*hessian_tmp89 + adj_lane1*hessian_tmp91;
  const s_t hessian_tmp93 = adj_lane2*hessian_tmp89 + adj_lane3*hessian_tmp91;
  const s_t hessian_tmp94 = adj_lane3*idet;
  const s_t hessian_tmp95 = adj_lane2*idet;
  const s_t hessian_tmp96 = ((s_t(1) / s_t(2)))*hessian_tmp36*hessian_tmp94 + ((s_t(1) / s_t(2)))*hessian_tmp48*hessian_tmp95;
  const s_t hessian_tmp97 = ((s_t(1) / s_t(2)))*hessian_tmp48*hessian_tmp94 + ((s_t(1) / s_t(2)))*hessian_tmp54*hessian_tmp95;
  const s_t hessian_tmp98 = adj_lane0*hessian_tmp97 + adj_lane1*hessian_tmp96;
  const s_t hessian_tmp99 = adj_lane2*hessian_tmp97 + adj_lane3*hessian_tmp96;
  const s_t hessian_tmp100 = hessian_tmp64*hessian_tmp95;
  const s_t hessian_tmp101 = ((s_t(1) / s_t(2)))*hessian_tmp100 + ((s_t(1) / s_t(2)))*hessian_tmp71*hessian_tmp94;
  const s_t hessian_tmp102 = hessian_tmp75*hessian_tmp94;
  const s_t hessian_tmp103 = ((s_t(1) / s_t(2)))*hessian_tmp102 + ((s_t(1) / s_t(2)))*hessian_tmp78*hessian_tmp95;
  const s_t hessian_tmp104 = adj_lane0*hessian_tmp101 + adj_lane1*hessian_tmp103;
  const s_t hessian_tmp105 = adj_lane2*hessian_tmp101 + adj_lane3*hessian_tmp103;
  const s_t hessian_tmp106 = ((s_t(1) / s_t(2)))*hessian_tmp49*hessian_tmp71 + ((s_t(1) / s_t(2)))*hessian_tmp76;
  const s_t hessian_tmp107 = ((s_t(1) / s_t(2)))*hessian_tmp37*hessian_tmp78 + ((s_t(1) / s_t(2)))*hessian_tmp65;
  const s_t hessian_tmp108 = adj_lane0*hessian_tmp107 + adj_lane1*hessian_tmp106;
  const s_t hessian_tmp109 = adj_lane2*hessian_tmp107 + adj_lane3*hessian_tmp106;
  const s_t hessian_tmp110 = hessian_tmp13*hessian_tmp6;
  const s_t hessian_tmp111 = c1*(hessian_tmp13*hessian_tmp18 + hessian_tmp23) + c2*(gu1*hessian_tmp32*hessian_tmp63 + hessian_tmp13*hessian_tmp35 + hessian_tmp24*(s_t(2)*hessian_tmp13 + s_t(2))) - hessian_tmp110*hessian_tmp8 + hessian_tmp110;
  const s_t hessian_tmp112 = hessian_tmp26*hessian_tmp6;
  const s_t hessian_tmp113 = c1*(-hessian_tmp18*hessian_tmp26 + hessian_tmp41 - hessian_tmp43) + c2*(((s_t(4) / s_t(3)))*gu1*hessian_tmp5*hessian_tmp74*hessian_tmp9 - hessian_tmp2*hessian_tmp45*hessian_tmp63 - hessian_tmp26*hessian_tmp35 - hessian_tmp26*hessian_tmp44) + hessian_tmp112*hessian_tmp8 - hessian_tmp112;
  const s_t hessian_tmp114 = ((s_t(1) / s_t(2)))*hessian_tmp111*hessian_tmp49 + ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp37;
  const s_t hessian_tmp115 = hessian_tmp11*hessian_tmp6;
  const s_t hessian_tmp116 = c1*(hessian_tmp11*hessian_tmp18 + hessian_tmp53) + c2*(hessian_tmp11*hessian_tmp35 - hessian_tmp2*hessian_tmp32*hessian_tmp74 + hessian_tmp24*(s_t(2)*hessian_tmp11 + s_t(2))) - hessian_tmp115*hessian_tmp8 + hessian_tmp115;
  const s_t hessian_tmp117 = ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp49 + ((s_t(1) / s_t(2)))*hessian_tmp116*hessian_tmp37;
  const s_t hessian_tmp118 = adj_lane0*hessian_tmp114 + adj_lane1*hessian_tmp117;
  const s_t hessian_tmp119 = adj_lane2*hessian_tmp114 + adj_lane3*hessian_tmp117;
  const s_t hessian_tmp120 = ((s_t(1) / s_t(2)))*hessian_tmp71*hessian_tmp83 + ((s_t(1) / s_t(2)))*hessian_tmp90;
  const s_t hessian_tmp121 = ((s_t(1) / s_t(2)))*hessian_tmp78*hessian_tmp82 + ((s_t(1) / s_t(2)))*hessian_tmp88;
  const s_t hessian_tmp122 = adj_lane0*hessian_tmp121 + adj_lane1*hessian_tmp120;
  const s_t hessian_tmp123 = adj_lane2*hessian_tmp121 + adj_lane3*hessian_tmp120;
  const s_t hessian_tmp124 = ((s_t(1) / s_t(2)))*hessian_tmp111*hessian_tmp83 + ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp82;
  const s_t hessian_tmp125 = ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp83 + ((s_t(1) / s_t(2)))*hessian_tmp116*hessian_tmp82;
  const s_t hessian_tmp126 = adj_lane0*hessian_tmp124 + adj_lane1*hessian_tmp125;
  const s_t hessian_tmp127 = adj_lane2*hessian_tmp124 + adj_lane3*hessian_tmp125;
  const s_t hessian_tmp128 = ((s_t(1) / s_t(2)))*hessian_tmp102 + ((s_t(1) / s_t(2)))*hessian_tmp71*hessian_tmp95;
  const s_t hessian_tmp129 = ((s_t(1) / s_t(2)))*hessian_tmp100 + ((s_t(1) / s_t(2)))*hessian_tmp78*hessian_tmp94;
  const s_t hessian_tmp130 = adj_lane0*hessian_tmp129 + adj_lane1*hessian_tmp128;
  const s_t hessian_tmp131 = adj_lane2*hessian_tmp129 + adj_lane3*hessian_tmp128;
  const s_t hessian_tmp132 = ((s_t(1) / s_t(2)))*hessian_tmp111*hessian_tmp95 + ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp94;
  const s_t hessian_tmp133 = ((s_t(1) / s_t(2)))*hessian_tmp113*hessian_tmp95 + ((s_t(1) / s_t(2)))*hessian_tmp116*hessian_tmp94;
  const s_t hessian_tmp134 = adj_lane0*hessian_tmp132 + adj_lane1*hessian_tmp133;
  const s_t hessian_tmp135 = adj_lane2*hessian_tmp132 + adj_lane3*hessian_tmp133;
  element_matrix[0] = -hessian_tmp56 - hessian_tmp57;
  element_matrix[6] = hessian_tmp56;
  element_matrix[12] = hessian_tmp57;
  element_matrix[18] = -hessian_tmp80 - hessian_tmp81;
  element_matrix[24] = hessian_tmp80;
  element_matrix[30] = hessian_tmp81;
  element_matrix[1] = -hessian_tmp86 - hessian_tmp87;
  element_matrix[7] = hessian_tmp86;
  element_matrix[13] = hessian_tmp87;
  element_matrix[19] = -hessian_tmp92 - hessian_tmp93;
  element_matrix[25] = hessian_tmp92;
  element_matrix[31] = hessian_tmp93;
  element_matrix[2] = -hessian_tmp98 - hessian_tmp99;
  element_matrix[8] = hessian_tmp98;
  element_matrix[14] = hessian_tmp99;
  element_matrix[20] = -hessian_tmp104 - hessian_tmp105;
  element_matrix[26] = hessian_tmp104;
  element_matrix[32] = hessian_tmp105;
  element_matrix[3] = -hessian_tmp108 - hessian_tmp109;
  element_matrix[9] = hessian_tmp108;
  element_matrix[15] = hessian_tmp109;
  element_matrix[21] = -hessian_tmp118 - hessian_tmp119;
  element_matrix[27] = hessian_tmp118;
  element_matrix[33] = hessian_tmp119;
  element_matrix[4] = -hessian_tmp122 - hessian_tmp123;
  element_matrix[10] = hessian_tmp122;
  element_matrix[16] = hessian_tmp123;
  element_matrix[22] = -hessian_tmp126 - hessian_tmp127;
  element_matrix[28] = hessian_tmp126;
  element_matrix[34] = hessian_tmp127;
  element_matrix[5] = -hessian_tmp130 - hessian_tmp131;
  element_matrix[11] = hessian_tmp130;
  element_matrix[17] = hessian_tmp131;
  element_matrix[23] = -hessian_tmp134 - hessian_tmp135;
  element_matrix[29] = hessian_tmp134;
  element_matrix[35] = hessian_tmp135;
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_tri3_hessian_diag_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 2]
) {
  static_assert(VS > 0, "VS must be positive");
  const s_t qw = (s_t(1) / s_t(2));
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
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
      const s_t pulled_back0 = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01);
      const s_t pulled_back1 = weight2 * (adj_lane2*half_00_00 + adj_lane3*half_00_01);
      const s_t pulled_back2 = weight1 * (adj_lane2*half_00_10 + adj_lane3*half_00_11);
      const s_t pulled_back3 = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01);
      const s_t pulled_back4 = weight2 * (adj_lane2*half_11_00 + adj_lane3*half_11_01);
      const s_t pulled_back5 = weight1 * (adj_lane2*half_11_10 + adj_lane3*half_11_11);
      out_streams[0][lane] += pulled_back0 + pulled_back1 + pulled_back2;
      out_streams[1][lane] += pulled_back3 + pulled_back4 + pulled_back5;
      out_streams[2][lane] += pulled_back0;
      out_streams[3][lane] += pulled_back3;
      out_streams[4][lane] += pulled_back2;
      out_streams[5][lane] += pulled_back5;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_hessian_diag_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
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
  static constexpr int NO = 2;
  static constexpr int NP = 3;
  s_t pulled_back[NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
    s_t gu_ref_values[NC * ND][VS];
    for (int k = 0; k < NC * ND; ++k) {
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref_values[k][lane] = s_t(0);
      }
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref[ND] = {grad_ref_x[q * NS + shape], grad_ref_y[q * NS + shape]};
      for (int c = 0; c < NC; ++c) {
        const s_t *const RSTR u = u_streams[shape * NC + c];
        for (int d = 0; d < ND; ++d) {
          const int cd = c * ND + d;
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
            gu_ref_values[cd][lane] += u[lane] * gref[d];
          }
        }
      }
    }
    s_t (*const RSTR to)[VS] = &pulled_back[0];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_values[0][lane];
      const s_t gu_ref1 = gu_ref_values[1][lane];
      const s_t gu_ref2 = gu_ref_values[2][lane];
      const s_t gu_ref3 = gu_ref_values[3][lane];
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
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref0 = grad_ref_x[q * NS + shape];
      const s_t gref1 = grad_ref_y[q * NS + shape];
      const s_t w0 = gref0 * gref0;
      const s_t w1 = gref0 * gref1;
      const s_t w2 = gref1 * gref1;
      for (int o = 0; o < NO; ++o) {
        s_t *const RSTR out = out_streams[shape * NO + o];
        const int at0 = o * NP + 0;
        const int at1 = o * NP + 1;
        const int at2 = o * NP + 2;
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out[lane] += w0 * pulled_back[at0][lane] + w1 * pulled_back[at1][lane] + w2 * pulled_back[at2][lane];
        }
      }
    }
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_tri3_hessian_block_diag_sym_block(
        const int ne,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t c1,
        const s_t c2,
        const s_t kappa,
        const s_t *const RSTR u_streams[NS * 2],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(VS > 0, "VS must be positive");
  const s_t qw = (s_t(1) / s_t(2));
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[2][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[4][lane];
      const s_t gu_ref2 = -(u_streams[1][lane]) + u_streams[3][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[5][lane];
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
      const s_t pulled_back0 = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01);
      const s_t pulled_back1 = weight2 * (adj_lane2*half_00_00 + adj_lane3*half_00_01);
      const s_t pulled_back2 = weight1 * (adj_lane2*half_00_10 + adj_lane3*half_00_11);
      const s_t pulled_back3 = weight1 * (adj_lane0*half_01_00 + adj_lane1*half_01_01);
      const s_t pulled_back4 = weight1 * (adj_lane0*half_01_10 + adj_lane1*half_01_11 + adj_lane2*half_01_00 + adj_lane3*half_01_01);
      const s_t pulled_back5 = weight1 * (adj_lane2*half_01_10 + adj_lane3*half_01_11);
      const s_t pulled_back6 = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01);
      const s_t pulled_back7 = weight2 * (adj_lane2*half_11_00 + adj_lane3*half_11_01);
      const s_t pulled_back8 = weight1 * (adj_lane2*half_11_10 + adj_lane3*half_11_11);
      out_streams[0][lane] += pulled_back0 + pulled_back1 + pulled_back2;
      out_streams[1][lane] += pulled_back3 + pulled_back4 + pulled_back5;
      out_streams[2][lane] += pulled_back6 + pulled_back7 + pulled_back8;
      out_streams[3][lane] += pulled_back0;
      out_streams[4][lane] += pulled_back3;
      out_streams[5][lane] += pulled_back6;
      out_streams[6][lane] += pulled_back2;
      out_streams[7][lane] += pulled_back5;
      out_streams[8][lane] += pulled_back8;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void modified_mooney_rivlin_d2_simplex_hessian_block_diag_sym_block(
        const int ne,
        const ptrdiff_t geometry_stride,
        const s_t *const RSTR adj0,
        const s_t *const RSTR adj1,
        const s_t *const RSTR adj2,
        const s_t *const RSTR adj3,
        const s_t *const RSTR det0,
        const s_t *const RSTR grad_ref_x,
        const s_t *const RSTR grad_ref_y,
        const s_t *const RSTR q_weight,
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
  static constexpr int NO = 3;
  static constexpr int NP = 3;
  s_t pulled_back[NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
    s_t gu_ref_values[NC * ND][VS];
    for (int k = 0; k < NC * ND; ++k) {
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        gu_ref_values[k][lane] = s_t(0);
      }
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref[ND] = {grad_ref_x[q * NS + shape], grad_ref_y[q * NS + shape]};
      for (int c = 0; c < NC; ++c) {
        const s_t *const RSTR u = u_streams[shape * NC + c];
        for (int d = 0; d < ND; ++d) {
          const int cd = c * ND + d;
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
            gu_ref_values[cd][lane] += u[lane] * gref[d];
          }
        }
      }
    }
    s_t (*const RSTR to)[VS] = &pulled_back[0];
    #pragma omp simd
    for (int lane = 0; lane < ne; ++lane) {
      const ptrdiff_t goff = q * geometry_stride + lane;
      const s_t adj_lane0 = adj0[goff];
      const s_t adj_lane1 = adj1[goff];
      const s_t adj_lane2 = adj2[goff];
      const s_t adj_lane3 = adj3[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_values[0][lane];
      const s_t gu_ref1 = gu_ref_values[1][lane];
      const s_t gu_ref2 = gu_ref_values[2][lane];
      const s_t gu_ref3 = gu_ref_values[3][lane];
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
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref0 = grad_ref_x[q * NS + shape];
      const s_t gref1 = grad_ref_y[q * NS + shape];
      const s_t w0 = gref0 * gref0;
      const s_t w1 = gref0 * gref1;
      const s_t w2 = gref1 * gref1;
      for (int o = 0; o < NO; ++o) {
        s_t *const RSTR out = out_streams[shape * NO + o];
        const int at0 = o * NP + 0;
        const int at1 = o * NP + 1;
        const int at2 = o * NP + 2;
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out[lane] += w0 * pulled_back[at0][lane] + w1 * pulled_back[at1][lane] + w2 * pulled_back[at2][lane];
        }
      }
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
