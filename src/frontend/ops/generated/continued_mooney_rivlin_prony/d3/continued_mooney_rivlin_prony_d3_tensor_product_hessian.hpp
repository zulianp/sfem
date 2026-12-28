#ifndef CONTINUED_MOONEY_RIVLIN_PRONY_D3_TENSOR_PRODUCT_HESSIAN_HPP
#define CONTINUED_MOONEY_RIVLIN_PRONY_D3_TENSOR_PRODUCT_HESSIAN_HPP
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
static SFEM_INLINE void continued_mooney_rivlin_prony_d3_tensor_product_direct_hessian_tensor_product_element_matrix(
    const s_t *const RSTR badj0,
    const s_t *const RSTR badj1,
    const s_t *const RSTR badj2,
    const s_t *const RSTR badj3,
    const s_t *const RSTR badj4,
    const s_t *const RSTR badj5,
    const s_t *const RSTR badj6,
    const s_t *const RSTR badj7,
    const s_t *const RSTR badj8,
    const s_t *const RSTR bdet0,
    const s_t *const RSTR shape_1d,
    const s_t *const RSTR grad_1d,
    const s_t *const RSTR q_weight_1d,
    const s_t C01,
    const s_t C10,
    const s_t Jc,
    const s_t Jmin,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
    const ptrdiff_t qp_stride,
    const s_t bu_data[NS * 3],
    s_t *const RSTR element_matrix
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(NS > 0, "NS must be positive");
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NDOFS = NC * NS;
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NS1 = integer_root(NS, 3);
  static_assert(ipow(NQ1, 3) == NQ, "NQ must be tensor-product compatible");
  static_assert(ipow(NS1, 3) == NS, "NS must be tensor-product compatible");
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  s_t state_gradient_ref[NC * NQ * ND];
  for (int component = 0; component < NC; ++component) {
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3, NC>(
        shape_1d, grad_1d, bu_data, component,
        state_gradient_ref + component * NQ * ND);
  }
  auto point_tangent = [&](const int q, s_t *const RSTR D, s_t *const RSTR adj_q, s_t &weight) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const ptrdiff_t goff = q;
    const s_t adj_lane0 = badj0[goff];
    const s_t adj_lane1 = badj1[goff];
    const s_t adj_lane2 = badj2[goff];
    const s_t adj_lane3 = badj3[goff];
    const s_t adj_lane4 = badj4[goff];
    const s_t adj_lane5 = badj5[goff];
    const s_t adj_lane6 = badj6[goff];
    const s_t adj_lane7 = badj7[goff];
    const s_t adj_lane8 = badj8[goff];
    const s_t det_lane0 = bdet0[goff];
    const s_t idet = s_t(1) / det_lane0;
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    const s_t iso_history_qp[6] = {iso_history_q[0], iso_history_q[1 * NQ * qp_stride], iso_history_q[2 * NQ * qp_stride], iso_history_q[3 * NQ * qp_stride], iso_history_q[4 * NQ * qp_stride], iso_history_q[5 * NQ * qp_stride]};
    const s_t gu_ref0 = state_gradient_ref[q * ND];
    const s_t gu_ref1 = state_gradient_ref[q * ND + 1];
    const s_t gu_ref2 = state_gradient_ref[q * ND + 2];
    const s_t gu_ref3 = state_gradient_ref[NQ * ND + q * ND];
    const s_t gu_ref4 = state_gradient_ref[NQ * ND + q * ND + 1];
    const s_t gu_ref5 = state_gradient_ref[NQ * ND + q * ND + 2];
    const s_t gu_ref6 = state_gradient_ref[2 * NQ * ND + q * ND];
    const s_t gu_ref7 = state_gradient_ref[2 * NQ * ND + q * ND + 1];
    const s_t gu_ref8 = state_gradient_ref[2 * NQ * ND + q * ND + 2];
    const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
    const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
    const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
    const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
    const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
    const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
    const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
    const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
    const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
    const s_t weak_hess_tmp0 = gu5*gu7;
    const s_t weak_hess_tmp1 = gu4 + s_t(1);
    const s_t weak_hess_tmp2 = gu8 + s_t(1);
    const s_t weak_hess_tmp3 = -weak_hess_tmp0 + weak_hess_tmp1*weak_hess_tmp2;
    const s_t weak_hess_tmp4 = s_t(2)*weak_hess_tmp0;
    const s_t weak_hess_tmp5 = -s_t(2)*weak_hess_tmp1*weak_hess_tmp2;
    const s_t weak_hess_tmp6 = ((s_t(1) / s_t(2)))*K;
    const s_t weak_hess_tmp7 = weak_hess_tmp6*(-weak_hess_tmp4 - weak_hess_tmp5);
    const s_t weak_hess_tmp8 = gu3*weak_hess_tmp2;
    const s_t weak_hess_tmp9 = gu6*weak_hess_tmp1;
    const s_t weak_hess_tmp10 = gu0 + s_t(1);
    const s_t weak_hess_tmp11 = gu1*gu5*gu6 - gu1*weak_hess_tmp8 + gu2*gu3*gu7 - gu2*weak_hess_tmp9 - weak_hess_tmp0*weak_hess_tmp10 + weak_hess_tmp1*weak_hess_tmp10*weak_hess_tmp2;
    const s_t weak_hess_tmp12 = s_t(2)*sfem_continued_power<s_t>(weak_hess_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp13 = sfem_continued_power_d1<s_t>(weak_hess_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp14 = weak_hess_tmp13*weak_hess_tmp3;
    const s_t weak_hess_tmp15 = pow_2(weak_hess_tmp3);
    const s_t weak_hess_tmp16 = pow_2(gu1);
    const s_t weak_hess_tmp17 = pow_2(gu7);
    const s_t weak_hess_tmp18 = pow_2(weak_hess_tmp1);
    const s_t weak_hess_tmp19 = weak_hess_tmp16 + weak_hess_tmp17 + weak_hess_tmp18;
    const s_t weak_hess_tmp20 = pow_2(gu2);
    const s_t weak_hess_tmp21 = pow_2(gu5);
    const s_t weak_hess_tmp22 = pow_2(weak_hess_tmp2);
    const s_t weak_hess_tmp23 = weak_hess_tmp20 + weak_hess_tmp21 + weak_hess_tmp22;
    const s_t weak_hess_tmp24 = pow_2(gu3);
    const s_t weak_hess_tmp25 = pow_2(gu6);
    const s_t weak_hess_tmp26 = pow_2(weak_hess_tmp10);
    const s_t weak_hess_tmp27 = weak_hess_tmp24 + weak_hess_tmp25 + weak_hess_tmp26;
    const s_t weak_hess_tmp28 = weak_hess_tmp19 + weak_hess_tmp23 + weak_hess_tmp27;
    const s_t weak_hess_tmp29 = weak_hess_tmp28*sfem_continued_power_d2<s_t>(weak_hess_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp30 = s_t(2)*weak_hess_tmp21;
    const s_t weak_hess_tmp31 = s_t(2)*weak_hess_tmp22;
    const s_t weak_hess_tmp32 = weak_hess_tmp30 + weak_hess_tmp31;
    const s_t weak_hess_tmp33 = s_t(2)*weak_hess_tmp17;
    const s_t weak_hess_tmp34 = s_t(2)*weak_hess_tmp18;
    const s_t weak_hess_tmp35 = weak_hess_tmp33 + weak_hess_tmp34;
    const s_t weak_hess_tmp36 = sfem_continued_power<s_t>(weak_hess_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp37 = gu6*gu7;
    const s_t weak_hess_tmp38 = gu1*weak_hess_tmp10;
    const s_t weak_hess_tmp39 = gu3*weak_hess_tmp1;
    const s_t weak_hess_tmp40 = weak_hess_tmp37 + weak_hess_tmp38 + weak_hess_tmp39;
    const s_t weak_hess_tmp41 = s_t(2)*gu1;
    const s_t weak_hess_tmp42 = gu3*gu5;
    const s_t weak_hess_tmp43 = gu2*weak_hess_tmp10;
    const s_t weak_hess_tmp44 = gu6*weak_hess_tmp2;
    const s_t weak_hess_tmp45 = weak_hess_tmp42 + weak_hess_tmp43 + weak_hess_tmp44;
    const s_t weak_hess_tmp46 = s_t(2)*gu2;
    const s_t weak_hess_tmp47 = s_t(2)*weak_hess_tmp10;
    const s_t weak_hess_tmp48 = sfem_continued_power_d1<s_t>(weak_hess_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp49 = weak_hess_tmp48*(s_t(2)*weak_hess_tmp10*weak_hess_tmp28 - weak_hess_tmp27*weak_hess_tmp47 - weak_hess_tmp40*weak_hess_tmp41 - weak_hess_tmp45*weak_hess_tmp46);
    const s_t weak_hess_tmp50 = gu1*gu2;
    const s_t weak_hess_tmp51 = gu5*weak_hess_tmp1;
    const s_t weak_hess_tmp52 = gu7*weak_hess_tmp2;
    const s_t weak_hess_tmp53 = weak_hess_tmp50 + weak_hess_tmp51 + weak_hess_tmp52;
    const s_t weak_hess_tmp54 = -(s_t(1) / s_t(2))*pow_2(weak_hess_tmp19) - (s_t(1) / s_t(2))*pow_2(weak_hess_tmp23) - (s_t(1) / s_t(2))*pow_2(weak_hess_tmp27) + ((s_t(1) / s_t(2)))*pow_2(weak_hess_tmp28) - pow_2(weak_hess_tmp40) - pow_2(weak_hess_tmp45) - pow_2(weak_hess_tmp53);
    const s_t weak_hess_tmp55 = weak_hess_tmp54*sfem_continued_power_d2<s_t>(weak_hess_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
    const s_t weak_hess_tmp56 = gu5*gu6 - weak_hess_tmp8;
    const s_t weak_hess_tmp57 = weak_hess_tmp13*weak_hess_tmp47;
    const s_t weak_hess_tmp58 = weak_hess_tmp3*weak_hess_tmp56;
    const s_t weak_hess_tmp59 = s_t(2)*weak_hess_tmp37;
    const s_t weak_hess_tmp60 = s_t(2)*weak_hess_tmp39;
    const s_t weak_hess_tmp61 = s_t(2)*gu1*weak_hess_tmp28 - weak_hess_tmp19*weak_hess_tmp41 - weak_hess_tmp40*weak_hess_tmp47 - weak_hess_tmp46*weak_hess_tmp53;
    const s_t weak_hess_tmp62 = weak_hess_tmp3*weak_hess_tmp48;
    const s_t weak_hess_tmp63 = gu3*gu7;
    const s_t weak_hess_tmp64 = weak_hess_tmp63 - weak_hess_tmp9;
    const s_t weak_hess_tmp65 = weak_hess_tmp3*weak_hess_tmp64;
    const s_t weak_hess_tmp66 = s_t(2)*weak_hess_tmp42;
    const s_t weak_hess_tmp67 = s_t(2)*weak_hess_tmp44;
    const s_t weak_hess_tmp68 = s_t(2)*gu2*weak_hess_tmp28 - weak_hess_tmp23*weak_hess_tmp46 - weak_hess_tmp41*weak_hess_tmp53 - weak_hess_tmp45*weak_hess_tmp47;
    const s_t weak_hess_tmp69 = gu1*weak_hess_tmp2;
    const s_t weak_hess_tmp70 = gu2*gu7 - weak_hess_tmp69;
    const s_t weak_hess_tmp71 = s_t(2)*gu3;
    const s_t weak_hess_tmp72 = weak_hess_tmp3*weak_hess_tmp70;
    const s_t weak_hess_tmp73 = gu5*weak_hess_tmp46;
    const s_t weak_hess_tmp74 = weak_hess_tmp1*weak_hess_tmp41;
    const s_t weak_hess_tmp75 = s_t(2)*gu5;
    const s_t weak_hess_tmp76 = s_t(2)*weak_hess_tmp1;
    const s_t weak_hess_tmp77 = s_t(2)*gu3*weak_hess_tmp28 - weak_hess_tmp27*weak_hess_tmp71 - weak_hess_tmp40*weak_hess_tmp76 - weak_hess_tmp45*weak_hess_tmp75;
    const s_t weak_hess_tmp78 = gu2*gu6;
    const s_t weak_hess_tmp79 = weak_hess_tmp10*weak_hess_tmp2 - weak_hess_tmp78;
    const s_t weak_hess_tmp80 = gu0*gu4;
    const s_t weak_hess_tmp81 = gu1*gu3;
    const s_t weak_hess_tmp82 = gu5*gu6;
    const s_t weak_hess_tmp83 = K*(gu0*gu8 - gu0*weak_hess_tmp0 + gu0 + gu1*weak_hess_tmp82 + gu2*weak_hess_tmp63 + gu4*gu8 - gu4*weak_hess_tmp78 + gu4 + gu8*weak_hess_tmp80 - gu8*weak_hess_tmp81 + gu8 - weak_hess_tmp0 - weak_hess_tmp78 + weak_hess_tmp80 - weak_hess_tmp81);
    const s_t weak_hess_tmp84 = weak_hess_tmp2*weak_hess_tmp83;
    const s_t weak_hess_tmp85 = weak_hess_tmp13*weak_hess_tmp28;
    const s_t weak_hess_tmp86 = weak_hess_tmp2*weak_hess_tmp85;
    const s_t weak_hess_tmp87 = weak_hess_tmp3*weak_hess_tmp79;
    const s_t weak_hess_tmp88 = s_t(2)*weak_hess_tmp81;
    const s_t weak_hess_tmp89 = s_t(2)*weak_hess_tmp1*weak_hess_tmp28 - weak_hess_tmp19*weak_hess_tmp76 - weak_hess_tmp40*weak_hess_tmp71 - weak_hess_tmp53*weak_hess_tmp75;
    const s_t weak_hess_tmp90 = weak_hess_tmp48*weak_hess_tmp54;
    const s_t weak_hess_tmp91 = weak_hess_tmp2*weak_hess_tmp90;
    const s_t weak_hess_tmp92 = gu1*gu6;
    const s_t weak_hess_tmp93 = gu7*weak_hess_tmp10;
    const s_t weak_hess_tmp94 = weak_hess_tmp92 - weak_hess_tmp93;
    const s_t weak_hess_tmp95 = gu7*weak_hess_tmp83;
    const s_t weak_hess_tmp96 = gu7*weak_hess_tmp85;
    const s_t weak_hess_tmp97 = weak_hess_tmp3*weak_hess_tmp94;
    const s_t weak_hess_tmp98 = gu2*gu3;
    const s_t weak_hess_tmp99 = s_t(2)*weak_hess_tmp98;
    const s_t weak_hess_tmp100 = s_t(2)*gu5*weak_hess_tmp28 - weak_hess_tmp23*weak_hess_tmp75 - weak_hess_tmp45*weak_hess_tmp71 - weak_hess_tmp53*weak_hess_tmp76;
    const s_t weak_hess_tmp101 = gu7*weak_hess_tmp90;
    const s_t weak_hess_tmp102 = gu1*gu5;
    const s_t weak_hess_tmp103 = gu2*weak_hess_tmp1;
    const s_t weak_hess_tmp104 = weak_hess_tmp102 - weak_hess_tmp103;
    const s_t weak_hess_tmp105 = s_t(2)*gu6;
    const s_t weak_hess_tmp106 = weak_hess_tmp104*weak_hess_tmp3;
    const s_t weak_hess_tmp107 = gu7*weak_hess_tmp41;
    const s_t weak_hess_tmp108 = weak_hess_tmp2*weak_hess_tmp46;
    const s_t weak_hess_tmp109 = s_t(2)*gu7;
    const s_t weak_hess_tmp110 = s_t(2)*weak_hess_tmp2;
    const s_t weak_hess_tmp111 = s_t(2)*gu6*weak_hess_tmp28 - weak_hess_tmp105*weak_hess_tmp27 - weak_hess_tmp109*weak_hess_tmp40 - weak_hess_tmp110*weak_hess_tmp45;
    const s_t weak_hess_tmp112 = gu5*weak_hess_tmp10;
    const s_t weak_hess_tmp113 = -weak_hess_tmp112 + weak_hess_tmp98;
    const s_t weak_hess_tmp114 = gu5*weak_hess_tmp83;
    const s_t weak_hess_tmp115 = gu5*weak_hess_tmp85;
    const s_t weak_hess_tmp116 = weak_hess_tmp113*weak_hess_tmp3;
    const s_t weak_hess_tmp117 = s_t(2)*weak_hess_tmp92;
    const s_t weak_hess_tmp118 = s_t(2)*gu7*weak_hess_tmp28 - weak_hess_tmp105*weak_hess_tmp40 - weak_hess_tmp109*weak_hess_tmp19 - weak_hess_tmp110*weak_hess_tmp53;
    const s_t weak_hess_tmp119 = gu5*weak_hess_tmp90;
    const s_t weak_hess_tmp120 = weak_hess_tmp1*weak_hess_tmp10 - weak_hess_tmp81;
    const s_t weak_hess_tmp121 = weak_hess_tmp1*weak_hess_tmp83;
    const s_t weak_hess_tmp122 = weak_hess_tmp1*weak_hess_tmp85;
    const s_t weak_hess_tmp123 = weak_hess_tmp120*weak_hess_tmp3;
    const s_t weak_hess_tmp124 = s_t(2)*weak_hess_tmp78;
    const s_t weak_hess_tmp125 = -weak_hess_tmp105*weak_hess_tmp45 - weak_hess_tmp109*weak_hess_tmp53 - weak_hess_tmp110*weak_hess_tmp23 + s_t(2)*weak_hess_tmp2*weak_hess_tmp28;
    const s_t weak_hess_tmp126 = weak_hess_tmp1*weak_hess_tmp90;
    const s_t weak_hess_tmp127 = -s_t(2)*weak_hess_tmp82;
    const s_t weak_hess_tmp128 = s_t(2)*weak_hess_tmp8;
    const s_t weak_hess_tmp129 = weak_hess_tmp6*(-weak_hess_tmp127 - weak_hess_tmp128);
    const s_t weak_hess_tmp130 = weak_hess_tmp13*weak_hess_tmp56;
    const s_t weak_hess_tmp131 = pow_2(weak_hess_tmp56);
    const s_t weak_hess_tmp132 = s_t(2)*weak_hess_tmp24;
    const s_t weak_hess_tmp133 = s_t(2)*weak_hess_tmp25;
    const s_t weak_hess_tmp134 = weak_hess_tmp132 + weak_hess_tmp133;
    const s_t weak_hess_tmp135 = weak_hess_tmp48*weak_hess_tmp61;
    const s_t weak_hess_tmp136 = weak_hess_tmp13*weak_hess_tmp41;
    const s_t weak_hess_tmp137 = weak_hess_tmp56*weak_hess_tmp64;
    const s_t weak_hess_tmp138 = s_t(2)*weak_hess_tmp51;
    const s_t weak_hess_tmp139 = s_t(2)*weak_hess_tmp52;
    const s_t weak_hess_tmp140 = weak_hess_tmp48*weak_hess_tmp56;
    const s_t weak_hess_tmp141 = weak_hess_tmp56*weak_hess_tmp70;
    const s_t weak_hess_tmp142 = -s_t(2)*weak_hess_tmp1*weak_hess_tmp10;
    const s_t weak_hess_tmp143 = weak_hess_tmp56*weak_hess_tmp79;
    const s_t weak_hess_tmp144 = gu3*weak_hess_tmp47;
    const s_t weak_hess_tmp145 = gu6*weak_hess_tmp83;
    const s_t weak_hess_tmp146 = gu6*weak_hess_tmp85;
    const s_t weak_hess_tmp147 = weak_hess_tmp56*weak_hess_tmp94;
    const s_t weak_hess_tmp148 = -s_t(2)*weak_hess_tmp103;
    const s_t weak_hess_tmp149 = gu6*weak_hess_tmp90;
    const s_t weak_hess_tmp150 = weak_hess_tmp104*weak_hess_tmp56;
    const s_t weak_hess_tmp151 = -s_t(2)*weak_hess_tmp93;
    const s_t weak_hess_tmp152 = weak_hess_tmp113*weak_hess_tmp56;
    const s_t weak_hess_tmp153 = gu6*weak_hess_tmp47;
    const s_t weak_hess_tmp154 = gu3*weak_hess_tmp83;
    const s_t weak_hess_tmp155 = gu3*weak_hess_tmp85;
    const s_t weak_hess_tmp156 = weak_hess_tmp120*weak_hess_tmp56;
    const s_t weak_hess_tmp157 = -s_t(2)*gu2*gu7;
    const s_t weak_hess_tmp158 = gu3*weak_hess_tmp90;
    const s_t weak_hess_tmp159 = s_t(2)*weak_hess_tmp63;
    const s_t weak_hess_tmp160 = -s_t(2)*weak_hess_tmp9;
    const s_t weak_hess_tmp161 = weak_hess_tmp6*(weak_hess_tmp159 + weak_hess_tmp160);
    const s_t weak_hess_tmp162 = weak_hess_tmp13*weak_hess_tmp64;
    const s_t weak_hess_tmp163 = pow_2(weak_hess_tmp64);
    const s_t weak_hess_tmp164 = weak_hess_tmp48*weak_hess_tmp68;
    const s_t weak_hess_tmp165 = weak_hess_tmp13*weak_hess_tmp46;
    const s_t weak_hess_tmp166 = weak_hess_tmp64*weak_hess_tmp70;
    const s_t weak_hess_tmp167 = -s_t(2)*weak_hess_tmp112;
    const s_t weak_hess_tmp168 = weak_hess_tmp48*weak_hess_tmp64;
    const s_t weak_hess_tmp169 = weak_hess_tmp64*weak_hess_tmp79;
    const s_t weak_hess_tmp170 = s_t(2)*weak_hess_tmp102;
    const s_t weak_hess_tmp171 = weak_hess_tmp64*weak_hess_tmp94;
    const s_t weak_hess_tmp172 = weak_hess_tmp104*weak_hess_tmp64;
    const s_t weak_hess_tmp173 = -s_t(2)*weak_hess_tmp10*weak_hess_tmp2;
    const s_t weak_hess_tmp174 = weak_hess_tmp113*weak_hess_tmp64;
    const s_t weak_hess_tmp175 = s_t(2)*weak_hess_tmp69;
    const s_t weak_hess_tmp176 = weak_hess_tmp120*weak_hess_tmp64;
    const s_t weak_hess_tmp177 = weak_hess_tmp6*(-weak_hess_tmp157 - weak_hess_tmp175);
    const s_t weak_hess_tmp178 = weak_hess_tmp13*weak_hess_tmp70;
    const s_t weak_hess_tmp179 = pow_2(weak_hess_tmp70);
    const s_t weak_hess_tmp180 = s_t(2)*weak_hess_tmp20;
    const s_t weak_hess_tmp181 = weak_hess_tmp180 + weak_hess_tmp31;
    const s_t weak_hess_tmp182 = s_t(2)*weak_hess_tmp16;
    const s_t weak_hess_tmp183 = weak_hess_tmp182 + weak_hess_tmp33;
    const s_t weak_hess_tmp184 = weak_hess_tmp48*weak_hess_tmp70;
    const s_t weak_hess_tmp185 = weak_hess_tmp13*weak_hess_tmp71;
    const s_t weak_hess_tmp186 = weak_hess_tmp70*weak_hess_tmp79;
    const s_t weak_hess_tmp187 = s_t(2)*weak_hess_tmp38;
    const s_t weak_hess_tmp188 = weak_hess_tmp48*weak_hess_tmp77;
    const s_t weak_hess_tmp189 = weak_hess_tmp70*weak_hess_tmp94;
    const s_t weak_hess_tmp190 = s_t(2)*weak_hess_tmp43;
    const s_t weak_hess_tmp191 = weak_hess_tmp104*weak_hess_tmp70;
    const s_t weak_hess_tmp192 = weak_hess_tmp2*weak_hess_tmp75;
    const s_t weak_hess_tmp193 = gu7*weak_hess_tmp76;
    const s_t weak_hess_tmp194 = gu2*weak_hess_tmp83;
    const s_t weak_hess_tmp195 = gu2*weak_hess_tmp85;
    const s_t weak_hess_tmp196 = weak_hess_tmp113*weak_hess_tmp70;
    const s_t weak_hess_tmp197 = gu2*weak_hess_tmp90;
    const s_t weak_hess_tmp198 = gu1*weak_hess_tmp83;
    const s_t weak_hess_tmp199 = gu1*weak_hess_tmp85;
    const s_t weak_hess_tmp200 = weak_hess_tmp120*weak_hess_tmp70;
    const s_t weak_hess_tmp201 = gu1*weak_hess_tmp90;
    const s_t weak_hess_tmp202 = weak_hess_tmp6*(-weak_hess_tmp124 - weak_hess_tmp173);
    const s_t weak_hess_tmp203 = weak_hess_tmp13*weak_hess_tmp79;
    const s_t weak_hess_tmp204 = pow_2(weak_hess_tmp79);
    const s_t weak_hess_tmp205 = s_t(2)*weak_hess_tmp26;
    const s_t weak_hess_tmp206 = weak_hess_tmp133 + weak_hess_tmp205;
    const s_t weak_hess_tmp207 = weak_hess_tmp48*weak_hess_tmp89;
    const s_t weak_hess_tmp208 = weak_hess_tmp13*weak_hess_tmp76;
    const s_t weak_hess_tmp209 = weak_hess_tmp79*weak_hess_tmp94;
    const s_t weak_hess_tmp210 = s_t(2)*weak_hess_tmp50;
    const s_t weak_hess_tmp211 = weak_hess_tmp48*weak_hess_tmp79;
    const s_t weak_hess_tmp212 = weak_hess_tmp104*weak_hess_tmp79;
    const s_t weak_hess_tmp213 = weak_hess_tmp113*weak_hess_tmp79;
    const s_t weak_hess_tmp214 = gu6*weak_hess_tmp71;
    const s_t weak_hess_tmp215 = weak_hess_tmp10*weak_hess_tmp83;
    const s_t weak_hess_tmp216 = weak_hess_tmp10*weak_hess_tmp85;
    const s_t weak_hess_tmp217 = weak_hess_tmp120*weak_hess_tmp79;
    const s_t weak_hess_tmp218 = weak_hess_tmp10*weak_hess_tmp90;
    const s_t weak_hess_tmp219 = weak_hess_tmp6*(weak_hess_tmp117 + weak_hess_tmp151);
    const s_t weak_hess_tmp220 = weak_hess_tmp13*weak_hess_tmp94;
    const s_t weak_hess_tmp221 = pow_2(weak_hess_tmp94);
    const s_t weak_hess_tmp222 = weak_hess_tmp100*weak_hess_tmp48;
    const s_t weak_hess_tmp223 = weak_hess_tmp13*weak_hess_tmp75;
    const s_t weak_hess_tmp224 = weak_hess_tmp104*weak_hess_tmp94;
    const s_t weak_hess_tmp225 = weak_hess_tmp48*weak_hess_tmp94;
    const s_t weak_hess_tmp226 = weak_hess_tmp113*weak_hess_tmp94;
    const s_t weak_hess_tmp227 = weak_hess_tmp120*weak_hess_tmp94;
    const s_t weak_hess_tmp228 = weak_hess_tmp6*(weak_hess_tmp148 + weak_hess_tmp170);
    const s_t weak_hess_tmp229 = weak_hess_tmp104*weak_hess_tmp13;
    const s_t weak_hess_tmp230 = pow_2(weak_hess_tmp104);
    const s_t weak_hess_tmp231 = weak_hess_tmp180 + weak_hess_tmp30;
    const s_t weak_hess_tmp232 = weak_hess_tmp182 + weak_hess_tmp34;
    const s_t weak_hess_tmp233 = weak_hess_tmp104*weak_hess_tmp48;
    const s_t weak_hess_tmp234 = weak_hess_tmp105*weak_hess_tmp13;
    const s_t weak_hess_tmp235 = weak_hess_tmp104*weak_hess_tmp113;
    const s_t weak_hess_tmp236 = weak_hess_tmp111*weak_hess_tmp48;
    const s_t weak_hess_tmp237 = weak_hess_tmp104*weak_hess_tmp120;
    const s_t weak_hess_tmp238 = weak_hess_tmp6*(weak_hess_tmp167 + weak_hess_tmp99);
    const s_t weak_hess_tmp239 = weak_hess_tmp113*weak_hess_tmp13;
    const s_t weak_hess_tmp240 = pow_2(weak_hess_tmp113);
    const s_t weak_hess_tmp241 = weak_hess_tmp132 + weak_hess_tmp205;
    const s_t weak_hess_tmp242 = weak_hess_tmp113*weak_hess_tmp48;
    const s_t weak_hess_tmp243 = weak_hess_tmp120*weak_hess_tmp13;
    const s_t weak_hess_tmp244 = weak_hess_tmp113*weak_hess_tmp120;
    const s_t weak_hess_tmp245 = weak_hess_tmp120*weak_hess_tmp48;
    const s_t weak_hess_tmp246 = pow_2(weak_hess_tmp120);
    D[0] = iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_hess_tmp15*weak_hess_tmp55 + s_t(2)*weak_hess_tmp3*weak_hess_tmp49 + weak_hess_tmp36*(weak_hess_tmp32 + weak_hess_tmp35)) + C10*(s_t(4)*weak_hess_tmp10*weak_hess_tmp14 + weak_hess_tmp12 + weak_hess_tmp15*weak_hess_tmp29)) + weak_hess_tmp3*weak_hess_tmp7;
    D[1] = iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_hess_tmp36*(-weak_hess_tmp59 - weak_hess_tmp60) + weak_hess_tmp49*weak_hess_tmp56 + weak_hess_tmp55*weak_hess_tmp58 + weak_hess_tmp61*weak_hess_tmp62) + C10*(weak_hess_tmp14*weak_hess_tmp41 + weak_hess_tmp29*weak_hess_tmp58 + weak_hess_tmp56*weak_hess_tmp57)) + weak_hess_tmp56*weak_hess_tmp7;
    D[2] = iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_hess_tmp36*(-weak_hess_tmp66 - weak_hess_tmp67) + weak_hess_tmp49*weak_hess_tmp64 + weak_hess_tmp55*weak_hess_tmp65 + weak_hess_tmp62*weak_hess_tmp68) + C10*(weak_hess_tmp14*weak_hess_tmp46 + weak_hess_tmp29*weak_hess_tmp65 + weak_hess_tmp57*weak_hess_tmp64)) + weak_hess_tmp64*weak_hess_tmp7;
    D[3] = iso_relaxation_gamma*(C01*(weak_hess_tmp36*(-weak_hess_tmp73 - weak_hess_tmp74) + weak_hess_tmp49*weak_hess_tmp70 + weak_hess_tmp55*weak_hess_tmp72 + weak_hess_tmp62*weak_hess_tmp77) + C10*(weak_hess_tmp14*weak_hess_tmp71 + weak_hess_tmp29*weak_hess_tmp72 + weak_hess_tmp57*weak_hess_tmp70)) + weak_hess_tmp7*weak_hess_tmp70;
    D[4] = iso_relaxation_gamma*(C01*(weak_hess_tmp36*(s_t(4)*weak_hess_tmp1*weak_hess_tmp10 - weak_hess_tmp88) + weak_hess_tmp49*weak_hess_tmp79 + weak_hess_tmp55*weak_hess_tmp87 + weak_hess_tmp62*weak_hess_tmp89 + weak_hess_tmp91) + C10*(weak_hess_tmp14*weak_hess_tmp76 + weak_hess_tmp29*weak_hess_tmp87 + weak_hess_tmp57*weak_hess_tmp79 + weak_hess_tmp86)) + weak_hess_tmp7*weak_hess_tmp79 + weak_hess_tmp84;
    D[5] = iso_relaxation_gamma*(C01*(weak_hess_tmp100*weak_hess_tmp62 - weak_hess_tmp101 + weak_hess_tmp36*(s_t(4)*gu5*weak_hess_tmp10 - weak_hess_tmp99) + weak_hess_tmp49*weak_hess_tmp94 + weak_hess_tmp55*weak_hess_tmp97) + C10*(weak_hess_tmp14*weak_hess_tmp75 + weak_hess_tmp29*weak_hess_tmp97 + weak_hess_tmp57*weak_hess_tmp94 - weak_hess_tmp96)) + weak_hess_tmp7*weak_hess_tmp94 - weak_hess_tmp95;
    D[6] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp49 + weak_hess_tmp106*weak_hess_tmp55 + weak_hess_tmp111*weak_hess_tmp62 + weak_hess_tmp36*(-weak_hess_tmp107 - weak_hess_tmp108)) + C10*(weak_hess_tmp104*weak_hess_tmp57 + weak_hess_tmp105*weak_hess_tmp14 + weak_hess_tmp106*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp7;
    D[7] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp49 + weak_hess_tmp116*weak_hess_tmp55 + weak_hess_tmp118*weak_hess_tmp62 - weak_hess_tmp119 + weak_hess_tmp36*(s_t(4)*gu7*weak_hess_tmp10 - weak_hess_tmp117)) + C10*(weak_hess_tmp109*weak_hess_tmp14 + weak_hess_tmp113*weak_hess_tmp57 - weak_hess_tmp115 + weak_hess_tmp116*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp7 - weak_hess_tmp114;
    D[8] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp49 + weak_hess_tmp123*weak_hess_tmp55 + weak_hess_tmp125*weak_hess_tmp62 + weak_hess_tmp126 + weak_hess_tmp36*(s_t(4)*weak_hess_tmp10*weak_hess_tmp2 - weak_hess_tmp124)) + C10*(weak_hess_tmp110*weak_hess_tmp14 + weak_hess_tmp120*weak_hess_tmp57 + weak_hess_tmp122 + weak_hess_tmp123*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp7 + weak_hess_tmp121;
    D[10] = iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_hess_tmp131*weak_hess_tmp55 + s_t(2)*weak_hess_tmp135*weak_hess_tmp56 + weak_hess_tmp36*(weak_hess_tmp134 + weak_hess_tmp32)) + C10*(s_t(4)*gu1*weak_hess_tmp130 + weak_hess_tmp12 + weak_hess_tmp131*weak_hess_tmp29)) + weak_hess_tmp129*weak_hess_tmp56;
    D[11] = iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_hess_tmp135*weak_hess_tmp64 + weak_hess_tmp137*weak_hess_tmp55 + weak_hess_tmp140*weak_hess_tmp68 + weak_hess_tmp36*(-weak_hess_tmp138 - weak_hess_tmp139)) + C10*(weak_hess_tmp130*weak_hess_tmp46 + weak_hess_tmp136*weak_hess_tmp64 + weak_hess_tmp137*weak_hess_tmp29)) + weak_hess_tmp129*weak_hess_tmp64;
    D[12] = iso_relaxation_gamma*(C01*(weak_hess_tmp135*weak_hess_tmp70 + weak_hess_tmp140*weak_hess_tmp77 + weak_hess_tmp141*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp142 + s_t(4)*weak_hess_tmp81) - weak_hess_tmp91) + C10*(weak_hess_tmp130*weak_hess_tmp71 + weak_hess_tmp136*weak_hess_tmp70 + weak_hess_tmp141*weak_hess_tmp29 - weak_hess_tmp86)) + weak_hess_tmp129*weak_hess_tmp70 - weak_hess_tmp84;
    D[13] = iso_relaxation_gamma*(C01*(weak_hess_tmp135*weak_hess_tmp79 + weak_hess_tmp140*weak_hess_tmp89 + weak_hess_tmp143*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp144 - weak_hess_tmp73)) + C10*(weak_hess_tmp130*weak_hess_tmp76 + weak_hess_tmp136*weak_hess_tmp79 + weak_hess_tmp143*weak_hess_tmp29)) + weak_hess_tmp129*weak_hess_tmp79;
    D[14] = iso_relaxation_gamma*(C01*(weak_hess_tmp100*weak_hess_tmp140 + weak_hess_tmp135*weak_hess_tmp94 + weak_hess_tmp147*weak_hess_tmp55 + weak_hess_tmp149 + weak_hess_tmp36*(s_t(4)*weak_hess_tmp102 + weak_hess_tmp148)) + C10*(weak_hess_tmp130*weak_hess_tmp75 + weak_hess_tmp136*weak_hess_tmp94 + weak_hess_tmp146 + weak_hess_tmp147*weak_hess_tmp29)) + weak_hess_tmp129*weak_hess_tmp94 + weak_hess_tmp145;
    D[15] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp135 + weak_hess_tmp111*weak_hess_tmp140 + weak_hess_tmp119 + weak_hess_tmp150*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp151 + s_t(4)*weak_hess_tmp92)) + C10*(weak_hess_tmp104*weak_hess_tmp136 + weak_hess_tmp105*weak_hess_tmp130 + weak_hess_tmp115 + weak_hess_tmp150*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp129 + weak_hess_tmp114;
    D[16] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp135 + weak_hess_tmp118*weak_hess_tmp140 + weak_hess_tmp152*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp108 - weak_hess_tmp153)) + C10*(weak_hess_tmp109*weak_hess_tmp130 + weak_hess_tmp113*weak_hess_tmp136 + weak_hess_tmp152*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp129;
    D[17] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp135 + weak_hess_tmp125*weak_hess_tmp140 + weak_hess_tmp156*weak_hess_tmp55 - weak_hess_tmp158 + weak_hess_tmp36*(weak_hess_tmp157 + s_t(4)*weak_hess_tmp69)) + C10*(weak_hess_tmp110*weak_hess_tmp130 + weak_hess_tmp120*weak_hess_tmp136 - weak_hess_tmp155 + weak_hess_tmp156*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp129 - weak_hess_tmp154;
    D[20] = iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_hess_tmp163*weak_hess_tmp55 + s_t(2)*weak_hess_tmp164*weak_hess_tmp64 + weak_hess_tmp36*(weak_hess_tmp134 + weak_hess_tmp35)) + C10*(s_t(4)*gu2*weak_hess_tmp162 + weak_hess_tmp12 + weak_hess_tmp163*weak_hess_tmp29)) + weak_hess_tmp161*weak_hess_tmp64;
    D[21] = iso_relaxation_gamma*(C01*(weak_hess_tmp101 + weak_hess_tmp164*weak_hess_tmp70 + weak_hess_tmp166*weak_hess_tmp55 + weak_hess_tmp168*weak_hess_tmp77 + weak_hess_tmp36*(weak_hess_tmp167 + s_t(4)*weak_hess_tmp98)) + C10*(weak_hess_tmp162*weak_hess_tmp71 + weak_hess_tmp165*weak_hess_tmp70 + weak_hess_tmp166*weak_hess_tmp29 + weak_hess_tmp96)) + weak_hess_tmp161*weak_hess_tmp70 + weak_hess_tmp95;
    D[22] = iso_relaxation_gamma*(C01*(-weak_hess_tmp149 + weak_hess_tmp164*weak_hess_tmp79 + weak_hess_tmp168*weak_hess_tmp89 + weak_hess_tmp169*weak_hess_tmp55 + weak_hess_tmp36*(s_t(4)*gu2*weak_hess_tmp1 - weak_hess_tmp170)) + C10*(-weak_hess_tmp146 + weak_hess_tmp162*weak_hess_tmp76 + weak_hess_tmp165*weak_hess_tmp79 + weak_hess_tmp169*weak_hess_tmp29)) - weak_hess_tmp145 + weak_hess_tmp161*weak_hess_tmp79;
    D[23] = iso_relaxation_gamma*(C01*(weak_hess_tmp100*weak_hess_tmp168 + weak_hess_tmp164*weak_hess_tmp94 + weak_hess_tmp171*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp144 - weak_hess_tmp74)) + C10*(weak_hess_tmp162*weak_hess_tmp75 + weak_hess_tmp165*weak_hess_tmp94 + weak_hess_tmp171*weak_hess_tmp29)) + weak_hess_tmp161*weak_hess_tmp94;
    D[24] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp164 + weak_hess_tmp111*weak_hess_tmp168 - weak_hess_tmp126 + weak_hess_tmp172*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp173 + s_t(4)*weak_hess_tmp78)) + C10*(weak_hess_tmp104*weak_hess_tmp165 + weak_hess_tmp105*weak_hess_tmp162 - weak_hess_tmp122 + weak_hess_tmp172*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp161 - weak_hess_tmp121;
    D[25] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp164 + weak_hess_tmp118*weak_hess_tmp168 + weak_hess_tmp158 + weak_hess_tmp174*weak_hess_tmp55 + weak_hess_tmp36*(s_t(4)*gu2*gu7 - weak_hess_tmp175)) + C10*(weak_hess_tmp109*weak_hess_tmp162 + weak_hess_tmp113*weak_hess_tmp165 + weak_hess_tmp155 + weak_hess_tmp174*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp161 + weak_hess_tmp154;
    D[26] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp164 + weak_hess_tmp125*weak_hess_tmp168 + weak_hess_tmp176*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp107 - weak_hess_tmp153)) + C10*(weak_hess_tmp110*weak_hess_tmp162 + weak_hess_tmp120*weak_hess_tmp165 + weak_hess_tmp176*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp161;
    D[30] = iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_hess_tmp179*weak_hess_tmp55 + s_t(2)*weak_hess_tmp184*weak_hess_tmp77 + weak_hess_tmp36*(weak_hess_tmp181 + weak_hess_tmp183)) + C10*(s_t(4)*gu3*weak_hess_tmp178 + weak_hess_tmp12 + weak_hess_tmp179*weak_hess_tmp29)) + weak_hess_tmp177*weak_hess_tmp70;
    D[31] = iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_hess_tmp184*weak_hess_tmp89 + weak_hess_tmp186*weak_hess_tmp55 + weak_hess_tmp188*weak_hess_tmp79 + weak_hess_tmp36*(-weak_hess_tmp187 - weak_hess_tmp59)) + C10*(weak_hess_tmp178*weak_hess_tmp76 + weak_hess_tmp185*weak_hess_tmp79 + weak_hess_tmp186*weak_hess_tmp29)) + weak_hess_tmp177*weak_hess_tmp79;
    D[32] = iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_hess_tmp100*weak_hess_tmp184 + weak_hess_tmp188*weak_hess_tmp94 + weak_hess_tmp189*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp190 - weak_hess_tmp67)) + C10*(weak_hess_tmp178*weak_hess_tmp75 + weak_hess_tmp185*weak_hess_tmp94 + weak_hess_tmp189*weak_hess_tmp29)) + weak_hess_tmp177*weak_hess_tmp94;
    D[33] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp188 + weak_hess_tmp111*weak_hess_tmp184 + weak_hess_tmp191*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp192 - weak_hess_tmp193)) + C10*(weak_hess_tmp104*weak_hess_tmp185 + weak_hess_tmp105*weak_hess_tmp178 + weak_hess_tmp191*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp177;
    D[34] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp188 + weak_hess_tmp118*weak_hess_tmp184 + weak_hess_tmp196*weak_hess_tmp55 + weak_hess_tmp197 + weak_hess_tmp36*(weak_hess_tmp160 + s_t(4)*weak_hess_tmp63)) + C10*(weak_hess_tmp109*weak_hess_tmp178 + weak_hess_tmp113*weak_hess_tmp185 + weak_hess_tmp195 + weak_hess_tmp196*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp177 + weak_hess_tmp194;
    D[35] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp188 + weak_hess_tmp125*weak_hess_tmp184 + weak_hess_tmp200*weak_hess_tmp55 - weak_hess_tmp201 + weak_hess_tmp36*(weak_hess_tmp127 + s_t(4)*weak_hess_tmp8)) + C10*(weak_hess_tmp110*weak_hess_tmp178 + weak_hess_tmp120*weak_hess_tmp185 - weak_hess_tmp199 + weak_hess_tmp200*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp177 - weak_hess_tmp198;
    D[40] = iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_hess_tmp204*weak_hess_tmp55 + s_t(2)*weak_hess_tmp207*weak_hess_tmp79 + weak_hess_tmp36*(weak_hess_tmp181 + weak_hess_tmp206)) + C10*(s_t(4)*weak_hess_tmp1*weak_hess_tmp203 + weak_hess_tmp12 + weak_hess_tmp204*weak_hess_tmp29)) + weak_hess_tmp202*weak_hess_tmp79;
    D[41] = iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_hess_tmp100*weak_hess_tmp211 + weak_hess_tmp207*weak_hess_tmp94 + weak_hess_tmp209*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp139 - weak_hess_tmp210)) + C10*(weak_hess_tmp203*weak_hess_tmp75 + weak_hess_tmp208*weak_hess_tmp94 + weak_hess_tmp209*weak_hess_tmp29)) + weak_hess_tmp202*weak_hess_tmp94;
    D[42] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp207 + weak_hess_tmp111*weak_hess_tmp211 - weak_hess_tmp197 + weak_hess_tmp212*weak_hess_tmp55 + weak_hess_tmp36*(s_t(4)*gu6*weak_hess_tmp1 - weak_hess_tmp159)) + C10*(weak_hess_tmp104*weak_hess_tmp208 + weak_hess_tmp105*weak_hess_tmp203 - weak_hess_tmp195 + weak_hess_tmp212*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp202 - weak_hess_tmp194;
    D[43] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp207 + weak_hess_tmp118*weak_hess_tmp211 + weak_hess_tmp213*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp192 - weak_hess_tmp214)) + C10*(weak_hess_tmp109*weak_hess_tmp203 + weak_hess_tmp113*weak_hess_tmp208 + weak_hess_tmp213*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp202;
    D[44] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp207 + weak_hess_tmp125*weak_hess_tmp211 + weak_hess_tmp217*weak_hess_tmp55 + weak_hess_tmp218 + weak_hess_tmp36*(s_t(4)*weak_hess_tmp1*weak_hess_tmp2 - weak_hess_tmp4)) + C10*(weak_hess_tmp110*weak_hess_tmp203 + weak_hess_tmp120*weak_hess_tmp208 + weak_hess_tmp216 + weak_hess_tmp217*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp202 + weak_hess_tmp215;
    D[50] = iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_hess_tmp221*weak_hess_tmp55 + s_t(2)*weak_hess_tmp222*weak_hess_tmp94 + weak_hess_tmp36*(weak_hess_tmp183 + weak_hess_tmp206)) + C10*(s_t(4)*gu5*weak_hess_tmp220 + weak_hess_tmp12 + weak_hess_tmp221*weak_hess_tmp29)) + weak_hess_tmp219*weak_hess_tmp94;
    D[51] = iso_relaxation_gamma*(C01*(weak_hess_tmp104*weak_hess_tmp222 + weak_hess_tmp111*weak_hess_tmp225 + weak_hess_tmp201 + weak_hess_tmp224*weak_hess_tmp55 + weak_hess_tmp36*(s_t(4)*gu5*gu6 - weak_hess_tmp128)) + C10*(weak_hess_tmp104*weak_hess_tmp223 + weak_hess_tmp105*weak_hess_tmp220 + weak_hess_tmp199 + weak_hess_tmp224*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp219 + weak_hess_tmp198;
    D[52] = iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp222 + weak_hess_tmp118*weak_hess_tmp225 - weak_hess_tmp218 + weak_hess_tmp226*weak_hess_tmp55 + weak_hess_tmp36*(s_t(4)*weak_hess_tmp0 + weak_hess_tmp5)) + C10*(weak_hess_tmp109*weak_hess_tmp220 + weak_hess_tmp113*weak_hess_tmp223 - weak_hess_tmp216 + weak_hess_tmp226*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp219 - weak_hess_tmp215;
    D[53] = iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp222 + weak_hess_tmp125*weak_hess_tmp225 + weak_hess_tmp227*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp193 - weak_hess_tmp214)) + C10*(weak_hess_tmp110*weak_hess_tmp220 + weak_hess_tmp120*weak_hess_tmp223 + weak_hess_tmp227*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp219;
    D[60] = iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*weak_hess_tmp111*weak_hess_tmp233 + weak_hess_tmp230*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp231 + weak_hess_tmp232)) + C10*(s_t(4)*gu6*weak_hess_tmp229 + weak_hess_tmp12 + weak_hess_tmp230*weak_hess_tmp29)) + weak_hess_tmp104*weak_hess_tmp228;
    D[61] = iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_hess_tmp113*weak_hess_tmp236 + weak_hess_tmp118*weak_hess_tmp233 + weak_hess_tmp235*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp187 - weak_hess_tmp60)) + C10*(weak_hess_tmp109*weak_hess_tmp229 + weak_hess_tmp113*weak_hess_tmp234 + weak_hess_tmp235*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp228;
    D[62] = iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_hess_tmp120*weak_hess_tmp236 + weak_hess_tmp125*weak_hess_tmp233 + weak_hess_tmp237*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp190 - weak_hess_tmp66)) + C10*(weak_hess_tmp110*weak_hess_tmp229 + weak_hess_tmp120*weak_hess_tmp234 + weak_hess_tmp237*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp228;
    D[70] = iso_history_qp[1] + iso_relaxation_gamma*(C01*(s_t(2)*weak_hess_tmp118*weak_hess_tmp242 + weak_hess_tmp240*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp231 + weak_hess_tmp241)) + C10*(s_t(4)*gu7*weak_hess_tmp239 + weak_hess_tmp12 + weak_hess_tmp240*weak_hess_tmp29)) + weak_hess_tmp113*weak_hess_tmp238;
    D[71] = iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_hess_tmp118*weak_hess_tmp245 + weak_hess_tmp125*weak_hess_tmp242 + weak_hess_tmp244*weak_hess_tmp55 + weak_hess_tmp36*(-weak_hess_tmp138 - weak_hess_tmp210)) + C10*(weak_hess_tmp109*weak_hess_tmp243 + weak_hess_tmp110*weak_hess_tmp239 + weak_hess_tmp244*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp238;
    D[80] = iso_history_qp[2] + iso_relaxation_gamma*(C01*(s_t(2)*weak_hess_tmp125*weak_hess_tmp245 + weak_hess_tmp246*weak_hess_tmp55 + weak_hess_tmp36*(weak_hess_tmp232 + weak_hess_tmp241)) + C10*(weak_hess_tmp12 + s_t(4)*weak_hess_tmp2*weak_hess_tmp243 + weak_hess_tmp246*weak_hess_tmp29)) + weak_hess_tmp120*weak_hess_tmp6*(-weak_hess_tmp142 - weak_hess_tmp88);
    D[9] = D[1];
    D[18] = D[2];
    D[27] = D[3];
    D[36] = D[4];
    D[45] = D[5];
    D[54] = D[6];
    D[63] = D[7];
    D[72] = D[8];
    D[19] = D[11];
    D[28] = D[12];
    D[37] = D[13];
    D[46] = D[14];
    D[55] = D[15];
    D[64] = D[16];
    D[73] = D[17];
    D[29] = D[21];
    D[38] = D[22];
    D[47] = D[23];
    D[56] = D[24];
    D[65] = D[25];
    D[74] = D[26];
    D[39] = D[31];
    D[48] = D[32];
    D[57] = D[33];
    D[66] = D[34];
    D[75] = D[35];
    D[49] = D[41];
    D[58] = D[42];
    D[67] = D[43];
    D[76] = D[44];
    D[59] = D[51];
    D[68] = D[52];
    D[77] = D[53];
    D[69] = D[61];
    D[78] = D[62];
    D[79] = D[71];
    adj_q[0] = adj_lane0;
    adj_q[1] = adj_lane1;
    adj_q[2] = adj_lane2;
    adj_q[3] = adj_lane3;
    adj_q[4] = adj_lane4;
    adj_q[5] = adj_lane5;
    adj_q[6] = adj_lane6;
    adj_q[7] = adj_lane7;
    adj_q[8] = adj_lane8;
    weight = qw * idet;
  };
  if constexpr (NS1 == 2) {
    if constexpr (PROJECT) {
      s_t Dq[NQ * 81], adjq[NQ * ND * ND], weights[NQ];
      for (int q = 0; q < NQ; ++q) {
        point_tangent(q, &Dq[q * 81], &adjq[q * ND * ND], weights[q]);
      }
      project_abs_symmetric_lanes<s_t, 9, NQ>(Dq);
      for (int q = 0; q < NQ; ++q) {
        s_t g_ref[ND * NS];
        tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
        point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, &adjq[q * ND * ND], weights[q], &Dq[q * 81], element_matrix);
      }
    } else {
      for (int q = 0; q < NQ; ++q) {
        s_t D[81], adj_q[ND * ND], weight;
        point_tangent(q, D, adj_q, weight);
        s_t g_ref[ND * NS];
        tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
        point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, weight, D, element_matrix);
      }
    }
    mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
  } else {
    static constexpr int NP = NQ1 * NQ1;
    s_t slab_tangent[NP * 81];
    s_t flux[NC * ND * NP];
    for (int q_last = 0; q_last < NQ1; ++q_last) {
      if constexpr (PROJECT) {
        s_t Dp[NP * 81], adjp[NP * ND * ND], wp[NP];
        for (int p = 0; p < NP; ++p) {
          point_tangent(p + NP * q_last, &Dp[p * 81], &adjp[p * ND * ND], wp[p]);
        }
        project_abs_symmetric_lanes<s_t, 9, NP>(Dp);
        for (int p = 0; p < NP; ++p) {
          const s_t *const RSTR D = &Dp[p * 81];
          const s_t *const RSTR adj_q = &adjp[p * ND * ND];
          const s_t weight = wp[p];
          const s_t pullback_weight = weight;
          const s_t pullback_0_0_0_0 = adj_q[0] * D[0] + adj_q[1] * D[9] + adj_q[2] * D[18];
          const s_t pullback_0_0_0_1 = adj_q[0] * D[1] + adj_q[1] * D[10] + adj_q[2] * D[19];
          const s_t pullback_0_0_0_2 = adj_q[0] * D[2] + adj_q[1] * D[11] + adj_q[2] * D[20];
          const s_t pullback_0_0_1_0 = adj_q[3] * D[0] + adj_q[4] * D[9] + adj_q[5] * D[18];
          const s_t pullback_0_0_1_1 = adj_q[3] * D[1] + adj_q[4] * D[10] + adj_q[5] * D[19];
          const s_t pullback_0_0_1_2 = adj_q[3] * D[2] + adj_q[4] * D[11] + adj_q[5] * D[20];
          const s_t pullback_0_0_2_0 = adj_q[6] * D[0] + adj_q[7] * D[9] + adj_q[8] * D[18];
          const s_t pullback_0_0_2_1 = adj_q[6] * D[1] + adj_q[7] * D[10] + adj_q[8] * D[19];
          const s_t pullback_0_0_2_2 = adj_q[6] * D[2] + adj_q[7] * D[11] + adj_q[8] * D[20];
          slab_tangent[p * 81 + 0] = pullback_weight * (pullback_0_0_0_0 * adj_q[0] + pullback_0_0_0_1 * adj_q[1] + pullback_0_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 1] = pullback_weight * (pullback_0_0_0_0 * adj_q[3] + pullback_0_0_0_1 * adj_q[4] + pullback_0_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 2] = pullback_weight * (pullback_0_0_0_0 * adj_q[6] + pullback_0_0_0_1 * adj_q[7] + pullback_0_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 9] = pullback_weight * (pullback_0_0_1_0 * adj_q[0] + pullback_0_0_1_1 * adj_q[1] + pullback_0_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 10] = pullback_weight * (pullback_0_0_1_0 * adj_q[3] + pullback_0_0_1_1 * adj_q[4] + pullback_0_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 11] = pullback_weight * (pullback_0_0_1_0 * adj_q[6] + pullback_0_0_1_1 * adj_q[7] + pullback_0_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 18] = pullback_weight * (pullback_0_0_2_0 * adj_q[0] + pullback_0_0_2_1 * adj_q[1] + pullback_0_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 19] = pullback_weight * (pullback_0_0_2_0 * adj_q[3] + pullback_0_0_2_1 * adj_q[4] + pullback_0_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 20] = pullback_weight * (pullback_0_0_2_0 * adj_q[6] + pullback_0_0_2_1 * adj_q[7] + pullback_0_0_2_2 * adj_q[8]);
          const s_t pullback_0_1_0_0 = adj_q[0] * D[3] + adj_q[1] * D[12] + adj_q[2] * D[21];
          const s_t pullback_0_1_0_1 = adj_q[0] * D[4] + adj_q[1] * D[13] + adj_q[2] * D[22];
          const s_t pullback_0_1_0_2 = adj_q[0] * D[5] + adj_q[1] * D[14] + adj_q[2] * D[23];
          const s_t pullback_0_1_1_0 = adj_q[3] * D[3] + adj_q[4] * D[12] + adj_q[5] * D[21];
          const s_t pullback_0_1_1_1 = adj_q[3] * D[4] + adj_q[4] * D[13] + adj_q[5] * D[22];
          const s_t pullback_0_1_1_2 = adj_q[3] * D[5] + adj_q[4] * D[14] + adj_q[5] * D[23];
          const s_t pullback_0_1_2_0 = adj_q[6] * D[3] + adj_q[7] * D[12] + adj_q[8] * D[21];
          const s_t pullback_0_1_2_1 = adj_q[6] * D[4] + adj_q[7] * D[13] + adj_q[8] * D[22];
          const s_t pullback_0_1_2_2 = adj_q[6] * D[5] + adj_q[7] * D[14] + adj_q[8] * D[23];
          slab_tangent[p * 81 + 3] = pullback_weight * (pullback_0_1_0_0 * adj_q[0] + pullback_0_1_0_1 * adj_q[1] + pullback_0_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 4] = pullback_weight * (pullback_0_1_0_0 * adj_q[3] + pullback_0_1_0_1 * adj_q[4] + pullback_0_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 5] = pullback_weight * (pullback_0_1_0_0 * adj_q[6] + pullback_0_1_0_1 * adj_q[7] + pullback_0_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 12] = pullback_weight * (pullback_0_1_1_0 * adj_q[0] + pullback_0_1_1_1 * adj_q[1] + pullback_0_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 13] = pullback_weight * (pullback_0_1_1_0 * adj_q[3] + pullback_0_1_1_1 * adj_q[4] + pullback_0_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 14] = pullback_weight * (pullback_0_1_1_0 * adj_q[6] + pullback_0_1_1_1 * adj_q[7] + pullback_0_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 21] = pullback_weight * (pullback_0_1_2_0 * adj_q[0] + pullback_0_1_2_1 * adj_q[1] + pullback_0_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 22] = pullback_weight * (pullback_0_1_2_0 * adj_q[3] + pullback_0_1_2_1 * adj_q[4] + pullback_0_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 23] = pullback_weight * (pullback_0_1_2_0 * adj_q[6] + pullback_0_1_2_1 * adj_q[7] + pullback_0_1_2_2 * adj_q[8]);
          const s_t pullback_0_2_0_0 = adj_q[0] * D[6] + adj_q[1] * D[15] + adj_q[2] * D[24];
          const s_t pullback_0_2_0_1 = adj_q[0] * D[7] + adj_q[1] * D[16] + adj_q[2] * D[25];
          const s_t pullback_0_2_0_2 = adj_q[0] * D[8] + adj_q[1] * D[17] + adj_q[2] * D[26];
          const s_t pullback_0_2_1_0 = adj_q[3] * D[6] + adj_q[4] * D[15] + adj_q[5] * D[24];
          const s_t pullback_0_2_1_1 = adj_q[3] * D[7] + adj_q[4] * D[16] + adj_q[5] * D[25];
          const s_t pullback_0_2_1_2 = adj_q[3] * D[8] + adj_q[4] * D[17] + adj_q[5] * D[26];
          const s_t pullback_0_2_2_0 = adj_q[6] * D[6] + adj_q[7] * D[15] + adj_q[8] * D[24];
          const s_t pullback_0_2_2_1 = adj_q[6] * D[7] + adj_q[7] * D[16] + adj_q[8] * D[25];
          const s_t pullback_0_2_2_2 = adj_q[6] * D[8] + adj_q[7] * D[17] + adj_q[8] * D[26];
          slab_tangent[p * 81 + 6] = pullback_weight * (pullback_0_2_0_0 * adj_q[0] + pullback_0_2_0_1 * adj_q[1] + pullback_0_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 7] = pullback_weight * (pullback_0_2_0_0 * adj_q[3] + pullback_0_2_0_1 * adj_q[4] + pullback_0_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 8] = pullback_weight * (pullback_0_2_0_0 * adj_q[6] + pullback_0_2_0_1 * adj_q[7] + pullback_0_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 15] = pullback_weight * (pullback_0_2_1_0 * adj_q[0] + pullback_0_2_1_1 * adj_q[1] + pullback_0_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 16] = pullback_weight * (pullback_0_2_1_0 * adj_q[3] + pullback_0_2_1_1 * adj_q[4] + pullback_0_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 17] = pullback_weight * (pullback_0_2_1_0 * adj_q[6] + pullback_0_2_1_1 * adj_q[7] + pullback_0_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 24] = pullback_weight * (pullback_0_2_2_0 * adj_q[0] + pullback_0_2_2_1 * adj_q[1] + pullback_0_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 25] = pullback_weight * (pullback_0_2_2_0 * adj_q[3] + pullback_0_2_2_1 * adj_q[4] + pullback_0_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 26] = pullback_weight * (pullback_0_2_2_0 * adj_q[6] + pullback_0_2_2_1 * adj_q[7] + pullback_0_2_2_2 * adj_q[8]);
          const s_t pullback_1_0_0_0 = adj_q[0] * D[27] + adj_q[1] * D[36] + adj_q[2] * D[45];
          const s_t pullback_1_0_0_1 = adj_q[0] * D[28] + adj_q[1] * D[37] + adj_q[2] * D[46];
          const s_t pullback_1_0_0_2 = adj_q[0] * D[29] + adj_q[1] * D[38] + adj_q[2] * D[47];
          const s_t pullback_1_0_1_0 = adj_q[3] * D[27] + adj_q[4] * D[36] + adj_q[5] * D[45];
          const s_t pullback_1_0_1_1 = adj_q[3] * D[28] + adj_q[4] * D[37] + adj_q[5] * D[46];
          const s_t pullback_1_0_1_2 = adj_q[3] * D[29] + adj_q[4] * D[38] + adj_q[5] * D[47];
          const s_t pullback_1_0_2_0 = adj_q[6] * D[27] + adj_q[7] * D[36] + adj_q[8] * D[45];
          const s_t pullback_1_0_2_1 = adj_q[6] * D[28] + adj_q[7] * D[37] + adj_q[8] * D[46];
          const s_t pullback_1_0_2_2 = adj_q[6] * D[29] + adj_q[7] * D[38] + adj_q[8] * D[47];
          slab_tangent[p * 81 + 27] = pullback_weight * (pullback_1_0_0_0 * adj_q[0] + pullback_1_0_0_1 * adj_q[1] + pullback_1_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 28] = pullback_weight * (pullback_1_0_0_0 * adj_q[3] + pullback_1_0_0_1 * adj_q[4] + pullback_1_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 29] = pullback_weight * (pullback_1_0_0_0 * adj_q[6] + pullback_1_0_0_1 * adj_q[7] + pullback_1_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 36] = pullback_weight * (pullback_1_0_1_0 * adj_q[0] + pullback_1_0_1_1 * adj_q[1] + pullback_1_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 37] = pullback_weight * (pullback_1_0_1_0 * adj_q[3] + pullback_1_0_1_1 * adj_q[4] + pullback_1_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 38] = pullback_weight * (pullback_1_0_1_0 * adj_q[6] + pullback_1_0_1_1 * adj_q[7] + pullback_1_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 45] = pullback_weight * (pullback_1_0_2_0 * adj_q[0] + pullback_1_0_2_1 * adj_q[1] + pullback_1_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 46] = pullback_weight * (pullback_1_0_2_0 * adj_q[3] + pullback_1_0_2_1 * adj_q[4] + pullback_1_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 47] = pullback_weight * (pullback_1_0_2_0 * adj_q[6] + pullback_1_0_2_1 * adj_q[7] + pullback_1_0_2_2 * adj_q[8]);
          const s_t pullback_1_1_0_0 = adj_q[0] * D[30] + adj_q[1] * D[39] + adj_q[2] * D[48];
          const s_t pullback_1_1_0_1 = adj_q[0] * D[31] + adj_q[1] * D[40] + adj_q[2] * D[49];
          const s_t pullback_1_1_0_2 = adj_q[0] * D[32] + adj_q[1] * D[41] + adj_q[2] * D[50];
          const s_t pullback_1_1_1_0 = adj_q[3] * D[30] + adj_q[4] * D[39] + adj_q[5] * D[48];
          const s_t pullback_1_1_1_1 = adj_q[3] * D[31] + adj_q[4] * D[40] + adj_q[5] * D[49];
          const s_t pullback_1_1_1_2 = adj_q[3] * D[32] + adj_q[4] * D[41] + adj_q[5] * D[50];
          const s_t pullback_1_1_2_0 = adj_q[6] * D[30] + adj_q[7] * D[39] + adj_q[8] * D[48];
          const s_t pullback_1_1_2_1 = adj_q[6] * D[31] + adj_q[7] * D[40] + adj_q[8] * D[49];
          const s_t pullback_1_1_2_2 = adj_q[6] * D[32] + adj_q[7] * D[41] + adj_q[8] * D[50];
          slab_tangent[p * 81 + 30] = pullback_weight * (pullback_1_1_0_0 * adj_q[0] + pullback_1_1_0_1 * adj_q[1] + pullback_1_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 31] = pullback_weight * (pullback_1_1_0_0 * adj_q[3] + pullback_1_1_0_1 * adj_q[4] + pullback_1_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 32] = pullback_weight * (pullback_1_1_0_0 * adj_q[6] + pullback_1_1_0_1 * adj_q[7] + pullback_1_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 39] = pullback_weight * (pullback_1_1_1_0 * adj_q[0] + pullback_1_1_1_1 * adj_q[1] + pullback_1_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 40] = pullback_weight * (pullback_1_1_1_0 * adj_q[3] + pullback_1_1_1_1 * adj_q[4] + pullback_1_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 41] = pullback_weight * (pullback_1_1_1_0 * adj_q[6] + pullback_1_1_1_1 * adj_q[7] + pullback_1_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 48] = pullback_weight * (pullback_1_1_2_0 * adj_q[0] + pullback_1_1_2_1 * adj_q[1] + pullback_1_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 49] = pullback_weight * (pullback_1_1_2_0 * adj_q[3] + pullback_1_1_2_1 * adj_q[4] + pullback_1_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 50] = pullback_weight * (pullback_1_1_2_0 * adj_q[6] + pullback_1_1_2_1 * adj_q[7] + pullback_1_1_2_2 * adj_q[8]);
          const s_t pullback_1_2_0_0 = adj_q[0] * D[33] + adj_q[1] * D[42] + adj_q[2] * D[51];
          const s_t pullback_1_2_0_1 = adj_q[0] * D[34] + adj_q[1] * D[43] + adj_q[2] * D[52];
          const s_t pullback_1_2_0_2 = adj_q[0] * D[35] + adj_q[1] * D[44] + adj_q[2] * D[53];
          const s_t pullback_1_2_1_0 = adj_q[3] * D[33] + adj_q[4] * D[42] + adj_q[5] * D[51];
          const s_t pullback_1_2_1_1 = adj_q[3] * D[34] + adj_q[4] * D[43] + adj_q[5] * D[52];
          const s_t pullback_1_2_1_2 = adj_q[3] * D[35] + adj_q[4] * D[44] + adj_q[5] * D[53];
          const s_t pullback_1_2_2_0 = adj_q[6] * D[33] + adj_q[7] * D[42] + adj_q[8] * D[51];
          const s_t pullback_1_2_2_1 = adj_q[6] * D[34] + adj_q[7] * D[43] + adj_q[8] * D[52];
          const s_t pullback_1_2_2_2 = adj_q[6] * D[35] + adj_q[7] * D[44] + adj_q[8] * D[53];
          slab_tangent[p * 81 + 33] = pullback_weight * (pullback_1_2_0_0 * adj_q[0] + pullback_1_2_0_1 * adj_q[1] + pullback_1_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 34] = pullback_weight * (pullback_1_2_0_0 * adj_q[3] + pullback_1_2_0_1 * adj_q[4] + pullback_1_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 35] = pullback_weight * (pullback_1_2_0_0 * adj_q[6] + pullback_1_2_0_1 * adj_q[7] + pullback_1_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 42] = pullback_weight * (pullback_1_2_1_0 * adj_q[0] + pullback_1_2_1_1 * adj_q[1] + pullback_1_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 43] = pullback_weight * (pullback_1_2_1_0 * adj_q[3] + pullback_1_2_1_1 * adj_q[4] + pullback_1_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 44] = pullback_weight * (pullback_1_2_1_0 * adj_q[6] + pullback_1_2_1_1 * adj_q[7] + pullback_1_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 51] = pullback_weight * (pullback_1_2_2_0 * adj_q[0] + pullback_1_2_2_1 * adj_q[1] + pullback_1_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 52] = pullback_weight * (pullback_1_2_2_0 * adj_q[3] + pullback_1_2_2_1 * adj_q[4] + pullback_1_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 53] = pullback_weight * (pullback_1_2_2_0 * adj_q[6] + pullback_1_2_2_1 * adj_q[7] + pullback_1_2_2_2 * adj_q[8]);
          const s_t pullback_2_0_0_0 = adj_q[0] * D[54] + adj_q[1] * D[63] + adj_q[2] * D[72];
          const s_t pullback_2_0_0_1 = adj_q[0] * D[55] + adj_q[1] * D[64] + adj_q[2] * D[73];
          const s_t pullback_2_0_0_2 = adj_q[0] * D[56] + adj_q[1] * D[65] + adj_q[2] * D[74];
          const s_t pullback_2_0_1_0 = adj_q[3] * D[54] + adj_q[4] * D[63] + adj_q[5] * D[72];
          const s_t pullback_2_0_1_1 = adj_q[3] * D[55] + adj_q[4] * D[64] + adj_q[5] * D[73];
          const s_t pullback_2_0_1_2 = adj_q[3] * D[56] + adj_q[4] * D[65] + adj_q[5] * D[74];
          const s_t pullback_2_0_2_0 = adj_q[6] * D[54] + adj_q[7] * D[63] + adj_q[8] * D[72];
          const s_t pullback_2_0_2_1 = adj_q[6] * D[55] + adj_q[7] * D[64] + adj_q[8] * D[73];
          const s_t pullback_2_0_2_2 = adj_q[6] * D[56] + adj_q[7] * D[65] + adj_q[8] * D[74];
          slab_tangent[p * 81 + 54] = pullback_weight * (pullback_2_0_0_0 * adj_q[0] + pullback_2_0_0_1 * adj_q[1] + pullback_2_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 55] = pullback_weight * (pullback_2_0_0_0 * adj_q[3] + pullback_2_0_0_1 * adj_q[4] + pullback_2_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 56] = pullback_weight * (pullback_2_0_0_0 * adj_q[6] + pullback_2_0_0_1 * adj_q[7] + pullback_2_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 63] = pullback_weight * (pullback_2_0_1_0 * adj_q[0] + pullback_2_0_1_1 * adj_q[1] + pullback_2_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 64] = pullback_weight * (pullback_2_0_1_0 * adj_q[3] + pullback_2_0_1_1 * adj_q[4] + pullback_2_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 65] = pullback_weight * (pullback_2_0_1_0 * adj_q[6] + pullback_2_0_1_1 * adj_q[7] + pullback_2_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 72] = pullback_weight * (pullback_2_0_2_0 * adj_q[0] + pullback_2_0_2_1 * adj_q[1] + pullback_2_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 73] = pullback_weight * (pullback_2_0_2_0 * adj_q[3] + pullback_2_0_2_1 * adj_q[4] + pullback_2_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 74] = pullback_weight * (pullback_2_0_2_0 * adj_q[6] + pullback_2_0_2_1 * adj_q[7] + pullback_2_0_2_2 * adj_q[8]);
          const s_t pullback_2_1_0_0 = adj_q[0] * D[57] + adj_q[1] * D[66] + adj_q[2] * D[75];
          const s_t pullback_2_1_0_1 = adj_q[0] * D[58] + adj_q[1] * D[67] + adj_q[2] * D[76];
          const s_t pullback_2_1_0_2 = adj_q[0] * D[59] + adj_q[1] * D[68] + adj_q[2] * D[77];
          const s_t pullback_2_1_1_0 = adj_q[3] * D[57] + adj_q[4] * D[66] + adj_q[5] * D[75];
          const s_t pullback_2_1_1_1 = adj_q[3] * D[58] + adj_q[4] * D[67] + adj_q[5] * D[76];
          const s_t pullback_2_1_1_2 = adj_q[3] * D[59] + adj_q[4] * D[68] + adj_q[5] * D[77];
          const s_t pullback_2_1_2_0 = adj_q[6] * D[57] + adj_q[7] * D[66] + adj_q[8] * D[75];
          const s_t pullback_2_1_2_1 = adj_q[6] * D[58] + adj_q[7] * D[67] + adj_q[8] * D[76];
          const s_t pullback_2_1_2_2 = adj_q[6] * D[59] + adj_q[7] * D[68] + adj_q[8] * D[77];
          slab_tangent[p * 81 + 57] = pullback_weight * (pullback_2_1_0_0 * adj_q[0] + pullback_2_1_0_1 * adj_q[1] + pullback_2_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 58] = pullback_weight * (pullback_2_1_0_0 * adj_q[3] + pullback_2_1_0_1 * adj_q[4] + pullback_2_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 59] = pullback_weight * (pullback_2_1_0_0 * adj_q[6] + pullback_2_1_0_1 * adj_q[7] + pullback_2_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 66] = pullback_weight * (pullback_2_1_1_0 * adj_q[0] + pullback_2_1_1_1 * adj_q[1] + pullback_2_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 67] = pullback_weight * (pullback_2_1_1_0 * adj_q[3] + pullback_2_1_1_1 * adj_q[4] + pullback_2_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 68] = pullback_weight * (pullback_2_1_1_0 * adj_q[6] + pullback_2_1_1_1 * adj_q[7] + pullback_2_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 75] = pullback_weight * (pullback_2_1_2_0 * adj_q[0] + pullback_2_1_2_1 * adj_q[1] + pullback_2_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 76] = pullback_weight * (pullback_2_1_2_0 * adj_q[3] + pullback_2_1_2_1 * adj_q[4] + pullback_2_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 77] = pullback_weight * (pullback_2_1_2_0 * adj_q[6] + pullback_2_1_2_1 * adj_q[7] + pullback_2_1_2_2 * adj_q[8]);
          const s_t pullback_2_2_0_0 = adj_q[0] * D[60] + adj_q[1] * D[69] + adj_q[2] * D[78];
          const s_t pullback_2_2_0_1 = adj_q[0] * D[61] + adj_q[1] * D[70] + adj_q[2] * D[79];
          const s_t pullback_2_2_0_2 = adj_q[0] * D[62] + adj_q[1] * D[71] + adj_q[2] * D[80];
          const s_t pullback_2_2_1_0 = adj_q[3] * D[60] + adj_q[4] * D[69] + adj_q[5] * D[78];
          const s_t pullback_2_2_1_1 = adj_q[3] * D[61] + adj_q[4] * D[70] + adj_q[5] * D[79];
          const s_t pullback_2_2_1_2 = adj_q[3] * D[62] + adj_q[4] * D[71] + adj_q[5] * D[80];
          const s_t pullback_2_2_2_0 = adj_q[6] * D[60] + adj_q[7] * D[69] + adj_q[8] * D[78];
          const s_t pullback_2_2_2_1 = adj_q[6] * D[61] + adj_q[7] * D[70] + adj_q[8] * D[79];
          const s_t pullback_2_2_2_2 = adj_q[6] * D[62] + adj_q[7] * D[71] + adj_q[8] * D[80];
          slab_tangent[p * 81 + 60] = pullback_weight * (pullback_2_2_0_0 * adj_q[0] + pullback_2_2_0_1 * adj_q[1] + pullback_2_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 61] = pullback_weight * (pullback_2_2_0_0 * adj_q[3] + pullback_2_2_0_1 * adj_q[4] + pullback_2_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 62] = pullback_weight * (pullback_2_2_0_0 * adj_q[6] + pullback_2_2_0_1 * adj_q[7] + pullback_2_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 69] = pullback_weight * (pullback_2_2_1_0 * adj_q[0] + pullback_2_2_1_1 * adj_q[1] + pullback_2_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 70] = pullback_weight * (pullback_2_2_1_0 * adj_q[3] + pullback_2_2_1_1 * adj_q[4] + pullback_2_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 71] = pullback_weight * (pullback_2_2_1_0 * adj_q[6] + pullback_2_2_1_1 * adj_q[7] + pullback_2_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 78] = pullback_weight * (pullback_2_2_2_0 * adj_q[0] + pullback_2_2_2_1 * adj_q[1] + pullback_2_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 79] = pullback_weight * (pullback_2_2_2_0 * adj_q[3] + pullback_2_2_2_1 * adj_q[4] + pullback_2_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 80] = pullback_weight * (pullback_2_2_2_0 * adj_q[6] + pullback_2_2_2_1 * adj_q[7] + pullback_2_2_2_2 * adj_q[8]);
        }
      } else {
        for (int p = 0; p < NP; ++p) {
          s_t D[81], adj_q[ND * ND], weight;
          point_tangent(p + NP * q_last, D, adj_q, weight);
          const s_t pullback_weight = weight;
          const s_t pullback_0_0_0_0 = adj_q[0] * D[0] + adj_q[1] * D[9] + adj_q[2] * D[18];
          const s_t pullback_0_0_0_1 = adj_q[0] * D[1] + adj_q[1] * D[10] + adj_q[2] * D[19];
          const s_t pullback_0_0_0_2 = adj_q[0] * D[2] + adj_q[1] * D[11] + adj_q[2] * D[20];
          const s_t pullback_0_0_1_0 = adj_q[3] * D[0] + adj_q[4] * D[9] + adj_q[5] * D[18];
          const s_t pullback_0_0_1_1 = adj_q[3] * D[1] + adj_q[4] * D[10] + adj_q[5] * D[19];
          const s_t pullback_0_0_1_2 = adj_q[3] * D[2] + adj_q[4] * D[11] + adj_q[5] * D[20];
          const s_t pullback_0_0_2_0 = adj_q[6] * D[0] + adj_q[7] * D[9] + adj_q[8] * D[18];
          const s_t pullback_0_0_2_1 = adj_q[6] * D[1] + adj_q[7] * D[10] + adj_q[8] * D[19];
          const s_t pullback_0_0_2_2 = adj_q[6] * D[2] + adj_q[7] * D[11] + adj_q[8] * D[20];
          slab_tangent[p * 81 + 0] = pullback_weight * (pullback_0_0_0_0 * adj_q[0] + pullback_0_0_0_1 * adj_q[1] + pullback_0_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 1] = pullback_weight * (pullback_0_0_0_0 * adj_q[3] + pullback_0_0_0_1 * adj_q[4] + pullback_0_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 2] = pullback_weight * (pullback_0_0_0_0 * adj_q[6] + pullback_0_0_0_1 * adj_q[7] + pullback_0_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 9] = pullback_weight * (pullback_0_0_1_0 * adj_q[0] + pullback_0_0_1_1 * adj_q[1] + pullback_0_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 10] = pullback_weight * (pullback_0_0_1_0 * adj_q[3] + pullback_0_0_1_1 * adj_q[4] + pullback_0_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 11] = pullback_weight * (pullback_0_0_1_0 * adj_q[6] + pullback_0_0_1_1 * adj_q[7] + pullback_0_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 18] = pullback_weight * (pullback_0_0_2_0 * adj_q[0] + pullback_0_0_2_1 * adj_q[1] + pullback_0_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 19] = pullback_weight * (pullback_0_0_2_0 * adj_q[3] + pullback_0_0_2_1 * adj_q[4] + pullback_0_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 20] = pullback_weight * (pullback_0_0_2_0 * adj_q[6] + pullback_0_0_2_1 * adj_q[7] + pullback_0_0_2_2 * adj_q[8]);
          const s_t pullback_0_1_0_0 = adj_q[0] * D[3] + adj_q[1] * D[12] + adj_q[2] * D[21];
          const s_t pullback_0_1_0_1 = adj_q[0] * D[4] + adj_q[1] * D[13] + adj_q[2] * D[22];
          const s_t pullback_0_1_0_2 = adj_q[0] * D[5] + adj_q[1] * D[14] + adj_q[2] * D[23];
          const s_t pullback_0_1_1_0 = adj_q[3] * D[3] + adj_q[4] * D[12] + adj_q[5] * D[21];
          const s_t pullback_0_1_1_1 = adj_q[3] * D[4] + adj_q[4] * D[13] + adj_q[5] * D[22];
          const s_t pullback_0_1_1_2 = adj_q[3] * D[5] + adj_q[4] * D[14] + adj_q[5] * D[23];
          const s_t pullback_0_1_2_0 = adj_q[6] * D[3] + adj_q[7] * D[12] + adj_q[8] * D[21];
          const s_t pullback_0_1_2_1 = adj_q[6] * D[4] + adj_q[7] * D[13] + adj_q[8] * D[22];
          const s_t pullback_0_1_2_2 = adj_q[6] * D[5] + adj_q[7] * D[14] + adj_q[8] * D[23];
          slab_tangent[p * 81 + 3] = pullback_weight * (pullback_0_1_0_0 * adj_q[0] + pullback_0_1_0_1 * adj_q[1] + pullback_0_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 4] = pullback_weight * (pullback_0_1_0_0 * adj_q[3] + pullback_0_1_0_1 * adj_q[4] + pullback_0_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 5] = pullback_weight * (pullback_0_1_0_0 * adj_q[6] + pullback_0_1_0_1 * adj_q[7] + pullback_0_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 12] = pullback_weight * (pullback_0_1_1_0 * adj_q[0] + pullback_0_1_1_1 * adj_q[1] + pullback_0_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 13] = pullback_weight * (pullback_0_1_1_0 * adj_q[3] + pullback_0_1_1_1 * adj_q[4] + pullback_0_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 14] = pullback_weight * (pullback_0_1_1_0 * adj_q[6] + pullback_0_1_1_1 * adj_q[7] + pullback_0_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 21] = pullback_weight * (pullback_0_1_2_0 * adj_q[0] + pullback_0_1_2_1 * adj_q[1] + pullback_0_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 22] = pullback_weight * (pullback_0_1_2_0 * adj_q[3] + pullback_0_1_2_1 * adj_q[4] + pullback_0_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 23] = pullback_weight * (pullback_0_1_2_0 * adj_q[6] + pullback_0_1_2_1 * adj_q[7] + pullback_0_1_2_2 * adj_q[8]);
          const s_t pullback_0_2_0_0 = adj_q[0] * D[6] + adj_q[1] * D[15] + adj_q[2] * D[24];
          const s_t pullback_0_2_0_1 = adj_q[0] * D[7] + adj_q[1] * D[16] + adj_q[2] * D[25];
          const s_t pullback_0_2_0_2 = adj_q[0] * D[8] + adj_q[1] * D[17] + adj_q[2] * D[26];
          const s_t pullback_0_2_1_0 = adj_q[3] * D[6] + adj_q[4] * D[15] + adj_q[5] * D[24];
          const s_t pullback_0_2_1_1 = adj_q[3] * D[7] + adj_q[4] * D[16] + adj_q[5] * D[25];
          const s_t pullback_0_2_1_2 = adj_q[3] * D[8] + adj_q[4] * D[17] + adj_q[5] * D[26];
          const s_t pullback_0_2_2_0 = adj_q[6] * D[6] + adj_q[7] * D[15] + adj_q[8] * D[24];
          const s_t pullback_0_2_2_1 = adj_q[6] * D[7] + adj_q[7] * D[16] + adj_q[8] * D[25];
          const s_t pullback_0_2_2_2 = adj_q[6] * D[8] + adj_q[7] * D[17] + adj_q[8] * D[26];
          slab_tangent[p * 81 + 6] = pullback_weight * (pullback_0_2_0_0 * adj_q[0] + pullback_0_2_0_1 * adj_q[1] + pullback_0_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 7] = pullback_weight * (pullback_0_2_0_0 * adj_q[3] + pullback_0_2_0_1 * adj_q[4] + pullback_0_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 8] = pullback_weight * (pullback_0_2_0_0 * adj_q[6] + pullback_0_2_0_1 * adj_q[7] + pullback_0_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 15] = pullback_weight * (pullback_0_2_1_0 * adj_q[0] + pullback_0_2_1_1 * adj_q[1] + pullback_0_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 16] = pullback_weight * (pullback_0_2_1_0 * adj_q[3] + pullback_0_2_1_1 * adj_q[4] + pullback_0_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 17] = pullback_weight * (pullback_0_2_1_0 * adj_q[6] + pullback_0_2_1_1 * adj_q[7] + pullback_0_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 24] = pullback_weight * (pullback_0_2_2_0 * adj_q[0] + pullback_0_2_2_1 * adj_q[1] + pullback_0_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 25] = pullback_weight * (pullback_0_2_2_0 * adj_q[3] + pullback_0_2_2_1 * adj_q[4] + pullback_0_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 26] = pullback_weight * (pullback_0_2_2_0 * adj_q[6] + pullback_0_2_2_1 * adj_q[7] + pullback_0_2_2_2 * adj_q[8]);
          const s_t pullback_1_0_0_0 = adj_q[0] * D[27] + adj_q[1] * D[36] + adj_q[2] * D[45];
          const s_t pullback_1_0_0_1 = adj_q[0] * D[28] + adj_q[1] * D[37] + adj_q[2] * D[46];
          const s_t pullback_1_0_0_2 = adj_q[0] * D[29] + adj_q[1] * D[38] + adj_q[2] * D[47];
          const s_t pullback_1_0_1_0 = adj_q[3] * D[27] + adj_q[4] * D[36] + adj_q[5] * D[45];
          const s_t pullback_1_0_1_1 = adj_q[3] * D[28] + adj_q[4] * D[37] + adj_q[5] * D[46];
          const s_t pullback_1_0_1_2 = adj_q[3] * D[29] + adj_q[4] * D[38] + adj_q[5] * D[47];
          const s_t pullback_1_0_2_0 = adj_q[6] * D[27] + adj_q[7] * D[36] + adj_q[8] * D[45];
          const s_t pullback_1_0_2_1 = adj_q[6] * D[28] + adj_q[7] * D[37] + adj_q[8] * D[46];
          const s_t pullback_1_0_2_2 = adj_q[6] * D[29] + adj_q[7] * D[38] + adj_q[8] * D[47];
          slab_tangent[p * 81 + 27] = pullback_weight * (pullback_1_0_0_0 * adj_q[0] + pullback_1_0_0_1 * adj_q[1] + pullback_1_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 28] = pullback_weight * (pullback_1_0_0_0 * adj_q[3] + pullback_1_0_0_1 * adj_q[4] + pullback_1_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 29] = pullback_weight * (pullback_1_0_0_0 * adj_q[6] + pullback_1_0_0_1 * adj_q[7] + pullback_1_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 36] = pullback_weight * (pullback_1_0_1_0 * adj_q[0] + pullback_1_0_1_1 * adj_q[1] + pullback_1_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 37] = pullback_weight * (pullback_1_0_1_0 * adj_q[3] + pullback_1_0_1_1 * adj_q[4] + pullback_1_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 38] = pullback_weight * (pullback_1_0_1_0 * adj_q[6] + pullback_1_0_1_1 * adj_q[7] + pullback_1_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 45] = pullback_weight * (pullback_1_0_2_0 * adj_q[0] + pullback_1_0_2_1 * adj_q[1] + pullback_1_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 46] = pullback_weight * (pullback_1_0_2_0 * adj_q[3] + pullback_1_0_2_1 * adj_q[4] + pullback_1_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 47] = pullback_weight * (pullback_1_0_2_0 * adj_q[6] + pullback_1_0_2_1 * adj_q[7] + pullback_1_0_2_2 * adj_q[8]);
          const s_t pullback_1_1_0_0 = adj_q[0] * D[30] + adj_q[1] * D[39] + adj_q[2] * D[48];
          const s_t pullback_1_1_0_1 = adj_q[0] * D[31] + adj_q[1] * D[40] + adj_q[2] * D[49];
          const s_t pullback_1_1_0_2 = adj_q[0] * D[32] + adj_q[1] * D[41] + adj_q[2] * D[50];
          const s_t pullback_1_1_1_0 = adj_q[3] * D[30] + adj_q[4] * D[39] + adj_q[5] * D[48];
          const s_t pullback_1_1_1_1 = adj_q[3] * D[31] + adj_q[4] * D[40] + adj_q[5] * D[49];
          const s_t pullback_1_1_1_2 = adj_q[3] * D[32] + adj_q[4] * D[41] + adj_q[5] * D[50];
          const s_t pullback_1_1_2_0 = adj_q[6] * D[30] + adj_q[7] * D[39] + adj_q[8] * D[48];
          const s_t pullback_1_1_2_1 = adj_q[6] * D[31] + adj_q[7] * D[40] + adj_q[8] * D[49];
          const s_t pullback_1_1_2_2 = adj_q[6] * D[32] + adj_q[7] * D[41] + adj_q[8] * D[50];
          slab_tangent[p * 81 + 30] = pullback_weight * (pullback_1_1_0_0 * adj_q[0] + pullback_1_1_0_1 * adj_q[1] + pullback_1_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 31] = pullback_weight * (pullback_1_1_0_0 * adj_q[3] + pullback_1_1_0_1 * adj_q[4] + pullback_1_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 32] = pullback_weight * (pullback_1_1_0_0 * adj_q[6] + pullback_1_1_0_1 * adj_q[7] + pullback_1_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 39] = pullback_weight * (pullback_1_1_1_0 * adj_q[0] + pullback_1_1_1_1 * adj_q[1] + pullback_1_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 40] = pullback_weight * (pullback_1_1_1_0 * adj_q[3] + pullback_1_1_1_1 * adj_q[4] + pullback_1_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 41] = pullback_weight * (pullback_1_1_1_0 * adj_q[6] + pullback_1_1_1_1 * adj_q[7] + pullback_1_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 48] = pullback_weight * (pullback_1_1_2_0 * adj_q[0] + pullback_1_1_2_1 * adj_q[1] + pullback_1_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 49] = pullback_weight * (pullback_1_1_2_0 * adj_q[3] + pullback_1_1_2_1 * adj_q[4] + pullback_1_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 50] = pullback_weight * (pullback_1_1_2_0 * adj_q[6] + pullback_1_1_2_1 * adj_q[7] + pullback_1_1_2_2 * adj_q[8]);
          const s_t pullback_1_2_0_0 = adj_q[0] * D[33] + adj_q[1] * D[42] + adj_q[2] * D[51];
          const s_t pullback_1_2_0_1 = adj_q[0] * D[34] + adj_q[1] * D[43] + adj_q[2] * D[52];
          const s_t pullback_1_2_0_2 = adj_q[0] * D[35] + adj_q[1] * D[44] + adj_q[2] * D[53];
          const s_t pullback_1_2_1_0 = adj_q[3] * D[33] + adj_q[4] * D[42] + adj_q[5] * D[51];
          const s_t pullback_1_2_1_1 = adj_q[3] * D[34] + adj_q[4] * D[43] + adj_q[5] * D[52];
          const s_t pullback_1_2_1_2 = adj_q[3] * D[35] + adj_q[4] * D[44] + adj_q[5] * D[53];
          const s_t pullback_1_2_2_0 = adj_q[6] * D[33] + adj_q[7] * D[42] + adj_q[8] * D[51];
          const s_t pullback_1_2_2_1 = adj_q[6] * D[34] + adj_q[7] * D[43] + adj_q[8] * D[52];
          const s_t pullback_1_2_2_2 = adj_q[6] * D[35] + adj_q[7] * D[44] + adj_q[8] * D[53];
          slab_tangent[p * 81 + 33] = pullback_weight * (pullback_1_2_0_0 * adj_q[0] + pullback_1_2_0_1 * adj_q[1] + pullback_1_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 34] = pullback_weight * (pullback_1_2_0_0 * adj_q[3] + pullback_1_2_0_1 * adj_q[4] + pullback_1_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 35] = pullback_weight * (pullback_1_2_0_0 * adj_q[6] + pullback_1_2_0_1 * adj_q[7] + pullback_1_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 42] = pullback_weight * (pullback_1_2_1_0 * adj_q[0] + pullback_1_2_1_1 * adj_q[1] + pullback_1_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 43] = pullback_weight * (pullback_1_2_1_0 * adj_q[3] + pullback_1_2_1_1 * adj_q[4] + pullback_1_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 44] = pullback_weight * (pullback_1_2_1_0 * adj_q[6] + pullback_1_2_1_1 * adj_q[7] + pullback_1_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 51] = pullback_weight * (pullback_1_2_2_0 * adj_q[0] + pullback_1_2_2_1 * adj_q[1] + pullback_1_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 52] = pullback_weight * (pullback_1_2_2_0 * adj_q[3] + pullback_1_2_2_1 * adj_q[4] + pullback_1_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 53] = pullback_weight * (pullback_1_2_2_0 * adj_q[6] + pullback_1_2_2_1 * adj_q[7] + pullback_1_2_2_2 * adj_q[8]);
          const s_t pullback_2_0_0_0 = adj_q[0] * D[54] + adj_q[1] * D[63] + adj_q[2] * D[72];
          const s_t pullback_2_0_0_1 = adj_q[0] * D[55] + adj_q[1] * D[64] + adj_q[2] * D[73];
          const s_t pullback_2_0_0_2 = adj_q[0] * D[56] + adj_q[1] * D[65] + adj_q[2] * D[74];
          const s_t pullback_2_0_1_0 = adj_q[3] * D[54] + adj_q[4] * D[63] + adj_q[5] * D[72];
          const s_t pullback_2_0_1_1 = adj_q[3] * D[55] + adj_q[4] * D[64] + adj_q[5] * D[73];
          const s_t pullback_2_0_1_2 = adj_q[3] * D[56] + adj_q[4] * D[65] + adj_q[5] * D[74];
          const s_t pullback_2_0_2_0 = adj_q[6] * D[54] + adj_q[7] * D[63] + adj_q[8] * D[72];
          const s_t pullback_2_0_2_1 = adj_q[6] * D[55] + adj_q[7] * D[64] + adj_q[8] * D[73];
          const s_t pullback_2_0_2_2 = adj_q[6] * D[56] + adj_q[7] * D[65] + adj_q[8] * D[74];
          slab_tangent[p * 81 + 54] = pullback_weight * (pullback_2_0_0_0 * adj_q[0] + pullback_2_0_0_1 * adj_q[1] + pullback_2_0_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 55] = pullback_weight * (pullback_2_0_0_0 * adj_q[3] + pullback_2_0_0_1 * adj_q[4] + pullback_2_0_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 56] = pullback_weight * (pullback_2_0_0_0 * adj_q[6] + pullback_2_0_0_1 * adj_q[7] + pullback_2_0_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 63] = pullback_weight * (pullback_2_0_1_0 * adj_q[0] + pullback_2_0_1_1 * adj_q[1] + pullback_2_0_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 64] = pullback_weight * (pullback_2_0_1_0 * adj_q[3] + pullback_2_0_1_1 * adj_q[4] + pullback_2_0_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 65] = pullback_weight * (pullback_2_0_1_0 * adj_q[6] + pullback_2_0_1_1 * adj_q[7] + pullback_2_0_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 72] = pullback_weight * (pullback_2_0_2_0 * adj_q[0] + pullback_2_0_2_1 * adj_q[1] + pullback_2_0_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 73] = pullback_weight * (pullback_2_0_2_0 * adj_q[3] + pullback_2_0_2_1 * adj_q[4] + pullback_2_0_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 74] = pullback_weight * (pullback_2_0_2_0 * adj_q[6] + pullback_2_0_2_1 * adj_q[7] + pullback_2_0_2_2 * adj_q[8]);
          const s_t pullback_2_1_0_0 = adj_q[0] * D[57] + adj_q[1] * D[66] + adj_q[2] * D[75];
          const s_t pullback_2_1_0_1 = adj_q[0] * D[58] + adj_q[1] * D[67] + adj_q[2] * D[76];
          const s_t pullback_2_1_0_2 = adj_q[0] * D[59] + adj_q[1] * D[68] + adj_q[2] * D[77];
          const s_t pullback_2_1_1_0 = adj_q[3] * D[57] + adj_q[4] * D[66] + adj_q[5] * D[75];
          const s_t pullback_2_1_1_1 = adj_q[3] * D[58] + adj_q[4] * D[67] + adj_q[5] * D[76];
          const s_t pullback_2_1_1_2 = adj_q[3] * D[59] + adj_q[4] * D[68] + adj_q[5] * D[77];
          const s_t pullback_2_1_2_0 = adj_q[6] * D[57] + adj_q[7] * D[66] + adj_q[8] * D[75];
          const s_t pullback_2_1_2_1 = adj_q[6] * D[58] + adj_q[7] * D[67] + adj_q[8] * D[76];
          const s_t pullback_2_1_2_2 = adj_q[6] * D[59] + adj_q[7] * D[68] + adj_q[8] * D[77];
          slab_tangent[p * 81 + 57] = pullback_weight * (pullback_2_1_0_0 * adj_q[0] + pullback_2_1_0_1 * adj_q[1] + pullback_2_1_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 58] = pullback_weight * (pullback_2_1_0_0 * adj_q[3] + pullback_2_1_0_1 * adj_q[4] + pullback_2_1_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 59] = pullback_weight * (pullback_2_1_0_0 * adj_q[6] + pullback_2_1_0_1 * adj_q[7] + pullback_2_1_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 66] = pullback_weight * (pullback_2_1_1_0 * adj_q[0] + pullback_2_1_1_1 * adj_q[1] + pullback_2_1_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 67] = pullback_weight * (pullback_2_1_1_0 * adj_q[3] + pullback_2_1_1_1 * adj_q[4] + pullback_2_1_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 68] = pullback_weight * (pullback_2_1_1_0 * adj_q[6] + pullback_2_1_1_1 * adj_q[7] + pullback_2_1_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 75] = pullback_weight * (pullback_2_1_2_0 * adj_q[0] + pullback_2_1_2_1 * adj_q[1] + pullback_2_1_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 76] = pullback_weight * (pullback_2_1_2_0 * adj_q[3] + pullback_2_1_2_1 * adj_q[4] + pullback_2_1_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 77] = pullback_weight * (pullback_2_1_2_0 * adj_q[6] + pullback_2_1_2_1 * adj_q[7] + pullback_2_1_2_2 * adj_q[8]);
          const s_t pullback_2_2_0_0 = adj_q[0] * D[60] + adj_q[1] * D[69] + adj_q[2] * D[78];
          const s_t pullback_2_2_0_1 = adj_q[0] * D[61] + adj_q[1] * D[70] + adj_q[2] * D[79];
          const s_t pullback_2_2_0_2 = adj_q[0] * D[62] + adj_q[1] * D[71] + adj_q[2] * D[80];
          const s_t pullback_2_2_1_0 = adj_q[3] * D[60] + adj_q[4] * D[69] + adj_q[5] * D[78];
          const s_t pullback_2_2_1_1 = adj_q[3] * D[61] + adj_q[4] * D[70] + adj_q[5] * D[79];
          const s_t pullback_2_2_1_2 = adj_q[3] * D[62] + adj_q[4] * D[71] + adj_q[5] * D[80];
          const s_t pullback_2_2_2_0 = adj_q[6] * D[60] + adj_q[7] * D[69] + adj_q[8] * D[78];
          const s_t pullback_2_2_2_1 = adj_q[6] * D[61] + adj_q[7] * D[70] + adj_q[8] * D[79];
          const s_t pullback_2_2_2_2 = adj_q[6] * D[62] + adj_q[7] * D[71] + adj_q[8] * D[80];
          slab_tangent[p * 81 + 60] = pullback_weight * (pullback_2_2_0_0 * adj_q[0] + pullback_2_2_0_1 * adj_q[1] + pullback_2_2_0_2 * adj_q[2]);
          slab_tangent[p * 81 + 61] = pullback_weight * (pullback_2_2_0_0 * adj_q[3] + pullback_2_2_0_1 * adj_q[4] + pullback_2_2_0_2 * adj_q[5]);
          slab_tangent[p * 81 + 62] = pullback_weight * (pullback_2_2_0_0 * adj_q[6] + pullback_2_2_0_1 * adj_q[7] + pullback_2_2_0_2 * adj_q[8]);
          slab_tangent[p * 81 + 69] = pullback_weight * (pullback_2_2_1_0 * adj_q[0] + pullback_2_2_1_1 * adj_q[1] + pullback_2_2_1_2 * adj_q[2]);
          slab_tangent[p * 81 + 70] = pullback_weight * (pullback_2_2_1_0 * adj_q[3] + pullback_2_2_1_1 * adj_q[4] + pullback_2_2_1_2 * adj_q[5]);
          slab_tangent[p * 81 + 71] = pullback_weight * (pullback_2_2_1_0 * adj_q[6] + pullback_2_2_1_1 * adj_q[7] + pullback_2_2_1_2 * adj_q[8]);
          slab_tangent[p * 81 + 78] = pullback_weight * (pullback_2_2_2_0 * adj_q[0] + pullback_2_2_2_1 * adj_q[1] + pullback_2_2_2_2 * adj_q[2]);
          slab_tangent[p * 81 + 79] = pullback_weight * (pullback_2_2_2_0 * adj_q[3] + pullback_2_2_2_1 * adj_q[4] + pullback_2_2_2_2 * adj_q[5]);
          slab_tangent[p * 81 + 80] = pullback_weight * (pullback_2_2_2_0 * adj_q[6] + pullback_2_2_2_1 * adj_q[7] + pullback_2_2_2_2 * adj_q[8]);
        }
      }
      for (int trial_component = 0; trial_component < NC; ++trial_component) {
        for (int trial_shape = 0; trial_shape < NS; ++trial_shape) {
          const int trial_sx = trial_shape % NS1;
          const int trial_sy = (trial_shape / NS1) % NS1;
          const int trial_sz = trial_shape / (NS1 * NS1);
          const s_t b_last = shape_1d[q_last * NS1 + trial_sz], g_last = grad_1d[q_last * NS1 + trial_sz];
          for (int p = 0; p < NP; ++p) {
            const int qx = p % NQ1, qy = p / NQ1;
            const s_t bx = shape_1d[qx * NS1 + trial_sx], gx = grad_1d[qx * NS1 + trial_sx];
            const s_t by = shape_1d[qy * NS1 + trial_sy], gy = grad_1d[qy * NS1 + trial_sy];
            const s_t r0 = gx * by * b_last, r1 = bx * gy * b_last, r2 = bx * by * g_last;
            const s_t *const RSTR tangent_p = &slab_tangent[p * 81 + trial_component * ND];
            for (int row = 0; row < NC * ND; ++row) {
              flux[row * NP + p] = tangent_p[row * NC * ND + 0] * r0 + tangent_p[row * NC * ND + 1] * r1 + tangent_p[row * NC * ND + 2] * r2;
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
static SFEM_INLINE void continued_mooney_rivlin_prony_d3_tensor_product_hessian_diag_block(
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
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 3;
  static constexpr int NP = 6;
  s_t gu_ref_q[NC * NQ * ND][VS];
  for (int c = 0; c < NC; ++c) {
    tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, c, reinterpret_cast<s_t *>(gu_ref_q + c * NQ * ND));
  }
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    const int gu_at0 = ND * (0 * NQ + q) + 0;
    const int gu_at1 = ND * (0 * NQ + q) + 1;
    const int gu_at2 = ND * (0 * NQ + q) + 2;
    const int gu_at3 = ND * (1 * NQ + q) + 0;
    const int gu_at4 = ND * (1 * NQ + q) + 1;
    const int gu_at5 = ND * (1 * NQ + q) + 2;
    const int gu_at6 = ND * (2 * NQ + q) + 0;
    const int gu_at7 = ND * (2 * NQ + q) + 1;
    const int gu_at8 = ND * (2 * NQ + q) + 2;
    s_t (*const RSTR to)[VS] = &pulled_back[q * NO * NP];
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
      const s_t idet = s_t(1) / det_lane0;
      const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane], iso_history_q[3 * NQ * qp_stride + lane], iso_history_q[4 * NQ * qp_stride + lane], iso_history_q[5 * NQ * qp_stride + lane]};
      const s_t gu_ref0 = gu_ref_q[gu_at0][lane];
      const s_t gu_ref1 = gu_ref_q[gu_at1][lane];
      const s_t gu_ref2 = gu_ref_q[gu_at2][lane];
      const s_t gu_ref3 = gu_ref_q[gu_at3][lane];
      const s_t gu_ref4 = gu_ref_q[gu_at4][lane];
      const s_t gu_ref5 = gu_ref_q[gu_at5][lane];
      const s_t gu_ref6 = gu_ref_q[gu_at6][lane];
      const s_t gu_ref7 = gu_ref_q[gu_at7][lane];
      const s_t gu_ref8 = gu_ref_q[gu_at8][lane];
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      const s_t tangent_tmp0 = gu5*gu7;
      const s_t tangent_tmp1 = gu4 + s_t(1);
      const s_t tangent_tmp2 = gu8 + s_t(1);
      const s_t tangent_tmp3 = -tangent_tmp0 + tangent_tmp1*tangent_tmp2;
      const s_t tangent_tmp4 = ((s_t(1) / s_t(2)))*K;
      const s_t tangent_tmp5 = tangent_tmp4*(-s_t(2)*tangent_tmp0 + s_t(2)*tangent_tmp1*tangent_tmp2);
      const s_t tangent_tmp6 = gu3*tangent_tmp2;
      const s_t tangent_tmp7 = gu6*tangent_tmp1;
      const s_t tangent_tmp8 = gu0 + s_t(1);
      const s_t tangent_tmp9 = gu1*gu5*gu6 - gu1*tangent_tmp6 + gu2*gu3*gu7 - gu2*tangent_tmp7 - tangent_tmp0*tangent_tmp8 + tangent_tmp1*tangent_tmp2*tangent_tmp8;
      const s_t tangent_tmp10 = s_t(2)*sfem_continued_power<s_t>(tangent_tmp9, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp11 = sfem_continued_power_d1<s_t>(tangent_tmp9, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp12 = tangent_tmp11*tangent_tmp3;
      const s_t tangent_tmp13 = pow_2(tangent_tmp3);
      const s_t tangent_tmp14 = pow_2(gu1);
      const s_t tangent_tmp15 = pow_2(gu7);
      const s_t tangent_tmp16 = pow_2(tangent_tmp1);
      const s_t tangent_tmp17 = tangent_tmp14 + tangent_tmp15 + tangent_tmp16;
      const s_t tangent_tmp18 = pow_2(gu2);
      const s_t tangent_tmp19 = pow_2(gu5);
      const s_t tangent_tmp20 = pow_2(tangent_tmp2);
      const s_t tangent_tmp21 = tangent_tmp18 + tangent_tmp19 + tangent_tmp20;
      const s_t tangent_tmp22 = pow_2(gu3);
      const s_t tangent_tmp23 = pow_2(gu6);
      const s_t tangent_tmp24 = pow_2(tangent_tmp8);
      const s_t tangent_tmp25 = tangent_tmp22 + tangent_tmp23 + tangent_tmp24;
      const s_t tangent_tmp26 = tangent_tmp17 + tangent_tmp21 + tangent_tmp25;
      const s_t tangent_tmp27 = tangent_tmp26*sfem_continued_power_d2<s_t>(tangent_tmp9, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp28 = s_t(2)*tangent_tmp19;
      const s_t tangent_tmp29 = s_t(2)*tangent_tmp20;
      const s_t tangent_tmp30 = tangent_tmp28 + tangent_tmp29;
      const s_t tangent_tmp31 = s_t(2)*tangent_tmp15;
      const s_t tangent_tmp32 = s_t(2)*tangent_tmp16;
      const s_t tangent_tmp33 = tangent_tmp31 + tangent_tmp32;
      const s_t tangent_tmp34 = sfem_continued_power<s_t>(tangent_tmp9, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp35 = gu6*gu7;
      const s_t tangent_tmp36 = gu1*tangent_tmp8;
      const s_t tangent_tmp37 = gu3*tangent_tmp1;
      const s_t tangent_tmp38 = tangent_tmp35 + tangent_tmp36 + tangent_tmp37;
      const s_t tangent_tmp39 = s_t(2)*gu1;
      const s_t tangent_tmp40 = gu3*gu5;
      const s_t tangent_tmp41 = gu2*tangent_tmp8;
      const s_t tangent_tmp42 = gu6*tangent_tmp2;
      const s_t tangent_tmp43 = tangent_tmp40 + tangent_tmp41 + tangent_tmp42;
      const s_t tangent_tmp44 = s_t(2)*gu2;
      const s_t tangent_tmp45 = s_t(2)*tangent_tmp8;
      const s_t tangent_tmp46 = sfem_continued_power_d1<s_t>(tangent_tmp9, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp47 = tangent_tmp46*(-tangent_tmp25*tangent_tmp45 + s_t(2)*tangent_tmp26*tangent_tmp8 - tangent_tmp38*tangent_tmp39 - tangent_tmp43*tangent_tmp44);
      const s_t tangent_tmp48 = gu1*gu2;
      const s_t tangent_tmp49 = gu5*tangent_tmp1;
      const s_t tangent_tmp50 = gu7*tangent_tmp2;
      const s_t tangent_tmp51 = tangent_tmp48 + tangent_tmp49 + tangent_tmp50;
      const s_t tangent_tmp52 = (-(s_t(1) / s_t(2))*pow_2(tangent_tmp17) - (s_t(1) / s_t(2))*pow_2(tangent_tmp21) - (s_t(1) / s_t(2))*pow_2(tangent_tmp25) + ((s_t(1) / s_t(2)))*pow_2(tangent_tmp26) - pow_2(tangent_tmp38) - pow_2(tangent_tmp43) - pow_2(tangent_tmp51))*sfem_continued_power_d2<s_t>(tangent_tmp9, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp53 = gu5*gu6 - tangent_tmp6;
      const s_t tangent_tmp54 = tangent_tmp11*tangent_tmp45;
      const s_t tangent_tmp55 = tangent_tmp3*tangent_tmp53;
      const s_t tangent_tmp56 = s_t(2)*tangent_tmp35;
      const s_t tangent_tmp57 = s_t(2)*tangent_tmp37;
      const s_t tangent_tmp58 = s_t(2)*gu1*tangent_tmp26 - tangent_tmp17*tangent_tmp39 - tangent_tmp38*tangent_tmp45 - tangent_tmp44*tangent_tmp51;
      const s_t tangent_tmp59 = tangent_tmp3*tangent_tmp46;
      const s_t tangent_tmp60 = gu3*gu7;
      const s_t tangent_tmp61 = tangent_tmp60 - tangent_tmp7;
      const s_t tangent_tmp62 = tangent_tmp3*tangent_tmp61;
      const s_t tangent_tmp63 = s_t(2)*tangent_tmp40;
      const s_t tangent_tmp64 = s_t(2)*tangent_tmp42;
      const s_t tangent_tmp65 = s_t(2)*gu2*tangent_tmp26 - tangent_tmp21*tangent_tmp44 - tangent_tmp39*tangent_tmp51 - tangent_tmp43*tangent_tmp45;
      const s_t tangent_tmp66 = tangent_tmp4*(s_t(2)*gu5*gu6 - s_t(2)*tangent_tmp6);
      const s_t tangent_tmp67 = tangent_tmp11*tangent_tmp53;
      const s_t tangent_tmp68 = pow_2(tangent_tmp53);
      const s_t tangent_tmp69 = s_t(2)*tangent_tmp22;
      const s_t tangent_tmp70 = s_t(2)*tangent_tmp23;
      const s_t tangent_tmp71 = tangent_tmp69 + tangent_tmp70;
      const s_t tangent_tmp72 = tangent_tmp46*tangent_tmp58;
      const s_t tangent_tmp73 = tangent_tmp11*tangent_tmp61;
      const s_t tangent_tmp74 = tangent_tmp53*tangent_tmp61;
      const s_t tangent_tmp75 = s_t(2)*tangent_tmp49;
      const s_t tangent_tmp76 = s_t(2)*tangent_tmp50;
      const s_t tangent_tmp77 = tangent_tmp46*tangent_tmp65;
      const s_t tangent_tmp78 = pow_2(tangent_tmp61);
      const s_t tangent_tmp79 = gu1*tangent_tmp2;
      const s_t tangent_tmp80 = gu2*gu7 - tangent_tmp79;
      const s_t tangent_tmp81 = tangent_tmp4*(s_t(2)*gu2*gu7 - s_t(2)*tangent_tmp79);
      const s_t tangent_tmp82 = tangent_tmp11*tangent_tmp80;
      const s_t tangent_tmp83 = pow_2(tangent_tmp80);
      const s_t tangent_tmp84 = s_t(2)*tangent_tmp18;
      const s_t tangent_tmp85 = tangent_tmp29 + tangent_tmp84;
      const s_t tangent_tmp86 = s_t(2)*tangent_tmp14;
      const s_t tangent_tmp87 = tangent_tmp31 + tangent_tmp86;
      const s_t tangent_tmp88 = s_t(2)*gu3;
      const s_t tangent_tmp89 = s_t(2)*gu5;
      const s_t tangent_tmp90 = s_t(2)*tangent_tmp1;
      const s_t tangent_tmp91 = s_t(2)*gu3*tangent_tmp26 - tangent_tmp25*tangent_tmp88 - tangent_tmp38*tangent_tmp90 - tangent_tmp43*tangent_tmp89;
      const s_t tangent_tmp92 = tangent_tmp46*tangent_tmp80;
      const s_t tangent_tmp93 = gu2*gu6;
      const s_t tangent_tmp94 = tangent_tmp2*tangent_tmp8 - tangent_tmp93;
      const s_t tangent_tmp95 = tangent_tmp11*tangent_tmp88;
      const s_t tangent_tmp96 = tangent_tmp80*tangent_tmp94;
      const s_t tangent_tmp97 = s_t(2)*tangent_tmp36;
      const s_t tangent_tmp98 = s_t(2)*tangent_tmp1*tangent_tmp26 - tangent_tmp17*tangent_tmp90 - tangent_tmp38*tangent_tmp88 - tangent_tmp51*tangent_tmp89;
      const s_t tangent_tmp99 = tangent_tmp46*tangent_tmp91;
      const s_t tangent_tmp100 = gu1*gu6;
      const s_t tangent_tmp101 = gu7*tangent_tmp8;
      const s_t tangent_tmp102 = tangent_tmp100 - tangent_tmp101;
      const s_t tangent_tmp103 = tangent_tmp102*tangent_tmp80;
      const s_t tangent_tmp104 = s_t(2)*tangent_tmp41;
      const s_t tangent_tmp105 = s_t(2)*gu5*tangent_tmp26 - tangent_tmp21*tangent_tmp89 - tangent_tmp43*tangent_tmp88 - tangent_tmp51*tangent_tmp90;
      const s_t tangent_tmp106 = tangent_tmp4*(s_t(2)*tangent_tmp2*tangent_tmp8 - s_t(2)*tangent_tmp93);
      const s_t tangent_tmp107 = tangent_tmp11*tangent_tmp94;
      const s_t tangent_tmp108 = pow_2(tangent_tmp94);
      const s_t tangent_tmp109 = s_t(2)*tangent_tmp24;
      const s_t tangent_tmp110 = tangent_tmp109 + tangent_tmp70;
      const s_t tangent_tmp111 = tangent_tmp46*tangent_tmp98;
      const s_t tangent_tmp112 = tangent_tmp102*tangent_tmp11;
      const s_t tangent_tmp113 = tangent_tmp102*tangent_tmp94;
      const s_t tangent_tmp114 = s_t(2)*tangent_tmp48;
      const s_t tangent_tmp115 = tangent_tmp105*tangent_tmp46;
      const s_t tangent_tmp116 = pow_2(tangent_tmp102);
      const s_t tangent_tmp117 = gu1*gu5;
      const s_t tangent_tmp118 = gu2*tangent_tmp1;
      const s_t tangent_tmp119 = tangent_tmp117 - tangent_tmp118;
      const s_t tangent_tmp120 = tangent_tmp4*(s_t(2)*tangent_tmp117 - s_t(2)*tangent_tmp118);
      const s_t tangent_tmp121 = tangent_tmp11*tangent_tmp119;
      const s_t tangent_tmp122 = pow_2(tangent_tmp119);
      const s_t tangent_tmp123 = tangent_tmp28 + tangent_tmp84;
      const s_t tangent_tmp124 = tangent_tmp32 + tangent_tmp86;
      const s_t tangent_tmp125 = s_t(2)*gu6;
      const s_t tangent_tmp126 = s_t(2)*gu7;
      const s_t tangent_tmp127 = s_t(2)*tangent_tmp2;
      const s_t tangent_tmp128 = s_t(2)*gu6*tangent_tmp26 - tangent_tmp125*tangent_tmp25 - tangent_tmp126*tangent_tmp38 - tangent_tmp127*tangent_tmp43;
      const s_t tangent_tmp129 = tangent_tmp119*tangent_tmp46;
      const s_t tangent_tmp130 = gu2*gu3;
      const s_t tangent_tmp131 = gu5*tangent_tmp8;
      const s_t tangent_tmp132 = tangent_tmp130 - tangent_tmp131;
      const s_t tangent_tmp133 = tangent_tmp11*tangent_tmp125;
      const s_t tangent_tmp134 = tangent_tmp119*tangent_tmp132;
      const s_t tangent_tmp135 = s_t(2)*gu7*tangent_tmp26 - tangent_tmp125*tangent_tmp38 - tangent_tmp126*tangent_tmp17 - tangent_tmp127*tangent_tmp51;
      const s_t tangent_tmp136 = tangent_tmp128*tangent_tmp46;
      const s_t tangent_tmp137 = gu1*gu3;
      const s_t tangent_tmp138 = tangent_tmp1*tangent_tmp8 - tangent_tmp137;
      const s_t tangent_tmp139 = tangent_tmp119*tangent_tmp138;
      const s_t tangent_tmp140 = -tangent_tmp125*tangent_tmp43 - tangent_tmp126*tangent_tmp51 - tangent_tmp127*tangent_tmp21 + s_t(2)*tangent_tmp2*tangent_tmp26;
      const s_t tangent_tmp141 = tangent_tmp4*(s_t(2)*tangent_tmp130 - s_t(2)*tangent_tmp131);
      const s_t tangent_tmp142 = tangent_tmp11*tangent_tmp132;
      const s_t tangent_tmp143 = pow_2(tangent_tmp132);
      const s_t tangent_tmp144 = tangent_tmp109 + tangent_tmp69;
      const s_t tangent_tmp145 = tangent_tmp132*tangent_tmp46;
      const s_t tangent_tmp146 = tangent_tmp11*tangent_tmp138;
      const s_t tangent_tmp147 = tangent_tmp132*tangent_tmp138;
      const s_t tangent_tmp148 = tangent_tmp138*tangent_tmp46;
      const s_t tangent_tmp149 = pow_2(tangent_tmp138);
      const s_t tangent0_0 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(tangent_tmp13*tangent_tmp52 + s_t(2)*tangent_tmp3*tangent_tmp47 + tangent_tmp34*(tangent_tmp30 + tangent_tmp33)) + C10*(tangent_tmp10 + s_t(4)*tangent_tmp12*tangent_tmp8 + tangent_tmp13*tangent_tmp27)) + tangent_tmp3*tangent_tmp5;
      const s_t tangent0_1 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp34*(-tangent_tmp56 - tangent_tmp57) + tangent_tmp47*tangent_tmp53 + tangent_tmp52*tangent_tmp55 + tangent_tmp58*tangent_tmp59) + C10*(tangent_tmp12*tangent_tmp39 + tangent_tmp27*tangent_tmp55 + tangent_tmp53*tangent_tmp54)) + tangent_tmp5*tangent_tmp53;
      const s_t tangent0_2 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp34*(-tangent_tmp63 - tangent_tmp64) + tangent_tmp47*tangent_tmp61 + tangent_tmp52*tangent_tmp62 + tangent_tmp59*tangent_tmp65) + C10*(tangent_tmp12*tangent_tmp44 + tangent_tmp27*tangent_tmp62 + tangent_tmp54*tangent_tmp61)) + tangent_tmp5*tangent_tmp61;
      const s_t tangent1_1 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(tangent_tmp34*(tangent_tmp30 + tangent_tmp71) + tangent_tmp52*tangent_tmp68 + s_t(2)*tangent_tmp53*tangent_tmp72) + C10*(s_t(4)*gu1*tangent_tmp67 + tangent_tmp10 + tangent_tmp27*tangent_tmp68)) + tangent_tmp53*tangent_tmp66;
      const s_t tangent1_2 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp34*(-tangent_tmp75 - tangent_tmp76) + tangent_tmp52*tangent_tmp74 + tangent_tmp53*tangent_tmp77 + tangent_tmp61*tangent_tmp72) + C10*(tangent_tmp27*tangent_tmp74 + tangent_tmp39*tangent_tmp73 + tangent_tmp44*tangent_tmp67)) + tangent_tmp61*tangent_tmp66;
      const s_t tangent2_2 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(tangent_tmp34*(tangent_tmp33 + tangent_tmp71) + tangent_tmp52*tangent_tmp78 + s_t(2)*tangent_tmp61*tangent_tmp77) + C10*(s_t(4)*gu2*tangent_tmp73 + tangent_tmp10 + tangent_tmp27*tangent_tmp78)) + tangent_tmp4*tangent_tmp61*(s_t(2)*tangent_tmp60 - s_t(2)*tangent_tmp7);
      const s_t tangent3_3 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(tangent_tmp34*(tangent_tmp85 + tangent_tmp87) + tangent_tmp52*tangent_tmp83 + s_t(2)*tangent_tmp91*tangent_tmp92) + C10*(s_t(4)*gu3*tangent_tmp82 + tangent_tmp10 + tangent_tmp27*tangent_tmp83)) + tangent_tmp80*tangent_tmp81;
      const s_t tangent3_4 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp34*(-tangent_tmp56 - tangent_tmp97) + tangent_tmp52*tangent_tmp96 + tangent_tmp92*tangent_tmp98 + tangent_tmp94*tangent_tmp99) + C10*(tangent_tmp27*tangent_tmp96 + tangent_tmp82*tangent_tmp90 + tangent_tmp94*tangent_tmp95)) + tangent_tmp81*tangent_tmp94;
      const s_t tangent3_5 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp102*tangent_tmp99 + tangent_tmp103*tangent_tmp52 + tangent_tmp105*tangent_tmp92 + tangent_tmp34*(-tangent_tmp104 - tangent_tmp64)) + C10*(tangent_tmp102*tangent_tmp95 + tangent_tmp103*tangent_tmp27 + tangent_tmp82*tangent_tmp89)) + tangent_tmp102*tangent_tmp81;
      const s_t tangent4_4 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(tangent_tmp108*tangent_tmp52 + s_t(2)*tangent_tmp111*tangent_tmp94 + tangent_tmp34*(tangent_tmp110 + tangent_tmp85)) + C10*(s_t(4)*tangent_tmp1*tangent_tmp107 + tangent_tmp10 + tangent_tmp108*tangent_tmp27)) + tangent_tmp106*tangent_tmp94;
      const s_t tangent4_5 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp102*tangent_tmp111 + tangent_tmp113*tangent_tmp52 + tangent_tmp115*tangent_tmp94 + tangent_tmp34*(-tangent_tmp114 - tangent_tmp76)) + C10*(tangent_tmp107*tangent_tmp89 + tangent_tmp112*tangent_tmp90 + tangent_tmp113*tangent_tmp27)) + tangent_tmp102*tangent_tmp106;
      const s_t tangent5_5 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp102*tangent_tmp115 + tangent_tmp116*tangent_tmp52 + tangent_tmp34*(tangent_tmp110 + tangent_tmp87)) + C10*(s_t(4)*gu5*tangent_tmp112 + tangent_tmp10 + tangent_tmp116*tangent_tmp27)) + tangent_tmp102*tangent_tmp4*(s_t(2)*tangent_tmp100 - s_t(2)*tangent_tmp101);
      const s_t tangent6_6 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(tangent_tmp122*tangent_tmp52 + s_t(2)*tangent_tmp128*tangent_tmp129 + tangent_tmp34*(tangent_tmp123 + tangent_tmp124)) + C10*(s_t(4)*gu6*tangent_tmp121 + tangent_tmp10 + tangent_tmp122*tangent_tmp27)) + tangent_tmp119*tangent_tmp120;
      const s_t tangent6_7 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp129*tangent_tmp135 + tangent_tmp132*tangent_tmp136 + tangent_tmp134*tangent_tmp52 + tangent_tmp34*(-tangent_tmp57 - tangent_tmp97)) + C10*(tangent_tmp121*tangent_tmp126 + tangent_tmp132*tangent_tmp133 + tangent_tmp134*tangent_tmp27)) + tangent_tmp120*tangent_tmp132;
      const s_t tangent6_8 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp129*tangent_tmp140 + tangent_tmp136*tangent_tmp138 + tangent_tmp139*tangent_tmp52 + tangent_tmp34*(-tangent_tmp104 - tangent_tmp63)) + C10*(tangent_tmp121*tangent_tmp127 + tangent_tmp133*tangent_tmp138 + tangent_tmp139*tangent_tmp27)) + tangent_tmp120*tangent_tmp138;
      const s_t tangent7_7 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp135*tangent_tmp145 + tangent_tmp143*tangent_tmp52 + tangent_tmp34*(tangent_tmp123 + tangent_tmp144)) + C10*(s_t(4)*gu7*tangent_tmp142 + tangent_tmp10 + tangent_tmp143*tangent_tmp27)) + tangent_tmp132*tangent_tmp141;
      const s_t tangent7_8 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp135*tangent_tmp148 + tangent_tmp140*tangent_tmp145 + tangent_tmp147*tangent_tmp52 + tangent_tmp34*(-tangent_tmp114 - tangent_tmp75)) + C10*(tangent_tmp126*tangent_tmp146 + tangent_tmp127*tangent_tmp142 + tangent_tmp147*tangent_tmp27)) + tangent_tmp138*tangent_tmp141;
      const s_t tangent8_8 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp140*tangent_tmp148 + tangent_tmp149*tangent_tmp52 + tangent_tmp34*(tangent_tmp124 + tangent_tmp144)) + C10*(tangent_tmp10 + s_t(4)*tangent_tmp146*tangent_tmp2 + tangent_tmp149*tangent_tmp27)) + tangent_tmp138*tangent_tmp4*(s_t(2)*tangent_tmp1*tangent_tmp8 - s_t(2)*tangent_tmp137);
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0 + adj_lane1*tangent0_1 + adj_lane2*tangent0_2;
      const s_t half_00_01 = adj_lane0*tangent0_1 + adj_lane1*tangent1_1 + adj_lane2*tangent1_2;
      const s_t half_00_02 = adj_lane0*tangent0_2 + adj_lane1*tangent1_2 + adj_lane2*tangent2_2;
      const s_t half_00_10 = adj_lane3*tangent0_0 + adj_lane4*tangent0_1 + adj_lane5*tangent0_2;
      const s_t half_00_11 = adj_lane3*tangent0_1 + adj_lane4*tangent1_1 + adj_lane5*tangent1_2;
      const s_t half_00_12 = adj_lane3*tangent0_2 + adj_lane4*tangent1_2 + adj_lane5*tangent2_2;
      const s_t half_00_20 = adj_lane6*tangent0_0 + adj_lane7*tangent0_1 + adj_lane8*tangent0_2;
      const s_t half_00_21 = adj_lane6*tangent0_1 + adj_lane7*tangent1_1 + adj_lane8*tangent1_2;
      const s_t half_00_22 = adj_lane6*tangent0_2 + adj_lane7*tangent1_2 + adj_lane8*tangent2_2;
      const s_t half_11_00 = adj_lane0*tangent3_3 + adj_lane1*tangent3_4 + adj_lane2*tangent3_5;
      const s_t half_11_01 = adj_lane0*tangent3_4 + adj_lane1*tangent4_4 + adj_lane2*tangent4_5;
      const s_t half_11_02 = adj_lane0*tangent3_5 + adj_lane1*tangent4_5 + adj_lane2*tangent5_5;
      const s_t half_11_10 = adj_lane3*tangent3_3 + adj_lane4*tangent3_4 + adj_lane5*tangent3_5;
      const s_t half_11_11 = adj_lane3*tangent3_4 + adj_lane4*tangent4_4 + adj_lane5*tangent4_5;
      const s_t half_11_12 = adj_lane3*tangent3_5 + adj_lane4*tangent4_5 + adj_lane5*tangent5_5;
      const s_t half_11_20 = adj_lane6*tangent3_3 + adj_lane7*tangent3_4 + adj_lane8*tangent3_5;
      const s_t half_11_21 = adj_lane6*tangent3_4 + adj_lane7*tangent4_4 + adj_lane8*tangent4_5;
      const s_t half_11_22 = adj_lane6*tangent3_5 + adj_lane7*tangent4_5 + adj_lane8*tangent5_5;
      const s_t half_22_00 = adj_lane0*tangent6_6 + adj_lane1*tangent6_7 + adj_lane2*tangent6_8;
      const s_t half_22_01 = adj_lane0*tangent6_7 + adj_lane1*tangent7_7 + adj_lane2*tangent7_8;
      const s_t half_22_02 = adj_lane0*tangent6_8 + adj_lane1*tangent7_8 + adj_lane2*tangent8_8;
      const s_t half_22_10 = adj_lane3*tangent6_6 + adj_lane4*tangent6_7 + adj_lane5*tangent6_8;
      const s_t half_22_11 = adj_lane3*tangent6_7 + adj_lane4*tangent7_7 + adj_lane5*tangent7_8;
      const s_t half_22_12 = adj_lane3*tangent6_8 + adj_lane4*tangent7_8 + adj_lane5*tangent8_8;
      const s_t half_22_20 = adj_lane6*tangent6_6 + adj_lane7*tangent6_7 + adj_lane8*tangent6_8;
      const s_t half_22_21 = adj_lane6*tangent6_7 + adj_lane7*tangent7_7 + adj_lane8*tangent7_8;
      const s_t half_22_22 = adj_lane6*tangent6_8 + adj_lane7*tangent7_8 + adj_lane8*tangent8_8;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      to[1][lane] = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      to[2][lane] = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      to[3][lane] = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      to[4][lane] = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      to[5][lane] = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
      to[6][lane] = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01 + adj_lane2*half_11_02);
      to[7][lane] = weight2 * (adj_lane3*half_11_00 + adj_lane4*half_11_01 + adj_lane5*half_11_02);
      to[8][lane] = weight2 * (adj_lane6*half_11_00 + adj_lane7*half_11_01 + adj_lane8*half_11_02);
      to[9][lane] = weight1 * (adj_lane3*half_11_10 + adj_lane4*half_11_11 + adj_lane5*half_11_12);
      to[10][lane] = weight2 * (adj_lane6*half_11_10 + adj_lane7*half_11_11 + adj_lane8*half_11_12);
      to[11][lane] = weight1 * (adj_lane6*half_11_20 + adj_lane7*half_11_21 + adj_lane8*half_11_22);
      to[12][lane] = weight1 * (adj_lane0*half_22_00 + adj_lane1*half_22_01 + adj_lane2*half_22_02);
      to[13][lane] = weight2 * (adj_lane3*half_22_00 + adj_lane4*half_22_01 + adj_lane5*half_22_02);
      to[14][lane] = weight2 * (adj_lane6*half_22_00 + adj_lane7*half_22_01 + adj_lane8*half_22_02);
      to[15][lane] = weight1 * (adj_lane3*half_22_10 + adj_lane4*half_22_11 + adj_lane5*half_22_12);
      to[16][lane] = weight2 * (adj_lane6*half_22_10 + adj_lane7*half_22_11 + adj_lane8*half_22_12);
      to[17][lane] = weight1 * (adj_lane6*half_22_20 + adj_lane7*half_22_21 + adj_lane8*half_22_22);
    }
  }
  tensor_diagonal_3d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void continued_mooney_rivlin_prony_d3_tensor_product_hessian_block_diag_sym_block(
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
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        const s_t K,
        const s_t iso_relaxation_gamma,
        const s_t *const RSTR iso_history,
        const ptrdiff_t qp_stride,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 6;
  static constexpr int NP = 6;
  s_t gu_ref_q[NC * NQ * ND][VS];
  for (int c = 0; c < NC; ++c) {
    tensor_gradient<s_t, NQ, NS, VS, 3, 3>(ne, shape_1d, grad_1d, u_streams, c, reinterpret_cast<s_t *>(gu_ref_q + c * NQ * ND));
  }
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
    const s_t *const RSTR iso_history_q = iso_history + q * qp_stride;
    const int gu_at0 = ND * (0 * NQ + q) + 0;
    const int gu_at1 = ND * (0 * NQ + q) + 1;
    const int gu_at2 = ND * (0 * NQ + q) + 2;
    const int gu_at3 = ND * (1 * NQ + q) + 0;
    const int gu_at4 = ND * (1 * NQ + q) + 1;
    const int gu_at5 = ND * (1 * NQ + q) + 2;
    const int gu_at6 = ND * (2 * NQ + q) + 0;
    const int gu_at7 = ND * (2 * NQ + q) + 1;
    const int gu_at8 = ND * (2 * NQ + q) + 2;
    s_t (*const RSTR to)[VS] = &pulled_back[q * NO * NP];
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
      const s_t idet = s_t(1) / det_lane0;
      const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * NQ * qp_stride + lane], iso_history_q[2 * NQ * qp_stride + lane], iso_history_q[3 * NQ * qp_stride + lane], iso_history_q[4 * NQ * qp_stride + lane], iso_history_q[5 * NQ * qp_stride + lane]};
      const s_t gu_ref0 = gu_ref_q[gu_at0][lane];
      const s_t gu_ref1 = gu_ref_q[gu_at1][lane];
      const s_t gu_ref2 = gu_ref_q[gu_at2][lane];
      const s_t gu_ref3 = gu_ref_q[gu_at3][lane];
      const s_t gu_ref4 = gu_ref_q[gu_at4][lane];
      const s_t gu_ref5 = gu_ref_q[gu_at5][lane];
      const s_t gu_ref6 = gu_ref_q[gu_at6][lane];
      const s_t gu_ref7 = gu_ref_q[gu_at7][lane];
      const s_t gu_ref8 = gu_ref_q[gu_at8][lane];
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      const s_t tangent_tmp0 = gu5*gu7;
      const s_t tangent_tmp1 = gu4 + s_t(1);
      const s_t tangent_tmp2 = gu8 + s_t(1);
      const s_t tangent_tmp3 = -tangent_tmp0 + tangent_tmp1*tangent_tmp2;
      const s_t tangent_tmp4 = s_t(2)*tangent_tmp0;
      const s_t tangent_tmp5 = -s_t(2)*tangent_tmp1*tangent_tmp2;
      const s_t tangent_tmp6 = ((s_t(1) / s_t(2)))*K;
      const s_t tangent_tmp7 = tangent_tmp6*(-tangent_tmp4 - tangent_tmp5);
      const s_t tangent_tmp8 = gu3*tangent_tmp2;
      const s_t tangent_tmp9 = gu6*tangent_tmp1;
      const s_t tangent_tmp10 = gu0 + s_t(1);
      const s_t tangent_tmp11 = gu1*gu5*gu6 - gu1*tangent_tmp8 + gu2*gu3*gu7 - gu2*tangent_tmp9 - tangent_tmp0*tangent_tmp10 + tangent_tmp1*tangent_tmp10*tangent_tmp2;
      const s_t tangent_tmp12 = s_t(2)*sfem_continued_power<s_t>(tangent_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp13 = sfem_continued_power_d1<s_t>(tangent_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp14 = tangent_tmp13*tangent_tmp3;
      const s_t tangent_tmp15 = pow_2(tangent_tmp3);
      const s_t tangent_tmp16 = pow_2(gu1);
      const s_t tangent_tmp17 = pow_2(gu7);
      const s_t tangent_tmp18 = pow_2(tangent_tmp1);
      const s_t tangent_tmp19 = tangent_tmp16 + tangent_tmp17 + tangent_tmp18;
      const s_t tangent_tmp20 = pow_2(gu2);
      const s_t tangent_tmp21 = pow_2(gu5);
      const s_t tangent_tmp22 = pow_2(tangent_tmp2);
      const s_t tangent_tmp23 = tangent_tmp20 + tangent_tmp21 + tangent_tmp22;
      const s_t tangent_tmp24 = pow_2(gu3);
      const s_t tangent_tmp25 = pow_2(gu6);
      const s_t tangent_tmp26 = pow_2(tangent_tmp10);
      const s_t tangent_tmp27 = tangent_tmp24 + tangent_tmp25 + tangent_tmp26;
      const s_t tangent_tmp28 = tangent_tmp19 + tangent_tmp23 + tangent_tmp27;
      const s_t tangent_tmp29 = tangent_tmp28*sfem_continued_power_d2<s_t>(tangent_tmp11, (s_t(2) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp30 = s_t(2)*tangent_tmp21;
      const s_t tangent_tmp31 = s_t(2)*tangent_tmp22;
      const s_t tangent_tmp32 = tangent_tmp30 + tangent_tmp31;
      const s_t tangent_tmp33 = s_t(2)*tangent_tmp17;
      const s_t tangent_tmp34 = s_t(2)*tangent_tmp18;
      const s_t tangent_tmp35 = tangent_tmp33 + tangent_tmp34;
      const s_t tangent_tmp36 = sfem_continued_power<s_t>(tangent_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp37 = gu6*gu7;
      const s_t tangent_tmp38 = gu1*tangent_tmp10;
      const s_t tangent_tmp39 = gu3*tangent_tmp1;
      const s_t tangent_tmp40 = tangent_tmp37 + tangent_tmp38 + tangent_tmp39;
      const s_t tangent_tmp41 = s_t(2)*gu1;
      const s_t tangent_tmp42 = gu3*gu5;
      const s_t tangent_tmp43 = gu2*tangent_tmp10;
      const s_t tangent_tmp44 = gu6*tangent_tmp2;
      const s_t tangent_tmp45 = tangent_tmp42 + tangent_tmp43 + tangent_tmp44;
      const s_t tangent_tmp46 = s_t(2)*gu2;
      const s_t tangent_tmp47 = s_t(2)*tangent_tmp10;
      const s_t tangent_tmp48 = sfem_continued_power_d1<s_t>(tangent_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp49 = tangent_tmp48*(s_t(2)*tangent_tmp10*tangent_tmp28 - tangent_tmp27*tangent_tmp47 - tangent_tmp40*tangent_tmp41 - tangent_tmp45*tangent_tmp46);
      const s_t tangent_tmp50 = gu1*gu2;
      const s_t tangent_tmp51 = gu5*tangent_tmp1;
      const s_t tangent_tmp52 = gu7*tangent_tmp2;
      const s_t tangent_tmp53 = tangent_tmp50 + tangent_tmp51 + tangent_tmp52;
      const s_t tangent_tmp54 = -(s_t(1) / s_t(2))*pow_2(tangent_tmp19) - (s_t(1) / s_t(2))*pow_2(tangent_tmp23) - (s_t(1) / s_t(2))*pow_2(tangent_tmp27) + ((s_t(1) / s_t(2)))*pow_2(tangent_tmp28) - pow_2(tangent_tmp40) - pow_2(tangent_tmp45) - pow_2(tangent_tmp53);
      const s_t tangent_tmp55 = tangent_tmp54*sfem_continued_power_d2<s_t>(tangent_tmp11, (s_t(4) / s_t(3)), Jc, Jmin);
      const s_t tangent_tmp56 = gu5*gu6 - tangent_tmp8;
      const s_t tangent_tmp57 = tangent_tmp13*tangent_tmp47;
      const s_t tangent_tmp58 = tangent_tmp3*tangent_tmp56;
      const s_t tangent_tmp59 = s_t(2)*tangent_tmp37;
      const s_t tangent_tmp60 = s_t(2)*tangent_tmp39;
      const s_t tangent_tmp61 = s_t(2)*gu1*tangent_tmp28 - tangent_tmp19*tangent_tmp41 - tangent_tmp40*tangent_tmp47 - tangent_tmp46*tangent_tmp53;
      const s_t tangent_tmp62 = tangent_tmp3*tangent_tmp48;
      const s_t tangent_tmp63 = gu3*gu7;
      const s_t tangent_tmp64 = tangent_tmp63 - tangent_tmp9;
      const s_t tangent_tmp65 = tangent_tmp3*tangent_tmp64;
      const s_t tangent_tmp66 = s_t(2)*tangent_tmp42;
      const s_t tangent_tmp67 = s_t(2)*tangent_tmp44;
      const s_t tangent_tmp68 = s_t(2)*gu2*tangent_tmp28 - tangent_tmp23*tangent_tmp46 - tangent_tmp41*tangent_tmp53 - tangent_tmp45*tangent_tmp47;
      const s_t tangent_tmp69 = gu5*gu6;
      const s_t tangent_tmp70 = -s_t(2)*tangent_tmp69;
      const s_t tangent_tmp71 = s_t(2)*tangent_tmp8;
      const s_t tangent_tmp72 = tangent_tmp6*(-tangent_tmp70 - tangent_tmp71);
      const s_t tangent_tmp73 = tangent_tmp13*tangent_tmp56;
      const s_t tangent_tmp74 = pow_2(tangent_tmp56);
      const s_t tangent_tmp75 = s_t(2)*tangent_tmp24;
      const s_t tangent_tmp76 = s_t(2)*tangent_tmp25;
      const s_t tangent_tmp77 = tangent_tmp75 + tangent_tmp76;
      const s_t tangent_tmp78 = tangent_tmp48*tangent_tmp61;
      const s_t tangent_tmp79 = tangent_tmp13*tangent_tmp64;
      const s_t tangent_tmp80 = tangent_tmp56*tangent_tmp64;
      const s_t tangent_tmp81 = s_t(2)*tangent_tmp51;
      const s_t tangent_tmp82 = s_t(2)*tangent_tmp52;
      const s_t tangent_tmp83 = tangent_tmp48*tangent_tmp56;
      const s_t tangent_tmp84 = s_t(2)*tangent_tmp63;
      const s_t tangent_tmp85 = -s_t(2)*tangent_tmp9;
      const s_t tangent_tmp86 = tangent_tmp6*(tangent_tmp84 + tangent_tmp85);
      const s_t tangent_tmp87 = pow_2(tangent_tmp64);
      const s_t tangent_tmp88 = tangent_tmp48*tangent_tmp68;
      const s_t tangent_tmp89 = gu1*tangent_tmp2;
      const s_t tangent_tmp90 = gu2*gu7 - tangent_tmp89;
      const s_t tangent_tmp91 = s_t(2)*gu3;
      const s_t tangent_tmp92 = tangent_tmp3*tangent_tmp90;
      const s_t tangent_tmp93 = gu5*tangent_tmp46;
      const s_t tangent_tmp94 = tangent_tmp1*tangent_tmp41;
      const s_t tangent_tmp95 = s_t(2)*gu5;
      const s_t tangent_tmp96 = s_t(2)*tangent_tmp1;
      const s_t tangent_tmp97 = s_t(2)*gu3*tangent_tmp28 - tangent_tmp27*tangent_tmp91 - tangent_tmp40*tangent_tmp96 - tangent_tmp45*tangent_tmp95;
      const s_t tangent_tmp98 = gu2*gu6;
      const s_t tangent_tmp99 = tangent_tmp10*tangent_tmp2 - tangent_tmp98;
      const s_t tangent_tmp100 = gu0*gu4;
      const s_t tangent_tmp101 = gu1*gu3;
      const s_t tangent_tmp102 = K*(gu0*gu8 - gu0*tangent_tmp0 + gu0 + gu1*tangent_tmp69 + gu2*tangent_tmp63 + gu4*gu8 - gu4*tangent_tmp98 + gu4 + gu8*tangent_tmp100 - gu8*tangent_tmp101 + gu8 - tangent_tmp0 + tangent_tmp100 - tangent_tmp101 - tangent_tmp98);
      const s_t tangent_tmp103 = tangent_tmp102*tangent_tmp2;
      const s_t tangent_tmp104 = tangent_tmp13*tangent_tmp28;
      const s_t tangent_tmp105 = tangent_tmp104*tangent_tmp2;
      const s_t tangent_tmp106 = tangent_tmp3*tangent_tmp99;
      const s_t tangent_tmp107 = s_t(2)*tangent_tmp101;
      const s_t tangent_tmp108 = s_t(2)*tangent_tmp1*tangent_tmp28 - tangent_tmp19*tangent_tmp96 - tangent_tmp40*tangent_tmp91 - tangent_tmp53*tangent_tmp95;
      const s_t tangent_tmp109 = tangent_tmp48*tangent_tmp54;
      const s_t tangent_tmp110 = tangent_tmp109*tangent_tmp2;
      const s_t tangent_tmp111 = gu1*gu6;
      const s_t tangent_tmp112 = gu7*tangent_tmp10;
      const s_t tangent_tmp113 = tangent_tmp111 - tangent_tmp112;
      const s_t tangent_tmp114 = gu7*tangent_tmp102;
      const s_t tangent_tmp115 = gu7*tangent_tmp104;
      const s_t tangent_tmp116 = tangent_tmp113*tangent_tmp3;
      const s_t tangent_tmp117 = gu2*gu3;
      const s_t tangent_tmp118 = s_t(2)*tangent_tmp117;
      const s_t tangent_tmp119 = s_t(2)*gu5*tangent_tmp28 - tangent_tmp23*tangent_tmp95 - tangent_tmp45*tangent_tmp91 - tangent_tmp53*tangent_tmp96;
      const s_t tangent_tmp120 = gu7*tangent_tmp109;
      const s_t tangent_tmp121 = tangent_tmp13*tangent_tmp41;
      const s_t tangent_tmp122 = tangent_tmp56*tangent_tmp90;
      const s_t tangent_tmp123 = -s_t(2)*tangent_tmp1*tangent_tmp10;
      const s_t tangent_tmp124 = tangent_tmp56*tangent_tmp99;
      const s_t tangent_tmp125 = gu3*tangent_tmp47;
      const s_t tangent_tmp126 = gu6*tangent_tmp102;
      const s_t tangent_tmp127 = gu6*tangent_tmp104;
      const s_t tangent_tmp128 = tangent_tmp113*tangent_tmp56;
      const s_t tangent_tmp129 = gu1*gu5;
      const s_t tangent_tmp130 = gu2*tangent_tmp1;
      const s_t tangent_tmp131 = -s_t(2)*tangent_tmp130;
      const s_t tangent_tmp132 = gu6*tangent_tmp109;
      const s_t tangent_tmp133 = tangent_tmp13*tangent_tmp46;
      const s_t tangent_tmp134 = tangent_tmp64*tangent_tmp90;
      const s_t tangent_tmp135 = gu5*tangent_tmp10;
      const s_t tangent_tmp136 = -s_t(2)*tangent_tmp135;
      const s_t tangent_tmp137 = tangent_tmp48*tangent_tmp64;
      const s_t tangent_tmp138 = tangent_tmp64*tangent_tmp99;
      const s_t tangent_tmp139 = s_t(2)*tangent_tmp129;
      const s_t tangent_tmp140 = tangent_tmp113*tangent_tmp64;
      const s_t tangent_tmp141 = tangent_tmp129 - tangent_tmp130;
      const s_t tangent_tmp142 = s_t(2)*gu6;
      const s_t tangent_tmp143 = tangent_tmp141*tangent_tmp3;
      const s_t tangent_tmp144 = gu7*tangent_tmp41;
      const s_t tangent_tmp145 = tangent_tmp2*tangent_tmp46;
      const s_t tangent_tmp146 = s_t(2)*gu7;
      const s_t tangent_tmp147 = s_t(2)*tangent_tmp2;
      const s_t tangent_tmp148 = s_t(2)*gu6*tangent_tmp28 - tangent_tmp142*tangent_tmp27 - tangent_tmp146*tangent_tmp40 - tangent_tmp147*tangent_tmp45;
      const s_t tangent_tmp149 = tangent_tmp117 - tangent_tmp135;
      const s_t tangent_tmp150 = gu5*tangent_tmp102;
      const s_t tangent_tmp151 = gu5*tangent_tmp104;
      const s_t tangent_tmp152 = tangent_tmp149*tangent_tmp3;
      const s_t tangent_tmp153 = s_t(2)*tangent_tmp111;
      const s_t tangent_tmp154 = s_t(2)*gu7*tangent_tmp28 - tangent_tmp142*tangent_tmp40 - tangent_tmp146*tangent_tmp19 - tangent_tmp147*tangent_tmp53;
      const s_t tangent_tmp155 = gu5*tangent_tmp109;
      const s_t tangent_tmp156 = tangent_tmp1*tangent_tmp10 - tangent_tmp101;
      const s_t tangent_tmp157 = tangent_tmp1*tangent_tmp102;
      const s_t tangent_tmp158 = tangent_tmp1*tangent_tmp104;
      const s_t tangent_tmp159 = tangent_tmp156*tangent_tmp3;
      const s_t tangent_tmp160 = s_t(2)*tangent_tmp98;
      const s_t tangent_tmp161 = -tangent_tmp142*tangent_tmp45 - tangent_tmp146*tangent_tmp53 - tangent_tmp147*tangent_tmp23 + s_t(2)*tangent_tmp2*tangent_tmp28;
      const s_t tangent_tmp162 = tangent_tmp1*tangent_tmp109;
      const s_t tangent_tmp163 = tangent_tmp141*tangent_tmp56;
      const s_t tangent_tmp164 = -s_t(2)*tangent_tmp112;
      const s_t tangent_tmp165 = tangent_tmp149*tangent_tmp56;
      const s_t tangent_tmp166 = gu6*tangent_tmp47;
      const s_t tangent_tmp167 = gu3*tangent_tmp102;
      const s_t tangent_tmp168 = gu3*tangent_tmp104;
      const s_t tangent_tmp169 = tangent_tmp156*tangent_tmp56;
      const s_t tangent_tmp170 = -s_t(2)*gu2*gu7;
      const s_t tangent_tmp171 = gu3*tangent_tmp109;
      const s_t tangent_tmp172 = tangent_tmp141*tangent_tmp64;
      const s_t tangent_tmp173 = -s_t(2)*tangent_tmp10*tangent_tmp2;
      const s_t tangent_tmp174 = tangent_tmp149*tangent_tmp64;
      const s_t tangent_tmp175 = s_t(2)*tangent_tmp89;
      const s_t tangent_tmp176 = tangent_tmp156*tangent_tmp64;
      const s_t tangent_tmp177 = tangent_tmp6*(-tangent_tmp170 - tangent_tmp175);
      const s_t tangent_tmp178 = tangent_tmp13*tangent_tmp90;
      const s_t tangent_tmp179 = pow_2(tangent_tmp90);
      const s_t tangent_tmp180 = s_t(2)*tangent_tmp20;
      const s_t tangent_tmp181 = tangent_tmp180 + tangent_tmp31;
      const s_t tangent_tmp182 = s_t(2)*tangent_tmp16;
      const s_t tangent_tmp183 = tangent_tmp182 + tangent_tmp33;
      const s_t tangent_tmp184 = tangent_tmp48*tangent_tmp90;
      const s_t tangent_tmp185 = tangent_tmp13*tangent_tmp91;
      const s_t tangent_tmp186 = tangent_tmp90*tangent_tmp99;
      const s_t tangent_tmp187 = s_t(2)*tangent_tmp38;
      const s_t tangent_tmp188 = tangent_tmp48*tangent_tmp97;
      const s_t tangent_tmp189 = tangent_tmp113*tangent_tmp90;
      const s_t tangent_tmp190 = s_t(2)*tangent_tmp43;
      const s_t tangent_tmp191 = tangent_tmp6*(-tangent_tmp160 - tangent_tmp173);
      const s_t tangent_tmp192 = tangent_tmp13*tangent_tmp99;
      const s_t tangent_tmp193 = pow_2(tangent_tmp99);
      const s_t tangent_tmp194 = s_t(2)*tangent_tmp26;
      const s_t tangent_tmp195 = tangent_tmp194 + tangent_tmp76;
      const s_t tangent_tmp196 = tangent_tmp108*tangent_tmp48;
      const s_t tangent_tmp197 = tangent_tmp113*tangent_tmp13;
      const s_t tangent_tmp198 = tangent_tmp113*tangent_tmp99;
      const s_t tangent_tmp199 = s_t(2)*tangent_tmp50;
      const s_t tangent_tmp200 = tangent_tmp48*tangent_tmp99;
      const s_t tangent_tmp201 = tangent_tmp6*(tangent_tmp153 + tangent_tmp164);
      const s_t tangent_tmp202 = pow_2(tangent_tmp113);
      const s_t tangent_tmp203 = tangent_tmp119*tangent_tmp48;
      const s_t tangent_tmp204 = tangent_tmp141*tangent_tmp90;
      const s_t tangent_tmp205 = tangent_tmp2*tangent_tmp95;
      const s_t tangent_tmp206 = gu7*tangent_tmp96;
      const s_t tangent_tmp207 = gu2*tangent_tmp102;
      const s_t tangent_tmp208 = gu2*tangent_tmp104;
      const s_t tangent_tmp209 = tangent_tmp149*tangent_tmp90;
      const s_t tangent_tmp210 = gu2*tangent_tmp109;
      const s_t tangent_tmp211 = gu1*tangent_tmp102;
      const s_t tangent_tmp212 = gu1*tangent_tmp104;
      const s_t tangent_tmp213 = tangent_tmp156*tangent_tmp90;
      const s_t tangent_tmp214 = gu1*tangent_tmp109;
      const s_t tangent_tmp215 = tangent_tmp13*tangent_tmp96;
      const s_t tangent_tmp216 = tangent_tmp141*tangent_tmp99;
      const s_t tangent_tmp217 = tangent_tmp149*tangent_tmp99;
      const s_t tangent_tmp218 = gu6*tangent_tmp91;
      const s_t tangent_tmp219 = tangent_tmp10*tangent_tmp102;
      const s_t tangent_tmp220 = tangent_tmp10*tangent_tmp104;
      const s_t tangent_tmp221 = tangent_tmp156*tangent_tmp99;
      const s_t tangent_tmp222 = tangent_tmp10*tangent_tmp109;
      const s_t tangent_tmp223 = tangent_tmp13*tangent_tmp95;
      const s_t tangent_tmp224 = tangent_tmp113*tangent_tmp141;
      const s_t tangent_tmp225 = tangent_tmp113*tangent_tmp48;
      const s_t tangent_tmp226 = tangent_tmp113*tangent_tmp149;
      const s_t tangent_tmp227 = tangent_tmp113*tangent_tmp156;
      const s_t tangent_tmp228 = tangent_tmp6*(tangent_tmp131 + tangent_tmp139);
      const s_t tangent_tmp229 = tangent_tmp13*tangent_tmp141;
      const s_t tangent_tmp230 = pow_2(tangent_tmp141);
      const s_t tangent_tmp231 = tangent_tmp180 + tangent_tmp30;
      const s_t tangent_tmp232 = tangent_tmp182 + tangent_tmp34;
      const s_t tangent_tmp233 = tangent_tmp141*tangent_tmp48;
      const s_t tangent_tmp234 = tangent_tmp13*tangent_tmp142;
      const s_t tangent_tmp235 = tangent_tmp141*tangent_tmp149;
      const s_t tangent_tmp236 = tangent_tmp148*tangent_tmp48;
      const s_t tangent_tmp237 = tangent_tmp141*tangent_tmp156;
      const s_t tangent_tmp238 = tangent_tmp6*(tangent_tmp118 + tangent_tmp136);
      const s_t tangent_tmp239 = tangent_tmp13*tangent_tmp149;
      const s_t tangent_tmp240 = pow_2(tangent_tmp149);
      const s_t tangent_tmp241 = tangent_tmp194 + tangent_tmp75;
      const s_t tangent_tmp242 = tangent_tmp149*tangent_tmp48;
      const s_t tangent_tmp243 = tangent_tmp13*tangent_tmp156;
      const s_t tangent_tmp244 = tangent_tmp149*tangent_tmp156;
      const s_t tangent_tmp245 = tangent_tmp156*tangent_tmp48;
      const s_t tangent_tmp246 = pow_2(tangent_tmp156);
      const s_t tangent0_0 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(tangent_tmp15*tangent_tmp55 + s_t(2)*tangent_tmp3*tangent_tmp49 + tangent_tmp36*(tangent_tmp32 + tangent_tmp35)) + C10*(s_t(4)*tangent_tmp10*tangent_tmp14 + tangent_tmp12 + tangent_tmp15*tangent_tmp29)) + tangent_tmp3*tangent_tmp7;
      const s_t tangent0_1 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp36*(-tangent_tmp59 - tangent_tmp60) + tangent_tmp49*tangent_tmp56 + tangent_tmp55*tangent_tmp58 + tangent_tmp61*tangent_tmp62) + C10*(tangent_tmp14*tangent_tmp41 + tangent_tmp29*tangent_tmp58 + tangent_tmp56*tangent_tmp57)) + tangent_tmp56*tangent_tmp7;
      const s_t tangent0_2 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp36*(-tangent_tmp66 - tangent_tmp67) + tangent_tmp49*tangent_tmp64 + tangent_tmp55*tangent_tmp65 + tangent_tmp62*tangent_tmp68) + C10*(tangent_tmp14*tangent_tmp46 + tangent_tmp29*tangent_tmp65 + tangent_tmp57*tangent_tmp64)) + tangent_tmp64*tangent_tmp7;
      const s_t tangent1_1 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(tangent_tmp36*(tangent_tmp32 + tangent_tmp77) + tangent_tmp55*tangent_tmp74 + s_t(2)*tangent_tmp56*tangent_tmp78) + C10*(s_t(4)*gu1*tangent_tmp73 + tangent_tmp12 + tangent_tmp29*tangent_tmp74)) + tangent_tmp56*tangent_tmp72;
      const s_t tangent1_2 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp36*(-tangent_tmp81 - tangent_tmp82) + tangent_tmp55*tangent_tmp80 + tangent_tmp64*tangent_tmp78 + tangent_tmp68*tangent_tmp83) + C10*(tangent_tmp29*tangent_tmp80 + tangent_tmp41*tangent_tmp79 + tangent_tmp46*tangent_tmp73)) + tangent_tmp64*tangent_tmp72;
      const s_t tangent2_2 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(tangent_tmp36*(tangent_tmp35 + tangent_tmp77) + tangent_tmp55*tangent_tmp87 + s_t(2)*tangent_tmp64*tangent_tmp88) + C10*(s_t(4)*gu2*tangent_tmp79 + tangent_tmp12 + tangent_tmp29*tangent_tmp87)) + tangent_tmp64*tangent_tmp86;
      const s_t tangent0_3 = iso_relaxation_gamma*(C01*(tangent_tmp36*(-tangent_tmp93 - tangent_tmp94) + tangent_tmp49*tangent_tmp90 + tangent_tmp55*tangent_tmp92 + tangent_tmp62*tangent_tmp97) + C10*(tangent_tmp14*tangent_tmp91 + tangent_tmp29*tangent_tmp92 + tangent_tmp57*tangent_tmp90)) + tangent_tmp7*tangent_tmp90;
      const s_t tangent0_4 = iso_relaxation_gamma*(C01*(tangent_tmp106*tangent_tmp55 + tangent_tmp108*tangent_tmp62 + tangent_tmp110 + tangent_tmp36*(s_t(4)*tangent_tmp1*tangent_tmp10 - tangent_tmp107) + tangent_tmp49*tangent_tmp99) + C10*(tangent_tmp105 + tangent_tmp106*tangent_tmp29 + tangent_tmp14*tangent_tmp96 + tangent_tmp57*tangent_tmp99)) + tangent_tmp103 + tangent_tmp7*tangent_tmp99;
      const s_t tangent0_5 = iso_relaxation_gamma*(C01*(tangent_tmp113*tangent_tmp49 + tangent_tmp116*tangent_tmp55 + tangent_tmp119*tangent_tmp62 - tangent_tmp120 + tangent_tmp36*(s_t(4)*gu5*tangent_tmp10 - tangent_tmp118)) + C10*(tangent_tmp113*tangent_tmp57 - tangent_tmp115 + tangent_tmp116*tangent_tmp29 + tangent_tmp14*tangent_tmp95)) + tangent_tmp113*tangent_tmp7 - tangent_tmp114;
      const s_t tangent1_3 = iso_relaxation_gamma*(C01*(-tangent_tmp110 + tangent_tmp122*tangent_tmp55 + tangent_tmp36*(s_t(4)*tangent_tmp101 + tangent_tmp123) + tangent_tmp78*tangent_tmp90 + tangent_tmp83*tangent_tmp97) + C10*(-tangent_tmp105 + tangent_tmp121*tangent_tmp90 + tangent_tmp122*tangent_tmp29 + tangent_tmp73*tangent_tmp91)) - tangent_tmp103 + tangent_tmp72*tangent_tmp90;
      const s_t tangent1_4 = iso_relaxation_gamma*(C01*(tangent_tmp108*tangent_tmp83 + tangent_tmp124*tangent_tmp55 + tangent_tmp36*(-tangent_tmp125 - tangent_tmp93) + tangent_tmp78*tangent_tmp99) + C10*(tangent_tmp121*tangent_tmp99 + tangent_tmp124*tangent_tmp29 + tangent_tmp73*tangent_tmp96)) + tangent_tmp72*tangent_tmp99;
      const s_t tangent1_5 = iso_relaxation_gamma*(C01*(tangent_tmp113*tangent_tmp78 + tangent_tmp119*tangent_tmp83 + tangent_tmp128*tangent_tmp55 + tangent_tmp132 + tangent_tmp36*(s_t(4)*tangent_tmp129 + tangent_tmp131)) + C10*(tangent_tmp113*tangent_tmp121 + tangent_tmp127 + tangent_tmp128*tangent_tmp29 + tangent_tmp73*tangent_tmp95)) + tangent_tmp113*tangent_tmp72 + tangent_tmp126;
      const s_t tangent2_3 = iso_relaxation_gamma*(C01*(tangent_tmp120 + tangent_tmp134*tangent_tmp55 + tangent_tmp137*tangent_tmp97 + tangent_tmp36*(s_t(4)*tangent_tmp117 + tangent_tmp136) + tangent_tmp88*tangent_tmp90) + C10*(tangent_tmp115 + tangent_tmp133*tangent_tmp90 + tangent_tmp134*tangent_tmp29 + tangent_tmp79*tangent_tmp91)) + tangent_tmp114 + tangent_tmp86*tangent_tmp90;
      const s_t tangent2_4 = iso_relaxation_gamma*(C01*(tangent_tmp108*tangent_tmp137 - tangent_tmp132 + tangent_tmp138*tangent_tmp55 + tangent_tmp36*(s_t(4)*gu2*tangent_tmp1 - tangent_tmp139) + tangent_tmp88*tangent_tmp99) + C10*(-tangent_tmp127 + tangent_tmp133*tangent_tmp99 + tangent_tmp138*tangent_tmp29 + tangent_tmp79*tangent_tmp96)) - tangent_tmp126 + tangent_tmp86*tangent_tmp99;
      const s_t tangent2_5 = iso_relaxation_gamma*(C01*(tangent_tmp113*tangent_tmp88 + tangent_tmp119*tangent_tmp137 + tangent_tmp140*tangent_tmp55 + tangent_tmp36*(-tangent_tmp125 - tangent_tmp94)) + C10*(tangent_tmp113*tangent_tmp133 + tangent_tmp140*tangent_tmp29 + tangent_tmp79*tangent_tmp95)) + tangent_tmp113*tangent_tmp86;
      const s_t tangent0_6 = iso_relaxation_gamma*(C01*(tangent_tmp141*tangent_tmp49 + tangent_tmp143*tangent_tmp55 + tangent_tmp148*tangent_tmp62 + tangent_tmp36*(-tangent_tmp144 - tangent_tmp145)) + C10*(tangent_tmp14*tangent_tmp142 + tangent_tmp141*tangent_tmp57 + tangent_tmp143*tangent_tmp29)) + tangent_tmp141*tangent_tmp7;
      const s_t tangent0_7 = iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp49 + tangent_tmp152*tangent_tmp55 + tangent_tmp154*tangent_tmp62 - tangent_tmp155 + tangent_tmp36*(s_t(4)*gu7*tangent_tmp10 - tangent_tmp153)) + C10*(tangent_tmp14*tangent_tmp146 + tangent_tmp149*tangent_tmp57 - tangent_tmp151 + tangent_tmp152*tangent_tmp29)) + tangent_tmp149*tangent_tmp7 - tangent_tmp150;
      const s_t tangent0_8 = iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp49 + tangent_tmp159*tangent_tmp55 + tangent_tmp161*tangent_tmp62 + tangent_tmp162 + tangent_tmp36*(s_t(4)*tangent_tmp10*tangent_tmp2 - tangent_tmp160)) + C10*(tangent_tmp14*tangent_tmp147 + tangent_tmp156*tangent_tmp57 + tangent_tmp158 + tangent_tmp159*tangent_tmp29)) + tangent_tmp156*tangent_tmp7 + tangent_tmp157;
      const s_t tangent1_6 = iso_relaxation_gamma*(C01*(tangent_tmp141*tangent_tmp78 + tangent_tmp148*tangent_tmp83 + tangent_tmp155 + tangent_tmp163*tangent_tmp55 + tangent_tmp36*(s_t(4)*tangent_tmp111 + tangent_tmp164)) + C10*(tangent_tmp121*tangent_tmp141 + tangent_tmp142*tangent_tmp73 + tangent_tmp151 + tangent_tmp163*tangent_tmp29)) + tangent_tmp141*tangent_tmp72 + tangent_tmp150;
      const s_t tangent1_7 = iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp78 + tangent_tmp154*tangent_tmp83 + tangent_tmp165*tangent_tmp55 + tangent_tmp36*(-tangent_tmp145 - tangent_tmp166)) + C10*(tangent_tmp121*tangent_tmp149 + tangent_tmp146*tangent_tmp73 + tangent_tmp165*tangent_tmp29)) + tangent_tmp149*tangent_tmp72;
      const s_t tangent1_8 = iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp78 + tangent_tmp161*tangent_tmp83 + tangent_tmp169*tangent_tmp55 - tangent_tmp171 + tangent_tmp36*(tangent_tmp170 + s_t(4)*tangent_tmp89)) + C10*(tangent_tmp121*tangent_tmp156 + tangent_tmp147*tangent_tmp73 - tangent_tmp168 + tangent_tmp169*tangent_tmp29)) + tangent_tmp156*tangent_tmp72 - tangent_tmp167;
      const s_t tangent2_6 = iso_relaxation_gamma*(C01*(tangent_tmp137*tangent_tmp148 + tangent_tmp141*tangent_tmp88 - tangent_tmp162 + tangent_tmp172*tangent_tmp55 + tangent_tmp36*(tangent_tmp173 + s_t(4)*tangent_tmp98)) + C10*(tangent_tmp133*tangent_tmp141 + tangent_tmp142*tangent_tmp79 - tangent_tmp158 + tangent_tmp172*tangent_tmp29)) + tangent_tmp141*tangent_tmp86 - tangent_tmp157;
      const s_t tangent2_7 = iso_relaxation_gamma*(C01*(tangent_tmp137*tangent_tmp154 + tangent_tmp149*tangent_tmp88 + tangent_tmp171 + tangent_tmp174*tangent_tmp55 + tangent_tmp36*(s_t(4)*gu2*gu7 - tangent_tmp175)) + C10*(tangent_tmp133*tangent_tmp149 + tangent_tmp146*tangent_tmp79 + tangent_tmp168 + tangent_tmp174*tangent_tmp29)) + tangent_tmp149*tangent_tmp86 + tangent_tmp167;
      const s_t tangent2_8 = iso_relaxation_gamma*(C01*(tangent_tmp137*tangent_tmp161 + tangent_tmp156*tangent_tmp88 + tangent_tmp176*tangent_tmp55 + tangent_tmp36*(-tangent_tmp144 - tangent_tmp166)) + C10*(tangent_tmp133*tangent_tmp156 + tangent_tmp147*tangent_tmp79 + tangent_tmp176*tangent_tmp29)) + tangent_tmp156*tangent_tmp86;
      const s_t tangent3_3 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(tangent_tmp179*tangent_tmp55 + s_t(2)*tangent_tmp184*tangent_tmp97 + tangent_tmp36*(tangent_tmp181 + tangent_tmp183)) + C10*(s_t(4)*gu3*tangent_tmp178 + tangent_tmp12 + tangent_tmp179*tangent_tmp29)) + tangent_tmp177*tangent_tmp90;
      const s_t tangent3_4 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp108*tangent_tmp184 + tangent_tmp186*tangent_tmp55 + tangent_tmp188*tangent_tmp99 + tangent_tmp36*(-tangent_tmp187 - tangent_tmp59)) + C10*(tangent_tmp178*tangent_tmp96 + tangent_tmp185*tangent_tmp99 + tangent_tmp186*tangent_tmp29)) + tangent_tmp177*tangent_tmp99;
      const s_t tangent3_5 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp113*tangent_tmp188 + tangent_tmp119*tangent_tmp184 + tangent_tmp189*tangent_tmp55 + tangent_tmp36*(-tangent_tmp190 - tangent_tmp67)) + C10*(tangent_tmp113*tangent_tmp185 + tangent_tmp178*tangent_tmp95 + tangent_tmp189*tangent_tmp29)) + tangent_tmp113*tangent_tmp177;
      const s_t tangent4_4 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(tangent_tmp193*tangent_tmp55 + s_t(2)*tangent_tmp196*tangent_tmp99 + tangent_tmp36*(tangent_tmp181 + tangent_tmp195)) + C10*(s_t(4)*tangent_tmp1*tangent_tmp192 + tangent_tmp12 + tangent_tmp193*tangent_tmp29)) + tangent_tmp191*tangent_tmp99;
      const s_t tangent4_5 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp113*tangent_tmp196 + tangent_tmp119*tangent_tmp200 + tangent_tmp198*tangent_tmp55 + tangent_tmp36*(-tangent_tmp199 - tangent_tmp82)) + C10*(tangent_tmp192*tangent_tmp95 + tangent_tmp197*tangent_tmp96 + tangent_tmp198*tangent_tmp29)) + tangent_tmp113*tangent_tmp191;
      const s_t tangent5_5 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp113*tangent_tmp203 + tangent_tmp202*tangent_tmp55 + tangent_tmp36*(tangent_tmp183 + tangent_tmp195)) + C10*(s_t(4)*gu5*tangent_tmp197 + tangent_tmp12 + tangent_tmp202*tangent_tmp29)) + tangent_tmp113*tangent_tmp201;
      const s_t tangent3_6 = iso_relaxation_gamma*(C01*(tangent_tmp141*tangent_tmp188 + tangent_tmp148*tangent_tmp184 + tangent_tmp204*tangent_tmp55 + tangent_tmp36*(-tangent_tmp205 - tangent_tmp206)) + C10*(tangent_tmp141*tangent_tmp185 + tangent_tmp142*tangent_tmp178 + tangent_tmp204*tangent_tmp29)) + tangent_tmp141*tangent_tmp177;
      const s_t tangent3_7 = iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp188 + tangent_tmp154*tangent_tmp184 + tangent_tmp209*tangent_tmp55 + tangent_tmp210 + tangent_tmp36*(s_t(4)*tangent_tmp63 + tangent_tmp85)) + C10*(tangent_tmp146*tangent_tmp178 + tangent_tmp149*tangent_tmp185 + tangent_tmp208 + tangent_tmp209*tangent_tmp29)) + tangent_tmp149*tangent_tmp177 + tangent_tmp207;
      const s_t tangent3_8 = iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp188 + tangent_tmp161*tangent_tmp184 + tangent_tmp213*tangent_tmp55 - tangent_tmp214 + tangent_tmp36*(tangent_tmp70 + s_t(4)*tangent_tmp8)) + C10*(tangent_tmp147*tangent_tmp178 + tangent_tmp156*tangent_tmp185 - tangent_tmp212 + tangent_tmp213*tangent_tmp29)) + tangent_tmp156*tangent_tmp177 - tangent_tmp211;
      const s_t tangent4_6 = iso_relaxation_gamma*(C01*(tangent_tmp141*tangent_tmp196 + tangent_tmp148*tangent_tmp200 - tangent_tmp210 + tangent_tmp216*tangent_tmp55 + tangent_tmp36*(s_t(4)*gu6*tangent_tmp1 - tangent_tmp84)) + C10*(tangent_tmp141*tangent_tmp215 + tangent_tmp142*tangent_tmp192 - tangent_tmp208 + tangent_tmp216*tangent_tmp29)) + tangent_tmp141*tangent_tmp191 - tangent_tmp207;
      const s_t tangent4_7 = iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp196 + tangent_tmp154*tangent_tmp200 + tangent_tmp217*tangent_tmp55 + tangent_tmp36*(-tangent_tmp205 - tangent_tmp218)) + C10*(tangent_tmp146*tangent_tmp192 + tangent_tmp149*tangent_tmp215 + tangent_tmp217*tangent_tmp29)) + tangent_tmp149*tangent_tmp191;
      const s_t tangent4_8 = iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp196 + tangent_tmp161*tangent_tmp200 + tangent_tmp221*tangent_tmp55 + tangent_tmp222 + tangent_tmp36*(s_t(4)*tangent_tmp1*tangent_tmp2 - tangent_tmp4)) + C10*(tangent_tmp147*tangent_tmp192 + tangent_tmp156*tangent_tmp215 + tangent_tmp220 + tangent_tmp221*tangent_tmp29)) + tangent_tmp156*tangent_tmp191 + tangent_tmp219;
      const s_t tangent5_6 = iso_relaxation_gamma*(C01*(tangent_tmp141*tangent_tmp203 + tangent_tmp148*tangent_tmp225 + tangent_tmp214 + tangent_tmp224*tangent_tmp55 + tangent_tmp36*(s_t(4)*gu5*gu6 - tangent_tmp71)) + C10*(tangent_tmp141*tangent_tmp223 + tangent_tmp142*tangent_tmp197 + tangent_tmp212 + tangent_tmp224*tangent_tmp29)) + tangent_tmp141*tangent_tmp201 + tangent_tmp211;
      const s_t tangent5_7 = iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp203 + tangent_tmp154*tangent_tmp225 - tangent_tmp222 + tangent_tmp226*tangent_tmp55 + tangent_tmp36*(s_t(4)*tangent_tmp0 + tangent_tmp5)) + C10*(tangent_tmp146*tangent_tmp197 + tangent_tmp149*tangent_tmp223 - tangent_tmp220 + tangent_tmp226*tangent_tmp29)) + tangent_tmp149*tangent_tmp201 - tangent_tmp219;
      const s_t tangent5_8 = iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp203 + tangent_tmp161*tangent_tmp225 + tangent_tmp227*tangent_tmp55 + tangent_tmp36*(-tangent_tmp206 - tangent_tmp218)) + C10*(tangent_tmp147*tangent_tmp197 + tangent_tmp156*tangent_tmp223 + tangent_tmp227*tangent_tmp29)) + tangent_tmp156*tangent_tmp201;
      const s_t tangent6_6 = iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp148*tangent_tmp233 + tangent_tmp230*tangent_tmp55 + tangent_tmp36*(tangent_tmp231 + tangent_tmp232)) + C10*(s_t(4)*gu6*tangent_tmp229 + tangent_tmp12 + tangent_tmp230*tangent_tmp29)) + tangent_tmp141*tangent_tmp228;
      const s_t tangent6_7 = iso_history_qp[3] + iso_relaxation_gamma*(C01*(tangent_tmp149*tangent_tmp236 + tangent_tmp154*tangent_tmp233 + tangent_tmp235*tangent_tmp55 + tangent_tmp36*(-tangent_tmp187 - tangent_tmp60)) + C10*(tangent_tmp146*tangent_tmp229 + tangent_tmp149*tangent_tmp234 + tangent_tmp235*tangent_tmp29)) + tangent_tmp149*tangent_tmp228;
      const s_t tangent6_8 = iso_history_qp[4] + iso_relaxation_gamma*(C01*(tangent_tmp156*tangent_tmp236 + tangent_tmp161*tangent_tmp233 + tangent_tmp237*tangent_tmp55 + tangent_tmp36*(-tangent_tmp190 - tangent_tmp66)) + C10*(tangent_tmp147*tangent_tmp229 + tangent_tmp156*tangent_tmp234 + tangent_tmp237*tangent_tmp29)) + tangent_tmp156*tangent_tmp228;
      const s_t tangent7_7 = iso_history_qp[1] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp154*tangent_tmp242 + tangent_tmp240*tangent_tmp55 + tangent_tmp36*(tangent_tmp231 + tangent_tmp241)) + C10*(s_t(4)*gu7*tangent_tmp239 + tangent_tmp12 + tangent_tmp240*tangent_tmp29)) + tangent_tmp149*tangent_tmp238;
      const s_t tangent7_8 = iso_history_qp[5] + iso_relaxation_gamma*(C01*(tangent_tmp154*tangent_tmp245 + tangent_tmp161*tangent_tmp242 + tangent_tmp244*tangent_tmp55 + tangent_tmp36*(-tangent_tmp199 - tangent_tmp81)) + C10*(tangent_tmp146*tangent_tmp243 + tangent_tmp147*tangent_tmp239 + tangent_tmp244*tangent_tmp29)) + tangent_tmp156*tangent_tmp238;
      const s_t tangent8_8 = iso_history_qp[2] + iso_relaxation_gamma*(C01*(s_t(2)*tangent_tmp161*tangent_tmp245 + tangent_tmp246*tangent_tmp55 + tangent_tmp36*(tangent_tmp232 + tangent_tmp241)) + C10*(tangent_tmp12 + s_t(4)*tangent_tmp2*tangent_tmp243 + tangent_tmp246*tangent_tmp29)) + tangent_tmp156*tangent_tmp6*(-tangent_tmp107 - tangent_tmp123);
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0 + adj_lane1*tangent0_1 + adj_lane2*tangent0_2;
      const s_t half_00_01 = adj_lane0*tangent0_1 + adj_lane1*tangent1_1 + adj_lane2*tangent1_2;
      const s_t half_00_02 = adj_lane0*tangent0_2 + adj_lane1*tangent1_2 + adj_lane2*tangent2_2;
      const s_t half_00_10 = adj_lane3*tangent0_0 + adj_lane4*tangent0_1 + adj_lane5*tangent0_2;
      const s_t half_00_11 = adj_lane3*tangent0_1 + adj_lane4*tangent1_1 + adj_lane5*tangent1_2;
      const s_t half_00_12 = adj_lane3*tangent0_2 + adj_lane4*tangent1_2 + adj_lane5*tangent2_2;
      const s_t half_00_20 = adj_lane6*tangent0_0 + adj_lane7*tangent0_1 + adj_lane8*tangent0_2;
      const s_t half_00_21 = adj_lane6*tangent0_1 + adj_lane7*tangent1_1 + adj_lane8*tangent1_2;
      const s_t half_00_22 = adj_lane6*tangent0_2 + adj_lane7*tangent1_2 + adj_lane8*tangent2_2;
      const s_t half_01_00 = adj_lane0*tangent0_3 + adj_lane1*tangent1_3 + adj_lane2*tangent2_3;
      const s_t half_01_01 = adj_lane0*tangent0_4 + adj_lane1*tangent1_4 + adj_lane2*tangent2_4;
      const s_t half_01_02 = adj_lane0*tangent0_5 + adj_lane1*tangent1_5 + adj_lane2*tangent2_5;
      const s_t half_01_10 = adj_lane3*tangent0_3 + adj_lane4*tangent1_3 + adj_lane5*tangent2_3;
      const s_t half_01_11 = adj_lane3*tangent0_4 + adj_lane4*tangent1_4 + adj_lane5*tangent2_4;
      const s_t half_01_12 = adj_lane3*tangent0_5 + adj_lane4*tangent1_5 + adj_lane5*tangent2_5;
      const s_t half_01_20 = adj_lane6*tangent0_3 + adj_lane7*tangent1_3 + adj_lane8*tangent2_3;
      const s_t half_01_21 = adj_lane6*tangent0_4 + adj_lane7*tangent1_4 + adj_lane8*tangent2_4;
      const s_t half_01_22 = adj_lane6*tangent0_5 + adj_lane7*tangent1_5 + adj_lane8*tangent2_5;
      const s_t half_02_00 = adj_lane0*tangent0_6 + adj_lane1*tangent1_6 + adj_lane2*tangent2_6;
      const s_t half_02_01 = adj_lane0*tangent0_7 + adj_lane1*tangent1_7 + adj_lane2*tangent2_7;
      const s_t half_02_02 = adj_lane0*tangent0_8 + adj_lane1*tangent1_8 + adj_lane2*tangent2_8;
      const s_t half_02_10 = adj_lane3*tangent0_6 + adj_lane4*tangent1_6 + adj_lane5*tangent2_6;
      const s_t half_02_11 = adj_lane3*tangent0_7 + adj_lane4*tangent1_7 + adj_lane5*tangent2_7;
      const s_t half_02_12 = adj_lane3*tangent0_8 + adj_lane4*tangent1_8 + adj_lane5*tangent2_8;
      const s_t half_02_20 = adj_lane6*tangent0_6 + adj_lane7*tangent1_6 + adj_lane8*tangent2_6;
      const s_t half_02_21 = adj_lane6*tangent0_7 + adj_lane7*tangent1_7 + adj_lane8*tangent2_7;
      const s_t half_02_22 = adj_lane6*tangent0_8 + adj_lane7*tangent1_8 + adj_lane8*tangent2_8;
      const s_t half_11_00 = adj_lane0*tangent3_3 + adj_lane1*tangent3_4 + adj_lane2*tangent3_5;
      const s_t half_11_01 = adj_lane0*tangent3_4 + adj_lane1*tangent4_4 + adj_lane2*tangent4_5;
      const s_t half_11_02 = adj_lane0*tangent3_5 + adj_lane1*tangent4_5 + adj_lane2*tangent5_5;
      const s_t half_11_10 = adj_lane3*tangent3_3 + adj_lane4*tangent3_4 + adj_lane5*tangent3_5;
      const s_t half_11_11 = adj_lane3*tangent3_4 + adj_lane4*tangent4_4 + adj_lane5*tangent4_5;
      const s_t half_11_12 = adj_lane3*tangent3_5 + adj_lane4*tangent4_5 + adj_lane5*tangent5_5;
      const s_t half_11_20 = adj_lane6*tangent3_3 + adj_lane7*tangent3_4 + adj_lane8*tangent3_5;
      const s_t half_11_21 = adj_lane6*tangent3_4 + adj_lane7*tangent4_4 + adj_lane8*tangent4_5;
      const s_t half_11_22 = adj_lane6*tangent3_5 + adj_lane7*tangent4_5 + adj_lane8*tangent5_5;
      const s_t half_12_00 = adj_lane0*tangent3_6 + adj_lane1*tangent4_6 + adj_lane2*tangent5_6;
      const s_t half_12_01 = adj_lane0*tangent3_7 + adj_lane1*tangent4_7 + adj_lane2*tangent5_7;
      const s_t half_12_02 = adj_lane0*tangent3_8 + adj_lane1*tangent4_8 + adj_lane2*tangent5_8;
      const s_t half_12_10 = adj_lane3*tangent3_6 + adj_lane4*tangent4_6 + adj_lane5*tangent5_6;
      const s_t half_12_11 = adj_lane3*tangent3_7 + adj_lane4*tangent4_7 + adj_lane5*tangent5_7;
      const s_t half_12_12 = adj_lane3*tangent3_8 + adj_lane4*tangent4_8 + adj_lane5*tangent5_8;
      const s_t half_12_20 = adj_lane6*tangent3_6 + adj_lane7*tangent4_6 + adj_lane8*tangent5_6;
      const s_t half_12_21 = adj_lane6*tangent3_7 + adj_lane7*tangent4_7 + adj_lane8*tangent5_7;
      const s_t half_12_22 = adj_lane6*tangent3_8 + adj_lane7*tangent4_8 + adj_lane8*tangent5_8;
      const s_t half_22_00 = adj_lane0*tangent6_6 + adj_lane1*tangent6_7 + adj_lane2*tangent6_8;
      const s_t half_22_01 = adj_lane0*tangent6_7 + adj_lane1*tangent7_7 + adj_lane2*tangent7_8;
      const s_t half_22_02 = adj_lane0*tangent6_8 + adj_lane1*tangent7_8 + adj_lane2*tangent8_8;
      const s_t half_22_10 = adj_lane3*tangent6_6 + adj_lane4*tangent6_7 + adj_lane5*tangent6_8;
      const s_t half_22_11 = adj_lane3*tangent6_7 + adj_lane4*tangent7_7 + adj_lane5*tangent7_8;
      const s_t half_22_12 = adj_lane3*tangent6_8 + adj_lane4*tangent7_8 + adj_lane5*tangent8_8;
      const s_t half_22_20 = adj_lane6*tangent6_6 + adj_lane7*tangent6_7 + adj_lane8*tangent6_8;
      const s_t half_22_21 = adj_lane6*tangent6_7 + adj_lane7*tangent7_7 + adj_lane8*tangent7_8;
      const s_t half_22_22 = adj_lane6*tangent6_8 + adj_lane7*tangent7_8 + adj_lane8*tangent8_8;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      to[1][lane] = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      to[2][lane] = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      to[3][lane] = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      to[4][lane] = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      to[5][lane] = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
      to[6][lane] = weight1 * (adj_lane0*half_01_00 + adj_lane1*half_01_01 + adj_lane2*half_01_02);
      to[7][lane] = weight1 * (adj_lane0*half_01_10 + adj_lane1*half_01_11 + adj_lane2*half_01_12 + adj_lane3*half_01_00 + adj_lane4*half_01_01 + adj_lane5*half_01_02);
      to[8][lane] = weight1 * (adj_lane0*half_01_20 + adj_lane1*half_01_21 + adj_lane2*half_01_22 + adj_lane6*half_01_00 + adj_lane7*half_01_01 + adj_lane8*half_01_02);
      to[9][lane] = weight1 * (adj_lane3*half_01_10 + adj_lane4*half_01_11 + adj_lane5*half_01_12);
      to[10][lane] = weight1 * (adj_lane3*half_01_20 + adj_lane4*half_01_21 + adj_lane5*half_01_22 + adj_lane6*half_01_10 + adj_lane7*half_01_11 + adj_lane8*half_01_12);
      to[11][lane] = weight1 * (adj_lane6*half_01_20 + adj_lane7*half_01_21 + adj_lane8*half_01_22);
      to[12][lane] = weight1 * (adj_lane0*half_02_00 + adj_lane1*half_02_01 + adj_lane2*half_02_02);
      to[13][lane] = weight1 * (adj_lane0*half_02_10 + adj_lane1*half_02_11 + adj_lane2*half_02_12 + adj_lane3*half_02_00 + adj_lane4*half_02_01 + adj_lane5*half_02_02);
      to[14][lane] = weight1 * (adj_lane0*half_02_20 + adj_lane1*half_02_21 + adj_lane2*half_02_22 + adj_lane6*half_02_00 + adj_lane7*half_02_01 + adj_lane8*half_02_02);
      to[15][lane] = weight1 * (adj_lane3*half_02_10 + adj_lane4*half_02_11 + adj_lane5*half_02_12);
      to[16][lane] = weight1 * (adj_lane3*half_02_20 + adj_lane4*half_02_21 + adj_lane5*half_02_22 + adj_lane6*half_02_10 + adj_lane7*half_02_11 + adj_lane8*half_02_12);
      to[17][lane] = weight1 * (adj_lane6*half_02_20 + adj_lane7*half_02_21 + adj_lane8*half_02_22);
      to[18][lane] = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01 + adj_lane2*half_11_02);
      to[19][lane] = weight2 * (adj_lane3*half_11_00 + adj_lane4*half_11_01 + adj_lane5*half_11_02);
      to[20][lane] = weight2 * (adj_lane6*half_11_00 + adj_lane7*half_11_01 + adj_lane8*half_11_02);
      to[21][lane] = weight1 * (adj_lane3*half_11_10 + adj_lane4*half_11_11 + adj_lane5*half_11_12);
      to[22][lane] = weight2 * (adj_lane6*half_11_10 + adj_lane7*half_11_11 + adj_lane8*half_11_12);
      to[23][lane] = weight1 * (adj_lane6*half_11_20 + adj_lane7*half_11_21 + adj_lane8*half_11_22);
      to[24][lane] = weight1 * (adj_lane0*half_12_00 + adj_lane1*half_12_01 + adj_lane2*half_12_02);
      to[25][lane] = weight1 * (adj_lane0*half_12_10 + adj_lane1*half_12_11 + adj_lane2*half_12_12 + adj_lane3*half_12_00 + adj_lane4*half_12_01 + adj_lane5*half_12_02);
      to[26][lane] = weight1 * (adj_lane0*half_12_20 + adj_lane1*half_12_21 + adj_lane2*half_12_22 + adj_lane6*half_12_00 + adj_lane7*half_12_01 + adj_lane8*half_12_02);
      to[27][lane] = weight1 * (adj_lane3*half_12_10 + adj_lane4*half_12_11 + adj_lane5*half_12_12);
      to[28][lane] = weight1 * (adj_lane3*half_12_20 + adj_lane4*half_12_21 + adj_lane5*half_12_22 + adj_lane6*half_12_10 + adj_lane7*half_12_11 + adj_lane8*half_12_12);
      to[29][lane] = weight1 * (adj_lane6*half_12_20 + adj_lane7*half_12_21 + adj_lane8*half_12_22);
      to[30][lane] = weight1 * (adj_lane0*half_22_00 + adj_lane1*half_22_01 + adj_lane2*half_22_02);
      to[31][lane] = weight2 * (adj_lane3*half_22_00 + adj_lane4*half_22_01 + adj_lane5*half_22_02);
      to[32][lane] = weight2 * (adj_lane6*half_22_00 + adj_lane7*half_22_01 + adj_lane8*half_22_02);
      to[33][lane] = weight1 * (adj_lane3*half_22_10 + adj_lane4*half_22_11 + adj_lane5*half_22_12);
      to[34][lane] = weight2 * (adj_lane6*half_22_10 + adj_lane7*half_22_11 + adj_lane8*half_22_12);
      to[35][lane] = weight1 * (adj_lane6*half_22_20 + adj_lane7*half_22_21 + adj_lane8*half_22_22);
    }
  }
  tensor_diagonal_3d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

} // namespace codegen
} // namespace sfem

#endif
