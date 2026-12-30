#ifndef NEOHOOKEAN_OGDEN_D3_TENSOR_PRODUCT_HESSIAN_HPP
#define NEOHOOKEAN_OGDEN_D3_TENSOR_PRODUCT_HESSIAN_HPP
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
static SFEM_INLINE void neohookean_ogden_d3_tensor_product_direct_hessian_tensor_product_element_matrix(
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
    const s_t lmbda,
    const s_t mu,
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
    const s_t weak_hess_tmp3 = weak_hess_tmp0 - weak_hess_tmp1*weak_hess_tmp2;
    const s_t weak_hess_tmp4 = -weak_hess_tmp3;
    const s_t weak_hess_tmp5 = gu1*gu3;
    const s_t weak_hess_tmp6 = gu2*gu6;
    const s_t weak_hess_tmp7 = gu0 + s_t(1);
    const s_t weak_hess_tmp8 = gu1*gu5*gu6 + gu2*gu3*gu7 - weak_hess_tmp0*weak_hess_tmp7 + weak_hess_tmp1*weak_hess_tmp2*weak_hess_tmp7 - weak_hess_tmp1*weak_hess_tmp6 - weak_hess_tmp2*weak_hess_tmp5;
    const s_t weak_hess_tmp9 = pow_m2(weak_hess_tmp8);
    const s_t weak_hess_tmp10 = lmbda*weak_hess_tmp9;
    const s_t weak_hess_tmp11 = mu*weak_hess_tmp9;
    const s_t weak_hess_tmp12 = weak_hess_tmp3*weak_hess_tmp4;
    const s_t weak_hess_tmp13 = gu0*gu4;
    const s_t weak_hess_tmp14 = gu3*gu7;
    const s_t weak_hess_tmp15 = sfem_log1p_scalar(gu0*gu8 - gu0*weak_hess_tmp0 + gu0 + gu1*gu5*gu6 + gu2*weak_hess_tmp14 + gu4*gu8 - gu4*weak_hess_tmp6 + gu4 + gu8*weak_hess_tmp13 - gu8*weak_hess_tmp5 + gu8 - weak_hess_tmp0 + weak_hess_tmp13 - weak_hess_tmp5 - weak_hess_tmp6);
    const s_t weak_hess_tmp16 = weak_hess_tmp10*weak_hess_tmp15;
    const s_t weak_hess_tmp17 = gu3*weak_hess_tmp2 - gu5*gu6;
    const s_t weak_hess_tmp18 = -weak_hess_tmp17;
    const s_t weak_hess_tmp19 = weak_hess_tmp10*weak_hess_tmp4;
    const s_t weak_hess_tmp20 = weak_hess_tmp11*weak_hess_tmp4;
    const s_t weak_hess_tmp21 = weak_hess_tmp15*weak_hess_tmp19;
    const s_t weak_hess_tmp22 = -gu6*weak_hess_tmp1 + weak_hess_tmp14;
    const s_t weak_hess_tmp23 = -weak_hess_tmp22;
    const s_t weak_hess_tmp24 = gu1*weak_hess_tmp2 - gu2*gu7;
    const s_t weak_hess_tmp25 = -weak_hess_tmp24;
    const s_t weak_hess_tmp26 = pow_m1(weak_hess_tmp8);
    const s_t weak_hess_tmp27 = mu*weak_hess_tmp26;
    const s_t weak_hess_tmp28 = weak_hess_tmp2*weak_hess_tmp27;
    const s_t weak_hess_tmp29 = -weak_hess_tmp2*weak_hess_tmp7 + weak_hess_tmp6;
    const s_t weak_hess_tmp30 = -weak_hess_tmp29;
    const s_t weak_hess_tmp31 = lmbda*weak_hess_tmp15*weak_hess_tmp26;
    const s_t weak_hess_tmp32 = weak_hess_tmp2*weak_hess_tmp31;
    const s_t weak_hess_tmp33 = gu7*weak_hess_tmp27;
    const s_t weak_hess_tmp34 = gu1*gu6 - gu7*weak_hess_tmp7;
    const s_t weak_hess_tmp35 = -weak_hess_tmp34;
    const s_t weak_hess_tmp36 = gu7*weak_hess_tmp31;
    const s_t weak_hess_tmp37 = gu1*gu5 - gu2*weak_hess_tmp1;
    const s_t weak_hess_tmp38 = -weak_hess_tmp37;
    const s_t weak_hess_tmp39 = gu5*weak_hess_tmp27;
    const s_t weak_hess_tmp40 = gu2*gu3 - gu5*weak_hess_tmp7;
    const s_t weak_hess_tmp41 = -weak_hess_tmp40;
    const s_t weak_hess_tmp42 = gu5*weak_hess_tmp31;
    const s_t weak_hess_tmp43 = weak_hess_tmp1*weak_hess_tmp27;
    const s_t weak_hess_tmp44 = -weak_hess_tmp1*weak_hess_tmp7 + weak_hess_tmp5;
    const s_t weak_hess_tmp45 = -weak_hess_tmp44;
    const s_t weak_hess_tmp46 = weak_hess_tmp1*weak_hess_tmp31;
    const s_t weak_hess_tmp47 = weak_hess_tmp11*weak_hess_tmp18;
    const s_t weak_hess_tmp48 = weak_hess_tmp10*weak_hess_tmp18;
    const s_t weak_hess_tmp49 = weak_hess_tmp15*weak_hess_tmp48;
    const s_t weak_hess_tmp50 = gu6*weak_hess_tmp27;
    const s_t weak_hess_tmp51 = gu6*weak_hess_tmp31;
    const s_t weak_hess_tmp52 = gu3*weak_hess_tmp27;
    const s_t weak_hess_tmp53 = gu3*weak_hess_tmp31;
    const s_t weak_hess_tmp54 = weak_hess_tmp11*weak_hess_tmp22;
    const s_t weak_hess_tmp55 = weak_hess_tmp10*weak_hess_tmp22;
    const s_t weak_hess_tmp56 = weak_hess_tmp15*weak_hess_tmp55;
    const s_t weak_hess_tmp57 = weak_hess_tmp11*weak_hess_tmp25;
    const s_t weak_hess_tmp58 = weak_hess_tmp10*weak_hess_tmp25;
    const s_t weak_hess_tmp59 = weak_hess_tmp15*weak_hess_tmp58;
    const s_t weak_hess_tmp60 = gu2*weak_hess_tmp27;
    const s_t weak_hess_tmp61 = gu2*weak_hess_tmp31;
    const s_t weak_hess_tmp62 = gu1*weak_hess_tmp27;
    const s_t weak_hess_tmp63 = gu1*weak_hess_tmp31;
    const s_t weak_hess_tmp64 = weak_hess_tmp11*weak_hess_tmp30;
    const s_t weak_hess_tmp65 = weak_hess_tmp10*weak_hess_tmp30;
    const s_t weak_hess_tmp66 = weak_hess_tmp15*weak_hess_tmp65;
    const s_t weak_hess_tmp67 = weak_hess_tmp27*weak_hess_tmp7;
    const s_t weak_hess_tmp68 = weak_hess_tmp31*weak_hess_tmp7;
    const s_t weak_hess_tmp69 = weak_hess_tmp11*weak_hess_tmp34;
    const s_t weak_hess_tmp70 = weak_hess_tmp10*weak_hess_tmp34;
    const s_t weak_hess_tmp71 = weak_hess_tmp15*weak_hess_tmp70;
    const s_t weak_hess_tmp72 = weak_hess_tmp11*weak_hess_tmp37;
    const s_t weak_hess_tmp73 = weak_hess_tmp10*weak_hess_tmp37;
    const s_t weak_hess_tmp74 = weak_hess_tmp15*weak_hess_tmp73;
    const s_t weak_hess_tmp75 = weak_hess_tmp11*weak_hess_tmp40;
    const s_t weak_hess_tmp76 = weak_hess_tmp10*weak_hess_tmp40;
    const s_t weak_hess_tmp77 = weak_hess_tmp15*weak_hess_tmp76;
    const s_t weak_hess_tmp78 = weak_hess_tmp44*weak_hess_tmp45;
    D[0] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp4) - weak_hess_tmp11*weak_hess_tmp12 + weak_hess_tmp12*weak_hess_tmp16;
    D[1] = -weak_hess_tmp17*weak_hess_tmp20 + weak_hess_tmp17*weak_hess_tmp21 + weak_hess_tmp18*weak_hess_tmp19;
    D[2] = weak_hess_tmp19*weak_hess_tmp22 - weak_hess_tmp20*weak_hess_tmp23 + weak_hess_tmp21*weak_hess_tmp23;
    D[3] = weak_hess_tmp19*weak_hess_tmp25 - weak_hess_tmp20*weak_hess_tmp24 + weak_hess_tmp21*weak_hess_tmp24;
    D[4] = weak_hess_tmp19*weak_hess_tmp30 - weak_hess_tmp20*weak_hess_tmp29 + weak_hess_tmp21*weak_hess_tmp29 - weak_hess_tmp28 + weak_hess_tmp32;
    D[5] = weak_hess_tmp19*weak_hess_tmp34 - weak_hess_tmp20*weak_hess_tmp35 + weak_hess_tmp21*weak_hess_tmp35 + weak_hess_tmp33 - weak_hess_tmp36;
    D[6] = weak_hess_tmp19*weak_hess_tmp37 - weak_hess_tmp20*weak_hess_tmp38 + weak_hess_tmp21*weak_hess_tmp38;
    D[7] = weak_hess_tmp19*weak_hess_tmp40 - weak_hess_tmp20*weak_hess_tmp41 + weak_hess_tmp21*weak_hess_tmp41 + weak_hess_tmp39 - weak_hess_tmp42;
    D[8] = weak_hess_tmp19*weak_hess_tmp45 - weak_hess_tmp20*weak_hess_tmp44 + weak_hess_tmp21*weak_hess_tmp44 - weak_hess_tmp43 + weak_hess_tmp46;
    D[10] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp18) - weak_hess_tmp17*weak_hess_tmp47 + weak_hess_tmp17*weak_hess_tmp49;
    D[11] = weak_hess_tmp22*weak_hess_tmp48 - weak_hess_tmp23*weak_hess_tmp47 + weak_hess_tmp23*weak_hess_tmp49;
    D[12] = -weak_hess_tmp24*weak_hess_tmp47 + weak_hess_tmp24*weak_hess_tmp49 + weak_hess_tmp25*weak_hess_tmp48 + weak_hess_tmp28 - weak_hess_tmp32;
    D[13] = -weak_hess_tmp29*weak_hess_tmp47 + weak_hess_tmp29*weak_hess_tmp49 + weak_hess_tmp30*weak_hess_tmp48;
    D[14] = weak_hess_tmp34*weak_hess_tmp48 - weak_hess_tmp35*weak_hess_tmp47 + weak_hess_tmp35*weak_hess_tmp49 - weak_hess_tmp50 + weak_hess_tmp51;
    D[15] = weak_hess_tmp37*weak_hess_tmp48 - weak_hess_tmp38*weak_hess_tmp47 + weak_hess_tmp38*weak_hess_tmp49 - weak_hess_tmp39 + weak_hess_tmp42;
    D[16] = weak_hess_tmp40*weak_hess_tmp48 - weak_hess_tmp41*weak_hess_tmp47 + weak_hess_tmp41*weak_hess_tmp49;
    D[17] = -weak_hess_tmp44*weak_hess_tmp47 + weak_hess_tmp44*weak_hess_tmp49 + weak_hess_tmp45*weak_hess_tmp48 + weak_hess_tmp52 - weak_hess_tmp53;
    D[20] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp22) - weak_hess_tmp23*weak_hess_tmp54 + weak_hess_tmp23*weak_hess_tmp56;
    D[21] = -weak_hess_tmp24*weak_hess_tmp54 + weak_hess_tmp24*weak_hess_tmp56 + weak_hess_tmp25*weak_hess_tmp55 - weak_hess_tmp33 + weak_hess_tmp36;
    D[22] = -weak_hess_tmp29*weak_hess_tmp54 + weak_hess_tmp29*weak_hess_tmp56 + weak_hess_tmp30*weak_hess_tmp55 + weak_hess_tmp50 - weak_hess_tmp51;
    D[23] = weak_hess_tmp34*weak_hess_tmp55 - weak_hess_tmp35*weak_hess_tmp54 + weak_hess_tmp35*weak_hess_tmp56;
    D[24] = weak_hess_tmp37*weak_hess_tmp55 - weak_hess_tmp38*weak_hess_tmp54 + weak_hess_tmp38*weak_hess_tmp56 + weak_hess_tmp43 - weak_hess_tmp46;
    D[25] = weak_hess_tmp40*weak_hess_tmp55 - weak_hess_tmp41*weak_hess_tmp54 + weak_hess_tmp41*weak_hess_tmp56 - weak_hess_tmp52 + weak_hess_tmp53;
    D[26] = -weak_hess_tmp44*weak_hess_tmp54 + weak_hess_tmp44*weak_hess_tmp56 + weak_hess_tmp45*weak_hess_tmp55;
    D[30] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp25) - weak_hess_tmp24*weak_hess_tmp57 + weak_hess_tmp24*weak_hess_tmp59;
    D[31] = -weak_hess_tmp29*weak_hess_tmp57 + weak_hess_tmp29*weak_hess_tmp59 + weak_hess_tmp30*weak_hess_tmp58;
    D[32] = weak_hess_tmp34*weak_hess_tmp58 - weak_hess_tmp35*weak_hess_tmp57 + weak_hess_tmp35*weak_hess_tmp59;
    D[33] = weak_hess_tmp37*weak_hess_tmp58 - weak_hess_tmp38*weak_hess_tmp57 + weak_hess_tmp38*weak_hess_tmp59;
    D[34] = weak_hess_tmp40*weak_hess_tmp58 - weak_hess_tmp41*weak_hess_tmp57 + weak_hess_tmp41*weak_hess_tmp59 - weak_hess_tmp60 + weak_hess_tmp61;
    D[35] = -weak_hess_tmp44*weak_hess_tmp57 + weak_hess_tmp44*weak_hess_tmp59 + weak_hess_tmp45*weak_hess_tmp58 + weak_hess_tmp62 - weak_hess_tmp63;
    D[40] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp30) - weak_hess_tmp29*weak_hess_tmp64 + weak_hess_tmp29*weak_hess_tmp66;
    D[41] = weak_hess_tmp34*weak_hess_tmp65 - weak_hess_tmp35*weak_hess_tmp64 + weak_hess_tmp35*weak_hess_tmp66;
    D[42] = weak_hess_tmp37*weak_hess_tmp65 - weak_hess_tmp38*weak_hess_tmp64 + weak_hess_tmp38*weak_hess_tmp66 + weak_hess_tmp60 - weak_hess_tmp61;
    D[43] = weak_hess_tmp40*weak_hess_tmp65 - weak_hess_tmp41*weak_hess_tmp64 + weak_hess_tmp41*weak_hess_tmp66;
    D[44] = -weak_hess_tmp44*weak_hess_tmp64 + weak_hess_tmp44*weak_hess_tmp66 + weak_hess_tmp45*weak_hess_tmp65 - weak_hess_tmp67 + weak_hess_tmp68;
    D[50] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp34) - weak_hess_tmp35*weak_hess_tmp69 + weak_hess_tmp35*weak_hess_tmp71;
    D[51] = weak_hess_tmp37*weak_hess_tmp70 - weak_hess_tmp38*weak_hess_tmp69 + weak_hess_tmp38*weak_hess_tmp71 - weak_hess_tmp62 + weak_hess_tmp63;
    D[52] = weak_hess_tmp40*weak_hess_tmp70 - weak_hess_tmp41*weak_hess_tmp69 + weak_hess_tmp41*weak_hess_tmp71 + weak_hess_tmp67 - weak_hess_tmp68;
    D[53] = -weak_hess_tmp44*weak_hess_tmp69 + weak_hess_tmp44*weak_hess_tmp71 + weak_hess_tmp45*weak_hess_tmp70;
    D[60] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp37) - weak_hess_tmp38*weak_hess_tmp72 + weak_hess_tmp38*weak_hess_tmp74;
    D[61] = weak_hess_tmp40*weak_hess_tmp73 - weak_hess_tmp41*weak_hess_tmp72 + weak_hess_tmp41*weak_hess_tmp74;
    D[62] = -weak_hess_tmp44*weak_hess_tmp72 + weak_hess_tmp44*weak_hess_tmp74 + weak_hess_tmp45*weak_hess_tmp73;
    D[70] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp40) - weak_hess_tmp41*weak_hess_tmp75 + weak_hess_tmp41*weak_hess_tmp77;
    D[71] = -weak_hess_tmp44*weak_hess_tmp75 + weak_hess_tmp44*weak_hess_tmp77 + weak_hess_tmp45*weak_hess_tmp76;
    D[80] = mu + weak_hess_tmp10*pow_2(weak_hess_tmp45) - weak_hess_tmp11*weak_hess_tmp78 + weak_hess_tmp16*weak_hess_tmp78;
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
static SFEM_INLINE void neohookean_ogden_d3_tensor_product_hessian_diag_block(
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
        const s_t lmbda,
        const s_t mu,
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
      const s_t tangent_tmp3 = tangent_tmp0 - tangent_tmp1*tangent_tmp2;
      const s_t tangent_tmp4 = -tangent_tmp3;
      const s_t tangent_tmp5 = gu1*gu3;
      const s_t tangent_tmp6 = gu2*gu6;
      const s_t tangent_tmp7 = gu0 + s_t(1);
      const s_t tangent_tmp8 = pow_m2(gu1*gu5*gu6 + gu2*gu3*gu7 - tangent_tmp0*tangent_tmp7 + tangent_tmp1*tangent_tmp2*tangent_tmp7 - tangent_tmp1*tangent_tmp6 - tangent_tmp2*tangent_tmp5);
      const s_t tangent_tmp9 = lmbda*tangent_tmp8;
      const s_t tangent_tmp10 = mu*tangent_tmp8;
      const s_t tangent_tmp11 = tangent_tmp3*tangent_tmp4;
      const s_t tangent_tmp12 = gu0*gu4;
      const s_t tangent_tmp13 = gu3*gu7;
      const s_t tangent_tmp14 = sfem_log1p(gu0*gu8 - gu0*tangent_tmp0 + gu0 + gu1*gu5*gu6 + gu2*tangent_tmp13 + gu4*gu8 - gu4*tangent_tmp6 + gu4 + gu8*tangent_tmp12 - gu8*tangent_tmp5 + gu8 - tangent_tmp0 + tangent_tmp12 - tangent_tmp5 - tangent_tmp6);
      const s_t tangent_tmp15 = tangent_tmp14*tangent_tmp9;
      const s_t tangent_tmp16 = gu3*tangent_tmp2 - gu5*gu6;
      const s_t tangent_tmp17 = -tangent_tmp16;
      const s_t tangent_tmp18 = tangent_tmp4*tangent_tmp9;
      const s_t tangent_tmp19 = tangent_tmp10*tangent_tmp4;
      const s_t tangent_tmp20 = tangent_tmp14*tangent_tmp18;
      const s_t tangent_tmp21 = -gu6*tangent_tmp1 + tangent_tmp13;
      const s_t tangent_tmp22 = -tangent_tmp21;
      const s_t tangent_tmp23 = tangent_tmp10*tangent_tmp17;
      const s_t tangent_tmp24 = tangent_tmp17*tangent_tmp9;
      const s_t tangent_tmp25 = tangent_tmp14*tangent_tmp24;
      const s_t tangent_tmp26 = tangent_tmp21*tangent_tmp22;
      const s_t tangent_tmp27 = gu1*tangent_tmp2 - gu2*gu7;
      const s_t tangent_tmp28 = -tangent_tmp27;
      const s_t tangent_tmp29 = tangent_tmp10*tangent_tmp28;
      const s_t tangent_tmp30 = tangent_tmp28*tangent_tmp9;
      const s_t tangent_tmp31 = tangent_tmp14*tangent_tmp30;
      const s_t tangent_tmp32 = -tangent_tmp2*tangent_tmp7 + tangent_tmp6;
      const s_t tangent_tmp33 = -tangent_tmp32;
      const s_t tangent_tmp34 = gu1*gu6 - gu7*tangent_tmp7;
      const s_t tangent_tmp35 = -tangent_tmp34;
      const s_t tangent_tmp36 = tangent_tmp10*tangent_tmp33;
      const s_t tangent_tmp37 = tangent_tmp33*tangent_tmp9;
      const s_t tangent_tmp38 = tangent_tmp14*tangent_tmp37;
      const s_t tangent_tmp39 = tangent_tmp34*tangent_tmp35;
      const s_t tangent_tmp40 = gu1*gu5 - gu2*tangent_tmp1;
      const s_t tangent_tmp41 = -tangent_tmp40;
      const s_t tangent_tmp42 = tangent_tmp10*tangent_tmp40;
      const s_t tangent_tmp43 = tangent_tmp40*tangent_tmp9;
      const s_t tangent_tmp44 = tangent_tmp14*tangent_tmp43;
      const s_t tangent_tmp45 = gu2*gu3 - gu5*tangent_tmp7;
      const s_t tangent_tmp46 = -tangent_tmp45;
      const s_t tangent_tmp47 = -tangent_tmp1*tangent_tmp7 + tangent_tmp5;
      const s_t tangent_tmp48 = -tangent_tmp47;
      const s_t tangent_tmp49 = tangent_tmp10*tangent_tmp45;
      const s_t tangent_tmp50 = tangent_tmp45*tangent_tmp9;
      const s_t tangent_tmp51 = tangent_tmp14*tangent_tmp50;
      const s_t tangent_tmp52 = tangent_tmp47*tangent_tmp48;
      const s_t tangent0_0 = mu - tangent_tmp10*tangent_tmp11 + tangent_tmp11*tangent_tmp15 + pow_2(tangent_tmp4)*tangent_tmp9;
      const s_t tangent0_1 = -tangent_tmp16*tangent_tmp19 + tangent_tmp16*tangent_tmp20 + tangent_tmp17*tangent_tmp18;
      const s_t tangent0_2 = tangent_tmp18*tangent_tmp21 - tangent_tmp19*tangent_tmp22 + tangent_tmp20*tangent_tmp22;
      const s_t tangent1_1 = mu - tangent_tmp16*tangent_tmp23 + tangent_tmp16*tangent_tmp25 + pow_2(tangent_tmp17)*tangent_tmp9;
      const s_t tangent1_2 = tangent_tmp21*tangent_tmp24 - tangent_tmp22*tangent_tmp23 + tangent_tmp22*tangent_tmp25;
      const s_t tangent2_2 = mu - tangent_tmp10*tangent_tmp26 + tangent_tmp15*tangent_tmp26 + pow_2(tangent_tmp21)*tangent_tmp9;
      const s_t tangent3_3 = mu - tangent_tmp27*tangent_tmp29 + tangent_tmp27*tangent_tmp31 + pow_2(tangent_tmp28)*tangent_tmp9;
      const s_t tangent3_4 = -tangent_tmp29*tangent_tmp32 + tangent_tmp30*tangent_tmp33 + tangent_tmp31*tangent_tmp32;
      const s_t tangent3_5 = -tangent_tmp29*tangent_tmp35 + tangent_tmp30*tangent_tmp34 + tangent_tmp31*tangent_tmp35;
      const s_t tangent4_4 = mu - tangent_tmp32*tangent_tmp36 + tangent_tmp32*tangent_tmp38 + pow_2(tangent_tmp33)*tangent_tmp9;
      const s_t tangent4_5 = tangent_tmp34*tangent_tmp37 - tangent_tmp35*tangent_tmp36 + tangent_tmp35*tangent_tmp38;
      const s_t tangent5_5 = mu - tangent_tmp10*tangent_tmp39 + tangent_tmp15*tangent_tmp39 + pow_2(tangent_tmp34)*tangent_tmp9;
      const s_t tangent6_6 = mu + pow_2(tangent_tmp40)*tangent_tmp9 - tangent_tmp41*tangent_tmp42 + tangent_tmp41*tangent_tmp44;
      const s_t tangent6_7 = -tangent_tmp42*tangent_tmp46 + tangent_tmp43*tangent_tmp45 + tangent_tmp44*tangent_tmp46;
      const s_t tangent6_8 = -tangent_tmp42*tangent_tmp47 + tangent_tmp43*tangent_tmp48 + tangent_tmp44*tangent_tmp47;
      const s_t tangent7_7 = mu + pow_2(tangent_tmp45)*tangent_tmp9 - tangent_tmp46*tangent_tmp49 + tangent_tmp46*tangent_tmp51;
      const s_t tangent7_8 = -tangent_tmp47*tangent_tmp49 + tangent_tmp47*tangent_tmp51 + tangent_tmp48*tangent_tmp50;
      const s_t tangent8_8 = mu - tangent_tmp10*tangent_tmp52 + tangent_tmp15*tangent_tmp52 + pow_2(tangent_tmp48)*tangent_tmp9;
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
static SFEM_INLINE void neohookean_ogden_d3_tensor_product_hessian_block_diag_sym_block(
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
        const s_t lmbda,
        const s_t mu,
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
      const s_t tangent_tmp3 = tangent_tmp0 - tangent_tmp1*tangent_tmp2;
      const s_t tangent_tmp4 = -tangent_tmp3;
      const s_t tangent_tmp5 = gu1*gu3;
      const s_t tangent_tmp6 = gu2*gu6;
      const s_t tangent_tmp7 = gu0 + s_t(1);
      const s_t tangent_tmp8 = gu1*gu5*gu6 + gu2*gu3*gu7 - tangent_tmp0*tangent_tmp7 + tangent_tmp1*tangent_tmp2*tangent_tmp7 - tangent_tmp1*tangent_tmp6 - tangent_tmp2*tangent_tmp5;
      const s_t tangent_tmp9 = pow_m2(tangent_tmp8);
      const s_t tangent_tmp10 = lmbda*tangent_tmp9;
      const s_t tangent_tmp11 = mu*tangent_tmp9;
      const s_t tangent_tmp12 = tangent_tmp3*tangent_tmp4;
      const s_t tangent_tmp13 = gu0*gu4;
      const s_t tangent_tmp14 = gu3*gu7;
      const s_t tangent_tmp15 = sfem_log1p(gu0*gu8 - gu0*tangent_tmp0 + gu0 + gu1*gu5*gu6 + gu2*tangent_tmp14 + gu4*gu8 - gu4*tangent_tmp6 + gu4 + gu8*tangent_tmp13 - gu8*tangent_tmp5 + gu8 - tangent_tmp0 + tangent_tmp13 - tangent_tmp5 - tangent_tmp6);
      const s_t tangent_tmp16 = tangent_tmp10*tangent_tmp15;
      const s_t tangent_tmp17 = gu3*tangent_tmp2 - gu5*gu6;
      const s_t tangent_tmp18 = -tangent_tmp17;
      const s_t tangent_tmp19 = tangent_tmp10*tangent_tmp4;
      const s_t tangent_tmp20 = tangent_tmp11*tangent_tmp4;
      const s_t tangent_tmp21 = tangent_tmp15*tangent_tmp19;
      const s_t tangent_tmp22 = -gu6*tangent_tmp1 + tangent_tmp14;
      const s_t tangent_tmp23 = -tangent_tmp22;
      const s_t tangent_tmp24 = tangent_tmp11*tangent_tmp18;
      const s_t tangent_tmp25 = tangent_tmp10*tangent_tmp18;
      const s_t tangent_tmp26 = tangent_tmp15*tangent_tmp25;
      const s_t tangent_tmp27 = tangent_tmp11*tangent_tmp22;
      const s_t tangent_tmp28 = tangent_tmp10*tangent_tmp22;
      const s_t tangent_tmp29 = tangent_tmp15*tangent_tmp28;
      const s_t tangent_tmp30 = gu1*tangent_tmp2 - gu2*gu7;
      const s_t tangent_tmp31 = -tangent_tmp30;
      const s_t tangent_tmp32 = pow_m1(tangent_tmp8);
      const s_t tangent_tmp33 = mu*tangent_tmp32;
      const s_t tangent_tmp34 = tangent_tmp2*tangent_tmp33;
      const s_t tangent_tmp35 = -tangent_tmp2*tangent_tmp7 + tangent_tmp6;
      const s_t tangent_tmp36 = -tangent_tmp35;
      const s_t tangent_tmp37 = lmbda*tangent_tmp15*tangent_tmp32;
      const s_t tangent_tmp38 = tangent_tmp2*tangent_tmp37;
      const s_t tangent_tmp39 = gu7*tangent_tmp33;
      const s_t tangent_tmp40 = gu1*gu6 - gu7*tangent_tmp7;
      const s_t tangent_tmp41 = -tangent_tmp40;
      const s_t tangent_tmp42 = gu7*tangent_tmp37;
      const s_t tangent_tmp43 = gu6*tangent_tmp33;
      const s_t tangent_tmp44 = gu6*tangent_tmp37;
      const s_t tangent_tmp45 = gu1*gu5 - gu2*tangent_tmp1;
      const s_t tangent_tmp46 = -tangent_tmp45;
      const s_t tangent_tmp47 = gu5*tangent_tmp33;
      const s_t tangent_tmp48 = gu2*gu3 - gu5*tangent_tmp7;
      const s_t tangent_tmp49 = -tangent_tmp48;
      const s_t tangent_tmp50 = gu5*tangent_tmp37;
      const s_t tangent_tmp51 = tangent_tmp1*tangent_tmp33;
      const s_t tangent_tmp52 = -tangent_tmp1*tangent_tmp7 + tangent_tmp5;
      const s_t tangent_tmp53 = -tangent_tmp52;
      const s_t tangent_tmp54 = tangent_tmp1*tangent_tmp37;
      const s_t tangent_tmp55 = gu3*tangent_tmp33;
      const s_t tangent_tmp56 = gu3*tangent_tmp37;
      const s_t tangent_tmp57 = tangent_tmp11*tangent_tmp31;
      const s_t tangent_tmp58 = tangent_tmp10*tangent_tmp31;
      const s_t tangent_tmp59 = tangent_tmp15*tangent_tmp58;
      const s_t tangent_tmp60 = tangent_tmp11*tangent_tmp36;
      const s_t tangent_tmp61 = tangent_tmp10*tangent_tmp36;
      const s_t tangent_tmp62 = tangent_tmp15*tangent_tmp61;
      const s_t tangent_tmp63 = tangent_tmp11*tangent_tmp40;
      const s_t tangent_tmp64 = tangent_tmp10*tangent_tmp40;
      const s_t tangent_tmp65 = tangent_tmp15*tangent_tmp64;
      const s_t tangent_tmp66 = gu2*tangent_tmp33;
      const s_t tangent_tmp67 = gu2*tangent_tmp37;
      const s_t tangent_tmp68 = gu1*tangent_tmp33;
      const s_t tangent_tmp69 = gu1*tangent_tmp37;
      const s_t tangent_tmp70 = tangent_tmp33*tangent_tmp7;
      const s_t tangent_tmp71 = tangent_tmp37*tangent_tmp7;
      const s_t tangent_tmp72 = tangent_tmp11*tangent_tmp45;
      const s_t tangent_tmp73 = tangent_tmp10*tangent_tmp45;
      const s_t tangent_tmp74 = tangent_tmp15*tangent_tmp73;
      const s_t tangent_tmp75 = tangent_tmp11*tangent_tmp48;
      const s_t tangent_tmp76 = tangent_tmp10*tangent_tmp48;
      const s_t tangent_tmp77 = tangent_tmp15*tangent_tmp76;
      const s_t tangent_tmp78 = tangent_tmp52*tangent_tmp53;
      const s_t tangent0_0 = mu + tangent_tmp10*pow_2(tangent_tmp4) - tangent_tmp11*tangent_tmp12 + tangent_tmp12*tangent_tmp16;
      const s_t tangent0_1 = -tangent_tmp17*tangent_tmp20 + tangent_tmp17*tangent_tmp21 + tangent_tmp18*tangent_tmp19;
      const s_t tangent0_2 = tangent_tmp19*tangent_tmp22 - tangent_tmp20*tangent_tmp23 + tangent_tmp21*tangent_tmp23;
      const s_t tangent1_1 = mu + tangent_tmp10*pow_2(tangent_tmp18) - tangent_tmp17*tangent_tmp24 + tangent_tmp17*tangent_tmp26;
      const s_t tangent1_2 = tangent_tmp22*tangent_tmp25 - tangent_tmp23*tangent_tmp24 + tangent_tmp23*tangent_tmp26;
      const s_t tangent2_2 = mu + tangent_tmp10*pow_2(tangent_tmp22) - tangent_tmp23*tangent_tmp27 + tangent_tmp23*tangent_tmp29;
      const s_t tangent0_3 = tangent_tmp19*tangent_tmp31 - tangent_tmp20*tangent_tmp30 + tangent_tmp21*tangent_tmp30;
      const s_t tangent0_4 = tangent_tmp19*tangent_tmp36 - tangent_tmp20*tangent_tmp35 + tangent_tmp21*tangent_tmp35 - tangent_tmp34 + tangent_tmp38;
      const s_t tangent0_5 = tangent_tmp19*tangent_tmp40 - tangent_tmp20*tangent_tmp41 + tangent_tmp21*tangent_tmp41 + tangent_tmp39 - tangent_tmp42;
      const s_t tangent1_3 = -tangent_tmp24*tangent_tmp30 + tangent_tmp25*tangent_tmp31 + tangent_tmp26*tangent_tmp30 + tangent_tmp34 - tangent_tmp38;
      const s_t tangent1_4 = -tangent_tmp24*tangent_tmp35 + tangent_tmp25*tangent_tmp36 + tangent_tmp26*tangent_tmp35;
      const s_t tangent1_5 = -tangent_tmp24*tangent_tmp41 + tangent_tmp25*tangent_tmp40 + tangent_tmp26*tangent_tmp41 - tangent_tmp43 + tangent_tmp44;
      const s_t tangent2_3 = -tangent_tmp27*tangent_tmp30 + tangent_tmp28*tangent_tmp31 + tangent_tmp29*tangent_tmp30 - tangent_tmp39 + tangent_tmp42;
      const s_t tangent2_4 = -tangent_tmp27*tangent_tmp35 + tangent_tmp28*tangent_tmp36 + tangent_tmp29*tangent_tmp35 + tangent_tmp43 - tangent_tmp44;
      const s_t tangent2_5 = -tangent_tmp27*tangent_tmp41 + tangent_tmp28*tangent_tmp40 + tangent_tmp29*tangent_tmp41;
      const s_t tangent0_6 = tangent_tmp19*tangent_tmp45 - tangent_tmp20*tangent_tmp46 + tangent_tmp21*tangent_tmp46;
      const s_t tangent0_7 = tangent_tmp19*tangent_tmp48 - tangent_tmp20*tangent_tmp49 + tangent_tmp21*tangent_tmp49 + tangent_tmp47 - tangent_tmp50;
      const s_t tangent0_8 = tangent_tmp19*tangent_tmp53 - tangent_tmp20*tangent_tmp52 + tangent_tmp21*tangent_tmp52 - tangent_tmp51 + tangent_tmp54;
      const s_t tangent1_6 = -tangent_tmp24*tangent_tmp46 + tangent_tmp25*tangent_tmp45 + tangent_tmp26*tangent_tmp46 - tangent_tmp47 + tangent_tmp50;
      const s_t tangent1_7 = -tangent_tmp24*tangent_tmp49 + tangent_tmp25*tangent_tmp48 + tangent_tmp26*tangent_tmp49;
      const s_t tangent1_8 = -tangent_tmp24*tangent_tmp52 + tangent_tmp25*tangent_tmp53 + tangent_tmp26*tangent_tmp52 + tangent_tmp55 - tangent_tmp56;
      const s_t tangent2_6 = -tangent_tmp27*tangent_tmp46 + tangent_tmp28*tangent_tmp45 + tangent_tmp29*tangent_tmp46 + tangent_tmp51 - tangent_tmp54;
      const s_t tangent2_7 = -tangent_tmp27*tangent_tmp49 + tangent_tmp28*tangent_tmp48 + tangent_tmp29*tangent_tmp49 - tangent_tmp55 + tangent_tmp56;
      const s_t tangent2_8 = -tangent_tmp27*tangent_tmp52 + tangent_tmp28*tangent_tmp53 + tangent_tmp29*tangent_tmp52;
      const s_t tangent3_3 = mu + tangent_tmp10*pow_2(tangent_tmp31) - tangent_tmp30*tangent_tmp57 + tangent_tmp30*tangent_tmp59;
      const s_t tangent3_4 = -tangent_tmp35*tangent_tmp57 + tangent_tmp35*tangent_tmp59 + tangent_tmp36*tangent_tmp58;
      const s_t tangent3_5 = tangent_tmp40*tangent_tmp58 - tangent_tmp41*tangent_tmp57 + tangent_tmp41*tangent_tmp59;
      const s_t tangent4_4 = mu + tangent_tmp10*pow_2(tangent_tmp36) - tangent_tmp35*tangent_tmp60 + tangent_tmp35*tangent_tmp62;
      const s_t tangent4_5 = tangent_tmp40*tangent_tmp61 - tangent_tmp41*tangent_tmp60 + tangent_tmp41*tangent_tmp62;
      const s_t tangent5_5 = mu + tangent_tmp10*pow_2(tangent_tmp40) - tangent_tmp41*tangent_tmp63 + tangent_tmp41*tangent_tmp65;
      const s_t tangent3_6 = tangent_tmp45*tangent_tmp58 - tangent_tmp46*tangent_tmp57 + tangent_tmp46*tangent_tmp59;
      const s_t tangent3_7 = tangent_tmp48*tangent_tmp58 - tangent_tmp49*tangent_tmp57 + tangent_tmp49*tangent_tmp59 - tangent_tmp66 + tangent_tmp67;
      const s_t tangent3_8 = -tangent_tmp52*tangent_tmp57 + tangent_tmp52*tangent_tmp59 + tangent_tmp53*tangent_tmp58 + tangent_tmp68 - tangent_tmp69;
      const s_t tangent4_6 = tangent_tmp45*tangent_tmp61 - tangent_tmp46*tangent_tmp60 + tangent_tmp46*tangent_tmp62 + tangent_tmp66 - tangent_tmp67;
      const s_t tangent4_7 = tangent_tmp48*tangent_tmp61 - tangent_tmp49*tangent_tmp60 + tangent_tmp49*tangent_tmp62;
      const s_t tangent4_8 = -tangent_tmp52*tangent_tmp60 + tangent_tmp52*tangent_tmp62 + tangent_tmp53*tangent_tmp61 - tangent_tmp70 + tangent_tmp71;
      const s_t tangent5_6 = tangent_tmp45*tangent_tmp64 - tangent_tmp46*tangent_tmp63 + tangent_tmp46*tangent_tmp65 - tangent_tmp68 + tangent_tmp69;
      const s_t tangent5_7 = tangent_tmp48*tangent_tmp64 - tangent_tmp49*tangent_tmp63 + tangent_tmp49*tangent_tmp65 + tangent_tmp70 - tangent_tmp71;
      const s_t tangent5_8 = -tangent_tmp52*tangent_tmp63 + tangent_tmp52*tangent_tmp65 + tangent_tmp53*tangent_tmp64;
      const s_t tangent6_6 = mu + tangent_tmp10*pow_2(tangent_tmp45) - tangent_tmp46*tangent_tmp72 + tangent_tmp46*tangent_tmp74;
      const s_t tangent6_7 = tangent_tmp48*tangent_tmp73 - tangent_tmp49*tangent_tmp72 + tangent_tmp49*tangent_tmp74;
      const s_t tangent6_8 = -tangent_tmp52*tangent_tmp72 + tangent_tmp52*tangent_tmp74 + tangent_tmp53*tangent_tmp73;
      const s_t tangent7_7 = mu + tangent_tmp10*pow_2(tangent_tmp48) - tangent_tmp49*tangent_tmp75 + tangent_tmp49*tangent_tmp77;
      const s_t tangent7_8 = -tangent_tmp52*tangent_tmp75 + tangent_tmp52*tangent_tmp77 + tangent_tmp53*tangent_tmp76;
      const s_t tangent8_8 = mu + tangent_tmp10*pow_2(tangent_tmp53) - tangent_tmp11*tangent_tmp78 + tangent_tmp16*tangent_tmp78;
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
