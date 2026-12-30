#ifndef NEOHOOKEAN_OGDEN_D3_SIMPLEX_HESSIAN_HPP
#define NEOHOOKEAN_OGDEN_D3_SIMPLEX_HESSIAN_HPP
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
static SFEM_INLINE void neohookean_ogden_d3_simplex_direct_hessian_reference_element_matrix(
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
    const s_t *const RSTR grad_ref_x,
    const s_t *const RSTR grad_ref_y,
    const s_t *const RSTR grad_ref_z,
    const s_t *const RSTR q_weight,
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
  for (int entry = 0; entry < NDOFS * NDOFS; ++entry) {
    element_matrix[entry] = s_t(0);
  }
  if constexpr (PROJECT) {
    s_t Dq[NQ * 81];
    for (int q = 0; q < NQ; ++q) {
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
      s_t gu_ref0 = s_t(0);
      s_t gu_ref1 = s_t(0);
      s_t gu_ref2 = s_t(0);
      s_t gu_ref3 = s_t(0);
      s_t gu_ref4 = s_t(0);
      s_t gu_ref5 = s_t(0);
      s_t gu_ref6 = s_t(0);
      s_t gu_ref7 = s_t(0);
      s_t gu_ref8 = s_t(0);
      for (int shape = 0; shape < NS; ++shape) {
        const s_t state_grad_ref0 = grad_ref_x[q * NS + shape];
        const s_t state_grad_ref1 = grad_ref_y[q * NS + shape];
        const s_t state_grad_ref2 = grad_ref_z[q * NS + shape];
        const s_t state_u0 = bu_data[shape * NC];
        gu_ref0 += state_u0 * state_grad_ref0;
        gu_ref1 += state_u0 * state_grad_ref1;
        gu_ref2 += state_u0 * state_grad_ref2;
        const s_t state_u1 = bu_data[shape * NC + 1];
        gu_ref3 += state_u1 * state_grad_ref0;
        gu_ref4 += state_u1 * state_grad_ref1;
        gu_ref5 += state_u1 * state_grad_ref2;
        const s_t state_u2 = bu_data[shape * NC + 2];
        gu_ref6 += state_u2 * state_grad_ref0;
        gu_ref7 += state_u2 * state_grad_ref1;
        gu_ref8 += state_u2 * state_grad_ref2;
      }
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      s_t *const RSTR D = &Dq[q * 81];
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
    }
    project_abs_symmetric_lanes<s_t, 9, NQ>(Dq);
    for (int q = 0; q < NQ; ++q) {
      const s_t qw = q_weight[q];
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
      const s_t *const RSTR D = &Dq[q * 81];
      s_t g_ref[ND * NS];
      for (int shape = 0; shape < NS; ++shape) {
        g_ref[0 * NS + shape] = grad_ref_x[q * NS + shape];
        g_ref[1 * NS + shape] = grad_ref_y[q * NS + shape];
        g_ref[2 * NS + shape] = grad_ref_z[q * NS + shape];
      }
      const s_t adj_q[ND * ND] = {adj_lane0, adj_lane1, adj_lane2, adj_lane3, adj_lane4, adj_lane5, adj_lane6, adj_lane7, adj_lane8};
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
      const s_t adj_lane4 = badj4[goff];
      const s_t adj_lane5 = badj5[goff];
      const s_t adj_lane6 = badj6[goff];
      const s_t adj_lane7 = badj7[goff];
      const s_t adj_lane8 = badj8[goff];
      const s_t det_lane0 = bdet0[goff];
      const s_t idet = s_t(1) / det_lane0;
      s_t gu_ref0 = s_t(0);
      s_t gu_ref1 = s_t(0);
      s_t gu_ref2 = s_t(0);
      s_t gu_ref3 = s_t(0);
      s_t gu_ref4 = s_t(0);
      s_t gu_ref5 = s_t(0);
      s_t gu_ref6 = s_t(0);
      s_t gu_ref7 = s_t(0);
      s_t gu_ref8 = s_t(0);
      for (int shape = 0; shape < NS; ++shape) {
        const s_t state_grad_ref0 = grad_ref_x[q * NS + shape];
        const s_t state_grad_ref1 = grad_ref_y[q * NS + shape];
        const s_t state_grad_ref2 = grad_ref_z[q * NS + shape];
        const s_t state_u0 = bu_data[shape * NC];
        gu_ref0 += state_u0 * state_grad_ref0;
        gu_ref1 += state_u0 * state_grad_ref1;
        gu_ref2 += state_u0 * state_grad_ref2;
        const s_t state_u1 = bu_data[shape * NC + 1];
        gu_ref3 += state_u1 * state_grad_ref0;
        gu_ref4 += state_u1 * state_grad_ref1;
        gu_ref5 += state_u1 * state_grad_ref2;
        const s_t state_u2 = bu_data[shape * NC + 2];
        gu_ref6 += state_u2 * state_grad_ref0;
        gu_ref7 += state_u2 * state_grad_ref1;
        gu_ref8 += state_u2 * state_grad_ref2;
      }
      const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
      const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
      const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
      const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
      const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
      const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
      const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
      const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
      const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
      s_t D[81];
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
      s_t g_ref[ND * NS];
      for (int shape = 0; shape < NS; ++shape) {
        g_ref[0 * NS + shape] = grad_ref_x[q * NS + shape];
        g_ref[1 * NS + shape] = grad_ref_y[q * NS + shape];
        g_ref[2 * NS + shape] = grad_ref_z[q * NS + shape];
      }
      const s_t adj_q[ND * ND] = {adj_lane0, adj_lane1, adj_lane2, adj_lane3, adj_lane4, adj_lane5, adj_lane6, adj_lane7, adj_lane8};
      point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, qw * idet, D, element_matrix);
    }
  }
  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
}

template <typename s_t, int NS>
static SFEM_INLINE void neohookean_ogden_d3_simplex_tet4_direct_hessian_element_matrix(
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
    const s_t lmbda,
    const s_t mu,
    const s_t bu_data[NS * 3],
    s_t *const RSTR element_matrix
) {
  static_assert(NS > 0, "NS must be positive");
  const ptrdiff_t goff = 0;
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
  const s_t gu_ref0 = -bu_data[0] + bu_data[3];
  const s_t gu_ref1 = -bu_data[0] + bu_data[6];
  const s_t gu_ref2 = -bu_data[0] + bu_data[9];
  const s_t gu_ref3 = -bu_data[1] + bu_data[4];
  const s_t gu_ref4 = -bu_data[1] + bu_data[7];
  const s_t gu_ref5 = bu_data[10] - bu_data[1];
  const s_t gu_ref6 = -bu_data[2] + bu_data[5];
  const s_t gu_ref7 = -bu_data[2] + bu_data[8];
  const s_t gu_ref8 = bu_data[11] - bu_data[2];
  const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
  const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
  const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
  const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
  const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
  const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
  const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
  const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
  const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
  const s_t hessian_tmp0 = gu8 + s_t(1);
  const s_t hessian_tmp1 = gu3*hessian_tmp0 - gu5*gu6;
  const s_t hessian_tmp2 = -hessian_tmp1;
  const s_t hessian_tmp3 = gu1*gu3;
  const s_t hessian_tmp4 = gu4 + s_t(1);
  const s_t hessian_tmp5 = gu2*gu6;
  const s_t hessian_tmp6 = gu0 + s_t(1);
  const s_t hessian_tmp7 = gu5*gu7;
  const s_t hessian_tmp8 = gu1*gu5*gu6 + gu2*gu3*gu7 - hessian_tmp0*hessian_tmp3 + hessian_tmp0*hessian_tmp4*hessian_tmp6 - hessian_tmp4*hessian_tmp5 - hessian_tmp6*hessian_tmp7;
  const s_t hessian_tmp9 = pow_m2(hessian_tmp8);
  const s_t hessian_tmp10 = hessian_tmp9*lmbda;
  const s_t hessian_tmp11 = hessian_tmp9*mu;
  const s_t hessian_tmp12 = hessian_tmp11*hessian_tmp2;
  const s_t hessian_tmp13 = gu0*gu4;
  const s_t hessian_tmp14 = gu3*gu7;
  const s_t hessian_tmp15 = sfem_log1p_scalar(gu0*gu8 - gu0*hessian_tmp7 + gu0 + gu1*gu5*gu6 + gu2*hessian_tmp14 + gu4*gu8 - gu4*hessian_tmp5 + gu4 + gu8*hessian_tmp13 - gu8*hessian_tmp3 + gu8 + hessian_tmp13 - hessian_tmp3 - hessian_tmp5 - hessian_tmp7);
  const s_t hessian_tmp16 = hessian_tmp10*hessian_tmp2;
  const s_t hessian_tmp17 = hessian_tmp15*hessian_tmp16;
  const s_t hessian_tmp18 = -hessian_tmp1*hessian_tmp12 + hessian_tmp1*hessian_tmp17 + hessian_tmp10*pow_2(hessian_tmp2) + mu;
  const s_t hessian_tmp19 = idet*(-adj_lane1 - adj_lane4 - adj_lane7);
  const s_t hessian_tmp20 = -gu6*hessian_tmp4 + hessian_tmp14;
  const s_t hessian_tmp21 = hessian_tmp16*hessian_tmp20;
  const s_t hessian_tmp22 = -hessian_tmp20;
  const s_t hessian_tmp23 = -hessian_tmp12*hessian_tmp22 + hessian_tmp17*hessian_tmp22 + hessian_tmp21;
  const s_t hessian_tmp24 = idet*(-adj_lane2 - adj_lane5 - adj_lane8);
  const s_t hessian_tmp25 = -hessian_tmp0*hessian_tmp4 + hessian_tmp7;
  const s_t hessian_tmp26 = -hessian_tmp25;
  const s_t hessian_tmp27 = hessian_tmp10*hessian_tmp26;
  const s_t hessian_tmp28 = hessian_tmp2*hessian_tmp27;
  const s_t hessian_tmp29 = -hessian_tmp12*hessian_tmp25 + hessian_tmp17*hessian_tmp25 + hessian_tmp28;
  const s_t hessian_tmp30 = idet*(-adj_lane0 - adj_lane3 - adj_lane6);
  const s_t hessian_tmp31 = ((s_t(1) / s_t(6)))*hessian_tmp18*hessian_tmp19 + ((s_t(1) / s_t(6)))*hessian_tmp23*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp29*hessian_tmp30;
  const s_t hessian_tmp32 = hessian_tmp11*hessian_tmp20;
  const s_t hessian_tmp33 = hessian_tmp10*hessian_tmp20;
  const s_t hessian_tmp34 = hessian_tmp15*hessian_tmp33;
  const s_t hessian_tmp35 = hessian_tmp10*pow_2(hessian_tmp20) - hessian_tmp22*hessian_tmp32 + hessian_tmp22*hessian_tmp34 + mu;
  const s_t hessian_tmp36 = -hessian_tmp1*hessian_tmp32 + hessian_tmp1*hessian_tmp34 + hessian_tmp21;
  const s_t hessian_tmp37 = hessian_tmp20*hessian_tmp27;
  const s_t hessian_tmp38 = -hessian_tmp25*hessian_tmp32 + hessian_tmp25*hessian_tmp34 + hessian_tmp37;
  const s_t hessian_tmp39 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp36 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp35 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp38;
  const s_t hessian_tmp40 = hessian_tmp25*hessian_tmp26;
  const s_t hessian_tmp41 = hessian_tmp10*hessian_tmp15;
  const s_t hessian_tmp42 = hessian_tmp10*pow_2(hessian_tmp26) - hessian_tmp11*hessian_tmp40 + hessian_tmp40*hessian_tmp41 + mu;
  const s_t hessian_tmp43 = hessian_tmp11*hessian_tmp26;
  const s_t hessian_tmp44 = hessian_tmp15*hessian_tmp27;
  const s_t hessian_tmp45 = -hessian_tmp1*hessian_tmp43 + hessian_tmp1*hessian_tmp44 + hessian_tmp28;
  const s_t hessian_tmp46 = -hessian_tmp22*hessian_tmp43 + hessian_tmp22*hessian_tmp44 + hessian_tmp37;
  const s_t hessian_tmp47 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp45 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp46 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp42;
  const s_t hessian_tmp48 = adj_lane0*hessian_tmp47 + adj_lane1*hessian_tmp31 + adj_lane2*hessian_tmp39;
  const s_t hessian_tmp49 = adj_lane3*hessian_tmp47 + adj_lane4*hessian_tmp31 + adj_lane5*hessian_tmp39;
  const s_t hessian_tmp50 = adj_lane6*hessian_tmp47 + adj_lane7*hessian_tmp31 + adj_lane8*hessian_tmp39;
  const s_t hessian_tmp51 = gu1*gu6 - gu7*hessian_tmp6;
  const s_t hessian_tmp52 = hessian_tmp33*hessian_tmp51;
  const s_t hessian_tmp53 = hessian_tmp11*hessian_tmp51;
  const s_t hessian_tmp54 = hessian_tmp10*hessian_tmp51;
  const s_t hessian_tmp55 = hessian_tmp15*hessian_tmp54;
  const s_t hessian_tmp56 = -hessian_tmp22*hessian_tmp53 + hessian_tmp22*hessian_tmp55 + hessian_tmp52;
  const s_t hessian_tmp57 = pow_m1(hessian_tmp8);
  const s_t hessian_tmp58 = hessian_tmp57*mu;
  const s_t hessian_tmp59 = gu6*hessian_tmp58;
  const s_t hessian_tmp60 = hessian_tmp15*hessian_tmp57*lmbda;
  const s_t hessian_tmp61 = gu6*hessian_tmp60;
  const s_t hessian_tmp62 = hessian_tmp16*hessian_tmp51 - hessian_tmp59 + hessian_tmp61;
  const s_t hessian_tmp63 = -hessian_tmp1*hessian_tmp53 + hessian_tmp1*hessian_tmp55 + hessian_tmp62;
  const s_t hessian_tmp64 = gu7*hessian_tmp58;
  const s_t hessian_tmp65 = gu7*hessian_tmp60;
  const s_t hessian_tmp66 = hessian_tmp27*hessian_tmp51 + hessian_tmp64 - hessian_tmp65;
  const s_t hessian_tmp67 = -hessian_tmp25*hessian_tmp53 + hessian_tmp25*hessian_tmp55 + hessian_tmp66;
  const s_t hessian_tmp68 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp63 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp56 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp67;
  const s_t hessian_tmp69 = gu1*hessian_tmp0 - gu2*gu7;
  const s_t hessian_tmp70 = -hessian_tmp69;
  const s_t hessian_tmp71 = hessian_tmp27*hessian_tmp70;
  const s_t hessian_tmp72 = hessian_tmp11*hessian_tmp70;
  const s_t hessian_tmp73 = hessian_tmp10*hessian_tmp70;
  const s_t hessian_tmp74 = hessian_tmp15*hessian_tmp73;
  const s_t hessian_tmp75 = -hessian_tmp25*hessian_tmp72 + hessian_tmp25*hessian_tmp74 + hessian_tmp71;
  const s_t hessian_tmp76 = hessian_tmp33*hessian_tmp70 - hessian_tmp64 + hessian_tmp65;
  const s_t hessian_tmp77 = -hessian_tmp22*hessian_tmp72 + hessian_tmp22*hessian_tmp74 + hessian_tmp76;
  const s_t hessian_tmp78 = hessian_tmp0*hessian_tmp58;
  const s_t hessian_tmp79 = hessian_tmp0*hessian_tmp60;
  const s_t hessian_tmp80 = hessian_tmp16*hessian_tmp70 + hessian_tmp78 - hessian_tmp79;
  const s_t hessian_tmp81 = -hessian_tmp1*hessian_tmp72 + hessian_tmp1*hessian_tmp74 + hessian_tmp80;
  const s_t hessian_tmp82 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp81 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp77 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp75;
  const s_t hessian_tmp83 = -hessian_tmp0*hessian_tmp6 + hessian_tmp5;
  const s_t hessian_tmp84 = -hessian_tmp83;
  const s_t hessian_tmp85 = hessian_tmp16*hessian_tmp84;
  const s_t hessian_tmp86 = hessian_tmp11*hessian_tmp84;
  const s_t hessian_tmp87 = hessian_tmp10*hessian_tmp84;
  const s_t hessian_tmp88 = hessian_tmp15*hessian_tmp87;
  const s_t hessian_tmp89 = -hessian_tmp1*hessian_tmp86 + hessian_tmp1*hessian_tmp88 + hessian_tmp85;
  const s_t hessian_tmp90 = hessian_tmp33*hessian_tmp84 + hessian_tmp59 - hessian_tmp61;
  const s_t hessian_tmp91 = -hessian_tmp22*hessian_tmp86 + hessian_tmp22*hessian_tmp88 + hessian_tmp90;
  const s_t hessian_tmp92 = hessian_tmp27*hessian_tmp84 - hessian_tmp78 + hessian_tmp79;
  const s_t hessian_tmp93 = -hessian_tmp25*hessian_tmp86 + hessian_tmp25*hessian_tmp88 + hessian_tmp92;
  const s_t hessian_tmp94 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp89 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp91 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp93;
  const s_t hessian_tmp95 = adj_lane0*hessian_tmp82 + adj_lane1*hessian_tmp94 + adj_lane2*hessian_tmp68;
  const s_t hessian_tmp96 = adj_lane3*hessian_tmp82 + adj_lane4*hessian_tmp94 + adj_lane5*hessian_tmp68;
  const s_t hessian_tmp97 = adj_lane6*hessian_tmp82 + adj_lane7*hessian_tmp94 + adj_lane8*hessian_tmp68;
  const s_t hessian_tmp98 = gu2*gu3 - gu5*hessian_tmp6;
  const s_t hessian_tmp99 = hessian_tmp16*hessian_tmp98;
  const s_t hessian_tmp100 = hessian_tmp11*hessian_tmp98;
  const s_t hessian_tmp101 = hessian_tmp10*hessian_tmp98;
  const s_t hessian_tmp102 = hessian_tmp101*hessian_tmp15;
  const s_t hessian_tmp103 = -hessian_tmp1*hessian_tmp100 + hessian_tmp1*hessian_tmp102 + hessian_tmp99;
  const s_t hessian_tmp104 = gu3*hessian_tmp58;
  const s_t hessian_tmp105 = gu3*hessian_tmp60;
  const s_t hessian_tmp106 = -hessian_tmp104 + hessian_tmp105 + hessian_tmp33*hessian_tmp98;
  const s_t hessian_tmp107 = -hessian_tmp100*hessian_tmp22 + hessian_tmp102*hessian_tmp22 + hessian_tmp106;
  const s_t hessian_tmp108 = gu5*hessian_tmp58;
  const s_t hessian_tmp109 = gu5*hessian_tmp60;
  const s_t hessian_tmp110 = hessian_tmp108 - hessian_tmp109 + hessian_tmp27*hessian_tmp98;
  const s_t hessian_tmp111 = -hessian_tmp100*hessian_tmp25 + hessian_tmp102*hessian_tmp25 + hessian_tmp110;
  const s_t hessian_tmp112 = ((s_t(1) / s_t(6)))*hessian_tmp103*hessian_tmp19 + ((s_t(1) / s_t(6)))*hessian_tmp107*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp111*hessian_tmp30;
  const s_t hessian_tmp113 = gu1*gu5 - gu2*hessian_tmp4;
  const s_t hessian_tmp114 = hessian_tmp113*hessian_tmp27;
  const s_t hessian_tmp115 = hessian_tmp11*hessian_tmp113;
  const s_t hessian_tmp116 = hessian_tmp10*hessian_tmp113;
  const s_t hessian_tmp117 = hessian_tmp116*hessian_tmp15;
  const s_t hessian_tmp118 = hessian_tmp114 - hessian_tmp115*hessian_tmp25 + hessian_tmp117*hessian_tmp25;
  const s_t hessian_tmp119 = -hessian_tmp108 + hessian_tmp109 + hessian_tmp113*hessian_tmp16;
  const s_t hessian_tmp120 = -hessian_tmp1*hessian_tmp115 + hessian_tmp1*hessian_tmp117 + hessian_tmp119;
  const s_t hessian_tmp121 = hessian_tmp4*hessian_tmp58;
  const s_t hessian_tmp122 = hessian_tmp4*hessian_tmp60;
  const s_t hessian_tmp123 = hessian_tmp113*hessian_tmp33 + hessian_tmp121 - hessian_tmp122;
  const s_t hessian_tmp124 = -hessian_tmp115*hessian_tmp22 + hessian_tmp117*hessian_tmp22 + hessian_tmp123;
  const s_t hessian_tmp125 = ((s_t(1) / s_t(6)))*hessian_tmp118*hessian_tmp30 + ((s_t(1) / s_t(6)))*hessian_tmp120*hessian_tmp19 + ((s_t(1) / s_t(6)))*hessian_tmp124*hessian_tmp24;
  const s_t hessian_tmp126 = hessian_tmp3 - hessian_tmp4*hessian_tmp6;
  const s_t hessian_tmp127 = -hessian_tmp126;
  const s_t hessian_tmp128 = hessian_tmp127*hessian_tmp33;
  const s_t hessian_tmp129 = hessian_tmp11*hessian_tmp127;
  const s_t hessian_tmp130 = hessian_tmp127*hessian_tmp41;
  const s_t hessian_tmp131 = hessian_tmp128 - hessian_tmp129*hessian_tmp22 + hessian_tmp130*hessian_tmp22;
  const s_t hessian_tmp132 = hessian_tmp104 - hessian_tmp105 + hessian_tmp127*hessian_tmp16;
  const s_t hessian_tmp133 = -hessian_tmp1*hessian_tmp129 + hessian_tmp1*hessian_tmp130 + hessian_tmp132;
  const s_t hessian_tmp134 = -hessian_tmp121 + hessian_tmp122 + hessian_tmp127*hessian_tmp27;
  const s_t hessian_tmp135 = -hessian_tmp129*hessian_tmp25 + hessian_tmp130*hessian_tmp25 + hessian_tmp134;
  const s_t hessian_tmp136 = ((s_t(1) / s_t(6)))*hessian_tmp131*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp133*hessian_tmp19 + ((s_t(1) / s_t(6)))*hessian_tmp135*hessian_tmp30;
  const s_t hessian_tmp137 = adj_lane0*hessian_tmp125 + adj_lane1*hessian_tmp112 + adj_lane2*hessian_tmp136;
  const s_t hessian_tmp138 = adj_lane3*hessian_tmp125 + adj_lane4*hessian_tmp112 + adj_lane5*hessian_tmp136;
  const s_t hessian_tmp139 = adj_lane6*hessian_tmp125 + adj_lane7*hessian_tmp112 + adj_lane8*hessian_tmp136;
  const s_t hessian_tmp140 = adj_lane1*idet;
  const s_t hessian_tmp141 = adj_lane2*idet;
  const s_t hessian_tmp142 = adj_lane0*idet;
  const s_t hessian_tmp143 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp18 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp23 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp29;
  const s_t hessian_tmp144 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp36 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp35 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp38;
  const s_t hessian_tmp145 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp45 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp46 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp42;
  const s_t hessian_tmp146 = adj_lane0*hessian_tmp145 + adj_lane1*hessian_tmp143 + adj_lane2*hessian_tmp144;
  const s_t hessian_tmp147 = adj_lane3*hessian_tmp145 + adj_lane4*hessian_tmp143 + adj_lane5*hessian_tmp144;
  const s_t hessian_tmp148 = adj_lane6*hessian_tmp145 + adj_lane7*hessian_tmp143 + adj_lane8*hessian_tmp144;
  const s_t hessian_tmp149 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp63 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp56 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp67;
  const s_t hessian_tmp150 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp81 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp77 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp75;
  const s_t hessian_tmp151 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp89 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp91 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp93;
  const s_t hessian_tmp152 = adj_lane0*hessian_tmp150 + adj_lane1*hessian_tmp151 + adj_lane2*hessian_tmp149;
  const s_t hessian_tmp153 = adj_lane3*hessian_tmp150 + adj_lane4*hessian_tmp151 + adj_lane5*hessian_tmp149;
  const s_t hessian_tmp154 = adj_lane6*hessian_tmp150 + adj_lane7*hessian_tmp151 + adj_lane8*hessian_tmp149;
  const s_t hessian_tmp155 = ((s_t(1) / s_t(6)))*hessian_tmp103*hessian_tmp140 + ((s_t(1) / s_t(6)))*hessian_tmp107*hessian_tmp141 + ((s_t(1) / s_t(6)))*hessian_tmp111*hessian_tmp142;
  const s_t hessian_tmp156 = ((s_t(1) / s_t(6)))*hessian_tmp118*hessian_tmp142 + ((s_t(1) / s_t(6)))*hessian_tmp120*hessian_tmp140 + ((s_t(1) / s_t(6)))*hessian_tmp124*hessian_tmp141;
  const s_t hessian_tmp157 = ((s_t(1) / s_t(6)))*hessian_tmp131*hessian_tmp141 + ((s_t(1) / s_t(6)))*hessian_tmp133*hessian_tmp140 + ((s_t(1) / s_t(6)))*hessian_tmp135*hessian_tmp142;
  const s_t hessian_tmp158 = adj_lane0*hessian_tmp156 + adj_lane1*hessian_tmp155 + adj_lane2*hessian_tmp157;
  const s_t hessian_tmp159 = adj_lane3*hessian_tmp156 + adj_lane4*hessian_tmp155 + adj_lane5*hessian_tmp157;
  const s_t hessian_tmp160 = adj_lane6*hessian_tmp156 + adj_lane7*hessian_tmp155 + adj_lane8*hessian_tmp157;
  const s_t hessian_tmp161 = adj_lane4*idet;
  const s_t hessian_tmp162 = adj_lane5*idet;
  const s_t hessian_tmp163 = adj_lane3*idet;
  const s_t hessian_tmp164 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp18 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp23 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp29;
  const s_t hessian_tmp165 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp36 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp35 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp38;
  const s_t hessian_tmp166 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp45 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp46 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp42;
  const s_t hessian_tmp167 = adj_lane0*hessian_tmp166 + adj_lane1*hessian_tmp164 + adj_lane2*hessian_tmp165;
  const s_t hessian_tmp168 = adj_lane3*hessian_tmp166 + adj_lane4*hessian_tmp164 + adj_lane5*hessian_tmp165;
  const s_t hessian_tmp169 = adj_lane6*hessian_tmp166 + adj_lane7*hessian_tmp164 + adj_lane8*hessian_tmp165;
  const s_t hessian_tmp170 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp63 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp56 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp67;
  const s_t hessian_tmp171 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp81 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp77 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp75;
  const s_t hessian_tmp172 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp89 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp91 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp93;
  const s_t hessian_tmp173 = adj_lane0*hessian_tmp171 + adj_lane1*hessian_tmp172 + adj_lane2*hessian_tmp170;
  const s_t hessian_tmp174 = adj_lane3*hessian_tmp171 + adj_lane4*hessian_tmp172 + adj_lane5*hessian_tmp170;
  const s_t hessian_tmp175 = adj_lane6*hessian_tmp171 + adj_lane7*hessian_tmp172 + adj_lane8*hessian_tmp170;
  const s_t hessian_tmp176 = ((s_t(1) / s_t(6)))*hessian_tmp103*hessian_tmp161 + ((s_t(1) / s_t(6)))*hessian_tmp107*hessian_tmp162 + ((s_t(1) / s_t(6)))*hessian_tmp111*hessian_tmp163;
  const s_t hessian_tmp177 = ((s_t(1) / s_t(6)))*hessian_tmp118*hessian_tmp163 + ((s_t(1) / s_t(6)))*hessian_tmp120*hessian_tmp161 + ((s_t(1) / s_t(6)))*hessian_tmp124*hessian_tmp162;
  const s_t hessian_tmp178 = ((s_t(1) / s_t(6)))*hessian_tmp131*hessian_tmp162 + ((s_t(1) / s_t(6)))*hessian_tmp133*hessian_tmp161 + ((s_t(1) / s_t(6)))*hessian_tmp135*hessian_tmp163;
  const s_t hessian_tmp179 = adj_lane0*hessian_tmp177 + adj_lane1*hessian_tmp176 + adj_lane2*hessian_tmp178;
  const s_t hessian_tmp180 = adj_lane3*hessian_tmp177 + adj_lane4*hessian_tmp176 + adj_lane5*hessian_tmp178;
  const s_t hessian_tmp181 = adj_lane6*hessian_tmp177 + adj_lane7*hessian_tmp176 + adj_lane8*hessian_tmp178;
  const s_t hessian_tmp182 = adj_lane7*idet;
  const s_t hessian_tmp183 = adj_lane8*idet;
  const s_t hessian_tmp184 = adj_lane6*idet;
  const s_t hessian_tmp185 = ((s_t(1) / s_t(6)))*hessian_tmp18*hessian_tmp182 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp23 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp29;
  const s_t hessian_tmp186 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp36 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp35 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp38;
  const s_t hessian_tmp187 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp45 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp46 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp42;
  const s_t hessian_tmp188 = adj_lane0*hessian_tmp187 + adj_lane1*hessian_tmp185 + adj_lane2*hessian_tmp186;
  const s_t hessian_tmp189 = adj_lane3*hessian_tmp187 + adj_lane4*hessian_tmp185 + adj_lane5*hessian_tmp186;
  const s_t hessian_tmp190 = adj_lane6*hessian_tmp187 + adj_lane7*hessian_tmp185 + adj_lane8*hessian_tmp186;
  const s_t hessian_tmp191 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp63 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp56 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp67;
  const s_t hessian_tmp192 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp81 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp77 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp75;
  const s_t hessian_tmp193 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp89 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp91 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp93;
  const s_t hessian_tmp194 = adj_lane0*hessian_tmp192 + adj_lane1*hessian_tmp193 + adj_lane2*hessian_tmp191;
  const s_t hessian_tmp195 = adj_lane3*hessian_tmp192 + adj_lane4*hessian_tmp193 + adj_lane5*hessian_tmp191;
  const s_t hessian_tmp196 = adj_lane6*hessian_tmp192 + adj_lane7*hessian_tmp193 + adj_lane8*hessian_tmp191;
  const s_t hessian_tmp197 = ((s_t(1) / s_t(6)))*hessian_tmp103*hessian_tmp182 + ((s_t(1) / s_t(6)))*hessian_tmp107*hessian_tmp183 + ((s_t(1) / s_t(6)))*hessian_tmp111*hessian_tmp184;
  const s_t hessian_tmp198 = ((s_t(1) / s_t(6)))*hessian_tmp118*hessian_tmp184 + ((s_t(1) / s_t(6)))*hessian_tmp120*hessian_tmp182 + ((s_t(1) / s_t(6)))*hessian_tmp124*hessian_tmp183;
  const s_t hessian_tmp199 = ((s_t(1) / s_t(6)))*hessian_tmp131*hessian_tmp183 + ((s_t(1) / s_t(6)))*hessian_tmp133*hessian_tmp182 + ((s_t(1) / s_t(6)))*hessian_tmp135*hessian_tmp184;
  const s_t hessian_tmp200 = adj_lane0*hessian_tmp198 + adj_lane1*hessian_tmp197 + adj_lane2*hessian_tmp199;
  const s_t hessian_tmp201 = adj_lane3*hessian_tmp198 + adj_lane4*hessian_tmp197 + adj_lane5*hessian_tmp199;
  const s_t hessian_tmp202 = adj_lane6*hessian_tmp198 + adj_lane7*hessian_tmp197 + adj_lane8*hessian_tmp199;
  const s_t hessian_tmp203 = -hessian_tmp51;
  const s_t hessian_tmp204 = -hessian_tmp203*hessian_tmp32 + hessian_tmp203*hessian_tmp34 + hessian_tmp52;
  const s_t hessian_tmp205 = -hessian_tmp32*hessian_tmp69 + hessian_tmp34*hessian_tmp69 + hessian_tmp76;
  const s_t hessian_tmp206 = -hessian_tmp32*hessian_tmp83 + hessian_tmp34*hessian_tmp83 + hessian_tmp90;
  const s_t hessian_tmp207 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp206 + ((s_t(1) / s_t(6)))*hessian_tmp204*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp205*hessian_tmp30;
  const s_t hessian_tmp208 = -hessian_tmp12*hessian_tmp83 + hessian_tmp17*hessian_tmp83 + hessian_tmp85;
  const s_t hessian_tmp209 = -hessian_tmp12*hessian_tmp203 + hessian_tmp17*hessian_tmp203 + hessian_tmp62;
  const s_t hessian_tmp210 = -hessian_tmp12*hessian_tmp69 + hessian_tmp17*hessian_tmp69 + hessian_tmp80;
  const s_t hessian_tmp211 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp208 + ((s_t(1) / s_t(6)))*hessian_tmp209*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp210*hessian_tmp30;
  const s_t hessian_tmp212 = -hessian_tmp43*hessian_tmp69 + hessian_tmp44*hessian_tmp69 + hessian_tmp71;
  const s_t hessian_tmp213 = -hessian_tmp203*hessian_tmp43 + hessian_tmp203*hessian_tmp44 + hessian_tmp66;
  const s_t hessian_tmp214 = -hessian_tmp43*hessian_tmp83 + hessian_tmp44*hessian_tmp83 + hessian_tmp92;
  const s_t hessian_tmp215 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp214 + ((s_t(1) / s_t(6)))*hessian_tmp212*hessian_tmp30 + ((s_t(1) / s_t(6)))*hessian_tmp213*hessian_tmp24;
  const s_t hessian_tmp216 = adj_lane0*hessian_tmp215 + adj_lane1*hessian_tmp211 + adj_lane2*hessian_tmp207;
  const s_t hessian_tmp217 = adj_lane3*hessian_tmp215 + adj_lane4*hessian_tmp211 + adj_lane5*hessian_tmp207;
  const s_t hessian_tmp218 = adj_lane6*hessian_tmp215 + adj_lane7*hessian_tmp211 + adj_lane8*hessian_tmp207;
  const s_t hessian_tmp219 = hessian_tmp10*pow_2(hessian_tmp70) - hessian_tmp69*hessian_tmp72 + hessian_tmp69*hessian_tmp74 + mu;
  const s_t hessian_tmp220 = hessian_tmp51*hessian_tmp73;
  const s_t hessian_tmp221 = -hessian_tmp203*hessian_tmp72 + hessian_tmp203*hessian_tmp74 + hessian_tmp220;
  const s_t hessian_tmp222 = hessian_tmp73*hessian_tmp84;
  const s_t hessian_tmp223 = hessian_tmp222 - hessian_tmp72*hessian_tmp83 + hessian_tmp74*hessian_tmp83;
  const s_t hessian_tmp224 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp223 + ((s_t(1) / s_t(6)))*hessian_tmp219*hessian_tmp30 + ((s_t(1) / s_t(6)))*hessian_tmp221*hessian_tmp24;
  const s_t hessian_tmp225 = hessian_tmp10*pow_2(hessian_tmp51) - hessian_tmp203*hessian_tmp53 + hessian_tmp203*hessian_tmp55 + mu;
  const s_t hessian_tmp226 = hessian_tmp220 - hessian_tmp53*hessian_tmp69 + hessian_tmp55*hessian_tmp69;
  const s_t hessian_tmp227 = hessian_tmp51*hessian_tmp87;
  const s_t hessian_tmp228 = hessian_tmp227 - hessian_tmp53*hessian_tmp83 + hessian_tmp55*hessian_tmp83;
  const s_t hessian_tmp229 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp228 + ((s_t(1) / s_t(6)))*hessian_tmp225*hessian_tmp24 + ((s_t(1) / s_t(6)))*hessian_tmp226*hessian_tmp30;
  const s_t hessian_tmp230 = hessian_tmp10*pow_2(hessian_tmp84) - hessian_tmp83*hessian_tmp86 + hessian_tmp83*hessian_tmp88 + mu;
  const s_t hessian_tmp231 = hessian_tmp222 - hessian_tmp69*hessian_tmp86 + hessian_tmp69*hessian_tmp88;
  const s_t hessian_tmp232 = -hessian_tmp203*hessian_tmp86 + hessian_tmp203*hessian_tmp88 + hessian_tmp227;
  const s_t hessian_tmp233 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp230 + ((s_t(1) / s_t(6)))*hessian_tmp231*hessian_tmp30 + ((s_t(1) / s_t(6)))*hessian_tmp232*hessian_tmp24;
  const s_t hessian_tmp234 = adj_lane0*hessian_tmp224 + adj_lane1*hessian_tmp233 + adj_lane2*hessian_tmp229;
  const s_t hessian_tmp235 = adj_lane3*hessian_tmp224 + adj_lane4*hessian_tmp233 + adj_lane5*hessian_tmp229;
  const s_t hessian_tmp236 = adj_lane6*hessian_tmp224 + adj_lane7*hessian_tmp233 + adj_lane8*hessian_tmp229;
  const s_t hessian_tmp237 = hessian_tmp113*hessian_tmp73;
  const s_t hessian_tmp238 = -hessian_tmp115*hessian_tmp69 + hessian_tmp117*hessian_tmp69 + hessian_tmp237;
  const s_t hessian_tmp239 = gu1*hessian_tmp58;
  const s_t hessian_tmp240 = gu1*hessian_tmp60;
  const s_t hessian_tmp241 = hessian_tmp113*hessian_tmp54 - hessian_tmp239 + hessian_tmp240;
  const s_t hessian_tmp242 = -hessian_tmp115*hessian_tmp203 + hessian_tmp117*hessian_tmp203 + hessian_tmp241;
  const s_t hessian_tmp243 = gu2*hessian_tmp58;
  const s_t hessian_tmp244 = gu2*hessian_tmp60;
  const s_t hessian_tmp245 = hessian_tmp113*hessian_tmp87 + hessian_tmp243 - hessian_tmp244;
  const s_t hessian_tmp246 = -hessian_tmp115*hessian_tmp83 + hessian_tmp117*hessian_tmp83 + hessian_tmp245;
  const s_t hessian_tmp247 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp246 + ((s_t(1) / s_t(6)))*hessian_tmp238*hessian_tmp30 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp242;
  const s_t hessian_tmp248 = hessian_tmp87*hessian_tmp98;
  const s_t hessian_tmp249 = -hessian_tmp100*hessian_tmp83 + hessian_tmp102*hessian_tmp83 + hessian_tmp248;
  const s_t hessian_tmp250 = -hessian_tmp243 + hessian_tmp244 + hessian_tmp73*hessian_tmp98;
  const s_t hessian_tmp251 = -hessian_tmp100*hessian_tmp69 + hessian_tmp102*hessian_tmp69 + hessian_tmp250;
  const s_t hessian_tmp252 = hessian_tmp58*hessian_tmp6;
  const s_t hessian_tmp253 = hessian_tmp6*hessian_tmp60;
  const s_t hessian_tmp254 = hessian_tmp252 - hessian_tmp253 + hessian_tmp54*hessian_tmp98;
  const s_t hessian_tmp255 = -hessian_tmp100*hessian_tmp203 + hessian_tmp102*hessian_tmp203 + hessian_tmp254;
  const s_t hessian_tmp256 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp249 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp255 + ((s_t(1) / s_t(6)))*hessian_tmp251*hessian_tmp30;
  const s_t hessian_tmp257 = hessian_tmp127*hessian_tmp54;
  const s_t hessian_tmp258 = -hessian_tmp129*hessian_tmp203 + hessian_tmp130*hessian_tmp203 + hessian_tmp257;
  const s_t hessian_tmp259 = hessian_tmp127*hessian_tmp73 + hessian_tmp239 - hessian_tmp240;
  const s_t hessian_tmp260 = -hessian_tmp129*hessian_tmp69 + hessian_tmp130*hessian_tmp69 + hessian_tmp259;
  const s_t hessian_tmp261 = hessian_tmp127*hessian_tmp87 - hessian_tmp252 + hessian_tmp253;
  const s_t hessian_tmp262 = -hessian_tmp129*hessian_tmp83 + hessian_tmp130*hessian_tmp83 + hessian_tmp261;
  const s_t hessian_tmp263 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp262 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp258 + ((s_t(1) / s_t(6)))*hessian_tmp260*hessian_tmp30;
  const s_t hessian_tmp264 = adj_lane0*hessian_tmp247 + adj_lane1*hessian_tmp256 + adj_lane2*hessian_tmp263;
  const s_t hessian_tmp265 = adj_lane3*hessian_tmp247 + adj_lane4*hessian_tmp256 + adj_lane5*hessian_tmp263;
  const s_t hessian_tmp266 = adj_lane6*hessian_tmp247 + adj_lane7*hessian_tmp256 + adj_lane8*hessian_tmp263;
  const s_t hessian_tmp267 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp206 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp204 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp205;
  const s_t hessian_tmp268 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp208 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp209 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp210;
  const s_t hessian_tmp269 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp214 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp213 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp212;
  const s_t hessian_tmp270 = adj_lane0*hessian_tmp269 + adj_lane1*hessian_tmp268 + adj_lane2*hessian_tmp267;
  const s_t hessian_tmp271 = adj_lane3*hessian_tmp269 + adj_lane4*hessian_tmp268 + adj_lane5*hessian_tmp267;
  const s_t hessian_tmp272 = adj_lane6*hessian_tmp269 + adj_lane7*hessian_tmp268 + adj_lane8*hessian_tmp267;
  const s_t hessian_tmp273 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp223 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp221 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp219;
  const s_t hessian_tmp274 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp228 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp225 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp226;
  const s_t hessian_tmp275 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp230 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp232 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp231;
  const s_t hessian_tmp276 = adj_lane0*hessian_tmp273 + adj_lane1*hessian_tmp275 + adj_lane2*hessian_tmp274;
  const s_t hessian_tmp277 = adj_lane3*hessian_tmp273 + adj_lane4*hessian_tmp275 + adj_lane5*hessian_tmp274;
  const s_t hessian_tmp278 = adj_lane6*hessian_tmp273 + adj_lane7*hessian_tmp275 + adj_lane8*hessian_tmp274;
  const s_t hessian_tmp279 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp246 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp242 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp238;
  const s_t hessian_tmp280 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp249 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp255 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp251;
  const s_t hessian_tmp281 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp262 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp258 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp260;
  const s_t hessian_tmp282 = adj_lane0*hessian_tmp279 + adj_lane1*hessian_tmp280 + adj_lane2*hessian_tmp281;
  const s_t hessian_tmp283 = adj_lane3*hessian_tmp279 + adj_lane4*hessian_tmp280 + adj_lane5*hessian_tmp281;
  const s_t hessian_tmp284 = adj_lane6*hessian_tmp279 + adj_lane7*hessian_tmp280 + adj_lane8*hessian_tmp281;
  const s_t hessian_tmp285 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp206 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp204 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp205;
  const s_t hessian_tmp286 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp208 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp209 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp210;
  const s_t hessian_tmp287 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp214 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp213 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp212;
  const s_t hessian_tmp288 = adj_lane0*hessian_tmp287 + adj_lane1*hessian_tmp286 + adj_lane2*hessian_tmp285;
  const s_t hessian_tmp289 = adj_lane3*hessian_tmp287 + adj_lane4*hessian_tmp286 + adj_lane5*hessian_tmp285;
  const s_t hessian_tmp290 = adj_lane6*hessian_tmp287 + adj_lane7*hessian_tmp286 + adj_lane8*hessian_tmp285;
  const s_t hessian_tmp291 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp223 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp221 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp219;
  const s_t hessian_tmp292 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp228 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp225 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp226;
  const s_t hessian_tmp293 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp230 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp232 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp231;
  const s_t hessian_tmp294 = adj_lane0*hessian_tmp291 + adj_lane1*hessian_tmp293 + adj_lane2*hessian_tmp292;
  const s_t hessian_tmp295 = adj_lane3*hessian_tmp291 + adj_lane4*hessian_tmp293 + adj_lane5*hessian_tmp292;
  const s_t hessian_tmp296 = adj_lane6*hessian_tmp291 + adj_lane7*hessian_tmp293 + adj_lane8*hessian_tmp292;
  const s_t hessian_tmp297 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp246 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp242 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp238;
  const s_t hessian_tmp298 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp249 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp255 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp251;
  const s_t hessian_tmp299 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp262 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp258 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp260;
  const s_t hessian_tmp300 = adj_lane0*hessian_tmp297 + adj_lane1*hessian_tmp298 + adj_lane2*hessian_tmp299;
  const s_t hessian_tmp301 = adj_lane3*hessian_tmp297 + adj_lane4*hessian_tmp298 + adj_lane5*hessian_tmp299;
  const s_t hessian_tmp302 = adj_lane6*hessian_tmp297 + adj_lane7*hessian_tmp298 + adj_lane8*hessian_tmp299;
  const s_t hessian_tmp303 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp206 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp204 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp205;
  const s_t hessian_tmp304 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp208 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp209 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp210;
  const s_t hessian_tmp305 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp214 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp213 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp212;
  const s_t hessian_tmp306 = adj_lane0*hessian_tmp305 + adj_lane1*hessian_tmp304 + adj_lane2*hessian_tmp303;
  const s_t hessian_tmp307 = adj_lane3*hessian_tmp305 + adj_lane4*hessian_tmp304 + adj_lane5*hessian_tmp303;
  const s_t hessian_tmp308 = adj_lane6*hessian_tmp305 + adj_lane7*hessian_tmp304 + adj_lane8*hessian_tmp303;
  const s_t hessian_tmp309 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp223 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp221 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp219;
  const s_t hessian_tmp310 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp228 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp225 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp226;
  const s_t hessian_tmp311 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp230 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp232 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp231;
  const s_t hessian_tmp312 = adj_lane0*hessian_tmp309 + adj_lane1*hessian_tmp311 + adj_lane2*hessian_tmp310;
  const s_t hessian_tmp313 = adj_lane3*hessian_tmp309 + adj_lane4*hessian_tmp311 + adj_lane5*hessian_tmp310;
  const s_t hessian_tmp314 = adj_lane6*hessian_tmp309 + adj_lane7*hessian_tmp311 + adj_lane8*hessian_tmp310;
  const s_t hessian_tmp315 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp246 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp242 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp238;
  const s_t hessian_tmp316 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp249 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp255 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp251;
  const s_t hessian_tmp317 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp262 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp258 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp260;
  const s_t hessian_tmp318 = adj_lane0*hessian_tmp315 + adj_lane1*hessian_tmp316 + adj_lane2*hessian_tmp317;
  const s_t hessian_tmp319 = adj_lane3*hessian_tmp315 + adj_lane4*hessian_tmp316 + adj_lane5*hessian_tmp317;
  const s_t hessian_tmp320 = adj_lane6*hessian_tmp315 + adj_lane7*hessian_tmp316 + adj_lane8*hessian_tmp317;
  const s_t hessian_tmp321 = -hessian_tmp98;
  const s_t hessian_tmp322 = -hessian_tmp12*hessian_tmp321 + hessian_tmp17*hessian_tmp321 + hessian_tmp99;
  const s_t hessian_tmp323 = -hessian_tmp113;
  const s_t hessian_tmp324 = hessian_tmp119 - hessian_tmp12*hessian_tmp323 + hessian_tmp17*hessian_tmp323;
  const s_t hessian_tmp325 = -hessian_tmp12*hessian_tmp126 + hessian_tmp126*hessian_tmp17 + hessian_tmp132;
  const s_t hessian_tmp326 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp322 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp325 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp324;
  const s_t hessian_tmp327 = -hessian_tmp126*hessian_tmp32 + hessian_tmp126*hessian_tmp34 + hessian_tmp128;
  const s_t hessian_tmp328 = hessian_tmp106 - hessian_tmp32*hessian_tmp321 + hessian_tmp321*hessian_tmp34;
  const s_t hessian_tmp329 = hessian_tmp123 - hessian_tmp32*hessian_tmp323 + hessian_tmp323*hessian_tmp34;
  const s_t hessian_tmp330 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp328 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp327 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp329;
  const s_t hessian_tmp331 = hessian_tmp114 - hessian_tmp323*hessian_tmp43 + hessian_tmp323*hessian_tmp44;
  const s_t hessian_tmp332 = hessian_tmp110 - hessian_tmp321*hessian_tmp43 + hessian_tmp321*hessian_tmp44;
  const s_t hessian_tmp333 = -hessian_tmp126*hessian_tmp43 + hessian_tmp126*hessian_tmp44 + hessian_tmp134;
  const s_t hessian_tmp334 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp332 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp333 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp331;
  const s_t hessian_tmp335 = adj_lane0*hessian_tmp334 + adj_lane1*hessian_tmp326 + adj_lane2*hessian_tmp330;
  const s_t hessian_tmp336 = adj_lane3*hessian_tmp334 + adj_lane4*hessian_tmp326 + adj_lane5*hessian_tmp330;
  const s_t hessian_tmp337 = adj_lane6*hessian_tmp334 + adj_lane7*hessian_tmp326 + adj_lane8*hessian_tmp330;
  const s_t hessian_tmp338 = hessian_tmp237 - hessian_tmp323*hessian_tmp72 + hessian_tmp323*hessian_tmp74;
  const s_t hessian_tmp339 = hessian_tmp250 - hessian_tmp321*hessian_tmp72 + hessian_tmp321*hessian_tmp74;
  const s_t hessian_tmp340 = -hessian_tmp126*hessian_tmp72 + hessian_tmp126*hessian_tmp74 + hessian_tmp259;
  const s_t hessian_tmp341 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp339 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp340 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp338;
  const s_t hessian_tmp342 = -hessian_tmp126*hessian_tmp53 + hessian_tmp126*hessian_tmp55 + hessian_tmp257;
  const s_t hessian_tmp343 = hessian_tmp241 - hessian_tmp323*hessian_tmp53 + hessian_tmp323*hessian_tmp55;
  const s_t hessian_tmp344 = hessian_tmp254 - hessian_tmp321*hessian_tmp53 + hessian_tmp321*hessian_tmp55;
  const s_t hessian_tmp345 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp344 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp342 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp343;
  const s_t hessian_tmp346 = hessian_tmp248 - hessian_tmp321*hessian_tmp86 + hessian_tmp321*hessian_tmp88;
  const s_t hessian_tmp347 = hessian_tmp245 - hessian_tmp323*hessian_tmp86 + hessian_tmp323*hessian_tmp88;
  const s_t hessian_tmp348 = -hessian_tmp126*hessian_tmp86 + hessian_tmp126*hessian_tmp88 + hessian_tmp261;
  const s_t hessian_tmp349 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp346 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp348 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp347;
  const s_t hessian_tmp350 = adj_lane0*hessian_tmp341 + adj_lane1*hessian_tmp349 + adj_lane2*hessian_tmp345;
  const s_t hessian_tmp351 = adj_lane3*hessian_tmp341 + adj_lane4*hessian_tmp349 + adj_lane5*hessian_tmp345;
  const s_t hessian_tmp352 = adj_lane6*hessian_tmp341 + adj_lane7*hessian_tmp349 + adj_lane8*hessian_tmp345;
  const s_t hessian_tmp353 = hessian_tmp10*pow_2(hessian_tmp113) - hessian_tmp115*hessian_tmp323 + hessian_tmp117*hessian_tmp323 + mu;
  const s_t hessian_tmp354 = hessian_tmp116*hessian_tmp98;
  const s_t hessian_tmp355 = -hessian_tmp115*hessian_tmp321 + hessian_tmp117*hessian_tmp321 + hessian_tmp354;
  const s_t hessian_tmp356 = hessian_tmp116*hessian_tmp127;
  const s_t hessian_tmp357 = -hessian_tmp115*hessian_tmp126 + hessian_tmp117*hessian_tmp126 + hessian_tmp356;
  const s_t hessian_tmp358 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp355 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp357 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp353;
  const s_t hessian_tmp359 = hessian_tmp10*pow_2(hessian_tmp98) - hessian_tmp100*hessian_tmp321 + hessian_tmp102*hessian_tmp321 + mu;
  const s_t hessian_tmp360 = -hessian_tmp100*hessian_tmp323 + hessian_tmp102*hessian_tmp323 + hessian_tmp354;
  const s_t hessian_tmp361 = hessian_tmp101*hessian_tmp127;
  const s_t hessian_tmp362 = -hessian_tmp100*hessian_tmp126 + hessian_tmp102*hessian_tmp126 + hessian_tmp361;
  const s_t hessian_tmp363 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp359 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp362 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp360;
  const s_t hessian_tmp364 = hessian_tmp10*pow_2(hessian_tmp127) - hessian_tmp126*hessian_tmp129 + hessian_tmp126*hessian_tmp130 + mu;
  const s_t hessian_tmp365 = -hessian_tmp129*hessian_tmp323 + hessian_tmp130*hessian_tmp323 + hessian_tmp356;
  const s_t hessian_tmp366 = -hessian_tmp129*hessian_tmp321 + hessian_tmp130*hessian_tmp321 + hessian_tmp361;
  const s_t hessian_tmp367 = ((s_t(1) / s_t(6)))*hessian_tmp19*hessian_tmp366 + ((s_t(1) / s_t(6)))*hessian_tmp24*hessian_tmp364 + ((s_t(1) / s_t(6)))*hessian_tmp30*hessian_tmp365;
  const s_t hessian_tmp368 = adj_lane0*hessian_tmp358 + adj_lane1*hessian_tmp363 + adj_lane2*hessian_tmp367;
  const s_t hessian_tmp369 = adj_lane3*hessian_tmp358 + adj_lane4*hessian_tmp363 + adj_lane5*hessian_tmp367;
  const s_t hessian_tmp370 = adj_lane6*hessian_tmp358 + adj_lane7*hessian_tmp363 + adj_lane8*hessian_tmp367;
  const s_t hessian_tmp371 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp322 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp325 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp324;
  const s_t hessian_tmp372 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp328 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp327 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp329;
  const s_t hessian_tmp373 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp332 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp333 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp331;
  const s_t hessian_tmp374 = adj_lane0*hessian_tmp373 + adj_lane1*hessian_tmp371 + adj_lane2*hessian_tmp372;
  const s_t hessian_tmp375 = adj_lane3*hessian_tmp373 + adj_lane4*hessian_tmp371 + adj_lane5*hessian_tmp372;
  const s_t hessian_tmp376 = adj_lane6*hessian_tmp373 + adj_lane7*hessian_tmp371 + adj_lane8*hessian_tmp372;
  const s_t hessian_tmp377 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp339 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp340 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp338;
  const s_t hessian_tmp378 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp344 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp342 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp343;
  const s_t hessian_tmp379 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp346 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp348 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp347;
  const s_t hessian_tmp380 = adj_lane0*hessian_tmp377 + adj_lane1*hessian_tmp379 + adj_lane2*hessian_tmp378;
  const s_t hessian_tmp381 = adj_lane3*hessian_tmp377 + adj_lane4*hessian_tmp379 + adj_lane5*hessian_tmp378;
  const s_t hessian_tmp382 = adj_lane6*hessian_tmp377 + adj_lane7*hessian_tmp379 + adj_lane8*hessian_tmp378;
  const s_t hessian_tmp383 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp355 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp357 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp353;
  const s_t hessian_tmp384 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp359 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp362 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp360;
  const s_t hessian_tmp385 = ((s_t(1) / s_t(6)))*hessian_tmp140*hessian_tmp366 + ((s_t(1) / s_t(6)))*hessian_tmp141*hessian_tmp364 + ((s_t(1) / s_t(6)))*hessian_tmp142*hessian_tmp365;
  const s_t hessian_tmp386 = adj_lane0*hessian_tmp383 + adj_lane1*hessian_tmp384 + adj_lane2*hessian_tmp385;
  const s_t hessian_tmp387 = adj_lane3*hessian_tmp383 + adj_lane4*hessian_tmp384 + adj_lane5*hessian_tmp385;
  const s_t hessian_tmp388 = adj_lane6*hessian_tmp383 + adj_lane7*hessian_tmp384 + adj_lane8*hessian_tmp385;
  const s_t hessian_tmp389 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp322 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp325 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp324;
  const s_t hessian_tmp390 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp328 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp327 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp329;
  const s_t hessian_tmp391 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp332 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp333 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp331;
  const s_t hessian_tmp392 = adj_lane0*hessian_tmp391 + adj_lane1*hessian_tmp389 + adj_lane2*hessian_tmp390;
  const s_t hessian_tmp393 = adj_lane3*hessian_tmp391 + adj_lane4*hessian_tmp389 + adj_lane5*hessian_tmp390;
  const s_t hessian_tmp394 = adj_lane6*hessian_tmp391 + adj_lane7*hessian_tmp389 + adj_lane8*hessian_tmp390;
  const s_t hessian_tmp395 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp339 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp340 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp338;
  const s_t hessian_tmp396 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp344 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp342 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp343;
  const s_t hessian_tmp397 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp346 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp348 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp347;
  const s_t hessian_tmp398 = adj_lane0*hessian_tmp395 + adj_lane1*hessian_tmp397 + adj_lane2*hessian_tmp396;
  const s_t hessian_tmp399 = adj_lane3*hessian_tmp395 + adj_lane4*hessian_tmp397 + adj_lane5*hessian_tmp396;
  const s_t hessian_tmp400 = adj_lane6*hessian_tmp395 + adj_lane7*hessian_tmp397 + adj_lane8*hessian_tmp396;
  const s_t hessian_tmp401 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp355 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp357 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp353;
  const s_t hessian_tmp402 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp359 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp362 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp360;
  const s_t hessian_tmp403 = ((s_t(1) / s_t(6)))*hessian_tmp161*hessian_tmp366 + ((s_t(1) / s_t(6)))*hessian_tmp162*hessian_tmp364 + ((s_t(1) / s_t(6)))*hessian_tmp163*hessian_tmp365;
  const s_t hessian_tmp404 = adj_lane0*hessian_tmp401 + adj_lane1*hessian_tmp402 + adj_lane2*hessian_tmp403;
  const s_t hessian_tmp405 = adj_lane3*hessian_tmp401 + adj_lane4*hessian_tmp402 + adj_lane5*hessian_tmp403;
  const s_t hessian_tmp406 = adj_lane6*hessian_tmp401 + adj_lane7*hessian_tmp402 + adj_lane8*hessian_tmp403;
  const s_t hessian_tmp407 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp322 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp325 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp324;
  const s_t hessian_tmp408 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp328 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp327 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp329;
  const s_t hessian_tmp409 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp332 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp333 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp331;
  const s_t hessian_tmp410 = adj_lane0*hessian_tmp409 + adj_lane1*hessian_tmp407 + adj_lane2*hessian_tmp408;
  const s_t hessian_tmp411 = adj_lane3*hessian_tmp409 + adj_lane4*hessian_tmp407 + adj_lane5*hessian_tmp408;
  const s_t hessian_tmp412 = adj_lane6*hessian_tmp409 + adj_lane7*hessian_tmp407 + adj_lane8*hessian_tmp408;
  const s_t hessian_tmp413 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp339 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp340 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp338;
  const s_t hessian_tmp414 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp344 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp342 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp343;
  const s_t hessian_tmp415 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp346 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp348 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp347;
  const s_t hessian_tmp416 = adj_lane0*hessian_tmp413 + adj_lane1*hessian_tmp415 + adj_lane2*hessian_tmp414;
  const s_t hessian_tmp417 = adj_lane3*hessian_tmp413 + adj_lane4*hessian_tmp415 + adj_lane5*hessian_tmp414;
  const s_t hessian_tmp418 = adj_lane6*hessian_tmp413 + adj_lane7*hessian_tmp415 + adj_lane8*hessian_tmp414;
  const s_t hessian_tmp419 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp355 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp357 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp353;
  const s_t hessian_tmp420 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp359 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp362 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp360;
  const s_t hessian_tmp421 = ((s_t(1) / s_t(6)))*hessian_tmp182*hessian_tmp366 + ((s_t(1) / s_t(6)))*hessian_tmp183*hessian_tmp364 + ((s_t(1) / s_t(6)))*hessian_tmp184*hessian_tmp365;
  const s_t hessian_tmp422 = adj_lane0*hessian_tmp419 + adj_lane1*hessian_tmp420 + adj_lane2*hessian_tmp421;
  const s_t hessian_tmp423 = adj_lane3*hessian_tmp419 + adj_lane4*hessian_tmp420 + adj_lane5*hessian_tmp421;
  const s_t hessian_tmp424 = adj_lane6*hessian_tmp419 + adj_lane7*hessian_tmp420 + adj_lane8*hessian_tmp421;
  element_matrix[0] = -hessian_tmp48 - hessian_tmp49 - hessian_tmp50;
  element_matrix[12] = hessian_tmp48;
  element_matrix[24] = hessian_tmp49;
  element_matrix[36] = hessian_tmp50;
  element_matrix[48] = -hessian_tmp95 - hessian_tmp96 - hessian_tmp97;
  element_matrix[60] = hessian_tmp95;
  element_matrix[72] = hessian_tmp96;
  element_matrix[84] = hessian_tmp97;
  element_matrix[96] = -hessian_tmp137 - hessian_tmp138 - hessian_tmp139;
  element_matrix[108] = hessian_tmp137;
  element_matrix[120] = hessian_tmp138;
  element_matrix[132] = hessian_tmp139;
  element_matrix[1] = -hessian_tmp146 - hessian_tmp147 - hessian_tmp148;
  element_matrix[13] = hessian_tmp146;
  element_matrix[25] = hessian_tmp147;
  element_matrix[37] = hessian_tmp148;
  element_matrix[49] = -hessian_tmp152 - hessian_tmp153 - hessian_tmp154;
  element_matrix[61] = hessian_tmp152;
  element_matrix[73] = hessian_tmp153;
  element_matrix[85] = hessian_tmp154;
  element_matrix[97] = -hessian_tmp158 - hessian_tmp159 - hessian_tmp160;
  element_matrix[109] = hessian_tmp158;
  element_matrix[121] = hessian_tmp159;
  element_matrix[133] = hessian_tmp160;
  element_matrix[2] = -hessian_tmp167 - hessian_tmp168 - hessian_tmp169;
  element_matrix[14] = hessian_tmp167;
  element_matrix[26] = hessian_tmp168;
  element_matrix[38] = hessian_tmp169;
  element_matrix[50] = -hessian_tmp173 - hessian_tmp174 - hessian_tmp175;
  element_matrix[62] = hessian_tmp173;
  element_matrix[74] = hessian_tmp174;
  element_matrix[86] = hessian_tmp175;
  element_matrix[98] = -hessian_tmp179 - hessian_tmp180 - hessian_tmp181;
  element_matrix[110] = hessian_tmp179;
  element_matrix[122] = hessian_tmp180;
  element_matrix[134] = hessian_tmp181;
  element_matrix[3] = -hessian_tmp188 - hessian_tmp189 - hessian_tmp190;
  element_matrix[15] = hessian_tmp188;
  element_matrix[27] = hessian_tmp189;
  element_matrix[39] = hessian_tmp190;
  element_matrix[51] = -hessian_tmp194 - hessian_tmp195 - hessian_tmp196;
  element_matrix[63] = hessian_tmp194;
  element_matrix[75] = hessian_tmp195;
  element_matrix[87] = hessian_tmp196;
  element_matrix[99] = -hessian_tmp200 - hessian_tmp201 - hessian_tmp202;
  element_matrix[111] = hessian_tmp200;
  element_matrix[123] = hessian_tmp201;
  element_matrix[135] = hessian_tmp202;
  element_matrix[4] = -hessian_tmp216 - hessian_tmp217 - hessian_tmp218;
  element_matrix[16] = hessian_tmp216;
  element_matrix[28] = hessian_tmp217;
  element_matrix[40] = hessian_tmp218;
  element_matrix[52] = -hessian_tmp234 - hessian_tmp235 - hessian_tmp236;
  element_matrix[64] = hessian_tmp234;
  element_matrix[76] = hessian_tmp235;
  element_matrix[88] = hessian_tmp236;
  element_matrix[100] = -hessian_tmp264 - hessian_tmp265 - hessian_tmp266;
  element_matrix[112] = hessian_tmp264;
  element_matrix[124] = hessian_tmp265;
  element_matrix[136] = hessian_tmp266;
  element_matrix[5] = -hessian_tmp270 - hessian_tmp271 - hessian_tmp272;
  element_matrix[17] = hessian_tmp270;
  element_matrix[29] = hessian_tmp271;
  element_matrix[41] = hessian_tmp272;
  element_matrix[53] = -hessian_tmp276 - hessian_tmp277 - hessian_tmp278;
  element_matrix[65] = hessian_tmp276;
  element_matrix[77] = hessian_tmp277;
  element_matrix[89] = hessian_tmp278;
  element_matrix[101] = -hessian_tmp282 - hessian_tmp283 - hessian_tmp284;
  element_matrix[113] = hessian_tmp282;
  element_matrix[125] = hessian_tmp283;
  element_matrix[137] = hessian_tmp284;
  element_matrix[6] = -hessian_tmp288 - hessian_tmp289 - hessian_tmp290;
  element_matrix[18] = hessian_tmp288;
  element_matrix[30] = hessian_tmp289;
  element_matrix[42] = hessian_tmp290;
  element_matrix[54] = -hessian_tmp294 - hessian_tmp295 - hessian_tmp296;
  element_matrix[66] = hessian_tmp294;
  element_matrix[78] = hessian_tmp295;
  element_matrix[90] = hessian_tmp296;
  element_matrix[102] = -hessian_tmp300 - hessian_tmp301 - hessian_tmp302;
  element_matrix[114] = hessian_tmp300;
  element_matrix[126] = hessian_tmp301;
  element_matrix[138] = hessian_tmp302;
  element_matrix[7] = -hessian_tmp306 - hessian_tmp307 - hessian_tmp308;
  element_matrix[19] = hessian_tmp306;
  element_matrix[31] = hessian_tmp307;
  element_matrix[43] = hessian_tmp308;
  element_matrix[55] = -hessian_tmp312 - hessian_tmp313 - hessian_tmp314;
  element_matrix[67] = hessian_tmp312;
  element_matrix[79] = hessian_tmp313;
  element_matrix[91] = hessian_tmp314;
  element_matrix[103] = -hessian_tmp318 - hessian_tmp319 - hessian_tmp320;
  element_matrix[115] = hessian_tmp318;
  element_matrix[127] = hessian_tmp319;
  element_matrix[139] = hessian_tmp320;
  element_matrix[8] = -hessian_tmp335 - hessian_tmp336 - hessian_tmp337;
  element_matrix[20] = hessian_tmp335;
  element_matrix[32] = hessian_tmp336;
  element_matrix[44] = hessian_tmp337;
  element_matrix[56] = -hessian_tmp350 - hessian_tmp351 - hessian_tmp352;
  element_matrix[68] = hessian_tmp350;
  element_matrix[80] = hessian_tmp351;
  element_matrix[92] = hessian_tmp352;
  element_matrix[104] = -hessian_tmp368 - hessian_tmp369 - hessian_tmp370;
  element_matrix[116] = hessian_tmp368;
  element_matrix[128] = hessian_tmp369;
  element_matrix[140] = hessian_tmp370;
  element_matrix[9] = -hessian_tmp374 - hessian_tmp375 - hessian_tmp376;
  element_matrix[21] = hessian_tmp374;
  element_matrix[33] = hessian_tmp375;
  element_matrix[45] = hessian_tmp376;
  element_matrix[57] = -hessian_tmp380 - hessian_tmp381 - hessian_tmp382;
  element_matrix[69] = hessian_tmp380;
  element_matrix[81] = hessian_tmp381;
  element_matrix[93] = hessian_tmp382;
  element_matrix[105] = -hessian_tmp386 - hessian_tmp387 - hessian_tmp388;
  element_matrix[117] = hessian_tmp386;
  element_matrix[129] = hessian_tmp387;
  element_matrix[141] = hessian_tmp388;
  element_matrix[10] = -hessian_tmp392 - hessian_tmp393 - hessian_tmp394;
  element_matrix[22] = hessian_tmp392;
  element_matrix[34] = hessian_tmp393;
  element_matrix[46] = hessian_tmp394;
  element_matrix[58] = -hessian_tmp398 - hessian_tmp399 - hessian_tmp400;
  element_matrix[70] = hessian_tmp398;
  element_matrix[82] = hessian_tmp399;
  element_matrix[94] = hessian_tmp400;
  element_matrix[106] = -hessian_tmp404 - hessian_tmp405 - hessian_tmp406;
  element_matrix[118] = hessian_tmp404;
  element_matrix[130] = hessian_tmp405;
  element_matrix[142] = hessian_tmp406;
  element_matrix[11] = -hessian_tmp410 - hessian_tmp411 - hessian_tmp412;
  element_matrix[23] = hessian_tmp410;
  element_matrix[35] = hessian_tmp411;
  element_matrix[47] = hessian_tmp412;
  element_matrix[59] = -hessian_tmp416 - hessian_tmp417 - hessian_tmp418;
  element_matrix[71] = hessian_tmp416;
  element_matrix[83] = hessian_tmp417;
  element_matrix[95] = hessian_tmp418;
  element_matrix[107] = -hessian_tmp422 - hessian_tmp423 - hessian_tmp424;
  element_matrix[119] = hessian_tmp422;
  element_matrix[131] = hessian_tmp423;
  element_matrix[143] = hessian_tmp424;
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_ogden_d3_simplex_tet4_hessian_diag_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(VS > 0, "VS must be positive");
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
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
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
      const s_t pulled_back0 = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      const s_t pulled_back1 = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      const s_t pulled_back2 = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      const s_t pulled_back3 = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      const s_t pulled_back4 = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      const s_t pulled_back5 = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
      const s_t pulled_back6 = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01 + adj_lane2*half_11_02);
      const s_t pulled_back7 = weight2 * (adj_lane3*half_11_00 + adj_lane4*half_11_01 + adj_lane5*half_11_02);
      const s_t pulled_back8 = weight2 * (adj_lane6*half_11_00 + adj_lane7*half_11_01 + adj_lane8*half_11_02);
      const s_t pulled_back9 = weight1 * (adj_lane3*half_11_10 + adj_lane4*half_11_11 + adj_lane5*half_11_12);
      const s_t pulled_back10 = weight2 * (adj_lane6*half_11_10 + adj_lane7*half_11_11 + adj_lane8*half_11_12);
      const s_t pulled_back11 = weight1 * (adj_lane6*half_11_20 + adj_lane7*half_11_21 + adj_lane8*half_11_22);
      const s_t pulled_back12 = weight1 * (adj_lane0*half_22_00 + adj_lane1*half_22_01 + adj_lane2*half_22_02);
      const s_t pulled_back13 = weight2 * (adj_lane3*half_22_00 + adj_lane4*half_22_01 + adj_lane5*half_22_02);
      const s_t pulled_back14 = weight2 * (adj_lane6*half_22_00 + adj_lane7*half_22_01 + adj_lane8*half_22_02);
      const s_t pulled_back15 = weight1 * (adj_lane3*half_22_10 + adj_lane4*half_22_11 + adj_lane5*half_22_12);
      const s_t pulled_back16 = weight2 * (adj_lane6*half_22_10 + adj_lane7*half_22_11 + adj_lane8*half_22_12);
      const s_t pulled_back17 = weight1 * (adj_lane6*half_22_20 + adj_lane7*half_22_21 + adj_lane8*half_22_22);
      out_streams[0][lane] += pulled_back0 + pulled_back1 + pulled_back2 + pulled_back3 + pulled_back4 + pulled_back5;
      out_streams[1][lane] += pulled_back10 + pulled_back11 + pulled_back6 + pulled_back7 + pulled_back8 + pulled_back9;
      out_streams[2][lane] += pulled_back12 + pulled_back13 + pulled_back14 + pulled_back15 + pulled_back16 + pulled_back17;
      out_streams[3][lane] += pulled_back0;
      out_streams[4][lane] += pulled_back6;
      out_streams[5][lane] += pulled_back12;
      out_streams[6][lane] += pulled_back3;
      out_streams[7][lane] += pulled_back9;
      out_streams[8][lane] += pulled_back15;
      out_streams[9][lane] += pulled_back5;
      out_streams[10][lane] += pulled_back11;
      out_streams[11][lane] += pulled_back17;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_ogden_d3_simplex_hessian_diag_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NO = 3;
  static constexpr int NP = 6;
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
      const s_t gref[ND] = {grad_ref_x[q * NS + shape], grad_ref_y[q * NS + shape], grad_ref_z[q * NS + shape]};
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
      const s_t adj_lane4 = adj4[goff];
      const s_t adj_lane5 = adj5[goff];
      const s_t adj_lane6 = adj6[goff];
      const s_t adj_lane7 = adj7[goff];
      const s_t adj_lane8 = adj8[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_values[0][lane];
      const s_t gu_ref1 = gu_ref_values[1][lane];
      const s_t gu_ref2 = gu_ref_values[2][lane];
      const s_t gu_ref3 = gu_ref_values[3][lane];
      const s_t gu_ref4 = gu_ref_values[4][lane];
      const s_t gu_ref5 = gu_ref_values[5][lane];
      const s_t gu_ref6 = gu_ref_values[6][lane];
      const s_t gu_ref7 = gu_ref_values[7][lane];
      const s_t gu_ref8 = gu_ref_values[8][lane];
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
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref0 = grad_ref_x[q * NS + shape];
      const s_t gref1 = grad_ref_y[q * NS + shape];
      const s_t gref2 = grad_ref_z[q * NS + shape];
      const s_t w0 = gref0 * gref0;
      const s_t w1 = gref0 * gref1;
      const s_t w2 = gref0 * gref2;
      const s_t w3 = gref1 * gref1;
      const s_t w4 = gref1 * gref2;
      const s_t w5 = gref2 * gref2;
      for (int o = 0; o < NO; ++o) {
        s_t *const RSTR out = out_streams[shape * NO + o];
        const int at0 = o * NP + 0;
        const int at1 = o * NP + 1;
        const int at2 = o * NP + 2;
        const int at3 = o * NP + 3;
        const int at4 = o * NP + 4;
        const int at5 = o * NP + 5;
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out[lane] += w0 * pulled_back[at0][lane] + w1 * pulled_back[at1][lane] + w2 * pulled_back[at2][lane] + w3 * pulled_back[at3][lane] + w4 * pulled_back[at4][lane] + w5 * pulled_back[at5][lane];
        }
      }
    }
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void neohookean_ogden_d3_simplex_tet4_hessian_block_diag_sym_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(VS > 0, "VS must be positive");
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
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = -(u_streams[0][lane]) + u_streams[3][lane];
      const s_t gu_ref1 = -(u_streams[0][lane]) + u_streams[6][lane];
      const s_t gu_ref2 = -(u_streams[0][lane]) + u_streams[9][lane];
      const s_t gu_ref3 = -(u_streams[1][lane]) + u_streams[4][lane];
      const s_t gu_ref4 = -(u_streams[1][lane]) + u_streams[7][lane];
      const s_t gu_ref5 = -(u_streams[1][lane]) + u_streams[10][lane];
      const s_t gu_ref6 = -(u_streams[2][lane]) + u_streams[5][lane];
      const s_t gu_ref7 = -(u_streams[2][lane]) + u_streams[8][lane];
      const s_t gu_ref8 = -(u_streams[2][lane]) + u_streams[11][lane];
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
      const s_t pulled_back0 = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      const s_t pulled_back1 = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      const s_t pulled_back2 = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      const s_t pulled_back3 = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      const s_t pulled_back4 = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      const s_t pulled_back5 = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
      const s_t pulled_back6 = weight1 * (adj_lane0*half_01_00 + adj_lane1*half_01_01 + adj_lane2*half_01_02);
      const s_t pulled_back7 = weight1 * (adj_lane0*half_01_10 + adj_lane1*half_01_11 + adj_lane2*half_01_12 + adj_lane3*half_01_00 + adj_lane4*half_01_01 + adj_lane5*half_01_02);
      const s_t pulled_back8 = weight1 * (adj_lane0*half_01_20 + adj_lane1*half_01_21 + adj_lane2*half_01_22 + adj_lane6*half_01_00 + adj_lane7*half_01_01 + adj_lane8*half_01_02);
      const s_t pulled_back9 = weight1 * (adj_lane3*half_01_10 + adj_lane4*half_01_11 + adj_lane5*half_01_12);
      const s_t pulled_back10 = weight1 * (adj_lane3*half_01_20 + adj_lane4*half_01_21 + adj_lane5*half_01_22 + adj_lane6*half_01_10 + adj_lane7*half_01_11 + adj_lane8*half_01_12);
      const s_t pulled_back11 = weight1 * (adj_lane6*half_01_20 + adj_lane7*half_01_21 + adj_lane8*half_01_22);
      const s_t pulled_back12 = weight1 * (adj_lane0*half_02_00 + adj_lane1*half_02_01 + adj_lane2*half_02_02);
      const s_t pulled_back13 = weight1 * (adj_lane0*half_02_10 + adj_lane1*half_02_11 + adj_lane2*half_02_12 + adj_lane3*half_02_00 + adj_lane4*half_02_01 + adj_lane5*half_02_02);
      const s_t pulled_back14 = weight1 * (adj_lane0*half_02_20 + adj_lane1*half_02_21 + adj_lane2*half_02_22 + adj_lane6*half_02_00 + adj_lane7*half_02_01 + adj_lane8*half_02_02);
      const s_t pulled_back15 = weight1 * (adj_lane3*half_02_10 + adj_lane4*half_02_11 + adj_lane5*half_02_12);
      const s_t pulled_back16 = weight1 * (adj_lane3*half_02_20 + adj_lane4*half_02_21 + adj_lane5*half_02_22 + adj_lane6*half_02_10 + adj_lane7*half_02_11 + adj_lane8*half_02_12);
      const s_t pulled_back17 = weight1 * (adj_lane6*half_02_20 + adj_lane7*half_02_21 + adj_lane8*half_02_22);
      const s_t pulled_back18 = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01 + adj_lane2*half_11_02);
      const s_t pulled_back19 = weight2 * (adj_lane3*half_11_00 + adj_lane4*half_11_01 + adj_lane5*half_11_02);
      const s_t pulled_back20 = weight2 * (adj_lane6*half_11_00 + adj_lane7*half_11_01 + adj_lane8*half_11_02);
      const s_t pulled_back21 = weight1 * (adj_lane3*half_11_10 + adj_lane4*half_11_11 + adj_lane5*half_11_12);
      const s_t pulled_back22 = weight2 * (adj_lane6*half_11_10 + adj_lane7*half_11_11 + adj_lane8*half_11_12);
      const s_t pulled_back23 = weight1 * (adj_lane6*half_11_20 + adj_lane7*half_11_21 + adj_lane8*half_11_22);
      const s_t pulled_back24 = weight1 * (adj_lane0*half_12_00 + adj_lane1*half_12_01 + adj_lane2*half_12_02);
      const s_t pulled_back25 = weight1 * (adj_lane0*half_12_10 + adj_lane1*half_12_11 + adj_lane2*half_12_12 + adj_lane3*half_12_00 + adj_lane4*half_12_01 + adj_lane5*half_12_02);
      const s_t pulled_back26 = weight1 * (adj_lane0*half_12_20 + adj_lane1*half_12_21 + adj_lane2*half_12_22 + adj_lane6*half_12_00 + adj_lane7*half_12_01 + adj_lane8*half_12_02);
      const s_t pulled_back27 = weight1 * (adj_lane3*half_12_10 + adj_lane4*half_12_11 + adj_lane5*half_12_12);
      const s_t pulled_back28 = weight1 * (adj_lane3*half_12_20 + adj_lane4*half_12_21 + adj_lane5*half_12_22 + adj_lane6*half_12_10 + adj_lane7*half_12_11 + adj_lane8*half_12_12);
      const s_t pulled_back29 = weight1 * (adj_lane6*half_12_20 + adj_lane7*half_12_21 + adj_lane8*half_12_22);
      const s_t pulled_back30 = weight1 * (adj_lane0*half_22_00 + adj_lane1*half_22_01 + adj_lane2*half_22_02);
      const s_t pulled_back31 = weight2 * (adj_lane3*half_22_00 + adj_lane4*half_22_01 + adj_lane5*half_22_02);
      const s_t pulled_back32 = weight2 * (adj_lane6*half_22_00 + adj_lane7*half_22_01 + adj_lane8*half_22_02);
      const s_t pulled_back33 = weight1 * (adj_lane3*half_22_10 + adj_lane4*half_22_11 + adj_lane5*half_22_12);
      const s_t pulled_back34 = weight2 * (adj_lane6*half_22_10 + adj_lane7*half_22_11 + adj_lane8*half_22_12);
      const s_t pulled_back35 = weight1 * (adj_lane6*half_22_20 + adj_lane7*half_22_21 + adj_lane8*half_22_22);
      out_streams[0][lane] += pulled_back0 + pulled_back1 + pulled_back2 + pulled_back3 + pulled_back4 + pulled_back5;
      out_streams[1][lane] += pulled_back10 + pulled_back11 + pulled_back6 + pulled_back7 + pulled_back8 + pulled_back9;
      out_streams[2][lane] += pulled_back12 + pulled_back13 + pulled_back14 + pulled_back15 + pulled_back16 + pulled_back17;
      out_streams[3][lane] += pulled_back18 + pulled_back19 + pulled_back20 + pulled_back21 + pulled_back22 + pulled_back23;
      out_streams[4][lane] += pulled_back24 + pulled_back25 + pulled_back26 + pulled_back27 + pulled_back28 + pulled_back29;
      out_streams[5][lane] += pulled_back30 + pulled_back31 + pulled_back32 + pulled_back33 + pulled_back34 + pulled_back35;
      out_streams[6][lane] += pulled_back0;
      out_streams[7][lane] += pulled_back6;
      out_streams[8][lane] += pulled_back12;
      out_streams[9][lane] += pulled_back18;
      out_streams[10][lane] += pulled_back24;
      out_streams[11][lane] += pulled_back30;
      out_streams[12][lane] += pulled_back3;
      out_streams[13][lane] += pulled_back9;
      out_streams[14][lane] += pulled_back15;
      out_streams[15][lane] += pulled_back21;
      out_streams[16][lane] += pulled_back27;
      out_streams[17][lane] += pulled_back33;
      out_streams[18][lane] += pulled_back5;
      out_streams[19][lane] += pulled_back11;
      out_streams[20][lane] += pulled_back17;
      out_streams[21][lane] += pulled_back23;
      out_streams[22][lane] += pulled_back29;
      out_streams[23][lane] += pulled_back35;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void neohookean_ogden_d3_simplex_hessian_block_diag_sym_block(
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
        const s_t lmbda,
        const s_t mu,
        const s_t *const RSTR u_streams[NS * 3],
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NO = 6;
  static constexpr int NP = 6;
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
      const s_t gref[ND] = {grad_ref_x[q * NS + shape], grad_ref_y[q * NS + shape], grad_ref_z[q * NS + shape]};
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
      const s_t adj_lane4 = adj4[goff];
      const s_t adj_lane5 = adj5[goff];
      const s_t adj_lane6 = adj6[goff];
      const s_t adj_lane7 = adj7[goff];
      const s_t adj_lane8 = adj8[goff];
      const s_t det_lane0 = det0[goff];
      const s_t idet = s_t(1) / det_lane0;
      const s_t gu_ref0 = gu_ref_values[0][lane];
      const s_t gu_ref1 = gu_ref_values[1][lane];
      const s_t gu_ref2 = gu_ref_values[2][lane];
      const s_t gu_ref3 = gu_ref_values[3][lane];
      const s_t gu_ref4 = gu_ref_values[4][lane];
      const s_t gu_ref5 = gu_ref_values[5][lane];
      const s_t gu_ref6 = gu_ref_values[6][lane];
      const s_t gu_ref7 = gu_ref_values[7][lane];
      const s_t gu_ref8 = gu_ref_values[8][lane];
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
    for (int shape = 0; shape < NS; ++shape) {
      const s_t gref0 = grad_ref_x[q * NS + shape];
      const s_t gref1 = grad_ref_y[q * NS + shape];
      const s_t gref2 = grad_ref_z[q * NS + shape];
      const s_t w0 = gref0 * gref0;
      const s_t w1 = gref0 * gref1;
      const s_t w2 = gref0 * gref2;
      const s_t w3 = gref1 * gref1;
      const s_t w4 = gref1 * gref2;
      const s_t w5 = gref2 * gref2;
      for (int o = 0; o < NO; ++o) {
        s_t *const RSTR out = out_streams[shape * NO + o];
        const int at0 = o * NP + 0;
        const int at1 = o * NP + 1;
        const int at2 = o * NP + 2;
        const int at3 = o * NP + 3;
        const int at4 = o * NP + 4;
        const int at5 = o * NP + 5;
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          out[lane] += w0 * pulled_back[at0][lane] + w1 * pulled_back[at1][lane] + w2 * pulled_back[at2][lane] + w3 * pulled_back[at3][lane] + w4 * pulled_back[at4][lane] + w5 * pulled_back[at5][lane];
        }
      }
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
