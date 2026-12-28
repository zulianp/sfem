#ifndef LINEAR_ELASTICITY_D3_SIMPLEX_HESSIAN_HPP
#define LINEAR_ELASTICITY_D3_SIMPLEX_HESSIAN_HPP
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

template <typename s_t, int NQ, int NS>
static SFEM_INLINE void linear_elasticity_d3_simplex_direct_hessian_reference_element_matrix(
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
    s_t D[81];
    const s_t weak_hess_tmp0 = lmbda + s_t(2)*mu;
    D[0] = weak_hess_tmp0;
    D[1] = s_t(0);
    D[2] = s_t(0);
    D[3] = s_t(0);
    D[4] = lmbda;
    D[5] = s_t(0);
    D[6] = s_t(0);
    D[7] = s_t(0);
    D[8] = lmbda;
    D[10] = mu;
    D[11] = s_t(0);
    D[12] = mu;
    D[13] = s_t(0);
    D[14] = s_t(0);
    D[15] = s_t(0);
    D[16] = s_t(0);
    D[17] = s_t(0);
    D[20] = mu;
    D[21] = s_t(0);
    D[22] = s_t(0);
    D[23] = s_t(0);
    D[24] = mu;
    D[25] = s_t(0);
    D[26] = s_t(0);
    D[30] = mu;
    D[31] = s_t(0);
    D[32] = s_t(0);
    D[33] = s_t(0);
    D[34] = s_t(0);
    D[35] = s_t(0);
    D[40] = weak_hess_tmp0;
    D[41] = s_t(0);
    D[42] = s_t(0);
    D[43] = s_t(0);
    D[44] = lmbda;
    D[50] = mu;
    D[51] = s_t(0);
    D[52] = mu;
    D[53] = s_t(0);
    D[60] = mu;
    D[61] = s_t(0);
    D[62] = s_t(0);
    D[70] = mu;
    D[71] = s_t(0);
    D[80] = weak_hess_tmp0;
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
  mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
}

template <typename s_t, int NS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet4_direct_hessian_element_matrix(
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
  const s_t hessian_tmp0 = -adj_lane1 - adj_lane4 - adj_lane7;
  const s_t hessian_tmp1 = idet*mu;
  const s_t hessian_tmp2 = ((s_t(1) / s_t(6)))*hessian_tmp1;
  const s_t hessian_tmp3 = hessian_tmp0*hessian_tmp2;
  const s_t hessian_tmp4 = adj_lane1*hessian_tmp3;
  const s_t hessian_tmp5 = -adj_lane2 - adj_lane5 - adj_lane8;
  const s_t hessian_tmp6 = hessian_tmp2*hessian_tmp5;
  const s_t hessian_tmp7 = adj_lane2*hessian_tmp6;
  const s_t hessian_tmp8 = -adj_lane0 - adj_lane3 - adj_lane6;
  const s_t hessian_tmp9 = idet*lmbda;
  const s_t hessian_tmp10 = hessian_tmp8*hessian_tmp9;
  const s_t hessian_tmp11 = s_t(2)*hessian_tmp1;
  const s_t hessian_tmp12 = ((s_t(1) / s_t(6)))*hessian_tmp10 + ((s_t(1) / s_t(6)))*hessian_tmp11*hessian_tmp8;
  const s_t hessian_tmp13 = adj_lane0*hessian_tmp12 + hessian_tmp4 + hessian_tmp7;
  const s_t hessian_tmp14 = adj_lane4*hessian_tmp3;
  const s_t hessian_tmp15 = adj_lane5*hessian_tmp6;
  const s_t hessian_tmp16 = adj_lane3*hessian_tmp12 + hessian_tmp14 + hessian_tmp15;
  const s_t hessian_tmp17 = adj_lane7*hessian_tmp3;
  const s_t hessian_tmp18 = adj_lane8*hessian_tmp6;
  const s_t hessian_tmp19 = adj_lane6*hessian_tmp12 + hessian_tmp17 + hessian_tmp18;
  const s_t hessian_tmp20 = ((s_t(1) / s_t(6)))*hessian_tmp10;
  const s_t hessian_tmp21 = adj_lane0*hessian_tmp3 + adj_lane1*hessian_tmp20;
  const s_t hessian_tmp22 = adj_lane3*hessian_tmp3 + adj_lane4*hessian_tmp20;
  const s_t hessian_tmp23 = adj_lane6*hessian_tmp3 + adj_lane7*hessian_tmp20;
  const s_t hessian_tmp24 = adj_lane0*hessian_tmp6 + adj_lane2*hessian_tmp20;
  const s_t hessian_tmp25 = adj_lane3*hessian_tmp6 + adj_lane5*hessian_tmp20;
  const s_t hessian_tmp26 = adj_lane6*hessian_tmp6 + adj_lane8*hessian_tmp20;
  const s_t hessian_tmp27 = pow_2(adj_lane1)*hessian_tmp2;
  const s_t hessian_tmp28 = pow_2(adj_lane2)*hessian_tmp2;
  const s_t hessian_tmp29 = adj_lane0*hessian_tmp9;
  const s_t hessian_tmp30 = ((s_t(1) / s_t(6)))*adj_lane0*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp29;
  const s_t hessian_tmp31 = adj_lane0*hessian_tmp30 + hessian_tmp27 + hessian_tmp28;
  const s_t hessian_tmp32 = adj_lane1*hessian_tmp2;
  const s_t hessian_tmp33 = adj_lane4*hessian_tmp32;
  const s_t hessian_tmp34 = adj_lane2*hessian_tmp2;
  const s_t hessian_tmp35 = adj_lane5*hessian_tmp34;
  const s_t hessian_tmp36 = hessian_tmp33 + hessian_tmp35;
  const s_t hessian_tmp37 = adj_lane3*hessian_tmp30 + hessian_tmp36;
  const s_t hessian_tmp38 = adj_lane7*hessian_tmp32;
  const s_t hessian_tmp39 = adj_lane8*hessian_tmp34;
  const s_t hessian_tmp40 = hessian_tmp38 + hessian_tmp39;
  const s_t hessian_tmp41 = adj_lane6*hessian_tmp30 + hessian_tmp40;
  const s_t hessian_tmp42 = ((s_t(1) / s_t(6)))*hessian_tmp29;
  const s_t hessian_tmp43 = adj_lane0*hessian_tmp32 + adj_lane1*hessian_tmp42;
  const s_t hessian_tmp44 = adj_lane3*hessian_tmp32 + adj_lane4*hessian_tmp42;
  const s_t hessian_tmp45 = adj_lane6*hessian_tmp32 + adj_lane7*hessian_tmp42;
  const s_t hessian_tmp46 = adj_lane0*hessian_tmp34 + adj_lane2*hessian_tmp42;
  const s_t hessian_tmp47 = adj_lane3*hessian_tmp34 + adj_lane5*hessian_tmp42;
  const s_t hessian_tmp48 = adj_lane6*hessian_tmp34 + adj_lane8*hessian_tmp42;
  const s_t hessian_tmp49 = adj_lane3*hessian_tmp9;
  const s_t hessian_tmp50 = ((s_t(1) / s_t(6)))*adj_lane3*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp49;
  const s_t hessian_tmp51 = adj_lane0*hessian_tmp50 + hessian_tmp36;
  const s_t hessian_tmp52 = pow_2(adj_lane4)*hessian_tmp2;
  const s_t hessian_tmp53 = pow_2(adj_lane5)*hessian_tmp2;
  const s_t hessian_tmp54 = adj_lane3*hessian_tmp50 + hessian_tmp52 + hessian_tmp53;
  const s_t hessian_tmp55 = adj_lane4*hessian_tmp2;
  const s_t hessian_tmp56 = adj_lane7*hessian_tmp55;
  const s_t hessian_tmp57 = adj_lane5*hessian_tmp2;
  const s_t hessian_tmp58 = adj_lane8*hessian_tmp57;
  const s_t hessian_tmp59 = hessian_tmp56 + hessian_tmp58;
  const s_t hessian_tmp60 = adj_lane6*hessian_tmp50 + hessian_tmp59;
  const s_t hessian_tmp61 = ((s_t(1) / s_t(6)))*hessian_tmp49;
  const s_t hessian_tmp62 = adj_lane0*hessian_tmp55 + adj_lane1*hessian_tmp61;
  const s_t hessian_tmp63 = adj_lane3*hessian_tmp55 + adj_lane4*hessian_tmp61;
  const s_t hessian_tmp64 = adj_lane6*hessian_tmp55 + adj_lane7*hessian_tmp61;
  const s_t hessian_tmp65 = adj_lane0*hessian_tmp57 + adj_lane2*hessian_tmp61;
  const s_t hessian_tmp66 = adj_lane3*hessian_tmp57 + adj_lane5*hessian_tmp61;
  const s_t hessian_tmp67 = adj_lane6*hessian_tmp57 + adj_lane8*hessian_tmp61;
  const s_t hessian_tmp68 = adj_lane6*hessian_tmp9;
  const s_t hessian_tmp69 = ((s_t(1) / s_t(6)))*adj_lane6*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp68;
  const s_t hessian_tmp70 = adj_lane0*hessian_tmp69 + hessian_tmp40;
  const s_t hessian_tmp71 = adj_lane3*hessian_tmp69 + hessian_tmp59;
  const s_t hessian_tmp72 = pow_2(adj_lane7)*hessian_tmp2;
  const s_t hessian_tmp73 = pow_2(adj_lane8)*hessian_tmp2;
  const s_t hessian_tmp74 = adj_lane6*hessian_tmp69 + hessian_tmp72 + hessian_tmp73;
  const s_t hessian_tmp75 = adj_lane7*hessian_tmp2;
  const s_t hessian_tmp76 = ((s_t(1) / s_t(6)))*hessian_tmp68;
  const s_t hessian_tmp77 = adj_lane0*hessian_tmp75 + adj_lane1*hessian_tmp76;
  const s_t hessian_tmp78 = adj_lane3*hessian_tmp75 + adj_lane4*hessian_tmp76;
  const s_t hessian_tmp79 = adj_lane6*hessian_tmp75 + adj_lane7*hessian_tmp76;
  const s_t hessian_tmp80 = adj_lane8*hessian_tmp2;
  const s_t hessian_tmp81 = adj_lane0*hessian_tmp80 + adj_lane2*hessian_tmp76;
  const s_t hessian_tmp82 = adj_lane3*hessian_tmp80 + adj_lane5*hessian_tmp76;
  const s_t hessian_tmp83 = adj_lane6*hessian_tmp80 + adj_lane8*hessian_tmp76;
  const s_t hessian_tmp84 = hessian_tmp0*hessian_tmp42 + hessian_tmp32*hessian_tmp8;
  const s_t hessian_tmp85 = hessian_tmp0*hessian_tmp61 + hessian_tmp55*hessian_tmp8;
  const s_t hessian_tmp86 = hessian_tmp0*hessian_tmp76 + hessian_tmp75*hessian_tmp8;
  const s_t hessian_tmp87 = hessian_tmp2*hessian_tmp8;
  const s_t hessian_tmp88 = adj_lane0*hessian_tmp87;
  const s_t hessian_tmp89 = hessian_tmp0*hessian_tmp9;
  const s_t hessian_tmp90 = ((s_t(1) / s_t(6)))*hessian_tmp0*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp89;
  const s_t hessian_tmp91 = adj_lane1*hessian_tmp90 + hessian_tmp7 + hessian_tmp88;
  const s_t hessian_tmp92 = adj_lane3*hessian_tmp87;
  const s_t hessian_tmp93 = adj_lane4*hessian_tmp90 + hessian_tmp15 + hessian_tmp92;
  const s_t hessian_tmp94 = adj_lane6*hessian_tmp87;
  const s_t hessian_tmp95 = adj_lane7*hessian_tmp90 + hessian_tmp18 + hessian_tmp94;
  const s_t hessian_tmp96 = ((s_t(1) / s_t(6)))*hessian_tmp89;
  const s_t hessian_tmp97 = adj_lane1*hessian_tmp6 + adj_lane2*hessian_tmp96;
  const s_t hessian_tmp98 = adj_lane4*hessian_tmp6 + adj_lane5*hessian_tmp96;
  const s_t hessian_tmp99 = adj_lane7*hessian_tmp6 + adj_lane8*hessian_tmp96;
  const s_t hessian_tmp100 = pow_2(adj_lane0)*hessian_tmp2;
  const s_t hessian_tmp101 = adj_lane1*hessian_tmp9;
  const s_t hessian_tmp102 = ((s_t(1) / s_t(6)))*adj_lane1*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp101;
  const s_t hessian_tmp103 = adj_lane1*hessian_tmp102 + hessian_tmp100 + hessian_tmp28;
  const s_t hessian_tmp104 = adj_lane0*hessian_tmp2;
  const s_t hessian_tmp105 = adj_lane3*hessian_tmp104;
  const s_t hessian_tmp106 = hessian_tmp105 + hessian_tmp35;
  const s_t hessian_tmp107 = adj_lane4*hessian_tmp102 + hessian_tmp106;
  const s_t hessian_tmp108 = adj_lane6*hessian_tmp104;
  const s_t hessian_tmp109 = hessian_tmp108 + hessian_tmp39;
  const s_t hessian_tmp110 = adj_lane7*hessian_tmp102 + hessian_tmp109;
  const s_t hessian_tmp111 = ((s_t(1) / s_t(6)))*hessian_tmp101;
  const s_t hessian_tmp112 = adj_lane2*hessian_tmp111 + adj_lane2*hessian_tmp32;
  const s_t hessian_tmp113 = adj_lane4*hessian_tmp34 + adj_lane5*hessian_tmp111;
  const s_t hessian_tmp114 = adj_lane7*hessian_tmp34 + adj_lane8*hessian_tmp111;
  const s_t hessian_tmp115 = adj_lane4*hessian_tmp9;
  const s_t hessian_tmp116 = ((s_t(1) / s_t(6)))*adj_lane4*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp115;
  const s_t hessian_tmp117 = adj_lane1*hessian_tmp116 + hessian_tmp106;
  const s_t hessian_tmp118 = pow_2(adj_lane3)*hessian_tmp2;
  const s_t hessian_tmp119 = adj_lane4*hessian_tmp116 + hessian_tmp118 + hessian_tmp53;
  const s_t hessian_tmp120 = adj_lane3*adj_lane6*hessian_tmp2;
  const s_t hessian_tmp121 = hessian_tmp120 + hessian_tmp58;
  const s_t hessian_tmp122 = adj_lane7*hessian_tmp116 + hessian_tmp121;
  const s_t hessian_tmp123 = ((s_t(1) / s_t(6)))*hessian_tmp115;
  const s_t hessian_tmp124 = adj_lane2*hessian_tmp123 + adj_lane5*hessian_tmp32;
  const s_t hessian_tmp125 = adj_lane5*hessian_tmp123 + adj_lane5*hessian_tmp55;
  const s_t hessian_tmp126 = adj_lane7*hessian_tmp57 + adj_lane8*hessian_tmp123;
  const s_t hessian_tmp127 = adj_lane7*hessian_tmp9;
  const s_t hessian_tmp128 = ((s_t(1) / s_t(6)))*adj_lane7*hessian_tmp11 + ((s_t(1) / s_t(6)))*hessian_tmp127;
  const s_t hessian_tmp129 = adj_lane1*hessian_tmp128 + hessian_tmp109;
  const s_t hessian_tmp130 = adj_lane4*hessian_tmp128 + hessian_tmp121;
  const s_t hessian_tmp131 = pow_2(adj_lane6)*hessian_tmp2;
  const s_t hessian_tmp132 = adj_lane7*hessian_tmp128 + hessian_tmp131 + hessian_tmp73;
  const s_t hessian_tmp133 = ((s_t(1) / s_t(6)))*hessian_tmp127;
  const s_t hessian_tmp134 = adj_lane2*hessian_tmp133 + adj_lane8*hessian_tmp32;
  const s_t hessian_tmp135 = adj_lane5*hessian_tmp133 + adj_lane8*hessian_tmp55;
  const s_t hessian_tmp136 = adj_lane8*hessian_tmp133 + adj_lane8*hessian_tmp75;
  const s_t hessian_tmp137 = hessian_tmp34*hessian_tmp8 + hessian_tmp42*hessian_tmp5;
  const s_t hessian_tmp138 = hessian_tmp5*hessian_tmp61 + hessian_tmp57*hessian_tmp8;
  const s_t hessian_tmp139 = hessian_tmp5*hessian_tmp76 + hessian_tmp8*hessian_tmp80;
  const s_t hessian_tmp140 = adj_lane2*hessian_tmp3 + hessian_tmp111*hessian_tmp5;
  const s_t hessian_tmp141 = adj_lane5*hessian_tmp3 + hessian_tmp123*hessian_tmp5;
  const s_t hessian_tmp142 = adj_lane8*hessian_tmp3 + hessian_tmp133*hessian_tmp5;
  const s_t hessian_tmp143 = ((s_t(1) / s_t(6)))*hessian_tmp11*hessian_tmp5 + ((s_t(1) / s_t(6)))*hessian_tmp5*hessian_tmp9;
  const s_t hessian_tmp144 = adj_lane2*hessian_tmp143 + hessian_tmp4 + hessian_tmp88;
  const s_t hessian_tmp145 = adj_lane5*hessian_tmp143 + hessian_tmp14 + hessian_tmp92;
  const s_t hessian_tmp146 = adj_lane8*hessian_tmp143 + hessian_tmp17 + hessian_tmp94;
  const s_t hessian_tmp147 = ((s_t(1) / s_t(6)))*adj_lane2*hessian_tmp11 + ((s_t(1) / s_t(6)))*adj_lane2*hessian_tmp9;
  const s_t hessian_tmp148 = adj_lane2*hessian_tmp147 + hessian_tmp100 + hessian_tmp27;
  const s_t hessian_tmp149 = hessian_tmp105 + hessian_tmp33;
  const s_t hessian_tmp150 = adj_lane5*hessian_tmp147 + hessian_tmp149;
  const s_t hessian_tmp151 = hessian_tmp108 + hessian_tmp38;
  const s_t hessian_tmp152 = adj_lane8*hessian_tmp147 + hessian_tmp151;
  const s_t hessian_tmp153 = ((s_t(1) / s_t(6)))*adj_lane5*hessian_tmp11 + ((s_t(1) / s_t(6)))*adj_lane5*hessian_tmp9;
  const s_t hessian_tmp154 = adj_lane2*hessian_tmp153 + hessian_tmp149;
  const s_t hessian_tmp155 = adj_lane5*hessian_tmp153 + hessian_tmp118 + hessian_tmp52;
  const s_t hessian_tmp156 = hessian_tmp120 + hessian_tmp56;
  const s_t hessian_tmp157 = adj_lane8*hessian_tmp153 + hessian_tmp156;
  const s_t hessian_tmp158 = ((s_t(1) / s_t(6)))*adj_lane8*hessian_tmp11 + ((s_t(1) / s_t(6)))*adj_lane8*hessian_tmp9;
  const s_t hessian_tmp159 = adj_lane2*hessian_tmp158 + hessian_tmp151;
  const s_t hessian_tmp160 = adj_lane5*hessian_tmp158 + hessian_tmp156;
  const s_t hessian_tmp161 = adj_lane8*hessian_tmp158 + hessian_tmp131 + hessian_tmp72;
  element_matrix[0] = -hessian_tmp13 - hessian_tmp16 - hessian_tmp19;
  element_matrix[12] = hessian_tmp13;
  element_matrix[24] = hessian_tmp16;
  element_matrix[36] = hessian_tmp19;
  element_matrix[48] = -hessian_tmp21 - hessian_tmp22 - hessian_tmp23;
  element_matrix[60] = hessian_tmp21;
  element_matrix[72] = hessian_tmp22;
  element_matrix[84] = hessian_tmp23;
  element_matrix[96] = -hessian_tmp24 - hessian_tmp25 - hessian_tmp26;
  element_matrix[108] = hessian_tmp24;
  element_matrix[120] = hessian_tmp25;
  element_matrix[132] = hessian_tmp26;
  element_matrix[1] = -hessian_tmp31 - hessian_tmp37 - hessian_tmp41;
  element_matrix[13] = hessian_tmp31;
  element_matrix[25] = hessian_tmp37;
  element_matrix[37] = hessian_tmp41;
  element_matrix[49] = -hessian_tmp43 - hessian_tmp44 - hessian_tmp45;
  element_matrix[61] = hessian_tmp43;
  element_matrix[73] = hessian_tmp44;
  element_matrix[85] = hessian_tmp45;
  element_matrix[97] = -hessian_tmp46 - hessian_tmp47 - hessian_tmp48;
  element_matrix[109] = hessian_tmp46;
  element_matrix[121] = hessian_tmp47;
  element_matrix[133] = hessian_tmp48;
  element_matrix[2] = -hessian_tmp51 - hessian_tmp54 - hessian_tmp60;
  element_matrix[14] = hessian_tmp51;
  element_matrix[26] = hessian_tmp54;
  element_matrix[38] = hessian_tmp60;
  element_matrix[50] = -hessian_tmp62 - hessian_tmp63 - hessian_tmp64;
  element_matrix[62] = hessian_tmp62;
  element_matrix[74] = hessian_tmp63;
  element_matrix[86] = hessian_tmp64;
  element_matrix[98] = -hessian_tmp65 - hessian_tmp66 - hessian_tmp67;
  element_matrix[110] = hessian_tmp65;
  element_matrix[122] = hessian_tmp66;
  element_matrix[134] = hessian_tmp67;
  element_matrix[3] = -hessian_tmp70 - hessian_tmp71 - hessian_tmp74;
  element_matrix[15] = hessian_tmp70;
  element_matrix[27] = hessian_tmp71;
  element_matrix[39] = hessian_tmp74;
  element_matrix[51] = -hessian_tmp77 - hessian_tmp78 - hessian_tmp79;
  element_matrix[63] = hessian_tmp77;
  element_matrix[75] = hessian_tmp78;
  element_matrix[87] = hessian_tmp79;
  element_matrix[99] = -hessian_tmp81 - hessian_tmp82 - hessian_tmp83;
  element_matrix[111] = hessian_tmp81;
  element_matrix[123] = hessian_tmp82;
  element_matrix[135] = hessian_tmp83;
  element_matrix[4] = -hessian_tmp84 - hessian_tmp85 - hessian_tmp86;
  element_matrix[16] = hessian_tmp84;
  element_matrix[28] = hessian_tmp85;
  element_matrix[40] = hessian_tmp86;
  element_matrix[52] = -hessian_tmp91 - hessian_tmp93 - hessian_tmp95;
  element_matrix[64] = hessian_tmp91;
  element_matrix[76] = hessian_tmp93;
  element_matrix[88] = hessian_tmp95;
  element_matrix[100] = -hessian_tmp97 - hessian_tmp98 - hessian_tmp99;
  element_matrix[112] = hessian_tmp97;
  element_matrix[124] = hessian_tmp98;
  element_matrix[136] = hessian_tmp99;
  element_matrix[5] = -hessian_tmp43 - hessian_tmp62 - hessian_tmp77;
  element_matrix[17] = hessian_tmp43;
  element_matrix[29] = hessian_tmp62;
  element_matrix[41] = hessian_tmp77;
  element_matrix[53] = -hessian_tmp103 - hessian_tmp107 - hessian_tmp110;
  element_matrix[65] = hessian_tmp103;
  element_matrix[77] = hessian_tmp107;
  element_matrix[89] = hessian_tmp110;
  element_matrix[101] = -hessian_tmp112 - hessian_tmp113 - hessian_tmp114;
  element_matrix[113] = hessian_tmp112;
  element_matrix[125] = hessian_tmp113;
  element_matrix[137] = hessian_tmp114;
  element_matrix[6] = -hessian_tmp44 - hessian_tmp63 - hessian_tmp78;
  element_matrix[18] = hessian_tmp44;
  element_matrix[30] = hessian_tmp63;
  element_matrix[42] = hessian_tmp78;
  element_matrix[54] = -hessian_tmp117 - hessian_tmp119 - hessian_tmp122;
  element_matrix[66] = hessian_tmp117;
  element_matrix[78] = hessian_tmp119;
  element_matrix[90] = hessian_tmp122;
  element_matrix[102] = -hessian_tmp124 - hessian_tmp125 - hessian_tmp126;
  element_matrix[114] = hessian_tmp124;
  element_matrix[126] = hessian_tmp125;
  element_matrix[138] = hessian_tmp126;
  element_matrix[7] = -hessian_tmp45 - hessian_tmp64 - hessian_tmp79;
  element_matrix[19] = hessian_tmp45;
  element_matrix[31] = hessian_tmp64;
  element_matrix[43] = hessian_tmp79;
  element_matrix[55] = -hessian_tmp129 - hessian_tmp130 - hessian_tmp132;
  element_matrix[67] = hessian_tmp129;
  element_matrix[79] = hessian_tmp130;
  element_matrix[91] = hessian_tmp132;
  element_matrix[103] = -hessian_tmp134 - hessian_tmp135 - hessian_tmp136;
  element_matrix[115] = hessian_tmp134;
  element_matrix[127] = hessian_tmp135;
  element_matrix[139] = hessian_tmp136;
  element_matrix[8] = -hessian_tmp137 - hessian_tmp138 - hessian_tmp139;
  element_matrix[20] = hessian_tmp137;
  element_matrix[32] = hessian_tmp138;
  element_matrix[44] = hessian_tmp139;
  element_matrix[56] = -hessian_tmp140 - hessian_tmp141 - hessian_tmp142;
  element_matrix[68] = hessian_tmp140;
  element_matrix[80] = hessian_tmp141;
  element_matrix[92] = hessian_tmp142;
  element_matrix[104] = -hessian_tmp144 - hessian_tmp145 - hessian_tmp146;
  element_matrix[116] = hessian_tmp144;
  element_matrix[128] = hessian_tmp145;
  element_matrix[140] = hessian_tmp146;
  element_matrix[9] = -hessian_tmp46 - hessian_tmp65 - hessian_tmp81;
  element_matrix[21] = hessian_tmp46;
  element_matrix[33] = hessian_tmp65;
  element_matrix[45] = hessian_tmp81;
  element_matrix[57] = -hessian_tmp112 - hessian_tmp124 - hessian_tmp134;
  element_matrix[69] = hessian_tmp112;
  element_matrix[81] = hessian_tmp124;
  element_matrix[93] = hessian_tmp134;
  element_matrix[105] = -hessian_tmp148 - hessian_tmp150 - hessian_tmp152;
  element_matrix[117] = hessian_tmp148;
  element_matrix[129] = hessian_tmp150;
  element_matrix[141] = hessian_tmp152;
  element_matrix[10] = -hessian_tmp47 - hessian_tmp66 - hessian_tmp82;
  element_matrix[22] = hessian_tmp47;
  element_matrix[34] = hessian_tmp66;
  element_matrix[46] = hessian_tmp82;
  element_matrix[58] = -hessian_tmp113 - hessian_tmp125 - hessian_tmp135;
  element_matrix[70] = hessian_tmp113;
  element_matrix[82] = hessian_tmp125;
  element_matrix[94] = hessian_tmp135;
  element_matrix[106] = -hessian_tmp154 - hessian_tmp155 - hessian_tmp157;
  element_matrix[118] = hessian_tmp154;
  element_matrix[130] = hessian_tmp155;
  element_matrix[142] = hessian_tmp157;
  element_matrix[11] = -hessian_tmp48 - hessian_tmp67 - hessian_tmp83;
  element_matrix[23] = hessian_tmp48;
  element_matrix[35] = hessian_tmp67;
  element_matrix[47] = hessian_tmp83;
  element_matrix[59] = -hessian_tmp114 - hessian_tmp126 - hessian_tmp136;
  element_matrix[71] = hessian_tmp114;
  element_matrix[83] = hessian_tmp126;
  element_matrix[95] = hessian_tmp136;
  element_matrix[107] = -hessian_tmp159 - hessian_tmp160 - hessian_tmp161;
  element_matrix[119] = hessian_tmp159;
  element_matrix[131] = hessian_tmp160;
  element_matrix[143] = hessian_tmp161;
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet4_affine_hessian_diag_block(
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
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 4, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t adj_value0 = adj0[lane];
    const s_t adj_value1 = adj1[lane];
    const s_t adj_value2 = adj2[lane];
    const s_t adj_value3 = adj3[lane];
    const s_t adj_value4 = adj4[lane];
    const s_t adj_value5 = adj5[lane];
    const s_t adj_value6 = adj6[lane];
    const s_t adj_value7 = adj7[lane];
    const s_t adj_value8 = adj8[lane];
    const s_t idet = pow_m1(det0[lane]);
    const s_t lmbda_idet = idet*lmbda;
    const s_t mu_idet = idet*mu;
    const s_t t_t0 = pow_2(adj_value1);
    const s_t t_t1 = mu_idet*t_t0;
    const s_t t_t2 = pow_2(adj_value2);
    const s_t t_t3 = mu_idet*t_t2;
    const s_t t_t4 = pow_2(adj_value0);
    const s_t t_t5 = s_t(2)*mu_idet;
    const s_t t_t6 = lmbda_idet + t_t5;
    const s_t t_t7 = mu_idet*t_t4;
    const s_t t_t8 = adj_value1*adj_value4;
    const s_t t_t9 = t_t5*t_t8;
    const s_t t_t10 = adj_value2*adj_value5;
    const s_t t_t11 = t_t10*t_t5;
    const s_t t_t12 = adj_value0*adj_value3;
    const s_t t_t13 = s_t(2)*t_t6;
    const s_t t_t14 = t_t12*t_t5;
    const s_t t_t15 = adj_value1*adj_value7;
    const s_t t_t16 = t_t15*t_t5;
    const s_t t_t17 = adj_value2*adj_value8;
    const s_t t_t18 = t_t17*t_t5;
    const s_t t_t19 = adj_value0*adj_value6;
    const s_t t_t20 = t_t19*t_t5;
    const s_t t_t21 = pow_2(adj_value4);
    const s_t t_t22 = mu_idet*t_t21;
    const s_t t_t23 = pow_2(adj_value5);
    const s_t t_t24 = mu_idet*t_t23;
    const s_t t_t25 = pow_2(adj_value3);
    const s_t t_t26 = mu_idet*t_t25;
    const s_t t_t27 = adj_value4*adj_value7;
    const s_t t_t28 = t_t27*t_t5;
    const s_t t_t29 = adj_value5*adj_value8;
    const s_t t_t30 = t_t29*t_t5;
    const s_t t_t31 = adj_value3*adj_value6;
    const s_t t_t32 = t_t31*t_t5;
    const s_t t_t33 = pow_2(adj_value7);
    const s_t t_t34 = mu_idet*t_t33;
    const s_t t_t35 = pow_2(adj_value8);
    const s_t t_t36 = mu_idet*t_t35;
    const s_t t_t37 = pow_2(adj_value6);
    const s_t t_t38 = mu_idet*t_t37;
    const s_t t00_00 = t_t1 + t_t3 + t_t4*t_t6;
    const s_t t00_11 = t_t0*t_t6 + t_t3 + t_t7;
    const s_t t00_22 = t_t1 + t_t2*t_t6 + t_t7;
    const s_t t01_00 = t_t11 + t_t12*t_t13 + t_t9;
    const s_t t01_11 = t_t11 + t_t13*t_t8 + t_t14;
    const s_t t01_22 = t_t10*t_t13 + t_t14 + t_t9;
    const s_t t02_00 = t_t13*t_t19 + t_t16 + t_t18;
    const s_t t02_11 = t_t13*t_t15 + t_t18 + t_t20;
    const s_t t02_22 = t_t13*t_t17 + t_t16 + t_t20;
    const s_t t11_00 = t_t22 + t_t24 + t_t25*t_t6;
    const s_t t11_11 = t_t21*t_t6 + t_t24 + t_t26;
    const s_t t11_22 = t_t22 + t_t23*t_t6 + t_t26;
    const s_t t12_00 = t_t13*t_t31 + t_t28 + t_t30;
    const s_t t12_11 = t_t13*t_t27 + t_t30 + t_t32;
    const s_t t12_22 = t_t13*t_t29 + t_t28 + t_t32;
    const s_t t22_00 = t_t34 + t_t36 + t_t37*t_t6;
    const s_t t22_11 = t_t33*t_t6 + t_t36 + t_t38;
    const s_t t22_22 = t_t34 + t_t35*t_t6 + t_t38;
    const s_t d_t0 = ((s_t(1) / s_t(6)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(6)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(6)))*t22_00;
    const s_t d_t3 = ((s_t(1) / s_t(6)))*t00_11;
    const s_t d_t4 = ((s_t(1) / s_t(6)))*t11_11;
    const s_t d_t5 = ((s_t(1) / s_t(6)))*t22_11;
    const s_t d_t6 = ((s_t(1) / s_t(6)))*t00_22;
    const s_t d_t7 = ((s_t(1) / s_t(6)))*t11_22;
    const s_t d_t8 = ((s_t(1) / s_t(6)))*t22_22;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(6)))*t01_00 + ((s_t(1) / s_t(6)))*t02_00 + ((s_t(1) / s_t(6)))*t12_00;
    out_streams[1][lane] += d_t3 + d_t4 + d_t5 + ((s_t(1) / s_t(6)))*t01_11 + ((s_t(1) / s_t(6)))*t02_11 + ((s_t(1) / s_t(6)))*t12_11;
    out_streams[2][lane] += d_t6 + d_t7 + d_t8 + ((s_t(1) / s_t(6)))*t01_22 + ((s_t(1) / s_t(6)))*t02_22 + ((s_t(1) / s_t(6)))*t12_22;
    out_streams[3][lane] += d_t0;
    out_streams[4][lane] += d_t3;
    out_streams[5][lane] += d_t6;
    out_streams[6][lane] += d_t1;
    out_streams[7][lane] += d_t4;
    out_streams[8][lane] += d_t7;
    out_streams[9][lane] += d_t2;
    out_streams[10][lane] += d_t5;
    out_streams[11][lane] += d_t8;
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet10_affine_hessian_diag_block(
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
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 10, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t adj_value0 = adj0[lane];
    const s_t adj_value1 = adj1[lane];
    const s_t adj_value2 = adj2[lane];
    const s_t adj_value3 = adj3[lane];
    const s_t adj_value4 = adj4[lane];
    const s_t adj_value5 = adj5[lane];
    const s_t adj_value6 = adj6[lane];
    const s_t adj_value7 = adj7[lane];
    const s_t adj_value8 = adj8[lane];
    const s_t idet = pow_m1(det0[lane]);
    const s_t lmbda_idet = idet*lmbda;
    const s_t mu_idet = idet*mu;
    const s_t t_t0 = pow_2(adj_value1);
    const s_t t_t1 = mu_idet*t_t0;
    const s_t t_t2 = pow_2(adj_value2);
    const s_t t_t3 = mu_idet*t_t2;
    const s_t t_t4 = pow_2(adj_value0);
    const s_t t_t5 = s_t(2)*mu_idet;
    const s_t t_t6 = lmbda_idet + t_t5;
    const s_t t_t7 = mu_idet*t_t4;
    const s_t t_t8 = adj_value1*adj_value4;
    const s_t t_t9 = t_t5*t_t8;
    const s_t t_t10 = adj_value2*adj_value5;
    const s_t t_t11 = t_t10*t_t5;
    const s_t t_t12 = adj_value0*adj_value3;
    const s_t t_t13 = s_t(2)*t_t6;
    const s_t t_t14 = t_t12*t_t5;
    const s_t t_t15 = adj_value1*adj_value7;
    const s_t t_t16 = t_t15*t_t5;
    const s_t t_t17 = adj_value2*adj_value8;
    const s_t t_t18 = t_t17*t_t5;
    const s_t t_t19 = adj_value0*adj_value6;
    const s_t t_t20 = t_t19*t_t5;
    const s_t t_t21 = pow_2(adj_value4);
    const s_t t_t22 = mu_idet*t_t21;
    const s_t t_t23 = pow_2(adj_value5);
    const s_t t_t24 = mu_idet*t_t23;
    const s_t t_t25 = pow_2(adj_value3);
    const s_t t_t26 = mu_idet*t_t25;
    const s_t t_t27 = adj_value4*adj_value7;
    const s_t t_t28 = t_t27*t_t5;
    const s_t t_t29 = adj_value5*adj_value8;
    const s_t t_t30 = t_t29*t_t5;
    const s_t t_t31 = adj_value3*adj_value6;
    const s_t t_t32 = t_t31*t_t5;
    const s_t t_t33 = pow_2(adj_value7);
    const s_t t_t34 = mu_idet*t_t33;
    const s_t t_t35 = pow_2(adj_value8);
    const s_t t_t36 = mu_idet*t_t35;
    const s_t t_t37 = pow_2(adj_value6);
    const s_t t_t38 = mu_idet*t_t37;
    const s_t t00_00 = t_t1 + t_t3 + t_t4*t_t6;
    const s_t t00_11 = t_t0*t_t6 + t_t3 + t_t7;
    const s_t t00_22 = t_t1 + t_t2*t_t6 + t_t7;
    const s_t t01_00 = t_t11 + t_t12*t_t13 + t_t9;
    const s_t t01_11 = t_t11 + t_t13*t_t8 + t_t14;
    const s_t t01_22 = t_t10*t_t13 + t_t14 + t_t9;
    const s_t t02_00 = t_t13*t_t19 + t_t16 + t_t18;
    const s_t t02_11 = t_t13*t_t15 + t_t18 + t_t20;
    const s_t t02_22 = t_t13*t_t17 + t_t16 + t_t20;
    const s_t t11_00 = t_t22 + t_t24 + t_t25*t_t6;
    const s_t t11_11 = t_t21*t_t6 + t_t24 + t_t26;
    const s_t t11_22 = t_t22 + t_t23*t_t6 + t_t26;
    const s_t t12_00 = t_t13*t_t31 + t_t28 + t_t30;
    const s_t t12_11 = t_t13*t_t27 + t_t30 + t_t32;
    const s_t t12_22 = t_t13*t_t29 + t_t28 + t_t32;
    const s_t t22_00 = t_t34 + t_t36 + t_t37*t_t6;
    const s_t t22_11 = t_t33*t_t6 + t_t36 + t_t38;
    const s_t t22_22 = t_t34 + t_t35*t_t6 + t_t38;
    const s_t d_t0 = ((s_t(1) / s_t(10)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(10)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(10)))*t22_00;
    const s_t d_t3 = ((s_t(1) / s_t(10)))*t00_11;
    const s_t d_t4 = ((s_t(1) / s_t(10)))*t11_11;
    const s_t d_t5 = ((s_t(1) / s_t(10)))*t22_11;
    const s_t d_t6 = ((s_t(1) / s_t(10)))*t00_22;
    const s_t d_t7 = ((s_t(1) / s_t(10)))*t11_22;
    const s_t d_t8 = ((s_t(1) / s_t(10)))*t22_22;
    const s_t d_t9 = ((s_t(4) / s_t(15)))*t00_00;
    const s_t d_t10 = ((s_t(4) / s_t(15)))*t11_00;
    const s_t d_t11 = d_t10 + d_t9;
    const s_t d_t12 = d_t11 + ((s_t(2) / s_t(15)))*t01_00;
    const s_t d_t13 = ((s_t(4) / s_t(15)))*t22_00;
    const s_t d_t14 = d_t13 + ((s_t(2) / s_t(15)))*t02_00;
    const s_t d_t15 = ((s_t(4) / s_t(15)))*t00_11;
    const s_t d_t16 = ((s_t(4) / s_t(15)))*t11_11;
    const s_t d_t17 = d_t15 + d_t16;
    const s_t d_t18 = d_t17 + ((s_t(2) / s_t(15)))*t01_11;
    const s_t d_t19 = ((s_t(4) / s_t(15)))*t22_11;
    const s_t d_t20 = d_t19 + ((s_t(2) / s_t(15)))*t02_11;
    const s_t d_t21 = ((s_t(4) / s_t(15)))*t00_22;
    const s_t d_t22 = ((s_t(4) / s_t(15)))*t11_22;
    const s_t d_t23 = d_t21 + d_t22;
    const s_t d_t24 = d_t23 + ((s_t(2) / s_t(15)))*t01_22;
    const s_t d_t25 = ((s_t(4) / s_t(15)))*t22_22;
    const s_t d_t26 = d_t25 + ((s_t(2) / s_t(15)))*t02_22;
    const s_t d_t27 = ((s_t(2) / s_t(15)))*t12_00;
    const s_t d_t28 = d_t13 + d_t27;
    const s_t d_t29 = ((s_t(2) / s_t(15)))*t12_11;
    const s_t d_t30 = d_t19 + d_t29;
    const s_t d_t31 = ((s_t(2) / s_t(15)))*t12_22;
    const s_t d_t32 = d_t25 + d_t31;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(10)))*t01_00 + ((s_t(1) / s_t(10)))*t02_00 + ((s_t(1) / s_t(10)))*t12_00;
    out_streams[1][lane] += d_t3 + d_t4 + d_t5 + ((s_t(1) / s_t(10)))*t01_11 + ((s_t(1) / s_t(10)))*t02_11 + ((s_t(1) / s_t(10)))*t12_11;
    out_streams[2][lane] += d_t6 + d_t7 + d_t8 + ((s_t(1) / s_t(10)))*t01_22 + ((s_t(1) / s_t(10)))*t02_22 + ((s_t(1) / s_t(10)))*t12_22;
    out_streams[3][lane] += d_t0;
    out_streams[4][lane] += d_t3;
    out_streams[5][lane] += d_t6;
    out_streams[6][lane] += d_t1;
    out_streams[7][lane] += d_t4;
    out_streams[8][lane] += d_t7;
    out_streams[9][lane] += d_t2;
    out_streams[10][lane] += d_t5;
    out_streams[11][lane] += d_t8;
    out_streams[12][lane] += d_t12 + d_t14 + ((s_t(4) / s_t(15)))*t12_00;
    out_streams[13][lane] += d_t18 + d_t20 + ((s_t(4) / s_t(15)))*t12_11;
    out_streams[14][lane] += d_t24 + d_t26 + ((s_t(4) / s_t(15)))*t12_22;
    out_streams[15][lane] += d_t12;
    out_streams[16][lane] += d_t18;
    out_streams[17][lane] += d_t24;
    out_streams[18][lane] += d_t12 + d_t28 + ((s_t(4) / s_t(15)))*t02_00;
    out_streams[19][lane] += d_t18 + d_t30 + ((s_t(4) / s_t(15)))*t02_11;
    out_streams[20][lane] += d_t24 + d_t32 + ((s_t(4) / s_t(15)))*t02_22;
    out_streams[21][lane] += d_t11 + d_t14 + d_t27 + ((s_t(4) / s_t(15)))*t01_00;
    out_streams[22][lane] += d_t17 + d_t20 + d_t29 + ((s_t(4) / s_t(15)))*t01_11;
    out_streams[23][lane] += d_t23 + d_t26 + d_t31 + ((s_t(4) / s_t(15)))*t01_22;
    out_streams[24][lane] += d_t14 + d_t9;
    out_streams[25][lane] += d_t15 + d_t20;
    out_streams[26][lane] += d_t21 + d_t26;
    out_streams[27][lane] += d_t10 + d_t28;
    out_streams[28][lane] += d_t16 + d_t30;
    out_streams[29][lane] += d_t22 + d_t32;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_simplex_hessian_diag_block(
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
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NO = 3;
  static constexpr int NP = 6;
  s_t pulled_back[NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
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
      const s_t tangent_tmp0 = lmbda + s_t(2)*mu;
      const s_t tangent0_0 = tangent_tmp0;
      const s_t tangent1_1 = mu;
      const s_t tangent2_2 = mu;
      const s_t tangent3_3 = mu;
      const s_t tangent4_4 = tangent_tmp0;
      const s_t tangent5_5 = mu;
      const s_t tangent6_6 = mu;
      const s_t tangent7_7 = mu;
      const s_t tangent8_8 = tangent_tmp0;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0;
      const s_t half_00_01 = adj_lane1*tangent1_1;
      const s_t half_00_02 = adj_lane2*tangent2_2;
      const s_t half_00_10 = adj_lane3*tangent0_0;
      const s_t half_00_11 = adj_lane4*tangent1_1;
      const s_t half_00_12 = adj_lane5*tangent2_2;
      const s_t half_00_20 = adj_lane6*tangent0_0;
      const s_t half_00_21 = adj_lane7*tangent1_1;
      const s_t half_00_22 = adj_lane8*tangent2_2;
      const s_t half_11_00 = adj_lane0*tangent3_3;
      const s_t half_11_01 = adj_lane1*tangent4_4;
      const s_t half_11_02 = adj_lane2*tangent5_5;
      const s_t half_11_10 = adj_lane3*tangent3_3;
      const s_t half_11_11 = adj_lane4*tangent4_4;
      const s_t half_11_12 = adj_lane5*tangent5_5;
      const s_t half_11_20 = adj_lane6*tangent3_3;
      const s_t half_11_21 = adj_lane7*tangent4_4;
      const s_t half_11_22 = adj_lane8*tangent5_5;
      const s_t half_22_00 = adj_lane0*tangent6_6;
      const s_t half_22_01 = adj_lane1*tangent7_7;
      const s_t half_22_02 = adj_lane2*tangent8_8;
      const s_t half_22_10 = adj_lane3*tangent6_6;
      const s_t half_22_11 = adj_lane4*tangent7_7;
      const s_t half_22_12 = adj_lane5*tangent8_8;
      const s_t half_22_20 = adj_lane6*tangent6_6;
      const s_t half_22_21 = adj_lane7*tangent7_7;
      const s_t half_22_22 = adj_lane8*tangent8_8;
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
static SFEM_INLINE void linear_elasticity_d3_simplex_tet4_affine_hessian_block_diag_sym_block(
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
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 4, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t adj_value0 = adj0[lane];
    const s_t adj_value1 = adj1[lane];
    const s_t adj_value2 = adj2[lane];
    const s_t adj_value3 = adj3[lane];
    const s_t adj_value4 = adj4[lane];
    const s_t adj_value5 = adj5[lane];
    const s_t adj_value6 = adj6[lane];
    const s_t adj_value7 = adj7[lane];
    const s_t adj_value8 = adj8[lane];
    const s_t idet = pow_m1(det0[lane]);
    const s_t lmbda_idet = idet*lmbda;
    const s_t mu_idet = idet*mu;
    const s_t t_t0 = pow_2(adj_value1);
    const s_t t_t1 = mu_idet*t_t0;
    const s_t t_t2 = pow_2(adj_value2);
    const s_t t_t3 = mu_idet*t_t2;
    const s_t t_t4 = pow_2(adj_value0);
    const s_t t_t5 = s_t(2)*mu_idet;
    const s_t t_t6 = lmbda_idet + t_t5;
    const s_t t_t7 = adj_value0*adj_value1;
    const s_t t_t8 = adj_value0*adj_value2;
    const s_t t_t9 = mu_idet*t_t4;
    const s_t t_t10 = adj_value1*adj_value2;
    const s_t t_t11 = adj_value1*adj_value4;
    const s_t t_t12 = t_t11*t_t5;
    const s_t t_t13 = adj_value2*adj_value5;
    const s_t t_t14 = t_t13*t_t5;
    const s_t t_t15 = adj_value0*adj_value3;
    const s_t t_t16 = s_t(2)*t_t6;
    const s_t t_t17 = adj_value0*adj_value4;
    const s_t t_t18 = adj_value1*adj_value3;
    const s_t t_t19 = adj_value0*adj_value5;
    const s_t t_t20 = adj_value2*adj_value3;
    const s_t t_t21 = t_t15*t_t5;
    const s_t t_t22 = adj_value1*adj_value5;
    const s_t t_t23 = adj_value2*adj_value4;
    const s_t t_t24 = adj_value1*adj_value7;
    const s_t t_t25 = t_t24*t_t5;
    const s_t t_t26 = adj_value2*adj_value8;
    const s_t t_t27 = t_t26*t_t5;
    const s_t t_t28 = adj_value0*adj_value6;
    const s_t t_t29 = adj_value0*adj_value7;
    const s_t t_t30 = adj_value1*adj_value6;
    const s_t t_t31 = adj_value0*adj_value8;
    const s_t t_t32 = adj_value2*adj_value6;
    const s_t t_t33 = t_t28*t_t5;
    const s_t t_t34 = adj_value1*adj_value8;
    const s_t t_t35 = adj_value2*adj_value7;
    const s_t t_t36 = pow_2(adj_value4);
    const s_t t_t37 = mu_idet*t_t36;
    const s_t t_t38 = pow_2(adj_value5);
    const s_t t_t39 = mu_idet*t_t38;
    const s_t t_t40 = pow_2(adj_value3);
    const s_t t_t41 = adj_value3*adj_value4;
    const s_t t_t42 = adj_value3*adj_value5;
    const s_t t_t43 = mu_idet*t_t40;
    const s_t t_t44 = adj_value4*adj_value5;
    const s_t t_t45 = adj_value4*adj_value7;
    const s_t t_t46 = t_t45*t_t5;
    const s_t t_t47 = adj_value5*adj_value8;
    const s_t t_t48 = t_t47*t_t5;
    const s_t t_t49 = adj_value3*adj_value6;
    const s_t t_t50 = adj_value3*adj_value7;
    const s_t t_t51 = adj_value4*adj_value6;
    const s_t t_t52 = adj_value3*adj_value8;
    const s_t t_t53 = adj_value5*adj_value6;
    const s_t t_t54 = t_t49*t_t5;
    const s_t t_t55 = adj_value4*adj_value8;
    const s_t t_t56 = adj_value5*adj_value7;
    const s_t t_t57 = pow_2(adj_value7);
    const s_t t_t58 = mu_idet*t_t57;
    const s_t t_t59 = pow_2(adj_value8);
    const s_t t_t60 = mu_idet*t_t59;
    const s_t t_t61 = pow_2(adj_value6);
    const s_t t_t62 = adj_value6*adj_value7;
    const s_t t_t63 = adj_value6*adj_value8;
    const s_t t_t64 = mu_idet*t_t61;
    const s_t t_t65 = adj_value7*adj_value8;
    const s_t t00_00 = t_t1 + t_t3 + t_t4*t_t6;
    const s_t t00_01 = lmbda_idet*t_t7 + mu_idet*t_t7;
    const s_t t00_02 = lmbda_idet*t_t8 + mu_idet*t_t8;
    const s_t t00_11 = t_t0*t_t6 + t_t3 + t_t9;
    const s_t t00_12 = lmbda_idet*t_t10 + mu_idet*t_t10;
    const s_t t00_22 = t_t1 + t_t2*t_t6 + t_t9;
    const s_t t01_00 = t_t12 + t_t14 + t_t15*t_t16;
    const s_t t01_01 = lmbda_idet*t_t17 + lmbda_idet*t_t18 + mu_idet*t_t17 + mu_idet*t_t18;
    const s_t t01_02 = lmbda_idet*t_t19 + lmbda_idet*t_t20 + mu_idet*t_t19 + mu_idet*t_t20;
    const s_t t01_11 = t_t11*t_t16 + t_t14 + t_t21;
    const s_t t01_12 = lmbda_idet*t_t22 + lmbda_idet*t_t23 + mu_idet*t_t22 + mu_idet*t_t23;
    const s_t t01_22 = t_t12 + t_t13*t_t16 + t_t21;
    const s_t t02_00 = t_t16*t_t28 + t_t25 + t_t27;
    const s_t t02_01 = lmbda_idet*t_t29 + lmbda_idet*t_t30 + mu_idet*t_t29 + mu_idet*t_t30;
    const s_t t02_02 = lmbda_idet*t_t31 + lmbda_idet*t_t32 + mu_idet*t_t31 + mu_idet*t_t32;
    const s_t t02_11 = t_t16*t_t24 + t_t27 + t_t33;
    const s_t t02_12 = lmbda_idet*t_t34 + lmbda_idet*t_t35 + mu_idet*t_t34 + mu_idet*t_t35;
    const s_t t02_22 = t_t16*t_t26 + t_t25 + t_t33;
    const s_t t11_00 = t_t37 + t_t39 + t_t40*t_t6;
    const s_t t11_01 = lmbda_idet*t_t41 + mu_idet*t_t41;
    const s_t t11_02 = lmbda_idet*t_t42 + mu_idet*t_t42;
    const s_t t11_11 = t_t36*t_t6 + t_t39 + t_t43;
    const s_t t11_12 = lmbda_idet*t_t44 + mu_idet*t_t44;
    const s_t t11_22 = t_t37 + t_t38*t_t6 + t_t43;
    const s_t t12_00 = t_t16*t_t49 + t_t46 + t_t48;
    const s_t t12_01 = lmbda_idet*t_t50 + lmbda_idet*t_t51 + mu_idet*t_t50 + mu_idet*t_t51;
    const s_t t12_02 = lmbda_idet*t_t52 + lmbda_idet*t_t53 + mu_idet*t_t52 + mu_idet*t_t53;
    const s_t t12_11 = t_t16*t_t45 + t_t48 + t_t54;
    const s_t t12_12 = lmbda_idet*t_t55 + lmbda_idet*t_t56 + mu_idet*t_t55 + mu_idet*t_t56;
    const s_t t12_22 = t_t16*t_t47 + t_t46 + t_t54;
    const s_t t22_00 = t_t58 + t_t6*t_t61 + t_t60;
    const s_t t22_01 = lmbda_idet*t_t62 + mu_idet*t_t62;
    const s_t t22_02 = lmbda_idet*t_t63 + mu_idet*t_t63;
    const s_t t22_11 = t_t57*t_t6 + t_t60 + t_t64;
    const s_t t22_12 = lmbda_idet*t_t65 + mu_idet*t_t65;
    const s_t t22_22 = t_t58 + t_t59*t_t6 + t_t64;
    const s_t d_t0 = ((s_t(1) / s_t(6)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(6)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(6)))*t22_00;
    const s_t d_t3 = ((s_t(1) / s_t(6)))*t00_01;
    const s_t d_t4 = ((s_t(1) / s_t(6)))*t11_01;
    const s_t d_t5 = ((s_t(1) / s_t(6)))*t22_01;
    const s_t d_t6 = ((s_t(1) / s_t(6)))*t00_02;
    const s_t d_t7 = ((s_t(1) / s_t(6)))*t11_02;
    const s_t d_t8 = ((s_t(1) / s_t(6)))*t22_02;
    const s_t d_t9 = ((s_t(1) / s_t(6)))*t00_11;
    const s_t d_t10 = ((s_t(1) / s_t(6)))*t11_11;
    const s_t d_t11 = ((s_t(1) / s_t(6)))*t22_11;
    const s_t d_t12 = ((s_t(1) / s_t(6)))*t00_12;
    const s_t d_t13 = ((s_t(1) / s_t(6)))*t11_12;
    const s_t d_t14 = ((s_t(1) / s_t(6)))*t22_12;
    const s_t d_t15 = ((s_t(1) / s_t(6)))*t00_22;
    const s_t d_t16 = ((s_t(1) / s_t(6)))*t11_22;
    const s_t d_t17 = ((s_t(1) / s_t(6)))*t22_22;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(6)))*t01_00 + ((s_t(1) / s_t(6)))*t02_00 + ((s_t(1) / s_t(6)))*t12_00;
    out_streams[1][lane] += d_t3 + d_t4 + d_t5 + ((s_t(1) / s_t(6)))*t01_01 + ((s_t(1) / s_t(6)))*t02_01 + ((s_t(1) / s_t(6)))*t12_01;
    out_streams[2][lane] += d_t6 + d_t7 + d_t8 + ((s_t(1) / s_t(6)))*t01_02 + ((s_t(1) / s_t(6)))*t02_02 + ((s_t(1) / s_t(6)))*t12_02;
    out_streams[3][lane] += d_t10 + d_t11 + d_t9 + ((s_t(1) / s_t(6)))*t01_11 + ((s_t(1) / s_t(6)))*t02_11 + ((s_t(1) / s_t(6)))*t12_11;
    out_streams[4][lane] += d_t12 + d_t13 + d_t14 + ((s_t(1) / s_t(6)))*t01_12 + ((s_t(1) / s_t(6)))*t02_12 + ((s_t(1) / s_t(6)))*t12_12;
    out_streams[5][lane] += d_t15 + d_t16 + d_t17 + ((s_t(1) / s_t(6)))*t01_22 + ((s_t(1) / s_t(6)))*t02_22 + ((s_t(1) / s_t(6)))*t12_22;
    out_streams[6][lane] += d_t0;
    out_streams[7][lane] += d_t3;
    out_streams[8][lane] += d_t6;
    out_streams[9][lane] += d_t9;
    out_streams[10][lane] += d_t12;
    out_streams[11][lane] += d_t15;
    out_streams[12][lane] += d_t1;
    out_streams[13][lane] += d_t4;
    out_streams[14][lane] += d_t7;
    out_streams[15][lane] += d_t10;
    out_streams[16][lane] += d_t13;
    out_streams[17][lane] += d_t16;
    out_streams[18][lane] += d_t2;
    out_streams[19][lane] += d_t5;
    out_streams[20][lane] += d_t8;
    out_streams[21][lane] += d_t11;
    out_streams[22][lane] += d_t14;
    out_streams[23][lane] += d_t17;
  }
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet10_affine_hessian_block_diag_sym_block(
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
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(VS > 0, "VS must be positive");
  static_assert(NS == 10, "NS does not match the element");
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    const s_t adj_value0 = adj0[lane];
    const s_t adj_value1 = adj1[lane];
    const s_t adj_value2 = adj2[lane];
    const s_t adj_value3 = adj3[lane];
    const s_t adj_value4 = adj4[lane];
    const s_t adj_value5 = adj5[lane];
    const s_t adj_value6 = adj6[lane];
    const s_t adj_value7 = adj7[lane];
    const s_t adj_value8 = adj8[lane];
    const s_t idet = pow_m1(det0[lane]);
    const s_t lmbda_idet = idet*lmbda;
    const s_t mu_idet = idet*mu;
    const s_t t_t0 = pow_2(adj_value1);
    const s_t t_t1 = mu_idet*t_t0;
    const s_t t_t2 = pow_2(adj_value2);
    const s_t t_t3 = mu_idet*t_t2;
    const s_t t_t4 = pow_2(adj_value0);
    const s_t t_t5 = s_t(2)*mu_idet;
    const s_t t_t6 = lmbda_idet + t_t5;
    const s_t t_t7 = adj_value0*adj_value1;
    const s_t t_t8 = adj_value0*adj_value2;
    const s_t t_t9 = mu_idet*t_t4;
    const s_t t_t10 = adj_value1*adj_value2;
    const s_t t_t11 = adj_value1*adj_value4;
    const s_t t_t12 = t_t11*t_t5;
    const s_t t_t13 = adj_value2*adj_value5;
    const s_t t_t14 = t_t13*t_t5;
    const s_t t_t15 = adj_value0*adj_value3;
    const s_t t_t16 = s_t(2)*t_t6;
    const s_t t_t17 = adj_value0*adj_value4;
    const s_t t_t18 = adj_value1*adj_value3;
    const s_t t_t19 = adj_value0*adj_value5;
    const s_t t_t20 = adj_value2*adj_value3;
    const s_t t_t21 = t_t15*t_t5;
    const s_t t_t22 = adj_value1*adj_value5;
    const s_t t_t23 = adj_value2*adj_value4;
    const s_t t_t24 = adj_value1*adj_value7;
    const s_t t_t25 = t_t24*t_t5;
    const s_t t_t26 = adj_value2*adj_value8;
    const s_t t_t27 = t_t26*t_t5;
    const s_t t_t28 = adj_value0*adj_value6;
    const s_t t_t29 = adj_value0*adj_value7;
    const s_t t_t30 = adj_value1*adj_value6;
    const s_t t_t31 = adj_value0*adj_value8;
    const s_t t_t32 = adj_value2*adj_value6;
    const s_t t_t33 = t_t28*t_t5;
    const s_t t_t34 = adj_value1*adj_value8;
    const s_t t_t35 = adj_value2*adj_value7;
    const s_t t_t36 = pow_2(adj_value4);
    const s_t t_t37 = mu_idet*t_t36;
    const s_t t_t38 = pow_2(adj_value5);
    const s_t t_t39 = mu_idet*t_t38;
    const s_t t_t40 = pow_2(adj_value3);
    const s_t t_t41 = adj_value3*adj_value4;
    const s_t t_t42 = adj_value3*adj_value5;
    const s_t t_t43 = mu_idet*t_t40;
    const s_t t_t44 = adj_value4*adj_value5;
    const s_t t_t45 = adj_value4*adj_value7;
    const s_t t_t46 = t_t45*t_t5;
    const s_t t_t47 = adj_value5*adj_value8;
    const s_t t_t48 = t_t47*t_t5;
    const s_t t_t49 = adj_value3*adj_value6;
    const s_t t_t50 = adj_value3*adj_value7;
    const s_t t_t51 = adj_value4*adj_value6;
    const s_t t_t52 = adj_value3*adj_value8;
    const s_t t_t53 = adj_value5*adj_value6;
    const s_t t_t54 = t_t49*t_t5;
    const s_t t_t55 = adj_value4*adj_value8;
    const s_t t_t56 = adj_value5*adj_value7;
    const s_t t_t57 = pow_2(adj_value7);
    const s_t t_t58 = mu_idet*t_t57;
    const s_t t_t59 = pow_2(adj_value8);
    const s_t t_t60 = mu_idet*t_t59;
    const s_t t_t61 = pow_2(adj_value6);
    const s_t t_t62 = adj_value6*adj_value7;
    const s_t t_t63 = adj_value6*adj_value8;
    const s_t t_t64 = mu_idet*t_t61;
    const s_t t_t65 = adj_value7*adj_value8;
    const s_t t00_00 = t_t1 + t_t3 + t_t4*t_t6;
    const s_t t00_01 = lmbda_idet*t_t7 + mu_idet*t_t7;
    const s_t t00_02 = lmbda_idet*t_t8 + mu_idet*t_t8;
    const s_t t00_11 = t_t0*t_t6 + t_t3 + t_t9;
    const s_t t00_12 = lmbda_idet*t_t10 + mu_idet*t_t10;
    const s_t t00_22 = t_t1 + t_t2*t_t6 + t_t9;
    const s_t t01_00 = t_t12 + t_t14 + t_t15*t_t16;
    const s_t t01_01 = lmbda_idet*t_t17 + lmbda_idet*t_t18 + mu_idet*t_t17 + mu_idet*t_t18;
    const s_t t01_02 = lmbda_idet*t_t19 + lmbda_idet*t_t20 + mu_idet*t_t19 + mu_idet*t_t20;
    const s_t t01_11 = t_t11*t_t16 + t_t14 + t_t21;
    const s_t t01_12 = lmbda_idet*t_t22 + lmbda_idet*t_t23 + mu_idet*t_t22 + mu_idet*t_t23;
    const s_t t01_22 = t_t12 + t_t13*t_t16 + t_t21;
    const s_t t02_00 = t_t16*t_t28 + t_t25 + t_t27;
    const s_t t02_01 = lmbda_idet*t_t29 + lmbda_idet*t_t30 + mu_idet*t_t29 + mu_idet*t_t30;
    const s_t t02_02 = lmbda_idet*t_t31 + lmbda_idet*t_t32 + mu_idet*t_t31 + mu_idet*t_t32;
    const s_t t02_11 = t_t16*t_t24 + t_t27 + t_t33;
    const s_t t02_12 = lmbda_idet*t_t34 + lmbda_idet*t_t35 + mu_idet*t_t34 + mu_idet*t_t35;
    const s_t t02_22 = t_t16*t_t26 + t_t25 + t_t33;
    const s_t t11_00 = t_t37 + t_t39 + t_t40*t_t6;
    const s_t t11_01 = lmbda_idet*t_t41 + mu_idet*t_t41;
    const s_t t11_02 = lmbda_idet*t_t42 + mu_idet*t_t42;
    const s_t t11_11 = t_t36*t_t6 + t_t39 + t_t43;
    const s_t t11_12 = lmbda_idet*t_t44 + mu_idet*t_t44;
    const s_t t11_22 = t_t37 + t_t38*t_t6 + t_t43;
    const s_t t12_00 = t_t16*t_t49 + t_t46 + t_t48;
    const s_t t12_01 = lmbda_idet*t_t50 + lmbda_idet*t_t51 + mu_idet*t_t50 + mu_idet*t_t51;
    const s_t t12_02 = lmbda_idet*t_t52 + lmbda_idet*t_t53 + mu_idet*t_t52 + mu_idet*t_t53;
    const s_t t12_11 = t_t16*t_t45 + t_t48 + t_t54;
    const s_t t12_12 = lmbda_idet*t_t55 + lmbda_idet*t_t56 + mu_idet*t_t55 + mu_idet*t_t56;
    const s_t t12_22 = t_t16*t_t47 + t_t46 + t_t54;
    const s_t t22_00 = t_t58 + t_t6*t_t61 + t_t60;
    const s_t t22_01 = lmbda_idet*t_t62 + mu_idet*t_t62;
    const s_t t22_02 = lmbda_idet*t_t63 + mu_idet*t_t63;
    const s_t t22_11 = t_t57*t_t6 + t_t60 + t_t64;
    const s_t t22_12 = lmbda_idet*t_t65 + mu_idet*t_t65;
    const s_t t22_22 = t_t58 + t_t59*t_t6 + t_t64;
    const s_t d_t0 = ((s_t(1) / s_t(10)))*t00_00;
    const s_t d_t1 = ((s_t(1) / s_t(10)))*t11_00;
    const s_t d_t2 = ((s_t(1) / s_t(10)))*t22_00;
    const s_t d_t3 = ((s_t(1) / s_t(10)))*t00_01;
    const s_t d_t4 = ((s_t(1) / s_t(10)))*t11_01;
    const s_t d_t5 = ((s_t(1) / s_t(10)))*t22_01;
    const s_t d_t6 = ((s_t(1) / s_t(10)))*t00_02;
    const s_t d_t7 = ((s_t(1) / s_t(10)))*t11_02;
    const s_t d_t8 = ((s_t(1) / s_t(10)))*t22_02;
    const s_t d_t9 = ((s_t(1) / s_t(10)))*t00_11;
    const s_t d_t10 = ((s_t(1) / s_t(10)))*t11_11;
    const s_t d_t11 = ((s_t(1) / s_t(10)))*t22_11;
    const s_t d_t12 = ((s_t(1) / s_t(10)))*t00_12;
    const s_t d_t13 = ((s_t(1) / s_t(10)))*t11_12;
    const s_t d_t14 = ((s_t(1) / s_t(10)))*t22_12;
    const s_t d_t15 = ((s_t(1) / s_t(10)))*t00_22;
    const s_t d_t16 = ((s_t(1) / s_t(10)))*t11_22;
    const s_t d_t17 = ((s_t(1) / s_t(10)))*t22_22;
    const s_t d_t18 = ((s_t(4) / s_t(15)))*t00_00;
    const s_t d_t19 = ((s_t(4) / s_t(15)))*t11_00;
    const s_t d_t20 = d_t18 + d_t19;
    const s_t d_t21 = d_t20 + ((s_t(2) / s_t(15)))*t01_00;
    const s_t d_t22 = ((s_t(4) / s_t(15)))*t22_00;
    const s_t d_t23 = d_t22 + ((s_t(2) / s_t(15)))*t02_00;
    const s_t d_t24 = ((s_t(4) / s_t(15)))*t00_01;
    const s_t d_t25 = ((s_t(4) / s_t(15)))*t11_01;
    const s_t d_t26 = d_t24 + d_t25;
    const s_t d_t27 = d_t26 + ((s_t(2) / s_t(15)))*t01_01;
    const s_t d_t28 = ((s_t(4) / s_t(15)))*t22_01;
    const s_t d_t29 = d_t28 + ((s_t(2) / s_t(15)))*t02_01;
    const s_t d_t30 = ((s_t(4) / s_t(15)))*t00_02;
    const s_t d_t31 = ((s_t(4) / s_t(15)))*t11_02;
    const s_t d_t32 = d_t30 + d_t31;
    const s_t d_t33 = d_t32 + ((s_t(2) / s_t(15)))*t01_02;
    const s_t d_t34 = ((s_t(4) / s_t(15)))*t22_02;
    const s_t d_t35 = d_t34 + ((s_t(2) / s_t(15)))*t02_02;
    const s_t d_t36 = ((s_t(4) / s_t(15)))*t00_11;
    const s_t d_t37 = ((s_t(4) / s_t(15)))*t11_11;
    const s_t d_t38 = d_t36 + d_t37;
    const s_t d_t39 = d_t38 + ((s_t(2) / s_t(15)))*t01_11;
    const s_t d_t40 = ((s_t(4) / s_t(15)))*t22_11;
    const s_t d_t41 = d_t40 + ((s_t(2) / s_t(15)))*t02_11;
    const s_t d_t42 = ((s_t(4) / s_t(15)))*t00_12;
    const s_t d_t43 = ((s_t(4) / s_t(15)))*t11_12;
    const s_t d_t44 = d_t42 + d_t43;
    const s_t d_t45 = d_t44 + ((s_t(2) / s_t(15)))*t01_12;
    const s_t d_t46 = ((s_t(4) / s_t(15)))*t22_12;
    const s_t d_t47 = d_t46 + ((s_t(2) / s_t(15)))*t02_12;
    const s_t d_t48 = ((s_t(4) / s_t(15)))*t00_22;
    const s_t d_t49 = ((s_t(4) / s_t(15)))*t11_22;
    const s_t d_t50 = d_t48 + d_t49;
    const s_t d_t51 = d_t50 + ((s_t(2) / s_t(15)))*t01_22;
    const s_t d_t52 = ((s_t(4) / s_t(15)))*t22_22;
    const s_t d_t53 = d_t52 + ((s_t(2) / s_t(15)))*t02_22;
    const s_t d_t54 = ((s_t(2) / s_t(15)))*t12_00;
    const s_t d_t55 = d_t22 + d_t54;
    const s_t d_t56 = ((s_t(2) / s_t(15)))*t12_01;
    const s_t d_t57 = d_t28 + d_t56;
    const s_t d_t58 = ((s_t(2) / s_t(15)))*t12_02;
    const s_t d_t59 = d_t34 + d_t58;
    const s_t d_t60 = ((s_t(2) / s_t(15)))*t12_11;
    const s_t d_t61 = d_t40 + d_t60;
    const s_t d_t62 = ((s_t(2) / s_t(15)))*t12_12;
    const s_t d_t63 = d_t46 + d_t62;
    const s_t d_t64 = ((s_t(2) / s_t(15)))*t12_22;
    const s_t d_t65 = d_t52 + d_t64;
    out_streams[0][lane] += d_t0 + d_t1 + d_t2 + ((s_t(1) / s_t(10)))*t01_00 + ((s_t(1) / s_t(10)))*t02_00 + ((s_t(1) / s_t(10)))*t12_00;
    out_streams[1][lane] += d_t3 + d_t4 + d_t5 + ((s_t(1) / s_t(10)))*t01_01 + ((s_t(1) / s_t(10)))*t02_01 + ((s_t(1) / s_t(10)))*t12_01;
    out_streams[2][lane] += d_t6 + d_t7 + d_t8 + ((s_t(1) / s_t(10)))*t01_02 + ((s_t(1) / s_t(10)))*t02_02 + ((s_t(1) / s_t(10)))*t12_02;
    out_streams[3][lane] += d_t10 + d_t11 + d_t9 + ((s_t(1) / s_t(10)))*t01_11 + ((s_t(1) / s_t(10)))*t02_11 + ((s_t(1) / s_t(10)))*t12_11;
    out_streams[4][lane] += d_t12 + d_t13 + d_t14 + ((s_t(1) / s_t(10)))*t01_12 + ((s_t(1) / s_t(10)))*t02_12 + ((s_t(1) / s_t(10)))*t12_12;
    out_streams[5][lane] += d_t15 + d_t16 + d_t17 + ((s_t(1) / s_t(10)))*t01_22 + ((s_t(1) / s_t(10)))*t02_22 + ((s_t(1) / s_t(10)))*t12_22;
    out_streams[6][lane] += d_t0;
    out_streams[7][lane] += d_t3;
    out_streams[8][lane] += d_t6;
    out_streams[9][lane] += d_t9;
    out_streams[10][lane] += d_t12;
    out_streams[11][lane] += d_t15;
    out_streams[12][lane] += d_t1;
    out_streams[13][lane] += d_t4;
    out_streams[14][lane] += d_t7;
    out_streams[15][lane] += d_t10;
    out_streams[16][lane] += d_t13;
    out_streams[17][lane] += d_t16;
    out_streams[18][lane] += d_t2;
    out_streams[19][lane] += d_t5;
    out_streams[20][lane] += d_t8;
    out_streams[21][lane] += d_t11;
    out_streams[22][lane] += d_t14;
    out_streams[23][lane] += d_t17;
    out_streams[24][lane] += d_t21 + d_t23 + ((s_t(4) / s_t(15)))*t12_00;
    out_streams[25][lane] += d_t27 + d_t29 + ((s_t(4) / s_t(15)))*t12_01;
    out_streams[26][lane] += d_t33 + d_t35 + ((s_t(4) / s_t(15)))*t12_02;
    out_streams[27][lane] += d_t39 + d_t41 + ((s_t(4) / s_t(15)))*t12_11;
    out_streams[28][lane] += d_t45 + d_t47 + ((s_t(4) / s_t(15)))*t12_12;
    out_streams[29][lane] += d_t51 + d_t53 + ((s_t(4) / s_t(15)))*t12_22;
    out_streams[30][lane] += d_t21;
    out_streams[31][lane] += d_t27;
    out_streams[32][lane] += d_t33;
    out_streams[33][lane] += d_t39;
    out_streams[34][lane] += d_t45;
    out_streams[35][lane] += d_t51;
    out_streams[36][lane] += d_t21 + d_t55 + ((s_t(4) / s_t(15)))*t02_00;
    out_streams[37][lane] += d_t27 + d_t57 + ((s_t(4) / s_t(15)))*t02_01;
    out_streams[38][lane] += d_t33 + d_t59 + ((s_t(4) / s_t(15)))*t02_02;
    out_streams[39][lane] += d_t39 + d_t61 + ((s_t(4) / s_t(15)))*t02_11;
    out_streams[40][lane] += d_t45 + d_t63 + ((s_t(4) / s_t(15)))*t02_12;
    out_streams[41][lane] += d_t51 + d_t65 + ((s_t(4) / s_t(15)))*t02_22;
    out_streams[42][lane] += d_t20 + d_t23 + d_t54 + ((s_t(4) / s_t(15)))*t01_00;
    out_streams[43][lane] += d_t26 + d_t29 + d_t56 + ((s_t(4) / s_t(15)))*t01_01;
    out_streams[44][lane] += d_t32 + d_t35 + d_t58 + ((s_t(4) / s_t(15)))*t01_02;
    out_streams[45][lane] += d_t38 + d_t41 + d_t60 + ((s_t(4) / s_t(15)))*t01_11;
    out_streams[46][lane] += d_t44 + d_t47 + d_t62 + ((s_t(4) / s_t(15)))*t01_12;
    out_streams[47][lane] += d_t50 + d_t53 + d_t64 + ((s_t(4) / s_t(15)))*t01_22;
    out_streams[48][lane] += d_t18 + d_t23;
    out_streams[49][lane] += d_t24 + d_t29;
    out_streams[50][lane] += d_t30 + d_t35;
    out_streams[51][lane] += d_t36 + d_t41;
    out_streams[52][lane] += d_t42 + d_t47;
    out_streams[53][lane] += d_t48 + d_t53;
    out_streams[54][lane] += d_t19 + d_t55;
    out_streams[55][lane] += d_t25 + d_t57;
    out_streams[56][lane] += d_t31 + d_t59;
    out_streams[57][lane] += d_t37 + d_t61;
    out_streams[58][lane] += d_t43 + d_t63;
    out_streams[59][lane] += d_t49 + d_t65;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_simplex_hessian_block_diag_sym_block(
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
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NO = 6;
  static constexpr int NP = 6;
  s_t pulled_back[NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const s_t qw = q_weight[q];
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
      const s_t tangent_tmp0 = lmbda + s_t(2)*mu;
      const s_t tangent0_0 = tangent_tmp0;
      const s_t tangent1_1 = mu;
      const s_t tangent2_2 = mu;
      const s_t tangent0_4 = lmbda;
      const s_t tangent1_3 = mu;
      const s_t tangent0_8 = lmbda;
      const s_t tangent2_6 = mu;
      const s_t tangent3_3 = mu;
      const s_t tangent4_4 = tangent_tmp0;
      const s_t tangent5_5 = mu;
      const s_t tangent4_8 = lmbda;
      const s_t tangent5_7 = mu;
      const s_t tangent6_6 = mu;
      const s_t tangent7_7 = mu;
      const s_t tangent8_8 = tangent_tmp0;
      const s_t weight1 = qw * idet;
      const s_t weight2 = s_t(2) * weight1;
      const s_t half_00_00 = adj_lane0*tangent0_0;
      const s_t half_00_01 = adj_lane1*tangent1_1;
      const s_t half_00_02 = adj_lane2*tangent2_2;
      const s_t half_00_10 = adj_lane3*tangent0_0;
      const s_t half_00_11 = adj_lane4*tangent1_1;
      const s_t half_00_12 = adj_lane5*tangent2_2;
      const s_t half_00_20 = adj_lane6*tangent0_0;
      const s_t half_00_21 = adj_lane7*tangent1_1;
      const s_t half_00_22 = adj_lane8*tangent2_2;
      const s_t half_01_00 = adj_lane1*tangent1_3;
      const s_t half_01_01 = adj_lane0*tangent0_4;
      const s_t half_01_10 = adj_lane4*tangent1_3;
      const s_t half_01_11 = adj_lane3*tangent0_4;
      const s_t half_01_20 = adj_lane7*tangent1_3;
      const s_t half_01_21 = adj_lane6*tangent0_4;
      const s_t half_02_00 = adj_lane2*tangent2_6;
      const s_t half_02_02 = adj_lane0*tangent0_8;
      const s_t half_02_10 = adj_lane5*tangent2_6;
      const s_t half_02_12 = adj_lane3*tangent0_8;
      const s_t half_02_20 = adj_lane8*tangent2_6;
      const s_t half_02_22 = adj_lane6*tangent0_8;
      const s_t half_11_00 = adj_lane0*tangent3_3;
      const s_t half_11_01 = adj_lane1*tangent4_4;
      const s_t half_11_02 = adj_lane2*tangent5_5;
      const s_t half_11_10 = adj_lane3*tangent3_3;
      const s_t half_11_11 = adj_lane4*tangent4_4;
      const s_t half_11_12 = adj_lane5*tangent5_5;
      const s_t half_11_20 = adj_lane6*tangent3_3;
      const s_t half_11_21 = adj_lane7*tangent4_4;
      const s_t half_11_22 = adj_lane8*tangent5_5;
      const s_t half_12_01 = adj_lane2*tangent5_7;
      const s_t half_12_02 = adj_lane1*tangent4_8;
      const s_t half_12_11 = adj_lane5*tangent5_7;
      const s_t half_12_12 = adj_lane4*tangent4_8;
      const s_t half_12_21 = adj_lane8*tangent5_7;
      const s_t half_12_22 = adj_lane7*tangent4_8;
      const s_t half_22_00 = adj_lane0*tangent6_6;
      const s_t half_22_01 = adj_lane1*tangent7_7;
      const s_t half_22_02 = adj_lane2*tangent8_8;
      const s_t half_22_10 = adj_lane3*tangent6_6;
      const s_t half_22_11 = adj_lane4*tangent7_7;
      const s_t half_22_12 = adj_lane5*tangent8_8;
      const s_t half_22_20 = adj_lane6*tangent6_6;
      const s_t half_22_21 = adj_lane7*tangent7_7;
      const s_t half_22_22 = adj_lane8*tangent8_8;
      to[0][lane] = weight1 * (adj_lane0*half_00_00 + adj_lane1*half_00_01 + adj_lane2*half_00_02);
      to[1][lane] = weight2 * (adj_lane3*half_00_00 + adj_lane4*half_00_01 + adj_lane5*half_00_02);
      to[2][lane] = weight2 * (adj_lane6*half_00_00 + adj_lane7*half_00_01 + adj_lane8*half_00_02);
      to[3][lane] = weight1 * (adj_lane3*half_00_10 + adj_lane4*half_00_11 + adj_lane5*half_00_12);
      to[4][lane] = weight2 * (adj_lane6*half_00_10 + adj_lane7*half_00_11 + adj_lane8*half_00_12);
      to[5][lane] = weight1 * (adj_lane6*half_00_20 + adj_lane7*half_00_21 + adj_lane8*half_00_22);
      to[6][lane] = weight1 * (adj_lane0*half_01_00 + adj_lane1*half_01_01);
      to[7][lane] = weight1 * (adj_lane0*half_01_10 + adj_lane1*half_01_11 + adj_lane3*half_01_00 + adj_lane4*half_01_01);
      to[8][lane] = weight1 * (adj_lane0*half_01_20 + adj_lane1*half_01_21 + adj_lane6*half_01_00 + adj_lane7*half_01_01);
      to[9][lane] = weight1 * (adj_lane3*half_01_10 + adj_lane4*half_01_11);
      to[10][lane] = weight1 * (adj_lane3*half_01_20 + adj_lane4*half_01_21 + adj_lane6*half_01_10 + adj_lane7*half_01_11);
      to[11][lane] = weight1 * (adj_lane6*half_01_20 + adj_lane7*half_01_21);
      to[12][lane] = weight1 * (adj_lane0*half_02_00 + adj_lane2*half_02_02);
      to[13][lane] = weight1 * (adj_lane0*half_02_10 + adj_lane2*half_02_12 + adj_lane3*half_02_00 + adj_lane5*half_02_02);
      to[14][lane] = weight1 * (adj_lane0*half_02_20 + adj_lane2*half_02_22 + adj_lane6*half_02_00 + adj_lane8*half_02_02);
      to[15][lane] = weight1 * (adj_lane3*half_02_10 + adj_lane5*half_02_12);
      to[16][lane] = weight1 * (adj_lane3*half_02_20 + adj_lane5*half_02_22 + adj_lane6*half_02_10 + adj_lane8*half_02_12);
      to[17][lane] = weight1 * (adj_lane6*half_02_20 + adj_lane8*half_02_22);
      to[18][lane] = weight1 * (adj_lane0*half_11_00 + adj_lane1*half_11_01 + adj_lane2*half_11_02);
      to[19][lane] = weight2 * (adj_lane3*half_11_00 + adj_lane4*half_11_01 + adj_lane5*half_11_02);
      to[20][lane] = weight2 * (adj_lane6*half_11_00 + adj_lane7*half_11_01 + adj_lane8*half_11_02);
      to[21][lane] = weight1 * (adj_lane3*half_11_10 + adj_lane4*half_11_11 + adj_lane5*half_11_12);
      to[22][lane] = weight2 * (adj_lane6*half_11_10 + adj_lane7*half_11_11 + adj_lane8*half_11_12);
      to[23][lane] = weight1 * (adj_lane6*half_11_20 + adj_lane7*half_11_21 + adj_lane8*half_11_22);
      to[24][lane] = weight1 * (adj_lane1*half_12_01 + adj_lane2*half_12_02);
      to[25][lane] = weight1 * (adj_lane1*half_12_11 + adj_lane2*half_12_12 + adj_lane4*half_12_01 + adj_lane5*half_12_02);
      to[26][lane] = weight1 * (adj_lane1*half_12_21 + adj_lane2*half_12_22 + adj_lane7*half_12_01 + adj_lane8*half_12_02);
      to[27][lane] = weight1 * (adj_lane4*half_12_11 + adj_lane5*half_12_12);
      to[28][lane] = weight1 * (adj_lane4*half_12_21 + adj_lane5*half_12_22 + adj_lane7*half_12_11 + adj_lane8*half_12_12);
      to[29][lane] = weight1 * (adj_lane7*half_12_21 + adj_lane8*half_12_22);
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

template <typename s_t, int NS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet4_affine_element_matrix(
        const s_t adj0,
        const s_t adj1,
        const s_t adj2,
        const s_t adj3,
        const s_t adj4,
        const s_t adj5,
        const s_t adj6,
        const s_t adj7,
        const s_t adj8,
        const s_t det0,
        const s_t lmbda,
        const s_t mu,
        s_t *const RSTR element_matrix
) {
  static_assert(NS == 4, "NS does not match the element");
  const s_t adj_value0 = adj0;
  const s_t adj_value1 = adj1;
  const s_t adj_value2 = adj2;
  const s_t adj_value3 = adj3;
  const s_t adj_value4 = adj4;
  const s_t adj_value5 = adj5;
  const s_t adj_value6 = adj6;
  const s_t adj_value7 = adj7;
  const s_t adj_value8 = adj8;
  const s_t idet = pow_m1(det0);
  const s_t lmbda_idet = idet*lmbda;
  const s_t mu_idet = idet*mu;
  const s_t t_t0 = pow_2(adj_value1);
  const s_t t_t1 = mu_idet*t_t0;
  const s_t t_t2 = pow_2(adj_value2);
  const s_t t_t3 = mu_idet*t_t2;
  const s_t t_t4 = pow_2(adj_value0);
  const s_t t_t5 = lmbda_idet + s_t(2)*mu_idet;
  const s_t t_t6 = adj_value0*adj_value1;
  const s_t t_t7 = adj_value0*adj_value2;
  const s_t t_t8 = mu_idet*t_t4;
  const s_t t_t9 = adj_value1*adj_value2;
  const s_t t_t10 = adj_value1*mu_idet;
  const s_t t_t11 = adj_value4*t_t10;
  const s_t t_t12 = adj_value2*mu_idet;
  const s_t t_t13 = adj_value5*t_t12;
  const s_t t_t14 = adj_value0*adj_value3;
  const s_t t_t15 = t_t11 + t_t13 + t_t14*t_t5;
  const s_t t_t16 = adj_value0*lmbda_idet;
  const s_t t_t17 = mu_idet*t_t14;
  const s_t t_t18 = adj_value1*t_t5;
  const s_t t_t19 = adj_value4*t_t18 + t_t13 + t_t17;
  const s_t t_t20 = adj_value1*lmbda_idet;
  const s_t t_t21 = adj_value2*t_t5;
  const s_t t_t22 = adj_value5*t_t21 + t_t11 + t_t17;
  const s_t t_t23 = adj_value7*t_t10;
  const s_t t_t24 = adj_value8*t_t12;
  const s_t t_t25 = adj_value0*adj_value6;
  const s_t t_t26 = t_t23 + t_t24 + t_t25*t_t5;
  const s_t t_t27 = mu_idet*t_t25;
  const s_t t_t28 = adj_value7*t_t18 + t_t24 + t_t27;
  const s_t t_t29 = adj_value8*t_t21 + t_t23 + t_t27;
  const s_t t_t30 = adj_value0*mu_idet;
  const s_t t_t31 = adj_value2*lmbda_idet;
  const s_t t_t32 = pow_2(adj_value4);
  const s_t t_t33 = mu_idet*t_t32;
  const s_t t_t34 = pow_2(adj_value5);
  const s_t t_t35 = mu_idet*t_t34;
  const s_t t_t36 = pow_2(adj_value3);
  const s_t t_t37 = adj_value3*adj_value4;
  const s_t t_t38 = adj_value3*adj_value5;
  const s_t t_t39 = mu_idet*t_t36;
  const s_t t_t40 = adj_value4*adj_value5;
  const s_t t_t41 = adj_value4*mu_idet;
  const s_t t_t42 = adj_value7*t_t41;
  const s_t t_t43 = adj_value5*mu_idet;
  const s_t t_t44 = adj_value8*t_t43;
  const s_t t_t45 = adj_value3*adj_value6;
  const s_t t_t46 = t_t42 + t_t44 + t_t45*t_t5;
  const s_t t_t47 = adj_value3*lmbda_idet;
  const s_t t_t48 = mu_idet*t_t45;
  const s_t t_t49 = adj_value4*adj_value7*t_t5 + t_t44 + t_t48;
  const s_t t_t50 = adj_value4*lmbda_idet;
  const s_t t_t51 = adj_value5*adj_value8*t_t5 + t_t42 + t_t48;
  const s_t t_t52 = adj_value3*mu_idet;
  const s_t t_t53 = adj_value5*lmbda_idet;
  const s_t t_t54 = pow_2(adj_value7);
  const s_t t_t55 = mu_idet*t_t54;
  const s_t t_t56 = pow_2(adj_value8);
  const s_t t_t57 = mu_idet*t_t56;
  const s_t t_t58 = pow_2(adj_value6);
  const s_t t_t59 = adj_value6*adj_value7;
  const s_t t_t60 = adj_value6*adj_value8;
  const s_t t_t61 = mu_idet*t_t58;
  const s_t t_t62 = adj_value7*adj_value8;
  const s_t tensor[9][6] = {
    {t_t1 + t_t3 + t_t4*t_t5, lmbda_idet*t_t6 + mu_idet*t_t6, lmbda_idet*t_t7 + mu_idet*t_t7, t_t0*t_t5 + t_t3 + t_t8, lmbda_idet*t_t9 + mu_idet*t_t9, t_t1 + t_t2*t_t5 + t_t8},
    {t_t15, adj_value3*t_t10 + adj_value4*t_t16, adj_value3*t_t12 + adj_value5*t_t16, t_t19, adj_value4*t_t12 + adj_value5*t_t20, t_t22},
    {t_t26, adj_value6*t_t10 + adj_value7*t_t16, adj_value6*t_t12 + adj_value8*t_t16, t_t28, adj_value7*t_t12 + adj_value8*t_t20, t_t29},
    {t_t15, adj_value3*t_t20 + adj_value4*t_t30, adj_value3*t_t31 + adj_value5*t_t30, t_t19, adj_value4*t_t31 + adj_value5*t_t10, t_t22},
    {t_t33 + t_t35 + t_t36*t_t5, lmbda_idet*t_t37 + mu_idet*t_t37, lmbda_idet*t_t38 + mu_idet*t_t38, t_t32*t_t5 + t_t35 + t_t39, lmbda_idet*t_t40 + mu_idet*t_t40, t_t33 + t_t34*t_t5 + t_t39},
    {t_t46, adj_value6*t_t41 + adj_value7*t_t47, adj_value6*t_t43 + adj_value8*t_t47, t_t49, adj_value7*t_t43 + adj_value8*t_t50, t_t51},
    {t_t26, adj_value6*t_t20 + adj_value7*t_t30, adj_value6*t_t31 + adj_value8*t_t30, t_t28, adj_value7*t_t31 + adj_value8*t_t10, t_t29},
    {t_t46, adj_value6*t_t50 + adj_value7*t_t52, adj_value6*t_t53 + adj_value8*t_t52, t_t49, adj_value7*t_t53 + adj_value8*t_t41, t_t51},
    {t_t5*t_t58 + t_t55 + t_t57, lmbda_idet*t_t59 + mu_idet*t_t59, lmbda_idet*t_t60 + mu_idet*t_t60, t_t5*t_t54 + t_t57 + t_t61, lmbda_idet*t_t62 + mu_idet*t_t62, t_t5*t_t56 + t_t55 + t_t61},
  };
  s_t stiffness[NS * NS][6];
  #pragma omp simd
  for (int lane = 0; lane < 6; ++lane) {
    const s_t tensor0 = tensor[0][lane];
    const s_t tensor1 = tensor[1][lane];
    const s_t tensor2 = tensor[2][lane];
    const s_t tensor3 = tensor[3][lane];
    const s_t tensor4 = tensor[4][lane];
    const s_t tensor5 = tensor[5][lane];
    const s_t tensor6 = tensor[6][lane];
    const s_t tensor7 = tensor[7][lane];
    const s_t tensor8 = tensor[8][lane];
    const s_t scale = (s_t(1) / s_t(6));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor3 = scale*tensor3;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor6 = scale*tensor6;
    const s_t scaled_tensor7 = scale*tensor7;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = scaled_tensor0 + scaled_tensor3 + scaled_tensor6;
    const s_t k_t1 = scaled_tensor1 + scaled_tensor4 + scaled_tensor7;
    const s_t k_t2 = scaled_tensor2 + scaled_tensor5 + scaled_tensor8;
    stiffness[0][lane] = k_t0 + k_t1 + k_t2;
    stiffness[1][lane] = -k_t0;
    stiffness[2][lane] = -k_t1;
    stiffness[3][lane] = -k_t2;
    stiffness[4][lane] = -scaled_tensor0 - scaled_tensor1 - scaled_tensor2;
    stiffness[5][lane] = scaled_tensor0;
    stiffness[6][lane] = scaled_tensor1;
    stiffness[7][lane] = scaled_tensor2;
    stiffness[8][lane] = -scaled_tensor3 - scaled_tensor4 - scaled_tensor5;
    stiffness[9][lane] = scaled_tensor3;
    stiffness[10][lane] = scaled_tensor4;
    stiffness[11][lane] = scaled_tensor5;
    stiffness[12][lane] = -scaled_tensor6 - scaled_tensor7 - scaled_tensor8;
    stiffness[13][lane] = scaled_tensor6;
    stiffness[14][lane] = scaled_tensor7;
    stiffness[15][lane] = scaled_tensor8;
  }
  for (int a = 0; a < NS; ++a) {
    for (int b = 0; b < NS; ++b) {
      s_t *const RSTR block = &element_matrix[(a * NS + b) * 9];
      const s_t *const RSTR ab = stiffness[a * NS + b];
      const s_t *const RSTR ba = stiffness[b * NS + a];
      block[0] = ab[0];
      block[1] = ab[1];
      block[2] = ab[2];
      block[3] = ba[1];
      block[4] = ab[3];
      block[5] = ab[4];
      block[6] = ba[2];
      block[7] = ba[4];
      block[8] = ab[5];
    }
  }
}

template <typename s_t, int NS>
static SFEM_INLINE void linear_elasticity_d3_simplex_tet10_affine_element_matrix(
        const s_t adj0,
        const s_t adj1,
        const s_t adj2,
        const s_t adj3,
        const s_t adj4,
        const s_t adj5,
        const s_t adj6,
        const s_t adj7,
        const s_t adj8,
        const s_t det0,
        const s_t lmbda,
        const s_t mu,
        s_t *const RSTR element_matrix
) {
  static_assert(NS == 10, "NS does not match the element");
  const s_t adj_value0 = adj0;
  const s_t adj_value1 = adj1;
  const s_t adj_value2 = adj2;
  const s_t adj_value3 = adj3;
  const s_t adj_value4 = adj4;
  const s_t adj_value5 = adj5;
  const s_t adj_value6 = adj6;
  const s_t adj_value7 = adj7;
  const s_t adj_value8 = adj8;
  const s_t idet = pow_m1(det0);
  const s_t lmbda_idet = idet*lmbda;
  const s_t mu_idet = idet*mu;
  const s_t t_t0 = pow_2(adj_value1);
  const s_t t_t1 = mu_idet*t_t0;
  const s_t t_t2 = pow_2(adj_value2);
  const s_t t_t3 = mu_idet*t_t2;
  const s_t t_t4 = pow_2(adj_value0);
  const s_t t_t5 = lmbda_idet + s_t(2)*mu_idet;
  const s_t t_t6 = adj_value0*adj_value1;
  const s_t t_t7 = adj_value0*adj_value2;
  const s_t t_t8 = mu_idet*t_t4;
  const s_t t_t9 = adj_value1*adj_value2;
  const s_t t_t10 = adj_value1*mu_idet;
  const s_t t_t11 = adj_value4*t_t10;
  const s_t t_t12 = adj_value2*mu_idet;
  const s_t t_t13 = adj_value5*t_t12;
  const s_t t_t14 = adj_value0*adj_value3;
  const s_t t_t15 = t_t11 + t_t13 + t_t14*t_t5;
  const s_t t_t16 = adj_value0*lmbda_idet;
  const s_t t_t17 = mu_idet*t_t14;
  const s_t t_t18 = adj_value1*t_t5;
  const s_t t_t19 = adj_value4*t_t18 + t_t13 + t_t17;
  const s_t t_t20 = adj_value1*lmbda_idet;
  const s_t t_t21 = adj_value2*t_t5;
  const s_t t_t22 = adj_value5*t_t21 + t_t11 + t_t17;
  const s_t t_t23 = adj_value7*t_t10;
  const s_t t_t24 = adj_value8*t_t12;
  const s_t t_t25 = adj_value0*adj_value6;
  const s_t t_t26 = t_t23 + t_t24 + t_t25*t_t5;
  const s_t t_t27 = mu_idet*t_t25;
  const s_t t_t28 = adj_value7*t_t18 + t_t24 + t_t27;
  const s_t t_t29 = adj_value8*t_t21 + t_t23 + t_t27;
  const s_t t_t30 = adj_value0*mu_idet;
  const s_t t_t31 = adj_value2*lmbda_idet;
  const s_t t_t32 = pow_2(adj_value4);
  const s_t t_t33 = mu_idet*t_t32;
  const s_t t_t34 = pow_2(adj_value5);
  const s_t t_t35 = mu_idet*t_t34;
  const s_t t_t36 = pow_2(adj_value3);
  const s_t t_t37 = adj_value3*adj_value4;
  const s_t t_t38 = adj_value3*adj_value5;
  const s_t t_t39 = mu_idet*t_t36;
  const s_t t_t40 = adj_value4*adj_value5;
  const s_t t_t41 = adj_value4*mu_idet;
  const s_t t_t42 = adj_value7*t_t41;
  const s_t t_t43 = adj_value5*mu_idet;
  const s_t t_t44 = adj_value8*t_t43;
  const s_t t_t45 = adj_value3*adj_value6;
  const s_t t_t46 = t_t42 + t_t44 + t_t45*t_t5;
  const s_t t_t47 = adj_value3*lmbda_idet;
  const s_t t_t48 = mu_idet*t_t45;
  const s_t t_t49 = adj_value4*adj_value7*t_t5 + t_t44 + t_t48;
  const s_t t_t50 = adj_value4*lmbda_idet;
  const s_t t_t51 = adj_value5*adj_value8*t_t5 + t_t42 + t_t48;
  const s_t t_t52 = adj_value3*mu_idet;
  const s_t t_t53 = adj_value5*lmbda_idet;
  const s_t t_t54 = pow_2(adj_value7);
  const s_t t_t55 = mu_idet*t_t54;
  const s_t t_t56 = pow_2(adj_value8);
  const s_t t_t57 = mu_idet*t_t56;
  const s_t t_t58 = pow_2(adj_value6);
  const s_t t_t59 = adj_value6*adj_value7;
  const s_t t_t60 = adj_value6*adj_value8;
  const s_t t_t61 = mu_idet*t_t58;
  const s_t t_t62 = adj_value7*adj_value8;
  const s_t tensor[9][6] = {
    {t_t1 + t_t3 + t_t4*t_t5, lmbda_idet*t_t6 + mu_idet*t_t6, lmbda_idet*t_t7 + mu_idet*t_t7, t_t0*t_t5 + t_t3 + t_t8, lmbda_idet*t_t9 + mu_idet*t_t9, t_t1 + t_t2*t_t5 + t_t8},
    {t_t15, adj_value3*t_t10 + adj_value4*t_t16, adj_value3*t_t12 + adj_value5*t_t16, t_t19, adj_value4*t_t12 + adj_value5*t_t20, t_t22},
    {t_t26, adj_value6*t_t10 + adj_value7*t_t16, adj_value6*t_t12 + adj_value8*t_t16, t_t28, adj_value7*t_t12 + adj_value8*t_t20, t_t29},
    {t_t15, adj_value3*t_t20 + adj_value4*t_t30, adj_value3*t_t31 + adj_value5*t_t30, t_t19, adj_value4*t_t31 + adj_value5*t_t10, t_t22},
    {t_t33 + t_t35 + t_t36*t_t5, lmbda_idet*t_t37 + mu_idet*t_t37, lmbda_idet*t_t38 + mu_idet*t_t38, t_t32*t_t5 + t_t35 + t_t39, lmbda_idet*t_t40 + mu_idet*t_t40, t_t33 + t_t34*t_t5 + t_t39},
    {t_t46, adj_value6*t_t41 + adj_value7*t_t47, adj_value6*t_t43 + adj_value8*t_t47, t_t49, adj_value7*t_t43 + adj_value8*t_t50, t_t51},
    {t_t26, adj_value6*t_t20 + adj_value7*t_t30, adj_value6*t_t31 + adj_value8*t_t30, t_t28, adj_value7*t_t31 + adj_value8*t_t10, t_t29},
    {t_t46, adj_value6*t_t50 + adj_value7*t_t52, adj_value6*t_t53 + adj_value8*t_t52, t_t49, adj_value7*t_t53 + adj_value8*t_t41, t_t51},
    {t_t5*t_t58 + t_t55 + t_t57, lmbda_idet*t_t59 + mu_idet*t_t59, lmbda_idet*t_t60 + mu_idet*t_t60, t_t5*t_t54 + t_t57 + t_t61, lmbda_idet*t_t62 + mu_idet*t_t62, t_t5*t_t56 + t_t55 + t_t61},
  };
  s_t stiffness[NS * NS][6];
  #pragma omp simd
  for (int lane = 0; lane < 6; ++lane) {
    const s_t tensor0 = tensor[0][lane];
    const s_t tensor1 = tensor[1][lane];
    const s_t tensor2 = tensor[2][lane];
    const s_t tensor3 = tensor[3][lane];
    const s_t tensor4 = tensor[4][lane];
    const s_t tensor5 = tensor[5][lane];
    const s_t tensor6 = tensor[6][lane];
    const s_t tensor7 = tensor[7][lane];
    const s_t tensor8 = tensor[8][lane];
    const s_t scale = (s_t(1) / s_t(30));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor3 = scale*tensor3;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor6 = scale*tensor6;
    const s_t scaled_tensor7 = scale*tensor7;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = s_t(3)*scaled_tensor0;
    const s_t k_t1 = s_t(3)*scaled_tensor4;
    const s_t k_t2 = s_t(3)*scaled_tensor8;
    const s_t k_t3 = s_t(3)*scaled_tensor1;
    const s_t k_t4 = s_t(3)*scaled_tensor2;
    const s_t k_t5 = k_t3 + k_t4;
    const s_t k_t6 = s_t(3)*scaled_tensor3;
    const s_t k_t7 = s_t(3)*scaled_tensor5;
    const s_t k_t8 = k_t6 + k_t7;
    const s_t k_t9 = s_t(3)*scaled_tensor6;
    const s_t k_t10 = s_t(3)*scaled_tensor7;
    const s_t k_t11 = k_t10 + k_t9;
    const s_t k_t12 = scaled_tensor0 + scaled_tensor6;
    const s_t k_t13 = scaled_tensor4 + scaled_tensor7;
    const s_t k_t14 = scaled_tensor5 + scaled_tensor8;
    const s_t k_t15 = s_t(4)*scaled_tensor0;
    const s_t k_t16 = s_t(4)*scaled_tensor3;
    const s_t k_t17 = s_t(4)*scaled_tensor6;
    const s_t k_t18 = scaled_tensor1 + scaled_tensor2;
    const s_t k_t19 = scaled_tensor4 + scaled_tensor5;
    const s_t k_t20 = scaled_tensor7 + scaled_tensor8;
    const s_t k_t21 = k_t19 + k_t20;
    const s_t k_t22 = k_t18 + k_t21;
    const s_t k_t23 = scaled_tensor0 + scaled_tensor1;
    const s_t k_t24 = scaled_tensor3 + scaled_tensor4;
    const s_t k_t25 = scaled_tensor6 + scaled_tensor7;
    const s_t k_t26 = k_t23 + k_t24 + k_t25;
    const s_t k_t27 = s_t(4)*scaled_tensor4;
    const s_t k_t28 = s_t(4)*scaled_tensor7;
    const s_t k_t29 = s_t(4)*scaled_tensor1;
    const s_t k_t30 = scaled_tensor0 + scaled_tensor2;
    const s_t k_t31 = scaled_tensor3 + scaled_tensor5;
    const s_t k_t32 = scaled_tensor6 + scaled_tensor8;
    const s_t k_t33 = k_t30 + k_t31 + k_t32;
    const s_t k_t34 = s_t(4)*scaled_tensor8;
    const s_t k_t35 = s_t(4)*scaled_tensor5;
    const s_t k_t36 = s_t(4)*scaled_tensor2;
    const s_t k_t37 = k_t30 + scaled_tensor1;
    const s_t k_t38 = k_t19 + scaled_tensor3;
    const s_t k_t39 = -scaled_tensor4;
    const s_t k_t40 = k_t20 + scaled_tensor6;
    const s_t k_t41 = -scaled_tensor8;
    const s_t k_t42 = k_t15 + k_t36;
    const s_t k_t43 = scaled_tensor3 + scaled_tensor6;
    const s_t k_t44 = k_t21 + k_t43;
    const s_t k_t45 = k_t16 + k_t29;
    const s_t k_t46 = s_t(8)*scaled_tensor0;
    const s_t k_t47 = s_t(8)*scaled_tensor4;
    const s_t k_t48 = k_t46 + k_t47;
    const s_t k_t49 = k_t45 + k_t48;
    const s_t k_t50 = s_t(8)*scaled_tensor5;
    const s_t k_t51 = k_t36 + k_t50;
    const s_t k_t52 = s_t(8)*scaled_tensor8;
    const s_t k_t53 = k_t17 + s_t(8)*scaled_tensor7;
    const s_t k_t54 = k_t52 + k_t53;
    const s_t k_t55 = k_t45 + k_t47;
    const s_t k_t56 = k_t17 + k_t34;
    const s_t k_t57 = k_t35 + k_t56;
    const s_t k_t58 = k_t16 + k_t27;
    const s_t k_t59 = k_t17 + k_t36;
    const s_t k_t60 = k_t28 + k_t59;
    const s_t k_t61 = k_t16 + k_t50;
    const s_t k_t62 = k_t52 + k_t59;
    const s_t k_t63 = k_t27 + k_t35;
    const s_t k_t64 = k_t28 + k_t34;
    const s_t k_t65 = -k_t63 - k_t64;
    const s_t k_t66 = k_t37 + k_t38;
    const s_t k_t67 = k_t45 + k_t46;
    const s_t k_t68 = s_t(8)*scaled_tensor2;
    const s_t k_t69 = k_t35 + k_t68;
    const s_t k_t70 = -k_t15 - k_t27 - k_t45;
    const s_t k_t71 = k_t29 + k_t68;
    const s_t k_t72 = k_t37 + k_t40;
    const s_t k_t73 = k_t36 + k_t64;
    const s_t k_t74 = k_t28 + s_t(8)*scaled_tensor6;
    const s_t k_t75 = k_t52 + k_t74;
    const s_t k_t76 = k_t15 + k_t29;
    const s_t k_t77 = k_t28 + k_t35;
    const s_t k_t78 = k_t17 + k_t77;
    const s_t k_t79 = -k_t42 - k_t56;
    const s_t k_t80 = k_t52 + k_t77;
    const s_t k_t81 = s_t(8)*scaled_tensor3;
    const s_t k_t82 = s_t(8)*scaled_tensor1;
    const s_t k_t83 = k_t77 + k_t82;
    stiffness[0][lane] = k_t0 + k_t1 + k_t11 + k_t2 + k_t5 + k_t8;
    stiffness[1][lane] = k_t12 + scaled_tensor3;
    stiffness[2][lane] = k_t13 + scaled_tensor1;
    stiffness[3][lane] = k_t14 + scaled_tensor2;
    stiffness[4][lane] = -k_t15 - k_t16 - k_t17 - k_t22;
    stiffness[5][lane] = k_t26;
    stiffness[6][lane] = -k_t27 - k_t28 - k_t29 - k_t33;
    stiffness[7][lane] = -k_t26 - k_t34 - k_t35 - k_t36;
    stiffness[8][lane] = k_t33;
    stiffness[9][lane] = k_t22;
    stiffness[10][lane] = k_t37;
    stiffness[11][lane] = k_t0;
    stiffness[12][lane] = -scaled_tensor1;
    stiffness[13][lane] = -scaled_tensor2;
    stiffness[14][lane] = -k_t15 - k_t5;
    stiffness[15][lane] = k_t3 - scaled_tensor0;
    stiffness[16][lane] = k_t30;
    stiffness[17][lane] = k_t23;
    stiffness[18][lane] = k_t4 - scaled_tensor0;
    stiffness[19][lane] = -k_t18;
    stiffness[20][lane] = k_t38;
    stiffness[21][lane] = -scaled_tensor3;
    stiffness[22][lane] = k_t1;
    stiffness[23][lane] = -scaled_tensor5;
    stiffness[24][lane] = k_t19;
    stiffness[25][lane] = k_t39 + k_t6;
    stiffness[26][lane] = -k_t27 - k_t8;
    stiffness[27][lane] = k_t24;
    stiffness[28][lane] = -k_t31;
    stiffness[29][lane] = k_t7 - scaled_tensor4;
    stiffness[30][lane] = k_t40;
    stiffness[31][lane] = -scaled_tensor6;
    stiffness[32][lane] = -scaled_tensor7;
    stiffness[33][lane] = k_t2;
    stiffness[34][lane] = k_t20;
    stiffness[35][lane] = -k_t25;
    stiffness[36][lane] = k_t32;
    stiffness[37][lane] = -k_t11 - k_t34;
    stiffness[38][lane] = k_t41 + k_t9;
    stiffness[39][lane] = k_t10 + k_t41;
    stiffness[40][lane] = -k_t29 - k_t42 - k_t44;
    stiffness[41][lane] = -k_t15 - k_t6 - k_t9;
    stiffness[42][lane] = k_t13;
    stiffness[43][lane] = k_t14;
    stiffness[44][lane] = k_t49 + k_t51 + k_t54;
    stiffness[45][lane] = -k_t53 - k_t55;
    stiffness[46][lane] = k_t45 + k_t57;
    stiffness[47][lane] = k_t58 + k_t60;
    stiffness[48][lane] = -k_t61 - k_t62;
    stiffness[49][lane] = k_t65;
    stiffness[50][lane] = k_t66;
    stiffness[51][lane] = k_t6 - scaled_tensor0;
    stiffness[52][lane] = k_t3 + k_t39;
    stiffness[53][lane] = -scaled_tensor2 - scaled_tensor5;
    stiffness[54][lane] = -k_t51 - k_t55;
    stiffness[55][lane] = k_t49;
    stiffness[56][lane] = -k_t67 - k_t69;
    stiffness[57][lane] = k_t70;
    stiffness[58][lane] = k_t42 + k_t61;
    stiffness[59][lane] = k_t63 + k_t71;
    stiffness[60][lane] = -k_t16 - k_t63 - k_t72;
    stiffness[61][lane] = k_t12;
    stiffness[62][lane] = -k_t10 - k_t27 - k_t3;
    stiffness[63][lane] = scaled_tensor2 + scaled_tensor8;
    stiffness[64][lane] = k_t45 + k_t73;
    stiffness[65][lane] = -k_t67 - k_t74;
    stiffness[66][lane] = k_t49 + k_t69 + k_t75;
    stiffness[67][lane] = k_t76 + k_t78;
    stiffness[68][lane] = k_t79;
    stiffness[69][lane] = -k_t71 - k_t80;
    stiffness[70][lane] = -k_t17 - k_t64 - k_t66;
    stiffness[71][lane] = scaled_tensor0 + scaled_tensor3;
    stiffness[72][lane] = scaled_tensor1 + scaled_tensor4;
    stiffness[73][lane] = -k_t34 - k_t4 - k_t7;
    stiffness[74][lane] = k_t29 + k_t59 + k_t63;
    stiffness[75][lane] = k_t70;
    stiffness[76][lane] = k_t16 + k_t42 + k_t77;
    stiffness[77][lane] = k_t48 + k_t62 + k_t81 + k_t83;
    stiffness[78][lane] = -k_t35 - k_t46 - k_t59 - k_t81;
    stiffness[79][lane] = -k_t36 - k_t47 - k_t83;
    stiffness[80][lane] = k_t72;
    stiffness[81][lane] = k_t9 - scaled_tensor0;
    stiffness[82][lane] = -scaled_tensor1 - scaled_tensor7;
    stiffness[83][lane] = k_t4 + k_t41;
    stiffness[84][lane] = -k_t29 - k_t36 - k_t54;
    stiffness[85][lane] = k_t53 + k_t76;
    stiffness[86][lane] = k_t79;
    stiffness[87][lane] = -k_t46 - k_t60 - k_t82;
    stiffness[88][lane] = k_t46 + k_t62;
    stiffness[89][lane] = k_t73 + k_t82;
    stiffness[90][lane] = k_t44;
    stiffness[91][lane] = -k_t43;
    stiffness[92][lane] = k_t10 - scaled_tensor4;
    stiffness[93][lane] = k_t41 + k_t7;
    stiffness[94][lane] = k_t65;
    stiffness[95][lane] = k_t58 + k_t74;
    stiffness[96][lane] = -k_t16 - k_t35 - k_t75;
    stiffness[97][lane] = -k_t47 - k_t78 - k_t81;
    stiffness[98][lane] = k_t57 + k_t81;
    stiffness[99][lane] = k_t47 + k_t80;
  }
  for (int a = 0; a < NS; ++a) {
    for (int b = 0; b < NS; ++b) {
      s_t *const RSTR block = &element_matrix[(a * NS + b) * 9];
      const s_t *const RSTR ab = stiffness[a * NS + b];
      const s_t *const RSTR ba = stiffness[b * NS + a];
      block[0] = ab[0];
      block[1] = ab[1];
      block[2] = ab[2];
      block[3] = ba[1];
      block[4] = ab[3];
      block[5] = ab[4];
      block[6] = ba[2];
      block[7] = ba[4];
      block[8] = ab[5];
    }
  }
}

} // namespace codegen
} // namespace sfem

#endif
