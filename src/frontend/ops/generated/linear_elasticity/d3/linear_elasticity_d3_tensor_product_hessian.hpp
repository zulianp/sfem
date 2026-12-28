#ifndef LINEAR_ELASTICITY_D3_TENSOR_PRODUCT_HESSIAN_HPP
#define LINEAR_ELASTICITY_D3_TENSOR_PRODUCT_HESSIAN_HPP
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
static SFEM_INLINE void linear_elasticity_d3_tensor_product_direct_hessian_tensor_product_element_matrix(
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
    for (int q = 0; q < NQ; ++q) {
      s_t D[81], adj_q[ND * ND], weight;
      point_tangent(q, D, adj_q, weight);
      s_t g_ref[ND * NS];
      tensor_point_reference_gradients_scalar<s_t, NQ, NS, ND>(shape_1d, grad_1d, q, g_ref);
      point_test_symmetric_scalar<s_t, NS, ND, NC>(g_ref, adj_q, weight, D, element_matrix);
    }
    mirror_upper_triangle_scalar<s_t, NDOFS>(element_matrix);
  } else {
    static constexpr int NP = NQ1 * NQ1;
    s_t slab_tangent[NP * 81];
    s_t flux[NC * ND * NP];
    for (int q_last = 0; q_last < NQ1; ++q_last) {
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

template <typename s_t, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_tensor_product_hex8_affine_hessian_diag_block(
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
  static_assert(NS == 8, "NS does not match the element");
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
    const s_t d_t0 = ((s_t(1) / s_t(12)))*t01_00;
    const s_t d_t1 = ((s_t(1) / s_t(12)))*t02_00;
    const s_t d_t2 = ((s_t(1) / s_t(9)))*t00_00;
    const s_t d_t3 = ((s_t(1) / s_t(9)))*t11_00;
    const s_t d_t4 = ((s_t(1) / s_t(9)))*t22_00;
    const s_t d_t5 = ((s_t(1) / s_t(12)))*t12_00;
    const s_t d_t6 = d_t2 + d_t3 + d_t4 + d_t5;
    const s_t d_t7 = d_t0 + d_t1 + d_t6;
    const s_t d_t8 = ((s_t(1) / s_t(12)))*t01_11;
    const s_t d_t9 = ((s_t(1) / s_t(12)))*t02_11;
    const s_t d_t10 = ((s_t(1) / s_t(9)))*t00_11;
    const s_t d_t11 = ((s_t(1) / s_t(9)))*t11_11;
    const s_t d_t12 = ((s_t(1) / s_t(9)))*t22_11;
    const s_t d_t13 = ((s_t(1) / s_t(12)))*t12_11;
    const s_t d_t14 = d_t10 + d_t11 + d_t12 + d_t13;
    const s_t d_t15 = d_t14 + d_t8 + d_t9;
    const s_t d_t16 = ((s_t(1) / s_t(12)))*t01_22;
    const s_t d_t17 = ((s_t(1) / s_t(12)))*t02_22;
    const s_t d_t18 = ((s_t(1) / s_t(9)))*t00_22;
    const s_t d_t19 = ((s_t(1) / s_t(9)))*t11_22;
    const s_t d_t20 = ((s_t(1) / s_t(9)))*t22_22;
    const s_t d_t21 = ((s_t(1) / s_t(12)))*t12_22;
    const s_t d_t22 = d_t18 + d_t19 + d_t20 + d_t21;
    const s_t d_t23 = d_t16 + d_t17 + d_t22;
    const s_t d_t24 = -d_t0;
    const s_t d_t25 = -d_t1;
    const s_t d_t26 = d_t24 + d_t25 + d_t6;
    const s_t d_t27 = -d_t8;
    const s_t d_t28 = -d_t9;
    const s_t d_t29 = d_t14 + d_t27 + d_t28;
    const s_t d_t30 = -d_t16;
    const s_t d_t31 = -d_t17;
    const s_t d_t32 = d_t22 + d_t30 + d_t31;
    const s_t d_t33 = d_t2 + d_t3 + d_t4 - d_t5;
    const s_t d_t34 = d_t1 + d_t24 + d_t33;
    const s_t d_t35 = d_t10 + d_t11 + d_t12 - d_t13;
    const s_t d_t36 = d_t27 + d_t35 + d_t9;
    const s_t d_t37 = d_t18 + d_t19 + d_t20 - d_t21;
    const s_t d_t38 = d_t17 + d_t30 + d_t37;
    const s_t d_t39 = d_t0 + d_t25 + d_t33;
    const s_t d_t40 = d_t28 + d_t35 + d_t8;
    const s_t d_t41 = d_t16 + d_t31 + d_t37;
    out_streams[0][lane] += d_t7;
    out_streams[1][lane] += d_t15;
    out_streams[2][lane] += d_t23;
    out_streams[3][lane] += d_t26;
    out_streams[4][lane] += d_t29;
    out_streams[5][lane] += d_t32;
    out_streams[6][lane] += d_t34;
    out_streams[7][lane] += d_t36;
    out_streams[8][lane] += d_t38;
    out_streams[9][lane] += d_t39;
    out_streams[10][lane] += d_t40;
    out_streams[11][lane] += d_t41;
    out_streams[12][lane] += d_t39;
    out_streams[13][lane] += d_t40;
    out_streams[14][lane] += d_t41;
    out_streams[15][lane] += d_t34;
    out_streams[16][lane] += d_t36;
    out_streams[17][lane] += d_t38;
    out_streams[18][lane] += d_t26;
    out_streams[19][lane] += d_t29;
    out_streams[20][lane] += d_t32;
    out_streams[21][lane] += d_t7;
    out_streams[22][lane] += d_t15;
    out_streams[23][lane] += d_t23;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_tensor_product_hessian_diag_block(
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
        s_t *const RSTR out_streams[NS * 3]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 3;
  static constexpr int NP = 6;
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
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
  }
  tensor_diagonal_3d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

template <typename s_t, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_tensor_product_hex8_affine_hessian_block_diag_sym_block(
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
  static_assert(NS == 8, "NS does not match the element");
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
    const s_t d_t0 = ((s_t(1) / s_t(12)))*t01_00;
    const s_t d_t1 = ((s_t(1) / s_t(12)))*t02_00;
    const s_t d_t2 = ((s_t(1) / s_t(9)))*t00_00;
    const s_t d_t3 = ((s_t(1) / s_t(9)))*t11_00;
    const s_t d_t4 = ((s_t(1) / s_t(9)))*t22_00;
    const s_t d_t5 = ((s_t(1) / s_t(12)))*t12_00;
    const s_t d_t6 = d_t2 + d_t3 + d_t4 + d_t5;
    const s_t d_t7 = d_t0 + d_t1 + d_t6;
    const s_t d_t8 = ((s_t(1) / s_t(12)))*t01_01;
    const s_t d_t9 = ((s_t(1) / s_t(12)))*t02_01;
    const s_t d_t10 = ((s_t(1) / s_t(9)))*t00_01;
    const s_t d_t11 = ((s_t(1) / s_t(9)))*t11_01;
    const s_t d_t12 = ((s_t(1) / s_t(9)))*t22_01;
    const s_t d_t13 = ((s_t(1) / s_t(12)))*t12_01;
    const s_t d_t14 = d_t10 + d_t11 + d_t12 + d_t13;
    const s_t d_t15 = d_t14 + d_t8 + d_t9;
    const s_t d_t16 = ((s_t(1) / s_t(12)))*t01_02;
    const s_t d_t17 = ((s_t(1) / s_t(12)))*t02_02;
    const s_t d_t18 = ((s_t(1) / s_t(9)))*t00_02;
    const s_t d_t19 = ((s_t(1) / s_t(9)))*t11_02;
    const s_t d_t20 = ((s_t(1) / s_t(9)))*t22_02;
    const s_t d_t21 = ((s_t(1) / s_t(12)))*t12_02;
    const s_t d_t22 = d_t18 + d_t19 + d_t20 + d_t21;
    const s_t d_t23 = d_t16 + d_t17 + d_t22;
    const s_t d_t24 = ((s_t(1) / s_t(12)))*t01_11;
    const s_t d_t25 = ((s_t(1) / s_t(12)))*t02_11;
    const s_t d_t26 = ((s_t(1) / s_t(9)))*t00_11;
    const s_t d_t27 = ((s_t(1) / s_t(9)))*t11_11;
    const s_t d_t28 = ((s_t(1) / s_t(9)))*t22_11;
    const s_t d_t29 = ((s_t(1) / s_t(12)))*t12_11;
    const s_t d_t30 = d_t26 + d_t27 + d_t28 + d_t29;
    const s_t d_t31 = d_t24 + d_t25 + d_t30;
    const s_t d_t32 = ((s_t(1) / s_t(12)))*t01_12;
    const s_t d_t33 = ((s_t(1) / s_t(12)))*t02_12;
    const s_t d_t34 = ((s_t(1) / s_t(9)))*t00_12;
    const s_t d_t35 = ((s_t(1) / s_t(9)))*t11_12;
    const s_t d_t36 = ((s_t(1) / s_t(9)))*t22_12;
    const s_t d_t37 = ((s_t(1) / s_t(12)))*t12_12;
    const s_t d_t38 = d_t34 + d_t35 + d_t36 + d_t37;
    const s_t d_t39 = d_t32 + d_t33 + d_t38;
    const s_t d_t40 = ((s_t(1) / s_t(12)))*t01_22;
    const s_t d_t41 = ((s_t(1) / s_t(12)))*t02_22;
    const s_t d_t42 = ((s_t(1) / s_t(9)))*t00_22;
    const s_t d_t43 = ((s_t(1) / s_t(9)))*t11_22;
    const s_t d_t44 = ((s_t(1) / s_t(9)))*t22_22;
    const s_t d_t45 = ((s_t(1) / s_t(12)))*t12_22;
    const s_t d_t46 = d_t42 + d_t43 + d_t44 + d_t45;
    const s_t d_t47 = d_t40 + d_t41 + d_t46;
    const s_t d_t48 = -d_t0;
    const s_t d_t49 = -d_t1;
    const s_t d_t50 = d_t48 + d_t49 + d_t6;
    const s_t d_t51 = -d_t8;
    const s_t d_t52 = -d_t9;
    const s_t d_t53 = d_t14 + d_t51 + d_t52;
    const s_t d_t54 = -d_t16;
    const s_t d_t55 = -d_t17;
    const s_t d_t56 = d_t22 + d_t54 + d_t55;
    const s_t d_t57 = -d_t24;
    const s_t d_t58 = -d_t25;
    const s_t d_t59 = d_t30 + d_t57 + d_t58;
    const s_t d_t60 = -d_t32;
    const s_t d_t61 = -d_t33;
    const s_t d_t62 = d_t38 + d_t60 + d_t61;
    const s_t d_t63 = -d_t40;
    const s_t d_t64 = -d_t41;
    const s_t d_t65 = d_t46 + d_t63 + d_t64;
    const s_t d_t66 = d_t2 + d_t3 + d_t4 - d_t5;
    const s_t d_t67 = d_t1 + d_t48 + d_t66;
    const s_t d_t68 = d_t10 + d_t11 + d_t12 - d_t13;
    const s_t d_t69 = d_t51 + d_t68 + d_t9;
    const s_t d_t70 = d_t18 + d_t19 + d_t20 - d_t21;
    const s_t d_t71 = d_t17 + d_t54 + d_t70;
    const s_t d_t72 = d_t26 + d_t27 + d_t28 - d_t29;
    const s_t d_t73 = d_t25 + d_t57 + d_t72;
    const s_t d_t74 = d_t34 + d_t35 + d_t36 - d_t37;
    const s_t d_t75 = d_t33 + d_t60 + d_t74;
    const s_t d_t76 = d_t42 + d_t43 + d_t44 - d_t45;
    const s_t d_t77 = d_t41 + d_t63 + d_t76;
    const s_t d_t78 = d_t0 + d_t49 + d_t66;
    const s_t d_t79 = d_t52 + d_t68 + d_t8;
    const s_t d_t80 = d_t16 + d_t55 + d_t70;
    const s_t d_t81 = d_t24 + d_t58 + d_t72;
    const s_t d_t82 = d_t32 + d_t61 + d_t74;
    const s_t d_t83 = d_t40 + d_t64 + d_t76;
    out_streams[0][lane] += d_t7;
    out_streams[1][lane] += d_t15;
    out_streams[2][lane] += d_t23;
    out_streams[3][lane] += d_t31;
    out_streams[4][lane] += d_t39;
    out_streams[5][lane] += d_t47;
    out_streams[6][lane] += d_t50;
    out_streams[7][lane] += d_t53;
    out_streams[8][lane] += d_t56;
    out_streams[9][lane] += d_t59;
    out_streams[10][lane] += d_t62;
    out_streams[11][lane] += d_t65;
    out_streams[12][lane] += d_t67;
    out_streams[13][lane] += d_t69;
    out_streams[14][lane] += d_t71;
    out_streams[15][lane] += d_t73;
    out_streams[16][lane] += d_t75;
    out_streams[17][lane] += d_t77;
    out_streams[18][lane] += d_t78;
    out_streams[19][lane] += d_t79;
    out_streams[20][lane] += d_t80;
    out_streams[21][lane] += d_t81;
    out_streams[22][lane] += d_t82;
    out_streams[23][lane] += d_t83;
    out_streams[24][lane] += d_t78;
    out_streams[25][lane] += d_t79;
    out_streams[26][lane] += d_t80;
    out_streams[27][lane] += d_t81;
    out_streams[28][lane] += d_t82;
    out_streams[29][lane] += d_t83;
    out_streams[30][lane] += d_t67;
    out_streams[31][lane] += d_t69;
    out_streams[32][lane] += d_t71;
    out_streams[33][lane] += d_t73;
    out_streams[34][lane] += d_t75;
    out_streams[35][lane] += d_t77;
    out_streams[36][lane] += d_t50;
    out_streams[37][lane] += d_t53;
    out_streams[38][lane] += d_t56;
    out_streams[39][lane] += d_t59;
    out_streams[40][lane] += d_t62;
    out_streams[41][lane] += d_t65;
    out_streams[42][lane] += d_t7;
    out_streams[43][lane] += d_t15;
    out_streams[44][lane] += d_t23;
    out_streams[45][lane] += d_t31;
    out_streams[46][lane] += d_t39;
    out_streams[47][lane] += d_t47;
  }
}

template <typename s_t, int NQ, int NS, int VS>
static SFEM_INLINE void linear_elasticity_d3_tensor_product_hessian_block_diag_sym_block(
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
        s_t *const RSTR out_streams[NS * 6]
) {
  static_assert(NQ > 0, "NQ must be positive");
  static_assert(VS > 0, "VS must be positive");
  static constexpr int NQ1 = integer_root(NQ, 3);
  static constexpr int NO = 6;
  static constexpr int NP = 6;
  s_t pulled_back[NQ * NO * NP][VS];
  for (int q = 0; q < NQ; ++q) {
    const int qx = q % NQ1;
    const int qy = (q / NQ1) % NQ1;
    const int qz = q / (NQ1 * NQ1);
    const s_t qw = q_weight_1d[qx] * q_weight_1d[qy] * q_weight_1d[qz];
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
  }
  tensor_diagonal_3d<s_t, NQ, NS, VS, NO>(ne, shape_1d, grad_1d, pulled_back, out_streams);
}

template <typename s_t, int NS>
static SFEM_INLINE void linear_elasticity_d3_tensor_product_hex8_affine_element_matrix(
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
  static_assert(NS == 8, "NS does not match the element");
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
    const s_t scale = (s_t(1) / s_t(72));
    const s_t scaled_tensor0 = scale*tensor0;
    const s_t scaled_tensor1 = scale*tensor1;
    const s_t scaled_tensor2 = scale*tensor2;
    const s_t scaled_tensor3 = scale*tensor3;
    const s_t scaled_tensor4 = scale*tensor4;
    const s_t scaled_tensor5 = scale*tensor5;
    const s_t scaled_tensor6 = scale*tensor6;
    const s_t scaled_tensor7 = scale*tensor7;
    const s_t scaled_tensor8 = scale*tensor8;
    const s_t k_t0 = s_t(6)*scaled_tensor1;
    const s_t k_t1 = s_t(6)*scaled_tensor2;
    const s_t k_t2 = k_t0 + k_t1;
    const s_t k_t3 = s_t(6)*scaled_tensor3;
    const s_t k_t4 = s_t(6)*scaled_tensor5;
    const s_t k_t5 = k_t3 + k_t4;
    const s_t k_t6 = s_t(6)*scaled_tensor6;
    const s_t k_t7 = s_t(6)*scaled_tensor7;
    const s_t k_t8 = k_t6 + k_t7;
    const s_t k_t9 = s_t(8)*scaled_tensor0;
    const s_t k_t10 = s_t(8)*scaled_tensor4;
    const s_t k_t11 = s_t(8)*scaled_tensor8;
    const s_t k_t12 = k_t10 + k_t11 + k_t9;
    const s_t k_t13 = k_t12 + k_t2 + k_t5 + k_t8;
    const s_t k_t14 = -k_t3;
    const s_t k_t15 = -k_t6;
    const s_t k_t16 = k_t14 + k_t15;
    const s_t k_t17 = s_t(3)*scaled_tensor7;
    const s_t k_t18 = s_t(4)*scaled_tensor4;
    const s_t k_t19 = k_t17 + k_t18;
    const s_t k_t20 = s_t(3)*scaled_tensor5;
    const s_t k_t21 = s_t(4)*scaled_tensor8;
    const s_t k_t22 = k_t20 + k_t21;
    const s_t k_t23 = k_t19 + k_t22 - k_t9;
    const s_t k_t24 = k_t16 + k_t2 + k_t23;
    const s_t k_t25 = -k_t0;
    const s_t k_t26 = -k_t7;
    const s_t k_t27 = k_t25 + k_t26;
    const s_t k_t28 = s_t(3)*scaled_tensor6;
    const s_t k_t29 = s_t(4)*scaled_tensor0;
    const s_t k_t30 = k_t28 + k_t29;
    const s_t k_t31 = s_t(3)*scaled_tensor2;
    const s_t k_t32 = k_t21 + k_t31;
    const s_t k_t33 = -k_t10 + k_t30 + k_t32;
    const s_t k_t34 = k_t27 + k_t33 + k_t5;
    const s_t k_t35 = -k_t31;
    const s_t k_t36 = -k_t20;
    const s_t k_t37 = k_t35 + k_t36;
    const s_t k_t38 = s_t(2)*scaled_tensor8;
    const s_t k_t39 = k_t0 + k_t3;
    const s_t k_t40 = -k_t38 + k_t39;
    const s_t k_t41 = -k_t19 - k_t30 - k_t37 - k_t40;
    const s_t k_t42 = -k_t1;
    const s_t k_t43 = -k_t4;
    const s_t k_t44 = k_t42 + k_t43;
    const s_t k_t45 = s_t(3)*scaled_tensor3;
    const s_t k_t46 = k_t29 + k_t45;
    const s_t k_t47 = s_t(3)*scaled_tensor1;
    const s_t k_t48 = k_t18 + k_t47;
    const s_t k_t49 = -k_t11 + k_t46 + k_t48;
    const s_t k_t50 = k_t44 + k_t49 + k_t8;
    const s_t k_t51 = -k_t47;
    const s_t k_t52 = -k_t17;
    const s_t k_t53 = k_t51 + k_t52;
    const s_t k_t54 = s_t(2)*scaled_tensor4;
    const s_t k_t55 = k_t1 + k_t6;
    const s_t k_t56 = -k_t54 + k_t55;
    const s_t k_t57 = -k_t22 - k_t46 - k_t53 - k_t56;
    const s_t k_t58 = -k_t45;
    const s_t k_t59 = -k_t28;
    const s_t k_t60 = k_t58 + k_t59;
    const s_t k_t61 = s_t(2)*scaled_tensor0;
    const s_t k_t62 = k_t4 + k_t7;
    const s_t k_t63 = -k_t61 + k_t62;
    const s_t k_t64 = -k_t32 - k_t48 - k_t60 - k_t63;
    const s_t k_t65 = k_t28 + k_t31;
    const s_t k_t66 = k_t45 + k_t47;
    const s_t k_t67 = k_t17 + k_t20;
    const s_t k_t68 = k_t38 + k_t54 + k_t61 + k_t67;
    const s_t k_t69 = -k_t65 - k_t66 - k_t68;
    const s_t k_t70 = k_t25 + k_t42;
    const s_t k_t71 = k_t23 + k_t3 + k_t6 + k_t70;
    const s_t k_t72 = k_t12 + k_t16 + k_t62 + k_t70;
    const s_t k_t73 = k_t28 + k_t35;
    const s_t k_t74 = k_t20 + k_t52;
    const s_t k_t75 = -k_t29;
    const s_t k_t76 = -k_t18;
    const s_t k_t77 = k_t75 + k_t76;
    const s_t k_t78 = k_t38 + k_t39 + k_t77;
    const s_t k_t79 = k_t73 + k_t74 + k_t78;
    const s_t k_t80 = k_t43 + k_t7;
    const s_t k_t81 = k_t25 + k_t3;
    const s_t k_t82 = -k_t21;
    const s_t k_t83 = k_t75 + k_t82;
    const s_t k_t84 = k_t10 + k_t65 + k_t83;
    const s_t k_t85 = -k_t80 - k_t81 - k_t84;
    const s_t k_t86 = k_t45 + k_t51;
    const s_t k_t87 = k_t17 + k_t36;
    const s_t k_t88 = k_t54 + k_t55 + k_t83;
    const s_t k_t89 = k_t86 + k_t87 + k_t88;
    const s_t k_t90 = k_t42 + k_t6;
    const s_t k_t91 = k_t26 + k_t4;
    const s_t k_t92 = k_t11 + k_t66 + k_t77;
    const s_t k_t93 = -k_t90 - k_t91 - k_t92;
    const s_t k_t94 = -k_t35 - k_t51 - k_t60 - k_t68;
    const s_t k_t95 = -k_t18 - k_t21 - k_t63 - k_t73 - k_t86;
    const s_t k_t96 = k_t0 + k_t14;
    const s_t k_t97 = k_t33 + k_t80 + k_t96;
    const s_t k_t98 = k_t31 + k_t59;
    const s_t k_t99 = k_t78 + k_t87 + k_t98;
    const s_t k_t100 = k_t12 + k_t14 + k_t27 + k_t43 + k_t55;
    const s_t k_t101 = k_t76 + k_t82;
    const s_t k_t102 = k_t101 + k_t67 + k_t9;
    const s_t k_t103 = -k_t102 - k_t90 - k_t96;
    const s_t k_t104 = k_t58 + k_t61;
    const s_t k_t105 = k_t101 + k_t62;
    const s_t k_t106 = k_t104 + k_t105 + k_t47 + k_t73;
    const s_t k_t107 = k_t38 + k_t54;
    const s_t k_t108 = -k_t104 - k_t107 - k_t36 - k_t53 - k_t65;
    const s_t k_t109 = k_t1 + k_t15;
    const s_t k_t110 = -k_t109 - k_t80 - k_t92;
    const s_t k_t111 = k_t47 + k_t58;
    const s_t k_t112 = -k_t111 - k_t21 - k_t29 - k_t56 - k_t87;
    const s_t k_t113 = -k_t18 - k_t29 - k_t40 - k_t74 - k_t98;
    const s_t k_t114 = -k_t84 - k_t91 - k_t96;
    const s_t k_t115 = -k_t102 - k_t109 - k_t81;
    const s_t k_t116 = k_t12 + k_t15 + k_t26 + k_t39 + k_t44;
    const s_t k_t117 = -k_t107 - k_t37 - k_t52 - k_t59 - k_t61 - k_t66;
    const s_t k_t118 = k_t105 + k_t61 + k_t86 + k_t98;
    const s_t k_t119 = k_t111 + k_t74 + k_t88;
    const s_t k_t120 = k_t109 + k_t49 + k_t91;
    stiffness[0][lane] = k_t13;
    stiffness[1][lane] = k_t24;
    stiffness[2][lane] = k_t34;
    stiffness[3][lane] = k_t41;
    stiffness[4][lane] = k_t50;
    stiffness[5][lane] = k_t57;
    stiffness[6][lane] = k_t64;
    stiffness[7][lane] = k_t69;
    stiffness[8][lane] = k_t71;
    stiffness[9][lane] = k_t72;
    stiffness[10][lane] = k_t79;
    stiffness[11][lane] = k_t85;
    stiffness[12][lane] = k_t89;
    stiffness[13][lane] = k_t93;
    stiffness[14][lane] = k_t94;
    stiffness[15][lane] = k_t95;
    stiffness[16][lane] = k_t97;
    stiffness[17][lane] = k_t99;
    stiffness[18][lane] = k_t100;
    stiffness[19][lane] = k_t103;
    stiffness[20][lane] = k_t106;
    stiffness[21][lane] = k_t108;
    stiffness[22][lane] = k_t110;
    stiffness[23][lane] = k_t112;
    stiffness[24][lane] = k_t113;
    stiffness[25][lane] = k_t114;
    stiffness[26][lane] = k_t115;
    stiffness[27][lane] = k_t116;
    stiffness[28][lane] = k_t117;
    stiffness[29][lane] = k_t118;
    stiffness[30][lane] = k_t119;
    stiffness[31][lane] = k_t120;
    stiffness[32][lane] = k_t120;
    stiffness[33][lane] = k_t119;
    stiffness[34][lane] = k_t118;
    stiffness[35][lane] = k_t117;
    stiffness[36][lane] = k_t116;
    stiffness[37][lane] = k_t115;
    stiffness[38][lane] = k_t114;
    stiffness[39][lane] = k_t113;
    stiffness[40][lane] = k_t112;
    stiffness[41][lane] = k_t110;
    stiffness[42][lane] = k_t108;
    stiffness[43][lane] = k_t106;
    stiffness[44][lane] = k_t103;
    stiffness[45][lane] = k_t100;
    stiffness[46][lane] = k_t99;
    stiffness[47][lane] = k_t97;
    stiffness[48][lane] = k_t95;
    stiffness[49][lane] = k_t94;
    stiffness[50][lane] = k_t93;
    stiffness[51][lane] = k_t89;
    stiffness[52][lane] = k_t85;
    stiffness[53][lane] = k_t79;
    stiffness[54][lane] = k_t72;
    stiffness[55][lane] = k_t71;
    stiffness[56][lane] = k_t69;
    stiffness[57][lane] = k_t64;
    stiffness[58][lane] = k_t57;
    stiffness[59][lane] = k_t50;
    stiffness[60][lane] = k_t41;
    stiffness[61][lane] = k_t34;
    stiffness[62][lane] = k_t24;
    stiffness[63][lane] = k_t13;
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
